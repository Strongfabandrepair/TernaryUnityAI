"""Unit and FastAPI integration tests for the Snipping Tool item isolation pipeline."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from ternary_ai.ai.mesh_builder import MeshBuilder
from ternary_ai.ai.snip_selector import (
    rasterize_snip_regions,
    refine_snip_selection,
    render_snip_preview_overlay,
)
from ternary_ai.distributed.schemas import SnipRegion
from ternary_ai.server.app import create_app


def _make_two_item_scene(w: int = 192, h: int = 192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a clean two-object scene (left teal cylinder + right amber box on dark backdrop)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.full((h, w, 3), [28, 34, 48], dtype=np.uint8)
    depth = np.full((h, w), 0.16, dtype=np.float32)
    matte = np.zeros((h, w), dtype=np.float32)

    # Item A (left): bright cyan-teal ellipse (subject detected by neural matte)
    ax = (xx - w * 0.30) / (w * 0.14)
    ay = (yy - h * 0.52) / (h * 0.28)
    item_a = (ax * ax + ay * ay) <= 1.0
    rgb[item_a] = [60, 200, 215]
    depth[item_a] = 0.72 + 0.12 * np.sqrt(np.maximum(0.0, 1.0 - ax[item_a] ** 2 - ay[item_a] ** 2))
    matte[item_a] = 1.0

    # Item B (right): warm amber rectangle (NOT in neural matte — tests GrabCut snap!)
    item_b = (xx >= w * 0.62) & (xx <= w * 0.86) & (yy >= h * 0.36) & (yy <= h * 0.78)
    rgb[item_b] = [232, 148, 45]
    depth[item_b] = 0.64

    return rgb, depth, matte


def test_rasterize_rect_lasso_brush_and_exclude() -> None:
    regions = [
        SnipRegion(kind="rect", mode="include", bbox=[0.1, 0.1, 0.4, 0.4]),
        SnipRegion(kind="lasso", mode="include", points=[[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]]),
        SnipRegion(kind="brush", mode="exclude", points=[[0.25, 0.25], [0.35, 0.35]], radius=0.06),
    ]
    inc, exc = rasterize_snip_regions(regions, 100, 100)
    assert inc[20, 20]
    assert inc[75, 75]
    assert not inc[10, 80]
    assert exc[30, 30]
    assert not exc[75, 75]


def test_refine_snip_smart_snap_selects_specific_items_and_excludes_clutter(tmp_path: Path) -> None:
    rgb, depth, matte = _make_two_item_scene(192, 192)

    # 1. Snip ONLY Item A (left) with Smart AI Snap -> uses neural matte constrained strictly to box
    alpha_a, back_a = refine_snip_selection(
        rgb,
        [SnipRegion(kind="rect", mode="include", bbox=[0.10, 0.18, 0.42, 0.68])],
        neural_matte=matte,
        depth=depth,
        smart_snap=True,
    )
    assert back_a == "snip:smart-rmbg"
    assert alpha_a[100, 58] > 0.85  # Item A center selected
    assert alpha_a[100, 140] < 0.05  # Item B excluded

    # 2. Snip ONLY Item B (right, missed by neural matte!) -> GrabCut snaps cleanly to Item B!
    alpha_b, back_b = refine_snip_selection(
        rgb,
        [SnipRegion(kind="rect", mode="include", bbox=[0.56, 0.28, 0.36, 0.58])],
        neural_matte=matte,
        depth=depth,
        smart_snap=True,
    )
    assert "grabcut" in back_b
    assert alpha_b[110, 140] > 0.80  # Item B center selected
    assert alpha_b[100, 58] < 0.05  # Item A excluded
    assert alpha_b[58, 112] < 0.25  # Dark background corner inside box cleanly snapped away!

    # 3. Multi-item snip (Item A + Item B) + exclude top half of Item A
    alpha_multi, back_multi = refine_snip_selection(
        rgb,
        [
            SnipRegion(kind="rect", mode="include", bbox=[0.10, 0.18, 0.42, 0.68]),
            SnipRegion(kind="rect", mode="include", bbox=[0.56, 0.28, 0.36, 0.58]),
            SnipRegion(kind="rect", mode="exclude", bbox=[0.10, 0.18, 0.42, 0.30]),
        ],
        neural_matte=matte,
        depth=depth,
        smart_snap=True,
    )
    assert back_multi == "snip:smart-hybrid"
    assert alpha_multi[125, 58] > 0.80  # Lower Item A kept
    assert alpha_multi[62, 58] < 0.10  # Upper Item A excluded!
    assert alpha_multi[110, 140] > 0.80  # Item B kept

    # Verify visual overlay generator produces valid RGB image
    overlay = render_snip_preview_overlay(rgb, alpha_multi)
    assert overlay.shape == rgb.shape and overlay.dtype == np.uint8

    # Verify MeshBuilder preserves BOTH user-snipped items in isolated 360° mode!
    builder = MeshBuilder()
    res = builder.build(
        rgb,
        depth,
        mask=alpha_multi,
        max_grid=96,
        output_dir=tmp_path / "snip_multi_360",
        job_id="snip_multi_360",
        export_formats=("glb",),
        full_360=True,
        user_selected_mask=True,
    )
    assert res.reconstructed_with == "isolated-360-mesh"
    scene = trimesh.load(str(res.files["glb"]), force="scene")
    assert "foreground" in scene.geometry and "foreground_back" in scene.geometry
    assert "background" not in scene.geometry


def test_api_snip_preview_and_reconstruct_endpoints(tmp_path: Path) -> None:
    rgb, _depth, _matte = _make_two_item_scene(160, 160)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    img_bytes = buf.getvalue()

    snips_payload = json.dumps([
        {"kind": "rect", "mode": "include", "bbox": [0.56, 0.28, 0.36, 0.58]},
    ])

    app = create_app(start_background_tasks=False)
    with TestClient(app) as client:
        # 1. Fast PNG overlay preview endpoint
        r_prev = client.post(
            "/api/v1/snip/preview",
            files={"file": ("two_items.png", img_bytes, "image/png")},
            data={"snip_regions": snips_payload, "snip_smart_snap": "true"},
        )
        assert r_prev.status_code == 200
        assert r_prev.headers["content-type"] == "image/png"
        assert "X-Snip-Backend" in r_prev.headers
        assert float(r_prev.headers["X-Snip-Coverage"]) > 0.05

        # 2. Reconstruct endpoint with snip_regions + isolate_foreground + full_360
        r_rec = client.post(
            "/api/v1/reconstruct",
            files={"file": ("two_items.png", img_bytes, "image/png")},
            data={
                "quality": "fast",
                "routing_policy": "local_cpu",
                "isolate_foreground": "true",
                "full_360": "true",
                "max_grid": "64",
                "export_formats": "glb",
                "snip_regions": snips_payload,
                "snip_smart_snap": "true",
            },
        )
        assert r_rec.status_code == 200, r_rec.text
        body = r_rec.json()
        assert body["status"] == "completed"
        assert body["snip_region_count"] == 1
        assert any(s["stage"] == "snip_selection" for s in body["stages"])
