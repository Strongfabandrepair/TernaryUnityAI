"""Phase 3 Automated Portrait Mesh Quality, Performance & Regression Gates."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ternary_ai.config import load_settings
from ternary_ai.distributed.registry import NodeRegistry
from ternary_ai.distributed.scheduler import DistributedScheduler
from ternary_ai.distributed.schemas import ReconstructRequest
from ternary_ai.presets import PresetStore
from ternary_ai.server.app import create_app
from ternary_ai.ternary_core import (
    decode_depth_hybrid_stream,
    decode_ternary_mask,
    encode_depth_hybrid_stream,
    encode_ternary_mask,
    run_ternary_benchmark,
)
from tools.diagnose_portrait_mesh import _run_single_case, _warmup_scheduler

REPO_ROOT = Path(__file__).resolve().parents[1]
IMG_1147_PATH = Path(r"C:\Users\silo1\iCloudPhotos\Photos\IMG_1147.JPG")


def _iter_render_dir() -> Path:
    iter_num = os.environ.get("ITER_NUM", "1")
    return REPO_ROOT / "artifacts" / f"iter_{iter_num}"


@pytest.mark.skipif(not IMG_1147_PATH.is_file(), reason="IMG_1147.JPG portrait fixture not present")
def test_portrait_mesh_quality_gates_all_modes(tmp_path: Path) -> None:
    """Run IMG_1147.JPG across Portrait/High, Isolated, and Natural Portrait preset and enforce all gates."""
    cfg = load_settings()
    cfg.models_dir = REPO_ROOT / "models"
    cfg.outputs_dir = tmp_path / "outputs"
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    store = PresetStore()
    portrait_preset = store.get_preset("portrait")
    assert portrait_preset is not None

    modes: list[tuple[str, dict[str, Any], bool]] = [
        (
            "portrait_high_balanced",
            {
                "quality": "high",
                "scene_preset": "portrait",
                "routing_policy": "auto",
                "discontinuity_threshold": 0.08,
                "isolate_foreground": False,
                "oblique_synthesis": True,
                "auto_repair": True,
                "ternary_compress": True,
            },
            False,
        ),
        (
            "portrait_isolated",
            {
                "quality": "high",
                "scene_preset": "portrait",
                "routing_policy": "auto",
                "discontinuity_threshold": 0.08,
                "isolate_foreground": True,
                "oblique_synthesis": True,
                "auto_repair": True,
                "ternary_compress": True,
            },
            True,
        ),
        (
            "natural_portrait_preset",
            portrait_preset.params.model_dump(),
            bool(portrait_preset.params.isolate_foreground),
        ),
    ]

    render_root = _iter_render_dir()
    render_root.mkdir(parents=True, exist_ok=True)

    async def _execute() -> dict[str, dict[str, Any]]:
        registry = NodeRegistry(
            edge_host_lan=cfg.edge_host_lan,
            edge_host_tailscale=cfg.edge_host_tailscale,
            edge_port=cfg.edge_port,
            edge_api_key=cfg.edge_api_key,
            probe_timeout_s=1.5,
        )
        await registry.probe_all(force=True)
        scheduler = DistributedScheduler(settings=cfg, registry=registry)
        results: dict[str, dict[str, Any]] = {}
        try:
            await _warmup_scheduler(scheduler, IMG_1147_PATH)
            for mode_name, req_kw, _ in modes:
                res = await _run_single_case(
                    scheduler,
                    IMG_1147_PATH,
                    req_kw,
                    mode_name,
                    render_root,
                )
                results[mode_name] = res
        finally:
            await scheduler.close()
            await registry.stop()
        return results

    results = asyncio.run(_execute())
    summary_path = render_root / "metrics_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for mode_name, _req_kw, is_isolated in modes:
        r = results[mode_name]
        topo = r["mesh_topology"]
        mh = r["mesh_health"]

        print(
            f"[gate] {mode_name}: wall={r['wall_ms']:.1f}ms vram={r['peak_vram_gb']:.2f}GB "
            f"uniq_face={r['unique_depth_face_roi']} fg_parts={topo['fg_components']} "
            f"int_culled={mh.get('interior_culled_faces')} bnd_in_fg={topo['open_boundary_edges_inside_inner_fg']} "
            f"dih_face>20={topo['dihedral_face_roi']['pct_gt_20deg']}% "
            f"dih_fg>20={topo['dihedral_inner_fg']['pct_gt_20deg']}%",
            flush=True,
        )

        # 1. Zero Quantization Terracing (>= 2000 unique float32 depth values inside face ROI)
        assert r["unique_depth_face_roi"] >= 2000, f"{mode_name}: terraced depth ({r['unique_depth_face_roi']})"

        # 2. Zero Interior Face Tears
        assert mh.get("interior_culled_faces", 0) == 0, f"{mode_name}: interior faces culled"
        assert r["culled_faces_inside_fg_est"] == 0, (
            f"{mode_name}: {r['culled_faces_inside_fg_est']} estimated faces culled inside fg"
        )
        assert topo["open_boundary_edges_inside_inner_fg"] == 0, (
            f"{mode_name}: {topo['open_boundary_edges_inside_inner_fg']} open boundary edges inside inner fg"
        )

        # 3. Single Cohesive Foreground
        assert topo["fg_components"] == 1, f"{mode_name}: fg_components={topo['fg_components']}"
        if is_isolated:
            assert topo["total_scene_parts"] == 1, f"{mode_name}: total_scene_parts={topo['total_scene_parts']}"

        # 4. Smooth Normals (< 1.5% adjacent interior triangles exceed 20 deg; 0 NaN/zero normals)
        assert topo["dihedral_face_roi"]["pct_gt_20deg"] < 1.5, (
            f"{mode_name}: face dihedral >20deg = {topo['dihedral_face_roi']['pct_gt_20deg']}%"
        )
        assert topo["dihedral_inner_fg"]["pct_gt_20deg"] < 1.5, (
            f"{mode_name}: inner_fg dihedral >20deg = {topo['dihedral_inner_fg']['pct_gt_20deg']}%"
        )
        assert topo["nan_normals"] == 0 and topo["zero_length_normals"] == 0

        # 5. Watertight / Clean Manifold
        assert topo["fg_non_manifold_edges"] == 0
        assert topo["fg_interior_holes"] == 0
        assert topo["fg_degenerate_faces"] == 0
        assert mh["status"] in ("healthy", "repaired")

        # 6. Visual Renders Exist & Valid
        for view_key in ("front", "oblique_left_35", "oblique_right_35", "normal_map_view", "overview"):
            vp = Path(r["renders"][view_key])
            assert vp.is_file() and vp.stat().st_size > 4096, f"Missing/empty render {vp}"

        # 7. Performance & VRAM Budget
        assert r["wall_ms"] < 15000.0, f"{mode_name}: wall_ms={r['wall_ms']} >= 15000 ms"
        assert r["peak_vram_gb"] < 11.5, f"{mode_name}: peak_vram_gb={r['peak_vram_gb']} >= 11.5 GB"

        # 8. GLB/OBJ/PLY all exported cleanly
        job_dir = Path(r["glb_path"]).parent
        assert (job_dir / f"{r['job_id']}.glb").is_file()
        assert (job_dir / f"{r['job_id']}.obj").is_file()
        assert (job_dir / f"{r['job_id']}.ply").is_file()


def test_hybrid_ternary_codec_and_regression_safety(tmp_path: Path) -> None:
    """Verify Ternary Benchmark, Probe Nodes, Hybrid Streaming Codec, and Edge RPC Failover."""
    # 1. Ternary Benchmark
    bench = run_ternary_benchmark()
    assert bench["vm"]["passed"] is True
    assert bench["ecc"]["single_error_corrected"] is True

    # 2. Lossless Ternary Topology Mask Codec + SECDED ECC
    rng = np.random.default_rng(7)
    topo_mask = rng.choice([-1, 0, 1], size=(64, 64), p=[0.2, 0.7, 0.1]).astype(np.int8)
    enc_m = encode_ternary_mask(topo_mask, use_ecc=True)
    dec_m = decode_ternary_mask(enc_m)
    np.testing.assert_array_equal(dec_m, topo_mask)

    # 3. Hybrid Float16+Ternary Residual Stream (> 60 dB PSNR, lossless-grade)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    depth = np.clip(0.3 + 0.5 * np.sin(xx * 0.08) * np.cos(yy * 0.07), 0.0, 1.0)
    enc_s = encode_depth_hybrid_stream(depth, use_ecc=True, tile_size=32)
    assert enc_s["psnr_db"] >= 60.0
    dec_s = decode_depth_hybrid_stream(enc_s)
    np.testing.assert_allclose(dec_s, depth, atol=1e-3)

    # 4. Probe Nodes + Edge RPC Failover via FastAPI TestClient
    def _offline_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("simulated microdesktop offline")

    offline_client = httpx.AsyncClient(transport=httpx.MockTransport(_offline_handler), trust_env=False)
    cfg = SimpleNamespace(
        models_dir=REPO_ROOT / "models",
        outputs_dir=tmp_path / "outputs",
        edge_host_lan=None,
        edge_host_tailscale="microdesktop",
        edge_port=8091,
        edge_api_key=None,
        routing_policy="prefer_edge",
        default_quality="fast",
        enable_zmq=False,
        zmq_port=5555,
        edge_timeout_s=0.3,
        heartbeat_interval_s=30.0,
    )
    registry = NodeRegistry(
        edge_host_lan=None,
        edge_host_tailscale="microdesktop",
        edge_port=8091,
        probe_timeout_s=0.2,
        http_client=offline_client,
    )

    from ternary_ai.ai.depth_gpu import DepthResult

    class _StubDepth:
        def estimate(self, rgb: np.ndarray, *, quality: str = "fast") -> DepthResult:
            h, w = rgb.shape[:2]
            grad = np.linspace(0.2, 0.9, w, dtype=np.float32)[None, :].repeat(h, axis=0)
            return DepthResult(depth=grad, inference_ms=5.0, backend="stub-cuda", model_id="stub", device="cuda", input_shape=(h, w))

    scheduler = DistributedScheduler(
        settings=cfg,
        registry=registry,
        gpu_depth_estimator=_StubDepth(),
        http_client=offline_client,
    )
    app = create_app(settings=cfg, registry=registry, scheduler=scheduler, start_background_tasks=False)
    with TestClient(app) as client:
        probe = client.post("/api/v1/nodes/probe")
        assert probe.status_code == 200
        assert len(probe.json()["nodes"]) == 2

        sample_img = REPO_ROOT / "examples" / "sample_scenes" / "studio_sculpture.png"
        r_rec = client.post(
            "/api/v1/reconstruct",
            files={"file": ("studio_sculpture.png", sample_img.read_bytes(), "image/png")},
            data={"quality": "fast", "routing_policy": "prefer_edge", "max_grid": "64"},
        )
        assert r_rec.status_code == 200
        body = r_rec.json()
        assert body["status"] == "completed"
        assert body["failover_triggered"] is True
        assert body["execution_mode"] == "failover_local"
        assert body["nodes_used"] == ["cyberpowerpc"]
