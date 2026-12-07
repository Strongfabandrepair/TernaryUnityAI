"""Regression & feature tests for TernaryUnityAI v2.3.5 Studio upgrades:
1. Metric-calibrated tangent-space normal baking (`normal_baker`)
2. Mesh topology health analysis & hole/degenerate auto-repair (`mesh_health`)
3. Zero-hole Layer B portrait & snip protection at Edge Separation = 0.080
4. YAML/JSON PresetStore CRUD & diff (`presets`)
5. Lifecycle PipelineHookRegistry (`plugins.hooks`)
6. Per-stage latency breakdown & separated network RTT telemetry (`scheduler`)
7. FastAPI `/api/v1/presets`, `/api/v1/hooks`, `/api/v1/sweep` endpoints
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ternary_ai.ai import MeshBuilder, analyze_mesh_health, bake_pbr_maps, repair_mesh_topology
from ternary_ai.distributed.edge_server import create_edge_app
from ternary_ai.distributed.registry import NodeRegistry
from ternary_ai.distributed.scheduler import DistributedScheduler
from ternary_ai.distributed.schemas import ReconstructRequest
from ternary_ai.plugins.hooks import HookContext, PipelineHookRegistry
from ternary_ai.presets import PresetParams, PresetProfile, PresetStore
from ternary_ai.server.app import create_app


def _make_sphere_portrait_scene(h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a realistic synthetic portrait with smooth spherical dome + internal self-occlusion step."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.full((h, w, 3), [32, 40, 56], dtype=np.uint8)
    depth = np.full((h, w), 0.10, dtype=np.float32)
    fg = np.zeros((h, w), dtype=np.float32)

    cx, cy = w * 0.5, h * 0.5
    rx, ry = w * 0.28, h * 0.34
    nx = (xx - cx) / rx
    ny = (yy - cy) / ry
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    hz = np.sqrt(np.maximum(0.0, 1.0 - np.clip(r2, 0.0, 1.0)))

    rgb[inside] = [215, 165, 132]
    fg[inside] = 1.0
    depth[inside] = (0.58 + 0.30 * hz)[inside].astype(np.float32)

    # Add an internal raised hand/object overlay causing a ~0.18 disparity step inside fg
    hand = (((xx - (cx + rx * 0.25)) / (w * 0.10)) ** 2 + ((yy - (cy + ry * 0.35)) / (h * 0.12)) ** 2) <= 1.0
    hand &= inside
    rgb[hand] = [195, 130, 110]
    depth[hand] = np.clip(depth[hand] + 0.16, 0.0, 1.0)
    return rgb, depth, fg


def test_normal_baker_metric_dynamic_range_and_depth_scale_response() -> None:
    rgb, depth, fg = _make_sphere_portrait_scene(256, 256)

    n_low, ao_low, rough_low = bake_pbr_maps(rgb, depth, depth_scale=0.5, fov_deg=55.0, fg_mask=fg)
    n_def, ao_def, _ = bake_pbr_maps(rgb, depth, depth_scale=1.0, fov_deg=55.0, fg_mask=fg)
    n_high, _, _ = bake_pbr_maps(rgb, depth, depth_scale=2.2, fov_deg=55.0, fg_mask=fg)

    assert n_def.shape == (256, 256, 3) and n_def.dtype == np.uint8
    assert ao_def.shape == (256, 256) and rough_low.shape == (256, 256)
    # Flat background stays centered near (128, 128, 255) without silhouette halo bleeding
    bg_blue_mean = float(n_def[fg < 0.5, 2].mean())
    assert bg_blue_mean > 245.0

    # Curved foreground must use rich tangent-space R/G range (NOT uniform flat 128 lavender)
    fg_b = fg >= 0.5
    r_spread = int(n_def[fg_b, 0].max()) - int(n_def[fg_b, 0].min())
    g_spread = int(n_def[fg_b, 1].max()) - int(n_def[fg_b, 1].min())
    assert r_spread > 80 and g_spread > 80
    assert float(n_def[fg_b, 0].std()) > 15.0

    # Depth Relief Scale must scale surface slope magnitude monotonically
    def _tilt_rms(nmap: np.ndarray) -> float:
        nx = (nmap[fg_b, 0].astype(np.float32) / 255.0) * 2.0 - 1.0
        ny = (nmap[fg_b, 1].astype(np.float32) / 255.0) * 2.0 - 1.0
        return float(np.sqrt(np.mean(nx * nx + ny * ny)))

    assert _tilt_rms(n_high) > _tilt_rms(n_def) > _tilt_rms(n_low)


def test_mesh_health_analysis_and_topology_repair() -> None:
    # Build a 8x8 quad grid (128 triangles), punch a 2x2 center hole, add duplicate degenerate & non-manifold edge
    rows, cols = np.mgrid[0:8, 0:8].astype(np.float32)
    verts = np.stack([cols / 7.0, -rows / 7.0, np.zeros_like(rows)], axis=-1).reshape(-1, 3)
    uvs = np.stack([cols / 7.0, 1.0 - rows / 7.0], axis=-1).reshape(-1, 2)
    colors = np.full((len(verts), 3), 200, dtype=np.uint8)

    faces_list: list[list[int]] = []
    for r in range(7):
        for c in range(7):
            # Punch a clean interior 2x2 hole at r in {2, 3}, c in {2, 3}
            if r in (2, 3) and c in (2, 3):
                continue
            v00 = r * 8 + c
            v01 = v00 + 1
            v10 = v00 + 8
            v11 = v10 + 1
            faces_list.append([v00, v10, v01])
            faces_list.append([v01, v10, v11])

    # Add 1 degenerate triangle and 1 third wing triangle sharing interior edge (1, 8)
    faces_list.append([0, 0, 1])
    faces_list.append([1, 8, 2])
    faces = np.asarray(faces_list, dtype=np.int32)

    pre = analyze_mesh_health(verts, faces, discontinuity_threshold=0.03)
    assert pre.interior_hole_count == 1
    assert pre.degenerate_face_count >= 1
    assert pre.non_manifold_edge_count >= 1
    assert pre.status == "warning"
    assert len(pre.warnings) >= 3

    rep_v, rep_f, info = repair_mesh_topology(
        verts,
        faces,
        uvs=uvs,
        colors_rgb=colors,
        is_closed_expected=False,
        max_hole_edges=64,
        smooth_boundary=True,
        smooth_iters=1,
    )
    assert info["holes_filled"] == 1
    assert info["degenerate_removed"] >= 1
    assert info["uvs"].shape == (len(rep_v), 2)
    assert info["colors_rgb"].shape == (len(rep_v), 3)

    post = analyze_mesh_health(rep_v, rep_f, repair_stats=info)
    assert post.interior_hole_count == 0
    assert post.degenerate_face_count == 0
    assert post.non_manifold_edge_count == 0
    assert post.status in ("healthy", "repaired")


def test_mesh_builder_zero_holes_portrait_and_snip_at_008(tmp_path: Path) -> None:
    rgb, depth, fg = _make_sphere_portrait_scene(160, 160)
    builder = MeshBuilder()

    # 1. Portrait at Balanced Edge Separation (0.080) with internal step must have zero interior holes
    res_p = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        depth_scale=1.0,
        fov_deg=55.0,
        max_grid=96,
        discontinuity_threshold=0.08,
        smooth_iters=2,
        output_dir=tmp_path / "portrait",
        job_id="portrait_008",
        export_formats=("glb",),
        auto_repair=True,
        scene_preset="portrait",
    )
    assert res_p.mesh_health["interior_hole_count"] == 0
    assert res_p.mesh_health["non_manifold_edge_count"] == 0
    assert res_p.stage_timings_ms["pbr_bake_ms"] > 0.0
    assert res_p.stage_timings_ms["geometry_ms"] > 0.0
    assert "repair_health_ms" in res_p.stage_timings_ms
    assert res_p.stage_timings_ms["export_ms"] > 0.0

    # Verify baked normal_map PNG on disk has strong relief range (no flat 128x3)
    with Image.open(res_p.files["normal_map"]) as im:
        nmap = np.asarray(im)
        assert int(nmap[:, :, 0].max()) - int(nmap[:, :, 0].min()) > 70

    # 2. Snip isolated cutout at 0.080 must also stay hole-free
    res_s = builder.build(
        rgb,
        depth,
        mask=fg,
        depth_scale=1.0,
        fov_deg=55.0,
        max_grid=96,
        discontinuity_threshold=0.08,
        smooth_iters=2,
        output_dir=tmp_path / "snip",
        job_id="snip_008",
        export_formats=("glb",),
        user_selected_mask=True,
        auto_repair=True,
    )
    assert res_s.mesh_health["interior_hole_count"] == 0
    assert res_s.mesh_health["non_manifold_edge_count"] == 0


def test_preset_store_yaml_crud_and_diff(tmp_path: Path) -> None:
    custom_json = tmp_path / "custom_presets.json"
    store = PresetStore(custom_json=custom_json)

    builtins = {p.id: p for p in store.list_presets()}
    assert {"portrait", "scene", "prop", "draft"}.issubset(builtins.keys())
    assert store.get_preset("landscape").id == "scene"

    custom = PresetProfile(
        id="my_studio_preset",
        name="My Custom Studio",
        badge="Custom",
        short_summary="Custom test profile",
        params=PresetParams(scene_preset="portrait", quality="high", depth_scale=1.4, discontinuity_threshold=0.09),
    )
    saved = store.save_custom(custom)
    assert saved.id == "my_studio_preset" and saved.builtin is False

    reloaded = PresetStore(custom_json=custom_json)
    assert reloaded.get_preset("my_studio_preset") is not None

    diff = reloaded.diff_params("portrait", {"depth_scale": 1.4, "discontinuity_threshold": 0.08})
    assert diff.is_custom is True
    assert "depth_scale" in diff.changed_fields
    assert "discontinuity_threshold" not in diff.changed_fields

    with pytest.raises(ValueError):
        reloaded.delete_custom("portrait")
    assert reloaded.delete_custom("my_studio_preset") is True
    assert reloaded.get_preset("my_studio_preset") is None


def test_pipeline_hook_registry_and_fault_isolation() -> None:
    reg = PipelineHookRegistry(strict=False)
    order: list[str] = []

    def _sync_late(ctx: HookContext) -> None:
        order.append("sync_late")
        ctx.metadata["late"] = True

    async def _async_early(ctx: HookContext) -> None:
        await asyncio.sleep(0)
        order.append("async_early")
        ctx.metadata["early"] = True

    def _broken(_ctx: HookContext) -> None:
        raise RuntimeError("boom")

    reg.register("pre_depth", _sync_late, name="late", priority=50)
    reg.register("pre_depth", _async_early, name="early", priority=10)
    reg.register("pre_depth", _broken, name="broken", priority=30)

    hooks_meta = reg.list_hooks("pre_depth")
    assert [h["name"] for h in hooks_meta] == ["early", "broken", "late"]

    ctx = HookContext(job_id="j1", stage="pre_depth", request=ReconstructRequest())
    asyncio.run(reg.run("pre_depth", ctx))
    assert order == ["async_early", "sync_late"]
    assert ctx.metadata == {"early": True, "late": True}
    assert len(ctx.warnings) == 1 and "broken" in ctx.warnings[0]


def test_scheduler_edge_rtt_stage_timings_and_hooks(tmp_path: Path) -> None:
    from ternary_ai.ai.depth_gpu import DepthResult

    class _StubDepth:
        active_provider = "DmlExecutionProvider"
        model_id = "stub-onnx-small"

        def estimate(self, rgb: np.ndarray, *, quality: str = "fast") -> DepthResult:
            h, w = rgb.shape[:2]
            grad = np.linspace(0.2, 0.9, w, dtype=np.float32)[None, :].repeat(h, axis=0)
            return DepthResult(
                depth=grad,
                inference_ms=12.0,
                backend="onnx-dml",
                model_id=self.model_id,
                device="dml",
                input_shape=(h, w),
            )

    edge_app = create_edge_app(models_dir=tmp_path / "models", depth_estimator=_StubDepth())
    transport = httpx.ASGITransport(app=edge_app)

    async def _delayed_handler(request: httpx.Request) -> httpx.Response:
        # Inject realistic ~35 ms transport RTT on depth RPC to verify RTT vs inference split
        if "/edge/v1/depth" in request.url.path:
            await asyncio.sleep(0.035)
        return await transport.handle_async_request(request)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_delayed_handler))

    async def _run() -> dict:
        registry = NodeRegistry(
            edge_host_lan="test-edge.local",
            edge_host_tailscale="test-edge.local",
            edge_port=8091,
            http_client=mock_client,
        )
        await registry.probe_all(force=True)
        hooks = PipelineHookRegistry()
        seen_stages: list[str] = []
        for st in ("pre_depth", "pre_matting", "post_mesh", "pre_export"):
            hooks.register(st, lambda ctx, s=st: seen_stages.append(s), name=f"rec_{st}")

        scheduler = DistributedScheduler(
            settings=SimpleNamespace(
                models_dir=tmp_path / "models",
                outputs_dir=tmp_path / "outputs",
                routing_policy="prefer_edge",
                default_quality="fast",
                edge_api_key=None,
                edge_timeout_s=2.0,
            ),
            registry=registry,
            http_client=mock_client,
            hook_registry=hooks,
        )

        rgb, _, _ = _make_sphere_portrait_scene(64, 64)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        res = await scheduler.reconstruct(
            buf.getvalue(),
            ReconstructRequest(
                quality="fast",
                routing_policy="prefer_edge",
                max_grid=64,
                export_formats=["glb"],
                auto_repair=True,
                preset_id="draft",
            ),
        )
        await mock_client.aclose()
        return {"res": res, "seen_stages": seen_stages}

    out = asyncio.run(_run())
    res = out["res"]
    assert res.status == "completed"
    assert res.preset_id == "draft"
    assert out["seen_stages"] == ["pre_depth", "pre_matting", "post_mesh", "pre_export"]
    assert res.mesh_health is not None and res.mesh_health["interior_hole_count"] == 0

    depth_stages = [s for s in res.stages if s.stage == "depth_estimation"]
    assert len(depth_stages) == 1
    ds = depth_stages[0]
    assert ds.inference_ms is not None and ds.network_rtt_ms is not None
    assert ds.network_rtt_ms >= 25.0
    assert ds.duration_ms >= ds.inference_ms + ds.network_rtt_ms - 1.0
    assert "normal_pbr_bake_ms" in res.timing_breakdown
    assert "mesh_health_repair_ms" in res.timing_breakdown
    assert "export_ms" in res.timing_breakdown


def test_studio_presets_hooks_and_sweep_api(tmp_path: Path) -> None:
    from ternary_ai.ai.depth_gpu import DepthResult

    class _OfflineStubDepth:
        active_provider = "CPUExecutionProvider"
        model_id = "stub-offline-onnx"

        def estimate(self, rgb: np.ndarray, *, quality: str = "fast") -> DepthResult:
            h, w = rgb.shape[:2]
            grad = np.linspace(0.15, 0.92, w, dtype=np.float32)[None, :].repeat(h, axis=0)
            return DepthResult(
                depth=grad,
                inference_ms=4.0,
                backend="onnx-cpu-stub",
                model_id=self.model_id,
                device="cpu",
                input_shape=(h, w),
            )

    cfg = SimpleNamespace(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        edge_host_lan=None,
        edge_host_tailscale="127.0.0.1",
        edge_port=1,
        edge_api_key=None,
        routing_policy="local_cpu",
        default_quality="fast",
        enable_zmq=False,
        zmq_port=5555,
        edge_timeout_s=0.3,
        heartbeat_interval_s=30.0,
    )
    registry = NodeRegistry(
        edge_host_lan=None,
        edge_host_tailscale="127.0.0.1",
        edge_port=1,
        probe_timeout_s=0.2,
    )
    scheduler = DistributedScheduler(
        settings=cfg,
        registry=registry,
        onnx_depth_estimator=_OfflineStubDepth(),
    )
    app = create_app(
        settings=cfg,
        registry=registry,
        scheduler=scheduler,
        start_background_tasks=False,
    )
    app.state.presets = PresetStore(custom_json=tmp_path / "custom_presets.json")

    with TestClient(app) as client:
        # 1. Presets list & diff & CRUD
        r_list = client.get("/api/v1/presets")
        assert r_list.status_code == 200
        assert len(r_list.json()["presets"]) >= 4

        r_save = client.post(
            "/api/v1/presets",
            json={
                "id": "api_custom_test",
                "name": "API Custom Profile",
                "params": {"scene_preset": "portrait", "quality": "fast", "depth_scale": 1.3},
            },
        )
        assert r_save.status_code == 200
        assert r_save.json()["preset"]["id"] == "api_custom_test"

        r_diff = client.post(
            "/api/v1/presets/diff",
            json={"preset_id": "portrait", "params": {"depth_scale": 1.3}},
        )
        assert r_diff.status_code == 200
        assert r_diff.json()["is_custom"] is True
        assert "depth_scale" in r_diff.json()["changed_fields"]

        r_del = client.delete("/api/v1/presets/api_custom_test")
        assert r_del.status_code == 200

        # 2. Hooks endpoint
        r_hooks = client.get("/api/v1/hooks")
        assert r_hooks.status_code == 200 and "hooks" in r_hooks.json()

        # 3. Sweep endpoint (2 variants on small synthetic frame)
        rgb, _, _ = _make_sphere_portrait_scene(64, 64)
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
        r_sweep = client.post(
            "/api/v1/sweep",
            files={"file": ("sweep.png", buf.getvalue(), "image/png")},
            data={
                "base_request": json.dumps({"quality": "fast", "routing_policy": "local_cpu", "max_grid": 64}),
                "variants": json.dumps([
                    {"discontinuity_threshold": 0.05},
                    {"discontinuity_threshold": 0.12},
                ]),
            },
        )
        assert r_sweep.status_code == 200
        sweep_data = r_sweep.json()
        assert sweep_data["total_items"] == 2
        assert sweep_data["succeeded"] == 2
        assert len(sweep_data["jobs"]) == 2
