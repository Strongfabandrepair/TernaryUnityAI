"""Unit & integration tests for v2.1 features:
1. GPU Screened Poisson, GPU Batched RANSAC, GPU Bilateral & Taubin parity + CPU fallback
2. 3DMM Head-Pose Fitting & Foreshortened Oblique Texture Synthesis
3. Ear-Rim Roll Stabilization & Full 360° Closed-Volume Back-Shell Synthesis
4. Native AMD XDNA 2 VitisAI NPU Quantization Profiles, VAIP Config & API/Edge Integration
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from ternary_ai.ai.depth_onnx import ONNXDepthEstimator, select_onnx_providers
from ternary_ai.ai.gpu_geometry import (
    bilateral_depth_gpu,
    fit_ransac_line_gpu,
    fit_ransac_plane_gpu,
    is_cuda_geometry_available,
    solve_screened_poisson_gpu,
)
from ternary_ai.ai.head_3dmm_360 import (
    detect_ear_protrusion_mask,
    fit_3dmm_head_pose,
    synthesize_oblique_unwrapped_foreground,
)
from ternary_ai.ai.mesh_builder import MeshBuilder, _solve_poisson_inflation_field
from ternary_ai.ai.xdna2_npu import (
    XDNA2_QUANT_PROFILES,
    XDNA2CalibrationDataReader,
    build_vitisai_provider_options,
    detect_xdna2_environment,
    generate_vaip_config,
    get_xdna2_profile,
    list_xdna2_profiles,
    quantize_onnx_for_xdna2,
)
from ternary_ai.distributed.edge_server import create_edge_app
from ternary_ai.server.app import create_app


def _make_turned_portrait(h: int = 192, w: int = 192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact synthetic 3/4-turned portrait with protruding ear, skin tones, and flat backdrop."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.full((h, w, 3), [55, 68, 92], dtype=np.uint8)
    depth = np.full((h, w), 0.14, dtype=np.float32)
    fg = np.zeros((h, w), dtype=np.float32)

    cx, cy = w * 0.50, h * 0.42
    rx, ry = w * 0.18, h * 0.24

    # Torso
    torso = (((xx - cx) / (w * 0.34)) ** 2 + ((yy - h * 0.86) / (h * 0.28)) ** 2 <= 1.0) & (yy >= h * 0.62)
    rgb[torso] = [44, 52, 68]
    depth[torso] = 0.64
    fg[torso] = 1.0

    # Protruding ear on viewer-left silhouette
    ear = (((xx - (cx - rx * 1.02)) / (w * 0.045)) ** 2 + ((yy - (cy + ry * 0.05)) / (h * 0.075)) ** 2) <= 1.0
    rgb[ear] = [205, 150, 122]
    depth[ear] = 0.68
    fg[ear] = 1.0

    # 3/4 turned head (+yaw toward viewer's right)
    hx = (xx - cx) / rx
    hy = (yy - cy) / ry
    r2 = hx * hx + hy * hy
    head = r2 <= 1.0
    hz = np.sqrt(np.maximum(0.0, 1.0 - np.clip(r2, 0.0, 1.0)))
    rgb[head] = [210, 155, 126]
    hair = head & (hy < -0.35)
    rgb[hair] = [45, 32, 24]
    # Foreshortened right side recedes faster in depth
    d_head = 0.70 + 0.22 * hz - 0.055 * hx * np.clip(hz + 0.2, 0.0, 1.0)
    nose = np.exp(-2.0 * (((xx - (cx + rx * 0.28)) / (rx * 0.16)) ** 2 + ((yy - cy) / (ry * 0.22)) ** 2))
    d_head += 0.07 * nose
    depth[head] = np.clip(d_head[head], 0.0, 1.0)
    fg[head] = 1.0
    return rgb, depth, fg


# ---------------------------------------------------------------------------
# 1. GPU Screened Poisson, Batched RANSAC & Bilateral Parity + CPU Fallback
# ---------------------------------------------------------------------------


def test_gpu_poisson_matches_cpu_spsolve_and_cpu_fallback() -> None:
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = ((xx - 80.0) / 42.0) ** 2 + ((yy - 64.0) / 38.0) ** 2 <= 1.0

    with patch("ternary_ai.ai.gpu_geometry.is_cuda_geometry_available", return_value=False):
        cpu_sol = _solve_poisson_inflation_field(mask)
    assert cpu_sol.shape == (h, w)
    assert float(cpu_sol[mask].max()) > 0.35
    assert float(cpu_sol[~mask].max()) <= 0.05

    if is_cuda_geometry_available():
        gpu_sol = solve_screened_poisson_gpu(mask, max_work=160, screen_ratio=0.145)
        assert gpu_sol is not None
        assert gpu_sol.shape == (h, w)
        mae = float(np.mean(np.abs(gpu_sol[mask] - cpu_sol[mask])))
        assert mae < 0.015, f"GPU Poisson diverged from CPU spsolve (MAE={mae:.4f})"


def test_gpu_ransac_plane_and_line_accuracy() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    xs = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    ys = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    # True plane: z = 0.22*x - 0.15*y + 0.30 with 12% heavy outliers
    zs = (0.22 * xs - 0.15 * ys + 0.30 + rng.normal(0.0, 0.002, size=n)).astype(np.float32)
    zs[:120] += 0.45

    if is_cuda_geometry_available():
        fit = fit_ransac_plane_gpu(xs, ys, zs, inlier_tol=0.02, n_iters=256)
        assert fit is not None
        coeffs, inlier_frac = fit
        assert inlier_frac > 0.80
        assert abs(float(coeffs[0]) - 0.22) < 0.015
        assert abs(float(coeffs[1]) - (-0.15)) < 0.015
        assert abs(float(coeffs[2]) - 0.30) < 0.015

        lx = np.linspace(0.0, 100.0, 120, dtype=np.float32)
        ly = (0.4 * lx + 25.0 + rng.normal(0.0, 0.3, size=120)).astype(np.float32)
        ly[:15] += 40.0
        lfit = fit_ransac_line_gpu(lx, ly, inlier_tol=3.0, n_iters=256)
        assert lfit is not None
        slope, intercept, frac = lfit
        assert frac > 0.80
        assert abs(slope - 0.4) < 0.05
        assert abs(intercept - 25.0) < 2.0

        # Bilateral depth grid preserves sharp step cliff
        step = np.zeros((128, 128), dtype=np.float32)
        step[:, 64:] = 0.9
        filt = bilateral_depth_gpu(step, sigma_color=0.05, sigma_space=16.0)
        assert filt is not None
        assert float(filt[:, :50].mean()) < 0.05
        assert float(filt[:, 78:].mean()) > 0.85


# ---------------------------------------------------------------------------
# 2. 3DMM Head-Pose Fitting & Foreshortened Oblique Texture Synthesis
# ---------------------------------------------------------------------------


def test_3dmm_head_fit_and_oblique_stretch_reduction(tmp_path: Path) -> None:
    rgb, depth, fg = _make_turned_portrait(192, 192)
    builder = MeshBuilder()

    res_no_obl = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=96,
        output_dir=tmp_path / "no_obl",
        job_id="no_obl",
        export_formats=("glb",),
        oblique_synthesis=False,
        full_360=False,
    )
    res_obl = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=96,
        output_dir=tmp_path / "with_obl",
        job_id="with_obl",
        export_formats=("glb",),
        oblique_synthesis=True,
        full_360=False,
    )

    assert res_no_obl.oblique_synthesis is False
    assert res_obl.oblique_synthesis is True
    # Turned portrait (+yaw right) must be detected with positive yaw!
    assert res_obl.head_yaw_deg is not None
    assert res_obl.head_yaw_deg > 4.0, f"Expected positive yaw on turned portrait, got {res_obl.head_yaw_deg}"

    # Verify oblique UV stretch ratio is strictly lower with oblique_synthesis=True
    def _oblique_stretch(glb_path: Path) -> float:
        scene = trimesh.load(str(glb_path), force="scene")
        fg_m = scene.geometry["foreground"]
        f = fg_m.faces
        v0, v1, v2 = fg_m.vertices[f[:, 0]], fg_m.vertices[f[:, 1]], fg_m.vertices[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        area_3d = 0.5 * np.linalg.norm(fn, axis=1)
        nz = np.abs(fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-9))
        uv = np.asarray(fg_m.visual.uv, dtype=np.float64)
        u0, u1, u2 = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]
        area_uv = 0.5 * np.abs((u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (u2[:, 0] - u0[:, 0]))
        valid = (area_3d > 1e-9) & (area_uv > 1e-10)
        ratio = np.sqrt(area_3d[valid] / area_uv[valid])
        norm_r = ratio / float(np.median(ratio))
        oblique = nz[valid] < 0.65
        return float(np.percentile(norm_r[oblique], 95)) if np.any(oblique) else float(np.percentile(norm_r, 95))

    s_base = _oblique_stretch(Path(res_no_obl.files["glb"]))
    s_fixed = _oblique_stretch(Path(res_obl.files["glb"]))
    assert s_fixed < s_base, f"Expected oblique stretch reduction ({s_fixed:.3f} vs {s_base:.3f})"


# ---------------------------------------------------------------------------
# 3. Ear-Rim Stabilization & Full 360° Closed-Volume Back-Shell Synthesis
# ---------------------------------------------------------------------------


def test_ear_protrusion_detection_and_full_360_watertight_shell(tmp_path: Path) -> None:
    rgb, depth, fg = _make_turned_portrait(192, 192)
    ear_w = detect_ear_protrusion_mask(fg >= 0.5)
    assert ear_w.shape == fg.shape
    assert float(ear_w.max()) > 0.35, "Expected lateral ear protrusion to be detected"

    builder = MeshBuilder()
    res_360 = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=96,
        output_dir=tmp_path / "ldm_360",
        job_id="ldm_360",
        export_formats=("glb", "obj", "ply"),
        oblique_synthesis=True,
        full_360=True,
    )
    assert res_360.full_360 is True
    assert res_360.reconstructed_with == "layered-depth-mesh-360"
    assert "albedo_fg_back" in res_360.files

    scene = trimesh.load(str(res_360.files["glb"]), force="scene")
    assert "foreground" in scene.geometry
    assert "foreground_back" in scene.geometry
    assert "background" in scene.geometry

    # Combine front + back foreground shells and merge coincident boundary XYZ positions -> MUST be watertight!
    combined_raw = trimesh.util.concatenate([scene.geometry["foreground"], scene.geometry["foreground_back"]])
    combined_fg = trimesh.Trimesh(vertices=combined_raw.vertices, faces=combined_raw.faces, process=True)
    assert combined_fg.is_watertight, "Closed 360° foreground shell must be geometrically watertight!"
    assert combined_fg.is_winding_consistent

    # Verify coherent non-Janus back texture (no bright white eye sclera bleeding onto rear head!)
    from PIL import Image as _PILImage

    with _PILImage.open(res_360.files["albedo_fg_back"]) as back_im:
        back_arr = np.asarray(back_im.convert("RGB"), dtype=np.float32)
    bh_t, bw_t = back_arr.shape[:2]
    rear_head_patch = back_arr[int(bh_t * 0.22) : int(bh_t * 0.50), int(bw_t * 0.38) : int(bw_t * 0.62)]
    assert float(rear_head_patch.mean()) < 110.0, f"Rear head texture looks too bright / Janus-contaminated ({rear_head_patch.mean():.1f})"

    # Also test isolated foreground 360° mode
    res_iso_360 = builder.build(
        rgb,
        depth,
        mask=fg,
        max_grid=80,
        output_dir=tmp_path / "iso_360",
        job_id="iso_360",
        export_formats=("glb",),
        full_360=True,
    )
    assert res_iso_360.full_360 is True
    assert res_iso_360.reconstructed_with == "isolated-360-mesh"
    iso_scene = trimesh.load(str(res_iso_360.files["glb"]), force="scene")
    combined_iso_raw = trimesh.util.concatenate([iso_scene.geometry["foreground"], iso_scene.geometry["foreground_back"]])
    combined_iso = trimesh.Trimesh(vertices=combined_iso_raw.vertices, faces=combined_iso_raw.faces, process=True)
    assert combined_iso.is_watertight
    assert combined_iso.is_winding_consistent


# ---------------------------------------------------------------------------
# 4. Native AMD XDNA 2 VitisAI NPU Quantization Profiles & API/Edge Wiring
# ---------------------------------------------------------------------------


def test_xdna2_profiles_vaip_config_and_provider_options(tmp_path: Path) -> None:
    profiles = list_xdna2_profiles()
    names = {p["name"] for p in profiles}
    assert {"xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16", "fp16_dml"}.issubset(names)

    prof = get_xdna2_profile("xdna2_int8_a16w8")
    assert prof.target == "XDNA2"
    assert prof.activation_dtype == "uint16"
    assert prof.weight_dtype == "int8"

    vaip_path = generate_vaip_config(prof, tmp_path / "vaip_cache")
    assert vaip_path.is_file()
    vaip_json = json.loads(vaip_path.read_text(encoding="utf-8"))
    assert vaip_json["target"] == "XDNA2"
    assert vaip_json["passes"][1]["vaiml_config"]["precision_mode"] == "A16W8_QDQ"

    # Mock VitisAIExecutionProvider availability & verify profile-scoped options + free-dim overrides
    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "VitisAIExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        providers, _ = select_onnx_providers(
            cache_dir=tmp_path / "vcache",
            xdna2_profile="xdna2_bf16",
        )
        providers_int8, _ = select_onnx_providers(
            cache_dir=tmp_path / "vcache_int8",
            xdna2_profile="xdna2_int8_a16w8",
        )
    assert providers[0][0] == "VitisAIExecutionProvider"
    v_opts = providers[0][1]
    assert v_opts["target"] == "VAIML"
    assert "xdna2_bf16" in v_opts["cacheKey"]
    assert Path(v_opts["config_file"]).is_file()
    assert providers_int8[0][0] == "VitisAIExecutionProvider"
    assert providers_int8[0][1]["target"] == "X2"

    # Dry-run quantization manifest generation + BF16 native non-INT8 path + calibration reader
    dummy_onnx = tmp_path / "base.onnx"
    dummy_onnx.write_bytes(b"FAKE_ONNX" * 256)
    q_res = quantize_onnx_for_xdna2(
        dummy_onnx,
        tmp_path / "out" / "quant_a16w8.onnx",
        profile_name="xdna2_int8_a16w8",
        dry_run=True,
    )
    assert Path(q_res["vaip_config"]).is_file()
    assert Path(q_res["manifest_path"]).is_file()

    # BF16 profile must never route through INT8 quantizer
    q_bf16 = quantize_onnx_for_xdna2(
        dummy_onnx,
        tmp_path / "out" / "model_bf16.onnx",
        profile_name="xdna2_bf16",
        dry_run=False,
    )
    assert q_bf16["quantized"] is True
    assert "bf16" in q_bf16["quantizer_backend"]
    assert Path(q_bf16["output_model"]).is_file()

    # CalibrationDataReader produces valid NCHW float32 calibration samples
    reader = XDNA2CalibrationDataReader("pixel_values", input_hw=(64, 64), num_synthetic=2)
    s1 = reader.get_next()
    s2 = reader.get_next()
    assert s1 is not None and s1["pixel_values"].shape == (1, 3, 64, 64)
    assert s2 is not None and reader.get_next() is None
    reader.rewind()
    assert reader.get_next() is not None


def test_edge_health_and_api_npu_profiles_endpoint(tmp_path: Path) -> None:
    edge_app = create_edge_app(models_dir=tmp_path, npu_profile="xdna2_int8_a16w8")
    with TestClient(edge_app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["npu_profile"] == "xdna2_int8_a16w8"
        assert "xdna2_bf16" in body["supported_npu_profiles"]

    main_app = create_app(start_background_tasks=False)
    with TestClient(main_app) as client:
        r2 = client.get("/api/v1/npu/profiles")
        assert r2.status_code == 200
        payload = r2.json()
        assert "environment" in payload
        assert len(payload["profiles"]) >= 4


# ---------------------------------------------------------------------------
# 5. Real-Photo Discontinuity Purification & Unobstructed 360° Orbits
# ---------------------------------------------------------------------------


def test_depth_purified_foreground_preserves_bg_holes_and_prunes_tendrils() -> None:
    """Verify background-depth through-holes (e.g. ponytail-neck gap, chair webbing)
    stay open while genuine foreground matte dropouts are filled, recessed thin
    tendrils (chair rails) are pruned, and primary_only drops corner clutter."""
    from ternary_ai.ai.mesh_builder import (
        _extract_clean_foreground_mask,
        compute_ternary_discontinuity_mask,
    )

    h, w = 160, 128
    depth = np.full((h, w), 0.15, dtype=np.float32)
    matte = np.zeros((h, w), dtype=np.float32)

    # Main subject body (depth ~0.60)
    matte[20:140, 34:86] = 1.0
    depth[20:140, 34:86] = 0.60

    # 1. Background-depth through-hole inside subject (e.g. ponytail-neck gap, depth=0.18!)
    matte[42:54, 68:76] = 0.0
    depth[42:54, 68:76] = 0.18

    # 2. True foreground-depth matte dropout inside subject (depth=0.60!) -> SHOULD be filled!
    matte[80:86, 54:60] = 0.0
    depth[80:86, 54:60] = 0.60

    # 3. Thin recessed chair-rail tendril sticking off right side (4px wide, depth=0.38!)
    matte[68:72, 86:112] = 1.0
    depth[68:72, 86:112] = 0.38

    # 4. Separate corner foreground clutter touching bottom-right border (depth=0.95!)
    matte[122:160, 100:128] = 1.0
    depth[122:160, 100:128] = 0.95

    tern = compute_ternary_discontinuity_mask(depth, threshold=0.06)

    fg_scene, _ = _extract_clean_foreground_mask(
        depth, tern, 0.06, fg_subject_mask=matte, primary_only=False
    )
    assert fg_scene is not None
    # Background through-hole MUST remain open (False)
    assert not fg_scene[48, 72], "Background-depth through-hole was blindly filled!"
    # Foreground-depth dropout MUST be filled (True)
    assert fg_scene[83, 57], "Foreground-depth matte dropout should be filled!"
    # Thin recessed chair-rail tendril MUST be pruned out
    assert not fg_scene[70, 102], "Thin recessed chair-rail tendril was not pruned!"

    # In primary_only (isolated foreground) mode, disconnected corner clutter is also dropped
    fg_iso, _ = _extract_clean_foreground_mask(
        depth, tern, 0.06, fg_subject_mask=matte, primary_only=True
    )
    assert fg_iso is not None
    assert not fg_iso[145, 115], "Disconnected border corner clutter should be dropped in isolated mode!"


def test_full_360_backface_culls_background_sheet(tmp_path: Path) -> None:
    """In full_360 mode, the background sheet must be single-sided (doubleSided=False)
    so orbiting behind the subject (90°–270°) gives a 100% unobstructed 180° back view."""
    rgb, depth, fg = _make_turned_portrait(144, 144)
    builder = MeshBuilder()
    res = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=72,
        output_dir=tmp_path / "bf_360",
        job_id="bf_360",
        export_formats=("glb",),
        full_360=True,
    )
    scene = trimesh.load(str(res.files["glb"]), force="scene")
    assert "background" in scene.geometry
    bg_mat = scene.geometry["background"].visual.material
    assert getattr(bg_mat, "doubleSided", True) is False, (
        "Background material must be single-sided (doubleSided=False) in full_360 mode!"
    )


def test_depth_pro_ultra_tier_registration_and_use_fast_default() -> None:
    """Verify Apple Depth Pro is wired to 'ultra' tier and AutoImageProcessor uses use_fast=True."""
    from ternary_ai.ai.models import MODEL_REGISTRY, QUALITY_TO_HF_MODEL
    from ternary_ai.ai.depth_gpu import GPUDepthEstimator

    assert "depth-pro-hf" in MODEL_REGISTRY
    assert MODEL_REGISTRY["depth-pro-hf"].repo_id == "apple/DepthPro-hf"
    assert QUALITY_TO_HF_MODEL["ultra"] == "depth-pro-hf"

    # Verify GPUDepthEstimator passes use_fast=True to AutoImageProcessor.from_pretrained
    captured_kwargs: dict[str, object] = {}

    class _FakeProc:
        def __call__(self, images, return_tensors="pt"):
            import torch

            return {"pixel_values": torch.zeros((1, 3, 16, 16), dtype=torch.float32)}

    class _FakeOut:
        def __init__(self) -> None:
            import torch

            # HuggingFace DepthProForDepthEstimation emits canonical inverse-depth disparity
            # directly in outputs.predicted_depth (larger = nearer subject, smaller = far background)
            d = torch.full((1, 16, 16), 0.10, dtype=torch.float32)
            d[:, 4:12, 4:12] = 0.85
            self.predicted_depth = d
            self.field_of_view = torch.tensor([48.5], dtype=torch.float32)

    class _FakeDepthProModel:
        def eval(self):
            return self

        def to(self, *args, **kwargs):
            return self

        def __call__(self, **kwargs):
            return _FakeOut()

    def _fake_proc_load(src, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeProc()

    with (
        patch("transformers.AutoImageProcessor.from_pretrained", side_effect=_fake_proc_load),
        patch("transformers.AutoModelForDepthEstimation.from_pretrained", return_value=_FakeDepthProModel()),
    ):
        est = GPUDepthEstimator(device="cpu", local_files_only=True)
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        res = est.estimate(rgb, quality="ultra")

    assert captured_kwargs.get("use_fast") is True
    assert res.model_id == "apple/DepthPro-hf"
    assert res.fov_deg == 48.5
    # Metric 1.2m center MUST invert to higher disparity (~1.0) than 10.0m border (~0.0)!
    assert float(res.depth[16, 16]) > float(res.depth[1, 1]) + 0.5


def test_registry_live_active_task_telemetry() -> None:
    """Verify NodeRegistry tracks live active_task and fires immediate state callbacks."""
    import asyncio
    from ternary_ai.distributed.registry import NodeRegistry

    events: list[tuple[str, str | None]] = []

    async def _cb(node_status) -> None:
        events.append((node_status.node_id, node_status.active_task))

    async def _run() -> None:
        reg = NodeRegistry(on_state_change=_cb)
        await reg.set_node_activity("microdesktop", "BiRefNet Matting (Edge)")
        n = reg.get_node("microdesktop")
        assert n is not None and n.active_task == "BiRefNet Matting (Edge)"
        reg.record_job_completion("microdesktop", 142.5)
        await reg.set_node_activity("microdesktop", None)
        n2 = reg.get_node("microdesktop")
        assert n2 is not None and n2.active_task is None
        assert n2.jobs_completed == 1
        assert n2.avg_inference_ms == 142.5

    asyncio.run(_run())
    assert events == [("microdesktop", "BiRefNet Matting (Edge)"), ("microdesktop", None)]


def test_task_aware_scene_router_decisions() -> None:
    """Verify automatic and explicit task-aware model routing across all SOTA engines."""
    from ternary_ai.ai.models import MODEL_REGISTRY
    from ternary_ai.ai.scene_router import decide_model_routing

    # Verify all SOTA models are registered in MODEL_REGISTRY
    for key in ("depth-v2-base-onnx", "depth-pro-hf", "moge-2-vitl-normal", "hunyuan3d-2mini-turbo"):
        assert key in MODEL_REGISTRY

    # 1. Wide landscape photo (blue sky top + dark green bottom) -> MoGe-2 on High
    land = np.zeros((120, 200, 3), dtype=np.uint8)
    land[:40, :, :] = [110, 175, 240]  # bright blue sky
    land[40:, :, :] = [45, 90, 50]     # terrain
    d_land = decide_model_routing(
        land,
        scene_preset="auto",
        quality="high",
        routing_policy="auto",
        edge_healthy=True,
        moge2_available=True,
        gen3d_available=True,
    )
    assert d_land.detected_scene == "landscape"
    assert d_land.engine == "moge2"

    # 2. Portrait photo (skin-tone center upper crop) -> Apple Depth Pro on High
    port = np.full((160, 120, 3), 40, dtype=np.uint8)
    port[20:95, 30:90, :] = [215, 165, 140]  # clear skin locus
    d_port = decide_model_routing(
        port,
        scene_preset="auto",
        quality="high",
        routing_policy="auto",
        edge_healthy=True,
        moge2_available=True,
        gen3d_available=True,
    )
    assert d_port.detected_scene == "portrait"
    assert d_port.engine == "depth_pro"

    # 3. Full 360° isolated object -> Hunyuan3D-2mini Turbo
    d_360 = decide_model_routing(
        port,
        scene_preset="auto",
        quality="high",
        routing_policy="auto",
        isolate_foreground=True,
        full_360=True,
        edge_healthy=True,
        moge2_available=True,
        gen3d_available=True,
    )
    assert d_360.detected_scene == "object_360"
    assert d_360.engine == "hunyuan3d_360"
    assert d_360.edge_assist is True

    # 4. Balanced multitask auto -> microdesktop Base ONNX offload
    d_bal = decide_model_routing(
        port,
        scene_preset="auto",
        quality="balanced",
        routing_policy="auto",
        edge_healthy=True,
        moge2_available=True,
        gen3d_available=True,
    )
    assert d_bal.engine == "edge_onnx_base"
    assert d_bal.primary_node == "microdesktop"

    # 5. Fast auto -> microdesktop Small ONNX offload
    d_fast = decide_model_routing(
        port,
        scene_preset="auto",
        quality="fast",
        routing_policy="auto",
        edge_healthy=True,
    )
    assert d_fast.engine == "edge_onnx_small"
    assert d_fast.primary_node == "microdesktop"


def test_hunyuan3d_color_projection_and_studio_crop() -> None:
    """Verify Hunyuan3D studio RGBA crop and front/back mesh color projection."""
    import trimesh
    from ternary_ai.ai.gen3d_gpu import _prepare_studio_rgba, _project_photo_colors_onto_mesh

    rgb = np.full((128, 128, 3), 25, dtype=np.uint8)
    rgb[30:98, 35:93, :] = [210, 90, 55]
    alpha = np.zeros((128, 128), dtype=np.float32)
    alpha[30:98, 35:93] = 1.0

    rgba_pil = _prepare_studio_rgba(rgb, alpha, target_size=256)
    assert rgba_pil.size == (256, 256)
    assert rgba_pil.mode == "RGBA"

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    colored = _project_photo_colors_onto_mesh(sphere, rgba_pil)
    assert colored.visual.vertex_colors.shape == (len(colored.vertices), 4)
    assert np.all(np.isfinite(colored.vertices))
    # Front-facing vertices should pick up strong reddish albedo (~210)
    front_idx = np.argmax(colored.vertices[:, 2])
    assert int(colored.visual.vertex_colors[front_idx, 0]) > 140



