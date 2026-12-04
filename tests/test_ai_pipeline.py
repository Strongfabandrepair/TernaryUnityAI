"""Unit and integration tests for ternary_ai.ai (models, depth, segmentation, mesh builder)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import trimesh
from PIL import Image

from ternary_ai.ai import (
    MODEL_REGISTRY,
    DepthResult,
    ForegroundSegmenter,
    GPUDepthEstimator,
    MeshBuilder,
    MeshBuildResult,
    ONNXDepthEstimator,
    compute_pbr_maps,
    compute_sha256,
    list_models,
    normalize_depth,
    select_onnx_providers,
    verify_onnx_model,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCENES_DIR = REPO_ROOT / "examples" / "sample_scenes"


def _make_stepped_scene(h: int = 96, w: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic RGB + stepped depth scene with a sharp foreground/background cliff."""
    rgb = np.full((h, w, 3), [18, 26, 48], dtype=np.uint8)
    depth = np.full((h, w), 0.12, dtype=np.float32)

    # Foreground plateau in the center (depth jump = 0.78 >> 0.08)
    y0, y1 = h // 4, 3 * h // 4
    x0, x1 = w // 4, 3 * w // 4
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    cy, cx = (y0 + y1) * 0.5, (x0 + x1) * 0.5
    rad = np.sqrt(((xx - cx) / (w * 0.25)) ** 2 + ((yy - cy) / (h * 0.25)) ** 2)
    dome = np.clip(1.0 - 0.18 * rad * rad, 0.72, 0.96)

    rgb[y0:y1, x0:x1, 0] = 225
    rgb[y0:y1, x0:x1, 1] = 165
    rgb[y0:y1, x0:x1, 2] = 95
    depth[y0:y1, x0:x1] = dome.astype(np.float32)
    return rgb, depth


def _make_smooth_scene(h: int = 64, w: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Create a completely smooth depth ramp with zero discontinuities."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    depth = (0.3 + 0.4 * (xx / max(w - 1, 1))).astype(np.float32)
    rgb = np.stack(
        [
            (xx / max(w - 1, 1) * 200 + 30).astype(np.uint8),
            (yy / max(h - 1, 1) * 180 + 40).astype(np.uint8),
            np.full((h, w), 140, dtype=np.uint8),
        ],
        axis=-1,
    )
    return rgb, depth


# ---------------------------------------------------------------------------
# 1. Model Registry & Verification
# ---------------------------------------------------------------------------


def test_model_registry_and_list_models(tmp_path: Path) -> None:
    expected_keys = {
        "depth-v2-small-onnx",
        "depth-v2-small-hf",
        "depth-v2-base-hf",
        "depth-v2-large-hf",
        "birefnet-onnx",
    }
    assert expected_keys.issubset(set(MODEL_REGISTRY.keys()))

    listed = list_models(tmp_path)
    by_key = {m["key"]: m for m in listed}
    assert all(not by_key[k]["cached"] for k in expected_keys)

    # Place a valid-sized dummy ONNX file in the expected cache path
    cached_file = tmp_path / "depth-v2-small-onnx" / "onnx" / "model_fp16.onnx"
    cached_file.parent.mkdir(parents=True, exist_ok=True)
    cached_file.write_bytes(b"0" * 4096)

    listed_after = {m["key"]: m for m in list_models(tmp_path)}
    assert listed_after["depth-v2-small-onnx"]["cached"] is True
    assert listed_after["depth-v2-small-onnx"]["local_path"] == str(cached_file)

    digest = compute_sha256(cached_file)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def test_verify_onnx_model_error_handling_and_dynamic_mock(tmp_path: Path) -> None:
    missing = verify_onnx_model(tmp_path / "does_not_exist.onnx")
    assert missing["valid"] is False
    assert missing["exists"] is False

    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    empty_res = verify_onnx_model(empty)
    assert empty_res["valid"] is False

    # Verify dynamic shape/dtype inspection and provider-accurate dummy inference
    fake_model = tmp_path / "tiny_fp16.onnx"
    fake_model.write_bytes(b"ONNX_FAKE_PAYLOAD" * 128)

    fake_inp = SimpleNamespace(name="pixel_values", shape=["batch", 3, 224, 224], type="tensor(float16)")
    fake_out = SimpleNamespace(name="predicted_depth", shape=["batch", 224, 224], type="tensor(float16)")
    fake_session = MagicMock()
    fake_session.get_providers.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
    fake_session.get_inputs.return_value = [fake_inp]
    fake_session.get_outputs.return_value = [fake_out]

    seen_feed: dict[str, np.ndarray] = {}

    def _fake_run(_out_names, feed):
        seen_feed.update(feed)
        return [np.ones((1, 224, 224), dtype=np.float16)]

    fake_session.run.side_effect = _fake_run

    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = ["DmlExecutionProvider", "CPUExecutionProvider"]
    fake_ort.SessionOptions.return_value = MagicMock()
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 99
    fake_ort.InferenceSession.return_value = fake_session

    with patch.dict("sys.modules", {"onnxruntime": fake_ort, "onnx": None}):
        res = verify_onnx_model(fake_model, run_dummy_inference=True)

    assert res["valid"] is True
    assert res["dummy_inference_ok"] is True
    assert res["active_provider"] == "DmlExecutionProvider"
    assert res["output_shapes"] == {"predicted_depth": [1, 224, 224]}
    assert seen_feed["pixel_values"].shape == (1, 3, 224, 224)
    assert seen_feed["pixel_values"].dtype == np.float16


# ---------------------------------------------------------------------------
# 2. MeshBuilder (GLB, OBJ+MTL, PLY, Ternary Discontinuity Culling, PBR Maps)
# ---------------------------------------------------------------------------


def test_mesh_builder_exports_and_discontinuity_culling(tmp_path: Path) -> None:
    rgb, stepped_depth = _make_stepped_scene(96, 128)
    builder = MeshBuilder()

    stepped_res = builder.build(
        rgb,
        stepped_depth,
        depth_scale=1.5,
        fov_deg=55.0,
        max_grid=64,
        discontinuity_threshold=0.08,
        smooth_iters=2,
        output_dir=tmp_path / "stepped",
        job_id="job_stepped",
        export_formats=("glb", "obj", "ply"),
    )

    assert isinstance(stepped_res, MeshBuildResult)
    assert stepped_res.vertex_count > 100
    assert stepped_res.face_count > 100
    # Sharp foreground/background cliff MUST trigger triangle culling!
    assert stepped_res.culled_faces > 50
    assert stepped_res.discontinuity_ratio > 0.0

    # 1. Verify GLB magic header & trimesh reload
    glb_path = Path(stepped_res.files["glb"])
    assert glb_path.is_file()
    raw_glb = glb_path.read_bytes()
    assert raw_glb[:4] == b"glTF"
    reloaded_glb = trimesh.load(glb_path, force="mesh")
    assert len(reloaded_glb.vertices) == stepped_res.vertex_count
    assert len(reloaded_glb.faces) == stepped_res.face_count

    # 2. Verify OBJ + MTL
    obj_path = Path(stepped_res.files["obj"])
    mtl_path = Path(stepped_res.files["mtl"])
    assert obj_path.is_file() and mtl_path.is_file()
    obj_text = obj_path.read_text(encoding="utf-8")
    mtl_text = mtl_path.read_text(encoding="utf-8")
    assert f"mtllib {mtl_path.name}" in obj_text
    assert "\nv " in obj_text and "\nvt " in obj_text and "\nvn " in obj_text and "\nf " in obj_text
    assert "map_Kd albedo.png" in mtl_text
    assert "normal_map.png" in mtl_text

    # 3. Verify PLY reload
    ply_path = Path(stepped_res.files["ply"])
    assert ply_path.is_file()
    reloaded_ply = trimesh.load(ply_path, force="mesh")
    assert len(reloaded_ply.vertices) == stepped_res.vertex_count
    assert len(reloaded_ply.faces) == stepped_res.face_count

    # 4. Verify all preview & PBR textures
    for key in ("albedo", "depth_colormap", "normal_map", "ternary_mask", "ao_map", "roughness_map"):
        p = Path(stepped_res.files[key])
        assert p.is_file(), f"Missing preview asset: {key}"
        with Image.open(p) as im:
            assert im.size == (128, 96)

    # 5. Smooth ramp should cull 0 triangles
    smooth_rgb, smooth_depth = _make_smooth_scene(64, 64)
    smooth_res = builder.build(
        smooth_rgb,
        smooth_depth,
        max_grid=48,
        discontinuity_threshold=0.08,
        smooth_iters=1,
        output_dir=tmp_path / "smooth",
        job_id="job_smooth",
        export_formats=("glb",),
    )
    assert smooth_res.culled_faces == 0


def test_mesh_builder_with_foreground_mask(tmp_path: Path) -> None:
    rgb, depth = _make_stepped_scene(96, 128)
    mask = (depth > 0.5).astype(np.float32)

    builder = MeshBuilder()
    unmasked = builder.build(
        rgb,
        depth,
        max_grid=48,
        output_dir=tmp_path / "unmasked",
        job_id="unmasked",
        export_formats=("glb",),
    )
    masked = builder.build(
        rgb,
        depth,
        mask=mask,
        max_grid=48,
        output_dir=tmp_path / "masked",
        job_id="masked",
        export_formats=("glb",),
    )
    assert masked.face_count < unmasked.face_count
    with Image.open(masked.files["albedo"]) as im:
        assert im.mode == "RGBA"


def test_mesh_builder_and_segmenter_fresh_install_cpu_fallback(tmp_path: Path) -> None:
    """Verify clean zero-crash fallback on a fresh CPU-only machine with no RMBG/LaMa/BiRefNet cached."""
    rgb, depth = _make_stepped_scene(96, 128)
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("ternary_ai.ai.mesh_builder.default_models_dir", return_value=empty_models),
    ):
        seg = ForegroundSegmenter(models_dir=empty_models, use_onnx=True, auto_download=False)
        alpha, ms, backend = seg.segment(rgb, depth=depth)
        assert alpha.shape == (96, 128)
        assert backend == "depth-saliency-fallback"
        assert ms >= 0.0

        builder = MeshBuilder()
        res = builder.build(
            rgb,
            depth,
            fg_subject_mask=alpha,
            max_grid=64,
            output_dir=tmp_path / "fresh_cpu_out",
            job_id="fresh_cpu",
            export_formats=("glb", "obj", "ply"),
        )
        assert res.vertex_count > 100
        assert res.face_count > 100
        assert Path(res.files["glb"]).read_bytes()[:4] == b"glTF"


def test_compute_pbr_maps_shapes_and_ranges() -> None:
    rgb, depth = _make_stepped_scene(64, 80)
    normal_rgb, ao_u8, rough_u8 = compute_pbr_maps(rgb, depth)
    assert normal_rgb.shape == (64, 80, 3) and normal_rgb.dtype == np.uint8
    assert ao_u8.shape == (64, 80) and ao_u8.dtype == np.uint8
    assert rough_u8.shape == (64, 80) and rough_u8.dtype == np.uint8
    # Flat zones should have predominantly +Z normal (blue channel > 180)
    assert float(normal_rgb[:, :, 2].mean()) > 180.0


# ---------------------------------------------------------------------------
# 3. ForegroundSegmenter (Fallback & Optional BiRefNet ONNX)
# ---------------------------------------------------------------------------


def test_foreground_segmenter_fallbacks() -> None:
    rgb, depth = _make_stepped_scene(120, 160)
    seg = ForegroundSegmenter(use_onnx=False)

    alpha_depth, ms_depth, backend_depth = seg.segment(rgb, depth=depth)
    assert alpha_depth.shape == (120, 160)
    assert alpha_depth.dtype == np.float32
    assert 0.0 <= float(alpha_depth.min()) <= float(alpha_depth.max()) <= 1.0
    assert ms_depth >= 0.0
    assert backend_depth == "depth-saliency-fallback"
    # Center foreground must score dramatically higher than outer border
    center_mean = float(alpha_depth[40:80, 55:105].mean())
    border_mean = float(alpha_depth[:12, :].mean())
    assert center_mean > border_mean + 0.35

    alpha_sal, ms_sal, backend_sal = seg.segment(rgb, depth=None)
    assert alpha_sal.shape == (120, 160)
    assert alpha_sal.dtype == np.float32
    assert ms_sal >= 0.0
    assert backend_sal == "saliency-fallback"
    assert float(alpha_sal[40:80, 55:105].mean()) > float(alpha_sal[:12, :].mean()) + 0.25


# ---------------------------------------------------------------------------
# 4. ONNXDepthEstimator (Provider Priority & Dynamic Input Inspection)
# ---------------------------------------------------------------------------


def test_onnx_provider_priority_selection(tmp_path: Path) -> None:
    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "CPUExecutionProvider",
        "DmlExecutionProvider",
        "VitisAIExecutionProvider",
    ]
    with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        providers, available = select_onnx_providers(cache_dir=tmp_path / "vitis_cache")

    assert "VitisAIExecutionProvider" in available
    # VitisAI must be first, with cacheDir option; DirectML second; CPU third
    assert isinstance(providers[0], tuple)
    assert providers[0][0] == "VitisAIExecutionProvider"
    assert "cacheDir" in providers[0][1]
    assert isinstance(providers[1], tuple) and providers[1][0] == "DmlExecutionProvider"
    assert providers[2] == "CPUExecutionProvider"


def test_onnx_depth_estimator_dynamic_shape_and_inference(tmp_path: Path) -> None:
    dummy_model = tmp_path / "depth_small.onnx"
    dummy_model.write_bytes(b"ONNX" * 512)

    fake_inp = SimpleNamespace(name="image", shape=[1, 3, 252, 252], type="tensor(float16)")
    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [fake_inp]
    fake_session.get_providers.return_value = ["VitisAIExecutionProvider", "CPUExecutionProvider"]

    captured: dict[str, np.ndarray] = {}

    def _run(_outs, feed):
        captured.update(feed)
        yy, xx = np.mgrid[0:252, 0:252].astype(np.float32)
        return [(yy + xx)[None, ...]]

    fake_session.run.side_effect = _run

    fake_ort = MagicMock()
    fake_ort.get_available_providers.return_value = [
        "VitisAIExecutionProvider",
        "CPUExecutionProvider",
    ]
    fake_ort.SessionOptions.return_value = MagicMock()
    fake_ort.GraphOptimizationLevel.ORT_ENABLE_ALL = 99
    fake_ort.InferenceSession.return_value = fake_session

    rgb, _ = _make_stepped_scene(180, 240)
    with patch.dict("sys.modules", {"onnxruntime": fake_ort}):
        est = ONNXDepthEstimator(model_path=dummy_model, cache_dir=tmp_path / "vcache")
        result = est.estimate(rgb)

    assert isinstance(result, DepthResult)
    assert est.active_provider == "VitisAIExecutionProvider"
    assert est.input_size == (252, 252)
    assert captured["image"].shape == (1, 3, 252, 252)
    assert captured["image"].dtype == np.float16
    assert result.depth.shape == (180, 240)
    assert result.depth.dtype == np.float32
    assert 0.0 <= float(result.depth.min()) <= float(result.depth.max()) <= 1.0
    assert result.backend == "onnx-vitisai"
    assert result.input_shape == (180, 240)


# ---------------------------------------------------------------------------
# 5. GPUDepthEstimator (Lazy Loading, CPU Fallback, Tier Switching & VRAM Mgmt)
# ---------------------------------------------------------------------------


def test_gpu_depth_estimator_cpu_fallback_and_tier_switch(tmp_path: Path) -> None:
    import torch

    class _FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((1, 3, 28, 28), dtype=torch.float32)}

    class _FakeModel:
        def __init__(self, bias: float) -> None:
            self.bias = bias
            self.device = "cpu"

        def eval(self):
            return self

        def to(self, device=None, dtype=None):
            if device is not None:
                self.device = str(device)
            return self

        def __call__(self, pixel_values):
            b, _, h, w = pixel_values.shape
            grad = torch.linspace(0.0, 1.0, steps=h * w, device=pixel_values.device).view(1, h, w)
            return SimpleNamespace(predicted_depth=grad + self.bias)

    loaded_sources: list[str] = []

    def _fake_from_pretrained_model(source, **kwargs):
        loaded_sources.append(source)
        return _FakeModel(bias=float(len(loaded_sources)))

    rgb, _ = _make_stepped_scene(90, 120)

    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("transformers.AutoImageProcessor.from_pretrained", return_value=_FakeProcessor()),
        patch("transformers.AutoModelForDepthEstimation.from_pretrained", side_effect=_fake_from_pretrained_model),
    ):
        est = GPUDepthEstimator(models_dir=tmp_path, device="cuda")
        assert est.is_loaded is False
        assert est.device == "cpu"  # automatic fallback when CUDA unavailable

        r_fast = est.estimate(rgb, quality="fast")
        assert isinstance(r_fast, DepthResult)
        assert r_fast.depth.shape == (90, 120)
        assert r_fast.depth.dtype == np.float32
        assert r_fast.backend == "pytorch-cpu"
        assert r_fast.device == "cpu"
        assert est.active_quality == "fast"
        assert "Depth-Anything-V2-Small-hf" in r_fast.model_id

        # Switching to high tier should unload previous model & load Large
        r_high = est.estimate(rgb, quality="high")
        assert est.active_quality == "high"
        assert "Depth-Anything-V2-Large-hf" in r_high.model_id
        assert len(loaded_sources) == 2

        est.unload()
        assert est.is_loaded is False


# ---------------------------------------------------------------------------
# 6. Built-in Sample Scenes & Normalization Utilities
# ---------------------------------------------------------------------------


def test_normalize_depth_edge_cases() -> None:
    flat = np.full((16, 16), 5.0, dtype=np.float32)
    out = normalize_depth(flat)
    assert out.shape == (16, 16) and float(out.max()) == 0.0

    with_nan = np.array([[0.0, np.nan], [2.0, np.inf]], dtype=np.float32)
    clean = normalize_depth(with_nan)
    assert np.all(np.isfinite(clean))
    assert float(clean.min()) == 0.0 and float(clean.max()) == 1.0


@pytest.mark.parametrize(
    "filename",
    ["studio_sculpture.png", "cyber_archway.png", "mountain_vista.png"],
)
def test_sample_scenes_present_and_valid(filename: str) -> None:
    path = SAMPLE_SCENES_DIR / filename
    assert path.is_file(), f"Missing built-in sample scene: {path}"
    with Image.open(path) as im:
        assert im.mode == "RGB"
        assert im.size == (1024, 768)
        arr = np.asarray(im, dtype=np.float32)
        assert float(arr.std()) > 20.0, f"Sample scene {filename} looks blank/flat"
