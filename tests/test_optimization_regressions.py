"""Regression tests for Iteration 1 VRAM lifecycle, continuity, codec, and routing fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.mesh_metrics import analyze_glb_continuity
from ternary_ai.ai.mesh_builder import MeshBuilder
from ternary_ai.ai.scene_router import decide_model_routing
from ternary_ai.distributed.registry import NodeRegistry
from ternary_ai.distributed.scheduler import _cap_working_rgb
from ternary_ai.ternary_core.quantizer import decode_depth_ternary, encode_depth_ternary


def test_cap_working_rgb_preserves_small_and_caps_oversized() -> None:
    small = np.zeros((480, 640, 3), dtype=np.uint8)
    out_small, raw_small = _cap_working_rgb(small, "high")
    assert out_small.shape == (480, 640, 3)
    assert raw_small is None

    large = np.zeros((4032, 3024, 3), dtype=np.uint8)
    out_high, raw_high = _cap_working_rgb(large, "high")
    assert max(out_high.shape[:2]) == 1536
    assert min(out_high.shape[:2]) == 1152
    assert raw_high is not None and len(raw_high) > 100

    out_fast, raw_fast = _cap_working_rgb(large, "fast")
    assert max(out_fast.shape[:2]) == 768
    assert raw_fast is not None


@pytest.mark.asyncio
async def test_registry_parses_npu_profile_and_syncs_remote_jobs() -> None:
    reg = NodeRegistry(edge_host_tailscale="microdesktop", edge_port=8091)
    try:
        payload = {
            "hostname": "MICRODESKTOP",
            "platform": "Windows",
            "cpu_percent": 12.0,
            "cpu_cores_physical": 12,
            "cpu_cores_logical": 24,
            "ram_used_gb": 8.0,
            "ram_total_gb": 16.0,
            "ram_percent": 50.0,
            "gpu_available": False,
            "onnx_providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
            "active_onnx_provider": "DmlExecutionProvider",
            "npu_profile": "fp16_dml",
            "xdna2_ready": False,
            "uptime_s": 100.0,
            "loaded_models": ["foreground-segmenter"],
            "jobs_completed": 7,
            "last_inference_ms": 80.0,
        }
        status = await reg.record_remote_success(
            "microdesktop",
            endpoint="http://microdesktop:8091",
            rtt_ms=25.0,
            health_payload=payload,
        )
        assert status.metrics.npu_profile == "fp16_dml"
        assert status.metrics.xdna2_ready is False
        assert status.jobs_completed == 7
        assert status.avg_inference_ms == pytest.approx(80.0, rel=1e-3)
        assert "fp16_dml" in status.hardware_label

        payload_xdna = {
            **payload,
            "onnx_providers": ["VitisAIExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
            "active_onnx_provider": "DmlExecutionProvider",
            "xdna2_ready": True,
            "vitisai_available": True,
            "jobs_completed": 8,
        }
        status2 = await reg.record_remote_success(
            "microdesktop",
            endpoint="http://microdesktop:8091",
            rtt_ms=22.0,
            health_payload=payload_xdna,
        )
        assert status2.metrics.xdna2_ready is True
        assert "XDNA2 Ready" in status2.hardware_label
    finally:
        await reg.stop()


def test_routing_decision_reason_truthfulness() -> None:
    img = np.full((128, 192, 3), 120, dtype=np.uint8)
    dec_landscape = decide_model_routing(
        img,
        scene_preset="landscape",
        quality="high",
        routing_policy="auto",
        isolate_foreground=False,
        edge_healthy=True,
        moge2_available=True,
    )
    assert dec_landscape.engine == "moge2"
    assert dec_landscape.edge_assist is False
    assert "microdesktop" not in dec_landscape.reason

    dec_portrait = decide_model_routing(
        img,
        scene_preset="portrait",
        quality="high",
        routing_policy="auto",
        isolate_foreground=False,
        edge_healthy=True,
        moge2_available=True,
    )
    assert dec_portrait.engine == "depth_pro"
    assert dec_portrait.edge_assist is True
    assert "microdesktop" in dec_portrait.reason


def test_mesh_builder_prunes_corner_island_and_blocks_bg_pullthrough(tmp_path: Path) -> None:
    h, w = 144, 144
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.full((h, w, 3), [70, 90, 60], dtype=np.uint8)
    depth = np.full((h, w), 0.18, dtype=np.float32)
    fg = np.zeros((h, w), dtype=np.float32)

    # Primary centered subject
    dist_main = np.sqrt(((xx - 70.0) / 28.0) ** 2 + ((yy - 68.0) / 42.0) ** 2)
    main_mask = dist_main <= 1.0
    rgb[main_mask] = [210, 175, 145]
    depth[main_mask] = 0.72 + 0.18 * np.sqrt(np.maximum(0.0, 1.0 - dist_main[main_mask] ** 2))
    fg[main_mask] = 1.0

    # Incidental border corner island (like a lawn chair corner)
    corner_mask = (xx >= 112.0) & (yy >= 108.0)
    rgb[corner_mask] = [40, 110, 80]
    depth[corner_mask] = 0.88
    fg[corner_mask] = 1.0

    # Near ground plane in background bottom strip
    depth[~(main_mask | corner_mask) & (yy > 110)] = 0.48

    builder = MeshBuilder()
    res = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=96,
        output_dir=tmp_path / "portrait_clean",
        job_id="portrait_clean",
        export_formats=("glb",),
        user_selected_mask=False,
    )
    stats = analyze_glb_continuity(Path(res.files["glb"]), is_portrait_or_isolated=True)
    assert stats["largest_component_ratio"] >= 0.98
    assert stats["fg_components"] == 1
    assert stats["bg_pullthrough_ratio"] == pytest.approx(0.0, abs=1e-4)


def test_lloyd_max_ternary_codec_ecc_roundtrip() -> None:
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    # Realistic scene depth: slow background gradient + smooth central subject
    smooth_depth = np.clip(
        0.18 + 0.06 * (yy / 256.0) + 0.58 * np.exp(-(((xx - 128.0) / 56.0) ** 2 + ((yy - 128.0) / 72.0) ** 2)),
        0.0,
        1.0,
    )
    enc = encode_depth_ternary(smooth_depth, use_ecc=True, tile_size=32)
    assert enc["psnr_db"] >= 28.0
    dec = decode_depth_ternary(enc)
    assert dec.shape == smooth_depth.shape


def test_prune_disconnected_mesh_shards_splits_bowtie_vertex() -> None:
    import trimesh
    from ternary_ai.ai.mesh_builder import _prune_disconnected_mesh_shards

    # Main 4x4 quad grid (18 faces) using vertices 0..15, pinched at vertex 15 to a 2-face bowtie shard
    main_faces = []
    verts_list = [[float(c), float(r), 0.0] for r in range(4) for c in range(4)]
    for r in range(3):
        for c in range(3):
            v00 = r * 4 + c
            v01 = v00 + 1
            v10 = v00 + 4
            v11 = v10 + 1
            main_faces.append([v00, v10, v01])
            main_faces.append([v01, v10, v11])

    # Shard touching ONLY at vertex 15 (bowtie pinch)
    verts_list.extend([[4.0, 3.0, 0.0], [3.0, 4.0, 0.0], [4.0, 4.0, 0.0]])
    shard_faces = [[15, 16, 17], [16, 18, 17]]
    all_faces = np.array(main_faces + shard_faces, dtype=np.int32)
    all_verts = np.array(verts_list, dtype=np.float32)
    uvs = np.zeros((len(all_verts), 2), dtype=np.float32)
    cols = np.full((len(all_verts), 3), 200, dtype=np.uint8)
    used = np.arange(len(all_verts), dtype=np.int32)

    v_out, f_out, _, _, _, _, used_out = _prune_disconnected_mesh_shards(
        all_verts, all_faces, uvs, cols, used_indices=used, primary_only=True
    )
    assert len(f_out) == 18
    assert used_out is not None and len(used_out) == len(v_out) == 16
    tm = trimesh.Trimesh(vertices=v_out, faces=f_out, process=False)
    assert len(tm.split(only_watertight=False)) == 1


def test_depth_gpu_and_moge2_offload_to_cpu_methods() -> None:
    from ternary_ai.ai.depth_gpu import GPUDepthEstimator
    from ternary_ai.ai.moge_gpu import MoGe2Estimator

    gpu_est = GPUDepthEstimator()
    moge_est = MoGe2Estimator()
    gpu_est.offload_to_cpu()
    moge_est.offload_to_cpu()
    assert gpu_est.is_loaded is False


def test_background_lipschitz_slope_and_outdoor_portrait_stretch(tmp_path: Path) -> None:
    from ternary_ai.ai.mesh_builder import _enforce_background_lipschitz_slope_2d

    # Steep bimodal step across horizon row 64
    h, w = 128, 128
    z_step = np.full((h, w), 2.8, dtype=np.float32)
    z_step[64:, :] = 1.6
    floor = np.full((h, w), 1.55, dtype=np.float32)
    z_smooth = _enforce_background_lipschitz_slope_2d(
        z_step, focal=120.0, max_slope_world=1.05, z_floor_grid=floor, passes=3
    )
    assert float(z_smooth.min()) >= 1.55 - 1e-5
    row_diffs = np.abs(np.diff(z_smooth, axis=0))
    assert float(row_diffs.max()) < float(np.abs(np.diff(z_step, axis=0)).max()) * 0.25

    # End-to-end bimodal outdoor portrait backdrop in MeshBuilder -> low stretch, 0 pullthrough
    yy, xx = np.mgrid[0:160, 0:120].astype(np.float32)
    rgb = np.full((160, 120, 3), [130, 165, 200], dtype=np.uint8)
    rgb[95:, :, :] = [80, 110, 65]  # grass near ground
    depth = np.full((160, 120), 0.08, dtype=np.float32)  # distant sky/horizon
    depth[95:, :] = 0.42  # close foreground lawn
    dist = np.sqrt(((xx - 60.0) / 24.0) ** 2 + ((yy - 76.0) / 48.0) ** 2)
    fg = (dist <= 1.0).astype(np.float32)
    rgb[fg > 0.5] = [210, 170, 145]
    depth[fg > 0.5] = 0.72 + 0.16 * np.sqrt(np.maximum(0.0, 1.0 - dist[fg > 0.5] ** 2))

    builder = MeshBuilder()
    res = builder.build(
        rgb,
        depth,
        fg_subject_mask=fg,
        max_grid=96,
        output_dir=tmp_path / "outdoor_portrait",
        job_id="outdoor_portrait",
        export_formats=("glb",),
    )
    stats = analyze_glb_continuity(Path(res.files["glb"]), is_portrait_or_isolated=True)
    bg_stats = stats["parts"]["background"]
    assert bg_stats["edge_stretch_ratio"] < 0.004
    assert stats["depth_jump_spikes"] == 0.0
    assert stats["bg_pullthrough_ratio"] == pytest.approx(0.0, abs=1e-4)


def test_fast_portrait_and_low_vram_guard_routing() -> None:
    img = np.full((160, 120, 3), 80, dtype=np.uint8)
    dec_default = decide_model_routing(
        img,
        scene_preset="portrait",
        quality="high",
        routing_policy="auto",
        edge_healthy=True,
        depth_pro_available=True,
        fast_portrait=False,
        low_vram_guard=False,
    )
    assert dec_default.engine == "depth_pro"

    dec_fast_p = decide_model_routing(
        img,
        scene_preset="portrait",
        quality="high",
        routing_policy="auto",
        edge_healthy=True,
        depth_pro_available=True,
        fast_portrait=True,
    )
    assert dec_fast_p.engine == "depth_v2_gpu"
    assert "Depth-Anything-V2-Large" in dec_fast_p.model_label
    assert "fast-portrait" in dec_fast_p.reason
    assert dec_fast_p.edge_assist is True

    dec_low_vram = decide_model_routing(
        img,
        scene_preset="portrait",
        quality="ultra",
        routing_policy="auto",
        edge_healthy=False,
        depth_pro_available=True,
        low_vram_guard=True,
    )
    assert dec_low_vram.engine == "depth_v2_gpu"
    assert "low-VRAM" in dec_low_vram.reason


def test_depth_pro_streamable_helper() -> None:
    from types import SimpleNamespace
    from ternary_ai.ai.depth_gpu import _is_streamable_depth_pro

    assert _is_streamable_depth_pro(object()) is False
    streamable = SimpleNamespace(
        depth_pro=SimpleNamespace(
            encoder=SimpleNamespace(patch_encoder=object(), image_encoder=object()),
            neck=object(),
        ),
        fusion_stage=object(),
        head=object(),
    )
    assert _is_streamable_depth_pro(streamable) is True


def test_xdna2_stx_discovery_and_onnx_family_selection(tmp_path: Path) -> None:
    from unittest.mock import patch
    from ternary_ai.ai.depth_onnx import _is_xdna2_compatible_model, _resolve_family_candidate_keys
    from ternary_ai.ai.segmentation import ForegroundSegmenter
    from ternary_ai.ai.xdna2_npu import _discover_ryzen_ai_paths, get_xdna2_profile

    # Phoenix XDNA 1 xclbin must NEVER be selected as XDNA 2 firmware
    fake_rai = tmp_path / "RyzenAI" / "1.6.1"
    phx_xclbin = fake_rai / "voe-4.0-win_amd64" / "xclbins" / "phoenix" / "1x4.xclbin"
    phx_xclbin.parent.mkdir(parents=True)
    phx_xclbin.write_bytes(b"XCLBIN")
    vaip = fake_rai / "voe-4.0-win_amd64" / "vaip_config.json"
    vaip.write_text("{}", encoding="utf-8")

    with patch.dict(
        "os.environ",
        {"RYZEN_AI_INSTALLATION_PATH": str(fake_rai), "XLNX_VART_FIRMWARE": "", "TERNARY_VAIP_CONFIG": ""},
    ):
        inst_dir, xclbin, sys_vaip = _discover_ryzen_ai_paths()
    assert inst_dir == str(fake_rai)
    assert xclbin is None
    assert sys_vaip == str(vaip)

    prof = get_xdna2_profile("xdna2_int8_a16w8")
    base_keys = _resolve_family_candidate_keys("depth-v2-base-onnx", prof)
    assert base_keys[0] == "depth-v2-base-onnx-xdna2-a16w8"
    assert "depth-v2-base-onnx" in base_keys
    assert "depth-v2-small-onnx" not in base_keys

    assert _is_xdna2_compatible_model(Path("model_xdna2_a16w8.onnx"), "depth-v2-small-onnx") is True
    assert _is_xdna2_compatible_model(Path("model_fp16.onnx"), "depth-v2-base-onnx") is False

    # Unquantized FP16 BiRefNet must prefer DmlExecutionProvider when no explicit override given
    biref_path = tmp_path / "birefnet-onnx" / "onnx" / "model_fp16.onnx"
    biref_path.parent.mkdir(parents=True)
    biref_path.write_bytes(b"ONNX" * 512)
    captured_prefs: list[object] = []

    class _FakeSess:
        def get_inputs(self):
            return [type("I", (), {"name": "input_image", "shape": [1, 3, 256, 256], "type": "tensor(float16)"})()]

        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def _fake_sel(**kwargs):
        captured_prefs.append(kwargs.get("preferred"))
        return ([("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"], ["VitisAIExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"])

    with (
        patch("ternary_ai.ai.segmentation.select_onnx_providers", side_effect=_fake_sel),
        patch("onnxruntime.InferenceSession", return_value=_FakeSess()),
    ):
        seg = ForegroundSegmenter(model_path=biref_path, cache_dir=tmp_path / "vcache")
        assert seg._try_load_onnx() is True
    assert captured_prefs == ["DmlExecutionProvider"]


def test_index_html_labels_and_help_popover_css_integrity() -> None:
    """Ensure HTML form labels/inputs, data-help keys, and #help-popover CSS stay valid."""
    from html.parser import HTMLParser
    import re
    from pathlib import Path

    static_dir = Path(__file__).resolve().parents[1] / "ternary_ai" / "server" / "static"
    html_text = (static_dir / "index.html").read_text(encoding="utf-8")
    css_text = (static_dir / "styles.css").read_text(encoding="utf-8")
    guide_text = (static_dir / "settings-guide.js").read_text(encoding="utf-8")

    class _Inspector(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.ids: set[str] = set()
            self.labels: list[dict] = []
            self.controls: list[dict] = []
            self.help_keys: list[str] = []
            self._label_stack: list[dict] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if attr_map.get("id"):
                self.ids.add(attr_map["id"])
            if attr_map.get("data-help"):
                self.help_keys.append(attr_map["data-help"])
            if tag == "label":
                entry = {
                    "for": attr_map.get("for"),
                    "aria_label": attr_map.get("aria-label"),
                    "has_nested_control": False,
                }
                self.labels.append(entry)
                self._label_stack.append(entry)
            elif tag in {"input", "select", "textarea"}:
                if self._label_stack:
                    self._label_stack[-1]["has_nested_control"] = True
                self.controls.append(
                    {
                        "tag": tag,
                        "id": attr_map.get("id"),
                        "name": attr_map.get("name"),
                        "aria_label": attr_map.get("aria-label"),
                        "aria_labelledby": attr_map.get("aria-labelledby"),
                        "nested_in_label": bool(self._label_stack),
                    }
                )

        def handle_endtag(self, tag: str) -> None:
            if tag == "label" and self._label_stack:
                self._label_stack.pop()

    parser = _Inspector()
    parser.feed(html_text)

    for lbl in parser.labels:
        assert lbl["aria_label"] is None, f"Invalid aria-label on <label>: {lbl}"
        assert lbl["for"] or lbl["has_nested_control"], f"Orphaned <label>: {lbl}"
        if lbl["for"]:
            assert lbl["for"] in parser.ids, f"<label for={lbl['for']!r}> target missing"

    label_fors = {lbl["for"] for lbl in parser.labels if lbl["for"]}
    for ctrl in parser.controls:
        assert ctrl["id"] or ctrl["name"], f"Control missing id/name: {ctrl}"
        has_accessible_name = (
            bool(ctrl["aria_label"])
            or bool(ctrl["aria_labelledby"])
            or ctrl["nested_in_label"]
            or (ctrl["id"] in label_fors if ctrl["id"] else False)
        )
        assert has_accessible_name, f"Control missing accessible label: {ctrl}"

    defined_help_keys = set(re.findall(r"^\s*([a-zA-Z0-9_]+)\s*:\s*\{", guide_text, flags=re.MULTILINE))
    for key in parser.help_keys:
        assert key in defined_help_keys, f"data-help key {key!r} missing in HELP_ENTRIES"

    assert ".spotlight-surface:not(.help-popover)" in css_text
    assert "position: fixed !important;" in css_text
    assert "z-index: 1200 !important;" in css_text

