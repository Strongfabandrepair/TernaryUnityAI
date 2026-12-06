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

