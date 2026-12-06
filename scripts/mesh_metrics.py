"""Geometry continuity, depth/PBR/ternary fidelity, and composite scoring harness.

Provides standalone CLI comparison (`--baseline` vs `--candidate`) and reusable
metrics functions imported by ``scripts/bench_loop.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _analyze_trimesh_part(mesh: Any) -> dict[str, Any]:
    """Compute per-part continuity, stretch, spike, manifold, and normal metrics."""
    import trimesh

    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    n_v = int(len(v))
    n_f = int(len(f))
    if n_v == 0 or n_f == 0:
        return {
            "vertices": n_v,
            "faces": n_f,
            "components": 0,
            "largest_component_ratio": 0.0,
            "edge_stretch_ratio": 1.0,
            "depth_jump_spikes": 1.0,
            "normal_consistency": 0.0,
            "non_manifold_edge_rate": 0.0,
            "z_min": 0.0,
            "z_max": 0.0,
            "median_edge": 0.0,
        }

    # Edge lengths & aspect ratios
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    emax = np.maximum(np.maximum(e0, e1), e2)
    emin = np.maximum(np.minimum(np.minimum(e0, e1), e2), 1e-8)
    med_e = float(np.median(emax)) if emax.size else 1e-4
    aspect = emax / emin
    stretched_mask = (emax > max(med_e * 4.0, 1e-6)) | (aspect > 6.0)
    edge_stretch_ratio = float(np.mean(stretched_mask))

    # Depth-cliff spike rate along Z
    dz = np.maximum(
        np.abs(v1[:, 2] - v0[:, 2]),
        np.maximum(np.abs(v2[:, 2] - v1[:, 2]), np.abs(v0[:, 2] - v2[:, 2])),
    )
    z_min = float(np.min(v[:, 2]))
    z_max = float(np.max(v[:, 2]))
    z_span = max(z_max - z_min, 1e-4)
    spike_thresh = max(0.05, 0.08 * z_span)
    depth_jump_spikes = float(np.mean(dz > spike_thresh))

    # Connected components & Largest Component Ratio (LCR)
    try:
        comps = mesh.split(only_watertight=False)
        comp_faces = sorted((int(len(c.faces)) for c in comps), reverse=True)
        n_comps = len(comp_faces)
        lcr = float(comp_faces[0]) / float(max(n_f, 1)) if comp_faces else 1.0
    except Exception:
        n_comps = 1
        lcr = 1.0

    # Normal consistency across adjacent faces (coherent regions)
    normal_consistency = 0.0
    try:
        adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
        fn = np.asarray(mesh.face_normals, dtype=np.float64)
        if len(adj) > 0 and len(fn) == n_f:
            cos_vals = np.einsum("ij,ij->i", fn[adj[:, 0]], fn[adj[:, 1]])
            valid = cos_vals[np.isfinite(cos_vals) & (cos_vals > -0.2)]
            if valid.size > 0:
                normal_consistency = float(np.clip(np.mean(valid), 0.0, 1.0))
    except Exception:
        normal_consistency = 0.0

    # Non-manifold undirected edge rate (shared by > 2 faces)
    non_manifold_edge_rate = 0.0
    try:
        edges_sorted = mesh.edges_sorted
        if len(edges_sorted) > 0:
            _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
            non_manifold_edge_rate = float(np.mean(counts > 2))
    except Exception:
        non_manifold_edge_rate = 0.0

    return {
        "vertices": n_v,
        "faces": n_f,
        "components": n_comps,
        "largest_component_ratio": round(lcr, 6),
        "edge_stretch_ratio": round(edge_stretch_ratio, 6),
        "depth_jump_spikes": round(depth_jump_spikes, 6),
        "normal_consistency": round(normal_consistency, 6),
        "non_manifold_edge_rate": round(non_manifold_edge_rate, 6),
        "z_min": round(z_min, 4),
        "z_max": round(z_max, 4),
        "median_edge": round(med_e, 6),
    }


def analyze_glb_continuity(
    glb_path: Path, is_portrait_or_isolated: bool = False
) -> dict[str, Any]:
    """Load a GLB (Scene or Trimesh) and compute continuity & quality metrics."""
    import trimesh
    from scipy.spatial import cKDTree

    loaded = trimesh.load(str(glb_path))
    parts: dict[str, dict[str, Any]] = {}
    geoms: dict[str, Any] = {}

    if isinstance(loaded, trimesh.Scene):
        for name, g in loaded.geometry.items():
            if hasattr(g, "vertices") and hasattr(g, "faces"):
                geoms[str(name)] = g
                parts[str(name)] = _analyze_trimesh_part(g)
    elif hasattr(loaded, "vertices") and hasattr(loaded, "faces"):
        geoms["mesh"] = loaded
        parts["mesh"] = _analyze_trimesh_part(loaded)

    total_verts = sum(p["vertices"] for p in parts.values())
    total_faces = sum(p["faces"] for p in parts.values())
    if total_faces == 0:
        return {
            "total_vertices": 0,
            "total_faces": 0,
            "largest_component_ratio": 0.0,
            "edge_stretch_ratio": 1.0,
            "depth_jump_spikes": 1.0,
            "normal_consistency": 0.0,
            "non_manifold_edge_rate": 1.0,
            "bg_pullthrough_ratio": 1.0,
            "hole_and_clip_rate": 1.0,
            "fg_components": 0,
            "parts": parts,
        }

    # Aggregate face-weighted continuity stats
    edge_stretch_ratio = sum(
        p["edge_stretch_ratio"] * p["faces"] for p in parts.values()
    ) / max(total_faces, 1)
    depth_jump_spikes = sum(
        p["depth_jump_spikes"] * p["faces"] for p in parts.values()
    ) / max(total_faces, 1)
    normal_consistency = sum(
        p["normal_consistency"] * p["faces"] for p in parts.values()
    ) / max(total_faces, 1)
    non_manifold_edge_rate = sum(
        p["non_manifold_edge_rate"] * p["faces"] for p in parts.values()
    ) / max(total_faces, 1)

    if "foreground" in parts:
        fg_p = parts["foreground"]
        lcr = fg_p["largest_component_ratio"]
        fg_comps = fg_p["components"]
    else:
        primary_p = max(parts.values(), key=lambda x: x["faces"])
        lcr = primary_p["largest_component_ratio"]
        fg_comps = primary_p["components"]

    # Background sheet pull-through check when both foreground and background exist
    bg_pullthrough_ratio = 0.0
    if "foreground" in geoms and "background" in geoms:
        fg_v = np.asarray(geoms["foreground"].vertices, dtype=np.float64)
        bg_v = np.asarray(geoms["background"].vertices, dtype=np.float64)
        if len(fg_v) > 0 and len(bg_v) > 0:
            scene_zmin = min(float(fg_v[:, 2].min()), float(bg_v[:, 2].min()))
            scene_zmax = max(float(fg_v[:, 2].max()), float(bg_v[:, 2].max()))
            scene_zspan = max(scene_zmax - scene_zmin, 1e-4)
            z_overlap = max(0.0, float(bg_v[:, 2].max()) - float(fg_v[:, 2].min()))
            z_overlap_ratio = z_overlap / scene_zspan

            # Check actual local XY proximity where background z >= fg z - 0.01
            step = max(1, len(fg_v) // 2000)
            fg_sub = fg_v[::step]
            med_e = max(parts["foreground"]["median_edge"], 1e-4)
            tree = cKDTree(bg_v[:, :2])
            dists, idxs = tree.query(fg_sub[:, :2], k=1)
            near_xy = dists < max(0.04, 3.5 * med_e)
            xy_pull = float(
                np.mean(near_xy & (bg_v[idxs, 2] > fg_sub[:, 2] - 0.01))
            )
            bg_pullthrough_ratio = max(xy_pull, 0.5 * min(1.0, z_overlap_ratio))

    tiny_island_penalty = 0.05 * max(0, fg_comps - 1) if fg_comps > 1 else 0.0
    hole_and_clip_rate = min(
        1.0, bg_pullthrough_ratio + non_manifold_edge_rate + tiny_island_penalty
    )

    return {
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "largest_component_ratio": round(lcr, 6),
        "edge_stretch_ratio": round(edge_stretch_ratio, 6),
        "depth_jump_spikes": round(depth_jump_spikes, 6),
        "normal_consistency": round(normal_consistency, 6),
        "non_manifold_edge_rate": round(non_manifold_edge_rate, 6),
        "bg_pullthrough_ratio": round(bg_pullthrough_ratio, 6),
        "hole_and_clip_rate": round(hole_and_clip_rate, 6),
        "fg_components": fg_comps,
        "is_portrait_or_isolated": is_portrait_or_isolated,
        "parts": parts,
    }


def _compute_boundary_alignment_iou(job_dir: Path) -> float:
    """Measure edge/boundary agreement between depth gradient and ternary cliff map."""
    import cv2
    from PIL import Image

    depth_p = job_dir / "depth_colormap.png"
    ternary_p = job_dir / "ternary_mask.png"
    normal_p = job_dir / "normal_map.png"
    if not depth_p.is_file():
        return 0.5

    d_img = np.asarray(Image.open(depth_p).convert("RGB"), dtype=np.float32)
    # Downsample to max 512px for deterministic fast measurement
    h, w = d_img.shape[:2]
    if max(h, w) > 512:
        sc = 512.0 / max(h, w)
        d_img = cv2.resize(
            d_img,
            (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(d_img, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_thresh = max(8.0, float(np.percentile(grad, 88)))
    depth_edges = (grad >= grad_thresh).astype(np.uint8)

    if not ternary_p.is_file():
        return 0.75 if float(gray.std()) > 5.0 else 0.4

    t_img = np.asarray(Image.open(ternary_p).convert("RGB"), dtype=np.float32)
    if t_img.shape[:2] != gray.shape[:2]:
        t_img = cv2.resize(
            t_img, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    t_med = np.median(t_img.reshape(-1, 3), axis=0)
    t_diff = np.max(np.abs(t_img - t_med[None, None, :]), axis=2)
    cliff_edges = (t_diff > 28.0).astype(np.uint8)

    if int(cliff_edges.sum()) < 16:
        # Smooth continuous scene with zero detected depth cliffs: validate normal/depth validity
        n_ok = normal_p.is_file() and float(gray.std()) > 5.0
        return 0.85 if n_ok else 0.5

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    d_dil = cv2.dilate(depth_edges, k) > 0
    c_dil = cv2.dilate(cliff_edges, k) > 0

    inter = int(np.sum(d_dil & c_dil))
    union = int(np.sum(d_dil | c_dil))
    iou = float(inter) / float(max(union, 1))
    # Recall of cliff boundaries onto depth gradients (since dense scenes have extra soft depth gradients)
    precision_c = float(np.sum((cliff_edges > 0) & d_dil)) / float(max(int(cliff_edges.sum()), 1))
    return round(min(1.0, 0.45 * iou + 0.55 * precision_c), 6)


def verify_ternary_codec_and_ecc() -> dict[str, Any]:
    """Run live 5-trit/byte codec and GF(3) SECDED ECC round-trip checks."""
    from ternary_ai.ternary_core.ecc import TernaryECCMemory
    from ternary_ai.ternary_core.quantizer import decode_depth_ternary, encode_depth_ternary

    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    ref = (
        0.5
        + 0.35 * np.sin(xx * 0.08) * np.cos(yy * 0.06)
        + 0.12 * (xx / 128.0)
    ).astype(np.float32)
    ref = np.clip(ref, 0.0, 1.0)

    enc_plain = encode_depth_ternary(ref, use_ecc=False)
    dec_plain = decode_depth_ternary(enc_plain)
    enc_ecc = encode_depth_ternary(ref, use_ecc=True)
    dec_ecc = decode_depth_ternary(enc_ecc)

    max_diff = float(np.max(np.abs(dec_plain - dec_ecc)))

    # Inject single-trit faults into TernaryECCMemory and verify 100% recovery
    mem = TernaryECCMemory(size=64)
    unrecovered = 0
    for addr in range(32):
        val = (addr * 137) - 2000
        mem.write(addr, val)
        mem.inject_error(addr, trit_position=addr % 34, delta=1 if addr % 2 == 0 else -1)
        got = mem.read(addr).to_int()
        if got != val:
            unrecovered += 1
    if max_diff > 1e-4:
        unrecovered += 1

    return {
        "unrecovered_ecc_errors": unrecovered,
        "codec_psnr_db": float(enc_plain.get("psnr_db", 0.0)),
        "codec_compression_ratio": float(enc_plain.get("compression_ratio", 0.0)),
        "ecc_compression_ratio": float(enc_ecc.get("compression_ratio", 0.0)),
        "ecc_single_errors_corrected": int(mem.single_errors_corrected),
    }


def analyze_depth_pbr_and_codec(
    job_dir: Path | None, glb_stats: dict[str, Any]
) -> dict[str, Any]:
    """Compute depth/normal/boundary alignment and verify Ternary codec & ECC."""
    bnd_iou = _compute_boundary_alignment_iou(job_dir) if job_dir else 0.7
    codec_info = verify_ternary_codec_and_ecc()
    return {
        "normal_consistency": float(glb_stats.get("normal_consistency", 0.0)),
        "boundary_alignment_iou": bnd_iou,
        **codec_info,
    }


def score_report(report: dict[str, Any]) -> dict[str, Any]:
    """Compute category scores (0-100) and weighted composite score for a benchmark report."""
    scenes: list[dict[str, Any]] = list(report.get("scenes", []))
    valid_scenes = [s for s in scenes if s.get("status") == "completed" and s.get("continuity")]

    # 1. Mesh Continuity (30%) — give portrait/isolated target fixture 2x weight
    if valid_scenes:
        weights = [2.0 if s.get("is_portrait_fixture") else 1.0 for s in valid_scenes]
        w_sum = sum(weights)
        w_lcr = sum(w * s["continuity"]["largest_component_ratio"] for w, s in zip(weights, valid_scenes)) / w_sum
        w_stretch = sum(w * s["continuity"]["edge_stretch_ratio"] for w, s in zip(weights, valid_scenes)) / w_sum
        w_spikes = sum(w * s["continuity"]["depth_jump_spikes"] for w, s in zip(weights, valid_scenes)) / w_sum
        w_clip = sum(w * s["continuity"]["hole_and_clip_rate"] for w, s in zip(weights, valid_scenes)) / w_sum

        lcr_pts = _clamp01((w_lcr - 0.50) / 0.48) * 35.0
        stretch_pts = _clamp01(1.0 - w_stretch / 0.04) * 25.0
        spike_pts = _clamp01(1.0 - w_spikes / 0.008) * 20.0
        clip_pts = _clamp01(1.0 - w_clip / 0.25) * 20.0
        continuity_score = round(lcr_pts + stretch_pts + spike_pts + clip_pts, 2)
    else:
        w_lcr = w_stretch = w_spikes = w_clip = 0.0
        continuity_score = 0.0

    # 2. Depth, Normal & Ternary/PBR Fidelity (25%)
    codec = report.get("ternary_codec_check") or verify_ternary_codec_and_ecc()
    if valid_scenes:
        avg_norm = sum(s["depth_pbr"]["normal_consistency"] for s in valid_scenes) / len(valid_scenes)
        avg_bnd = sum(s["depth_pbr"]["boundary_alignment_iou"] for s in valid_scenes) / len(valid_scenes)
    else:
        avg_norm = avg_bnd = 0.0
    unrec_ecc = int(codec.get("unrecovered_ecc_errors", 1))
    synth_psnr = float(codec.get("codec_psnr_db", 0.0))
    real_psnrs = [
        float(s["ternary_codec_psnr_db"])
        for s in valid_scenes
        if s.get("ternary_codec_psnr_db") is not None
    ]
    real_avg_psnr = (sum(real_psnrs) / len(real_psnrs)) if real_psnrs else None
    effective_psnr = (
        (0.70 * real_avg_psnr + 0.30 * synth_psnr) if real_avg_psnr is not None else synth_psnr
    )

    norm_pts = _clamp01((avg_norm - 0.70) / 0.28) * 35.0
    bnd_pts = _clamp01(avg_bnd / 0.85) * 35.0
    codec_pts = (30.0 if unrec_ecc == 0 else 0.0) * _clamp01((effective_psnr - 22.0) / 10.0)
    depth_pbr_score = round(norm_pts + bnd_pts + codec_pts, 2)

    # 3. End-to-End Latency & Resource Efficiency (25%)
    eff = report.get("efficiency", {})
    if valid_scenes:
        primary_ms_list = [float(s.get("total_wall_ms", 0.0)) for s in valid_scenes]
        high_ms = sum(primary_ms_list) / len(primary_ms_list)
    else:
        high_ms = float(eff.get("high_avg_wall_ms", 60000.0))
    proxy_ms = float(eff.get("proxy_run_ms", high_ms))
    peak_vram_gb = float(eff.get("peak_vram_gb", 12.0))
    vram_headroom_mb = float(eff.get("vram_headroom_mb", 0.0))
    vram_delta_mb = float(eff.get("server_vram_peak_delta_mb", 4000.0))

    lat_high_pts = _clamp01(1.0 - (high_ms - 2500.0) / 27500.0) * 45.0
    lat_proxy_pts = _clamp01(1.0 - (proxy_ms - 1200.0) / 6800.0) * 20.0
    vram_headroom_pts = _clamp01(vram_headroom_mb / 2500.0) * 20.0
    vram_delta_pts = _clamp01(1.0 - max(0.0, vram_delta_mb - 1200.0) / 3800.0) * 15.0
    ceiling_penalty = min(15.0, max(0.0, (peak_vram_gb - 11.2) * 18.0)) if peak_vram_gb >= 11.5 else 0.0
    latency_vram_score = round(
        max(0.0, lat_high_pts + lat_proxy_pts + vram_headroom_pts + vram_delta_pts - ceiling_penalty),
        2,
    )

    # 4. Distributed Routing, Telemetry & UI Clarity (20%)
    rt_ui = report.get("routing_telemetry_ui", {})
    policies = rt_ui.get("policies", {})
    routing_pts = sum(10.0 for p in ("auto", "prefer_edge", "local_gpu", "local_cpu") if policies.get(p, {}).get("passed"))

    telem = rt_ui.get("telemetry", {})
    telemetry_pts = 0.0
    if telem.get("edge_jobs_incremented"):
        telemetry_pts += 10.0
    if telem.get("routing_reason_consistent"):
        telemetry_pts += 8.0
    if telem.get("edge_metrics_populated"):
        telemetry_pts += 7.0

    exp = rt_ui.get("exports", {})
    exp_total = max(1, int(exp.get("tested", 0)))
    exp_ok = int(exp.get("passed", 0))
    export_pts = (float(exp_ok) / float(exp_total)) * 20.0

    ui = rt_ui.get("ui", {})
    ui_pts = float(ui.get("score_15", 0.0))
    routing_ui_score = round(min(100.0, routing_pts + telemetry_pts + export_pts + ui_pts), 2)

    composite = round(
        0.30 * continuity_score
        + 0.25 * depth_pbr_score
        + 0.25 * latency_vram_score
        + 0.20 * routing_ui_score,
        2,
    )

    return {
        "continuity": continuity_score,
        "depth_pbr": depth_pbr_score,
        "latency_vram": latency_vram_score,
        "routing_ui": routing_ui_score,
        "composite": composite,
        "aggregates": {
            "weighted_lcr": round(w_lcr, 4),
            "weighted_edge_stretch_ratio": round(w_stretch, 5),
            "weighted_depth_jump_spikes": round(w_spikes, 5),
            "weighted_hole_and_clip_rate": round(w_clip, 4),
            "avg_normal_consistency": round(avg_norm, 4),
            "avg_boundary_alignment_iou": round(avg_bnd, 4),
            "real_avg_codec_psnr_db": round(real_avg_psnr, 2) if real_avg_psnr is not None else None,
            "avg_high_wall_ms": round(high_ms, 1),
            "proxy_run_ms": round(proxy_ms, 1),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "vram_headroom_mb": round(vram_headroom_mb, 1),
        },
    }


def print_comparison(base: dict[str, Any], cand: dict[str, Any] | None = None) -> None:
    """Print formatted baseline vs candidate scorecard comparison."""
    bs = base.get("scores") or score_report(base)
    if cand is None:
        print(f"Iteration {base.get('iter', '?')} Scorecard ({base.get('tier', '')})")
        print(f"  Continuity (30%):   {bs['continuity']:6.2f}")
        print(f"  Depth/PBR (25%):    {bs['depth_pbr']:6.2f}")
        print(f"  Latency/VRAM (25%): {bs['latency_vram']:6.2f}")
        print(f"  Routing/UI (20%):   {bs['routing_ui']:6.2f}")
        print(f"  COMPOSITE:          {bs['composite']:6.2f} / 100")
        return

    cs = cand.get("scores") or score_report(cand)
    b_iter = base.get("iter", 0)
    c_iter = cand.get("iter", "?")
    print(f"\n=== TernaryUnityAI Benchmark Delta: iter_{b_iter} -> iter_{c_iter} ===")
    print(f"{'Category':<24} {'Baseline':>10} {'Candidate':>10} {'Delta':>10}")
    print("-" * 58)
    for label, key in [
        ("Continuity (30%)", "continuity"),
        ("Depth/PBR/Ternary (25%)", "depth_pbr"),
        ("Latency & VRAM (25%)", "latency_vram"),
        ("Routing/Telem/UI (20%)", "routing_ui"),
        ("COMPOSITE SCORE", "composite"),
    ]:
        bv = bs[key]
        cv = cs[key]
        dv = cv - bv
        print(f"{label:<24} {bv:10.2f} {cv:10.2f} {dv:+10.2f}")

    ba = bs.get("aggregates", {})
    ca = cs.get("aggregates", {})
    print("\nKey Aggregates:")
    for k in (
        "weighted_lcr",
        "weighted_edge_stretch_ratio",
        "weighted_depth_jump_spikes",
        "weighted_hole_and_clip_rate",
        "avg_normal_consistency",
        "avg_boundary_alignment_iou",
        "avg_high_wall_ms",
        "proxy_run_ms",
        "peak_vram_gb",
        "vram_headroom_mb",
    ):
        if k in ba and k in ca:
            print(f"  {k:<30} {ba[k]:>10} -> {ca[k]:>10} ({ca[k] - ba[k]:+.4f})")

    c_scenes = {s["scene_id"]: s for s in cand.get("scenes", []) if s.get("continuity")}
    b_scenes = {s["scene_id"]: s for s in base.get("scenes", []) if s.get("continuity")}
    print("\nPer-Scene Breakdown (Candidate):")
    print(f"{'Scene':<26} {'Wall(ms)':>9} {'LCR':>7} {'Stretch':>8} {'Spikes':>8} {'Clip':>7} {'Node'}")
    print("-" * 80)
    for sid, s in c_scenes.items():
        c = s["continuity"]
        print(
            f"{sid:<26} {s.get('total_wall_ms', 0):9.1f} "
            f"{c['largest_component_ratio']:7.4f} {c['edge_stretch_ratio']:8.5f} "
            f"{c['depth_jump_spikes']:8.5f} {c['hole_and_clip_rate']:7.4f} {','.join(s.get('nodes_used', []))}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and compare TernaryUnityAI benchmark JSON reports.")
    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline report JSON")
    parser.add_argument("--candidate", type=Path, default=None, help="Optional candidate report JSON")
    args = parser.parse_args()

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8")) if args.candidate else None
    print_comparison(base, cand)


if __name__ == "__main__":
    main()
