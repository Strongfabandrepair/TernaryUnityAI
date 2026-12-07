"""Phase 1/3 Diagnostic & Headless 3D Render Tool for TernaryUnityAI Portrait Meshes.

Runs the reconstruction pipeline headless on IMG_1147.JPG (and built-in sample scenes),
captures intermediate depth/alpha/mask tensors via non-invasive monkey-patching, computes
detailed geometric/topological/normal/alignment/timing diagnostics, and renders headless
3D views (front, -35 deg left oblique, +35 deg right oblique, and normal-map view).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Headless GPU/CPU Z-Buffered Triangle Renderer (Albedos + Shading + Normals)
# ---------------------------------------------------------------------------

def _load_glb_geometry_with_textures(
    glb_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray | None]:
    """Load all meshes from a GLB into unified arrays plus optional foreground vertex slice."""
    import trimesh

    loaded = trimesh.load(str(glb_path))
    geoms: list[tuple[str, Any]] = []
    if isinstance(loaded, trimesh.Scene):
        for name, g in loaded.geometry.items():
            if hasattr(g, "vertices") and hasattr(g, "faces") and len(g.faces) > 0:
                geoms.append((str(name), g))
    elif hasattr(loaded, "vertices") and hasattr(loaded, "faces"):
        geoms.append(("mesh", loaded))

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    all_n: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_tex_id: list[np.ndarray] = []
    textures: list[np.ndarray] = []
    fg_verts_focus: np.ndarray | None = None

    v_offset = 0
    for name, g in geoms:
        v = np.asarray(g.vertices, dtype=np.float32)
        f = np.asarray(g.faces, dtype=np.int32)
        if len(v) == 0 or len(f) == 0:
            continue
        if name == "foreground" or (fg_verts_focus is None and name != "background"):
            fg_verts_focus = v
        vn = np.asarray(g.vertex_normals, dtype=np.float32)
        if vn.shape != v.shape:
            vn = np.zeros_like(v)
            vn[:, 2] = 1.0

        uv = None
        tex_arr = None
        vis = getattr(g, "visual", None)
        if vis is not None:
            uv_raw = getattr(vis, "uv", None)
            if uv_raw is not None and len(uv_raw) == len(v):
                uv = np.asarray(uv_raw, dtype=np.float32)
            mat = getattr(vis, "material", None)
            base_tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
            if base_tex is not None:
                tex_arr = np.asarray(base_tex.convert("RGB"), dtype=np.uint8).copy()

        if tex_arr is None:
            tex_arr = np.full((4, 4, 3), 185, dtype=np.uint8)
        if uv is None:
            uv = np.full((len(v), 2), 0.5, dtype=np.float32)

        tid = len(textures)
        textures.append(tex_arr)
        all_v.append(v)
        all_f.append(f + v_offset)
        all_n.append(vn)
        all_uv.append(uv)
        all_tex_id.append(np.full(len(f), tid, dtype=np.int32))
        v_offset += len(v)

    if not all_v:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            [],
            None,
        )
    return (
        np.concatenate(all_v, axis=0),
        np.concatenate(all_f, axis=0),
        np.concatenate(all_n, axis=0),
        np.concatenate(all_uv, axis=0),
        np.concatenate(all_tex_id, axis=0),
        textures,
        fg_verts_focus,
    )


def _rasterize_view(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    tri_tex_ids: np.ndarray,
    textures: list[np.ndarray],
    *,
    focus_verts: np.ndarray | None = None,
    yaw_deg: float = 0.0,
    width: int = 640,
    height: int = 640,
    fov_deg: float = 50.0,
    mode: str = "lit",
) -> np.ndarray:
    """Fast GPU/CPU z-buffered software rasterizer for GLB inspection."""
    import torch

    bg_color = (22, 26, 34) if mode != "normal" else (128, 128, 255)
    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:, :] = bg_color
    if len(verts) == 0 or len(faces) == 0:
        return canvas

    # Rotate around foreground subject pivot in camera space
    v = verts.astype(np.float32, copy=True)
    n = normals.astype(np.float32, copy=True)
    fv = focus_verts if focus_verts is not None and len(focus_verts) > 0 else v
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)

    center = 0.5 * (fv.min(axis=0) + fv.max(axis=0))
    pivot = np.array([center[0], center[1], float(np.median(fv[:, 2]))], dtype=np.float32)
    v_rot = (v - pivot) @ rot_y.T + pivot
    fv_rot = (fv - pivot) @ rot_y.T + pivot
    n_rot = n @ rot_y.T

    # Frame tightly around the foreground subject (~70-80% of frame)
    span_xy = max(float(fv[:, 0].max() - fv[:, 0].min()), float(fv[:, 1].max() - fv[:, 1].min()), 0.20)
    z_max_v = float(fv_rot[:, 2].max())
    cam_dist = max(0.82 * span_xy / math.tan(math.radians(fov_deg * 0.5)), 0.52)
    cam_z = z_max_v + cam_dist

    rel_z = cam_z - v_rot[:, 2]  # positive distance in front of camera
    valid_v = rel_z > 0.05
    focal = (height * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    sx = (v_rot[:, 0] - pivot[0]) * focal / np.maximum(rel_z, 0.05) + width * 0.5
    sy = -(v_rot[:, 1] - pivot[1]) * focal / np.maximum(rel_z, 0.05) + height * 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_t = torch.from_numpy(faces).to(device=device, dtype=torch.int64)
    sx_t = torch.from_numpy(sx).to(device=device, dtype=torch.float32)
    sy_t = torch.from_numpy(sy).to(device=device, dtype=torch.float32)
    rz_t = torch.from_numpy(rel_z).to(device=device, dtype=torch.float32)
    n_t = torch.from_numpy(n_rot).to(device=device, dtype=torch.float32)
    uv_t = torch.from_numpy(uvs).to(device=device, dtype=torch.float32)
    val_t = torch.from_numpy(valid_v).to(device=device)

    tri_ok = val_t[f_t[:, 0]] & val_t[f_t[:, 1]] & val_t[f_t[:, 2]]
    f_t = f_t[tri_ok]
    tid_t = torch.from_numpy(tri_tex_ids).to(device=device, dtype=torch.int64)[tri_ok]
    if f_t.shape[0] == 0:
        return canvas

    x0, y0 = sx_t[f_t[:, 0]], sy_t[f_t[:, 0]]
    x1, y1 = sx_t[f_t[:, 1]], sy_t[f_t[:, 1]]
    x2, y2 = sx_t[f_t[:, 2]], sy_t[f_t[:, 2]]
    z0, z1, z2 = rz_t[f_t[:, 0]], rz_t[f_t[:, 1]], rz_t[f_t[:, 2]]

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    # Keep front-facing or double-sided? Keep all non-degenerate triangles so backfaces/artifacts show if any
    non_deg = area2.abs() > 1e-4
    f_t = f_t[non_deg]
    tid_t = tid_t[non_deg]
    x0, y0, x1, y1, x2, y2 = x0[non_deg], y0[non_deg], x1[non_deg], y1[non_deg], x2[non_deg], y2[non_deg]
    z0, z1, z2 = z0[non_deg], z1[non_deg], z2[non_deg]
    area2 = area2[non_deg]

    min_x = torch.clamp(torch.floor(torch.minimum(torch.minimum(x0, x1), x2)).long(), 0, width - 1)
    max_x = torch.clamp(torch.ceil(torch.maximum(torch.maximum(x0, x1), x2)).long(), 0, width - 1)
    min_y = torch.clamp(torch.floor(torch.minimum(torch.minimum(y0, y1), y2)).long(), 0, height - 1)
    max_y = torch.clamp(torch.ceil(torch.maximum(torch.maximum(y0, y1), y2)).long(), 0, height - 1)

    bw = (max_x - min_x + 1).clamp(min=0)
    bh = (max_y - min_y + 1).clamp(min=0)
    # Ignore offscreen or degenerate bboxes
    in_screen = (max_x >= min_x) & (max_y >= min_y) & (bw * bh <= 65536)

    # Prepare depth+tri key buffer (high 32 bits = quantized float depth, low 32 bits = tri index)
    z_buf = torch.full((height * width,), (1 << 62), device=device, dtype=torch.int64)
    win_tri = torch.full((height * width,), -1, device=device, dtype=torch.int64)
    win_w0 = torch.zeros((height * width,), device=device, dtype=torch.float32)
    win_w1 = torch.zeros((height * width,), device=device, dtype=torch.float32)
    win_w2 = torch.zeros((height * width,), device=device, dtype=torch.float32)

    # Process triangles in bbox-size buckets so small grid tris run in one fast GPU batch
    valid_ids = torch.nonzero(in_screen, as_tuple=False).squeeze(1)
    if valid_ids.numel() == 0:
        return canvas

    def _splat_bucket(tri_ids: torch.Tensor) -> None:
        if tri_ids.numel() == 0:
            return
        bx0 = min_x[tri_ids]
        by0 = min_y[tri_ids]
        tbw = int(bw[tri_ids].max().item())
        tbh = int(bh[tri_ids].max().item())
        # Chunk so total candidate samples <= 6_000_000
        step = max(1, 6_000_000 // max(1, tbw * tbh))
        ox = torch.arange(tbw, device=device, dtype=torch.long)
        oy = torch.arange(tbh, device=device, dtype=torch.long)
        oy_g, ox_g = torch.meshgrid(oy, ox, indexing="ij")
        oy_f = oy_g.reshape(1, -1)
        ox_f = ox_g.reshape(1, -1)

        for start in range(0, tri_ids.numel(), step):
            sub = tri_ids[start : start + step]
            px = bx0[sub].unsqueeze(1) + ox_f
            py = by0[sub].unsqueeze(1) + oy_f
            in_b = (px <= max_x[sub].unsqueeze(1)) & (py <= max_y[sub].unsqueeze(1))

            px_f = px.float() + 0.5
            py_f = py.float() + 0.5
            inv_a = 1.0 / area2[sub].unsqueeze(1)

            w0 = ((x1[sub].unsqueeze(1) - px_f) * (y2[sub].unsqueeze(1) - py_f) - (y1[sub].unsqueeze(1) - py_f) * (x2[sub].unsqueeze(1) - px_f)) * inv_a
            w1 = ((x2[sub].unsqueeze(1) - px_f) * (y0[sub].unsqueeze(1) - py_f) - (y2[sub].unsqueeze(1) - py_f) * (x0[sub].unsqueeze(1) - px_f)) * inv_a
            w2 = 1.0 - w0 - w1

            inside = in_b & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not torch.any(inside):
                continue

            tri_rep = sub.unsqueeze(1).expand_as(px)[inside]
            p_flat = py[inside] * width + px[inside]
            w0_v = w0[inside]
            w1_v = w1[inside]
            w2_v = w2[inside]
            z_v = w0_v * z0[tri_rep] + w1_v * z1[tri_rep] + w2_v * z2[tri_rep]

            z_q = torch.clamp((z_v * 1_000_000.0).long(), 0, (1 << 30) - 1)
            key = (z_q << 31) | tri_rep
            z_buf.scatter_reduce_(0, p_flat, key, reduce="amin", include_self=True)

            # Record barycentrics where this sample won
            won = z_buf[p_flat] == key
            if torch.any(won):
                pf_w = p_flat[won]
                win_tri[pf_w] = tri_rep[won]
                win_w0[pf_w] = w0_v[won]
                win_w1[pf_w] = w1_v[won]
                win_w2[pf_w] = w2_v[won]

    b_area = bw[valid_ids] * bh[valid_ids]
    _splat_bucket(valid_ids[b_area <= 64])
    _splat_bucket(valid_ids[(b_area > 64) & (b_area <= 1024)])
    _splat_bucket(valid_ids[b_area > 1024])

    hit_idx = torch.nonzero(win_tri >= 0, as_tuple=False).squeeze(1)
    if hit_idx.numel() == 0:
        return canvas

    ht = win_tri[hit_idx]
    hw0 = win_w0[hit_idx].unsqueeze(1)
    hw1 = win_w1[hit_idx].unsqueeze(1)
    hw2 = win_w2[hit_idx].unsqueeze(1)

    i0, i1, i2 = f_t[ht, 0], f_t[ht, 1], f_t[ht, 2]
    hn = n_t[i0] * hw0 + n_t[i1] * hw1 + n_t[i2] * hw2
    hn = hn / torch.linalg.norm(hn, dim=1, keepdim=True).clamp(min=1e-6)

    if mode == "normal":
        rgb_out = torch.clamp((hn * 0.5 + 0.5) * 255.0, 0.0, 255.0).byte()
    else:
        huv = uv_t[i0] * hw0 + uv_t[i1] * hw1 + uv_t[i2] * hw2
        htid = tid_t[ht]
        albedo_px = torch.full((hit_idx.numel(), 3), 185.0, device=device, dtype=torch.float32)
        for tid_val, tex_np in enumerate(textures):
            sel = htid == tid_val
            if not torch.any(sel):
                continue
            th, tw = tex_np.shape[:2]
            tex_t = torch.from_numpy(tex_np).to(device=device, dtype=torch.float32)
            u_s = torch.clamp(huv[sel, 0], 0.0, 1.0) * float(tw - 1)
            v_s = torch.clamp(1.0 - huv[sel, 1], 0.0, 1.0) * float(th - 1)
            cx_i = torch.clamp(torch.round(u_s).long(), 0, tw - 1)
            cy_i = torch.clamp(torch.round(v_s).long(), 0, th - 1)
            albedo_px[sel] = tex_t[cy_i, cx_i]

        # Directional key light + soft fill so surface creases/sawtooth/terracing pop clearly
        light_dir = torch.tensor([0.38, 0.45, 0.80], device=device, dtype=torch.float32)
        light_dir = light_dir / torch.linalg.norm(light_dir)
        ndotl = torch.clamp((hn * light_dir).sum(dim=1).abs(), 0.0, 1.0)
        shade = (0.35 + 0.65 * ndotl).unsqueeze(1)
        rgb_out = torch.clamp(albedo_px * shade, 0.0, 255.0).byte()

    out_flat = torch.from_numpy(canvas.reshape(-1, 3)).to(device=device)
    out_flat[hit_idx] = rgb_out
    return out_flat.view(height, width, 3).cpu().numpy()


def render_mesh_views(glb_path: Path, out_dir: Path, *, size: int = 512) -> dict[str, str]:
    """Render front, -35 deg left oblique, +35 deg right oblique, and normal-map views."""
    out_dir.mkdir(parents=True, exist_ok=True)
    verts, faces, normals, uvs, tri_tex_ids, textures, focus_v = _load_glb_geometry_with_textures(glb_path)

    views = {
        "front": _rasterize_view(verts, faces, normals, uvs, tri_tex_ids, textures, focus_verts=focus_v, yaw_deg=0.0, width=size, height=size, mode="lit"),
        "oblique_left_35": _rasterize_view(verts, faces, normals, uvs, tri_tex_ids, textures, focus_verts=focus_v, yaw_deg=-35.0, width=size, height=size, mode="lit"),
        "oblique_right_35": _rasterize_view(verts, faces, normals, uvs, tri_tex_ids, textures, focus_verts=focus_v, yaw_deg=35.0, width=size, height=size, mode="lit"),
        "normal_map_view": _rasterize_view(verts, faces, normals, uvs, tri_tex_ids, textures, focus_verts=focus_v, yaw_deg=18.0, width=size, height=size, mode="normal"),
    }
    paths: dict[str, str] = {}
    for k, img_arr in views.items():
        p = out_dir / f"{k}.png"
        Image.fromarray(img_arr, mode="RGB").save(p)
        paths[k] = str(p)

    # Save 2x2 overview sheet with labels
    labeled: list[np.ndarray] = []
    for k in ("front", "oblique_left_35", "oblique_right_35", "normal_map_view"):
        panel = views[k].copy()
        cv2.putText(panel, k, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        labeled.append(panel)
    top = np.concatenate([labeled[0], labeled[1]], axis=1)
    bot = np.concatenate([labeled[2], labeled[3]], axis=1)
    overview = np.concatenate([top, bot], axis=0)
    ov_path = out_dir / "overview.png"
    Image.fromarray(overview, mode="RGB").save(ov_path)
    paths["overview"] = str(ov_path)
    return paths


# ---------------------------------------------------------------------------
# Detailed Geometric, Gradient, Alignment, and Normal Diagnostics
# ---------------------------------------------------------------------------

def _edge_alignment_metrics(depth: np.ndarray, alpha: np.ndarray | None) -> dict[str, float]:
    """Compute edge IoU and symmetric Hausdorff distance (px) between depth & alpha edges."""
    if alpha is None:
        return {"available": False, "edge_iou_tol2px": 0.0, "hausdorff_p95_px": 0.0, "hausdorff_max_px": 0.0}

    h, w = depth.shape[:2]
    max_work = 384
    sc = min(1.0, max_work / float(max(h, w)))
    ww, wh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))

    d_s = cv2.resize(depth.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA)
    a_s = cv2.resize(alpha.astype(np.float32), (ww, wh), interpolation=cv2.INTER_AREA)

    gx_d = cv2.Sobel(d_s, cv2.CV_32F, 1, 0, ksize=3)
    gy_d = cv2.Sobel(d_s, cv2.CV_32F, 0, 1, ksize=3)
    g_d = np.hypot(gx_d, gy_d)
    d_thr = max(0.025, float(np.percentile(g_d, 90)))
    d_edges = (g_d >= d_thr).astype(np.uint8)

    a_bin = (a_s >= 0.5).astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)
    a_edges = cv2.morphologyEx(a_bin, cv2.MORPH_GRADIENT, k3)

    if int(d_edges.sum()) < 8 or int(a_edges.sum()) < 8:
        return {"available": True, "edge_iou_tol2px": 0.0, "hausdorff_p95_px": 0.0, "hausdorff_max_px": 0.0}

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    d_dil = cv2.dilate(d_edges, k_tol) > 0
    a_dil = cv2.dilate(a_edges, k_tol) > 0
    inter = int(np.sum(d_dil & a_dil))
    union = int(np.sum(d_dil | a_dil))
    iou = float(inter) / float(max(union, 1))

    # Asymmetric & symmetric distance transform along alpha contour vs depth edge
    dt_to_d = cv2.distanceTransform((1 - d_edges).astype(np.uint8), cv2.DIST_L2, 5)
    dt_to_a = cv2.distanceTransform((1 - a_edges).astype(np.uint8), cv2.DIST_L2, 5)
    a_to_d = dt_to_d[a_edges > 0]
    d_to_a = dt_to_a[d_edges > 0]
    # Scale back to original working pixel space
    inv_sc = 1.0 / max(sc, 1e-4)
    p95 = float(max(np.percentile(a_to_d, 95), np.percentile(d_to_a, 95))) * inv_sc
    hmax = float(max(a_to_d.max(), d_to_a.max())) * inv_sc
    return {
        "available": True,
        "edge_iou_tol2px": round(iou, 4),
        "hausdorff_p95_px": round(p95, 2),
        "hausdorff_max_px": round(hmax, 2),
    }


def _gradient_histogram(arr: np.ndarray, mask: np.ndarray, bins: int = 20) -> dict[str, Any]:
    gy, gx = np.gradient(arr.astype(np.float32))
    gmag = np.hypot(gx, gy)
    vals = gmag[mask]
    if vals.size == 0:
        return {"count": 0, "mean": 0.0, "p95": 0.0, "max": 0.0, "bins": [], "counts": []}
    hi = max(0.05, float(np.percentile(vals, 99.5)))
    counts, edges = np.histogram(np.clip(vals, 0.0, hi), bins=bins, range=(0.0, hi))
    return {
        "count": int(vals.size),
        "mean": round(float(vals.mean()), 6),
        "p95": round(float(np.percentile(vals, 95)), 6),
        "max": round(float(vals.max()), 6),
        "edges": [round(float(x), 6) for x in edges.tolist()],
        "counts": [int(c) for c in counts.tolist()],
    }


def _analyze_foreground_mesh(
    glb_path: Path,
    *,
    fg_mask_grid: np.ndarray | None,
    face_weight_grid: np.ndarray | None,
    z_unbeveled_grid: np.ndarray | None = None,
    camera_z: float | None = None,
    fov_deg: float | None = None,
) -> dict[str, Any]:
    import trimesh
    from ternary_ai.ai.mesh_health import _classify_boundary_loops, analyze_mesh_health

    loaded = trimesh.load(str(glb_path))
    parts_info: dict[str, Any] = {}
    fg_mesh = None
    total_parts = 0

    if isinstance(loaded, trimesh.Scene):
        for name, g in loaded.geometry.items():
            if not (hasattr(g, "vertices") and hasattr(g, "faces")):
                continue
            comps = g.split(only_watertight=False)
            total_parts += len(comps)
            parts_info[str(name)] = {
                "vertices": int(len(g.vertices)),
                "faces": int(len(g.faces)),
                "components": int(len(comps)),
            }
            if str(name) == "foreground":
                fg_mesh = g
        if fg_mesh is None and loaded.geometry:
            first_name = max(loaded.geometry.keys(), key=lambda k: len(loaded.geometry[k].faces))
            fg_mesh = loaded.geometry[first_name]
    elif hasattr(loaded, "vertices") and hasattr(loaded, "faces"):
        fg_mesh = loaded
        comps = loaded.split(only_watertight=False)
        total_parts = len(comps)
        parts_info["mesh"] = {
            "vertices": int(len(loaded.vertices)),
            "faces": int(len(loaded.faces)),
            "components": int(len(comps)),
        }

    if fg_mesh is None or len(fg_mesh.faces) == 0:
        return {"error": "empty mesh", "total_parts": 0}

    v = np.asarray(fg_mesh.vertices, dtype=np.float32)
    f = np.asarray(fg_mesh.faces, dtype=np.int64)
    vn = np.asarray(fg_mesh.vertex_normals, dtype=np.float32) if hasattr(fg_mesh, "vertex_normals") else np.zeros_like(v)

    nan_normals = int(np.sum(~np.all(np.isfinite(vn), axis=1)))
    n_lens = np.linalg.norm(vn, axis=1)
    zero_normals = int(np.sum(n_lens < 1e-5))

    health = analyze_mesh_health(v, f, is_closed_expected=False)

    # Map mesh vertices back onto fg_mask_grid using unbeveled perspective projection when available
    # (immune to both UV oblique warp AND Poisson silhouette bevel shrinkage!).
    uv = getattr(getattr(fg_mesh, "visual", None), "uv", None)
    inner_vert_mask = np.ones(len(v), dtype=bool)
    face_roi_vert_mask = np.ones(len(v), dtype=bool)
    if fg_mask_grid is not None:
        gh, gw = fg_mask_grid.shape
        er = (
            cv2.erode(
                fg_mask_grid.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        meta = getattr(fg_mesh, "metadata", {}) or {}
        cam_z = float(camera_z if camera_z is not None else meta.get("camera_z", 1.5))
        fov_d = float(fov_deg if fov_deg is not None else meta.get("fov_deg", 55.0))
        focal = (gh * 0.5) / math.tan(math.radians(np.clip(fov_d, 15.0, 120.0)) * 0.5)
        cx_g, cy_g = (gw - 1) * 0.5, (gh - 1) * 0.5
        z_cam = np.maximum(cam_z - v[:, 2], 0.15)
        z_proj = z_cam.copy()
        if z_unbeveled_grid is not None and z_unbeveled_grid.shape == (gh, gw):
            for _ in range(3):
                c_tmp = np.clip(np.round((v[:, 0] * focal / z_proj) + cx_g).astype(np.int32), 0, gw - 1)
                r_tmp = np.clip(np.round((-v[:, 1] * focal / z_proj) + cy_g).astype(np.int32), 0, gh - 1)
                z_proj = np.maximum(z_unbeveled_grid[r_tmp, c_tmp].astype(np.float32), 0.15)
        col_p = (v[:, 0] * focal / z_proj) + cx_g
        row_p = (-v[:, 1] * focal / z_proj) + cy_g
        ci = np.clip(np.round(col_p).astype(np.int32), 0, gw - 1)
        ri = np.clip(np.round(row_p).astype(np.int32), 0, gh - 1)
        inner_vert_mask = er[ri, ci]
        if face_weight_grid is not None:
            face_roi_vert_mask = (face_weight_grid[ri, ci] >= 0.30) & er[ri, ci]
        else:
            face_roi_vert_mask = inner_vert_mask
    elif uv is not None and len(uv) == len(v):
        pass

    # Open boundary edges strictly inside inner_fg: count all non-outer-perimeter loop edges & hole edges
    _, _, _, all_loops, hole_loops = _classify_boundary_loops(v, f, is_closed_expected=False)
    outer_edge_set: set[tuple[int, int]] = set()
    if all_loops:
        def _loop_span_diag(lp: list[tuple[int, int]]) -> float:
            pts = v[[e[0] for e in lp]]
            return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))

        outer_lp = max(all_loops, key=lambda lp: (_loop_span_diag(lp), len(lp)))
        outer_edge_set = {(min(a, b), max(a, b)) for a, b in outer_lp}

    dir_e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    sorted_e = np.sort(dir_e, axis=1)
    e_view = np.ascontiguousarray(sorted_e).view(np.dtype([("u", np.int64), ("v", np.int64)])).ravel()
    _, first_idx, counts = np.unique(e_view, return_index=True, return_counts=True)
    bnd_edges = sorted_e[first_idx[counts == 1]]
    bnd_inside_inner_fg = 0
    if len(bnd_edges) > 0:
        for u_i, v_i in bnd_edges.tolist():
            key = (u_i, v_i) if u_i <= v_i else (v_i, u_i)
            if key not in outer_edge_set:
                bnd_inside_inner_fg += 1
        hole_edge_total = sum(len(lp) for lp in hole_loops)
        bnd_inside_inner_fg = max(bnd_inside_inner_fg, hole_edge_total)

    # Dihedral angles on adjacent triangles inside inner fg & inside face ROI
    adj = np.asarray(fg_mesh.face_adjacency, dtype=np.int64)
    fn = np.asarray(fg_mesh.face_normals, dtype=np.float64)
    inner_face_mask = np.all(inner_vert_mask[f], axis=1)
    face_roi_mask = np.all(face_roi_vert_mask[f], axis=1)

    def _dihedral_stats(mask_f: np.ndarray) -> dict[str, float]:
        if len(adj) == 0 or not np.any(mask_f):
            return {"pairs": 0, "pct_gt_20deg": 0.0, "pct_gt_25deg": 0.0, "mean_deg": 0.0}
        pair_ok = mask_f[adj[:, 0]] & mask_f[adj[:, 1]]
        if not np.any(pair_ok):
            return {"pairs": 0, "pct_gt_20deg": 0.0, "pct_gt_25deg": 0.0, "mean_deg": 0.0}
        dots = np.clip(np.einsum("ij,ij->i", fn[adj[pair_ok, 0]], fn[adj[pair_ok, 1]]), -1.0, 1.0)
        angles = np.degrees(np.arccos(dots))
        return {
            "pairs": int(angles.size),
            "pct_gt_20deg": round(float(np.mean(angles > 20.0) * 100.0), 3),
            "pct_gt_25deg": round(float(np.mean(angles > 25.0) * 100.0), 3),
            "mean_deg": round(float(np.mean(angles)), 3),
        }

    return {
        "total_scene_parts": total_parts,
        "parts": parts_info,
        "fg_components": health.component_count,
        "fg_largest_component_ratio": health.largest_component_ratio,
        "fg_non_manifold_edges": health.non_manifold_edge_count,
        "fg_degenerate_faces": health.degenerate_face_count,
        "fg_interior_holes": health.interior_hole_count,
        "fg_boundary_edges_total": health.boundary_edge_count,
        "open_boundary_edges_inside_inner_fg": bnd_inside_inner_fg,
        "nan_normals": nan_normals,
        "zero_length_normals": zero_normals,
        "dihedral_inner_fg": _dihedral_stats(inner_face_mask),
        "dihedral_face_roi": _dihedral_stats(face_roi_mask),
    }


async def _run_single_case(
    scheduler: Any,
    image_path: Path,
    req_kwargs: dict[str, Any],
    case_name: str,
    render_dir: Path,
) -> dict[str, Any]:
    import torch
    from ternary_ai.ai import mesh_builder as mb_mod
    from ternary_ai.distributed.schemas import ReconstructRequest

    captured: dict[str, Any] = {}
    orig_build = mb_mod.MeshBuilder.build
    orig_extract = mb_mod._extract_clean_foreground_mask
    orig_face_w = mb_mod._estimate_face_weight_map
    orig_poisson = mb_mod._apply_silhouette_inflation_poisson

    def _wrap_extract(*args: Any, **kwargs: Any) -> Any:
        res = orig_extract(*args, **kwargs)
        captured["fg_mask_grid"] = res[0]
        return res

    def _wrap_face_w(*args: Any, **kwargs: Any) -> Any:
        res = orig_face_w(*args, **kwargs)
        captured["face_weight_grid"] = res
        return res

    def _wrap_poisson(z_unbev: Any, *args: Any, **kwargs: Any) -> Any:
        captured["z_unbeveled_grid"] = np.asarray(z_unbev, dtype=np.float32).copy()
        return orig_poisson(z_unbev, *args, **kwargs)

    def _wrap_build(self_b: Any, rgb: Any, depth: Any, *args: Any, **kwargs: Any) -> Any:
        captured["raw_depth_input"] = np.asarray(depth, dtype=np.float32).copy()
        captured["raw_alpha_input"] = (
            np.asarray(kwargs.get("mask"), dtype=np.float32).copy()
            if kwargs.get("mask") is not None
            else (
                np.asarray(kwargs.get("fg_subject_mask"), dtype=np.float32).copy()
                if kwargs.get("fg_subject_mask") is not None
                else None
            )
        )
        res_b = orig_build(self_b, rgb, depth, *args, **kwargs)
        captured["camera_z"] = getattr(res_b, "camera_z", None)
        captured["fov_deg"] = getattr(res_b, "fov_deg", kwargs.get("fov_deg"))
        return res_b

    mb_mod.MeshBuilder.build = _wrap_build  # type: ignore[method-assign]
    mb_mod._extract_clean_foreground_mask = _wrap_extract
    mb_mod._estimate_face_weight_map = _wrap_face_w
    mb_mod._apply_silhouette_inflation_poisson = _wrap_poisson

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    try:
        req = ReconstructRequest(source_name=image_path.name, **req_kwargs)
        res = await scheduler.reconstruct(image_path.read_bytes(), req)
    finally:
        mb_mod.MeshBuilder.build = orig_build  # type: ignore[method-assign]
        mb_mod._extract_clean_foreground_mask = orig_extract
        mb_mod._estimate_face_weight_map = orig_face_w
        mb_mod._apply_silhouette_inflation_poisson = orig_poisson

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    peak_vram_gb = round(float(torch.cuda.max_memory_allocated()) / 1e9, 3) if torch.cuda.is_available() else 0.0

    job_dir = scheduler.get_job_dir(res.job_id)
    glb_path = job_dir / res.files["glb"]

    raw_depth = captured.get("raw_depth_input")
    raw_alpha = captured.get("raw_alpha_input")
    fg_mask_grid = captured.get("fg_mask_grid")
    face_weight_grid = captured.get("face_weight_grid")

    # Compute unique float32 depth counts and gradient histograms at working resolution
    unique_face_roi = 0
    unique_fg_roi = 0
    grad_face_roi: dict[str, Any] = {}
    grad_silhouette: dict[str, Any] = {}
    alignment: dict[str, float] = {}
    culled_inside_fg = 0

    if raw_depth is not None:
        dh, dw = raw_depth.shape[:2]
        if fg_mask_grid is not None:
            fg_full = cv2.resize(fg_mask_grid.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
        elif raw_alpha is not None:
            fg_full = cv2.resize(raw_alpha, (dw, dh), interpolation=cv2.INTER_LINEAR) >= 0.48
        else:
            fg_full = raw_depth >= np.median(raw_depth)

        if face_weight_grid is not None:
            fw_full = cv2.resize(face_weight_grid, (dw, dh), interpolation=cv2.INTER_LINEAR)
            face_roi = fg_full & (fw_full >= 0.30)
        else:
            face_roi = cv2.erode(fg_full.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0

        unique_fg_roi = int(np.unique(raw_depth[fg_full]).size) if np.any(fg_full) else 0
        unique_face_roi = int(np.unique(raw_depth[face_roi]).size) if np.any(face_roi) else unique_fg_roi

        k_rim = np.ones((5, 5), dtype=np.uint8)
        sil_band = (cv2.dilate(fg_full.astype(np.uint8), k_rim) > 0) & (~(cv2.erode(fg_full.astype(np.uint8), k_rim) > 0))
        grad_face_roi = _gradient_histogram(raw_depth, face_roi)
        grad_silhouette = _gradient_histogram(raw_depth, sil_band)

        if raw_alpha is not None:
            a_rs = cv2.resize(raw_alpha, (dw, dh), interpolation=cv2.INTER_LINEAR) if raw_alpha.shape != (dh, dw) else raw_alpha
            alignment = _edge_alignment_metrics(raw_depth, a_rs)

        # Estimate interior culled triangles inside foreground mask from health + face comparison
        if fg_mask_grid is not None:
            gh, gw = fg_mask_grid.shape
            r_idx = np.arange(gh - 1, dtype=np.int32)[:, None]
            c_idx = np.arange(gw - 1, dtype=np.int32)[None, :]
            v00 = (r_idx * gw + c_idx).reshape(-1)
            fg_flat = fg_mask_grid.reshape(-1)
            expected_fg_tris = int(np.sum(fg_flat[v00] & fg_flat[v00 + 1] & fg_flat[v00 + gw])) + int(
                np.sum(fg_flat[v00 + 1] & fg_flat[v00 + gw] & fg_flat[v00 + gw + 1])
            )
            import trimesh
            loaded_glb = trimesh.load(str(glb_path))
            if isinstance(loaded_glb, trimesh.Scene) and "foreground" in loaded_glb.geometry:
                actual_fg_tris = int(len(loaded_glb.geometry["foreground"].faces))
            else:
                actual_fg_tris = int(res.face_count)
            culled_inside_fg = max(0, expected_fg_tris - actual_fg_tris)

    mesh_stats = _analyze_foreground_mesh(
        glb_path,
        fg_mask_grid=fg_mask_grid,
        face_weight_grid=face_weight_grid,
        z_unbeveled_grid=captured.get("z_unbeveled_grid"),
        camera_z=captured.get("camera_z") if captured.get("camera_z") is not None else getattr(res, "camera_z", None),
        fov_deg=captured.get("fov_deg") if captured.get("fov_deg") is not None else getattr(res, "fov_deg", None),
    )
    render_paths = render_mesh_views(glb_path, render_dir / case_name)

    stage_list = [s.model_dump() for s in res.stages]
    bottlenecks = [
        {"stage": s["stage"], "duration_ms": s["duration_ms"], "node": s["node_id"]}
        for s in stage_list
        if float(s["duration_ms"]) >= 10000.0
    ]

    return {
        "case": case_name,
        "image": str(image_path),
        "job_id": res.job_id,
        "selected_engine": res.selected_engine,
        "execution_mode": res.execution_mode,
        "nodes_used": res.nodes_used,
        "wall_ms": wall_ms,
        "reported_total_ms": res.total_ms,
        "peak_vram_gb": peak_vram_gb,
        "vertex_count": res.vertex_count,
        "face_count": res.face_count,
        "culled_faces_reported": res.culled_faces,
        "culled_faces_inside_fg_est": culled_inside_fg,
        "unique_depth_face_roi": unique_face_roi,
        "unique_depth_fg_roi": unique_fg_roi,
        "grad_hist_face_roi": grad_face_roi,
        "grad_hist_silhouette": grad_silhouette,
        "depth_matte_alignment": alignment,
        "mesh_topology": mesh_stats,
        "mesh_health": res.mesh_health,
        "stages": stage_list,
        "timing_breakdown": res.timing_breakdown,
        "bottlenecks_over_10s": bottlenecks,
        "renders": render_paths,
        "glb_path": str(glb_path),
    }


async def _warmup_scheduler(scheduler: Any, image_path: Path) -> float:
    """Warm up Depth Pro + CUDA kernels once before timed High portrait benchmarks."""
    from ternary_ai.distributed.schemas import ReconstructRequest

    if not image_path.is_file():
        return 0.0
    t0 = time.perf_counter()
    req = ReconstructRequest(
        source_name=image_path.name,
        quality="high",
        scene_preset="portrait",
        routing_policy="auto",
        isolate_foreground=False,
        auto_repair=False,
        oblique_synthesis=False,
        ternary_compress=False,
    )
    await scheduler.reconstruct(image_path.read_bytes(), req)
    warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(f"[warmup] DepthPro + CUDA warmup completed in {warmup_ms:.1f}ms", flush=True)
    return warmup_ms


async def run_diagnostics(args: argparse.Namespace) -> dict[str, Any]:
    from ternary_ai.config import load_settings
    from ternary_ai.distributed.registry import NodeRegistry
    from ternary_ai.distributed.scheduler import DistributedScheduler
    from ternary_ai.presets import PresetStore

    cfg = load_settings()
    cfg.models_dir = REPO_ROOT / "models"
    cfg.outputs_dir = REPO_ROOT / "outputs" / "diag_runs"
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    registry = NodeRegistry(
        edge_host_lan=cfg.edge_host_lan,
        edge_host_tailscale=cfg.edge_host_tailscale,
        edge_port=cfg.edge_port,
        edge_api_key=cfg.edge_api_key,
        probe_timeout_s=1.5,
    )
    await registry.probe_all(force=True)

    scheduler = DistributedScheduler(settings=cfg, registry=registry)
    store = PresetStore()
    portrait_preset = store.get_preset("portrait")

    mode_defs: dict[str, tuple[Path, dict[str, Any]]] = {
        "portrait_high": (
            Path(args.image),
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
        ),
        "portrait_isolated": (
            Path(args.image),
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
        ),
        "natural_portrait_preset": (
            Path(args.image),
            portrait_preset.params.model_dump() if portrait_preset is not None else {
                "quality": "high",
                "scene_preset": "portrait",
                "discontinuity_threshold": 0.08,
            },
        ),
        "sample_sculpture": (
            Path(args.sample),
            {
                "quality": "high",
                "scene_preset": "auto",
                "routing_policy": "auto",
                "discontinuity_threshold": 0.08,
                "auto_repair": True,
                "ternary_compress": True,
            },
        ),
    }

    selected = [m.strip() for m in args.modes.split(",") if m.strip()]
    results: dict[str, Any] = {
        "edge_healthy": registry.is_edge_healthy(),
        "edge_endpoint": registry.get_edge_endpoint(),
        "cases": {},
    }

    try:
        warmup_ms = await _warmup_scheduler(scheduler, Path(args.image))
        results["warmup_ms"] = warmup_ms
        for name in selected:
            if name not in mode_defs:
                continue
            img_p, req_kw = mode_defs[name]
            if not img_p.is_file():
                results["cases"][name] = {"error": f"Image not found: {img_p}"}
                continue
            print(f"[diagnose] Running {name} on {img_p.name} ...", flush=True)
            case_res = await _run_single_case(scheduler, img_p, req_kw, name, Path(args.render_dir))
            results["cases"][name] = case_res
            print(
                f"[diagnose] {name}: wall={case_res['wall_ms']:.1f}ms, "
                f"culled={case_res['culled_faces_reported']} (fg_est={case_res['culled_faces_inside_fg_est']}), "
                f"fg_parts={case_res['mesh_topology'].get('fg_components')}, "
                f"uniq_face_d={case_res['unique_depth_face_roi']}, "
                f"dihedral>20={case_res['mesh_topology'].get('dihedral_face_roi', {}).get('pct_gt_20deg')}%",
                flush=True,
            )
    finally:
        await scheduler.close()
        await registry.stop()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[diagnose] Wrote {out_path}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose TernaryUnityAI portrait mesh quality & performance.")
    parser.add_argument("--image", default=r"C:\Users\silo1\iCloudPhotos\Photos\IMG_1147.JPG")
    parser.add_argument("--sample", default=str(REPO_ROOT / "examples" / "sample_scenes" / "studio_sculpture.png"))
    parser.add_argument("--out-json", default=str(REPO_ROOT / "artifacts" / "baseline_diagnostics.json"))
    parser.add_argument("--render-dir", default=str(REPO_ROOT / "artifacts" / "baseline_renders"))
    parser.add_argument("--modes", default="portrait_high,portrait_isolated,sample_sculpture")
    args = parser.parse_args()
    asyncio.run(run_diagnostics(args))


if __name__ == "__main__":
    main()
