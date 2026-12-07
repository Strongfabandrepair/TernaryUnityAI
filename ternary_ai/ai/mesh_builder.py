"""Edge-aware Layered 2.5D/3D PBR Mesh Reconstruction from RGB + Depth + Ternary Mask.

Features:
- Pure depth-space bilateral denoising (zero RGB-to-depth texture leakage)
- Robust percentile soft-clamping + face-localized mid-band sculptural relief
  (crisp eyes, nose wings, lips, brow ridge in portraits; silky-smooth clothing)
- Smooth 2D Euclidean thickness-field silhouette inflation for natural rounded
  3D cranial & torso volume (~0.55-0.70x head depth/width) with zero sawtooth rims
- Physically calibrated inverse-depth (disparity -> metric Z) perspective unprojection
  with vertical-FOV alignment and optical-axis pivot centering
- Balanced-ternary discontinuity classification (via ``ternary_ai.ternary_core.depth_mask``)
- Seamless Two-Layer Layered Depth Mesh (LDM) reconstruction when macro cliffs exist:
  * Foreground layer: optional neural RGB subject matte (e.g. RMBG-1.4) with
    sub-pixel smoothed contour, shrink-free Taubin boundary smoothing (zero ghost
    ring), rim-depth stabilization, downhill UV biasing on internal occlusion skirts
    (zero smeared chin skin onto collar), and selective Taubin surface smoothing
  * Background layer: RANSAC multi-plane architectural depth fitting (zero wall
    bowing, creases, or embossed graphics) + depth-layer-separated RGB inpainting
    behind the dilated foreground silhouette (zero bright-sky bleed into walls)
- Separate native-resolution GLB primitives/materials per layer (zero atlas halving!)
- Denoised, cliff-zeroed analytical tangent-space PBR normal, AO, and roughness maps
- Multi-format export: glTF 2.0 binary (``.glb``), Wavefront ``.obj`` + ``.mtl``,
  vertex-colored ``.ply``, and diagnostic PNGs
- Optional ``open3d`` Screened Poisson surface reconstruction when installed
"""

from __future__ import annotations

import gc
import io
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from ternary_ai.ai.depth_gpu import normalize_depth, to_rgb_uint8
from ternary_ai.ai.depth_matte_fusion import fuse_depth_with_matte
from ternary_ai.ai.depth_onnx import _resize_depth, _resize_rgb
from ternary_ai.ai.gpu_geometry import (
    bilateral_depth_gpu,
    compute_vertex_normals_gpu,
    fit_ransac_line_gpu,
    fit_ransac_plane_gpu,
    gaussian_blur_gpu,
    is_cuda_geometry_available,
    solve_screened_poisson_gpu,
    taubin_smooth_gpu,
)
from ternary_ai.ai.head_3dmm_360 import (
    Head3DMMFit,
    build_closed_360_back_shell,
    detect_ear_protrusion_mask,
    fit_3dmm_head_pose,
    regularize_foreshortened_cheek_geometry,
    synthesize_oblique_unwrapped_foreground,
)
from ternary_ai.ai.mesh_health import MeshHealthReport, analyze_mesh_health, repair_mesh_topology
from ternary_ai.ai.models import default_models_dir
from ternary_ai.ai.normal_baker import bake_pbr_maps
from ternary_ai.ternary_core.depth_mask import (
    compute_semantic_ternary_topology_mask,
    compute_ternary_discontinuity_mask,
    mask_to_rgb,
)

logger = logging.getLogger(__name__)

_LAMA_MODEL_CACHE: dict[str, Any] = {"model": None, "attempted": False}


@dataclass
class MeshBuildResult:
    """Metadata and output paths produced by :meth:`MeshBuilder.build`."""

    job_id: str
    vertex_count: int
    face_count: int
    culled_faces: int
    discontinuity_ratio: float
    bounds_min: list[float]
    bounds_max: list[float]
    build_ms: float
    reconstructed_with: str = "layered-depth-mesh"
    geometry_backend: str = "cpu"
    full_360: bool = False
    oblique_synthesis: bool = False
    head_yaw_deg: float | None = None
    camera_z: float = 1.5
    fov_deg: float = 55.0
    files: dict[str, str] = field(default_factory=dict)
    filenames: dict[str, str] = field(default_factory=dict)
    mesh_health: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    if sigma >= 2.0 and arr.size >= 65536:
        gpu = gaussian_blur_gpu(arr, sigma)
        if gpu is not None:
            return gpu
    try:
        import cv2

        ksize = max(3, int(round(sigma * 4.0)) | 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (ksize, ksize), sigmaX=sigma)
    except ImportError:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)


def _bilateral_depth(depth: np.ndarray, sigma_color: float, sigma_space: float) -> np.ndarray:
    """Edge-preserving bilateral filter on [0, 1] float32 depth (zero RGB texture leakage)."""
    d = depth.astype(np.float32, copy=False)
    h, w = d.shape
    if max(h, w) >= 96 and sigma_space >= 3.5:
        gpu = bilateral_depth_gpu(d, sigma_color=sigma_color, sigma_space=sigma_space)
        if gpu is not None:
            return gpu
    try:
        import cv2

        if sigma_space > 10.0 and max(h, w) > 180:
            # Cap working resolution and kernel diameter so CPU fallback stays < 20 ms
            target_max = 256.0 if sigma_space > 18.0 else 384.0
            scale = min(0.5, target_max / float(max(h, w)))
            sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            small = cv2.resize(d, (sw, sh), interpolation=cv2.INTER_AREA)
            sp_s = float(sigma_space * scale)
            diam = min(15, max(5, int(round(sp_s * 2.5)) | 1))
            filt = cv2.bilateralFilter(
                small,
                d=diam,
                sigmaColor=float(sigma_color),
                sigmaSpace=sp_s,
            )
            return cv2.resize(filt, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        diam = min(15, max(5, int(round(sigma_space * 2.5)) | 1))
        return cv2.bilateralFilter(
            d,
            d=diam,
            sigmaColor=float(sigma_color),
            sigmaSpace=float(sigma_space),
        ).astype(np.float32)
    except ImportError:
        return _blur_2d(d, sigma=min(3.0, sigma_space * 0.25))


def _masked_gaussian_smooth(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized-convolution Gaussian smoothing strictly inside ``mask`` (never crosses boundary)."""
    if sigma <= 0.0 or not np.any(mask):
        return arr.astype(np.float32, copy=False)
    w = mask.astype(np.float32)
    num = _blur_2d(arr.astype(np.float32) * w, sigma=sigma)
    den = np.maximum(_blur_2d(w, sigma=sigma), 1e-6)
    smoothed = num / den
    return np.where(mask, smoothed, arr).astype(np.float32)


def _soft_clamp_depth_percentiles(depth: np.ndarray) -> np.ndarray:
    """Soft-clamp extreme near/far outlier tails (e.g. close sleeve corner) via smooth tanh."""
    d = normalize_depth(depth)
    p_low = float(np.percentile(d, 2.0))
    p_high = float(np.percentile(d, 97.5))
    span = p_high - p_low
    if span < 0.05:
        return d

    top_tail = float(d.max()) - p_high
    bot_tail = p_low - float(d.min())
    if top_tail < 0.04 and bot_tail < 0.04:
        return d

    u = (d - p_low) / span
    compressed = np.where(
        u > 1.0,
        1.0 + 0.075 * np.tanh((u - 1.0) / 0.14),
        np.where(u < 0.0, 0.075 * np.tanh(u / 0.14), u),
    )
    return normalize_depth(compressed.astype(np.float32))


def _estimate_face_weight_map(
    rgb_grid: np.ndarray,
    fg_mask: np.ndarray,
) -> np.ndarray:
    """Locate the smooth elliptical head/face focus region inside a foreground subject.

    Uses the upper crown & width geometry of ``fg_mask`` refined by skin-chroma
    likelihood (YCrCb, inclusive across all skin tones) so facial anatomy (eyes,
    nose wings, lips, brow) receives crisp mid-band sculptural relief while
    clothing and background remain silky-smooth.
    """
    h, w = fg_mask.shape
    fg_ys = np.flatnonzero(np.any(fg_mask, axis=1))
    if fg_ys.size < 16:
        return np.zeros((h, w), dtype=np.float32)

    y_top = int(fg_ys[0])
    y_bot = int(fg_ys[-1])
    fg_h = max(1, y_bot - y_top + 1)

    # Measure upper-foreground head width (~16-24% down from top crown)
    probe_y0 = min(y_bot, y_top + int(0.14 * fg_h))
    probe_y1 = min(y_bot, y_top + int(0.28 * fg_h))
    widths: list[float] = []
    centers_x: list[float] = []
    for r in range(probe_y0, probe_y1 + 1):
        xs = np.flatnonzero(fg_mask[r])
        if xs.size >= 8:
            widths.append(float(xs[-1] - xs[0] + 1))
            centers_x.append(0.5 * float(xs[0] + xs[-1]))

    if not widths:
        return np.zeros((h, w), dtype=np.float32)

    head_w = float(np.median(widths))
    head_cx = float(np.median(centers_x))
    head_cy = float(y_top) + 0.62 * head_w

    # Optional refinement using broad inclusive YCrCb skin-chroma cluster in upper fg
    try:
        import cv2

        ycrcb = cv2.cvtColor(rgb_grid, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        y_lum = ycrcb[:, :, 0]
        skin = (
            fg_mask
            & (y_lum >= 35)
            & (cr >= 130)
            & (cr <= 180)
            & (cb >= 75)
            & (cb <= 135)
        )
        # Restrict to upper portion of foreground (within 1.5 * head_w of crown)
        rows_g, cols_g = np.mgrid[0:h, 0:w].astype(np.float32)
        upper_zone = (rows_g >= y_top) & (rows_g <= y_top + 1.55 * head_w)
        skin_upper = skin & upper_zone
        if int(skin_upper.sum()) >= max(40, int(0.08 * head_w * head_w)):
            sy, sx = np.nonzero(skin_upper)
            head_cx = float(np.median(sx))
            head_cy = float(np.median(sy))
            # Robust bounding radii from skin cluster
            rx = max(0.38 * head_w, float(np.percentile(sx, 95) - np.percentile(sx, 5)) * 0.58)
            ry = max(0.46 * head_w, float(np.percentile(sy, 95) - np.percentile(sy, 5)) * 0.60)
        else:
            rx = 0.48 * head_w
            ry = 0.56 * head_w
    except Exception:
        rows_g, cols_g = np.mgrid[0:h, 0:w].astype(np.float32)
        rx = 0.48 * head_w
        ry = 0.56 * head_w

    # Smooth Gaussian-feathered face ellipse strictly inside fg_mask
    norm_r2 = ((cols_g - head_cx) / max(rx, 8.0)) ** 2 + ((rows_g - head_cy) / max(ry, 8.0)) ** 2
    w_face = np.exp(-0.95 * np.maximum(0.0, norm_r2 - 0.35)).astype(np.float32)
    w_face = np.where(norm_r2 <= 1.8, w_face, 0.0) * fg_mask.astype(np.float32)
    return np.clip(_blur_2d(w_face, sigma=max(3.0, head_w * 0.06)), 0.0, 1.0)


def _sculpt_foreground_relief(
    depth: np.ndarray,
    fg_mask: np.ndarray | None = None,
    face_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Apply crisp mid-band sculptural relief inside the face while keeping clothing silky-smooth.

    - Face region (`face_weight`): light denoise (`sigma≈0.9`) + strong mid-band boost
      (`gain=1.95`) so eye sockets, nose bridge/wings, nostrils, lips, and brow read crisply.
    - Non-face foreground (jacket/clothing): heavier denoise (`sigma≈2.5`) + gentle boost
      (`gain=0.45`) so fabric stays clean and sculptural without crumpled-foil noise.
    - Background: 0% modification.
    """
    d = depth.astype(np.float32)
    h, w = d.shape
    if min(h, w) < 24:
        return d

    if fg_mask is not None and np.any(fg_mask):
        # Smooth clothing pass
        d_body_smooth = _masked_gaussian_smooth(d, fg_mask, sigma=max(2.4, min(h, w) / 140.0))
        # Soft anatomical face pass (sigma ~ 2.5-3.0px at 512 grid -> soft concave eye bowls, zero gouged slits)
        d_face_clean = _masked_gaussian_smooth(d, fg_mask, sigma=max(2.2, min(h, w) / 185.0))

        wf = face_weight if face_weight is not None else np.zeros((h, w), dtype=np.float32)
        d_base_input = d_body_smooth * (1.0 - wf) + d_face_clean * wf

        # Attenuate relief right at the outermost 5px rim so silhouettes stay clean
        try:
            import cv2

            pad_m = np.pad(fg_mask.astype(np.uint8), 1, mode="edge")
            dist_in = cv2.distanceTransform(pad_m, cv2.DIST_L2, 5)[1:-1, 1:-1]
            w_edge = np.clip(dist_in / max(5.5, min(h, w) / 60.0), 0.0, 1.0)
        except ImportError:
            w_edge = fg_mask.astype(np.float32)

        # Subtle natural face relief (DA-V2 Large already has strong nose/eye depth -> avoid Pinocchio beak!)
        d_face_base = _bilateral_depth(d_face_clean, sigma_color=0.085, sigma_space=max(10.0, min(h, w) / 32.0))
        detail_face = np.clip(d_face_clean - d_face_base, -0.012, 0.022)

        # Gentle sculptural macro volume
        d_macro_base = _bilateral_depth(d_body_smooth, sigma_color=0.14, sigma_space=max(24.0, min(h, w) / 5.5))
        detail_macro = np.clip(d_body_smooth - d_macro_base, -0.045, 0.045)

        boost = w_edge * (wf * (0.35 * detail_face + 0.25 * detail_macro) + (1.0 - wf) * (0.25 * detail_macro))
        boost = np.where(
            boost >= 0.0,
            boost * np.clip((1.0 - d_base_input) / 0.06, 0.0, 1.0),
            boost * np.clip(d_base_input / 0.06, 0.0, 1.0),
        )
        return np.clip(d_base_input + boost, 0.0, 1.0).astype(np.float32)

    # Single-layer fallback (smooth scenes / foreground cutout)
    d_clean = _bilateral_depth(d, sigma_color=0.045, sigma_space=max(3.0, min(h, w) / 110.0))
    padded = np.pad(d, 1, mode="edge")
    max_jump = np.maximum(
        np.maximum(np.abs(d - padded[:-2, 1:-1]), np.abs(d - padded[2:, 1:-1])),
        np.maximum(np.abs(d - padded[1:-1, :-2]), np.abs(d - padded[1:-1, 2:])),
    )
    cliff = (max_jump >= 0.04).astype(np.float32)
    w_region = np.clip(1.0 - _blur_2d(cliff, sigma=max(2.5, min(h, w) / 80.0)), 0.0, 1.0)
    d_base_mid = _bilateral_depth(d_clean, sigma_color=0.13, sigma_space=max(22.0, min(h, w) / 5.5))
    detail_mid = np.clip(d_clean - d_base_mid, -0.08, 0.08)
    return np.clip(d_clean + w_region * (1.0 * detail_mid), 0.0, 1.0).astype(np.float32)


def _disparity_to_z(depth_norm: np.ndarray, depth_scale: float) -> np.ndarray:
    """Map normalized inverse-depth disparity [0, 1] (1=near, 0=far) to metric camera Z."""
    d = np.clip(depth_norm.astype(np.float32), 0.0, 1.0)
    z_near = 1.0
    z_far = z_near + max(0.25, 1.55 * float(depth_scale))
    inv_near = 1.0 / z_near
    inv_far = 1.0 / z_far
    disp = inv_far + d * (inv_near - inv_far)
    return (1.0 / np.maximum(disp, 1e-4)).astype(np.float32)


def _otsu_threshold_values(values: np.ndarray) -> float:
    """Compute Otsu threshold for a 1D float array in [0, 1]."""
    vals = np.clip(np.asarray(values, dtype=np.float32).ravel(), 0.0, 1.0)
    if vals.size < 4:
        return 0.5
    hist, edges = np.histogram(vals, bins=256, range=(0.0, 1.0))
    prob = hist.astype(np.float64) / max(hist.sum(), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(prob)
    w1 = 1.0 - w0
    mu0 = np.cumsum(prob * centers)
    mu_t = mu0[-1]
    denom = w0 * w1
    valid = denom > 1e-12
    between = np.zeros_like(prob)
    between[valid] = ((mu_t * w0[valid] - mu0[valid]) ** 2) / denom[valid]
    return float(centers[int(np.argmax(between))])


def _purify_foreground_mask_with_depth(
    fg_raw: np.ndarray,
    depth_grid: np.ndarray,
    discontinuity_threshold: float,
    *,
    min_area: int,
    primary_only: bool = False,
    user_selected: bool = False,
    protect_subject_interior: bool = False,
) -> np.ndarray:
    """Purify a binary foreground mask using depth consistency.

    1. Refuses to fill genuine background-depth through-holes (e.g. ponytail-to-neck
       gaps, arm-loop openings, webbed chair slots).
    2. Cuts strictly in-mask depth cliffs so disconnected background tendrils (e.g.
       thin chair rails behind an elbow) and background-depth pockets (e.g. grass
       visible through webbing) are cleanly ejected back to the background layer.
    3. Re-attaches 1-2 px depth-consistent rim pixels per surviving component without
       bridging across depth cliffs.
    """
    h, w = depth_grid.shape
    total_px = h * w
    mask_u8 = fg_raw.astype(np.uint8)
    try:
        import cv2
    except ImportError:
        return fg_raw.astype(bool)

    # Gentle 3x3 speckle cleanup only — NEVER use large closing kernels that bridge gaps!
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k3)
    fg_b = mask_u8 > 0
    if not np.any(fg_b):
        return fg_b

    # Prune thin recessed background tendrils (e.g. narrow metal chair rails / background
    # bars <= 7 px wide sticking off a hip or elbow at a deeper depth than the subject core)
    # without touching ears, fingers, or limbs that sit at or in front of body depth!
    k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    thick_core = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_thin) > 0
    thin_parts = fg_b & (~thick_core)
    if np.any(thick_core) and np.any(thin_parts):
        _, n_idx_t = cv2.distanceTransformWithLabels(
            (~thick_core).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        ty_c, tx_c = np.nonzero(thick_core)
        tc_ds = depth_grid[ty_c, tx_c]
        if int(n_idx_t.max()) == len(tc_ds):
            near_body_d = tc_ds[np.clip(n_idx_t - 1, 0, len(tc_ds) - 1)]
            # Drop thin tendrils that sit noticeably deeper behind the adjacent body
            recessed_tendril = thin_parts & ((near_body_d - depth_grid) > 0.022)
            if np.any(recessed_tendril):
                fg_b = fg_b & (~recessed_tendril)
                mask_u8 = fg_b.astype(np.uint8)

    # Strictly in-mask neighbor depth jumps
    g_in = np.zeros((h, w), dtype=np.float32)
    vy = fg_b[1:, :] & fg_b[:-1, :]
    dy = np.where(vy, np.abs(depth_grid[1:, :] - depth_grid[:-1, :]), 0.0)
    g_in[1:, :] = np.maximum(g_in[1:, :], dy)
    g_in[:-1, :] = np.maximum(g_in[:-1, :], dy)
    vx = fg_b[:, 1:] & fg_b[:, :-1]
    dx = np.where(vx, np.abs(depth_grid[:, 1:] - depth_grid[:, :-1]), 0.0)
    g_in[:, 1:] = np.maximum(g_in[:, 1:], dx)
    g_in[:, :-1] = np.maximum(g_in[:, :-1], dx)

    cliff_cut = max(0.045, min(0.11, float(discontinuity_threshold) * 0.78))
    n_raw, raw_lbls, raw_stats, _ = cv2.connectedComponentsWithStats(
        fg_b.astype(np.uint8), connectivity=8
    )
    raw_main_lbl = (
        1 + int(np.argmax(raw_stats[1:, cv2.CC_STAT_AREA])) if n_raw > 1 else 0
    )

    if protect_subject_interior:
        # Preserve cohesive subject interior (face/neck/hair/body) when guided by neural matte;
        # only prune tiny exterior islands (< 0.5% area) or background-depth stray blobs.
        coherent = fg_b
    else:
        coherent = fg_b & (g_in < cliff_cut)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(coherent.astype(np.uint8), connectivity=4)

    # Collect depth-coherent components above min_area
    bg_med = float(np.median(depth_grid[~fg_b])) if np.any(~fg_b) else 0.0
    comps: list[tuple[int, int, float, bool, bool, int, int]] = []
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comp_m = labels == lbl
        med_d = float(np.median(depth_grid[comp_m]))
        comp_left = int(stats[lbl, cv2.CC_STAT_LEFT])
        comp_top = int(stats[lbl, cv2.CC_STAT_TOP])
        comp_right = comp_left + int(stats[lbl, cv2.CC_STAT_WIDTH])
        comp_bot = comp_top + int(stats[lbl, cv2.CC_STAT_HEIGHT])
        touches_border = (
            comp_left == 0 or comp_top == 0 or comp_right >= w or comp_bot >= h
        )
        touches_side_or_bot = comp_left == 0 or comp_right >= w or comp_bot >= h
        # Reject recessed background-depth islands mistakenly caught by the matte
        if med_d < bg_med + 0.025 and area < int(total_px * 0.12):
            continue
        raw_vals = raw_lbls[comp_m]
        parent_raw_lbl = int(np.bincount(raw_vals).argmax()) if raw_vals.size else 0
        comps.append(
            (lbl, area, med_d, touches_border, touches_side_or_bot, comp_top, parent_raw_lbl)
        )

    if not comps:
        # Fallback: keep standard connected components of fg_b above min_area
        n2, l2, s2, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        clean = np.zeros_like(mask_u8)
        for lbl in range(1, n2):
            if s2[lbl, cv2.CC_STAT_AREA] >= min_area:
                clean[l2 == lbl] = 1
        return clean.astype(bool)

    comps.sort(key=lambda item: item[1], reverse=True)
    main_lbl, main_area, main_med_d, _, _, _, _ = comps[0]

    kept_lbls: list[int] = [main_lbl]
    for lbl, area, med_d, touches_border, touches_side_or_bot, comp_top, parent_raw_lbl in comps[1:]:
        if primary_only:
            if parent_raw_lbl != raw_main_lbl:
                # Spatially disconnected 2D island (e.g. stray chair or corner object)
                if touches_border or area < int(0.45 * main_area):
                    continue
            else:
                # Connected in 2D to the primary subject (e.g. head above torso vs corner clutter touching a leg).
                # Never drop interior body parts (head/face/limbs); only drop lower/side corner clutter
                # at a distinctly different depth plane.
                if (
                    touches_side_or_bot
                    and comp_top >= int(h * 0.25)
                    and area < int(0.35 * main_area)
                    and abs(med_d - main_med_d) > 0.12
                ):
                    continue
        kept_lbls.append(lbl)

    # Re-attach 1-2 px adjacent rim pixels inside fg_b ONLY if depth matches that component
    clean = np.zeros((h, w), dtype=np.uint8)
    k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for lbl in kept_lbls:
        cm = labels == lbl
        c_med = float(np.median(depth_grid[cm]))
        # Compute local depth envelope via 1px dilation of component depth
        dil_m = (cv2.dilate(cm.astype(np.uint8), k_grow) > 0) & fg_b
        ring_cand = dil_m & (~cm)
        if np.any(ring_cand):
            # Nearest in-component depth via distanceTransformWithLabels
            _, nidx = cv2.distanceTransformWithLabels(
                (~cm).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
            )
            cy_c, cx_c = np.nonzero(cm)
            c_ds = depth_grid[cy_c, cx_c]
            if int(nidx.max()) == len(c_ds):
                near_d = c_ds[np.clip(nidx - 1, 0, len(c_ds) - 1)]
                same_layer = np.abs(depth_grid - near_d) < cliff_cut
            else:
                same_layer = np.abs(depth_grid - c_med) < max(0.12, cliff_cut * 1.5)
            cm = cm | (ring_cand & same_layer)
        clean[cm] = 1

    # Depth-verified hole filling: ONLY fill small interior holes whose depth matches
    # the surrounding foreground ring OR internal self-occlusion fissures punched out
    # of originally selected foreground pixels (never fill real background gaps!).
    inv = (1 - clean).astype(np.uint8)
    n_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    hole_tol = max(0.055, float(discontinuity_threshold) * 0.85)
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for lbl in range(1, n_bg):
        h_area = int(bg_stats[lbl, cv2.CC_STAT_AREA])
        max_hole_area = int(total_px * (0.08 if user_selected else 0.04))
        if h_area >= max_hole_area:
            continue
        touches_border = (
            bg_stats[lbl, cv2.CC_STAT_LEFT] == 0
            or bg_stats[lbl, cv2.CC_STAT_TOP] == 0
            or (bg_stats[lbl, cv2.CC_STAT_LEFT] + bg_stats[lbl, cv2.CC_STAT_WIDTH]) >= w
            or (bg_stats[lbl, cv2.CC_STAT_TOP] + bg_stats[lbl, cv2.CC_STAT_HEIGHT]) >= h
        )
        if touches_border:
            continue
        hm = bg_labels == lbl
        ring = (cv2.dilate(hm.astype(np.uint8), k_ring) > 0) & (clean > 0)
        if not np.any(ring):
            continue
        hole_d = float(np.median(depth_grid[hm]))
        ring_d = float(np.median(depth_grid[ring]))
        orig_fg_frac = float(np.mean(fg_b[hm]))
        # Self-occlusion seam inside foreground (originally fg_b & in front of backdrop)
        is_fg_fissure = orig_fg_frac >= 0.5 and hole_d > bg_med + 0.035
        is_snip_interior = user_selected and (orig_fg_frac >= 0.5 or hole_d > bg_med + 0.025)
        if abs(ring_d - hole_d) < hole_tol or is_fg_fissure or is_snip_interior:
            clean[hm] = 1

    return clean.astype(bool)


def _extract_clean_foreground_mask(
    depth_grid: np.ndarray,
    ternary_grid: np.ndarray,
    discontinuity_threshold: float,
    fg_subject_mask: np.ndarray | None = None,
    *,
    primary_only: bool = False,
    user_selected: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Obtain a sub-pixel-smooth, depth-purified foreground mask and soft alpha.

    Returns ``(fg_mask_bool, smooth_alpha_or_None)``.
    """
    h, w = depth_grid.shape
    total_px = h * w
    min_area = max(16, int(total_px * (0.002 if user_selected else 0.015)))

    if fg_subject_mask is not None:
        m = np.clip(np.asarray(fg_subject_mask, dtype=np.float32), 0.0, 1.0)
        if m.shape != (h, w):
            m = np.clip(_resize_depth(m, w, h), 0.0, 1.0)
        # Gentle smoothing preserves crisp hair/limb gaps without swallowing background halos
        m_smooth = _blur_2d(m, sigma=max(0.85, min(h, w) / 420.0))
        fg_raw = m_smooth >= 0.48
        fg_frac = float(fg_raw.mean())
        min_frac = 0.002 if user_selected else 0.02
        if min_frac <= fg_frac <= 0.94:
            fg_med = float(np.median(depth_grid[fg_raw]))
            bg_med = float(np.median(depth_grid[~fg_raw])) if np.any(~fg_raw) else 0.0
            if user_selected or primary_only or (fg_med - bg_med) >= max(0.06, discontinuity_threshold * 0.85):
                clean_b = _purify_foreground_mask_with_depth(
                    fg_raw,
                    depth_grid,
                    discontinuity_threshold,
                    min_area=min_area,
                    primary_only=(primary_only and not user_selected),
                    user_selected=user_selected,
                    protect_subject_interior=True,
                )
                if float(clean_b.mean()) >= min_frac:
                    alpha_clean = _blur_2d(clean_b.astype(np.float32), sigma=1.4)
                    return clean_b, alpha_clean
                if user_selected and float(fg_raw.mean()) >= min_frac:
                    return fg_raw.astype(bool), _blur_2d(fg_raw.astype(np.float32), sigma=1.2)

    # Fallback: Depth-cliff + Otsu segmentation (offline/unit-test path)
    pos_vals = depth_grid[ternary_grid > 0]
    neg_vals = depth_grid[ternary_grid < 0]
    if pos_vals.size < 8 or neg_vals.size < 8:
        return None, None

    otsu_t = _otsu_threshold_values(depth_grid)
    fg_raw = depth_grid >= otsu_t
    fg_frac = float(fg_raw.mean())
    if fg_frac < 0.03 or fg_frac > 0.88:
        return None, None

    fg_med = float(np.median(depth_grid[fg_raw]))
    bg_med = float(np.median(depth_grid[~fg_raw]))
    if (fg_med - bg_med) < max(0.10, discontinuity_threshold * 1.25):
        return None, None

    mask_out = _purify_foreground_mask_with_depth(
        fg_raw,
        depth_grid,
        discontinuity_threshold,
        min_area=min_area,
        primary_only=primary_only,
    )
    if float(mask_out.mean()) < 0.02:
        return None, None
    return mask_out, _blur_2d(mask_out.astype(np.float32), sigma=1.4)


def _stabilize_foreground_rim_depth(
    depth_sculpted: np.ndarray,
    fg_mask: np.ndarray,
) -> np.ndarray:
    """Replace blurred cliff-drop depth pixels along each foreground component's rim
    with clean local interior depth (per-component so distinct depth objects never bleed)."""
    h, w = depth_sculpted.shape
    out = depth_sculpted.astype(np.float32, copy=True)
    try:
        import cv2

        n_lbl, labels = cv2.connectedComponents(fg_mask.astype(np.uint8), connectivity=8)
        rim_band = max(5.5, min(h, w) / 52.0)

        for lbl in range(1, n_lbl):
            comp = labels == lbl
            if int(comp.sum()) < 32:
                continue

            pad_m = np.pad(comp.astype(np.uint8), 1, mode="edge")
            dist_in = cv2.distanceTransform(pad_m, cv2.DIST_L2, 5)[1:-1, 1:-1]
            local_rim = min(rim_band, max(3.0, float(dist_in[comp].max()) * 0.45))
            core = comp & (dist_in >= local_rim)
            if not np.any(core):
                continue

            # Reject local deep background-bleed spikes (e.g. narrow ponytail/wispy hair tips
            # next to an opened background hole!) from core so clean head/body depth repairs them!
            comp_med_blur = _masked_gaussian_smooth(out, comp, sigma=max(5.0, min(h, w) / 56.0))
            comp_p05 = float(np.percentile(out[core], 5.0))
            core_clean = core & (out >= comp_p05 - 0.04) & ((comp_med_blur - out) < 0.045)
            if int(core_clean.sum()) >= 16:
                core = core_clean

            rim = comp & (~core)
            if not np.any(rim):
                continue

            _, nearest_idx = cv2.distanceTransformWithLabels(
                (~core).astype(np.uint8),
                cv2.DIST_L2,
                5,
                labelType=cv2.DIST_LABEL_PIXEL,
            )
            core_ys, core_xs = np.nonzero(core)
            core_depths = out[core_ys, core_xs]
            if int(nearest_idx.max()) == len(core_depths):
                nearest_depth = core_depths[np.clip(nearest_idx - 1, 0, len(core_depths) - 1)]
            else:
                w_core = core.astype(np.float32)
                nearest_depth = _blur_2d(out * w_core, sigma=5.0) / np.maximum(_blur_2d(w_core, sigma=5.0), 1e-5)

            dip = np.maximum(0.0, nearest_depth - out)
            fix_w = np.clip((dip - 0.008) / 0.020, 0.0, 1.0)
            outer_w = np.clip(1.0 - (dist_in - 1.0) / max(3.5, local_rim * 0.65), 0.0, 1.0)
            w_blend = np.maximum(fix_w, outer_w * 0.88)
            out[rim] = out[rim] * (1.0 - w_blend[rim]) + nearest_depth[rim] * w_blend[rim]

            rim_smooth = _masked_gaussian_smooth(out, comp, sigma=max(1.5, min(h, w) / 220.0))
            out[rim] = out[rim] * 0.35 + rim_smooth[rim] * 0.65
    except Exception:
        pass
    return out


def _solve_poisson_inflation_field(fg_mask: np.ndarray) -> np.ndarray:
    """Solve (-Delta + lam^2) h = lam^2 inside fg_mask (h=0 on silhouette, Neumann on frame borders).

    Uses PyTorch CUDA coarse-to-fine PCG (~2 ms on RTX GPU) with exact CPU
    ``scipy.sparse.linalg.spsolve`` fallback when CUDA is unavailable.
    """
    gpu_sol = solve_screened_poisson_gpu(fg_mask, max_work=160, screen_ratio=0.145)
    if gpu_sol is not None:
        return gpu_sol

    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    h, w = fg_mask.shape
    max_work = 160
    scale = min(1.0, max_work / float(max(h, w)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    if (sh, sw) != (h, w):
        m_small = _resize_depth(fg_mask.astype(np.float32), sw, sh) >= 0.5
    else:
        m_small = fg_mask.astype(bool)

    ys, xs = np.nonzero(m_small)
    n = len(ys)
    if n < 16:
        return np.zeros((h, w), dtype=np.float32)

    idx_map = np.full((sh, sw), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)

    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    diag = np.zeros(n, dtype=np.float64)

    # 4-connected Laplacian:
    # - Inside mask neighbor -> off-diagonal -1, diag +1
    # - Non-mask interior pixel -> Dirichlet h=0 -> diag +1
    # - Image frame border (out of bounds) -> Neumann dh/dn=0 -> diag +0 (keeps hem flush!)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = ys + dy
        nx = xs + dx
        in_bounds = (ny >= 0) & (ny < sh) & (nx >= 0) & (nx < sw)
        diag[in_bounds] += 1.0

        valid_ids = np.flatnonzero(in_bounds)
        nbr_idx = idx_map[ny[valid_ids], nx[valid_ids]]
        inside_nbr = nbr_idx >= 0
        if np.any(inside_nbr):
            u = valid_ids[inside_nbr]
            v = nbr_idx[inside_nbr]
            rows_i.append(u)
            cols_j.append(v)
            vals.append(np.full(len(u), -1.0, dtype=np.float64))

    # Screened Poisson (-Delta + lam^2) h = lam^2 with screening length L ~ 0.145*min(H,W):
    # Balanced cranial rounding without torso flooding into chin/neck.
    screen_len = max(8.0, 0.145 * float(min(sh, sw)))
    lam2 = 1.0 / (screen_len * screen_len)

    rows_i.append(np.arange(n, dtype=np.int32))
    cols_j.append(np.arange(n, dtype=np.int32))
    vals.append(diag + lam2)

    mat = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_j))),
        shape=(n, n),
    ).tocsc()
    rhs = np.full(n, lam2, dtype=np.float64)
    sol = np.clip(spsolve(mat, rhs), 0.0, 1.0)

    h_small = np.zeros((sh, sw), dtype=np.float32)
    h_small[ys, xs] = sol.astype(np.float32)

    if (sh, sw) != (h, w):
        h_full = _resize_depth(h_small, w, h)
    else:
        h_full = h_small
    return np.clip(h_full, 0.0, 1.0).astype(np.float32)


def _level_head_vertical_tilt(
    depth_fg: np.ndarray,
    fg_mask: np.ndarray,
    face_weight: np.ndarray,
) -> np.ndarray:
    """Level artificial backward forehead-to-chin vertical depth pitch from low-angle monocular depth.

    Fits linear vertical slope d(y) across the face core; when the lower face (chin)
    is predicted artificially closer than the upper face (forehead), removes ~72% of
    the linear pitch smoothly across the head so the forehead sits upright, the nose
    tip projects furthest forward, and the chin tucks naturally beneath the lips.
    """
    h, w = depth_fg.shape
    face_core = fg_mask & (face_weight >= 0.35)
    if int(face_core.sum()) < 48:
        return depth_fg

    rows_g = np.mgrid[0:h, 0:w][0].astype(np.float32)
    ys = rows_g[face_core]
    ds = depth_fg[face_core]
    y_span = float(ys.max() - ys.min())
    if y_span < 12.0:
        return depth_fg

    y_mean = float(ys.mean())
    dy = ys - y_mean
    denom = float(np.dot(dy, dy))
    if denom < 1e-5:
        return depth_fg

    slope = float(np.dot(dy, ds - float(ds.mean())) / denom)
    # Only correct noticeable backward head pitch (chin closer than forehead -> slope > 0)
    total_pitch = slope * y_span
    if total_pitch <= 0.012:
        return depth_fg

    # Build a smooth head-region weight covering crown, forehead, face, and chin,
    # fading smoothly across the neck/collar so the jacket is untouched.
    y_chin_approx = float(np.percentile(ys, 94.0))
    y_fade_end = min(float(h - 1), y_chin_approx + 0.40 * y_span)
    head_vert_w = np.clip((y_fade_end - rows_g) / max(y_fade_end - y_chin_approx, 8.0), 0.0, 1.0)
    head_vert_w = head_vert_w * head_vert_w * (3.0 - 2.0 * head_vert_w)
    head_w = _blur_2d((fg_mask.astype(np.float32) * head_vert_w), sigma=max(6.0, y_span * 0.11))
    head_w = np.clip(head_w, 0.0, 1.0) * fg_mask.astype(np.float32)

    # Remove 55% of linear vertical pitch -> upright forehead & naturally tucked chin
    remove_slope = min(slope * 0.55, 0.068 / y_span)
    correction = -remove_slope * (rows_g - y_mean) * head_w
    return np.clip(depth_fg + correction.astype(np.float32), 0.0, 1.0).astype(np.float32)


def _apply_silhouette_inflation_poisson(
    z_fg_unbeveled: np.ndarray,
    fg_mask: np.ndarray,
    focal: float,
    depth_scale: float,
    *,
    face_weight: np.ndarray | None = None,
    return_poisson_field: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Bounded-slope Screened Poisson dome inflation with ear-rim roll stabilization.

    Uses a bounded-gradient quadratic dome ``(1 - u)^2`` (never infinite-slope ``sqrt``)
    and attenuates backward roll along detected lateral ear protrusions so outer ear
    rims stay anatomically crisp at 72°–90° profiles while the cranium stays rounded.
    """
    h, w = z_fg_unbeveled.shape
    try:
        h_norm = _solve_poisson_inflation_field(fg_mask)
    except Exception:
        zeros = np.zeros((h, w), dtype=np.float32)
        return (z_fg_unbeveled.copy(), zeros) if return_poisson_field else z_fg_unbeveled.copy()

    if not np.any(fg_mask) or float(h_norm[fg_mask].max()) < 1e-3:
        return (z_fg_unbeveled.copy(), h_norm) if return_poisson_field else z_fg_unbeveled.copy()

    fg_ys = np.flatnonzero(np.any(fg_mask, axis=1))
    y_top, y_bot = int(fg_ys[0]), int(fg_ys[-1])
    y_head_end = min(y_bot, y_top + max(12, int(0.38 * (y_bot - y_top + 1))))
    head_zone = fg_mask.copy()
    head_zone[y_head_end + 1 :, :] = False
    head_vals = h_norm[head_zone]
    h_peak = float(np.percentile(head_vals, 84.0)) if head_vals.size >= 16 else float(np.percentile(h_norm[fg_mask], 84.0))
    u = np.clip(h_norm / max(h_peak, 0.08), 0.0, 1.0)

    # Bounded-slope smooth quadratic dome (|d(curve)/du| <= 2 everywhere -> ZERO eye wall, ZERO ear spike!)
    one_minus_u = 1.0 - u
    curve = (one_minus_u * one_minus_u).astype(np.float32)

    # Estimate head world half-width from upper foreground to scale anatomical cranial depth
    widths: list[float] = []
    for r in range(min(y_bot, y_top + int(0.14 * (y_bot - y_top + 1))), min(y_bot, y_top + int(0.30 * (y_bot - y_top + 1))) + 1):
        xs_r = np.flatnonzero(fg_mask[r])
        if xs_r.size >= 6:
            widths.append(float(xs_r[-1] - xs_r[0] + 1))
    head_hw_px = 0.5 * float(np.median(widths)) if widths else 0.16 * float(w)
    z_med = float(np.median(z_fg_unbeveled[fg_mask]))
    world_head_hw = (head_hw_px * z_med) / max(focal, 1.0)

    # Balanced rounded cranial depth (~0.66 * head_half_width) without wafer-flattening or eye stretching
    amp = float(np.clip(0.66 * world_head_hw, 0.065, 0.155 * float(depth_scale)))
    raw_push = curve * amp

    # Mitigate outer ear-rim backward roll near 72°–90° lateral head silhouettes
    ear_w = detect_ear_protrusion_mask(fg_mask, face_weight=face_weight)
    if float(ear_w.max()) > 0.05:
        raw_push = raw_push * (1.0 - 0.68 * ear_w)

    # Smooth fade to 0 near image frame borders (bottom hem, left/right clipped edges)
    border_fade = np.ones((h, w), dtype=np.float32)
    bf = min(18, h // 9, w // 9)
    if bf > 1:
        ramp = np.linspace(0.0, 1.0, bf, dtype=np.float32)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        border_fade[:bf, :] *= ramp[:, None]
        border_fade[-bf:, :] *= ramp[::-1, None]
        border_fade[:, :bf] *= ramp[None, :]
        border_fade[:, -bf:] *= ramp[None, ::-1]

    back_push = (raw_push * border_fade).astype(np.float32)
    back_push = _blur_2d(back_push, sigma=max(4.0, min(h, w) / 88.0))
    z_out = (z_fg_unbeveled + back_push).astype(np.float32)
    return (z_out, h_norm) if return_poisson_field else z_out


def _soften_face_steep_slopes_2d(
    z_fg: np.ndarray,
    fg_mask: np.ndarray,
    face_weight: np.ndarray,
    focal: float,
    *,
    max_slope_world: float = 0.85,
    iterations: int = 10,
) -> np.ndarray:
    """Pure 2D isotropic gradient-weighted diffusion strictly inside ``face_weight``.

    Softens steep local depth cliffs around a turned-away eye/temple without creating
    ANY horizontal scanline shelves or touching the jacket/shoulders/chair.
    """
    h, w = z_fg.shape
    z = z_fg.astype(np.float32, copy=True)
    # Smoothly expand face weight slightly horizontally so the outer eye corner is included,
    # while staying strictly 0 on the jacket/shoulders/chair!
    wf = np.clip(_blur_2d(face_weight.astype(np.float32), sigma=max(4.0, min(h, w) / 96.0)), 0.0, 1.0)
    active = fg_mask & (wf > 0.04)
    if int(active.sum()) < 32:
        return z

    z_med = float(np.median(z[active]))
    dx_per_px = z_med / max(focal, 1.0)
    max_step = float(max_slope_world * dx_per_px)

    m_f = fg_mask.astype(np.float32)
    m_pad = np.pad(m_f, 1, mode="constant", constant_values=0.0)
    up_m = m_pad[:-2, 1:-1]
    dn_m = m_pad[2:, 1:-1]
    lt_m = m_pad[1:-1, :-2]
    rt_m = m_pad[1:-1, 2:]
    nbr_cnt = np.maximum(up_m + dn_m + lt_m + rt_m, 1.0)

    for _ in range(iterations):
        z_pad = np.pad(z, 1, mode="edge")
        up_z = z_pad[:-2, 1:-1]
        dn_z = z_pad[2:, 1:-1]
        lt_z = z_pad[1:-1, :-2]
        rt_z = z_pad[1:-1, 2:]

        # Pure 2D isotropic gradient magnitude strictly using valid in-mask differences
        gx = 0.5 * ((rt_z - z) * rt_m + (z - lt_z) * lt_m)
        gy = 0.5 * ((dn_z - z) * dn_m + (z - up_z) * up_m)
        g2d = np.sqrt(gx * gx + gy * gy)

        # Diffuse ONLY where 2D gradient exceeds max_step AND inside smooth face_weight
        w_excess = wf * np.clip((g2d - max_step) / max(max_step, 1e-5), 0.0, 1.0) * m_f
        if float(w_excess.max()) < 1e-4:
            break

        nbr_avg = (up_z * up_m + dn_z * dn_m + lt_z * lt_m + rt_z * rt_m) / nbr_cnt
        z = z + 0.24 * w_excess * (nbr_avg - z)

    return z.astype(np.float32)


def _enforce_background_lipschitz_slope_2d(
    z_grid: np.ndarray,
    focal: float,
    *,
    max_slope_world: float = 1.05,
    z_floor_grid: np.ndarray | None = None,
    passes: int = 3,
) -> np.ndarray:
    """Enforce bounded pixel-to-pixel depth slope on Layer A background sheets.

    Runs the 4-way Lipschitz sweep on a <=144px working grid when large (~25x faster
    than full-res Python loops) while strictly respecting ``z_floor_grid``.
    """
    h, w = z_grid.shape
    z_orig = np.asarray(z_grid, dtype=np.float32)
    if h < 2 or w < 2:
        return z_orig.copy()

    floor_orig = z_floor_grid.astype(np.float32) if z_floor_grid is not None else None
    max_work = 144
    if max(h, w) > max_work:
        sc = float(max_work) / float(max(h, w))
        sh, sw = max(16, int(round(h * sc))), max(16, int(round(w * sc)))
        z = _resize_depth(z_orig, sw, sh).astype(np.float32)
        floor = _resize_depth(floor_orig, sw, sh).astype(np.float32) if floor_orig is not None else None
        eff_focal = float(focal) * sc
    else:
        sh, sw = h, w
        z = z_orig.copy()
        floor = floor_orig
        eff_focal = float(focal)

    inv_f = float(max_slope_world) / max(eff_focal, 1.0)
    for _ in range(max(1, int(passes))):
        for r in range(1, sh):
            prev = z[r - 1]
            z[r] = np.minimum(z[r], prev + np.maximum(prev * inv_f, 1e-5))
            if floor is not None:
                z[r] = np.maximum(z[r], floor[r])
        for r in range(sh - 2, -1, -1):
            nxt = z[r + 1]
            z[r] = np.minimum(z[r], nxt + np.maximum(nxt * inv_f, 1e-5))
            if floor is not None:
                z[r] = np.maximum(z[r], floor[r])
        for c in range(1, sw):
            prev = z[:, c - 1]
            z[:, c] = np.minimum(z[:, c], prev + np.maximum(prev * inv_f, 1e-5))
            if floor is not None:
                z[:, c] = np.maximum(z[:, c], floor[:, c])
        for c in range(sw - 2, -1, -1):
            nxt = z[:, c + 1]
            z[:, c] = np.minimum(z[:, c], nxt + np.maximum(nxt * inv_f, 1e-5))
            if floor is not None:
                z[:, c] = np.maximum(z[:, c], floor[:, c])

    if (sh, sw) != (h, w):
        z = _resize_depth(z, w, h).astype(np.float32)
    z = _blur_2d(z, sigma=1.1).astype(np.float32)
    if floor_orig is not None:
        z = np.maximum(z, floor_orig).astype(np.float32)
    return z


def _bias_internal_occlusion_skirt_uvs(
    z_fg_unbeveled: np.ndarray,
    fg_mask: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift UVs downhill onto the recessed collar/hood side on steep internal depth drops.

    Eliminates bright chin/jaw skin smearing down onto the dark collar in 3/4 views
    while keeping the foreground mesh 100% watertight.
    """
    h, w = z_fg_unbeveled.shape
    u_out = u_grid.copy()
    v_out = v_grid.copy()
    try:
        import cv2

        pad_m = np.pad(fg_mask.astype(np.uint8), 1, mode="edge")
        dist_in = cv2.distanceTransform(pad_m, cv2.DIST_L2, 5)[1:-1, 1:-1]
        interior = fg_mask & (dist_in >= 5.0)
        if not np.any(interior):
            return u_out, v_out

        # Compute gradient of world Z (pointing toward FARTHER / deeper recessed surface!)
        z_s = _masked_gaussian_smooth(z_fg_unbeveled, fg_mask, sigma=1.2)
        gy, gx = np.gradient(z_s)
        gmag = np.sqrt(gx * gx + gy * gy)

        # Identify steep internal occlusion slopes (chin->collar, ear->hood)
        local_mean = _masked_gaussian_smooth(z_s, fg_mask, sigma=3.5)
        # Include the full steep transition band (slightly above & on the recessed side)
        skirt = interior & (gmag >= 0.010) & (z_s >= local_mean - 0.008)
        if not np.any(skirt):
            return u_out, v_out

        # Shift UVs 5.5 grid cells along +grad(z) (strictly into the deeper collar/hood shadow!)
        shift_px = np.clip((gmag - 0.010) / 0.015, 0.25, 1.0) * 5.5
        dir_x = gx / (gmag + 1e-6)
        dir_y = gy / (gmag + 1e-6)

        du = (dir_x * shift_px) / max(w - 1, 1)
        dv = -(dir_y * shift_px) / max(h - 1, 1)

        u_out[skirt] = np.clip(u_grid[skirt] + du[skirt], 0.0, 1.0)
        v_out[skirt] = np.clip(v_grid[skirt] + dv[skirt], 0.0, 1.0)
    except Exception:
        pass
    return u_out, v_out


def _fit_ransac_plane(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    *,
    inlier_tol: float = 0.025,
    n_iters: int = 120,
) -> tuple[np.ndarray, float] | None:
    """Fit ``z = a*x + b*y + c`` robustly via GPU batched RANSAC (with CPU fallback)."""
    n = len(xs)
    if n < 12:
        return None
    gpu_fit = fit_ransac_plane_gpu(xs, ys, zs, inlier_tol=inlier_tol, n_iters=max(256, n_iters))
    if gpu_fit is not None:
        return gpu_fit
    rng = np.random.default_rng(42)
    if n > 4000:
        sub = rng.choice(n, size=4000, replace=False)
        sx, sy, sz = xs[sub], ys[sub], zs[sub]
    else:
        sx, sy, sz = xs, ys, zs

    A = np.stack([sx, sy, np.ones_like(sx)], axis=1).astype(np.float64)
    z64 = sz.astype(np.float64)
    m = len(sx)

    best_inliers = 0
    best_mask: np.ndarray | None = None
    for _ in range(n_iters):
        idx = rng.choice(m, size=3, replace=False)
        try:
            coeffs = np.linalg.solve(A[idx], z64[idx])
        except np.linalg.LinAlgError:
            continue
        resid = np.abs(A @ coeffs - z64)
        inliers = resid <= inlier_tol
        cnt = int(inliers.sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_mask = inliers

    if best_mask is None or best_inliers < max(6, int(0.25 * m)):
        return None

    coeffs, _, _, _ = np.linalg.lstsq(A[best_mask], z64[best_mask], rcond=None)
    inlier_frac = float(best_inliers) / float(m)
    return coeffs.astype(np.float32), inlier_frac


def _fit_ransac_line(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    inlier_tol: float = 4.5,
    n_iters: int = 120,
) -> tuple[float, float, float] | None:
    """Fit ``y = m*x + b`` via GPU batched RANSAC (with CPU fallback)."""
    n = len(xs)
    if n < 8:
        return None
    gpu_fit = fit_ransac_line_gpu(xs, ys, inlier_tol=inlier_tol, n_iters=max(256, n_iters))
    if gpu_fit is not None:
        return gpu_fit
    rng = np.random.default_rng(137)
    x64 = xs.astype(np.float64)
    y64 = ys.astype(np.float64)
    best_cnt = 0
    best_mask: np.ndarray | None = None

    for _ in range(n_iters):
        i, j = rng.choice(n, size=2, replace=False)
        dx = x64[j] - x64[i]
        if abs(dx) < 1e-4:
            continue
        slope = (y64[j] - y64[i]) / dx
        intercept = y64[i] - slope * x64[i]
        inliers = np.abs(slope * x64 + intercept - y64) <= inlier_tol
        cnt = int(inliers.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_mask = inliers

    if best_mask is None or best_cnt < max(5, int(0.45 * n)):
        return None

    A = np.stack([x64[best_mask], np.ones(best_cnt, dtype=np.float64)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(A, y64[best_mask], rcond=None)
    return float(coeffs[0]), float(coeffs[1]), float(best_cnt) / float(n)


def _reconstruct_planar_background_depth(
    depth_grid: np.ndarray,
    fg_mask: np.ndarray,
    otsu_fg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Reconstruct a seamless, flat architectural background depth sheet via RANSAC planes.

    Snaps plane regions cleanly to their fitted RANSAC planes (100% seam-free across
    walls and inpainted zones — zero bowing, zero diagonal seams, zero embossed graphics).
    """
    h, w = depth_grid.shape
    mask_u8 = fg_mask.astype(np.uint8) * 255
    dil_r = max(10, min(h, w) // 32)
    try:
        import cv2

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
        dil_u8 = cv2.dilate(mask_u8, k)
    except ImportError:
        dil_u8 = mask_u8

    dil_bool = dil_u8 > 0
    near_stray = depth_grid >= (otsu_fg - 0.02)
    if np.any(~(dil_bool | near_stray)):
        valid_bg = ~(dil_bool | near_stray)
    else:
        valid_bg = ~dil_bool

    if int(valid_bg.sum()) < 32:
        return depth_grid.copy(), dil_bool, None

    rows_g, cols_g = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = cols_g / max(w - 1, 1)
    yn = rows_g / max(h - 1, 1)

    valid_vals = depth_grid[valid_bg]
    bg_split_t = _otsu_threshold_values(valid_vals)
    near_valid = valid_bg & (depth_grid >= bg_split_t)
    far_valid = valid_bg & (depth_grid < bg_split_t)

    near_frac = float(near_valid.sum()) / float(valid_bg.sum())
    far_frac = float(far_valid.sum()) / float(valid_bg.sum())
    bimodal = False
    if near_frac >= 0.05 and far_frac >= 0.05:
        gap = float(np.median(depth_grid[near_valid])) - float(np.median(depth_grid[far_valid]))
        bimodal = gap >= 0.07

    if bimodal:
        fit_near = _fit_ransac_plane(xn[near_valid], yn[near_valid], depth_grid[near_valid], inlier_tol=0.03)
        fit_far = _fit_ransac_plane(xn[far_valid], yn[far_valid], depth_grid[far_valid], inlier_tol=0.03)

        if fit_near is not None and fit_far is not None:
            c_near, _ = fit_near
            c_far, _ = fit_far
            plane_near = np.clip(c_near[0] * xn + c_near[1] * yn + c_near[2], 0.0, 1.0).astype(np.float32)
            plane_far = np.clip(c_far[0] * xn + c_far[1] * yn + c_far[2], 0.0, 1.0).astype(np.float32)

            far_mean_y = float(rows_g[far_valid].mean())
            near_mean_y = float(rows_g[near_valid].mean())

            near_region: np.ndarray | None = None
            if far_mean_y < near_mean_y - h * 0.08:
                col_list: list[float] = []
                row_list: list[float] = []
                for c in range(w):
                    f_rs = np.flatnonzero(far_valid[:, c])
                    n_rs = np.flatnonzero(near_valid[:, c])
                    if f_rs.size >= 4 and n_rs.size >= 4:
                        top_n = int(np.percentile(n_rs, 3))
                        bot_f = int(np.percentile(f_rs, 97))
                        if bot_f <= top_n + max(8, h // 25):
                            col_list.append(float(c))
                            row_list.append(0.5 * (top_n + bot_f))

                if len(col_list) >= max(8, w // 12):
                    line_fit = _fit_ransac_line(np.array(col_list), np.array(row_list), inlier_tol=max(4.0, h * 0.015))
                    if line_fit is not None and line_fit[2] >= 0.55:
                        slope, intercept, _ = line_fit
                        y_line = slope * cols_g + intercept
                        near_region = rows_g >= y_line
                        # Note: keep side-border strips below y_line gently blended rather than a
                        # harsh vertical cliff so 3/4 R (-28 deg) has zero vertical stretched smear!
                        far_below = far_valid & (rows_g >= y_line + 4.0)
                        if np.any(far_below):
                            left_far_cols = np.flatnonzero(np.mean(far_below[int(h * 0.45) :, :], axis=0) > 0.25)
                            if left_far_cols.size >= 4 and left_far_cols[0] < w * 0.10:
                                cutoff_x = int(left_far_cols[-1]) + 1
                                # Cap the vertical Z-jump on that narrow far-left side border by 55%
                                # so it reads naturally receding without creating a blurry vertical wall!
                                left_strip = (rows_g >= y_line) & (cols_g < cutoff_x)
                                plane_far = np.where(
                                    left_strip,
                                    0.58 * plane_near + 0.42 * plane_far,
                                    plane_far,
                                ).astype(np.float32)
                                near_region[:, :cutoff_x] = False

            if near_region is None:
                near_region = np.zeros((h, w), dtype=bool)
                near_region[near_valid] = True
                try:
                    import cv2

                    unknown = ~valid_bg
                    _, lbls = cv2.distanceTransformWithLabels(
                        unknown.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
                    )
                    v_ys, v_xs = np.nonzero(valid_bg)
                    v_is_near = near_valid[v_ys, v_xs]
                    if int(lbls.max()) == len(v_is_near):
                        near_region = v_is_near[np.clip(lbls - 1, 0, len(v_is_near) - 1)]
                except Exception:
                    pass

            # Smooth architectural bevel between pure plane_near and pure plane_far:
            # 100% pure RANSAC planes -> zero diagonal seams and zero cliff spikes!
            bevel_sigma = max(6.5, min(h, w) / 48.0)
            near_soft = _blur_2d(near_region.astype(np.float32), sigma=bevel_sigma)
            bg_depth = plane_near * near_soft + plane_far * (1.0 - near_soft)
            trans_w = np.clip(4.0 * near_soft * (1.0 - near_soft), 0.0, 1.0)
            if float(trans_w.max()) > 0.01:
                bg_smooth = _blur_2d(bg_depth, sigma=max(2.5, min(h, w) / 120.0))
                bg_depth = bg_depth * (1.0 - trans_w) + bg_smooth * trans_w
            if np.any(fg_mask):
                fg_p10 = float(np.percentile(depth_grid[fg_mask], 10.0))
                cap_d = max(0.05, fg_p10 - 0.02)
                excess = np.maximum(0.0, bg_depth - cap_d)
                if float(excess.max()) > 0.0:
                    capped_bg = np.where(
                        bg_depth > cap_d,
                        cap_d - 0.01 * np.tanh(excess / 0.08),
                        bg_depth,
                    ).astype(np.float32)
                    cap_blur = _blur_2d(capped_bg, sigma=max(2.0, min(h, w) / 140.0))
                    blend_cap = np.clip(excess / 0.04, 0.0, 1.0)
                    bg_depth = capped_bg * (1.0 - blend_cap * 0.5) + cap_blur * (blend_cap * 0.5)
            return np.clip(bg_depth, 0.0, 1.0).astype(np.float32), dil_bool, near_region

    # Single-plane RANSAC or farther-value horizontal push-pull fallback
    fit_single = _fit_ransac_plane(xn[valid_bg], yn[valid_bg], depth_grid[valid_bg], inlier_tol=0.035)
    if fit_single is not None and fit_single[1] >= 0.60:
        c0, _ = fit_single
        d_plane = np.clip(c0[0] * xn + c0[1] * yn + c0[2], 0.0, 1.0).astype(np.float32)
        return d_plane, dil_bool, None

    bg_depth = depth_grid.copy()
    row_has_bg = np.sum(valid_bg, axis=1) >= max(4, w // 24)
    for r in np.flatnonzero(row_has_bg):
        rm = ~valid_bg[r]
        if not np.any(rm):
            continue
        good_c = np.flatnonzero(valid_bg[r])
        bad_c = np.flatnonzero(rm)
        bg_depth[r, bad_c] = np.interp(bad_c, good_c, depth_grid[r, good_c]).astype(np.float32)
    if np.any(~row_has_bg) and np.any(row_has_bg):
        good_r = np.flatnonzero(row_has_bg)
        bad_r = np.flatnonzero(~row_has_bg)
        for c in range(w):
            bg_depth[bad_r, c] = np.interp(bad_r, good_r, bg_depth[good_r, c]).astype(np.float32)
    smooth_inpaint = _blur_2d(bg_depth, sigma=max(4.0, min(h, w) / 64.0))
    feather = _blur_2d((~valid_bg).astype(np.float32), sigma=2.5)
    bg_depth = bg_depth * (1.0 - feather) + smooth_inpaint * feather
    return np.clip(bg_depth, 0.0, 1.0).astype(np.float32), dil_bool, None


def _inpaint_single_layer_rgb(
    rgb_u8: np.ndarray,
    valid_layer_mask: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Inpaint RGB for a single depth layer strictly from same-layer valid pixels.

    Clamps outlier border brightness (e.g. bright window strips on frame edge) so
    one-sided frame-border pixels never smear across a matte wall behind the subject.
    """
    import cv2

    h, w = rgb_u8.shape[:2]
    if not np.any(valid_layer_mask):
        return rgb_u8.copy()

    layer_median = np.median(rgb_u8[valid_layer_mask], axis=0).astype(np.float32)
    # Reject extreme bright/dark outlier pixels (>75 L1 from layer median) as horizontal seed sources
    color_dev = np.mean(np.abs(rgb_u8.astype(np.float32) - layer_median[None, None, :]), axis=2)
    clean_valid = valid_layer_mask & (color_dev <= 75.0)
    if int(clean_valid.sum()) < max(32, int(valid_layer_mask.sum() * 0.2)):
        clean_valid = valid_layer_mask

    canvas = np.empty_like(rgb_u8)
    canvas[:, :] = np.clip(layer_median, 0, 255).astype(np.uint8)
    canvas[clean_valid] = rgb_u8[clean_valid]

    need_fill = target_mask & (~clean_valid)
    # 1. Nearest valid same-layer seed + Telea inpainting on bounded 512px working canvas
    max_work = 512
    sc = min(1.0, max_work / float(max(h, w)))
    iw, ih = max(32, int(round(w * sc))), max(32, int(round(h * sc)))
    canvas_s = cv2.resize(canvas, (iw, ih), interpolation=cv2.INTER_AREA)
    valid_s = cv2.resize(clean_valid.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST) > 0
    need_s = cv2.resize(need_fill.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST) > 0
    if np.any(valid_s) and np.any(need_s):
        _, n_idx = cv2.distanceTransformWithLabels(
            (~valid_s).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        vy, vx = np.nonzero(valid_s)
        valid_cols = canvas_s[vy, vx]
        if int(n_idx.max()) == len(valid_cols):
            nearest_s = valid_cols[np.clip(n_idx - 1, 0, len(valid_cols) - 1)]
            horiz_s = np.where(need_s[:, :, None], nearest_s, canvas_s).astype(np.float32)
        else:
            horiz_s = canvas_s.astype(np.float32)
    else:
        horiz_s = canvas_s.astype(np.float32)
    horiz = cv2.resize(horiz_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    mask_s = (need_s.astype(np.uint8) * 255)
    telea_s = cv2.inpaint(canvas_s, mask_s, inpaintRadius=12, flags=cv2.INPAINT_TELEA)
    telea_up = cv2.resize(telea_s, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    blended = 0.55 * horiz + 0.45 * telea_up
    blurred = cv2.GaussianBlur(blended, (0, 0), sigmaX=max(3.5, min(h, w) / 135.0))
    dist_in = cv2.distanceTransform(need_fill.astype(np.uint8), cv2.DIST_L2, 5)
    deep_w = np.clip((dist_in - 2.0) / 12.0, 0.0, 0.80)[:, :, None]
    out = blended * (1.0 - deep_w) + blurred * deep_w
    return np.clip(out, 0, 255).astype(np.uint8)


def _try_inpaint_lama_cuda(rgb_u8: np.ndarray, dil_mask_u8: np.ndarray) -> np.ndarray | None:
    """Run locally cached Big-LaMa TorchScript on CUDA (~38-50 ms warm, fixed 512x512).

    Uses a constant 512x512 CUDA tensor shape with cuDNN benchmark disabled so changing
    input aspect ratios NEVER triggers multi-second cuDNN/JIT recompilation spikes.
    """
    lama_pt = default_models_dir() / "big-lama" / "big-lama.pt"
    if not lama_pt.is_file() or lama_pt.stat().st_size < 10_000_000:
        return None
    try:
        import cv2
        import torch

        if not torch.cuda.is_available():
            return None

        fixed_sz = 512
        if _LAMA_MODEL_CACHE["model"] is None:
            if _LAMA_MODEL_CACHE["attempted"]:
                return None
            _LAMA_MODEL_CACHE["attempted"] = True
            # Keep cudnn.benchmark False so arbitrary image aspect ratios never stall autotuning
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch._C._jit_set_profiling_executor(False)
                torch._C._jit_set_profiling_mode(False)
            except Exception:
                pass
            model = torch.jit.load(str(lama_pt), map_location="cuda").eval()
            with torch.inference_mode():
                _wx = torch.zeros((1, 3, fixed_sz, fixed_sz), device="cuda", dtype=torch.float32)
                _wm = torch.zeros((1, 1, fixed_sz, fixed_sz), device="cuda", dtype=torch.float32)
                _ = model(_wx, _wm)
                del _wx, _wm
            model.to("cpu")
            torch.cuda.empty_cache()
            _LAMA_MODEL_CACHE["model"] = model
            logger.info("Cached Big-LaMa TorchScript background inpainter in CPU RAM (0 MB idle VRAM).")

        model = _LAMA_MODEL_CACHE["model"]
        h, w = rgb_u8.shape[:2]
        img_in = cv2.resize(rgb_u8, (fixed_sz, fixed_sz), interpolation=cv2.INTER_AREA)
        msk_in = cv2.resize(dil_mask_u8, (fixed_sz, fixed_sz), interpolation=cv2.INTER_NEAREST)

        img_t = None
        msk_t = None
        try:
            model.to("cuda")
            img_t = torch.from_numpy(np.ascontiguousarray(img_in)).permute(2, 0, 1).unsqueeze(0).float().to("cuda", non_blocking=True) / 255.0
            msk_t = (torch.from_numpy(np.ascontiguousarray(msk_in)).unsqueeze(0).unsqueeze(0).float().to("cuda", non_blocking=True) > 127.0).float()

            with torch.inference_mode():
                pred = model(img_t, msk_t)[0].permute(1, 2, 0).clamp(0.0, 1.0).mul_(255.0).byte().cpu().numpy()
        finally:
            if img_t is not None:
                del img_t
            if msk_t is not None:
                del msk_t
            try:
                model.to("cpu")
                torch.cuda.empty_cache()
            except Exception:
                pass

        if (fixed_sz, fixed_sz) != (h, w):
            return cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
        return pred
    except Exception as exc:  # noqa: BLE001
        logger.debug("Big-LaMa CUDA inpainting unavailable (%s); using layered fallback.", exc)
        return None


def release_lama_cache() -> None:
    """Release cached Big-LaMa TorchScript model weights and clear CUDA VRAM."""
    if _LAMA_MODEL_CACHE.get("model") is not None:
        _LAMA_MODEL_CACHE["model"] = None
    _LAMA_MODEL_CACHE["attempted"] = False
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _inpaint_background_rgb_layered(
    rgb_u8: np.ndarray,
    fg_mask_grid: np.ndarray,
    near_bg_region_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Photorealistic background RGB inpainting behind the dilated foreground silhouette.

    Uses cached Big-LaMa on CUDA when available (reconstructs partition frames, mullions,
    and walls cleanly with zero streaks or ghosts), falling back to depth-layer-separated
    inpainting otherwise. Composites strictly inside ``fg_mask + 2px`` so unoccluded
    background retains 100% original crisp pixels with zero front-view ghost ring.
    """
    th, tw = rgb_u8.shape[:2]
    try:
        import cv2

        mask_full = cv2.resize(
            (fg_mask_grid.astype(np.uint8) * 255),
            (tw, th),
            interpolation=cv2.INTER_NEAREST,
        )
        dil_r = max(12, min(th, tw) // 56)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
        dil_u8 = cv2.dilate(mask_full, k)
        dil_bool = dil_u8 > 0

        # Prefer Big-LaMa neural inpainting on RTX CUDA when cached
        inpainted_bg = _try_inpaint_lama_cuda(rgb_u8, dil_u8)

        if inpainted_bg is None:
            if near_bg_region_grid is not None:
                near_full = cv2.resize(
                    near_bg_region_grid.astype(np.uint8),
                    (tw, th),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                far_full = ~near_full

                k_er = np.ones((5, 5), dtype=np.uint8)
                valid_near = cv2.erode((near_full & (~dil_bool)).astype(np.uint8), k_er).astype(bool)
                valid_far = cv2.erode((far_full & (~dil_bool)).astype(np.uint8), k_er).astype(bool)
                if not np.any(valid_near):
                    valid_near = near_full & (~dil_bool)
                if not np.any(valid_far):
                    valid_far = far_full & (~dil_bool)

                inpainted_near = _inpaint_single_layer_rgb(rgb_u8, valid_near, near_full & dil_bool)
                inpainted_far = _inpaint_single_layer_rgb(rgb_u8, valid_far, far_full & dil_bool)

                near_alpha = cv2.GaussianBlur(near_full.astype(np.float32), (0, 0), sigmaX=1.2)[:, :, None]
                inpainted_bg = np.clip(
                    inpainted_near.astype(np.float32) * near_alpha
                    + inpainted_far.astype(np.float32) * (1.0 - near_alpha),
                    0,
                    255,
                ).astype(np.uint8)
            else:
                inpainted_bg = _inpaint_single_layer_rgb(rgb_u8, ~dil_bool, dil_bool)

        # Composite inpainted pixels ONLY inside fg_mask + 2px (strictly hidden behind the
        # opaque foreground at 0 deg front view!) while keeping 100% original crisp photo
        # pixels everywhere outside the subject -> ZERO ghost halo ring in front/live view!
        k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tight_comp = cv2.dilate(mask_full, k_tight)
        alpha = cv2.GaussianBlur((tight_comp > 0).astype(np.float32), (0, 0), sigmaX=1.2)[:, :, None]
        out = rgb_u8.astype(np.float32) * (1.0 - alpha) + inpainted_bg.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)
    except ImportError:
        return rgb_u8.copy()


def _snap_and_smooth_open_boundary(
    vertices: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    border_lock_mask: np.ndarray,
    *,
    alpha_grid: np.ndarray | None = None,
    iso_level: float = 0.45,
    gw: int = 0,
    gh: int = 0,
    focal: float = 0.0,
    iterations: int = 8,
    lamb: float = 0.46,
    mu: float = -0.44,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snap open silhouette loop onto sub-pixel iso-contour & apply shrink-free Taubin loop smoothing.

    Returns ``(vertices, uvs, boundary_vertex_mask)``.
    """
    n_verts = len(vertices)
    bnd_mask = np.zeros(n_verts, dtype=bool)
    if iterations <= 0 or len(faces) == 0:
        return vertices, uvs, bnd_mask

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    all_e = np.concatenate([e0, e1, e2], axis=0)
    sorted_e = np.sort(all_e, axis=1)
    keys = sorted_e[:, 0].astype(np.int64) * n_verts + sorted_e[:, 1].astype(np.int64)
    uniq_keys, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq_keys[counts == 1]
    if bnd_keys.size == 0:
        return vertices, uvs, bnd_mask

    u_idx = (bnd_keys // n_verts).astype(np.int32)
    v_idx = (bnd_keys % n_verts).astype(np.int32)

    src = np.concatenate([u_idx, v_idx])
    dst = np.concatenate([v_idx, u_idx])
    deg = np.bincount(src, minlength=n_verts).astype(np.float32)
    movable = (deg > 0) & (~border_lock_mask)
    bnd_mask[movable] = True
    if not np.any(movable):
        return vertices, uvs, bnd_mask

    inv_deg = np.zeros(n_verts, dtype=np.float32)
    inv_deg[movable] = 1.0 / deg[movable]

    verts = vertices.astype(np.float32, copy=True)
    uv_out = uvs.astype(np.float32, copy=True)

    # Sub-pixel marching-squares iso-contour snapping along gradient of blurred alpha matte
    if alpha_grid is not None and gw > 4 and gh > 4 and focal > 1.0:
        gy, gx = np.gradient(alpha_grid.astype(np.float32))
        mov_ids = np.flatnonzero(movable)
        cx_g = (gw - 1) * 0.5
        cy_g = (gh - 1) * 0.5
        for _ in range(2):
            col_f = np.clip(uv_out[mov_ids, 0] * (gw - 1), 0.0, gw - 1.001)
            row_f = np.clip((1.0 - uv_out[mov_ids, 1]) * (gh - 1), 0.0, gh - 1.001)
            ci = np.clip(np.round(col_f).astype(np.int32), 0, gw - 1)
            ri = np.clip(np.round(row_f).astype(np.int32), 0, gh - 1)
            a_val = alpha_grid[ri, ci]
            ax = gx[ri, ci]
            ay = gy[ri, ci]
            g2 = ax * ax + ay * ay + 1e-6
            # Damped Newton step clamped to <= 0.65 grid pixels so no triangles flip
            step = np.clip((iso_level - a_val) / g2, -0.65, 0.65)
            dcol = np.clip(step * ax, -0.65, 0.65)
            drow = np.clip(step * ay, -0.65, 0.65)

            new_col = np.clip(col_f + dcol, 0.0, gw - 1.0)
            new_row = np.clip(row_f + drow, 0.0, gh - 1.0)
            uv_out[mov_ids, 0] = new_col / max(gw - 1, 1)
            uv_out[mov_ids, 1] = 1.0 - (new_row / max(gh - 1, 1))
            # Update world X/Y proportionally using local Z scale
            z_abs = np.maximum(-verts[mov_ids, 2], 0.25)
            verts[mov_ids, 0] += (dcol * z_abs) / focal
            verts[mov_ids, 1] -= (drow * z_abs) / focal

    # Shrink-free Taubin 1D loop smoothing along contour (eliminates diagonal grid stairs)
    for _ in range(iterations):
        for w_step in (lamb, mu):
            acc_v = np.zeros_like(verts)
            acc_uv = np.zeros_like(uv_out)
            np.add.at(acc_v, src, verts[dst])
            np.add.at(acc_uv, src, uv_out[dst])
            avg_v = acc_v * inv_deg[:, None]
            avg_uv = acc_uv * inv_deg[:, None]
            verts[movable] += (avg_v[movable] - verts[movable]) * w_step
            uv_out[movable] += (avg_uv[movable] - uv_out[movable]) * w_step

    # Extra pure-Z smoothing along the boundary loop guarantees silky 3D silhouette profile
    for _ in range(10):
        acc_z = np.zeros(n_verts, dtype=np.float32)
        np.add.at(acc_z, src, verts[dst, 2])
        avg_z = acc_z * inv_deg
        verts[movable, 2] += (avg_z[movable] - verts[movable, 2]) * 0.45

    return verts, np.clip(uv_out, 0.0, 1.0), bnd_mask


def _smooth_rim_normals(
    normals: np.ndarray,
    faces: np.ndarray,
    boundary_mask: np.ndarray,
    *,
    iterations: int = 3,
) -> np.ndarray:
    """Average vertex normals across the outer rim ring so grazing edges never shade pitch-dark."""
    if not np.any(boundary_mask) or len(faces) == 0:
        return normals
    n_verts = len(normals)
    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])

    # Expand rim zone by 1 ring inward so normal transition is completely seamless
    rim_zone = boundary_mask.copy()
    rim_zone[dst[boundary_mask[src]]] = True

    counts = np.bincount(src, minlength=n_verts).astype(np.float32)
    valid = rim_zone & (counts > 0)
    inv_counts = np.zeros(n_verts, dtype=np.float32)
    inv_counts[valid] = 1.0 / counts[valid]

    out = normals.astype(np.float32, copy=True)
    for _ in range(iterations):
        acc = np.zeros_like(out)
        np.add.at(acc, src, out[dst])
        avg = acc * inv_counts[:, None]
        out[valid] = out[valid] * 0.35 + avg[valid] * 0.65
        # Keep grazing rim normals from dipping completely backward into pitch-black shading
        out[boundary_mask, 2] = np.maximum(out[boundary_mask, 2], 0.22)
        lens = np.linalg.norm(out[valid], axis=1, keepdims=True)
        good = lens[:, 0] > 1e-8
        idx_v = np.flatnonzero(valid)
        out[idx_v[good]] /= lens[good]
    return out


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    """Render a normalized ``[0, 1]`` depth map to a crisp RGB Inferno colormap."""
    d_u8 = np.clip(normalize_depth(depth) * 255.0, 0, 255).astype(np.uint8)
    try:
        import cv2

        bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_INFERNO)
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except ImportError:
        t = d_u8.astype(np.float32) / 255.0
        r = np.clip(255.0 * (1.8 * t - 0.15) ** 1.15, 0, 255)
        g = np.clip(255.0 * (np.maximum(0.0, t - 0.25) / 0.75) ** 1.6, 0, 255)
        b = np.clip(255.0 * np.sin(np.pi * np.clip(t * 1.15, 0.0, 1.0)) * 0.75 + 255.0 * (t ** 4) * 0.6, 0, 255)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)


def compute_pbr_maps(
    rgb: np.ndarray,
    depth: np.ndarray,
    *,
    normal_strength: float = 6.5,
    depth_scale: float = 1.0,
    fov_deg: float = 55.0,
    fg_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize metric-calibrated tangent-space normal, cavity AO, and roughness maps."""
    return bake_pbr_maps(
        rgb,
        depth,
        depth_scale=depth_scale,
        fov_deg=fov_deg,
        fg_mask=fg_mask,
        normal_strength=normal_strength,
    )


def _taubin_smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 3,
    lamb: float = 0.36,
    mu: float = -0.34,
    lock_mask: np.ndarray | None = None,
    vertex_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing (GPU CUDA scatter-add with CPU NumPy fallback)."""
    if iterations <= 0 or len(vertices) == 0 or len(faces) == 0:
        return vertices

    if len(faces) >= 4096:
        gpu_v = taubin_smooth_gpu(
            vertices,
            faces,
            iterations=iterations,
            lamb=lamb,
            mu=mu,
            lock_mask=lock_mask,
            vertex_weight=vertex_weight,
        )
        if gpu_v is not None:
            return gpu_v

    verts = vertices.astype(np.float32, copy=True)
    n_verts = len(verts)

    e0 = faces[:, [0, 1]]
    e1 = faces[:, [1, 2]]
    e2 = faces[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])

    counts = np.bincount(src, minlength=n_verts).astype(np.float32)
    valid = counts > 0
    if lock_mask is not None:
        valid = valid & (~lock_mask)
    inv_counts = np.zeros(n_verts, dtype=np.float32)
    inv_counts[valid] = 1.0 / counts[valid]

    vw = np.ones(n_verts, dtype=np.float32) if vertex_weight is None else np.clip(vertex_weight.astype(np.float32), 0.0, 1.0)

    for _ in range(iterations):
        accum = np.zeros_like(verts)
        np.add.at(accum, src, verts[dst])
        delta = accum * inv_counts[:, None] - verts
        w_v = vw[valid]
        verts[valid, 0] += delta[valid, 0] * (lamb * 0.12 * w_v)
        verts[valid, 1] += delta[valid, 1] * (lamb * 0.12 * w_v)
        verts[valid, 2] += delta[valid, 2] * (lamb * w_v)

        if mu < 0.0:
            accum.fill(0.0)
            np.add.at(accum, src, verts[dst])
            delta2 = accum * inv_counts[:, None] - verts
            verts[valid, 2] += delta2[valid, 2] * (mu * w_v)

    return verts


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute angle- and area-weighted unit vertex normals (CUDA accelerated on large meshes)."""
    if len(faces) == 0:
        normals = np.zeros_like(vertices, dtype=np.float32)
        if len(normals) > 0:
            normals[:, 2] = 1.0
        return normals

    if len(faces) >= 4096:
        gpu_n = compute_vertex_normals_gpu(vertices, faces)
        if gpu_n is not None:
            return gpu_n

    normals = np.zeros_like(vertices, dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    e01 = v1 - v0
    e02 = v2 - v0
    e12 = v2 - v1
    face_normals = np.cross(e01, e02).astype(np.float32)

    u01 = e01 / np.maximum(np.linalg.norm(e01, axis=1, keepdims=True), 1e-8)
    u02 = e02 / np.maximum(np.linalg.norm(e02, axis=1, keepdims=True), 1e-8)
    u12 = e12 / np.maximum(np.linalg.norm(e12, axis=1, keepdims=True), 1e-8)

    ang0 = np.arccos(np.clip(np.sum(u01 * u02, axis=1), -1.0, 1.0))[:, None].astype(np.float32)
    ang1 = np.arccos(np.clip(np.sum((-u01) * u12, axis=1), -1.0, 1.0))[:, None].astype(np.float32)
    ang2 = np.arccos(np.clip(np.sum((-u02) * (-u12), axis=1), -1.0, 1.0))[:, None].astype(np.float32)

    np.add.at(normals, faces[:, 0], face_normals * ang0)
    np.add.at(normals, faces[:, 1], face_normals * ang1)
    np.add.at(normals, faces[:, 2], face_normals * ang2)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    good = (lengths[:, 0] > 1e-8) & np.isfinite(lengths[:, 0])
    normals[good] /= lengths[good]
    normals[~good] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def _write_obj_and_mtl(
    obj_path: Path,
    mtl_path: Path,
    vertices: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    albedo_filename: str,
    normal_filename: str,
    *,
    bg_face_start: int | None = None,
    bg_albedo_filename: str | None = None,
    fg_back_face_start: int | None = None,
    fg_back_albedo_filename: str | None = None,
) -> None:
    """Write a clean Wavefront OBJ + MTL pair using fast native-list formatting."""
    mtl_lines = [
        "# TernaryUnityAI v2 PBR Material",
        "newmtl ternary_pbr",
        "Ka 0.12 0.12 0.12",
        "Kd 1.00 1.00 1.00",
        "Ks 0.04 0.04 0.04",
        "Ns 16.0",
        "d 1.0",
        "illum 2",
        f"map_Kd {albedo_filename}",
        f"norm {normal_filename}",
        f"map_Bump {normal_filename}",
    ]
    if fg_back_face_start is not None and fg_back_albedo_filename:
        mtl_lines.extend(
            [
                "",
                "newmtl ternary_fg_back",
                "Ka 0.12 0.12 0.12",
                "Kd 1.00 1.00 1.00",
                "Ks 0.04 0.04 0.04",
                "Ns 14.0",
                "d 1.0",
                "illum 2",
                f"map_Kd {fg_back_albedo_filename}",
            ]
        )
    if bg_face_start is not None and bg_albedo_filename:
        mtl_lines.extend(
            [
                "",
                "newmtl ternary_bg",
                "Ka 0.12 0.12 0.12",
                "Kd 1.00 1.00 1.00",
                "Ks 0.03 0.03 0.03",
                "Ns 12.0",
                "d 1.0",
                "illum 2",
                f"map_Kd {bg_albedo_filename}",
            ]
        )
    mtl_path.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    # Fast C-level formatting via str.format + map over transposed native lists (~2.5x faster than generator!)
    v_x, v_y, v_z = vertices[:, 0].tolist(), vertices[:, 1].tolist(), vertices[:, 2].tolist()
    u_x, u_y = uvs[:, 0].tolist(), uvs[:, 1].tolist()
    n_x, n_y, n_z = normals[:, 0].tolist(), normals[:, 1].tolist(), normals[:, 2].tolist()
    f1 = faces + 1
    fa, fb, fc = f1[:, 0].tolist(), f1[:, 1].tolist(), f1[:, 2].tolist()

    v_fmt = "v {:.4f} {:.4f} {:.4f}\n".format
    vt_fmt = "vt {:.4f} {:.4f}\n".format
    vn_fmt = "vn {:.4f} {:.4f} {:.4f}\n".format
    f_fmt = "f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}\n".format

    chunks: list[str] = [
        f"# TernaryUnityAI v2 Layered Edge-Aware Reconstructed Mesh\nmtllib {mtl_path.name}\no TernaryMesh\nusemtl ternary_pbr\n",
        "".join(map(v_fmt, v_x, v_y, v_z)),
        "".join(map(vt_fmt, u_x, u_y)),
        "".join(map(vn_fmt, n_x, n_y, n_z)),
    ]

    # Build ordered material face spans cleanly
    n_faces = len(fa)
    splits: list[tuple[int, str]] = [(0, "ternary_pbr")]
    if fg_back_face_start is not None and fg_back_albedo_filename and 0 < fg_back_face_start < n_faces:
        splits.append((fg_back_face_start, "ternary_fg_back"))
    if bg_face_start is not None and bg_albedo_filename and 0 < bg_face_start < n_faces:
        splits.append((bg_face_start, "ternary_bg"))
    splits.sort(key=lambda item: item[0])

    for i, (start_idx, mat_name) in enumerate(splits):
        end_idx = splits[i + 1][0] if i + 1 < len(splits) else n_faces
        if i > 0:
            chunks.append(f"usemtl {mat_name}\n")
        chunks.append("".join(map(f_fmt, fa[start_idx:end_idx], fb[start_idx:end_idx], fc[start_idx:end_idx])))

    obj_path.write_bytes("".join(chunks).encode("ascii"))


def _try_open3d_poisson(
    vertices: np.ndarray,
    normals: np.ndarray,
    colors_rgb: np.ndarray,
    depth_octree: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Optionally run Open3D Screened Poisson reconstruction if open3d is installed."""
    try:
        import open3d as o3d  # type: ignore[import-untyped]
    except ImportError:
        return None

    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(vertices.astype(np.float64))
        pcd.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(colors_rgb.astype(np.float64) / 255.0)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.2)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=depth_octree
        )
        densities_np = np.asarray(densities)
        if densities_np.size > 0:
            threshold = float(np.quantile(densities_np, 0.04))
            mesh.remove_vertices_by_mask(densities_np < threshold)
        mesh.compute_vertex_normals()

        out_verts = np.asarray(mesh.vertices, dtype=np.float32)
        out_faces = np.asarray(mesh.triangles, dtype=np.int32)
        out_colors = np.clip(np.asarray(mesh.vertex_colors) * 255.0, 0, 255).astype(np.uint8)
        if len(out_verts) == 0 or len(out_faces) == 0:
            return None
        return out_verts, out_faces, out_colors
    except Exception as exc:  # noqa: BLE001
        logger.warning("Open3D Poisson reconstruction failed (%s); falling back to grid mesh.", exc)
        return None


def _compute_boundary_vertex_mask(
    n_verts: int,
    faces: np.ndarray,
    border_lock_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return boolean mask of movable open-boundary vertices in ``faces``."""
    bnd_mask = np.zeros(n_verts, dtype=bool)
    if n_verts == 0 or len(faces) == 0:
        return bnd_mask
    all_e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    sorted_e = np.sort(all_e, axis=1)
    keys = sorted_e[:, 0].astype(np.int64) * n_verts + sorted_e[:, 1].astype(np.int64)
    uniq_keys, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq_keys[counts == 1]
    if bnd_keys.size == 0:
        return bnd_mask
    bnd_mask[(bnd_keys // n_verts).astype(np.int32)] = True
    bnd_mask[(bnd_keys % n_verts).astype(np.int32)] = True
    if border_lock_mask is not None:
        bnd_mask &= ~border_lock_mask
    return bnd_mask


def _prune_disconnected_mesh_shards(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    colors: np.ndarray,
    border_lock: np.ndarray | None = None,
    face_w: np.ndarray | None = None,
    used_indices: np.ndarray | None = None,
    *,
    primary_only: bool = False,
    min_frac: float = 0.02,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Prune small disconnected mesh shards (or secondary islands when ``primary_only=True``)."""
    if len(faces) == 0 or len(verts) == 0:
        return verts, faces, uvs, colors, border_lock, face_w, used_indices
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        n_v = len(verts)
        n_f = len(faces)
        all_e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
        sorted_e = np.sort(all_e, axis=1)
        keys = sorted_e[:, 0].astype(np.int64) * (n_v + 1) + sorted_e[:, 1].astype(np.int64)
        f_ids = np.tile(np.arange(n_f, dtype=np.int32), 3)

        order = np.argsort(keys, kind="mergesort")
        sk = keys[order]
        sf = f_ids[order]
        same = sk[:-1] == sk[1:]
        fa = sf[:-1][same]
        fb = sf[1:][same]

        if fa.size == 0:
            # No shared edges at all: fall back cleanly
            return verts, faces, uvs, colors, border_lock, face_w, used_indices

        rows = np.concatenate([fa, fb])
        cols = np.concatenate([fb, fa])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_f))
        n_comp, f_labels = connected_components(adj, directed=False, return_labels=True)
        if n_comp <= 1:
            return verts, faces, uvs, colors, border_lock, face_w, used_indices

        counts = np.bincount(f_labels, minlength=n_comp)
        total_f = n_f
        main_lbl = int(np.argmax(counts))
        if primary_only and int(counts[main_lbl]) >= int(0.5 * total_f):
            keep_comp = np.zeros(n_comp, dtype=bool)
            keep_comp[main_lbl] = True
        else:
            min_faces = max(16, int(min_frac * total_f))
            keep_comp = counts >= min_faces
            if not np.any(keep_comp):
                keep_comp[main_lbl] = True

        keep_faces_mask = keep_comp[f_labels]
        if bool(np.all(keep_faces_mask)):
            return verts, faces, uvs, colors, border_lock, face_w, used_indices

        kept_faces = faces[keep_faces_mask]
        uniq_v, inv = np.unique(kept_faces.reshape(-1), return_inverse=True)
        out_faces = inv.reshape(-1, 3).astype(np.int32)
        out_verts = verts[uniq_v]
        out_uvs = uvs[uniq_v]
        out_colors = colors[uniq_v]
        out_lock = border_lock[uniq_v] if border_lock is not None else None
        out_fw = face_w[uniq_v] if face_w is not None else None
        out_used = used_indices[uniq_v] if used_indices is not None else None
        return out_verts, out_faces, out_uvs, out_colors, out_lock, out_fw, out_used
    except Exception:
        return verts, faces, uvs, colors, border_lock, face_w, used_indices


def _build_min_gradient_quad_faces(z_grid: np.ndarray) -> np.ndarray:
    """Triangulate a 2D height/depth grid using min-gradient diagonal splitting (+Z CCW).

    For each quad ``(v00=TL, v01=TR, v10=BL, v11=BR)``, chooses the diagonal with
    smaller ``|dZ|`` (``|Z[r,c]-Z[r+1,c+1]|`` vs ``|Z[r,c+1]-Z[r+1,c]|``) to prevent
    diagonal sawtooth shading artifacts along curved silhouettes.
    """
    gh, gw = z_grid.shape
    r_idx = np.arange(gh - 1, dtype=np.int32)[:, None]
    c_idx = np.arange(gw - 1, dtype=np.int32)[None, :]
    v00 = (r_idx * gw + c_idx).reshape(-1)
    v01 = v00 + 1
    v10 = v00 + gw
    v11 = v10 + 1

    z_f = np.asarray(z_grid, dtype=np.float32)
    dz_main = np.abs(z_f[:-1, :-1] - z_f[1:, 1:]).reshape(-1)
    dz_anti = np.abs(z_f[:-1, 1:] - z_f[1:, :-1]).reshape(-1)
    use_main = (dz_main < dz_anti)[:, None]

    tri_a = np.where(
        use_main,
        np.stack([v00, v10, v11], axis=-1),
        np.stack([v00, v10, v01], axis=-1),
    )
    tri_b = np.where(
        use_main,
        np.stack([v00, v11, v01], axis=-1),
        np.stack([v01, v10, v11], axis=-1),
    )
    return np.concatenate([tri_a, tri_b], axis=0).astype(np.int32)


class MeshBuilder:
    """Builds textured, layered edge-aware PBR 3D meshes and preview maps from RGB + Depth."""

    def __init__(self) -> None:
        self.last_topology_mask: np.ndarray | None = None

    def build(
        self,
        rgb: np.ndarray | Image.Image,
        depth: np.ndarray,
        *,
        mask: np.ndarray | None = None,
        fg_subject_mask: np.ndarray | None = None,
        depth_scale: float = 1.0,
        fov_deg: float = 55.0,
        max_grid: int = 384,
        discontinuity_threshold: float = 0.08,
        smooth_iters: int = 2,
        output_dir: Path | str,
        job_id: str,
        export_formats: Sequence[str] = ("glb", "obj", "ply"),
        use_open3d_poisson: bool = False,
        oblique_synthesis: bool = True,
        full_360: bool = False,
        user_selected_mask: bool = False,
        auto_repair: bool = True,
        scene_preset: str | None = None,
    ) -> MeshBuildResult:
        """Reconstruct a seamless 3D PBR mesh and write artifacts to ``output_dir``."""
        import trimesh
        from trimesh.visual import ColorVisuals, TextureVisuals
        from trimesh.visual.material import PBRMaterial

        t0 = time.perf_counter()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        geometry_backend = "cuda" if is_cuda_geometry_available() else "cpu"

        rgb_u8 = to_rgb_uint8(rgb)
        orig_h, orig_w = rgb_u8.shape[:2]

        depth_f = normalize_depth(depth)
        if depth_f.shape != (orig_h, orig_w):
            depth_f = normalize_depth(_resize_depth(depth_f, orig_w, orig_h))

        # Pure depth-space bilateral denoising (ZERO RGB-to-depth texture leakage!)
        if min(orig_h, orig_w) >= 32:
            depth_refined = _bilateral_depth(
                depth_f,
                sigma_color=0.04,
                sigma_space=max(3.0, min(orig_h, orig_w) / 200.0),
            )
        else:
            depth_refined = depth_f

        mask_f: np.ndarray | None = None
        if mask is not None:
            m = np.asarray(mask, dtype=np.float32)
            if m.ndim == 3:
                m = m[:, :, 0]
            if m.shape != (orig_h, orig_w):
                m = _resize_depth(m, orig_w, orig_h)
            mask_f = np.clip(m, 0.0, 1.0)

        # 1. Full-resolution diagnostic & PBR textures
        depth_diag = _soft_clamp_depth_percentiles(depth_refined)
        ternary_mask_full = compute_ternary_discontinuity_mask(
            depth_diag, threshold=discontinuity_threshold
        )
        ternary_rgb = mask_to_rgb(ternary_mask_full)
        discontinuity_ratio = float(np.mean(ternary_mask_full != 0))

        depth_color_rgb = depth_to_colormap(depth_diag)
        # Prepare full-resolution foreground mask hint for mask-separated PBR normal & AO baking
        fg_mask_pbr: np.ndarray | None = None
        if mask_f is not None:
            fg_mask_pbr = mask_f >= 0.45
        elif fg_subject_mask is not None:
            fg_src = np.asarray(fg_subject_mask, dtype=np.float32)
            if fg_src.ndim == 3:
                fg_src = fg_src[:, :, 0]
            if fg_src.shape != (orig_h, orig_w):
                fg_src = _resize_depth(fg_src, orig_w, orig_h)
            fg_mask_pbr = fg_src >= 0.45

        t_pbr0 = time.perf_counter()
        normal_rgb, ao_u8, rough_u8 = compute_pbr_maps(
            rgb_u8,
            depth_refined,
            depth_scale=depth_scale,
            fov_deg=fov_deg,
            fg_mask=fg_mask_pbr,
        )
        pbr_bake_ms = (time.perf_counter() - t_pbr0) * 1000.0

        if mask_f is not None:
            alpha_u8 = np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)
            albedo_img = Image.fromarray(
                np.concatenate([rgb_u8, alpha_u8[:, :, None]], axis=-1), mode="RGBA"
            )
        else:
            albedo_img = Image.fromarray(rgb_u8, mode="RGB")

        normal_img = Image.fromarray(normal_rgb, mode="RGB")
        ao_img = Image.fromarray(ao_u8, mode="L")
        rough_img = Image.fromarray(rough_u8, mode="L")
        depth_color_img = Image.fromarray(depth_color_rgb, mode="RGB")
        ternary_img = Image.fromarray(ternary_rgb, mode="RGB")

        files: dict[str, str] = {}
        filenames: dict[str, str] = {}

        def _save_png(key: str, img: Image.Image, fname: str) -> Path:
            p = out_dir / fname
            img.save(p, format="PNG", optimize=False, compress_level=1)
            files[key] = str(p)
            filenames[key] = fname
            return p

        # Launch diagnostic PNG encoding asynchronously so it overlaps 100% with GPU geometry & LaMa!
        io_pool = ThreadPoolExecutor(max_workers=4)
        png_jobs = [
            ("albedo", albedo_img, "albedo.png"),
            ("depth_colormap", depth_color_img, "depth_colormap.png"),
            ("normal_map", normal_img, "normal_map.png"),
            ("ternary_mask", ternary_img, "ternary_mask.png"),
            ("ao_map", ao_img, "ao_map.png"),
            ("roughness_map", rough_img, "roughness_map.png"),
        ]
        pending_io = [io_pool.submit(_save_png, k, im, fn) for k, im, fn in png_jobs]

        # 2. Subsample to float32 reconstruction grid (zero uint8 quantization end-to-end!)
        max_dim = max(orig_h, orig_w)
        scale = min(1.0, float(max(8, max_grid)) / float(max_dim))
        gw = max(8, int(round(orig_w * scale)))
        gh = max(8, int(round(orig_h * scale)))

        rgb_grid = _resize_rgb(rgb_u8, gw, gh) if (gh, gw) != (orig_h, orig_w) else rgb_u8
        depth_grid_raw = (
            normalize_depth(_resize_depth(depth_refined, gw, gh))
            if (gh, gw) != (orig_h, orig_w)
            else depth_refined
        )
        if min(gh, gw) >= 24:
            depth_grid_raw = _bilateral_depth(depth_grid_raw, sigma_color=0.04, sigma_space=3.0)

        mask_grid = (
            np.clip(_resize_depth(mask_f, gw, gh), 0.0, 1.0)
            if mask_f is not None and (gh, gw) != (orig_h, orig_w)
            else mask_f
        )

        # Joint Guided Depth-to-Matte Fusion (Fix B): align float32 depth with BiRefNet/subject alpha
        alpha_for_fusion: np.ndarray | None = mask_grid
        if alpha_for_fusion is None and fg_subject_mask is not None:
            fg_m = np.asarray(fg_subject_mask, dtype=np.float32)
            if fg_m.ndim == 3:
                fg_m = fg_m[:, :, 0]
            alpha_for_fusion = (
                np.clip(_resize_depth(fg_m, gw, gh), 0.0, 1.0)
                if fg_m.shape != (gh, gw)
                else np.clip(fg_m, 0.0, 1.0)
            )
        if alpha_for_fusion is not None and min(gh, gw) >= 24:
            depth_grid_raw, _fusion_stats = fuse_depth_with_matte(
                depth_grid_raw,
                rgb_grid,
                alpha_for_fusion,
                radius=8,
                erosion_px=3,
            )

        depth_clamped = _soft_clamp_depth_percentiles(depth_grid_raw)
        ternary_grid = compute_semantic_ternary_topology_mask(
            depth_clamped,
            fg_mask=(alpha_for_fusion >= 0.48) if alpha_for_fusion is not None else None,
            threshold=discontinuity_threshold,
            depth_scale=depth_scale,
        )
        self.last_topology_mask = ternary_grid

        # 3. Camera-space inverse-depth perspective unprojection (+X right, +Y up, +Z toward viewer)
        fov_clamped = float(np.clip(fov_deg, 15.0, 120.0))
        fov_rad = math.radians(fov_clamped)
        focal = (gh * 0.5) / math.tan(fov_rad * 0.5)
        cx = (gw - 1) * 0.5
        cy = (gh - 1) * 0.5

        rows, cols = np.mgrid[0:gh, 0:gw].astype(np.float32)
        u_grid = cols / max(gw - 1, 1)
        v_grid = 1.0 - (rows / max(gh - 1, 1))

        # Min-gradient diagonal splitting triangulation with +Z front-facing CCW winding
        all_faces = _build_min_gradient_quad_faces(depth_clamped)
        total_candidate_faces = int(len(all_faces))

        # Scale-invariant relative disparity culling |grad(1/Z)| / (1/Z)
        z_cand = _disparity_to_z(depth_clamped, depth_scale)
        disp_flat = (1.0 / np.maximum(z_cand, 1e-4)).reshape(-1)
        tri_disp = disp_flat[all_faces]
        rel_disp_span = (tri_disp.max(axis=1) - tri_disp.min(axis=1)) / np.maximum(tri_disp.mean(axis=1), 1e-4)
        rel_thresh = max(0.004, float(discontinuity_threshold) * 0.90)
        ternary_flat = ternary_grid.reshape(-1)
        tri_t = ternary_flat[all_faces]
        all_protected = np.all(tri_t == 0, axis=1)
        bridges_ternary_cliff = (tri_t.min(axis=1) < 0) & (tri_t.max(axis=1) > 0)
        keep_single = all_protected | (
            (rel_disp_span <= rel_thresh) & ~(bridges_ternary_cliff & (rel_disp_span > rel_thresh * 0.5))
        )
        raw_cliff_faces = total_candidate_faces - int(np.sum(keep_single))

        fg_mask_grid: np.ndarray | None = None
        fg_alpha_smooth: np.ndarray | None = None
        use_layered_ldm = False
        include_background = True
        t_geom0 = time.perf_counter()
        if mask_grid is not None:
            # Isolated foreground cutout: route through the SAME high-quality sculpted
            # foreground + optional 360° back-shell pipeline, simply omitting Layer A (background)!
            fg_mask_grid, fg_alpha_smooth = _extract_clean_foreground_mask(
                depth_clamped,
                ternary_grid,
                discontinuity_threshold,
                fg_subject_mask=mask_grid,
                primary_only=(not user_selected_mask),
                user_selected=user_selected_mask,
            )
            if fg_mask_grid is not None:
                use_layered_ldm = True
                include_background = False
        elif (raw_cliff_faces > 0 or user_selected_mask) and discontinuity_threshold < 0.45:
            fg_mask_grid, fg_alpha_smooth = _extract_clean_foreground_mask(
                depth_clamped,
                ternary_grid,
                discontinuity_threshold,
                fg_subject_mask=fg_subject_mask,
                primary_only=(not user_selected_mask),
                user_selected=user_selected_mask,
            )
            if fg_mask_grid is not None:
                use_layered_ldm = True
                include_background = True

        frame_border_grid = np.zeros((gh, gw), dtype=bool)
        frame_border_grid[0, :] = True
        frame_border_grid[-1, :] = True
        frame_border_grid[:, 0] = True
        frame_border_grid[:, -1] = True

        albedo_fg_img: Image.Image = albedo_img
        albedo_fg_back_img: Image.Image | None = None
        albedo_bg_img: Image.Image | None = None
        fg_back_face_start: int | None = None
        bg_face_start: int | None = None
        fg_layer_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        fg_back_layer_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        bg_layer_tuple: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        reconstructed_with = "edge-aware-grid"
        oblique_applied = False
        full_360_applied = False
        head_yaw_deg: float | None = None

        if use_layered_ldm and fg_mask_grid is not None:
            reconstructed_with = "layered-depth-mesh"

            # ── Layer B: Seamless Sculpted Foreground Subject ──
            # 1. Locate head/face focus region, level backward forehead-to-chin pitch, and sculpt soft relief
            face_weight = _estimate_face_weight_map(rgb_grid, fg_mask_grid)
            depth_leveled = _level_head_vertical_tilt(depth_clamped, fg_mask_grid, face_weight)
            depth_sculpted = _sculpt_foreground_relief(
                depth_leveled, fg_mask=fg_mask_grid, face_weight=face_weight
            )
            # 2. Repair cliff-blurred rim depth pixels (prevents left-temple clipping & rim spikes)
            depth_fg_clean = _stabilize_foreground_rim_depth(depth_sculpted, fg_mask_grid)
            # 3. Inverse-depth projection (float32 end-to-end)
            z_fg_unbeveled = _disparity_to_z(depth_fg_clean, depth_scale)
            # 4. Bounded-slope GPU Screened Poisson dome + ear-rim stabilization + 2D isotropic face diffusion
            z_fg, h_poisson_grid = _apply_silhouette_inflation_poisson(
                z_fg_unbeveled,
                fg_mask_grid,
                focal,
                depth_scale,
                face_weight=face_weight,
                return_poisson_field=True,
            )
            z_fg = _soften_face_steep_slopes_2d(
                z_fg, fg_mask_grid, face_weight, focal, max_slope_world=0.80, iterations=12
            )
            # Gently soften extreme self-occlusion cliffs on body/limbs (e.g. hands/phone over shirt)
            # so limbs stay organically connected without gaping waist slits or rubber-sheet curtains!
            body_w = np.clip(1.0 - face_weight, 0.0, 1.0) * fg_mask_grid.astype(np.float32)
            z_fg = _soften_face_steep_slopes_2d(
                z_fg, fg_mask_grid, body_w, focal, max_slope_world=1.05, iterations=14
            )

            xs_fg = (cols - cx) * z_fg_unbeveled / focal
            ys_fg = -(rows - cy) * z_fg_unbeveled / focal
            zs_fg = -z_fg

            # 4b. 3DMM Head-Pose Fitting & foreshortened oblique cheek regularization
            head_fit: Head3DMMFit | None = None
            if oblique_synthesis or full_360:
                head_fit = fit_3dmm_head_pose(
                    rgb_grid,
                    xs_fg,
                    ys_fg,
                    zs_fg,
                    fg_mask_grid,
                    face_weight,
                    zs_unbeveled=-z_fg_unbeveled,
                )
                if head_fit is not None:
                    head_yaw_deg = round(math.degrees(head_fit.yaw_rad), 2)
                    if oblique_synthesis:
                        z_fg = regularize_foreshortened_cheek_geometry(
                            z_fg, xs_fg, ys_fg, fg_mask_grid, face_weight, head_fit
                        )
                        zs_fg = -z_fg

            # 5. Bias UVs downhill on steep internal occlusion skirts (chin->collar) using world Z gradient
            u_fg_grid, v_fg_grid = _bias_internal_occlusion_skirt_uvs(
                z_fg_unbeveled, fg_mask_grid, u_grid, v_grid
            )

            fg_verts_all = np.stack([xs_fg, ys_fg, zs_fg], axis=-1).reshape(-1, 3).astype(np.float32)
            fg_uvs_all = np.stack([u_fg_grid, v_fg_grid], axis=-1).reshape(-1, 2).astype(np.float32)
            bg_uvs_all = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2).astype(np.float32)
            colors_fg_all = rgb_grid.reshape(-1, 3).astype(np.uint8)
            border_flat = frame_border_grid.reshape(-1)
            face_w_flat = face_weight.reshape(-1)

            fg_flat = fg_mask_grid.reshape(-1)
            # Recompute true semantic Ternary Topology Mask with face ROI protection
            ternary_grid = compute_semantic_ternary_topology_mask(
                depth_fg_clean,
                fg_mask=fg_mask_grid,
                face_weight=face_weight,
                threshold=discontinuity_threshold,
                depth_scale=depth_scale,
            )
            self.last_topology_mask = ternary_grid
            ternary_flat = ternary_grid.reshape(-1)

            # Min-gradient diagonal splitting on final foreground Z (kills curved silhouette sawtooth!)
            all_faces_fg = _build_min_gradient_quad_faces(z_fg)
            keep_fg = np.all(fg_flat[all_faces_fg], axis=1)
            seam_culled = int(
                np.sum(np.any(fg_flat[all_faces_fg], axis=1) & (~keep_fg))
            )

            # Protected foreground interior (ternary_grid == 0) NEVER tears in portrait, 360, or balanced modes
            internal_culled = 0
            zero_hole_portrait = (
                user_selected_mask
                or full_360
                or (scene_preset == "portrait")
                or float(discontinuity_threshold) >= 0.05
            )
            if discontinuity_threshold < 0.45 and np.any(keep_fg) and not zero_hole_portrait:
                tri_t_fg = ternary_flat[all_faces_fg]
                tri_protected = np.all(tri_t_fg == 0, axis=1)
                z_fg_disp = (1.0 / np.maximum(z_fg, 1e-4)).reshape(-1)
                tri_dfg = z_fg_disp[all_faces_fg]
                fg_rel_span = (tri_dfg.max(axis=1) - tri_dfg.min(axis=1)) / np.maximum(tri_dfg.mean(axis=1), 1e-4)
                fg_cliff_thresh = max(0.18, float(discontinuity_threshold) * 2.2)
                valid_internal = tri_protected | (fg_rel_span <= fg_cliff_thresh)
                kept_after_cut = keep_fg & valid_internal
                if int(kept_after_cut.sum()) >= max(32, int(0.45 * int(keep_fg.sum()))):
                    internal_culled = int(keep_fg.sum()) - int(kept_after_cut.sum())
                    keep_fg = kept_after_cut
            fg_faces_raw = all_faces_fg[keep_fg]
            if len(fg_faces_raw) == 0:
                use_layered_ldm = False

        if use_layered_ldm and fg_mask_grid is not None:
            fg_used, fg_inv = np.unique(fg_faces_raw.reshape(-1), return_inverse=True)
            fg_faces = fg_inv.reshape(-1, 3).astype(np.int32)
            fg_verts = fg_verts_all[fg_used]
            fg_uvs = fg_uvs_all[fg_used]
            fg_colors = colors_fg_all[fg_used]
            fg_border_lock = border_flat[fg_used]
            fg_face_w = face_w_flat[fg_used]
            fg_ternary_used = ternary_flat[fg_used]

            (
                fg_verts,
                fg_faces,
                fg_uvs,
                fg_colors,
                fg_border_lock,
                fg_face_w,
                fg_used,
            ) = _prune_disconnected_mesh_shards(
                fg_verts,
                fg_faces,
                fg_uvs,
                fg_colors,
                fg_border_lock,
                fg_face_w,
                fg_used,
                primary_only=(not user_selected_mask),
                min_frac=0.005,
            )
            assert fg_border_lock is not None
            assert fg_face_w is not None
            assert fg_used is not None
            fg_ternary_used = ternary_flat[fg_used]

            # Sub-pixel iso-contour snapping + shrink-free Taubin boundary smoothing (zero serrated rim & zero ghost ring!)
            fg_verts, fg_uvs, fg_bnd_mask = _snap_and_smooth_open_boundary(
                fg_verts,
                fg_uvs,
                fg_faces,
                fg_border_lock,
                alpha_grid=fg_alpha_smooth,
                iso_level=0.45,
                gw=gw,
                gh=gh,
                focal=focal,
                iterations=8,
                lamb=0.46,
                mu=-0.44,
            )
            # Masked Taubin smoothing strictly on Ternary Mask == 0 interior vertices (lambda=0.50, mu=-0.53)
            if smooth_iters > 0:
                smooth_w = np.clip(1.0 - 0.50 * fg_face_w, 0.45, 1.0)
                taubin_lock = fg_border_lock | fg_bnd_mask | (fg_ternary_used != 0)
                fg_verts = _taubin_smooth(
                    fg_verts,
                    fg_faces,
                    iterations=max(3, min(5, smooth_iters + 2)),
                    lamb=0.50,
                    mu=-0.53,
                    lock_mask=taubin_lock,
                    vertex_weight=smooth_w,
                )

            # Trim extreme rim sliver/stretched triangles strictly on the outer perimeter (never inside face/protected ROI!)
            if len(fg_faces) >= 32 and discontinuity_threshold < 0.45:
                v0_f = fg_verts[fg_faces[:, 0]]
                v1_f = fg_verts[fg_faces[:, 1]]
                v2_f = fg_verts[fg_faces[:, 2]]
                e0_f = np.linalg.norm(v1_f - v0_f, axis=1)
                e1_f = np.linalg.norm(v2_f - v1_f, axis=1)
                e2_f = np.linalg.norm(v0_f - v2_f, axis=1)
                emax_f = np.maximum(np.maximum(e0_f, e1_f), e2_f)
                emin_f = np.maximum(np.minimum(np.minimum(e0_f, e1_f), e2_f), 1e-8)
                med_e_f = float(np.median(emax_f)) if emax_f.size else 1e-4
                aspect_f = emax_f / emin_f
                bnd_v_cnt = np.sum(fg_bnd_mask[fg_faces], axis=1)
                touches_face_roi = np.any(fg_face_w[fg_faces] >= 0.05, axis=1)
                if zero_hole_portrait:
                    # Only trim protruding boundary-ear slivers (a degree-1 leaf vertex -> 2 boundary edges)
                    # strictly outside the face ROI so zero interior holes or pinch splits can ever form.
                    v_face_val = np.bincount(fg_faces.reshape(-1), minlength=len(fg_verts))
                    has_leaf_ear_v = np.any(v_face_val[fg_faces] == 1, axis=1)
                    drop_tri = (aspect_f > 9.5) & has_leaf_ear_v & (bnd_v_cnt >= 2) & (~touches_face_roi)
                else:
                    bad_tri = (emax_f > max(med_e_f * 3.8, 1e-5)) | (aspect_f > 5.8)
                    touches_bnd = bnd_v_cnt > 0
                    drop_tri = bad_tri & (~touches_face_roi) & (touches_bnd | (emax_f > max(med_e_f * 4.5, 1e-5)))
                n_drop = int(np.sum(drop_tri))
                if 0 < n_drop < max(16, int(0.04 * len(fg_faces))):
                    fg_faces = fg_faces[~drop_tri]
                    if not zero_hole_portrait:
                        internal_culled += n_drop
                    (
                        fg_verts,
                        fg_faces,
                        fg_uvs,
                        fg_colors,
                        fg_border_lock,
                        fg_face_w,
                        fg_used,
                    ) = _prune_disconnected_mesh_shards(
                        fg_verts,
                        fg_faces,
                        fg_uvs,
                        fg_colors,
                        fg_border_lock,
                        fg_face_w,
                        fg_used,
                        primary_only=(not user_selected_mask),
                        min_frac=0.005,
                    )
                    assert fg_border_lock is not None
                    assert fg_face_w is not None
                    assert fg_used is not None
                    fg_bnd_mask = _compute_boundary_vertex_mask(
                        len(fg_verts), fg_faces, fg_border_lock
                    )

            repair_summary: dict[str, Any] = {
                "auto_repaired": False,
                "holes_filled": 0,
                "degenerate_removed": 0,
                "islands_removed": 0,
                "boundary_smoothed_vertices": 0,
                "interior_culled_faces": int(internal_culled),
            }
            if auto_repair and len(fg_faces) >= 3:
                pre_v_cnt = len(fg_verts)
                fg_verts, fg_faces, rep_info = repair_mesh_topology(
                    fg_verts,
                    fg_faces,
                    uvs=fg_uvs,
                    colors_rgb=fg_colors,
                    lock_mask=fg_border_lock,
                    is_closed_expected=False,
                    max_hole_edges=96,
                    smooth_boundary=True,
                    smooth_iters=2,
                    min_component_area_ratio=0.005,
                    keep_largest_only=(not user_selected_mask),
                )
                if rep_info["uvs"] is not None:
                    fg_uvs = rep_info["uvs"]
                if rep_info["colors_rgb"] is not None:
                    fg_colors = rep_info["colors_rgb"]
                if rep_info["lock_mask"] is not None:
                    fg_border_lock = rep_info["lock_mask"]
                if len(fg_verts) != pre_v_cnt:
                    if len(fg_verts) > pre_v_cnt and len(fg_used) == pre_v_cnt:
                        added_uvs = fg_uvs[pre_v_cnt:]
                        arow = np.clip(np.round((1.0 - added_uvs[:, 1]) * (gh - 1)), 0, gh - 1).astype(fg_used.dtype)
                        acol = np.clip(np.round(added_uvs[:, 0] * (gw - 1)), 0, gw - 1).astype(fg_used.dtype)
                        fg_used = np.concatenate([fg_used, arow * gw + acol], axis=0)
                        added_fw = np.zeros(len(fg_verts) - pre_v_cnt, dtype=fg_face_w.dtype)
                        fg_face_w = np.concatenate([fg_face_w, added_fw], axis=0)
                    else:
                        arow = np.clip(np.round((1.0 - fg_uvs[:, 1]) * (gh - 1)), 0, gh - 1).astype(fg_used.dtype)
                        acol = np.clip(np.round(fg_uvs[:, 0] * (gw - 1)), 0, gw - 1).astype(fg_used.dtype)
                        fg_used = arow * gw + acol
                        fg_face_w = face_weight[arow, acol].astype(fg_face_w.dtype)
                repair_summary = {
                    "auto_repaired": True,
                    "holes_filled": int(rep_info["holes_filled"]),
                    "degenerate_removed": int(rep_info["degenerate_removed"]),
                    "islands_removed": int(rep_info.get("islands_removed", 0)),
                    "boundary_smoothed_vertices": int(rep_info["boundary_smoothed_vertices"]),
                    "interior_culled_faces": int(internal_culled),
                }
                fg_bnd_mask = _compute_boundary_vertex_mask(
                    len(fg_verts), fg_faces, fg_border_lock
                )

            # 5b. Foreshortened Oblique UV Equalization + 3DMM Symmetry Texture Synthesis
            if oblique_synthesis and min(gh, gw) >= 24:
                u_unw_grid, _v_unw_grid, rgb_fg_unwrapped, obl_stats = (
                    synthesize_oblique_unwrapped_foreground(
                        rgb_u8,
                        xs_fg,
                        ys_fg,
                        zs_fg,
                        fg_mask_grid,
                        u_fg_grid,
                        v_fg_grid,
                        focal,
                        cx,
                        cy,
                        face_weight=face_weight,
                        head_fit=head_fit,
                        strength=0.72,
                    )
                )
                if obl_stats.get("applied"):
                    # Map snapped fg_uvs smoothly through the monotone row-wise arc-length warp
                    # so sub-pixel boundary snapping stays 100% aligned with unwrapped foreground texture!
                    orig_u_axis = np.linspace(0.0, 1.0, gw, dtype=np.float32)
                    used_rows_fg = np.clip(
                        np.round((1.0 - fg_uvs[:, 1]) * (gh - 1)).astype(np.int32),
                        0,
                        gh - 1,
                    )
                    # Vectorized bilinear lookup of u_unw_grid at (used_rows_fg, fg_uvs[:, 0]*(gw-1))
                    col_f = np.clip(fg_uvs[:, 0] * (gw - 1), 0.0, gw - 1.001)
                    c0 = col_f.astype(np.int32)
                    c1 = np.minimum(c0 + 1, gw - 1)
                    cf = col_f - c0
                    fg_uvs[:, 0] = (
                        u_unw_grid[used_rows_fg, c0] * (1.0 - cf)
                        + u_unw_grid[used_rows_fg, c1] * cf
                    )
                    fg_uvs[:, 0] = np.clip(fg_uvs[:, 0], 0.0, 1.0)
                    albedo_fg_img = Image.fromarray(rgb_fg_unwrapped, mode="RGB")
                    oblique_applied = True

            # ── Optional Full 360° Closed-Volume Back-Shell Synthesis ──
            z_fg_deepest_grid = z_fg.copy()
            back_verts: np.ndarray | None = None
            back_faces: np.ndarray | None = None
            back_uvs: np.ndarray | None = None
            back_colors: np.ndarray | None = None
            shared_bnd_mask: np.ndarray | None = None
            if full_360:
                (
                    fg_faces,
                    back_verts,
                    back_faces,
                    back_uvs,
                    back_albedo_rgb,
                    z_back_rh_grid,
                    shared_bnd_mask,
                ) = build_closed_360_back_shell(
                    fg_verts,
                    fg_faces,
                    fg_uvs,
                    fg_used,
                    fg_mask_grid,
                    h_poisson_grid,
                    rgb_u8,
                    focal=focal,
                    depth_scale=depth_scale,
                    head_fit=head_fit,
                    face_weight_grid=face_weight,
                )
                albedo_fg_back_img = Image.fromarray(back_albedo_rgb, mode="RGB")
                back_rgb_grid = (
                    _resize_rgb(back_albedo_rgb, gw, gh)
                    if back_albedo_rgb.shape[:2] != (gh, gw)
                    else back_albedo_rgb
                )
                back_colors = back_rgb_grid.reshape(-1, 3)[fg_used].astype(np.uint8)
                # Ensure background wall stays behind the closed 360° rear cranium!
                z_fg_deepest_grid = np.maximum(z_fg, -z_back_rh_grid).astype(np.float32)
                full_360_applied = True
                reconstructed_with = "layered-depth-mesh-360" if include_background else "isolated-360-mesh"

            if not include_background:
                reconstructed_with = "isolated-360-mesh" if full_360_applied else "isolated-sculpted-mesh"

            # Optical-axis Z centering: subject pivot at (0,0,0), original camera at (0,0,+z_pivot)
            z_pivot = float(np.median(z_fg_unbeveled[fg_mask_grid]))
            fg_verts[:, 2] += z_pivot
            if back_verts is not None:
                back_verts[:, 2] += z_pivot

            fg_normals = _smooth_rim_normals(
                _compute_vertex_normals(fg_verts, fg_faces), fg_faces, fg_bnd_mask, iterations=3
            )

            back_normals: np.ndarray | None = None
            if back_verts is not None and back_faces is not None and shared_bnd_mask is not None:
                back_normals = _compute_vertex_normals(back_verts, back_faces)
                # Seam-average normals along shared 90° silhouette contour for invisible front-to-back shading join!
                seam_n = fg_normals[shared_bnd_mask] + back_normals[shared_bnd_mask]
                seam_len = np.linalg.norm(seam_n, axis=1, keepdims=True)
                good_s = seam_len[:, 0] > 1e-6
                idx_s = np.flatnonzero(shared_bnd_mask)
                seam_unit = np.where(good_s[:, None], seam_n / np.maximum(seam_len, 1e-6), fg_normals[shared_bnd_mask])
                fg_normals[idx_s] = seam_unit
                back_normals[idx_s] = seam_unit

            fg_layer_tuple = (fg_verts, fg_faces, fg_normals, fg_uvs)

            if include_background:
                # ── Layer A: Seam-Free GPU RANSAC Planar Watertight Background Sheet ──
                otsu_fg = _otsu_threshold_values(depth_clamped)
                bg_depth_grid, bg_dil_mask, near_bg_region = _reconstruct_planar_background_depth(
                    depth_clamped, fg_mask_grid, otsu_fg=otsu_fg
                )
                z_bg = _disparity_to_z(bg_depth_grid, depth_scale)

                # Guarantee background stays strictly behind the inflated subject & 360° back shell
                # across both fg_mask_grid and a smoothly feathered dilated halo (zero sheet pull-through!)
                fg_actual_max_dist = float(np.max(-(fg_verts[:, 2] - z_pivot)))
                if back_verts is not None and len(back_verts) > 0:
                    fg_actual_max_dist = max(
                        fg_actual_max_dist, float(np.max(-(back_verts[:, 2] - z_pivot)))
                    )
                z_fg_global_floor = (
                    max(
                        fg_actual_max_dist,
                        float(np.percentile(z_fg_deepest_grid[fg_mask_grid], 98.0)),
                    )
                    + 0.025
                )
                z_fg_nearest = z_fg_deepest_grid.copy()
                halo_w = fg_mask_grid.astype(np.float32)
                try:
                    import cv2

                    halo_r = max(12, min(gh, gw) // 24)
                    dist_out, n_idx_bg = cv2.distanceTransformWithLabels(
                        (~fg_mask_grid).astype(np.uint8),
                        cv2.DIST_L2,
                        5,
                        labelType=cv2.DIST_LABEL_PIXEL,
                    )
                    fy_b, fx_b = np.nonzero(fg_mask_grid)
                    fg_z_vals = z_fg_deepest_grid[fy_b, fx_b]
                    if int(n_idx_bg.max()) == len(fg_z_vals):
                        z_fg_nearest = fg_z_vals[np.clip(n_idx_bg - 1, 0, len(fg_z_vals) - 1)]
                        z_fg_nearest = _blur_2d(
                            z_fg_nearest.astype(np.float32), sigma=max(3.5, min(gh, gw) / 80.0)
                        )
                    halo_lin = np.clip(1.0 - dist_out / float(halo_r), 0.0, 1.0).astype(np.float32)
                    halo_w = np.where(fg_mask_grid, 1.0, halo_lin * halo_lin * (3.0 - 2.0 * halo_lin)).astype(np.float32)
                except Exception:
                    pass

                z_bg_min_req = np.maximum(z_fg_nearest + 0.065, z_fg_global_floor).astype(np.float32)
                z_bg_halo = z_bg * (1.0 - halo_w) + np.maximum(z_bg, z_bg_min_req) * halo_w
                z_bg = np.where(fg_mask_grid, np.maximum(z_bg, z_bg_min_req), np.maximum(z_bg, z_bg_halo)).astype(np.float32)
                z_bg_floor_grid = np.where(
                    fg_mask_grid, z_bg_min_req, z_fg_global_floor - 0.005
                ).astype(np.float32)
                z_bg = np.maximum(z_bg, z_bg_floor_grid).astype(np.float32)
                # Smoothly cap far-horizon Z magnification behind z_fg_global_floor so
                # perspective projection (z_far / z_near) cannot stretch distant outdoor triangles.
                z_bg_max_span = max(0.32, 0.24 * float(z_fg_global_floor))
                z_bg_excess = np.maximum(0.0, z_bg - float(z_fg_global_floor))
                z_bg = (
                    float(z_fg_global_floor)
                    + z_bg_max_span * np.tanh(z_bg_excess / z_bg_max_span)
                ).astype(np.float32)
                z_bg = np.maximum(z_bg, z_bg_floor_grid).astype(np.float32)
                z_bg = _enforce_background_lipschitz_slope_2d(
                    z_bg,
                    focal,
                    max_slope_world=1.05,
                    z_floor_grid=z_bg_floor_grid,
                    passes=3,
                )
                z_bg = _soften_face_steep_slopes_2d(
                    z_bg,
                    np.ones((gh, gw), dtype=bool),
                    np.ones((gh, gw), dtype=np.float32),
                    focal,
                    max_slope_world=1.05,
                    iterations=12,
                )
                z_bg = np.maximum(z_bg, z_bg_floor_grid).astype(np.float32)
                z_bg_floor_flat = z_bg_floor_grid.reshape(-1)

                xs_bg = (cols - cx) * z_bg / focal
                ys_bg = -(rows - cy) * z_bg / focal
                zs_bg = -z_bg

                bg_verts = np.stack([xs_bg, ys_bg, zs_bg], axis=-1).reshape(-1, 3).astype(np.float32)
                bg_uvs = bg_uvs_all
                bg_faces = _build_min_gradient_quad_faces(z_bg).astype(np.int32)

                if smooth_iters > 0:
                    bg_verts = _taubin_smooth(
                        bg_verts,
                        bg_faces,
                        iterations=max(2, smooth_iters),
                        lamb=0.30,
                        mu=-0.28,
                        lock_mask=border_flat,
                    )
                bg_verts[:, 2] = np.minimum(bg_verts[:, 2], -z_bg_floor_flat)
                bg_verts[:, 2] += z_pivot
                bg_normals = _compute_vertex_normals(bg_verts, bg_faces)

                rgb_bg_full = _inpaint_background_rgb_layered(
                    rgb_u8, fg_mask_grid, near_bg_region_grid=near_bg_region
                )
                albedo_bg_img = Image.fromarray(rgb_bg_full, mode="RGB")
                rgb_bg_grid = _resize_rgb(rgb_bg_full, gw, gh) if (gh, gw) != (orig_h, orig_w) else rgb_bg_full
                bg_colors = rgb_bg_grid.reshape(-1, 3).astype(np.uint8)
                bg_layer_tuple = (bg_verts, bg_faces, bg_normals, bg_uvs)

                if (
                    back_verts is not None
                    and back_faces is not None
                    and back_normals is not None
                    and back_uvs is not None
                    and back_colors is not None
                ):
                    fg_back_layer_tuple = (back_verts, back_faces, back_normals, back_uvs)
                    fg_v_cnt = len(fg_verts)
                    fb_v_cnt = len(back_verts)
                    fg_back_face_start = len(fg_faces)
                    bg_face_start = len(fg_faces) + len(back_faces)
                    vertices = np.concatenate([fg_verts, back_verts, bg_verts], axis=0)
                    normals = np.concatenate([fg_normals, back_normals, bg_normals], axis=0)
                    faces = np.concatenate(
                        [fg_faces, back_faces + fg_v_cnt, bg_faces + fg_v_cnt + fb_v_cnt],
                        axis=0,
                    )
                    uvs = np.concatenate([fg_uvs, back_uvs, bg_uvs], axis=0)
                    colors_rgb = np.concatenate([fg_colors, back_colors, bg_colors], axis=0)
                else:
                    fg_vert_count = len(fg_verts)
                    bg_face_start = len(fg_faces)
                    vertices = np.concatenate([fg_verts, bg_verts], axis=0)
                    normals = np.concatenate([fg_normals, bg_normals], axis=0)
                    faces = np.concatenate([fg_faces, bg_faces + fg_vert_count], axis=0)
                    uvs = np.concatenate([fg_uvs, bg_uvs], axis=0)
                    colors_rgb = np.concatenate([fg_colors, bg_colors], axis=0)
            else:
                # Isolated foreground subject (no background wall!)
                if (
                    back_verts is not None
                    and back_faces is not None
                    and back_normals is not None
                    and back_uvs is not None
                    and back_colors is not None
                ):
                    fg_back_layer_tuple = (back_verts, back_faces, back_normals, back_uvs)
                    fg_v_cnt = len(fg_verts)
                    fg_back_face_start = len(fg_faces)
                    vertices = np.concatenate([fg_verts, back_verts], axis=0)
                    normals = np.concatenate([fg_normals, back_normals], axis=0)
                    faces = np.concatenate([fg_faces, back_faces + fg_v_cnt], axis=0)
                    uvs = np.concatenate([fg_uvs, back_uvs], axis=0)
                    colors_rgb = np.concatenate([fg_colors, back_colors], axis=0)
                else:
                    vertices = fg_verts
                    normals = fg_normals
                    faces = fg_faces
                    uvs = fg_uvs
                    colors_rgb = fg_colors
            culled_faces = (seam_culled if seam_culled > 0 else raw_cliff_faces) + internal_culled
        else:
            repair_summary = {
                "auto_repaired": False,
                "holes_filled": 0,
                "degenerate_removed": 0,
                "islands_removed": 0,
                "boundary_smoothed_vertices": 0,
                "interior_culled_faces": 0,
            }
            # Single-layer reconstruction (smooth scenes or explicit foreground isolation cutout)
            single_fg_mask = (mask_grid >= 0.35) if mask_grid is not None else None
            depth_sculpted = _sculpt_foreground_relief(depth_clamped, fg_mask=single_fg_mask)
            z_dist = _disparity_to_z(depth_sculpted, depth_scale)
            z_dist = _soften_face_steep_slopes_2d(
                z_dist,
                single_fg_mask if single_fg_mask is not None else np.ones((gh, gw), dtype=bool),
                np.ones((gh, gw), dtype=np.float32),
                focal,
                max_slope_world=1.25 if user_selected_mask else 1.6,
                iterations=10 if user_selected_mask else 6,
            )
            xs = (cols - cx) * z_dist / focal
            ys = -(rows - cy) * z_dist / focal
            zs = -z_dist

            vertices_all = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3).astype(np.float32)
            uvs_all = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2).astype(np.float32)
            colors_all = rgb_grid.reshape(-1, 3).astype(np.uint8)
            border_flat = frame_border_grid.reshape(-1)

            keep = keep_single.copy()
            if mask_grid is not None:
                mask_flat = mask_grid.reshape(-1)
                tri_m = mask_flat[all_faces]
                in_snip = tri_m.min(axis=1) >= 0.25
                if user_selected_mask:
                    # Keep user-snipped object interior cohesive despite sharp local micro-relief
                    keep = in_snip & (rel_disp_span <= max(0.20, rel_thresh * 2.5))
                else:
                    keep &= in_snip

            kept_faces = all_faces[keep]
            if len(kept_faces) == 0 and total_candidate_faces > 0:
                logger.warning(
                    "Discontinuity/mask culling removed all %d faces; relaxing threshold.",
                    total_candidate_faces,
                )
                relaxed_thresh = max(rel_thresh * 3.0, float(np.percentile(rel_disp_span, 50)))
                kept_faces = all_faces[rel_disp_span <= relaxed_thresh]
                if len(kept_faces) == 0:
                    kept_faces = all_faces

            culled_faces = total_candidate_faces - int(len(kept_faces))

            used_verts, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
            faces = inverse.reshape(-1, 3).astype(np.int32)
            vertices = vertices_all[used_verts]
            uvs = uvs_all[used_verts]
            colors_rgb = colors_all[used_verts]
            lock_used = border_flat[used_verts]

            (
                vertices,
                faces,
                uvs,
                colors_rgb,
                lock_used,
                _,
                used_verts,
            ) = _prune_disconnected_mesh_shards(
                vertices,
                faces,
                uvs,
                colors_rgb,
                lock_used,
                None,
                used_verts,
                primary_only=False,
                min_frac=0.01,
            )
            assert lock_used is not None
            assert used_verts is not None

            z_pivot = float(np.median(-vertices[:, 2])) if len(vertices) else 1.5
            vertices[:, 2] += z_pivot

            if mask_grid is not None:
                vertices, uvs, _ = _snap_and_smooth_open_boundary(
                    vertices, uvs, faces, lock_used, iterations=4, lamb=0.42, mu=-0.40
                )
            if smooth_iters > 0:
                used_t_lock = lock_used | (ternary_flat[used_verts] != 0)
                vertices = _taubin_smooth(
                    vertices,
                    faces,
                    iterations=max(3, min(5, smooth_iters + 1)),
                    lamb=0.50,
                    mu=-0.53,
                    lock_mask=used_t_lock,
                )
            if auto_repair and len(faces) >= 3:
                pre_sv_cnt = len(vertices)
                vertices, faces, rep_s = repair_mesh_topology(
                    vertices,
                    faces,
                    uvs=uvs,
                    colors_rgb=colors_rgb,
                    lock_mask=lock_used,
                    is_closed_expected=False,
                    max_hole_edges=96,
                    smooth_boundary=(mask_grid is not None),
                    smooth_iters=2,
                    min_component_area_ratio=0.005,
                )
                if rep_s["uvs"] is not None:
                    uvs = rep_s["uvs"]
                if rep_s["colors_rgb"] is not None:
                    colors_rgb = rep_s["colors_rgb"]
                if rep_s["lock_mask"] is not None:
                    lock_used = rep_s["lock_mask"]
                if len(vertices) != pre_sv_cnt:
                    arow = np.clip(np.round((1.0 - uvs[:, 1]) * (gh - 1)), 0, gh - 1).astype(used_verts.dtype)
                    acol = np.clip(np.round(uvs[:, 0] * (gw - 1)), 0, gw - 1).astype(used_verts.dtype)
                    used_verts = arow * gw + acol
                repair_summary = {
                    "auto_repaired": True,
                    "holes_filled": int(rep_s["holes_filled"]),
                    "degenerate_removed": int(rep_s["degenerate_removed"]),
                    "islands_removed": int(rep_s.get("islands_removed", 0)),
                    "boundary_smoothed_vertices": int(rep_s["boundary_smoothed_vertices"]),
                    "interior_culled_faces": 0,
                }
            normals = _compute_vertex_normals(vertices, faces)

            # Support full 360° closed volume on isolated foreground cutouts too!
            if full_360 and mask_grid is not None and len(faces) > 16:
                iso_mask = mask_grid >= 0.25
                h_iso = _solve_poisson_inflation_field(iso_mask)
                face_w_iso = _estimate_face_weight_map(rgb_grid, iso_mask)
                head_fit_iso = fit_3dmm_head_pose(rgb_grid, xs, ys, zs, iso_mask, face_w_iso)
                if head_fit_iso is not None:
                    head_yaw_deg = round(math.degrees(head_fit_iso.yaw_rad), 2)
                (
                    faces_front,
                    b_verts,
                    b_faces,
                    b_uvs,
                    b_albedo_rgb,
                    _zb,
                    shared_iso_bnd,
                ) = build_closed_360_back_shell(
                    vertices,
                    faces,
                    uvs,
                    used_verts,
                    iso_mask,
                    h_iso,
                    rgb_u8,
                    focal=focal,
                    depth_scale=depth_scale,
                    head_fit=head_fit_iso,
                    face_weight_grid=face_w_iso,
                )
                n_front = _compute_vertex_normals(vertices, faces_front)
                n_back = _compute_vertex_normals(b_verts, b_faces)
                seam_n = n_front[shared_iso_bnd] + n_back[shared_iso_bnd]
                seam_len = np.linalg.norm(seam_n, axis=1, keepdims=True)
                idx_s = np.flatnonzero(shared_iso_bnd)
                seam_u = np.where(seam_len > 1e-6, seam_n / np.maximum(seam_len, 1e-6), n_front[shared_iso_bnd])
                n_front[idx_s] = seam_u
                n_back[idx_s] = seam_u

                albedo_fg_back_img = Image.fromarray(b_albedo_rgb, mode="RGB")
                b_rgb_g = _resize_rgb(b_albedo_rgb, gw, gh) if b_albedo_rgb.shape[:2] != (gh, gw) else b_albedo_rgb
                b_colors = b_rgb_g.reshape(-1, 3)[used_verts].astype(np.uint8)

                fg_layer_tuple = (vertices, faces_front, n_front, uvs)
                fg_back_layer_tuple = (b_verts, b_faces, n_back, b_uvs)
                fg_back_face_start = len(faces_front)
                v_cnt = len(vertices)
                vertices = np.concatenate([vertices, b_verts], axis=0)
                normals = np.concatenate([n_front, n_back], axis=0)
                faces = np.concatenate([faces_front, b_faces + v_cnt], axis=0)
                uvs = np.concatenate([uvs, b_uvs], axis=0)
                colors_rgb = np.concatenate([colors_rgb, b_colors], axis=0)
                full_360_applied = True
                reconstructed_with = "isolated-360-mesh"

        # 8. Optional Open3D Screened Poisson reconstruction
        if use_open3d_poisson:
            poisson_res = _try_open3d_poisson(vertices, normals, colors_rgb)
            if poisson_res is not None:
                vertices, faces, colors_rgb = poisson_res
                normals = _compute_vertex_normals(vertices, faces)
                v_min = vertices.min(axis=0)
                v_span = np.maximum(vertices.max(axis=0) - v_min, 1e-6)
                uvs = np.stack(
                    [
                        (vertices[:, 0] - v_min[0]) / v_span[0],
                        (vertices[:, 1] - v_min[1]) / v_span[1],
                    ],
                    axis=-1,
                ).astype(np.float32)
                albedo_bg_img = None
                albedo_fg_back_img = None
                fg_layer_tuple = None
                fg_back_layer_tuple = None
                bg_layer_tuple = None
                fg_back_face_start = None
                bg_face_start = None
                reconstructed_with = "open3d-poisson"

        t_repair0 = time.perf_counter()
        geometry_ms = (t_repair0 - t_geom0) * 1000.0
        # 8b. Pre-export mesh topology health check
        health_report = analyze_mesh_health(
            vertices,
            faces,
            is_closed_expected=False,
            discontinuity_threshold=discontinuity_threshold,
            user_selected_mask=user_selected_mask,
            repair_stats=repair_summary,
        )
        mesh_health_dict = health_report.to_dict()
        mesh_health_dict["interior_culled_faces"] = int(repair_summary.get("interior_culled_faces", 0))
        mesh_health_dict["islands_removed"] = int(repair_summary.get("islands_removed", 0))
        health_warnings = list(health_report.warnings)
        repair_health_ms = (time.perf_counter() - t_repair0) * 1000.0

        # 9. Export requested 3D formats
        t_export0 = time.perf_counter()
        formats_lower = {fmt.lower().lstrip(".") for fmt in export_formats}

        # Preserve full native photo resolution (up to 2048px) per layer — ZERO atlas halving!
        glb_tex_max = 2048

        def _cap_tex(img_in: Image.Image) -> Image.Image:
            if max(img_in.size) > glb_tex_max:
                sc_t = glb_tex_max / float(max(img_in.size))
                return img_in.resize(
                    (max(64, int(round(img_in.width * sc_t))), max(64, int(round(img_in.height * sc_t)))),
                    Image.Resampling.LANCZOS,
                )
            return img_in

        glb_albedo = _cap_tex(albedo_fg_img)

        def _export_glb() -> None:
            meta_dict = {
                "camera_z": round(float(z_pivot), 5),
                "fov_deg": round(float(fov_clamped), 2),
                "reconstructed_with": reconstructed_with,
                "geometry_backend": geometry_backend,
                "full_360": full_360_applied,
                "oblique_synthesis": oblique_applied,
            }
            if fg_layer_tuple is not None and (bg_layer_tuple is not None or fg_back_layer_tuple is not None):
                scene_parts: dict[str, trimesh.Trimesh] = {}
                fg_v, fg_f, fg_n, fg_uv = fg_layer_tuple
                fg_mat = PBRMaterial(
                    name="ternary_fg",
                    baseColorTexture=glb_albedo,
                    metallicFactor=0.0,
                    roughnessFactor=0.90,
                    doubleSided=not full_360_applied,
                    alphaMode="OPAQUE",
                )
                scene_parts["foreground"] = trimesh.Trimesh(
                    vertices=fg_v,
                    faces=fg_f,
                    vertex_normals=fg_n,
                    visual=TextureVisuals(uv=fg_uv, material=fg_mat),
                    metadata=meta_dict,
                    process=False,
                )
                if fg_back_layer_tuple is not None and albedo_fg_back_img is not None:
                    fb_v, fb_f, fb_n, fb_uv = fg_back_layer_tuple
                    fb_mat = PBRMaterial(
                        name="ternary_fg_back",
                        baseColorTexture=_cap_tex(albedo_fg_back_img),
                        metallicFactor=0.0,
                        roughnessFactor=0.92,
                        doubleSided=False,
                        alphaMode="OPAQUE",
                    )
                    scene_parts["foreground_back"] = trimesh.Trimesh(
                        vertices=fb_v,
                        faces=fb_f,
                        vertex_normals=fb_n,
                        visual=TextureVisuals(uv=fb_uv, material=fb_mat),
                        process=False,
                    )
                if bg_layer_tuple is not None and albedo_bg_img is not None:
                    bg_v, bg_f, bg_n, bg_uv = bg_layer_tuple
                    # Cap background GLB texture at 768px (matches inpainted backdrop detail & 2.5x faster PNG encode!)
                    bg_tex = albedo_bg_img
                    if max(bg_tex.size) > 768:
                        bg_sc = 768.0 / float(max(bg_tex.size))
                        bg_tex = bg_tex.resize(
                            (max(64, int(round(bg_tex.width * bg_sc))), max(64, int(round(bg_tex.height * bg_sc)))),
                            Image.Resampling.LANCZOS,
                        )
                    bg_mat = PBRMaterial(
                        name="ternary_bg",
                        baseColorTexture=bg_tex,
                        metallicFactor=0.0,
                        roughnessFactor=0.92,
                        # Back-face cull the background plane in 360° mode so orbiting behind
                        # the subject (90°–270°) gives a 100% unobstructed rear view!
                        doubleSided=not full_360_applied,
                        alphaMode="OPAQUE",
                    )
                    scene_parts["background"] = trimesh.Trimesh(
                        vertices=bg_v,
                        faces=bg_f,
                        vertex_normals=bg_n,
                        visual=TextureVisuals(uv=bg_uv, material=bg_mat),
                        process=False,
                    )
                scene_out = trimesh.Scene(scene_parts)
                glb_bytes = scene_out.export(file_type="glb")
            else:
                pbr_material = PBRMaterial(
                    name="ternary_pbr",
                    baseColorTexture=glb_albedo,
                    metallicFactor=0.0,
                    roughnessFactor=0.90,
                    doubleSided=True,
                    alphaMode="OPAQUE" if use_layered_ldm else ("BLEND" if mask_f is not None else "OPAQUE"),
                )
                tex_mesh = trimesh.Trimesh(
                    vertices=vertices,
                    faces=faces,
                    vertex_normals=normals,
                    visual=TextureVisuals(uv=uvs, material=pbr_material),
                    metadata=meta_dict,
                    process=False,
                )
                glb_bytes = tex_mesh.export(file_type="glb")

            glb_fname = f"{job_id}.glb"
            glb_path = out_dir / glb_fname
            glb_path.write_bytes(glb_bytes)
            files["glb"] = str(glb_path)
            filenames["glb"] = glb_fname

        def _export_obj() -> None:
            obj_fname = f"{job_id}.obj"
            mtl_fname = f"{job_id}.mtl"
            obj_path = out_dir / obj_fname
            mtl_path = out_dir / mtl_fname
            bg_albedo_fname: str | None = None
            fg_back_albedo_fname: str | None = None
            if albedo_bg_img is not None and bg_face_start is not None:
                _save_png("albedo_bg", albedo_bg_img, "albedo_bg.png")
                bg_albedo_fname = "albedo_bg.png"
            if albedo_fg_back_img is not None and fg_back_face_start is not None:
                _save_png("albedo_fg_back", albedo_fg_back_img, "albedo_fg_back.png")
                fg_back_albedo_fname = "albedo_fg_back.png"
            _write_obj_and_mtl(
                obj_path=obj_path,
                mtl_path=mtl_path,
                vertices=vertices,
                uvs=uvs,
                normals=normals,
                faces=faces,
                albedo_filename="albedo.png",
                normal_filename="normal_map.png",
                bg_face_start=bg_face_start,
                bg_albedo_filename=bg_albedo_fname,
                fg_back_face_start=fg_back_face_start,
                fg_back_albedo_filename=fg_back_albedo_fname,
            )
            files["obj"] = str(obj_path)
            filenames["obj"] = obj_fname
            files["mtl"] = str(mtl_path)
            filenames["mtl"] = mtl_fname

        def _export_ply() -> None:
            alpha_col = np.full((len(colors_rgb), 1), 255, dtype=np.uint8)
            rgba_verts = np.concatenate([colors_rgb, alpha_col], axis=1)
            ply_mesh = trimesh.Trimesh(
                vertices=vertices,
                faces=faces,
                vertex_normals=normals,
                visual=ColorVisuals(vertex_colors=rgba_verts),
                process=False,
            )
            ply_fname = f"{job_id}.ply"
            ply_path = out_dir / ply_fname
            ply_bytes = ply_mesh.export(file_type="ply")
            if isinstance(ply_bytes, str):
                ply_path.write_text(ply_bytes, encoding="utf-8")
            else:
                ply_path.write_bytes(ply_bytes)
            files["ply"] = str(ply_path)
            filenames["ply"] = ply_fname

        try:
            if "glb" in formats_lower:
                pending_io.append(io_pool.submit(_export_glb))
            if "obj" in formats_lower:
                pending_io.append(io_pool.submit(_export_obj))
            if "ply" in formats_lower:
                pending_io.append(io_pool.submit(_export_ply))
            for fut in pending_io:
                fut.result()
        finally:
            io_pool.shutdown(wait=True)

        bounds_min = [round(float(x), 4) for x in vertices.min(axis=0)] if len(vertices) else [0.0, 0.0, 0.0]
        bounds_max = [round(float(x), 4) for x in vertices.max(axis=0)] if len(vertices) else [0.0, 0.0, 0.0]
        export_ms = (time.perf_counter() - t_export0) * 1000.0
        build_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stage_timings_ms = {
            "pbr_bake_ms": round(pbr_bake_ms, 2),
            "geometry_ms": round(geometry_ms, 2),
            "repair_health_ms": round(repair_health_ms, 2),
            "export_ms": round(export_ms, 2),
        }

        return MeshBuildResult(
            job_id=job_id,
            vertex_count=int(len(vertices)),
            face_count=int(len(faces)),
            culled_faces=culled_faces,
            discontinuity_ratio=round(discontinuity_ratio, 4),
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            build_ms=build_ms,
            reconstructed_with=reconstructed_with,
            geometry_backend=geometry_backend,
            full_360=full_360_applied,
            oblique_synthesis=oblique_applied,
            head_yaw_deg=head_yaw_deg,
            camera_z=round(float(z_pivot), 5),
            fov_deg=round(float(fov_clamped), 2),
            files=files,
            filenames=filenames,
            mesh_health=mesh_health_dict,
            warnings=health_warnings,
            stage_timings_ms=stage_timings_ms,
        )
