"""3DMM-guided oblique texture synthesis, ear-rim stabilization, and 360° closed-shell builder.

Addresses two core limitations of monocular 2.5D layered relief meshes:
1. **Foreshortened Oblique Stretching**: Fits a 3DMM parametric cranial/facial pose
   (center, semi-axes, yaw angle, mid-sagittal symmetry plane), performs monotone
   3D arc-length UV equalization to expand compressed oblique cheek/eye texels, and
   synthesizes unstretched oblique pixels via illumination-matched 3DMM symmetry
   transfer + anisotropic multi-view texture refinement.
2. **Open-Back Relief Shell & Extreme 72°–90° Profiles**:
   - Detects protruding lateral ear rims along the head silhouette and prevents
     Poisson silhouette inflation from rolling the ear backward at 72°–90°.
   - Optionally synthesizes a watertight, manifold 360° closed-volume back shell
     using GPU harmonic rim-depth interpolation + anatomically proportioned rear
     cranial/object dome + coherent non-Janus 360° back texture synthesis.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ternary_ai.ai.gpu_geometry import (
    gaussian_blur_gpu,
    solve_harmonic_interpolation_gpu,
    solve_screened_poisson_gpu,
    taubin_smooth_gpu,
)

logger = logging.getLogger(__name__)


@dataclass
class Head3DMMFit:
    """Parametric 3DMM cranial/facial pose & symmetry plane fit in right-handed camera space."""

    center_3d: np.ndarray  # (3,) [cx, cy, cz] in right-handed camera space (+Z toward viewer)
    radii_3d: np.ndarray  # (3,) [rx, ry, rz] anatomical cranial semi-axes
    yaw_rad: float  # +yaw => subject turned toward viewer's +X (right cheek/eye foreshortened)
    pitch_rad: float
    sym_normal: np.ndarray  # (3,) unit normal to mid-sagittal symmetry plane
    head_mask_grid: np.ndarray  # (H, W) bool mask of head/cranium region
    head_y_top: int
    head_y_neck: int
    head_cx_px: float
    head_cy_px: float
    head_rx_px: float
    head_ry_px: float
    confidence: float


def _blur_fast(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    gpu = gaussian_blur_gpu(arr, sigma)
    if gpu is not None:
        return gpu
    try:
        import cv2

        k = max(3, int(round(sigma * 4.0)) | 1)
        return cv2.GaussianBlur(arr.astype(np.float32), (k, k), sigmaX=sigma)
    except ImportError:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)


def _solve_harmonic_fallback_cpu(
    values: np.ndarray,
    known_mask: np.ndarray,
    domain_mask: np.ndarray,
    max_work: int = 96,
) -> np.ndarray:
    """Fast CPU Red-Black SOR harmonic interpolation fallback when CUDA is unavailable."""
    import cv2

    is_2d = values.ndim == 2
    val_3d = values[:, :, None] if is_2d else values
    h, w, c = val_3d.shape
    scale = min(1.0, float(max_work) / float(max(h, w)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    k_f = known_mask.astype(np.float32)
    d_f = domain_mask.astype(np.float32)
    if (sh, sw) != (h, w):
        k_s = cv2.resize(k_f, (sw, sh), interpolation=cv2.INTER_AREA) > 0.05
        v_num = cv2.resize(val_3d.astype(np.float32) * k_f[:, :, None], (sw, sh), interpolation=cv2.INTER_AREA)
        v_den = np.maximum(cv2.resize(k_f, (sw, sh), interpolation=cv2.INTER_AREA), 1e-6)
        if v_num.ndim == 2:
            v_num = v_num[:, :, None]
        v_s = v_num / v_den[:, :, None]
        d_s = cv2.resize(d_f, (sw, sh), interpolation=cv2.INTER_LINEAR) >= 0.5
    else:
        k_s, v_s, d_s = known_mask.astype(bool), val_3d.astype(np.float32), domain_mask.astype(bool)

    unknown = d_s & (~k_s)
    if not np.any(unknown):
        return values.astype(np.float32, copy=True)

    mean_v = np.mean(v_s[k_s], axis=0) if np.any(k_s) else np.zeros(c, dtype=np.float32)
    u = np.where(k_s[:, :, None], v_s, mean_v[None, None, :]).astype(np.float32)
    active = (d_s | k_s).astype(np.float32)

    cnt = np.zeros((sh, sw), dtype=np.float32)
    cnt[1:, :] += active[:-1, :]
    cnt[:-1, :] += active[1:, :]
    cnt[:, 1:] += active[:, :-1]
    cnt[:, :-1] += active[:, 1:]
    inv_cnt = 1.0 / np.maximum(cnt, 1.0)

    rr, cc = np.mgrid[0:sh, 0:sw]
    red = ((rr + cc) % 2 == 0) & unknown
    blk = ((rr + cc) % 2 == 1) & unknown
    omega = 1.68

    for _ in range(55):
        for parity in (red, blk):
            s = np.zeros_like(u)
            s[1:, :] += u[:-1, :] * active[:-1, :, None]
            s[:-1, :] += u[1:, :] * active[1:, :, None]
            s[:, 1:] += u[:, :-1, :] * active[:, :-1, None]
            s[:, :-1] += u[:, 1:, :] * active[:, 1:, None]
            avg = s * inv_cnt[:, :, None]
            u[parity] += omega * (avg[parity] - u[parity])

    if (sh, sw) != (h, w):
        u_full = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
        if u_full.ndim == 2:
            u_full = u_full[:, :, None]
    else:
        u_full = u
    u_full = np.where(known_mask[:, :, None], val_3d, u_full).astype(np.float32)
    return u_full[:, :, 0] if is_2d else u_full


def solve_harmonic_field(
    values: np.ndarray,
    known_mask: np.ndarray,
    domain_mask: np.ndarray,
    *,
    max_work: int = 128,
) -> np.ndarray:
    """Solve harmonic Laplace interpolation on CUDA with seamless CPU fallback."""
    gpu = solve_harmonic_interpolation_gpu(values, known_mask, domain_mask, max_work=max_work)
    if gpu is not None:
        return gpu
    return _solve_harmonic_fallback_cpu(values, known_mask, domain_mask, max_work=min(96, max_work))


def detect_ear_protrusion_mask(
    fg_mask: np.ndarray,
    face_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Detect lateral ear protrusions along the upper head silhouette.

    Returns a smooth ``[0, 1]`` float32 weight mask localized strictly on protruding
    outer ear rims so silhouette inflation does not roll the outer ear backward at 72°–90°.
    """
    h, w = fg_mask.shape
    if not np.any(fg_mask) or min(h, w) < 32:
        return np.zeros((h, w), dtype=np.float32)
    if face_weight is not None and float(face_weight.max()) < 0.25:
        return np.zeros((h, w), dtype=np.float32)

    fg_ys = np.flatnonzero(np.any(fg_mask, axis=1))
    if fg_ys.size < 16:
        return np.zeros((h, w), dtype=np.float32)

    y_top, y_bot = int(fg_ys[0]), int(fg_ys[-1])
    fg_h = max(1, y_bot - y_top + 1)
    # Probe upper-head horizontal width
    widths: list[float] = []
    centers_x: list[float] = []
    for r in range(min(y_bot, y_top + int(0.14 * fg_h)), min(y_bot, y_top + int(0.30 * fg_h)) + 1):
        xs = np.flatnonzero(fg_mask[r])
        if xs.size >= 8:
            widths.append(float(xs[-1] - xs[0] + 1))
            centers_x.append(0.5 * float(xs[0] + xs[-1]))
    if not widths:
        return np.zeros((h, w), dtype=np.float32)

    head_w = float(np.median(widths))
    head_cx = float(np.median(centers_x))
    # Restrict ear search to the anatomical lateral ear band (22%..65% of head height down from crown)
    ear_y0 = max(0, y_top + int(0.24 * head_w * 1.15))
    ear_y1 = min(h - 1, y_top + int(0.88 * head_w * 1.15))
    if ear_y1 <= ear_y0 + 6:
        return np.zeros((h, w), dtype=np.float32)

    try:
        import cv2

        # Morphological opening with an ellipse of ~18% head width removes narrow protruding auricles
        kr = max(5, int(round(head_w * 0.16)) | 1)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr))
        opened = cv2.morphologyEx(fg_mask.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        protrusions = fg_mask & (~opened)

        rows_g, cols_g = np.mgrid[0:h, 0:w].astype(np.float32)
        in_ear_band = (rows_g >= ear_y0) & (rows_g <= ear_y1)
        lateral = np.abs(cols_g - head_cx) >= 0.34 * head_w

        # Also protect the outermost lateral silhouette strip in the ear band even if ear is flush
        pad_m = np.pad(fg_mask.astype(np.uint8), 1, mode="edge")
        dist_in = cv2.distanceTransform(pad_m, cv2.DIST_L2, 5)[1:-1, 1:-1]
        ear_protrusion = protrusions & in_ear_band & lateral
        ear_rim_band = fg_mask & in_ear_band & lateral & (dist_in <= max(4.0, head_w * 0.085))

        ear_raw = np.where(ear_protrusion, 1.0, np.where(ear_rim_band, 0.55, 0.0)).astype(np.float32)
        ear_smooth = _blur_fast(ear_raw, sigma=max(2.2, head_w * 0.045))
        return np.clip(ear_smooth * fg_mask.astype(np.float32), 0.0, 1.0).astype(np.float32)
    except Exception:
        return np.zeros((h, w), dtype=np.float32)


def fit_3dmm_head_pose(
    rgb_grid: np.ndarray,
    xs_fg: np.ndarray,
    ys_fg: np.ndarray,
    zs_fg: np.ndarray,
    fg_mask: np.ndarray,
    face_weight: np.ndarray,
    *,
    zs_unbeveled: np.ndarray | None = None,
) -> Head3DMMFit | None:
    """Fit a parametric 3DMM head ellipsoid, yaw angle, and mid-sagittal symmetry plane.

    Operates in right-handed camera coordinates ``(xs_fg, ys_fg, zs_fg)`` where
    ``+X`` is right, ``+Y`` is up, and ``+Z`` points toward the viewer. Uses
    ``zs_unbeveled`` (pre-Poisson-inflation depth) when provided so centered dome
    inflation never washes out the true monocular nose-ridge & cheek yaw signal.
    """
    h, w = fg_mask.shape
    face_core = fg_mask & (face_weight >= 0.30)
    if int(face_core.sum()) < 64:
        return None

    # Require actual skin-chroma presence so non-human sculptures/props don't trigger human face symmetry
    try:
        import cv2

        ycrcb = cv2.cvtColor(rgb_grid, cv2.COLOR_RGB2YCrCb)
        y_l, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        skin = face_core & (y_l >= 35) & (cr >= 130) & (cr <= 182) & (cb >= 75) & (cb <= 136)
        skin_frac = float(skin.sum()) / max(float(face_core.sum()), 1.0)
        if skin_frac < 0.20:
            return None
    except Exception:
        skin = face_core
        skin_frac = 0.5

    rows_g, cols_g = np.mgrid[0:h, 0:w].astype(np.float32)
    fg_ys = np.flatnonzero(np.any(fg_mask, axis=1))
    y_top = int(fg_ys[0])

    fy, fx = np.nonzero(face_core)
    head_cx_px = float(np.median(fx))
    head_cy_px = float(np.median(fy))
    head_rx_px = max(12.0, float(np.percentile(fx, 95) - np.percentile(fx, 5)) * 0.54)
    head_ry_px = max(14.0, float(np.percentile(fy, 95) - np.percentile(fy, 5)) * 0.58)
    y_neck = min(h - 1, int(round(head_cy_px + 1.18 * head_ry_px)))

    head_mask = fg_mask & (rows_g >= max(0, y_top)) & (rows_g <= y_neck)
    if int(head_mask.sum()) < 80:
        return None

    # Use pre-inflation unbeveled Z for yaw estimation so symmetric dome inflation doesn't dilute yaw!
    z_for_yaw = zs_unbeveled if zs_unbeveled is not None else zs_fg

    px = xs_fg[face_core]
    py = ys_fg[face_core]
    pz = zs_fg[face_core]
    pz_raw = z_for_yaw[face_core]

    hx_all = xs_fg[head_mask]
    hy_all = ys_fg[head_mask]

    cx_3d = float(np.median(hx_all))
    cy_3d = float(np.median(py))
    rx_3d = max(0.03, float(np.percentile(hx_all, 96) - np.percentile(hx_all, 4)) * 0.50)
    ry_3d = max(0.04, float(np.percentile(hy_all, 96) - np.percentile(hy_all, 4)) * 0.50)
    rz_3d = 1.10 * rx_3d  # Anatomical cranial depth-to-half-width ratio

    # Back-shifted cranial center sits ~0.82*rz behind the frontmost nose/face ridge
    z_front = float(np.percentile(pz, 95))
    cz_3d = z_front - 0.85 * rz_3d

    # Estimate head yaw from THREE physically exact 3D cues:
    # (1) Horizontal depth skew dZ/dX across the unbeveled face core:
    #     When turned toward +X (right), the right cheek recedes farther (-Z) while the
    #     left cheek faces the camera (+Z), producing a clean negative dZ/dX slope.
    # (2) Local nose-ridge protrusion peak (z_raw - smooth_dome) inside central face band:
    #     Subtracting the spherical dome isolates the nose bridge at x ~ +rx * sin(yaw)
    #     even when the near cheekbone sits slightly closer in absolute Z!
    # (3) Left-vs-right silhouette-side mean depth asymmetry across the head.
    dx = px - float(px.mean())
    dz = pz_raw - float(pz_raw.mean())
    denom = float(np.dot(dx, dx))
    yaw_slope = 0.0
    if denom > 1e-7:
        dz_dx = float(np.dot(dx, dz) / denom)
        z_span_face = max(float(np.percentile(pz_raw, 96) - np.percentile(pz_raw, 4)), 0.015)
        aspect_gain = float(np.clip(rx_3d / max(z_span_face, 0.02), 1.0, 5.0))
        yaw_slope = float(np.clip(math.atan(-dz_dx * aspect_gain * 1.15), -0.85, 0.85))

    # Local nose protrusion residual (removes symmetric spherical dome bias!)
    z_dome = _blur_fast(z_for_yaw, sigma=max(4.0, head_rx_px * 0.42))
    z_resid = z_for_yaw - z_dome
    mid_face = face_core & (np.abs(rows_g - head_cy_px) <= 0.55 * head_ry_px)
    yaw_nose = yaw_slope
    if int(mid_face.sum()) >= 24:
        r_vals = z_resid[mid_face]
        r_thr = float(np.percentile(r_vals, 93))
        nose_pts = mid_face & (z_resid >= r_thr) & (z_resid > 0.001)
        if int(nose_pts.sum()) >= 4:
            x_nose = float(np.median(xs_fg[nose_pts]))
            sin_y = float(np.clip((x_nose - cx_3d) / max(0.65 * rx_3d, 1e-4), -0.82, 0.82))
            yaw_nose = math.asin(sin_y)

    # Left vs right half mean depth asymmetry inside face core
    left_half = face_core & (xs_fg < cx_3d)
    right_half = face_core & (xs_fg > cx_3d)
    yaw_asym = yaw_slope
    if int(left_half.sum()) >= 16 and int(right_half.sum()) >= 16:
        z_l = float(np.median(z_for_yaw[left_half]))
        z_r = float(np.median(z_for_yaw[right_half]))
        z_span_h = max(float(np.percentile(pz_raw, 96) - np.percentile(pz_raw, 4)), 0.015)
        # Left closer (+Z) than right => subject turned right (+yaw)
        yaw_asym = float(np.clip(math.atan((z_l - z_r) / max(z_span_h * 0.55, 0.01)), -0.85, 0.85))

    yaw_rad = float(np.clip(0.42 * yaw_slope + 0.36 * yaw_nose + 0.22 * yaw_asym, -0.90, 0.90))

    # Pitch estimate
    dy = py - float(py.mean())
    denom_y = float(np.dot(dy, dy))
    pitch_rad = 0.0
    if denom_y > 1e-7:
        dz_dy = float(np.dot(dy, dz) / denom_y)
        pitch_rad = float(np.clip(math.atan(dz_dy * 0.8), -0.45, 0.45))

    # Unit normal to mid-sagittal symmetry plane in right-handed camera coords (+Z toward viewer)
    # Forward nose axis = (sin(yaw), 0, cos(yaw)), symmetry normal = (cos(yaw), 0, -sin(yaw))
    sym_normal = np.array([math.cos(yaw_rad), 0.0, -math.sin(yaw_rad)], dtype=np.float32)
    sym_normal /= max(float(np.linalg.norm(sym_normal)), 1e-6)

    confidence = float(np.clip(skin_frac * 1.4, 0.0, 1.0))
    return Head3DMMFit(
        center_3d=np.array([cx_3d, cy_3d, cz_3d], dtype=np.float32),
        radii_3d=np.array([rx_3d, ry_3d, rz_3d], dtype=np.float32),
        yaw_rad=yaw_rad,
        pitch_rad=pitch_rad,
        sym_normal=sym_normal,
        head_mask_grid=head_mask,
        head_y_top=y_top,
        head_y_neck=y_neck,
        head_cx_px=head_cx_px,
        head_cy_px=head_cy_px,
        head_rx_px=head_rx_px,
        head_ry_px=head_ry_px,
        confidence=confidence,
    )


def regularize_foreshortened_cheek_geometry(
    z_fg: np.ndarray,
    xs_fg: np.ndarray,
    ys_fg: np.ndarray,
    fg_mask: np.ndarray,
    face_weight: np.ndarray,
    head_fit: Head3DMMFit | None,
) -> np.ndarray:
    """Gently regularize extreme monocular depth anomalies on the foreshortened cheek/temple
    toward the fitted 3DMM anatomical cranial ellipsoid."""
    if head_fit is None or abs(head_fit.yaw_rad) < math.radians(6.0):
        return z_fg

    h, w = z_fg.shape
    zs_rh = -z_fg
    c = head_fit.center_3d
    r = head_fit.radii_3d

    # Compute which side is foreshortened (same sign as yaw_rad along symmetry normal!)
    rel_x = xs_fg - c[0]
    rel_y = ys_fg - c[1]
    rel_z = zs_rh - c[2]
    s_coord = rel_x * head_fit.sym_normal[0] + rel_z * head_fit.sym_normal[2]
    foreshortened_sign = 1.0 if head_fit.yaw_rad > 0.0 else -1.0
    # Weight ramps smoothly from 0 at mid-sagittal nose line to 1 on the far foreshortened cheek
    w_side = np.clip((s_coord * foreshortened_sign) / max(0.55 * r[0], 1e-4), 0.0, 1.0)

    # Ideal 3DMM cranial ellipsoid surface in right-handed Z
    nx_e = rel_x / max(r[0] * 1.04, 1e-4)
    ny_e = rel_y / max(r[1] * 1.06, 1e-4)
    r2_xy = nx_e * nx_e + ny_e * ny_e
    inside_e = r2_xy < 0.96
    # Raised-cosine radial & >=16px spatial transition band so zero hard seams appear
    t_rad = np.clip((0.96 - r2_xy) / 0.28, 0.0, 1.0).astype(np.float32)
    rad_cos = 0.5 * (1.0 - np.cos(np.pi * t_rad))
    try:
        import cv2

        active_zone = (inside_e & fg_mask & (w_side > 0.01) & (face_weight > 0.02)).astype(np.uint8)
        dist_band = cv2.distanceTransform(active_zone, cv2.DIST_L2, 5)
        t_px = np.clip(dist_band / 16.0, 0.0, 1.0).astype(np.float32)
        px_cos = 0.5 * (1.0 - np.cos(np.pi * t_px))
        feather_w = np.minimum(rad_cos, px_cos)
    except Exception:
        feather_w = rad_cos

    z_ellip_rh = c[2] + r[2] * np.sqrt(np.maximum(0.0, 1.0 - np.clip(r2_xy, 0.0, 0.99)))
    z_ellip_pos = np.maximum(-z_ellip_rh, 0.25)

    # Blend gently (max 28%) strictly on foreshortened oblique cheek/temple so front features stay exact
    w_blend = (
        w_side
        * face_weight
        * feather_w
        * fg_mask.astype(np.float32)
        * min(0.32, abs(head_fit.yaw_rad) * 0.45)
    )
    w_blend = _blur_fast(w_blend, sigma=max(4.0, min(h, w) / 72.0)) * fg_mask.astype(np.float32)
    z_out = z_fg * (1.0 - w_blend) + z_ellip_pos * w_blend
    return z_out.astype(np.float32)


def synthesize_oblique_unwrapped_foreground(
    rgb_full: np.ndarray,
    xs_fg: np.ndarray,
    ys_fg: np.ndarray,
    zs_fg: np.ndarray,
    fg_mask: np.ndarray,
    u_fg_grid: np.ndarray,
    v_fg_grid: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    *,
    face_weight: np.ndarray | None = None,
    head_fit: Head3DMMFit | None = None,
    strength: float = 0.72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Eliminate foreshortened oblique pixel stretching via monotone 3D arc-length UV
    equalization + 3DMM illumination-matched symmetry synthesis.

    Returns ``(u_unwrapped_grid, v_unwrapped_grid, unwrapped_albedo_rgb, stats_dict)``.
    """
    import cv2

    gh, gw = fg_mask.shape
    th, tw = rgb_full.shape[:2]
    stats: dict[str, Any] = {
        "applied": False,
        "head_yaw_deg": round(math.degrees(head_fit.yaw_rad), 2) if head_fit is not None else 0.0,
        "oblique_px_ratio": 0.0,
        "symmetry_px_synthesized": 0,
    }

    if not np.any(fg_mask) or min(gh, gw) < 24:
        return u_fg_grid, v_fg_grid, rgb_full, stats

    # 1. Compute 3D surface normals & horizontal 3D arc-length per grid row
    # Right-handed 3D points on grid: (gh, gw, 3)
    pts = np.stack([xs_fg, ys_fg, zs_fg], axis=-1).astype(np.float32)

    # Horizontal segment 3D length ds_x between adjacent columns (c-1 -> c)
    dp_x = pts[:, 1:, :] - pts[:, :-1, :]
    ds_x = np.linalg.norm(dp_x, axis=-1)  # (gh, gw-1)
    dx_flat = np.abs(dp_x[:, :, 0]) + 1e-6
    # Local stretch factor ds/dx (>= 1.0; > 1.5 on steep oblique cheeks/sides)
    stretch_x = np.ones((gh, gw), dtype=np.float32)
    stretch_x[:, 1:] = np.clip(ds_x / dx_flat, 1.0, 5.0)
    stretch_x[:, 0] = stretch_x[:, 1]

    # Only equalize inside foreground; keep background columns at nominal 1.0 spacing
    fg_pair = fg_mask[:, 1:] & fg_mask[:, :-1]
    med_step = float(np.median(ds_x[fg_pair])) if np.any(fg_pair) else 1.0
    step_w = np.where(fg_pair, np.clip(ds_x / max(med_step, 1e-6), 0.55, 3.8), 1.0).astype(np.float32)
    # Blend between uniform grid spacing (1.0) and true 3D arc length (step_w)
    # Softened vertically so adjacent rows stay smooth with zero UV shearing!
    eff_step = 1.0 + float(np.clip(strength, 0.0, 1.0)) * (step_w - 1.0)
    eff_step = _blur_fast(eff_step, sigma=max(1.5, gh / 140.0))
    eff_step = np.maximum(eff_step, 0.25)

    # Cumulative monotone arc-length coordinate u_arc in [0, 1] for each row
    cum = np.zeros((gh, gw), dtype=np.float32)
    cum[:, 1:] = np.cumsum(eff_step, axis=1)
    row_tot = np.maximum(cum[:, -1:], 1e-5)
    u_arc = cum / row_tot

    # Preserve any internal occlusion skirt UV offset (chin->collar) applied earlier
    base_u = np.linspace(0.0, 1.0, gw, dtype=np.float32)[None, :]
    skirt_du = u_fg_grid - base_u
    u_new = np.clip(u_arc + skirt_du, 0.0, 1.0).astype(np.float32)
    v_new = v_fg_grid.astype(np.float32, copy=True)

    # 2. Invert row-wise monotone warp u_arc(r, c) -> src_col(r, u_out) to build unwrapped albedo!
    # Keep native photo resolution (<= 1024px) so front view stays crisp and GLB packing stays fast
    out_w = min(1024, tw)
    out_h = min(1024, th)
    u_dst = np.linspace(0.0, 1.0, out_w, dtype=np.float32)

    # Compute source normalized x in [0, 1] for each grid row at out_w samples
    src_u_grid = np.empty((gh, out_w), dtype=np.float32)
    orig_u_axis = np.linspace(0.0, 1.0, gw, dtype=np.float32)
    for r in range(gh):
        src_u_grid[r] = np.interp(u_dst, u_arc[r], orig_u_axis)

    # Upsample map_x to (out_h, out_w) in source pixel coordinates
    map_x = cv2.resize(src_u_grid, (out_w, out_h), interpolation=cv2.INTER_LINEAR) * float(tw - 1)
    map_y = np.broadcast_to(
        np.linspace(0.0, float(th - 1), out_h, dtype=np.float32)[:, None],
        (out_h, out_w),
    ).copy()

    albedo_unwrapped = cv2.remap(
        rgb_full,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Compute surface view-grazing cosine nz on the grid to detect foreshortened pixels
    gy_x, gx_x = np.gradient(xs_fg)
    gy_y, gx_y = np.gradient(ys_fg)
    gy_z, gx_z = np.gradient(zs_fg)
    nx_g = gy_y * gx_z - gy_z * gx_y
    ny_g = gy_z * gx_x - gy_x * gx_z
    nz_g = gy_x * gx_y - gy_y * gx_x
    n_len = np.sqrt(nx_g * nx_g + ny_g * ny_g + nz_g * nz_g) + 1e-8
    nz_unit = np.abs(nz_g / n_len)

    # Oblique stretch weight in grid space: 0 where well-observed (front face!), -> 1 only where truly grazing!
    oblique_g = np.clip((0.56 - nz_unit) / 0.28, 0.0, 1.0)
    oblique_g = np.maximum(oblique_g, np.clip((stretch_x - 1.55) / 1.10, 0.0, 1.0))
    oblique_g = oblique_g * fg_mask.astype(np.float32)
    stats["oblique_px_ratio"] = round(float((oblique_g[fg_mask] > 0.25).mean()), 4)

    # 3. 3DMM Mid-Sagittal Symmetry Transfer (strictly on grazing cheek/temple skin — ZERO eye/lip cloning!)
    if head_fit is not None and head_fit.confidence >= 0.25:
        c = head_fit.center_3d
        s_n = head_fit.sym_normal  # (3,)
        grid_map_x = src_u_grid * float(gw - 1)
        grid_map_y = np.broadcast_to(np.arange(gh, dtype=np.float32)[:, None], (gh, out_w))

        ux = cv2.remap(xs_fg, grid_map_x, grid_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        uy = cv2.remap(ys_fg, grid_map_x, grid_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        uz = cv2.remap(zs_fg, grid_map_x, grid_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        unz = cv2.remap(nz_unit, grid_map_x, grid_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        u_obl = cv2.remap(oblique_g, grid_map_x, grid_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        u_fw = (
            cv2.remap(face_weight.astype(np.float32), grid_map_x, grid_map_y, cv2.INTER_LINEAR)
            if face_weight is not None
            else np.ones((gh, out_w), dtype=np.float32)
        )
        u_hm = cv2.remap(head_fit.head_mask_grid.astype(np.float32), grid_map_x, grid_map_y, cv2.INTER_NEAREST) > 0.5

        dx_c = ux - c[0]
        dz_c = uz - c[2]
        signed_dist = dx_c * s_n[0] + dz_c * s_n[2]

        # Only synthesize onto the truly grazing outer cheek/temple on the foreshortened side
        if abs(head_fit.yaw_rad) >= math.radians(5.0):
            fs_sign = 1.0 if head_fit.yaw_rad > 0.0 else -1.0
            on_foreshortened_side = (signed_dist * fs_sign) > (0.38 * head_fit.radii_3d[0])
        else:
            on_foreshortened_side = np.abs(signed_dist) > (0.52 * head_fit.radii_3d[0])

        mx = ux - 2.0 * signed_dist * s_n[0]
        my = uy - 2.0 * signed_dist * s_n[1]
        mz = uz - 2.0 * signed_dist * s_n[2]

        mz_pos = np.maximum(-mz, 0.20)
        m_col_g = (mx * focal / mz_pos) + cx
        m_row_g = (-my * focal / mz_pos) + cy

        in_grid = (
            (m_col_g >= 1.0)
            & (m_col_g <= gw - 2.0)
            & (m_row_g >= 1.0)
            & (m_row_g <= gh - 2.0)
        )

        m_col_c = np.clip(m_col_g, 0.0, gw - 1.0).astype(np.float32)
        m_row_c = np.clip(m_row_g, 0.0, gh - 1.0).astype(np.float32)
        m_in_fg = cv2.remap(fg_mask.astype(np.float32), m_col_c, m_row_c, cv2.INTER_NEAREST) > 0.5
        m_nz = cv2.remap(nz_unit, m_col_c, m_row_c, cv2.INTER_LINEAR)

        # Strict grazing gate: NEVER touch front-visible face pixels (unz >= 0.52)!
        synth_zone = (
            u_hm
            & on_foreshortened_side
            & in_grid
            & m_in_fg
            & (u_obl > 0.34)
            & (unz < 0.52)
            & (m_nz > unz + 0.12)
        )

        if int(synth_zone.sum()) >= 16:
            m_col_full = cv2.resize(m_col_c * (float(tw - 1) / max(gw - 1, 1)), (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            m_row_full = cv2.resize(m_row_c * (float(th - 1) / max(gh - 1, 1)), (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            mirrored_rgb = cv2.remap(
                rgb_full,
                m_col_full.astype(np.float32),
                m_row_full.astype(np.float32),
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

            # Skin-only & facial-landmark exclusion gate (prevents cloning eyes, irises, brows, sclera, or lips!)
            def _clean_skin_mask(im_rgb: np.ndarray) -> np.ndarray:
                ycrcb = cv2.cvtColor(im_rgb, cv2.COLOR_RGB2YCrCb)
                yl = ycrcb[:, :, 0].astype(np.float32)
                cr = ycrcb[:, :, 1].astype(np.float32)
                cb = ycrcb[:, :, 2].astype(np.float32)
                # Exclude dark eyes/brows (yl < 82), white sclera (yl > 175 & |cr-128| < 12), and saturated lips
                base_skin = (yl >= 82.0) & (cr >= 134.0) & (cr <= 168.0) & (cb >= 80.0) & (cb <= 132.0)
                not_sclera = ~((yl > 175.0) & (np.abs(cr - 128.0) < 12.0))
                # Also exclude high local gradient edges (eyelids, brows, lip contours)
                gx_l = cv2.Sobel(yl, cv2.CV_32F, 1, 0, ksize=3)
                gy_l = cv2.Sobel(yl, cv2.CV_32F, 0, 1, ksize=3)
                grad_l = np.sqrt(gx_l * gx_l + gy_l * gy_l)
                smooth_skin = base_skin & not_sclera & (grad_l < 42.0)
                # Erode by 5px so eye/lip borders are completely excluded from source & target!
                k_ex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                return cv2.erode(smooth_skin.astype(np.uint8), k_ex) > 0

            orig_skin = _clean_skin_mask(albedo_unwrapped)
            mirr_skin = _clean_skin_mask(mirrored_rgb)

            orig_lab = cv2.cvtColor(albedo_unwrapped, cv2.COLOR_RGB2LAB).astype(np.float32)
            mirr_lab = cv2.cvtColor(mirrored_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

            # LAB chrominance & luminance consistency gate (never paste contrasting features!)
            ab_dist = np.sqrt(
                (orig_lab[:, :, 1] - mirr_lab[:, :, 1]) ** 2
                + (orig_lab[:, :, 2] - mirr_lab[:, :, 2]) ** 2
            )
            l_dist = np.abs(orig_lab[:, :, 0] - mirr_lab[:, :, 0])
            color_ok = (ab_dist < 22.0) & (l_dist < 42.0)

            sig_illum = max(8.0, min(out_h, out_w) / 48.0)
            orig_low = cv2.GaussianBlur(orig_lab, (0, 0), sigmaX=sig_illum)
            mirr_low = cv2.GaussianBlur(mirr_lab, (0, 0), sigmaX=sig_illum)

            # Transfer ONLY illumination-matched fine/mid-band skin texture onto grazing cheek/temple
            matched_lab = orig_low + (mirr_lab - mirr_low)
            matched_lab[:, :, 0] = np.clip(matched_lab[:, :, 0], 0.0, 255.0)
            matched_lab[:, :, 1] = np.clip(matched_lab[:, :, 1], 0.0, 255.0)
            matched_lab[:, :, 2] = np.clip(matched_lab[:, :, 2], 0.0, 255.0)
            matched_rgb = cv2.cvtColor(matched_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

            w_synth_g = (
                synth_zone.astype(np.float32)
                * np.clip((u_obl - 0.34) / 0.36, 0.0, 1.0)
                * np.clip(u_fw * 1.10 + 0.15, 0.0, 1.0)
                * 0.72
            )
            w_synth_g = _blur_fast(w_synth_g, sigma=max(3.5, gh / 80.0))
            w_synth_full = cv2.resize(w_synth_g, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            gate_bin = (orig_skin & mirr_skin & color_ok).astype(np.uint8)
            dist_gate = cv2.distanceTransform(gate_bin, cv2.DIST_L2, 5)
            t_cos = np.clip(dist_gate / 16.0, 0.0, 1.0).astype(np.float32)
            valid_gate = (0.5 * (1.0 - np.cos(np.pi * t_cos))).astype(np.float32)
            valid_gate = cv2.GaussianBlur(valid_gate, (0, 0), sigmaX=5.5)
            w_final = (w_synth_full * valid_gate)[:, :, None]

            albedo_f = albedo_unwrapped.astype(np.float32)
            albedo_unwrapped = np.clip(
                albedo_f * (1.0 - w_final) + matched_rgb * w_final,
                0.0,
                255.0,
            ).astype(np.uint8)
            stats["symmetry_px_synthesized"] = int(np.sum(w_final > 0.10))

    # 4. Crisp unsharp micro-detail restoration strictly on remaining stretched oblique texels
    # (Restores local contrast lost to anisotropic oblique upsampling without touching front view!)
    u_obl_full = cv2.resize(
        cv2.remap(oblique_g, src_u_grid * float(gw - 1), np.broadcast_to(np.arange(gh, dtype=np.float32)[:, None], (gh, out_w)), cv2.INTER_LINEAR),
        (out_w, out_h),
        interpolation=cv2.INTER_LINEAR,
    )
    if float(u_obl_full.max()) > 0.25:
        blur_fine = cv2.GaussianBlur(albedo_unwrapped.astype(np.float32), (0, 0), sigmaX=1.2)
        detail = albedo_unwrapped.astype(np.float32) - blur_fine
        w_sharp = np.clip((u_obl_full - 0.25) / 0.45, 0.0, 1.0)[:, :, None] * 0.45
        albedo_unwrapped = np.clip(
            albedo_unwrapped.astype(np.float32) + w_sharp * detail,
            0.0,
            255.0,
        ).astype(np.uint8)

    stats["applied"] = True
    return u_new, v_new, albedo_unwrapped, stats


def _synthesize_360_back_texture(
    rgb_full: np.ndarray,
    fg_mask_grid: np.ndarray,
    bnd_mask_grid: np.ndarray,
    *,
    head_fit: Head3DMMFit | None = None,
    face_weight_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize a coherent, background-free, non-Janus 360° back-shell albedo texture.

    Erodes ``fg_mask`` inward by 6-8 px before sampling ANY rim/hair/garment seeds so
    anti-aliased background wall pixels NEVER bleed onto the 90° rim or 180° back shell.
    """
    import cv2

    gh, gw = fg_mask_grid.shape
    th, tw = rgb_full.shape[:2]
    max_work = 576
    sc = min(1.0, max_work / float(max(th, tw)))
    bw = max(64, int(round(tw * sc)))
    bh = max(64, int(round(th * sc)))

    rgb_s = cv2.resize(rgb_full, (bw, bh), interpolation=cv2.INTER_AREA).astype(np.float32)
    fg_s = cv2.resize(fg_mask_grid.astype(np.float32), (bw, bh), interpolation=cv2.INTER_NEAREST) >= 0.5

    # Estimate background wall color outside dilated foreground to reject background fringe pixels!
    k_bg_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bg_only = ~(cv2.dilate(fg_s.astype(np.uint8), k_bg_dil) > 0)
    bg_med = np.median(rgb_s[bg_only], axis=0) if np.any(bg_only) else np.array([-999.0, -999.0, -999.0], dtype=np.float32)
    dist_from_bg = np.linalg.norm(rgb_s - bg_med[None, None, :], axis=2)

    # Erode foreground inward by ~6-8px so sampled colors are 100% pure subject interior (ZERO wall halo!)
    er_r = max(5, int(round(min(bh, bw) / 72.0)))
    k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    safe_fg = cv2.erode(fg_s.astype(np.uint8), k_safe) > 0
    if int(safe_fg.sum()) < 64:
        safe_fg = fg_s

    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    safe_core = cv2.erode(safe_fg.astype(np.uint8), k_inner) > 0
    interior_ring = safe_fg & (~safe_core)
    if int(interior_ring.sum()) < 32:
        interior_ring = safe_fg

    if head_fit is not None and head_fit.confidence >= 0.25:
        rows_b = np.mgrid[0:bh, 0:bw][0]
        y_top_b = int(round(head_fit.head_y_top * (bh / max(gh, 1))))
        y_cy_b = int(round(head_fit.head_cy_px * (bh / max(gh, 1))))
        ry_b = max(12.0, head_fit.head_ry_px * (bh / max(gh, 1)))
        y_neck_est = min(bh - 1, int(round(y_cy_b + 0.92 * ry_b)))

        # Locate exact anatomical nape/neck (narrowest foreground row between lower cheek & shoulders!)
        search_y0 = max(y_top_b + 10, int(round(y_cy_b + 0.55 * ry_b)))
        search_y1 = min(bh - 1, int(round(y_cy_b + 1.35 * ry_b)))
        y_nape_b = y_neck_est
        if search_y1 > search_y0 + 4:
            row_widths = fg_s[search_y0 : search_y1 + 1].sum(axis=1)
            valid_rows = np.flatnonzero(row_widths >= 8)
            if valid_rows.size > 0:
                min_idx = int(valid_rows[int(np.argmin(row_widths[valid_rows]))])
                y_nape_b = search_y0 + min_idx

        head_s = fg_s & (rows_b >= max(0, y_top_b)) & (rows_b <= y_nape_b)
        torso_s = fg_s & (~head_s)
        head_h_b = max(16, y_nape_b - y_top_b)

        ycrcb = cv2.cvtColor(rgb_s.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
        y_l = ycrcb[:, :, 0].astype(np.float32)
        cr = ycrcb[:, :, 1].astype(np.float32)
        cb = ycrcb[:, :, 2].astype(np.float32)
        is_skin = (y_l >= 40.0) & (cr >= 132.0) & (cr <= 182.0) & (cb >= 75.0) & (cb <= 136.0)
        # Explicitly exclude white eye sclera & specular highlights (high luminance, neutral chroma)
        is_sclera = (y_l > 150.0) & (np.abs(cr - 128.0) < 20.0) & (np.abs(cb - 128.0) < 20.0)
        not_wall = dist_from_bg > 24.0

        # Resize face_weight_grid so facial landmarks (eyes, brows, lips) are 100% excluded from hair seeds!
        if face_weight_grid is not None:
            face_w_b = cv2.resize(face_weight_grid.astype(np.float32), (bw, bh), interpolation=cv2.INTER_LINEAR)
            outside_face = face_w_b < 0.25
        else:
            outside_face = np.ones((bh, bw), dtype=bool)

        # 1. Rear Head: sample strictly TOP HAIR CROWN (top 22% of head, strictly outside face & sclera!)
        top_crown_band = safe_fg & head_s & (rows_b <= y_top_b + int(0.22 * head_h_b))
        crown_candidates = top_crown_band & (~is_skin) & (~is_sclera) & not_wall
        if int(crown_candidates.sum()) < 24:
            # Expand slightly into upper-back lateral hairline strictly outside face ellipse
            crown_candidates = (
                safe_fg
                & head_s
                & outside_face
                & (rows_b <= y_top_b + int(0.42 * head_h_b))
                & (~is_skin)
                & (~is_sclera)
                & not_wall
            )
        if int(crown_candidates.sum()) < 16:
            crown_candidates = top_crown_band & (~is_sclera) & not_wall
        if int(crown_candidates.sum()) < 8:
            crown_candidates = top_crown_band

        # Dominant crown hair color cluster filter: reject ANY outlier pixel (eyes/sclera/wall) > 40 RGB L2 away!
        crown_hair_med = (
            np.median(rgb_s[crown_candidates], axis=0).astype(np.float32)
            if np.any(crown_candidates)
            else np.array([48.0, 36.0, 28.0], dtype=np.float32)
        )
        hair_color_dev = np.linalg.norm(rgb_s - crown_hair_med[None, None, :], axis=2)
        hair_seeds = (
            safe_fg
            & head_s
            & outside_face
            & (~is_skin)
            & (~is_sclera)
            & not_wall
            & (hair_color_dev <= 40.0)
        )
        if int(hair_seeds.sum()) < 24:
            hair_seeds = crown_candidates & (hair_color_dev <= 55.0)
        if int(hair_seeds.sum()) < 12:
            hair_seeds = crown_candidates

        # Fill ENTIRE rear cranium cleanly with natural hair tone + vertical directional hair strands
        head_back = solve_harmonic_field(rgb_s, hair_seeds, head_s, max_work=128)
        head_back = 0.55 * head_back + 0.45 * crown_hair_med[None, None, :]

        # Subtle occipital spherical shading (slightly darker at nape, soft crown highlight) + hair strands
        rel_y_head = np.clip((rows_b.astype(np.float32) - float(y_top_b)) / float(head_h_b), 0.0, 1.0)
        occip_shade = (1.06 - 0.16 * rel_y_head)[:, :, None]
        rng = np.random.default_rng(2026)
        noise = rng.normal(0.0, 1.0, size=(max(16, bh // 2), bw)).astype(np.float32)
        strands = cv2.GaussianBlur(noise, (3, 17), sigmaX=0.65, sigmaY=4.8)
        strands = cv2.resize(strands, (bw, bh), interpolation=cv2.INTER_LINEAR)
        non_skin_ratio = float((hair_seeds & (~is_skin)).sum()) / max(float(hair_seeds.sum()), 1.0)
        head_back = np.clip(
            head_back * occip_shade + (5.2 * min(1.0, non_skin_ratio * 1.4)) * strands[:, :, None],
            0.0,
            255.0,
        )

        # 2. Rear Torso / Full Body: preserve vertical garment & limb bands (shirt, shorts, legs!)
        if np.any(torso_s):
            safe_torso = safe_fg & torso_s
            torso_ys = np.flatnonzero(np.any(torso_s, axis=1))
            y_torso_bot = int(torso_ys[-1]) if torso_ys.size else (bh - 1)
            torso_h_b = max(16, y_torso_bot - y_nape_b)
            # In the upper torso (top 54% below nape), exclude front-visible skin (arms/hands/cleavage)
            # so hands held in front of a shirt never paint peach skin across the back of the garment!
            # Below the waist (bottom 46%), allow skin so bare legs/feet stay natural on the rear!
            y_waist_b = y_nape_b + int(0.54 * torso_h_b)
            upper_garment_seeds = safe_torso & (rows_b >= y_nape_b + max(4, bh // 48)) & (rows_b <= y_waist_b) & (~is_skin) & not_wall
            lower_body_seeds = safe_torso & (rows_b > y_waist_b) & not_wall
            if int(upper_garment_seeds.sum()) >= 32:
                torso_seeds = upper_garment_seeds | lower_body_seeds
            else:
                torso_seeds = safe_torso & (rows_b >= y_nape_b + max(4, bh // 48)) & not_wall
            if int(torso_seeds.sum()) < 48:
                torso_seeds = safe_torso & not_wall
            if int(torso_seeds.sum()) < 24:
                torso_seeds = torso_s

            # Compute per-row clean interior median color (smoothed vertically) so full-body
            # photos preserve shirt -> shorts -> legs bands instead of washing into one gray tone!
            torso_global_med = np.median(rgb_s[torso_seeds], axis=0).astype(np.float32)
            row_band_rgb = np.broadcast_to(torso_global_med[None, None, :], (bh, bw, 3)).copy()
            row_valid = np.zeros(bh, dtype=bool)
            row_cols = np.zeros((bh, 3), dtype=np.float32)
            for r_i in range(max(0, y_nape_b), bh):
                r_mask = torso_seeds[r_i]
                if int(r_mask.sum()) >= 6:
                    row_cols[r_i] = np.median(rgb_s[r_i, r_mask], axis=0)
                    row_valid[r_i] = True
            valid_rs = np.flatnonzero(row_valid)
            if valid_rs.size >= 2:
                all_rs = np.arange(bh, dtype=np.float32)
                for ch in range(3):
                    interp_c = np.interp(all_rs, valid_rs.astype(np.float32), row_cols[valid_rs, ch])
                    # Smooth vertically to remove horizontal scanline banding while keeping garment edges
                    interp_s = cv2.GaussianBlur(interp_c.astype(np.float32)[:, None], (1, 15), 0.0, sigmaY=3.2)[:, 0]
                    row_band_rgb[:, :, ch] = interp_s[:, None]

            # Reject extreme per-row outlier colors (e.g. bright turquoise phone screen / logo on chest!)
            row_dev = np.linalg.norm(rgb_s - row_band_rgb, axis=2)
            clean_torso_seeds = torso_seeds & (row_dev < 44.0)
            if int(clean_torso_seeds.sum()) < 32:
                clean_torso_seeds = torso_seeds

            torso_back = solve_harmonic_field(rgb_s, clean_torso_seeds, torso_s, max_work=128)
            torso_back = 0.68 * torso_back + 0.32 * row_band_rgb
            grain = cv2.GaussianBlur(rng.normal(0.0, 2.0, size=(bh, bw)).astype(np.float32), (3, 3), 0.8)
            torso_back = np.clip(torso_back + grain[:, :, None], 0.0, 255.0)

            # Crisp collar/nape transition (tight 2.5px feather right at y_nape_b -> zero hair bleed onto garment!)
            head_alpha = cv2.GaussianBlur(head_s.astype(np.float32), (0, 0), sigmaX=2.2)[:, :, None]
            back_rgb = head_back * head_alpha + torso_back * (1.0 - head_alpha)
        else:
            back_rgb = head_back
    else:
        # General 3D Object / Sculpture: sample strictly clean interior ring (ZERO wall halo!)
        clean_ring = interior_ring & (dist_from_bg > 18.0)
        if int(clean_ring.sum()) < 32:
            clean_ring = interior_ring
        harm = solve_harmonic_field(rgb_s, clean_ring, fg_s, max_work=128)

        ys_f, xs_f = np.nonzero(safe_fg)
        if xs_f.size > 16:
            x0, x1 = int(xs_f.min()), int(xs_f.max())
            flipped = rgb_s.copy()
            flipped[:, x0 : x1 + 1] = rgb_s[:, x0 : x1 + 1][:, ::-1]
            flipped_soft = cv2.GaussianBlur(flipped, (0, 0), sigmaX=max(4.0, min(bh, bw) / 64.0))
            dist_in = cv2.distanceTransform(safe_fg.astype(np.uint8), cv2.DIST_L2, 5)
            w_int = np.clip((dist_in - 2.0) / max(10.0, min(bh, bw) / 28.0), 0.0, 0.38)[:, :, None]
            back_rgb = harm * (1.0 - w_int) + flipped_soft * w_int
        else:
            back_rgb = harm

    out_s = np.clip(back_rgb, 0.0, 255.0).astype(np.uint8)

    # Propagate clean interior back colors outward across the eroded rim & outside fg_s
    # so 90° silhouette UVs NEVER sample blue-gray background pixels!
    out_dil = out_s.copy()
    if np.any(~safe_fg) and np.any(safe_fg):
        _, labels = cv2.distanceTransformWithLabels(
            (~safe_fg).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        fy_s, fx_s = np.nonzero(safe_fg)
        fg_cols = out_s[fy_s, fx_s]
        if int(labels.max()) == len(fg_cols):
            nearest = fg_cols[np.clip(labels - 1, 0, len(fg_cols) - 1)]
            out_dil[~safe_fg] = nearest[~safe_fg]

    # Return compact 576px back texture directly (crisp rear texture & 2.5x faster GLB PNG packing!)
    return out_dil


def _solve_dirichlet_back_poisson(fg_mask: np.ndarray) -> np.ndarray:
    """Solve Screened Poisson with Dirichlet h=0 on ALL open boundaries including frame borders.

    Ensures the 360° back dome vanishes C-infinity smoothly at both the silhouette contour
    and any bottom torso hem without producing a horizontal pinch crease.
    """
    gpu = solve_screened_poisson_gpu(fg_mask, max_work=144, screen_ratio=0.16, neumann_borders=False)
    if gpu is not None:
        return gpu

    # CPU fallback with Dirichlet h=0 on all 4 frame borders
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    h, w = fg_mask.shape
    scale = min(1.0, 128.0 / float(max(h, w)))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    m_small = (
        cv2.resize(fg_mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_LINEAR) >= 0.5
        if (sh, sw) != (h, w)
        else fg_mask.astype(bool)
    )
    ys, xs = np.nonzero(m_small)
    n = len(ys)
    if n < 16:
        return np.zeros((h, w), dtype=np.float32)

    idx_map = np.full((sh, sw), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)
    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    # Fixed diag=4.0 everywhere => Dirichlet h=0 on both mask & image frame borders!
    diag = np.full(n, 4.0, dtype=np.float64)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        inb = (ny >= 0) & (ny < sh) & (nx >= 0) & (nx < sw)
        vids = np.flatnonzero(inb)
        nbr = idx_map[ny[vids], nx[vids]]
        ins = nbr >= 0
        if np.any(ins):
            u, v = vids[ins], nbr[ins]
            rows_i.append(u)
            cols_j.append(v)
            vals.append(np.full(len(u), -1.0, dtype=np.float64))

    screen_len = max(8.0, 0.16 * float(min(sh, sw)))
    lam2 = 1.0 / (screen_len * screen_len)
    rows_i.append(np.arange(n, dtype=np.int32))
    cols_j.append(np.arange(n, dtype=np.int32))
    vals.append(diag + lam2)
    mat = coo_matrix((np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_j))), shape=(n, n)).tocsc()
    sol = np.clip(spsolve(mat, np.full(n, lam2, dtype=np.float64)), 0.0, 1.0)
    h_small = np.zeros((sh, sw), dtype=np.float32)
    h_small[ys, xs] = sol.astype(np.float32)
    if (sh, sw) != (h, w):
        return np.clip(cv2.resize(h_small, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)
    return h_small


def build_closed_360_back_shell(
    fg_verts: np.ndarray,
    fg_faces: np.ndarray,
    fg_uvs: np.ndarray,
    fg_used: np.ndarray,
    fg_mask_grid: np.ndarray,
    h_poisson_grid: np.ndarray,
    rgb_front_full: np.ndarray,
    *,
    focal: float,
    depth_scale: float,
    head_fit: Head3DMMFit | None = None,
    face_weight_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a watertight, manifold, smooth C1 360° back shell matching ``fg_verts``
    along its entire open silhouette boundary.

    Uses a Dirichlet-everywhere Screened Poisson dome + bounded-slope profile + GPU Taubin
    interior smoothing + arc-length UV equalization so the 90° join has zero backface flips,
    zero spikes, zero lower-back creases, and low oblique UV stretch.
    """
    import cv2

    gh, gw = fg_mask_grid.shape
    n_fg = len(fg_verts)

    # 1. Strip any degenerate 3-boundary-vertex ear triangles so front+back is strictly manifold
    faces_cur = fg_faces.astype(np.int32, copy=True)
    for _ in range(4):
        if len(faces_cur) == 0:
            break
        e = np.concatenate([faces_cur[:, [0, 1]], faces_cur[:, [1, 2]], faces_cur[:, [2, 0]]], axis=0)
        es = np.sort(e, axis=1)
        keys = es[:, 0].astype(np.int64) * n_fg + es[:, 1].astype(np.int64)
        uk, cnt = np.unique(keys, return_counts=True)
        bk = uk[cnt == 1]
        is_bnd = np.zeros(n_fg, dtype=bool)
        if bk.size > 0:
            is_bnd[(bk // n_fg).astype(np.int32)] = True
            is_bnd[(bk % n_fg).astype(np.int32)] = True
        all_bnd_tri = np.all(is_bnd[faces_cur], axis=1)
        if not np.any(all_bnd_tri):
            break
        faces_cur = faces_cur[~all_bnd_tri]

    # Recompute exact open boundary vertices of faces_cur
    e = np.concatenate([faces_cur[:, [0, 1]], faces_cur[:, [1, 2]], faces_cur[:, [2, 0]]], axis=0)
    es = np.sort(e, axis=1)
    keys = es[:, 0].astype(np.int64) * n_fg + es[:, 1].astype(np.int64)
    uk, cnt = np.unique(keys, return_counts=True)
    bk = uk[cnt == 1]
    is_open_bnd = np.zeros(n_fg, dtype=bool)
    if bk.size > 0:
        is_open_bnd[(bk // n_fg).astype(np.int32)] = True
        is_open_bnd[(bk % n_fg).astype(np.int32)] = True

    # 2. Build cut-aware effective mask from active faces so internal cliff cuts & separate
    #    components NEVER bleed Z-depth or dome thickness across discontinuities!
    used_rows = (fg_used // gw).astype(np.int32)
    used_cols = (fg_used % gw).astype(np.int32)

    active_v_mask = np.zeros(n_fg, dtype=bool)
    if len(faces_cur) > 0:
        active_v_mask[faces_cur.reshape(-1)] = True

    eff_fg_grid = np.zeros((gh, gw), dtype=bool)
    eff_fg_grid[used_rows[active_v_mask], used_cols[active_v_mask]] = True

    z_front_grid = np.zeros((gh, gw), dtype=np.float32)
    z_front_grid[used_rows, used_cols] = fg_verts[:, 2]
    bnd_grid = np.zeros((gh, gw), dtype=bool)
    bnd_grid[used_rows[is_open_bnd], used_cols[is_open_bnd]] = True

    # Interior-only mask (carves out ALL open boundary edges, including internal cliff cuts!)
    interior_grid = eff_fg_grid & (~bnd_grid)

    z_mid_grid = solve_harmonic_field(z_front_grid, bnd_grid, eff_fg_grid, max_work=128)
    # Smooth z_mid strictly inside interior_grid without crossing open boundaries
    w_int = interior_grid.astype(np.float32)
    z_mid_smooth = _blur_fast(z_mid_grid * w_int, sigma=max(2.0, min(gh, gw) / 130.0)) / np.maximum(
        _blur_fast(w_int, sigma=max(2.0, min(gh, gw) / 130.0)), 1e-5
    )
    z_mid_grid = np.where(interior_grid, z_mid_smooth, z_front_grid).astype(np.float32)

    # 3. Compute C-infinity Dirichlet-everywhere back dome strictly inside interior_grid
    #    (vanishes smoothly on silhouette, bottom hem, AND any internal cliff cut!)
    h_back = _solve_dirichlet_back_poisson(interior_grid)
    fg_vals = h_back[interior_grid]
    h_peak = float(np.percentile(fg_vals, 88.0)) if fg_vals.size >= 16 else 0.5
    u_h = np.clip(h_back / max(h_peak, 0.08), 0.0, 1.0)

    # Bounded-slope C1 quadratic dome: dome(0)=0, dome'(0)=1.85 (no razor cliff!), dome(1)=1.0
    dome = (u_h * (1.85 - 0.85 * u_h)).astype(np.float32)

    x_span = float(fg_verts[:, 0].max() - fg_verts[:, 0].min()) if n_fg else 0.5
    z_front_span = float(fg_verts[:, 2].max() - fg_verts[:, 2].min()) if n_fg else 0.15
    if head_fit is not None:
        base_amp = float(np.clip(0.86 * float(head_fit.radii_3d[0]), 0.08, 0.22 * float(depth_scale)))
        head_w_s = _blur_fast(head_fit.head_mask_grid.astype(np.float32), sigma=max(4.0, gh / 64.0))
        amp_map = base_amp * (0.76 + 0.24 * head_w_s)
    else:
        base_amp = float(np.clip(max(0.20 * x_span, 0.62 * z_front_span), 0.065, 0.22 * float(depth_scale)))
        amp_map = np.full((gh, gw), base_amp, dtype=np.float32)

    # Cap local back thickness proportional to local anatomical half-width (distance to open boundary)
    # so narrow wrists, ankles, and chair rails stay sleek instead of ballooning or folding!
    dist_px = cv2.distanceTransform(interior_grid.astype(np.uint8), cv2.DIST_L2, 5)
    z_med_pos = float(np.median(np.maximum(-fg_verts[:, 2], 0.3))) if n_fg else 1.2
    local_hw_world = (dist_px * z_med_pos) / max(focal, 1.0)
    local_cap = np.clip(local_hw_world * 1.15, 0.008, base_amp * 1.35)
    raw_thick = np.minimum(dome * amp_map, local_cap)

    back_thickness = _blur_fast(raw_thick * w_int, sigma=max(2.0, min(gh, gw) / 140.0))
    back_thickness[~interior_grid] = 0.0

    # Smooth monotonic separation behind both z_mid and z_front (zero discontinuous 1px step!)
    z_base_back = np.minimum(z_mid_grid, z_front_grid)
    z_back_grid = np.where(
        interior_grid,
        z_base_back - back_thickness - 0.002 * u_h,
        z_front_grid,
    ).astype(np.float32)

    # 4. Construct back_verts (exact boundary match) + smooth interior with GPU Taubin (zero spikes/flips!)
    back_verts = fg_verts.astype(np.float32, copy=True)
    interior_v = ~is_open_bnd
    back_verts[interior_v, 2] = z_back_grid[used_rows[interior_v], used_cols[interior_v]]

    # Reversed triangle winding so all back-shell normals point OUTWARD (-Z)!
    back_faces = faces_cur[:, [0, 2, 1]].astype(np.int32)

    # Smooth interior of back shell with boundary strictly locked -> eliminates horns & inverted rim faces!
    smoothed_back = taubin_smooth_gpu(
        back_verts,
        back_faces,
        iterations=6,
        lamb=0.45,
        mu=-0.38,
        lock_mask=is_open_bnd,
    )
    if smoothed_back is not None:
        back_verts = smoothed_back
    else:
        # CPU Laplacian fallback strictly on interior Z
        e_b = np.concatenate([back_faces[:, [0, 1]], back_faces[:, [1, 2]], back_faces[:, [2, 0]]], axis=0)
        s_b = np.concatenate([e_b[:, 0], e_b[:, 1]])
        d_b = np.concatenate([e_b[:, 1], e_b[:, 0]])
        cnt_b = np.maximum(np.bincount(s_b, minlength=n_fg).astype(np.float32), 1.0)
        for _ in range(5):
            acc_z = np.zeros(n_fg, dtype=np.float32)
            np.add.at(acc_z, s_b, back_verts[d_b, 2])
            avg_z = acc_z / cnt_b
            back_verts[interior_v, 2] += 0.42 * (avg_z[interior_v] - back_verts[interior_v, 2])

    # Keep interior strictly behind front shell, then run 2 gentle relaxation passes to remove concave neck folds
    back_verts[interior_v, 2] = np.minimum(back_verts[interior_v, 2], fg_verts[interior_v, 2] - 0.0015)
    post_smooth = taubin_smooth_gpu(
        back_verts,
        back_faces,
        iterations=3,
        lamb=0.40,
        mu=-0.34,
        lock_mask=is_open_bnd,
    )
    if post_smooth is not None:
        back_verts = post_smooth
        back_verts[interior_v, 2] = np.minimum(back_verts[interior_v, 2], fg_verts[interior_v, 2] - 0.0008)
    # Write smoothed back Z back into grid for background push-behind check & arc-length UVs
    z_back_grid[used_rows, used_cols] = back_verts[:, 2]

    # 5. Synthesize clean background-free back texture + monotone arc-length back UV equalization
    back_albedo_raw = _synthesize_360_back_texture(
        rgb_front_full,
        fg_mask_grid,
        bnd_grid,
        head_fit=head_fit,
        face_weight_grid=face_weight_grid,
    )

    # Equalize horizontal 3D arc-length UVs on the back shell so back oblique UV stretch stays < 1.6!
    x_b_grid = np.zeros((gh, gw), dtype=np.float32)
    y_b_grid = np.zeros((gh, gw), dtype=np.float32)
    x_b_grid[used_rows, used_cols] = back_verts[:, 0]
    y_b_grid[used_rows, used_cols] = back_verts[:, 1]
    pts_b = np.stack([x_b_grid, y_b_grid, z_back_grid], axis=-1)
    dp_b = pts_b[:, 1:, :] - pts_b[:, :-1, :]
    ds_b = np.linalg.norm(dp_b, axis=-1)
    fg_pair = fg_mask_grid[:, 1:] & fg_mask_grid[:, :-1]
    med_b = float(np.median(ds_b[fg_pair])) if np.any(fg_pair) else 1.0
    step_b = np.where(fg_pair, np.clip(ds_b / max(med_b, 1e-6), 0.55, 3.6), 1.0).astype(np.float32)
    eff_b = _blur_fast(1.0 + 0.72 * (step_b - 1.0), sigma=max(1.5, gh / 140.0))
    eff_b = np.maximum(eff_b, 0.25)
    cum_b = np.zeros((gh, gw), dtype=np.float32)
    cum_b[:, 1:] = np.cumsum(eff_b, axis=1)
    u_arc_b = cum_b / np.maximum(cum_b[:, -1:], 1e-5)

    back_uvs = np.stack(
        [
            u_arc_b[used_rows, used_cols],
            1.0 - (used_rows.astype(np.float32) / max(gh - 1, 1)),
        ],
        axis=-1,
    ).astype(np.float32)

    # Warp back_albedo_raw cleanly to match u_arc_b
    bh_t, bw_t = back_albedo_raw.shape[:2]
    u_dst_b = np.linspace(0.0, 1.0, bw_t, dtype=np.float32)
    orig_u_b = np.linspace(0.0, 1.0, gw, dtype=np.float32)
    src_u_b = np.empty((gh, bw_t), dtype=np.float32)
    for r in range(gh):
        src_u_b[r] = np.interp(u_dst_b, u_arc_b[r], orig_u_b)
    mx_b = cv2.resize(src_u_b, (bw_t, bh_t), interpolation=cv2.INTER_LINEAR) * float(bw_t - 1)
    my_b = np.broadcast_to(np.linspace(0.0, float(bh_t - 1), bh_t, dtype=np.float32)[:, None], (bh_t, bw_t)).copy()
    back_albedo_rgb = cv2.remap(
        back_albedo_raw,
        mx_b.astype(np.float32),
        my_b.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return (
        faces_cur,
        back_verts,
        back_faces,
        back_uvs,
        back_albedo_rgb,
        z_back_grid,
        is_open_bnd,
    )
