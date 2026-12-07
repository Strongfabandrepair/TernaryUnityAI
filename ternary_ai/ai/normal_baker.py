"""Metric-calibrated tangent-space PBR normal, ambient occlusion, and roughness baking.

Replaces over-smoothed disparity-pixel gradients with perspective-calibrated
``dZ/dX`` and ``dZ/dY`` surface derivatives scaled by ``depth_scale``,
``fov_deg``, and image resolution, using mask-aware one-sided boundary
stencils so sharp foreground silhouettes never bleed halo artifacts into
normal maps.
"""

from __future__ import annotations

import math

import numpy as np

from ternary_ai.ai.depth_gpu import normalize_depth
from ternary_ai.ai.depth_onnx import _resize_depth
from ternary_ai.ai.gpu_geometry import bilateral_depth_gpu, gaussian_blur_gpu


def _blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    if sigma >= 1.8 and arr.size >= 65536:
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


def _bilateral_2d(depth: np.ndarray, sigma_color: float, sigma_space: float) -> np.ndarray:
    d = depth.astype(np.float32, copy=False)
    if max(d.shape) >= 256 and sigma_space >= 3.0:
        gpu = bilateral_depth_gpu(d, sigma_color=sigma_color, sigma_space=sigma_space)
        if gpu is not None:
            return gpu
    try:
        import cv2

        d_diam = max(3, int(round(sigma_space * 2.0)) | 1)
        d_diam = min(d_diam, 15)
        return cv2.bilateralFilter(d, d=d_diam, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    except ImportError:
        return _blur_2d(d, max(0.8, sigma_space * 0.45))


def compute_focal_length_px(width: int, height: int, fov_deg: float = 55.0) -> float:
    """Compute pinhole focal length in pixels for a given image size and horizontal FOV."""
    fov_clamped = float(min(120.0, max(15.0, fov_deg)))
    return float((max(width, height) * 0.5) / math.tan(math.radians(fov_clamped) * 0.5))


def _disparity_to_metric_z(depth_norm: np.ndarray, depth_scale: float) -> np.ndarray:
    """Map [0, 1] disparity (1=near, 0=far) to camera-space Z matching MeshBuilder."""
    d = np.clip(depth_norm.astype(np.float32), 0.0, 1.0)
    z_near = 1.0
    z_far = z_near + max(0.25, 1.55 * float(depth_scale))
    inv_near = 1.0 / z_near
    inv_far = 1.0 / z_far
    disp = inv_far + d * (inv_near - inv_far)
    return (1.0 / np.maximum(disp, 1e-4)).astype(np.float32)


def disparity_to_z(depth_norm: np.ndarray, depth_scale: float = 1.0) -> np.ndarray:
    """Public alias mapping normalized inverse-depth disparity [0, 1] to camera Z."""
    return _disparity_to_metric_z(depth_norm, depth_scale)


def _masked_gradients(
    scalar: np.ndarray,
    fg_mask: np.ndarray | None = None,
    cliff_thresh: float = 0.075,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute central/one-sided spatial gradients ``(dy, dx, cross_cliff)`` without bleeding across cliffs."""
    h, w = scalar.shape
    s = scalar.astype(np.float32, copy=False)
    pad = np.pad(s, 1, mode="edge")

    left = pad[1:-1, :-2]
    right = pad[1:-1, 2:]
    up = pad[:-2, 1:-1]
    down = pad[2:, 1:-1]

    dl = s - left
    dr = right - s
    du = s - up
    dd = down - s

    valid_l = np.abs(dl) < cliff_thresh
    valid_r = np.abs(dr) < cliff_thresh
    valid_u = np.abs(du) < cliff_thresh
    valid_d = np.abs(dd) < cliff_thresh

    if fg_mask is not None:
        m = np.asarray(fg_mask, dtype=bool)
        mp = np.pad(m, 1, mode="edge")
        same_l = mp[1:-1, :-2] == m
        same_r = mp[1:-1, 2:] == m
        same_u = mp[:-2, 1:-1] == m
        same_d = mp[2:, 1:-1] == m
        valid_l = valid_l & same_l
        valid_r = valid_r & same_r
        valid_u = valid_u & same_u
        valid_d = valid_d & same_d
    else:
        same_l = same_r = same_u = same_d = None  # type: ignore[assignment]

    # Prefer central difference when both sides lie on the same coherent surface;
    # fall back to one-sided stencil at rims instead of flat-zeroing adjacent contours!
    dx = np.where(
        valid_l & valid_r,
        0.5 * (dl + dr),
        np.where(valid_l, dl, np.where(valid_r, dr, 0.0)),
    ).astype(np.float32)
    dy = np.where(
        valid_u & valid_d,
        0.5 * (du + dd),
        np.where(valid_u, du, np.where(valid_d, dd, 0.0)),
    ).astype(np.float32)

    cross_x = (~valid_l) | (~valid_r)
    cross_y = (~valid_u) | (~valid_d)
    if fg_mask is not None and same_l is not None:
        cross_x = cross_x | (~same_l) | (~same_r)
        cross_y = cross_y | (~same_u) | (~same_d)
    cross_cliff = (cross_x | cross_y).astype(np.float32)
    return dy, dx, cross_cliff


def bake_pbr_normal_ao_roughness(
    rgb: np.ndarray,
    depth: np.ndarray,
    *,
    depth_scale: float = 1.0,
    fov_deg: float = 55.0,
    fg_mask: np.ndarray | None = None,
    normal_strength: float = 6.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize metric-scaled tangent-space normal, AO, and roughness PBR maps.

    Returns ``(normal_rgb_u8, ao_u8, roughness_u8)`` matching ``rgb`` shape ``(H, W, 3|1)``.
    """
    depth_f = normalize_depth(depth)
    h, w = depth_f.shape

    fg_bool: np.ndarray | None = None
    if fg_mask is not None:
        fm = np.asarray(fg_mask, dtype=np.float32)
        if fm.ndim == 3:
            fm = fm[:, :, 0]
        if fm.shape != (h, w):
            fm = _resize_depth(fm, w, h)
        fg_bool = fm >= 0.45

    # Edge-preserving denoise without wiping out facial folds or creases
    min_dim = min(h, w)
    d_clean = _bilateral_2d(
        depth_f,
        sigma_color=0.025,
        sigma_space=max(1.8, float(min_dim) / 260.0),
    )
    # Multi-scale macro + mid-band geometric relief enhancement (purely from depth)
    d_base = _bilateral_2d(
        d_clean,
        sigma_color=0.065,
        sigma_space=max(6.0, float(min_dim) / 48.0),
    )
    mid_relief = np.clip(d_clean - d_base, -0.055, 0.055)
    # Inject calibrated mid-band geometric detail; avoid magnifying ViT sensor noise
    d_height = np.clip(d_clean + 0.55 * mid_relief, 0.0, 1.0).astype(np.float32)
    if max(h, w) >= 160:
        d_height = _blur_2d(d_height, sigma=0.6)

    # Convert to metric Z (+Z into scene) for true dZ/dX, dZ/dY slopes
    ds_clamped = float(np.clip(depth_scale, 0.15, 4.0))
    fov_clamped = float(np.clip(fov_deg, 15.0, 120.0))
    focal_px = (max(h, w) * 0.5) / math.tan(math.radians(fov_clamped) * 0.5)

    # Note: z_metric decreases as depth_norm -> 1 (closer to camera); outward +Z surface height
    # grows with (-z_metric). Using z_mid-normalized world-X step yields resolution invariance.
    z_metric = _disparity_to_metric_z(d_height, ds_clamped)
    px_step_world = z_metric / max(focal_px, 1e-3)

    dz_dy, dz_dx, cross_cliff = _masked_gradients(
        z_metric,
        fg_mask=fg_bool,
        cliff_thresh=max(0.08, 0.14 * ds_clamped),
    )

    # Surface height H = -z_metric => dH/dx = -dz_dx / px_step_world, dH/dy = -dz_dy / px_step_world
    # Image +Y points downward, GL/tangent-space +Y points upward => ny = +dH/dy_up = -dH/dy_img = +dz_dy/px
    # Tangent normal (-dH/dX, -dH/dY_up, 1) => (+dz_dx/px, +dz_dy/px? check sign carefully!)
    # Verify convention matching depth_colormap (+d near):
    # Right side closer (d increases with +x => z_metric decreases => dz_dx < 0) -> surface tilts left (+nx < 0)!
    # So nx ~ dz_dx / px_step_world? Wait: if left pixel is low (far, high Z) and right pixel is high (near, low Z),
    # surface rises as +x increases, so normal leans LEFT (-X): nx < 0! Since dz_dx < 0 there, sign is +dz_dx!
    # Check Y: top pixel near (low Z) and bottom pixel far (high Z) -> dz_dy > 0 -> surface faces UP (+Y in GL -> ny > 0)!
    # Matches original convention (-d_disparity/dx, +d_disparity/dy)!
    strength_scale = (float(normal_strength) / 6.5) * 0.72
    gx = (dz_dx / np.maximum(px_step_world, 1e-5)) * strength_scale
    gy = (-dz_dy / np.maximum(px_step_world, 1e-5)) * strength_scale

    # Subtle micro-relief shading cue from smoothed RGB luminance Difference-of-Gaussians
    # Strictly soft-gated above JPEG quantization noise so smooth slopes remain pristine.
    rgb_f = np.asarray(rgb, dtype=np.float32)
    if rgb_f.ndim == 2:
        lum = rgb_f / 255.0
    else:
        lum = (0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]) / 255.0
    if float(lum.std()) >= 0.025 and min_dim >= 32:
        lum_s = _blur_2d(lum, sigma=0.75)
        lum_b = _blur_2d(lum, sigma=2.2)
        lum_micro = lum_s - lum_b
        # Soft noise floor gate: ignore |micro| <= 0.012
        gate = np.clip((np.abs(lum_micro) - 0.012) / 0.04, 0.0, 1.0)
        lum_micro = lum_micro * gate * (1.0 - np.clip(_blur_2d(cross_cliff, sigma=0.9), 0.0, 1.0))
        if fg_bool is not None:
            fg_boost = np.where(fg_bool, 1.0, 0.35).astype(np.float32)
            lum_micro = lum_micro * fg_boost
        # Smooth luminance derivative in pixel coords (already resolution-consistent on edges)
        ldy, ldx = np.gradient(lum_micro)
        micro_gain = 1.6 * (float(normal_strength) / 6.5) * min(1.5, 0.75 + 0.25 * ds_clamped)
        gx = gx - ldx * micro_gain
        gy = gy + ldy * micro_gain

    # Attenuate extreme single-pixel boundary jumps softly without flattening foreground relief
    cliff_weight = np.clip(1.0 - 0.85 * _blur_2d(cross_cliff, sigma=0.9), 0.15, 1.0).astype(np.float32)
    gx = gx * cliff_weight
    gy = gy * cliff_weight

    # Smooth hyperbolic compression keeps steep contours expressively shaded without hard clipping
    max_slope = 2.35
    nx = max_slope * np.tanh(gx / max_slope)
    ny = max_slope * np.tanh(gy / max_slope)
    nz = np.ones_like(d_height, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx = nx / norm
    ny = ny / norm
    nz = nz / norm

    normal_rgb = np.stack(
        [
            np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255),
            np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)

    # Multi-scale Ambient Occlusion (cavities darken smoothly without haloing background silhouettes)
    local_mean = 0.55 * _blur_2d(d_clean, sigma=max(2.5, min_dim / 140.0)) + 0.45 * _blur_2d(
        d_clean, sigma=max(7.0, min_dim / 45.0)
    )
    cavity = np.clip(local_mean - d_clean, 0.0, 1.0) * cliff_weight
    ao = np.clip(1.0 - cavity * (2.6 * min(1.6, 0.75 + 0.25 * ds_clamped)), 0.42, 1.0)
    ao_u8 = np.clip(ao * 255.0, 0, 255).astype(np.uint8)

    # Surface Roughness from local high-frequency reflectance & normal curvature variance
    lum_blur = _blur_2d(lum, sigma=2.2)
    detail = np.abs(lum - lum_blur)
    slope_mag = np.sqrt(nx * nx + ny * ny)
    rough = np.clip(0.84 + detail * 0.65 - slope_mag * 0.06, 0.70, 0.98)
    rough_u8 = np.clip(rough * 255.0, 0, 255).astype(np.uint8)

    return normal_rgb, ao_u8, rough_u8


bake_pbr_maps = bake_pbr_normal_ao_roughness
