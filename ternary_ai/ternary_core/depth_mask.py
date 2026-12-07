"""Balanced Ternary Depth-Discontinuity Classifier (`{-1, 0, +1}`).

Classifies every pixel of a depth map into three balanced ternary states:
- `-1`: occluded / background drop edge (depth drops sharply below neighbors -> cull stretched mesh triangles)
- ` 0`: smooth continuous surface (safe to triangulate / fuse mesh triangles)
- `+1`: foreground silhouette / ridge edge (depth rises sharply above neighbors -> cut edge & boost normals)
"""

from __future__ import annotations

import numpy as np


def compute_ternary_discontinuity_mask(
    depth: np.ndarray,
    threshold: float = 0.08,
) -> np.ndarray:
    """Compute an `int8` balanced ternary discontinuity mask with values strictly in `{-1, 0, +1}`."""
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2:
        raise ValueError(f"Expected 2D depth array (H, W), got shape {d.shape}")
    h, w = d.shape
    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.int8)
    if h < 2 and w < 2:
        return np.zeros((h, w), dtype=np.int8)

    # Normalize to [0, 1] only if outside standard normalized range
    d_min = float(np.nanmin(d))
    d_max = float(np.nanmax(d))
    if not np.isfinite(d_min) or not np.isfinite(d_max) or (d_max - d_min) < 1e-8:
        return np.zeros((h, w), dtype=np.int8)
    if d_min < -1e-4 or d_max > 1.0 + 1e-4:
        d = (d - d_min) / (d_max - d_min)

    padded = np.pad(d, pad_width=1, mode="edge")
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]

    # Local max absolute jump across 4-connected neighbors
    max_jump = np.maximum(
        np.maximum(np.abs(d - up), np.abs(d - down)),
        np.maximum(np.abs(d - left), np.abs(d - right)),
    )

    # Signed deviation from local 4-neighbor average distinguishes foreground (+1) vs background (-1)
    neighbor_mean = 0.25 * (up + down + left + right)
    signed_diff = d - neighbor_mean

    mask = np.zeros((h, w), dtype=np.int8)
    edge = max_jump >= float(threshold)
    mask[edge & (signed_diff >= 0.0)] = 1
    mask[edge & (signed_diff < 0.0)] = -1
    return mask


def compute_semantic_ternary_topology_mask(
    depth: np.ndarray,
    *,
    fg_mask: np.ndarray | None = None,
    face_weight: np.ndarray | None = None,
    threshold: float = 0.08,
    depth_scale: float = 1.0,
) -> np.ndarray:
    """Compute a semantic 3-state Ternary Topology Mask (`{-1, 0, +1}`) using relative disparity ``|grad(1/Z)|``.

    States:
    - `` 0``: Protected continuous foreground/face surface (culling disabled or raised 8x)
    - ``+1``: Confirmed occlusion boundary / silhouette seam
    - ``-1``: Background / discard / occluded drop side
    """
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2:
        raise ValueError(f"Expected 2D depth array (H, W), got shape {d.shape}")
    h, w = d.shape
    if h == 0 or w == 0:
        return np.empty((h, w), dtype=np.int8)
    if h < 2 and w < 2:
        return np.zeros((h, w), dtype=np.int8)

    d_clip = np.clip(d, 0.0, 1.0)
    z_near = 1.0
    z_far = z_near + max(0.25, 1.55 * float(depth_scale))
    inv_near = 1.0 / z_near
    inv_far = 1.0 / z_far
    # disp = 1 / Z (normalized inverse depth)
    disp = inv_far + d_clip * (inv_near - inv_far)

    pad = np.pad(disp, pad_width=1, mode="edge")
    up = pad[:-2, 1:-1]
    down = pad[2:, 1:-1]
    left = pad[1:-1, :-2]
    right = pad[1:-1, 2:]

    # Scale-invariant relative disparity gradient |grad(1/Z)| / (1/Z)
    rel_grad = np.maximum(
        np.maximum(
            np.abs(disp - up) / np.maximum(0.5 * (disp + up), 1e-4),
            np.abs(disp - down) / np.maximum(0.5 * (disp + down), 1e-4),
        ),
        np.maximum(
            np.abs(disp - left) / np.maximum(0.5 * (disp + left), 1e-4),
            np.abs(disp - right) / np.maximum(0.5 * (disp + right), 1e-4),
        ),
    )
    rel_thresh = max(0.004, float(threshold) * 0.90)

    face_prot = np.zeros((h, w), dtype=bool)
    if face_weight is not None:
        fw = np.asarray(face_weight, dtype=np.float32)
        if fw.shape == (h, w):
            face_prot = fw >= 0.10

    if fg_mask is not None:
        fg_b = np.asarray(fg_mask, dtype=bool)
        # 2px inward erosion marks protected continuous foreground interior
        pad_m = np.pad(fg_b, 1, mode="edge")
        fg_interior = (
            fg_b
            & pad_m[:-2, 1:-1]
            & pad_m[2:, 1:-1]
            & pad_m[1:-1, :-2]
            & pad_m[1:-1, 2:]
        )
        protected = fg_interior | face_prot

        mask = np.full((h, w), -1, dtype=np.int8)
        # Protected foreground/face interior stays strictly continuous (0)
        mask[protected] = 0
        # Silhouette seam pixels on outer fg boundary become +1 (true occlusion boundary)
        fg_rim = fg_b & (~protected)
        mask[fg_rim] = 1
        # Any non-face foreground interior with extreme >=8x disparity cliff is marked +1 (seam)
        extreme_seam = fg_interior & (~face_prot) & (rel_grad >= rel_thresh * 8.0)
        mask[extreme_seam] = 1
        return mask

    # Unsegmented scene: use relative disparity gradient with 8x protection on face_prot
    nbr_mean = 0.25 * (up + down + left + right)
    signed_diff = disp - nbr_mean
    eff_thresh = np.where(face_prot, rel_thresh * 10.0, rel_thresh)
    edge = rel_grad >= eff_thresh
    mask = np.zeros((h, w), dtype=np.int8)
    mask[edge & (signed_diff >= 0.0)] = 1
    mask[edge & (signed_diff < 0.0)] = -1
    return mask


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Render a ternary discontinuity mask `{-1, 0, +1}` as a studio-palette `uint8` RGB image `(H, W, 3)`."""
    m = np.asarray(mask, dtype=np.int8)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask array (H, W), got shape {m.shape}")
    h, w = m.shape
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    # 0: smooth surface -> dark slate
    rgb[:, :] = (24, 30, 46)
    # -1: background / occluded drop -> coral crimson
    rgb[m < 0] = (244, 63, 94)
    # +1: foreground silhouette / ridge -> electric cyan
    rgb[m > 0] = (34, 211, 238)
    return rgb
