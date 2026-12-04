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
