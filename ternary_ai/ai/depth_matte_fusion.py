"""Joint Guided Depth-to-Matte Fusion & Morphological Depth-Edge Snapping.

Aligns monocular float32 depth (e.g., Apple Depth Pro) with neural foreground alpha
mattes (e.g., microdesktop BiRefNet) using a Fast Guided Filter over RGB + alpha
guidance strictly along silhouette transition bands, paired with morphological
depth-edge snapping to eliminate flying pixels and background depth bleed along
hair and shoulder rims without shrinking the foreground silhouette or leaking RGB
texture into smooth facial geometry.
"""

from __future__ import annotations

import numpy as np


def fast_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    *,
    radius: int = 8,
    eps: float = 1e-3,
    subsample: int = 2,
) -> np.ndarray:
    """O(N) Fast Guided Filter (He et al.) supporting 1- or 2-channel float32 guidance."""
    import cv2

    p = np.asarray(src, dtype=np.float32)
    h, w = p.shape[:2]
    if h < 16 or w < 16:
        return p.copy()

    g = np.asarray(guide, dtype=np.float32)
    if g.ndim == 2:
        g = g[:, :, None]
    channels = g.shape[2]

    sc = max(1, int(subsample))
    sh, sw = max(8, h // sc), max(8, w // sc)
    r_sub = max(2, int(round(radius / float(sc))))
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    p_sub = cv2.resize(p, (sw, sh), interpolation=cv2.INTER_AREA)
    g_sub = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
    if g_sub.ndim == 2:
        g_sub = g_sub[:, :, None]

    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)

    if channels == 1:
        i0 = g_sub[:, :, 0]
        mean_i = cv2.boxFilter(i0, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)
        corr_ii = cv2.boxFilter(i0 * i0, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)
        corr_ip = cv2.boxFilter(i0 * p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)

        var_i = np.maximum(corr_ii - mean_i * mean_i, 0.0)
        cov_ip = corr_ip - mean_i * mean_p
        a = cov_ip / (var_i + float(eps))
        b = mean_p - a * mean_i

        a_up = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
        b_up = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
        return (a_up * g[:, :, 0] + b_up).astype(np.float32)

    # 2-channel guidance (e.g., [alpha, luma_edge]) via closed-form 2x2 normal equations
    i0 = g_sub[:, :, 0]
    i1 = g_sub[:, :, 1]
    m0 = cv2.boxFilter(i0, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)
    m1 = cv2.boxFilter(i1, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101)

    v00 = cv2.boxFilter(i0 * i0, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101) - m0 * m0 + float(eps)
    v11 = cv2.boxFilter(i1 * i1, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101) - m1 * m1 + float(eps)
    v01 = cv2.boxFilter(i0 * i1, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101) - m0 * m1

    c0 = cv2.boxFilter(i0 * p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101) - m0 * mean_p
    c1 = cv2.boxFilter(i1 * p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT101) - m1 * mean_p

    det = np.maximum(v00 * v11 - v01 * v01, float(eps) * float(eps))
    a0 = (v11 * c0 - v01 * c1) / det
    a1 = (v00 * c1 - v01 * c0) / det
    b = mean_p - a0 * m0 - a1 * m1

    a0_up = cv2.resize(a0, (w, h), interpolation=cv2.INTER_LINEAR)
    a1_up = cv2.resize(a1, (w, h), interpolation=cv2.INTER_LINEAR)
    b_up = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return (a0_up * g[:, :, 0] + a1_up * g[:, :, 1] + b_up).astype(np.float32)


def snap_depth_to_matte(
    depth: np.ndarray,
    alpha: np.ndarray,
    *,
    erosion_px: int = 3,
) -> np.ndarray:
    """Eliminate flying pixels along hair/shoulder rims via morphological depth-edge snapping.

    Snaps low-alpha transition pixels (`0.30 <= alpha < 0.88` or outer `erosion_px` rim)
    that suffer from background depth bleed onto clean nearest interior foreground depth,
    and suppresses foreground depth halos bleeding onto nearby background pixels, without
    shrinking the foreground silhouette.
    """
    import cv2

    d = np.asarray(depth, dtype=np.float32).copy()
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    h, w = d.shape
    if h < 16 or w < 16:
        return d

    er_k = max(3, int(erosion_px) * 2 + 1)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_k, er_k))
    fg_bin = a >= 0.48
    if int(fg_bin.sum()) < 32 or int((~fg_bin).sum()) < 32:
        return d

    fg_solid = (cv2.erode((a >= 0.82).astype(np.uint8), k_er) > 0) & fg_bin
    if int(fg_solid.sum()) < 24:
        fg_solid = cv2.erode(fg_bin.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
    if int(fg_solid.sum()) < 16:
        return d

    # Reject rare dark background-bleed holes inside fg_solid
    fg_p10 = float(np.percentile(d[fg_solid], 10.0))
    bg_med = float(np.median(d[~fg_bin]))
    if fg_p10 > bg_med + 0.05:
        fg_core = fg_solid & (d >= fg_p10 - 0.04)
        if int(fg_core.sum()) >= 16:
            fg_solid = fg_core

    rim_band = fg_bin & (~fg_solid)
    if np.any(rim_band):
        dist_out, n_idx = cv2.distanceTransformWithLabels(
            (~fg_solid).astype(np.uint8),
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        fy, fx = np.nonzero(fg_solid)
        fg_vals = d[fy, fx]
        if int(n_idx.max()) == len(fg_vals):
            nearest_fg_d = fg_vals[np.clip(n_idx - 1, 0, len(fg_vals) - 1)]
            # Only snap rim pixels whose depth drops significantly toward background (bleed!)
            bleed = np.maximum(0.0, nearest_fg_d - d)
            max_rim_dist = max(4.0, float(erosion_px) * 2.5)
            near_enough = dist_out <= max_rim_dist
            snap_w = np.where(
                rim_band & near_enough,
                np.clip((bleed - 0.015) / 0.035, 0.0, 1.0) * np.clip(1.0 - (dist_out - 1.0) / max_rim_dist, 0.25, 1.0),
                0.0,
            ).astype(np.float32)
            d = d * (1.0 - snap_w) + nearest_fg_d * snap_w

    # Suppress foreground depth bleed into immediate background fringe (`alpha < 0.22`)
    bg_solid = cv2.erode((a <= 0.15).astype(np.uint8), k_er) > 0
    bg_fringe = (~fg_bin) & (~bg_solid)
    if np.any(bg_solid) and np.any(bg_fringe):
        dist_bg, b_idx = cv2.distanceTransformWithLabels(
            (~bg_solid).astype(np.uint8),
            cv2.DIST_L2,
            5,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        by, bx = np.nonzero(bg_solid)
        bg_vals = d[by, bx]
        if int(b_idx.max()) == len(bg_vals):
            nearest_bg_d = bg_vals[np.clip(b_idx - 1, 0, len(bg_vals) - 1)]
            fg_bleed = np.maximum(0.0, d - nearest_bg_d)
            bg_snap = np.where(
                bg_fringe & (dist_bg <= max(4.0, float(erosion_px) * 2.5)),
                np.clip((fg_bleed - 0.02) / 0.04, 0.0, 1.0),
                0.0,
            ).astype(np.float32)
            d = d * (1.0 - bg_snap) + nearest_bg_d * bg_snap

    return np.clip(d, 0.0, 1.0).astype(np.float32)


def measure_depth_matte_alignment(depth: np.ndarray, alpha: np.ndarray) -> dict[str, float]:
    """Measure edge IoU and symmetric Hausdorff alignment error (px) between depth & matte."""
    import cv2

    d = np.asarray(depth, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)
    h, w = d.shape[:2]
    sc = min(1.0, 384.0 / float(max(h, w)))
    ww, wh = max(32, int(round(w * sc))), max(32, int(round(h * sc)))

    d_s = cv2.resize(d, (ww, wh), interpolation=cv2.INTER_AREA)
    a_s = cv2.resize(a, (ww, wh), interpolation=cv2.INTER_AREA)

    gx = cv2.Sobel(d_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_s, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    d_edges = (gmag >= max(0.025, float(np.percentile(gmag, 90)))).astype(np.uint8)
    a_edges = cv2.morphologyEx((a_s >= 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8))

    if int(d_edges.sum()) < 8 or int(a_edges.sum()) < 8:
        return {"edge_iou_tol2px": 0.0, "hausdorff_p95_px": 0.0}

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    d_dil = cv2.dilate(d_edges, k_tol) > 0
    a_dil = cv2.dilate(a_edges, k_tol) > 0
    iou = float(np.sum(d_dil & a_dil)) / float(max(1, int(np.sum(d_dil | a_dil))))

    dt_d = cv2.distanceTransform((1 - d_edges).astype(np.uint8), cv2.DIST_L2, 5)
    dt_a = cv2.distanceTransform((1 - a_edges).astype(np.uint8), cv2.DIST_L2, 5)
    inv_sc = 1.0 / max(sc, 1e-4)
    p95 = float(max(np.percentile(dt_d[a_edges > 0], 95), np.percentile(dt_a[d_edges > 0], 95))) * inv_sc
    return {"edge_iou_tol2px": round(iou, 4), "hausdorff_p95_px": round(p95, 2)}


def fuse_depth_with_matte(
    depth: np.ndarray,
    rgb: np.ndarray,
    alpha: np.ndarray,
    *,
    radius: int = 8,
    erosion_px: int = 3,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fuse float32 depth with RGB + BiRefNet alpha matte along silhouette boundaries.

    Preserves 100% pure Depth Pro float32 precision inside the smooth foreground/face
    interior (zero RGB texture leakage) while tightly aligning depth discontinuities to
    the neural matte contour along hair, ears, and clothing rims.
    """
    import cv2

    d = np.asarray(depth, dtype=np.float32)
    a = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
    h, w = d.shape
    if a.shape != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)

    rgb_f = np.asarray(rgb, dtype=np.float32)
    if rgb_f.shape[:2] != (h, w):
        rgb_f = cv2.resize(rgb_f, (w, h), interpolation=cv2.INTER_AREA)
    if rgb_f.ndim == 3:
        lum = (0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]) / 255.0
    else:
        lum = rgb_f / 255.0

    # Step 1: Morphological depth-edge snapping eliminates rim flying pixels
    d_snapped = snap_depth_to_matte(d, a, erosion_px=erosion_px)

    # Step 2: Fast Guided Filter with joint [alpha, smoothed_luma] guidance
    lum_s = cv2.GaussianBlur(lum.astype(np.float32), (5, 5), sigmaX=1.0)
    guide = np.stack([a, 0.35 * lum_s], axis=-1).astype(np.float32)
    d_guided = np.clip(
        fast_guided_filter(guide, d_snapped, radius=radius, eps=5e-4, subsample=2),
        0.0,
        1.0,
    ).astype(np.float32)

    # Step 3: Blend guided depth ONLY across a smooth transition band around the silhouette
    # so the foreground/face interior keeps raw unblurred Depth Pro float32 gradients!
    a_bin = (a >= 0.48).astype(np.uint8)
    edge = cv2.morphologyEx(a_bin, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8))
    band_r = max(3, int(round(min(h, w) / 90.0)))
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1))
    band_raw = np.maximum(
        cv2.dilate(edge, k_band).astype(np.float32),
        np.clip(4.0 * a * (1.0 - a), 0.0, 1.0),
    )
    band_w = np.clip(cv2.GaussianBlur(band_raw, (0, 0), sigmaX=max(1.5, band_r * 0.6)), 0.0, 1.0)

    # Strictly preserve solid interior (>= 5px inside matte) from guided blurring
    k_prot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior_prot = cv2.erode((a >= 0.85).astype(np.uint8), k_prot) > 0
    band_w = np.where(interior_prot, 0.0, band_w).astype(np.float32)

    fused = (d_snapped * (1.0 - band_w) + d_guided * band_w).astype(np.float32)
    stats = measure_depth_matte_alignment(fused, a)
    return np.ascontiguousarray(np.clip(fused, 0.0, 1.0), dtype=np.float32), stats
