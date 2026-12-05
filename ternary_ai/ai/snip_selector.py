"""User-guided snipping & multi-item subject isolation engine.

Allows users to select specific items in a 2D photograph using rectangle snips,
freeform lassos, or brush strokes (in ``include`` or ``exclude`` mode), then
optionally snaps each selection cleanly to real object boundaries using cached
neural matting (RMBG-1.4 / BiRefNet), OpenCV GrabCut, and monocular depth.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _extract_attr(region: Any, key: str, default: Any = None) -> Any:
    if isinstance(region, dict):
        return region.get(key, default)
    return getattr(region, key, default)


def _rasterize_single_region(
    region: Any,
    width: int,
    height: int,
) -> tuple[np.ndarray, str, str, tuple[int, int, int, int] | None]:
    """Rasterize one normalized ``SnipRegion`` into a ``(H, W)`` boolean mask.

    Returns ``(mask_bool, kind, mode, pixel_rect_xywh_or_None)``.
    """
    import cv2

    kind = str(_extract_attr(region, "kind", "rect") or "rect").lower()
    mode = str(_extract_attr(region, "mode", "include") or "include").lower()
    mask = np.zeros((height, width), dtype=np.uint8)
    rect_xywh: tuple[int, int, int, int] | None = None

    if kind == "rect":
        bbox = _extract_attr(region, "bbox", None)
        if bbox and len(bbox) >= 4:
            x0f, y0f, wf, hf = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if wf < 0.0:
                x0f, wf = x0f + wf, -wf
            if hf < 0.0:
                y0f, hf = y0f + hf, -hf
            x0 = int(np.clip(round(x0f * (width - 1)), 0, width - 1))
            y0 = int(np.clip(round(y0f * (height - 1)), 0, height - 1))
            x1 = int(np.clip(round((x0f + wf) * (width - 1)), 0, width - 1))
            y1 = int(np.clip(round((y0f + hf) * (height - 1)), 0, height - 1))
            if x1 > x0 and y1 > y0:
                cv2.rectangle(mask, (x0, y0), (x1, y1), color=255, thickness=-1)
                rect_xywh = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    elif kind == "lasso":
        pts = _extract_attr(region, "points", None)
        if pts and len(pts) >= 3:
            poly = np.array(
                [
                    [
                        int(np.clip(round(float(p[0]) * (width - 1)), 0, width - 1)),
                        int(np.clip(round(float(p[1]) * (height - 1)), 0, height - 1)),
                    ]
                    for p in pts
                    if len(p) >= 2
                ],
                dtype=np.int32,
            )
            if len(poly) >= 3:
                cv2.fillPoly(mask, [poly], color=255)
                rx, ry, rw, rh = cv2.boundingRect(poly)
                rect_xywh = (int(rx), int(ry), max(1, int(rw)), max(1, int(rh)))
    elif kind == "brush":
        pts = _extract_attr(region, "points", None)
        rad_norm = float(_extract_attr(region, "radius", 0.035) or 0.035)
        rad_px = max(2, int(round(rad_norm * min(width, height))))
        if pts and len(pts) >= 1:
            poly = np.array(
                [
                    [
                        int(np.clip(round(float(p[0]) * (width - 1)), 0, width - 1)),
                        int(np.clip(round(float(p[1]) * (height - 1)), 0, height - 1)),
                    ]
                    for p in pts
                    if len(p) >= 2
                ],
                dtype=np.int32,
            )
            if len(poly) == 1:
                cv2.circle(mask, (int(poly[0, 0]), int(poly[0, 1])), rad_px, color=255, thickness=-1)
            elif len(poly) >= 2:
                cv2.polylines(mask, [poly], isClosed=False, color=255, thickness=rad_px * 2, lineType=cv2.LINE_AA)
                for pt in poly:
                    cv2.circle(mask, (int(pt[0]), int(pt[1])), rad_px, color=255, thickness=-1)
            ys, xs = np.nonzero(mask > 0)
            if xs.size > 0:
                rect_xywh = (
                    int(xs.min()),
                    int(ys.min()),
                    max(1, int(xs.max() - xs.min() + 1)),
                    max(1, int(ys.max() - ys.min() + 1)),
                )

    return mask > 0, kind, mode, rect_xywh


def rasterize_snip_regions(
    regions: Sequence[Any],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a list of snip regions into ``(include_mask, exclude_mask)`` booleans."""
    inc = np.zeros((height, width), dtype=bool)
    exc = np.zeros((height, width), dtype=bool)
    has_inc = False

    for region in regions:
        m, _kind, mode, _rect = _rasterize_single_region(region, width, height)
        if not np.any(m):
            continue
        if mode == "exclude":
            exc |= m
        else:
            inc |= m
            has_inc = True

    if not has_inc and np.any(exc):
        # Exclude-only workflow ("keep everything except the snipped clutter")
        inc = np.ones((height, width), dtype=bool)

    return inc, exc


def _grabcut_refine_region(
    rgb_u8: np.ndarray,
    region_mask: np.ndarray,
    kind: str,
    rect_xywh: tuple[int, int, int, int] | None,
    *,
    max_work: int = 384,
) -> np.ndarray | None:
    """Fast downsampled OpenCV GrabCut initialized from a single user snip region."""
    import cv2

    h, w = rgb_u8.shape[:2]
    scale = min(1.0, float(max_work) / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    rgb_s = cv2.resize(rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA) if (sh, sw) != (h, w) else rgb_u8
    rm_s = (
        cv2.resize(region_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        if (sh, sw) != (h, w)
        else region_mask
    )

    area_s = int(rm_s.sum())
    if area_s < 24 or area_s > int(0.96 * sw * sh):
        return None

    bgr_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    gc_mask = np.full((sh, sw), cv2.GC_BGD, dtype=np.uint8)

    try:
        if kind == "rect" and rect_xywh is not None:
            rx, ry, rw, rh = rect_xywh
            sx = int(np.clip(round(rx * scale), 0, sw - 2))
            sy = int(np.clip(round(ry * scale), 0, sh - 2))
            srw = int(np.clip(round(rw * scale), 2, sw - sx - 1))
            srh = int(np.clip(round(rh * scale), 2, sh - sy - 1))
            if srw < 4 or srh < 4:
                return None
            cv2.grabCut(
                bgr_s,
                gc_mask,
                (sx, sy, srw, srh),
                bgd_model,
                fgd_model,
                3,
                cv2.GC_INIT_WITH_RECT,
            )
        else:
            # Lasso / freeform polygon: outside = definite BG, inside = probable FG, eroded core = definite FG
            gc_mask[rm_s] = cv2.GC_PR_FGD
            er_r = max(3, int(round(min(sw, sh) * 0.025)))
            k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
            core = cv2.erode(rm_s.astype(np.uint8), k_er) > 0
            if int(core.sum()) >= 16:
                gc_mask[core] = cv2.GC_FGD
            cv2.grabCut(
                bgr_s,
                gc_mask,
                None,
                bgd_model,
                fgd_model,
                3,
                cv2.GC_INIT_WITH_MASK,
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("GrabCut refinement fell back to raw snip mask: %s", exc)
        return None

    fg_s = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)) & rm_s
    # Guard against degenerate GrabCut collapse (empty or < 8% of drawn box)
    if int(fg_s.sum()) < max(16, int(0.08 * area_s)):
        return None

    # Clean tiny GrabCut noise islands inside the region
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_u8 = cv2.morphologyEx(fg_s.astype(np.uint8), cv2.MORPH_OPEN, k3)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k3)
    if int(fg_u8.sum()) < 16:
        return None

    fg_f = fg_u8.astype(np.float32)
    if (sh, sw) != (h, w):
        fg_f = cv2.resize(fg_f, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_f = cv2.GaussianBlur(fg_f, (0, 0), sigmaX=1.2)
    return np.clip(fg_f, 0.0, 1.0).astype(np.float32)


def refine_snip_selection(
    rgb: np.ndarray,
    regions: Sequence[Any],
    *,
    neural_matte: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    smart_snap: bool = True,
) -> tuple[np.ndarray, str]:
    """Convert user-drawn snip regions into a clean ``(H, W)`` float32 alpha matte in ``[0, 1]``.

    Supports multi-item selection (multiple ``include`` regions unioned together),
    explicit ``exclude`` cutouts (e.g. removing an adjacent chair or background prop),
    and ``smart_snap=True`` which snaps boxes/lassos tightly onto real object silhouettes
    using cached neural matting (RMBG-1.4) for foreground subjects and OpenCV GrabCut +
    depth-consistency pruning for arbitrary background or mid-ground objects.
    """
    import cv2

    h, w = rgb.shape[:2]
    if not regions:
        return np.ones((h, w), dtype=np.float32), "snip:empty"

    inc_union, exc_union = rasterize_snip_regions(regions, w, h)
    if not np.any(inc_union):
        return np.zeros((h, w), dtype=np.float32), "snip:empty"

    # Manual exact cutout mode: honor the user's drawn geometry directly with crisp edge feathering
    if not smart_snap:
        raw_bin = (inc_union & (~exc_union)).astype(np.float32)
        alpha = cv2.GaussianBlur(raw_bin, (0, 0), sigmaX=1.2)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32), "snip:manual-exact"

    matte_f: np.ndarray | None = None
    if neural_matte is not None:
        m = np.asarray(neural_matte, dtype=np.float32)
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        matte_f = np.clip(m, 0.0, 1.0)

    depth_f: np.ndarray | None = None
    if depth is not None:
        d = np.asarray(depth, dtype=np.float32)
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        d_min, d_max = float(np.nanmin(d)), float(np.nanmax(d))
        if d_max - d_min > 1e-6:
            depth_f = np.clip((d - d_min) / (d_max - d_min), 0.0, 1.0)

    include_regions = [
        r for r in regions if str(_extract_attr(r, "mode", "include") or "include").lower() != "exclude"
    ]

    # Exclude-only mode: start from full neural matte (if available) and carve out excluded areas
    if not include_regions:
        if matte_f is not None and float((matte_f >= 0.45).mean()) >= 0.02:
            base = matte_f.copy()
            backend = "snip:smart-rmbg-exclude"
        else:
            base = np.ones((h, w), dtype=np.float32)
            backend = "snip:exclude-only"
        exc_soft = cv2.GaussianBlur(exc_union.astype(np.float32), (0, 0), sigmaX=1.4)
        out = np.clip(base * (1.0 - exc_soft), 0.0, 1.0).astype(np.float32)
        return out, backend

    combined = np.zeros((h, w), dtype=np.float32)
    used_rmbg = False
    used_grabcut = False
    used_brush = False

    for region in include_regions:
        r_mask, kind, _mode, rect_xywh = _rasterize_single_region(region, w, h)
        r_area = int(r_mask.sum())
        if r_area < 16:
            continue

        # Paint brush strokes are explicit manual add-ins — preserve them directly!
        if kind == "brush":
            b_soft = cv2.GaussianBlur(r_mask.astype(np.float32), (0, 0), sigmaX=1.3)
            combined = np.maximum(combined, b_soft)
            used_brush = True
            continue

        # Check if neural matte (RMBG-1.4) cleanly identifies an object inside this snip region
        snapped: np.ndarray | None = None
        if matte_f is not None:
            in_matte = matte_f[r_mask]
            fg_cov = float((in_matte >= 0.45).mean())
            # Use RMBG when it covers a meaningful distinct object inside the snip box/lasso
            # (not empty < 10% and not saturated solid > 94% on a tight box)
            if 0.10 <= fg_cov <= 0.94 or (kind == "lasso" and fg_cov >= 0.10):
                snapped = np.where(r_mask, matte_f, 0.0).astype(np.float32)
                used_rmbg = True

        # If neural matte missed the snipped item (e.g., background chair/table/prop) or wasn't
        # provided, refine the user's snip box/lasso via fast GrabCut!
        if snapped is None:
            gc_alpha = _grabcut_refine_region(rgb, r_mask, kind, rect_xywh)
            if gc_alpha is not None:
                snapped = gc_alpha
                used_grabcut = True
            else:
                snapped = cv2.GaussianBlur(r_mask.astype(np.float32), (0, 0), sigmaX=1.2)

        # Optional depth-consistency polish on GrabCut snips: drop distant background corners
        # trapped inside a rectangle snip when the snipped object sits clearly closer
        if depth_f is not None and not used_rmbg:
            sel_bin = snapped >= 0.45
            if int(sel_bin.sum()) >= 64:
                # Estimate object depth from the inner core of the selection
                k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                core_bin = cv2.erode(sel_bin.astype(np.uint8), k_c) > 0
                if int(core_bin.sum()) >= 24:
                    core_d = float(np.median(depth_f[core_bin]))
                    out_ring = r_mask & (~sel_bin)
                    if int(out_ring.sum()) >= 24:
                        ring_d = float(np.median(depth_f[out_ring]))
                        if core_d - ring_d >= 0.08:
                            bg_thresh = ring_d + 0.35 * (core_d - ring_d)
                            far_leak = sel_bin & (depth_f < bg_thresh)
                            if float(far_leak.mean()) < 0.45 * float(sel_bin.mean()):
                                keep_d = (~far_leak).astype(np.float32)
                                keep_d = cv2.GaussianBlur(keep_d, (0, 0), sigmaX=1.2)
                                snapped = snapped * keep_d

        combined = np.maximum(combined, snapped)

    # Strictly carve out any user-drawn Exclude regions (boxes, lassos, or erase strokes)
    if np.any(exc_union):
        exc_soft = cv2.GaussianBlur(exc_union.astype(np.float32), (0, 0), sigmaX=1.4)
        combined = combined * (1.0 - exc_soft)

    combined = np.clip(combined, 0.0, 1.0).astype(np.float32)

    if used_rmbg and used_grabcut:
        backend = "snip:smart-hybrid"
    elif used_rmbg:
        backend = "snip:smart-rmbg"
    elif used_grabcut:
        backend = "snip:smart-grabcut"
    elif used_brush:
        backend = "snip:manual-brush"
    else:
        backend = "snip:manual-exact"

    return combined, backend


def render_snip_preview_overlay(
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Render a crisp visual cutout preview (dimmed background + glowing cyan contour)."""
    import cv2

    h, w = rgb.shape[:2]
    a = np.clip(alpha, 0.0, 1.0)
    if a.shape != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)

    rgb_f = rgb.astype(np.float32)
    # Keep selected item crisp & vibrant; dim unselected background to 26% with warm darkroom graphite tint
    bg_dim = rgb_f * 0.24 + np.array([17.0, 18.0, 16.0], dtype=np.float32) * 0.76
    comp = rgb_f * a[:, :, None] + bg_dim * (1.0 - a[:, :, None])

    # Crisp 2px optical-brass silhouette contour around selected items
    bin_u8 = (a >= 0.45).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge = cv2.dilate(bin_u8, k) - cv2.erode(bin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    edge_f = np.clip(edge.astype(np.float32) / 255.0, 0.0, 1.0)[:, :, None]
    brass = np.array([232.0, 188.0, 116.0], dtype=np.float32)
    comp = comp * (1.0 - 0.88 * edge_f) + brass * (0.88 * edge_f)

    return np.clip(comp, 0.0, 255.0).astype(np.uint8)
