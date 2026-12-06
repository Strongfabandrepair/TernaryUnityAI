"""Foreground segmentation & alpha matting (optional BiRefNet ONNX + fast fallback).

Runs optional ``onnx-community/BiRefNet-ONNX`` when enabled and cached (or when
``auto_download=True``), and seamlessly falls back to a zero-download depth +
border-contrast saliency alpha matte so foreground isolation always works on
both edge (``microdesktop``) and workstation (``cyberpowerpc``) nodes.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ternary_ai.ai.depth_gpu import normalize_depth, to_rgb_uint8
from ternary_ai.ai.depth_onnx import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _ort_type_to_numpy,
    _resize_depth,
    _resize_rgb,
    select_onnx_providers,
)
from ternary_ai.ai.models import default_models_dir, ensure_model, resolve_cached_model_path

logger = logging.getLogger(__name__)


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu's optimal binary threshold for a ``[0, 1]`` float array."""
    hist, bin_edges = np.histogram(np.clip(values, 0.0, 1.0), bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5
    prob = hist / total
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    w0 = np.cumsum(prob)
    w1 = 1.0 - w0
    mu0 = np.cumsum(prob * centers)
    mu_total = mu0[-1]
    mu1 = mu_total - mu0

    denom = w0 * w1
    valid = denom > 1e-12
    between = np.zeros_like(prob)
    between[valid] = ((mu_total * w0[valid] - mu0[valid]) ** 2) / denom[valid]
    idx = int(np.argmax(between))
    return float(centers[idx])


def _gaussian_blur_2d(arr: np.ndarray, ksize: int = 9, sigma: float = 2.0) -> np.ndarray:
    try:
        import cv2

        k = ksize if ksize % 2 == 1 else ksize + 1
        return cv2.GaussianBlur(arr.astype(np.float32), (k, k), sigmaX=sigma)
    except ImportError:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(arr.astype(np.float32), sigma=sigma).astype(np.float32)


def _morph_refine(mask: np.ndarray) -> np.ndarray:
    try:
        import cv2

        u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k_close)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open)
        feathered = cv2.GaussianBlur(opened.astype(np.float32) / 255.0, (7, 7), sigmaX=1.6)
        return np.clip(feathered, 0.0, 1.0)
    except ImportError:
        return np.clip(_gaussian_blur_2d(mask, ksize=7, sigma=1.5), 0.0, 1.0)


def _compute_saliency_fallback(
    rgb: np.ndarray,
    depth: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Fast zero-download depth + border-contrast saliency alpha matte in ``[0, 1]``."""
    orig_h, orig_w = rgb.shape[:2]
    max_work = 384
    scale = min(1.0, max_work / max(orig_h, orig_w))
    work_w = max(32, int(round(orig_w * scale)))
    work_h = max(32, int(round(orig_h * scale)))

    rgb_small = _resize_rgb(rgb, work_w, work_h).astype(np.float32) / 255.0

    # Sample top, left, right border strips as background color distribution
    bw = max(4, work_w // 16)
    bh = max(4, work_h // 16)
    border_pixels = np.concatenate(
        [
            rgb_small[:bh, :, :].reshape(-1, 3),
            rgb_small[:, :bw, :].reshape(-1, 3),
            rgb_small[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0).reshape(1, 1, 3)
    bg_mad = np.median(np.abs(border_pixels - bg_median.reshape(1, 3)), axis=0).reshape(1, 1, 3)
    bg_scale = np.maximum(bg_mad * 2.5, 0.08)

    color_dist = np.linalg.norm((rgb_small - bg_median) / bg_scale, axis=2)
    color_sal = np.clip(color_dist / (np.percentile(color_dist, 95) + 1e-5), 0.0, 1.0)
    color_sal = _gaussian_blur_2d(color_sal, ksize=9, sigma=2.2)

    # Mild elliptical center-subject prior
    yy, xx = np.mgrid[0:work_h, 0:work_w].astype(np.float32)
    nx = (xx - (work_w - 1) * 0.5) / max(work_w * 0.5, 1.0)
    ny = (yy - (work_h - 1) * 0.5) / max(work_h * 0.5, 1.0)
    center_prior = np.exp(-0.75 * (nx * nx + ny * ny)).astype(np.float32)

    if depth is not None:
        depth_norm = normalize_depth(depth)
        depth_small = (
            _resize_depth(depth_norm, work_w, work_h)
            if depth_norm.shape != (work_h, work_w)
            else depth_norm
        )
        depth_smooth = _gaussian_blur_2d(depth_small, ksize=7, sigma=1.4)
        t_depth = float(np.clip(_otsu_threshold(depth_smooth), 0.25, 0.72))
        p_depth = 1.0 / (1.0 + np.exp(-12.0 * (depth_smooth - t_depth)))

        combined = 0.68 * p_depth + 0.24 * color_sal + 0.08 * center_prior
        t_comb = float(np.clip(_otsu_threshold(combined), 0.30, 0.68))
        alpha_small = 1.0 / (1.0 + np.exp(-11.0 * (combined - t_comb)))
        backend = "depth-saliency-fallback"
    else:
        gray = 0.299 * rgb_small[:, :, 0] + 0.587 * rgb_small[:, :, 1] + 0.114 * rgb_small[:, :, 2]
        gy, gx = np.gradient(gray)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        grad_sal = np.clip(
            _gaussian_blur_2d(grad_mag, ksize=11, sigma=3.0)
            / (float(np.percentile(grad_mag, 96)) + 1e-5),
            0.0,
            1.0,
        )
        combined = 0.56 * color_sal + 0.24 * grad_sal + 0.20 * center_prior
        t_comb = float(np.clip(_otsu_threshold(combined), 0.32, 0.68))
        alpha_small = 1.0 / (1.0 + np.exp(-10.0 * (combined - t_comb)))
        backend = "saliency-fallback"

    alpha_small = _morph_refine(alpha_small.astype(np.float32))
    alpha_full = (
        _resize_depth(alpha_small, orig_w, orig_h)
        if (work_h, work_w) != (orig_h, orig_w)
        else alpha_small
    )
    alpha_full = np.ascontiguousarray(np.clip(alpha_full, 0.0, 1.0), dtype=np.float32)
    return alpha_full, backend


class ForegroundSegmenter:
    """Foreground segmentation / alpha matting engine.

    Attempts to run ONNX BiRefNet (``onnx-community/BiRefNet-ONNX``) when
    ``use_onnx=True`` and the model is cached locally (or ``auto_download=True``).
    Otherwise uses a fast, edge-aware zero-download depth + saliency fallback.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        models_dir: Path | str | None = None,
        use_onnx: bool = True,
        auto_download: bool = False,
        preferred_provider: str | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        self._explicit_model_path = Path(model_path) if model_path is not None else None
        self.models_dir = Path(models_dir) if models_dir is not None else default_models_dir()
        self.use_onnx = use_onnx
        self.auto_download = auto_download
        self.preferred_provider = preferred_provider
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.models_dir / ".vitisai_cache"

        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = "input_image"
        self._input_hw: tuple[int, int] = (1024, 1024)
        self._input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self._active_provider: str | None = None
        self._onnx_init_attempted: bool = False
        self._rmbg_model: Any = None
        self._rmbg_device: str | None = None
        self._rmbg_init_attempted: bool = False

    def _try_load_rmbg_cuda(self) -> bool:
        """Load cached briaai/RMBG-1.4 on PyTorch CUDA for razor-sharp RGB foreground matting."""
        if not self.use_onnx or self._explicit_model_path is not None:
            return False
        if self._rmbg_model is not None:
            return True
        if self._rmbg_init_attempted:
            return False
        self._rmbg_init_attempted = True

        try:
            import torch

            if not torch.cuda.is_available():
                return False

            hf_cache = self.models_dir / "hf_cache"
            # Check local cache unless auto_download=True so offline/CI tests stay zero-download
            cached_marker = hf_cache / "models--briaai--RMBG-1.4"
            if not cached_marker.is_dir() and not self.auto_download:
                return False

            from transformers import AutoModelForImageSegmentation

            model = AutoModelForImageSegmentation.from_pretrained(
                "briaai/RMBG-1.4",
                trust_remote_code=True,
                cache_dir=str(hf_cache),
                local_files_only=not self.auto_download,
            )
            model.eval().to("cuda")
            self._rmbg_model = model
            self._rmbg_device = "cuda"
            self._active_provider = "PyTorchCUDA"
            logger.info("RMBG-1.4 neural foreground segmenter loaded on CUDA.")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.debug("RMBG-1.4 CUDA unavailable (%s); trying ONNX/fallback.", exc)
            self._rmbg_model = None
            return False

    def _run_rmbg_cuda(self, rgb: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        assert self._rmbg_model is not None
        orig_h, orig_w = rgb.shape[:2]
        rgb_copy = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
        inp = torch.from_numpy(rgb_copy).permute(2, 0, 1).unsqueeze(0).float().to("cuda") / 255.0
        inp = F.interpolate(inp, size=(1024, 1024), mode="bilinear", align_corners=False)
        inp = (inp - 0.5) / 1.0

        use_amp = bool(torch.cuda.is_available())
        amp_dtype = torch.bfloat16 if (use_amp and getattr(torch.cuda, "is_bf16_supported", lambda: False)()) else torch.float16
        with torch.inference_mode():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = self._rmbg_model(inp)
            else:
                out = self._rmbg_model(inp)
            logits = out[0][0]
            pred = F.interpolate(logits.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze()
            p_min = pred.min()
            p_max = pred.max()
            alpha = ((pred - p_min) / (p_max - p_min + 1e-6)).clamp(0.0, 1.0)
        alpha_np = np.ascontiguousarray(alpha.detach().cpu().numpy(), dtype=np.float32)
        del inp, out, logits, pred, alpha
        return alpha_np

    def _try_load_onnx(self) -> bool:
        if not self.use_onnx:
            return False
        if self._session is not None:
            return True
        if self._onnx_init_attempted:
            return False
        self._onnx_init_attempted = True

        model_file: Path | None = None
        if self._explicit_model_path is not None and self._explicit_model_path.is_file():
            model_file = self._explicit_model_path
        else:
            model_file = resolve_cached_model_path("birefnet-onnx", self.models_dir)
            if model_file is None and self.auto_download:
                try:
                    model_file = ensure_model("birefnet-onnx", self.models_dir)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("BiRefNet auto-download failed (%s); using fallback.", exc)
                    return False

        if model_file is None:
            return False

        try:
            import onnxruntime as ort

            pref = self.preferred_provider
            if pref is None and "fp16" in model_file.name.lower():
                pref = "DmlExecutionProvider"
            providers, _ = select_onnx_providers(
                preferred=pref,
                cache_dir=self.cache_dir,
            )
            # Never route unquantized FP16 BiRefNet through VitisAI unless explicitly requested
            if self.preferred_provider is None and "fp16" in model_file.name.lower():
                non_vitis = [
                    p
                    for p in providers
                    if (p[0] if isinstance(p, tuple) else p) != "VitisAIExecutionProvider"
                ]
                if non_vitis:
                    providers = non_vitis
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=providers,
            )
            inp = session.get_inputs()[0]
            raw_shape = list(inp.shape)
            h = int(raw_shape[2]) if len(raw_shape) >= 4 and isinstance(raw_shape[2], int) and raw_shape[2] > 0 else 1024
            w = int(raw_shape[3]) if len(raw_shape) >= 4 and isinstance(raw_shape[3], int) and raw_shape[3] > 0 else 1024

            self._session = session
            self._input_name = inp.name
            self._input_hw = (h, w)
            self._input_dtype = _ort_type_to_numpy(inp.type)
            active = session.get_providers()
            self._active_provider = active[0] if active else "CPUExecutionProvider"
            logger.info(
                "BiRefNet ONNX loaded: provider=%s input=%s (%dx%d)",
                self._active_provider,
                self._input_name,
                h,
                w,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed initializing BiRefNet ONNX (%s); using fallback.", exc)
            self._session = None
            return False

    def _run_birefnet(self, rgb: np.ndarray) -> np.ndarray:
        assert self._session is not None
        orig_h, orig_w = rgb.shape[:2]
        in_h, in_w = self._input_hw

        resized = _resize_rgb(rgb, in_w, in_h).astype(np.float32) / 255.0
        norm = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...], dtype=self._input_dtype)

        outputs = self._session.run(None, {self._input_name: tensor})
        logits = np.asarray(outputs[-1], dtype=np.float32)
        while logits.ndim > 2:
            logits = logits[0]

        # Apply sigmoid if logits extend outside [0, 1]
        if float(logits.min()) < -0.05 or float(logits.max()) > 1.05:
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        else:
            probs = np.clip(logits, 0.0, 1.0)

        if probs.shape != (orig_h, orig_w):
            probs = _resize_depth(probs, orig_w, orig_h)
        return np.ascontiguousarray(np.clip(probs, 0.0, 1.0), dtype=np.float32)

    def segment(
        self,
        image: np.ndarray | Image.Image,
        *,
        depth: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, str]:
        """Segment the foreground subject from ``image``.

        Returns:
            ``(alpha_mask, inference_ms, backend)`` where ``alpha_mask`` is a
            ``(H, W)`` float32 array in ``[0.0, 1.0]``.
        """
        rgb = to_rgb_uint8(image)
        t0 = time.perf_counter()

        with self._lock:
            if self._try_load_rmbg_cuda():
                try:
                    alpha = self._run_rmbg_cuda(rgb)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return alpha, round(elapsed_ms, 2), "rmbg-1.4:cuda"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("RMBG-1.4 CUDA inference failed (%s); trying ONNX/fallback.", exc)

            if self._try_load_onnx():
                try:
                    alpha = self._run_birefnet(rgb)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    provider = self._active_provider or "CPUExecutionProvider"
                    return alpha, round(elapsed_ms, 2), f"birefnet-onnx:{provider}"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("BiRefNet inference failed (%s); falling back.", exc)

        alpha, backend = _compute_saliency_fallback(rgb, depth=depth)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return alpha, round(elapsed_ms, 2), backend

    def unload(self) -> None:
        """Release neural segmentation weights and reclaim CUDA VRAM."""
        with self._lock:
            self._rmbg_model = None
            self._rmbg_device = None
            self._rmbg_init_attempted = False
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def get_status(self) -> dict[str, Any]:
        cached = resolve_cached_model_path("birefnet-onnx", self.models_dir)
        return {
            "onnx_enabled": self.use_onnx,
            "onnx_loaded": self._session is not None,
            "onnx_cached": cached is not None,
            "active_provider": self._active_provider,
            "fallback_available": True,
        }
