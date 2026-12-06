"""PyTorch / Transformers GPU Depth Estimation (RTX 5070 CUDA + CPU fallback).

Supports Depth Anything V2 Small / Base / Large via Hugging Face ``transformers``
with lazy tier loading, BF16/FP16 autocast under ``torch.inference_mode()``, and
explicit VRAM cleanup when switching quality tiers.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ternary_ai.ai.models import (
    QUALITY_TO_HF_MODEL,
    default_models_dir,
    get_model_spec,
    resolve_cached_model_path,
)

logger = logging.getLogger(__name__)


@dataclass
class DepthResult:
    """Standardized output from any depth estimator (GPU PyTorch or Edge ONNX).

    ``depth`` is a 2D ``float32`` array of shape ``(H, W)`` normalized to ``[0, 1]``
    using the Depth Anything V2 disparity convention (``1.0`` = closest foreground,
    ``0.0`` = farthest background).
    """

    depth: np.ndarray
    inference_ms: float
    backend: str
    model_id: str
    device: str
    input_shape: tuple[int, int]
    fov_deg: float | None = None


def to_rgb_uint8(image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert a PIL Image or NumPy image into a contiguous RGB uint8 array ``(H, W, 3)``."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 2D or 3-channel RGB image, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size else 1.0
        scale = 255.0 if max_val <= 1.0 + 1e-3 else 1.0
        arr = np.clip(np.nan_to_num(arr, nan=0.0) * scale, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def normalize_depth(raw_depth: np.ndarray) -> np.ndarray:
    """Normalize a 2D raw depth/disparity map to contiguous ``float32`` in ``[0.0, 1.0]``."""
    depth = np.asarray(raw_depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = np.squeeze(depth, axis=0)
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth map after squeeze, got shape {depth.shape}")

    if not np.all(np.isfinite(depth)):
        finite_mask = np.isfinite(depth)
        fill = float(np.median(depth[finite_mask])) if np.any(finite_mask) else 0.0
        depth = np.where(finite_mask, depth, fill)

    d_min = float(depth.min()) if depth.size else 0.0
    d_max = float(depth.max()) if depth.size else 0.0
    span = d_max - d_min
    if span < 1e-6:
        return np.zeros(depth.shape, dtype=np.float32)

    normalized = (depth - d_min) / span
    return np.ascontiguousarray(np.clip(normalized, 0.0, 1.0), dtype=np.float32)


class GPUDepthEstimator:
    """Hugging Face Depth Anything V2 estimator targeting RTX 5070 CUDA with CPU fallback.

    Quality tiers:
      - ``"fast"``     -> ``depth-anything/Depth-Anything-V2-Small-hf``
      - ``"balanced"`` -> ``depth-anything/Depth-Anything-V2-Base-hf``
      - ``"high"``     -> ``depth-anything/Depth-Anything-V2-Large-hf``

    Models are loaded lazily on first use. Switching quality tiers frees the
    previous model and runs ``torch.cuda.empty_cache()`` to keep VRAM usage low.
    """

    def __init__(
        self,
        models_dir: Path | str | None = None,
        *,
        device: str | None = None,
        dtype: str = "auto",
        default_quality: str = "balanced",
        local_files_only: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else default_models_dir()
        self._requested_device = device
        self._requested_dtype = dtype
        self.default_quality = default_quality
        self.local_files_only = local_files_only

        self._lock = threading.Lock()
        self._device: str | None = None
        self._device_label: str | None = None
        self._amp_dtype: Any = None
        self._active_quality: str | None = None
        self._active_model_id: str | None = None
        self._processor: Any = None
        self._model: Any = None
        self._cpu_cache: dict[str, tuple[Any, Any, str]] = {}

    @property
    def active_quality(self) -> str | None:
        return self._active_quality

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def _resolve_device_and_dtype(self) -> tuple[str, str, Any]:
        import torch

        if self._requested_device:
            req = self._requested_device.lower()
            if req.startswith("cuda") and not torch.cuda.is_available():
                logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", req)
                dev = "cpu"
            else:
                dev = self._requested_device
        else:
            dev = "cuda" if torch.cuda.is_available() else "cpu"

        if dev.startswith("cuda"):
            idx = 0
            if ":" in dev:
                try:
                    idx = int(dev.split(":", 1)[1])
                except ValueError:
                    idx = 0
            gpu_name = torch.cuda.get_device_name(idx)
            label = f"cuda:{idx} ({gpu_name})"
            if self._requested_dtype == "fp32":
                amp_dtype = torch.float32
            elif self._requested_dtype == "fp16":
                amp_dtype = torch.float16
            elif self._requested_dtype == "bf16":
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = (
                    torch.bfloat16
                    if getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                    else torch.float16
                )
        else:
            label = "cpu"
            amp_dtype = torch.float32

        self._device = dev
        self._device_label = label
        self._amp_dtype = amp_dtype
        return dev, label, amp_dtype

    @property
    def device(self) -> str:
        if self._device is None:
            self._resolve_device_and_dtype()
        assert self._device is not None
        return self._device

    @property
    def device_label(self) -> str:
        if self._device_label is None:
            self._resolve_device_and_dtype()
        assert self._device_label is not None
        return self._device_label

    def offload_to_cpu(self) -> None:
        """Move active model weights to CPU RAM cache and release CUDA VRAM."""
        with self._lock:
            self._offload_unlocked()

    def _offload_unlocked(self) -> None:
        if self._model is not None and self._processor is not None and self._active_quality is not None:
            try:
                self._model.to("cpu")
            except Exception:  # noqa: BLE001
                self._unload_unlocked()
                return
            tier_key = self._active_quality
            self._cpu_cache[tier_key] = (
                self._model,
                self._processor,
                self._active_model_id or "",
            )
            while len(self._cpu_cache) > 2:
                oldest_key = next(iter(self._cpu_cache))
                if oldest_key != tier_key:
                    self._cpu_cache.pop(oldest_key, None)
                else:
                    break
            self._model = None
            self._processor = None
            self._active_quality = None
            self._active_model_id = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            return
        self._unload_unlocked()

    def unload(self) -> None:
        """Release active model weights from GPU/CPU memory and clear CUDA cache."""
        with self._lock:
            self._cpu_cache.clear()
            self._unload_unlocked()

    def _unload_unlocked(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:  # noqa: BLE001
                pass
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        self._active_quality = None
        self._active_model_id = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _resolve_model_source(self, quality: str) -> tuple[str, str]:
        tier = quality.lower()
        if tier not in QUALITY_TO_HF_MODEL:
            valid = ", ".join(sorted(QUALITY_TO_HF_MODEL.keys()))
            raise ValueError(f"Invalid quality tier {quality!r}. Choose from: {valid}")
        model_key = QUALITY_TO_HF_MODEL[tier]
        spec = get_model_spec(model_key)
        cached = resolve_cached_model_path(model_key, self.models_dir)
        if cached is not None:
            return str(cached), spec.repo_id
        # Also check the standard Hugging Face Hub cache so models downloaded via
        # huggingface-cli / snapshot_download load immediately with zero duplicate downloads.
        try:
            from huggingface_hub import snapshot_download

            hf_snap = snapshot_download(spec.repo_id, local_files_only=True)
            if hf_snap and Path(hf_snap).is_dir():
                return str(hf_snap), spec.repo_id
        except Exception:
            pass
        return spec.repo_id, spec.repo_id

    def _ensure_loaded(self, quality: str) -> None:
        tier = quality.lower()
        if self._model is not None and self._processor is not None and self._active_quality == tier:
            return

        # Stash previous tier in CPU RAM instead of destroying weights from disk
        if self._model is not None:
            logger.info(
                "Switching GPUDepthEstimator tier %s -> %s; offloading previous tier to CPU RAM.",
                self._active_quality,
                tier,
            )
            self._offload_unlocked()

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev, label, amp_dtype = self._resolve_device_and_dtype()

        if tier in self._cpu_cache:
            model, processor, repo_id = self._cpu_cache.pop(tier)
            if dev.startswith("cuda") and amp_dtype in (torch.float16, torch.bfloat16):
                model.to(device=dev, dtype=amp_dtype)
            else:
                model.to(device=dev)
            model.eval()
            self._processor = processor
            self._model = model
            self._active_quality = tier
            self._active_model_id = repo_id
            return

        source, repo_id = self._resolve_model_source(tier)
        logger.info("Loading %s (%s) on %s [%s]", tier, source, label, amp_dtype)

        load_kwargs: dict[str, Any] = {
            "cache_dir": str(self.models_dir / "hf_cache"),
            "local_files_only": self.local_files_only,
        }
        # Prefer TorchVision-accelerated fast image processors (eliminates slow-processor warnings
        # and speeds up preprocessing on RTX 5070 / PyTorch CUDA) with graceful fallback.
        try:
            processor = AutoImageProcessor.from_pretrained(source, use_fast=True, **load_kwargs)
        except TypeError:
            processor = AutoImageProcessor.from_pretrained(source, **load_kwargs)
        model_kwargs = dict(load_kwargs)
        direct_amp = dev.startswith("cuda") and amp_dtype in (torch.float16, torch.bfloat16)
        if direct_amp:
            model_kwargs["low_cpu_mem_usage"] = True
            try:
                model = AutoModelForDepthEstimation.from_pretrained(
                    source, dtype=amp_dtype, **model_kwargs
                )
            except TypeError:
                model = AutoModelForDepthEstimation.from_pretrained(
                    source, torch_dtype=amp_dtype, **model_kwargs
                )
        else:
            model = AutoModelForDepthEstimation.from_pretrained(source, **model_kwargs)
        model.eval()
        if direct_amp:
            model.to(device=dev, dtype=amp_dtype)
        else:
            model.to(device=dev)

        self._processor = processor
        self._model = model
        self._active_quality = tier
        self._active_model_id = repo_id

    def estimate(
        self,
        image: np.ndarray | Image.Image,
        *,
        quality: str | None = None,
    ) -> DepthResult:
        """Estimate a normalized ``[0, 1]`` float32 depth map from an RGB image."""
        import torch
        import torch.nn.functional as F

        rgb = to_rgb_uint8(image)
        orig_h, orig_w = rgb.shape[:2]
        tier = (quality or self.default_quality).lower()
        pil_img = Image.fromarray(rgb, mode="RGB")

        with self._lock:
            self._ensure_loaded(tier)
            assert self._processor is not None
            assert self._model is not None
            assert self._device is not None
            assert self._device_label is not None
            assert self._active_model_id is not None

            is_cuda = self._device.startswith("cuda")
            inputs = self._processor(images=pil_img, return_tensors="pt")
            use_amp = bool(is_cuda and self._amp_dtype in (torch.float16, torch.bfloat16))
            inputs = {
                k: (
                    v.to(device=self._device, dtype=self._amp_dtype)
                    if use_amp and hasattr(v, "is_floating_point") and v.is_floating_point()
                    else v.to(self._device)
                )
                for k, v in inputs.items()
            }

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                if is_cuda and self._amp_dtype in (torch.float16, torch.bfloat16):
                    with torch.amp.autocast("cuda", dtype=self._amp_dtype):
                        outputs = self._model(**inputs)
                else:
                    outputs = self._model(**inputs)

                predicted_depth = outputs.predicted_depth
                if predicted_depth.ndim == 3:
                    predicted_depth = predicted_depth.unsqueeze(1)
                elif predicted_depth.ndim == 2:
                    predicted_depth = predicted_depth.unsqueeze(0).unsqueeze(0)

                # NOTE: Both Depth Anything V2 and HuggingFace DepthProForDepthEstimation
                # emit inverse-depth disparity (larger = nearer) directly in outputs.predicted_depth
                # (DepthPro only converts to meters inside processor.post_process_depth_estimation).
                # Do NOT invert predicted_depth again, or foreground/background depth reverses!
                is_depth_pro = (
                    "depthpro" in self._active_model_id.lower()
                    or "depthpro" in type(self._model).__name__.lower()
                )
                pred_f = predicted_depth.float()
                finite_mask = torch.isfinite(pred_f)
                pred_min = float(pred_f[finite_mask].min().item()) if bool(finite_mask.any()) else 0.0
                pred_max = float(pred_f[finite_mask].max().item()) if bool(finite_mask.any()) else 1.0

                interp_mode = "bilinear" if is_depth_pro else "bicubic"
                resized = F.interpolate(
                    pred_f,
                    size=(orig_h, orig_w),
                    mode=interp_mode,
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                if pred_max > pred_min:
                    resized = resized.clamp(min=pred_min, max=pred_max)

                # Extract optional camera FOV predicted by Apple Depth Pro
                est_fov_deg: float | None = None
                fov_attr = getattr(outputs, "field_of_view", None)
                if fov_attr is not None:
                    try:
                        fv = float(fov_attr.detach().float().cpu().reshape(-1)[0].item())
                        if np.isfinite(fv) and 20.0 <= fv <= 115.0:
                            est_fov_deg = round(fv, 2)
                    except Exception:
                        est_fov_deg = None

            if is_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            raw_np = resized.detach().cpu().numpy()
            del inputs, outputs, predicted_depth, pred_f, resized
            if is_cuda and is_depth_pro:
                torch.cuda.empty_cache()
            if is_depth_pro:
                # Clip extreme 0.5–99.5% disparity outliers without reversing near/far polarity
                finite = raw_np[np.isfinite(raw_np)]
                if finite.size > 0:
                    p_lo = float(np.percentile(finite, 0.5))
                    p_hi = float(np.percentile(finite, 99.5))
                    if p_hi > p_lo + 1e-6:
                        raw_np = np.clip(np.nan_to_num(raw_np, nan=p_lo, posinf=p_hi, neginf=p_lo), p_lo, p_hi)
            depth_np = normalize_depth(raw_np)
            backend = "pytorch-cuda" if is_cuda else "pytorch-cpu"
            return DepthResult(
                depth=depth_np,
                inference_ms=round(elapsed_ms, 2),
                backend=backend,
                model_id=self._active_model_id,
                device=self._device_label,
                input_shape=(orig_h, orig_w),
                fov_deg=est_fov_deg,
            )

    def get_status(self) -> dict[str, Any]:
        """Return diagnostic runtime status without forcing a model download."""
        dev = self.device
        return {
            "loaded": self.is_loaded,
            "active_quality": self._active_quality,
            "active_model_id": self._active_model_id,
            "device": dev,
            "device_label": self.device_label,
            "amp_dtype": str(self._amp_dtype) if self._amp_dtype is not None else None,
            "default_quality": self.default_quality,
        }
