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


def _is_streamable_depth_pro(model: Any) -> bool:
    """Return True if ``model`` matches Hugging Face ``DepthProForDepthEstimation`` submodules."""
    dp_core = getattr(model, "depth_pro", None)
    enc = getattr(dp_core, "encoder", None) if dp_core is not None else None
    return bool(
        enc is not None
        and hasattr(enc, "patch_encoder")
        and hasattr(enc, "image_encoder")
        and hasattr(dp_core, "neck")
        and hasattr(model, "fusion_stage")
        and hasattr(model, "head")
    )


def _normalize_raw_depth_np(raw_np: np.ndarray, *, clip_outliers: bool) -> np.ndarray:
    """Clip extreme depth-pro disparity outliers if requested and normalize to [0, 1]."""
    if clip_outliers:
        finite = raw_np[np.isfinite(raw_np)]
        if finite.size > 0:
            p_lo = float(np.percentile(finite, 0.5))
            p_hi = float(np.percentile(finite, 99.5))
            if p_hi > p_lo + 1e-6:
                raw_np = np.clip(
                    np.nan_to_num(raw_np, nan=p_lo, posinf=p_hi, neginf=p_lo),
                    p_lo,
                    p_hi,
                )
    return normalize_depth(raw_np)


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
            if dev.startswith("cuda") and tier == "ultra" and _is_streamable_depth_pro(model):
                if amp_dtype in (torch.float16, torch.bfloat16):
                    model.to(device="cpu", dtype=amp_dtype)
                else:
                    model.to(device="cpu")
            elif dev.startswith("cuda") and amp_dtype in (torch.float16, torch.bfloat16):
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
        # Keep HuggingFace Depth Pro on CPU in BF16/FP16 when running on CUDA and stream
        # one submodule at a time to cut transient VRAM peak from ~6.3 GB to ~2.5-3.2 GB.
        if direct_amp and tier == "ultra" and _is_streamable_depth_pro(model):
            model.to(device="cpu", dtype=amp_dtype)
        elif direct_amp:
            model.to(device=dev, dtype=amp_dtype)
        else:
            model.to(device=dev)

        self._processor = processor
        self._model = model
        self._active_quality = tier
        self._active_model_id = repo_id

    def _run_depth_pro_streamed(
        self,
        pixel_values_cpu: Any,
        *,
        chunk_size: int = 5,
    ) -> tuple[Any, float | None]:
        """Execute Depth Pro via stage-wise GPU streaming + chunked ViT patch encoding."""
        import math
        import torch
        import torch.nn.functional as F
        from transformers.models.depth_pro import modeling_depth_pro as dp

        model = self._model
        dev = self._device
        dtype = self._amp_dtype
        assert model is not None and dev is not None and dtype is not None

        pe = model.depth_pro.encoder.patch_encoder
        ie = model.depth_pro.encoder.image_encoder
        neck = model.depth_pro.neck
        fusion = model.fusion_stage
        head = model.head
        use_fov = bool(getattr(model, "use_fov_model", False) and getattr(model, "fov_model", None) is not None)
        fov_m = getattr(model, "fov_model", None)

        pv = None
        features_for_fov = None
        pred_depth_cpu = None
        fov_deg: float | None = None

        try:
            free_vram_gb = 0.0
            try:
                free_b, _ = torch.cuda.mem_get_info()
                free_vram_gb = free_b / (1024.0**3)
            except Exception:
                pass
            eff_chunk = max(int(chunk_size), 8 if free_vram_gb >= 4.5 else 5)

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                pv = pixel_values_cpu.to(device=dev, dtype=dtype, non_blocking=True)

                # Stage 1: Patch encoder (35 patches processed in micro-batches of `eff_chunk`)
                pe.to(device=dev, dtype=dtype)
                bs, _nc, h, w = pv.shape
                if min(pe.scaled_images_ratios) * min(h, w) < pe.config.patch_size:
                    raise ValueError(
                        f"Image size {h}x{w} is too small for Depth Pro patch_size={pe.config.patch_size}"
                    )
                scaled = [
                    F.interpolate(pv, scale_factor=r, mode="bilinear", align_corners=False)
                    for r in pe.scaled_images_ratios
                ]
                for i in range(pe.n_scaled_images):
                    scaled[i] = dp.split_to_patches(
                        scaled[i],
                        patch_size=pe.config.patch_size,
                        overlap_ratio=pe.scaled_images_overlap_ratios[i],
                    )
                n_per = [len(item) for item in scaled]
                patches = torch.cat(scaled[::-1], dim=0)
                del scaled

                hook_indices = [hid + 1 for hid in pe.intermediate_hook_ids] if pe.n_intermediate_hooks > 0 else []
                last_chunks: list[Any] = []
                hook_chunks: list[list[Any]] = [[] for _ in hook_indices]
                for start in range(0, patches.shape[0], max(1, eff_chunk)):
                    end = min(start + max(1, eff_chunk), patches.shape[0])
                    enc = pe.model(patches[start:end], output_hidden_states=len(hook_indices) > 0)
                    last_chunks.append(enc[0])
                    if hook_indices:
                        hs_tuple = enc[2]
                        for hi, hidx in enumerate(hook_indices):
                            hook_chunks[hi].append(hs_tuple[hidx])
                    del enc
                del patches
                pe.to("cpu")

                all_last = torch.cat(last_chunks, dim=0)
                del last_chunks
                splits = torch.split_with_sizes(all_last, n_per[::-1])[::-1]
                del all_last

                exp_v = dp.torch_int(math.log2(w / pe.out_size))
                bh, bw = h // (2**exp_v), w // (2**exp_v)
                patch_feats: list[Any] = []
                for i in range(pe.n_scaled_images):
                    pad = dp.torch_int(pe.merge_padding_value * (1.0 / pe.scaled_images_ratios[i]))
                    patch_feats.append(
                        dp.reconstruct_feature_maps(
                            splits[i],
                            batch_size=bs,
                            padding=pad,
                            output_size=(bh * (2**i), bw * (2**i)),
                        )
                    )
                del splits
                for i in range(pe.n_intermediate_hooks):
                    hs_i = torch.cat(hook_chunks[i], dim=0)
                    hook_chunks[i].clear()
                    pad = dp.torch_int(pe.merge_padding_value * (1.0 / pe.scaled_images_ratios[-1]))
                    patch_feats.append(
                        dp.reconstruct_feature_maps(
                            hs_i,
                            batch_size=bs,
                            padding=pad,
                            output_size=(bh * (2 ** (pe.n_scaled_images - 1)), bw * (2 ** (pe.n_scaled_images - 1))),
                        )
                    )
                    del hs_i

                # Stage 2: Global image encoder
                ie.to(device=dev, dtype=dtype)
                img_enc = ie(pv, return_dict=True)
                ie.to("cpu")
                img_feat = img_enc.features if hasattr(img_enc, "features") else img_enc[1]
                del img_enc
                features = [img_feat, *patch_feats]
                del patch_feats

                # Stage 3: Neck & fusion in `dtype` -> float32 head (eliminates BF16 contour terracing without fusion VRAM spike)
                neck.to(device=dev, dtype=dtype)
                neck_feats = neck(features)
                neck.to("cpu")
                del features
                if use_fov:
                    features_for_fov = neck_feats[0].detach().to(device="cpu", dtype=dtype)
                else:
                    pv = None

                fusion.to(device=dev, dtype=dtype)
                fused = None
                for idx, layer in enumerate(fusion.intermediate):
                    hs = neck_feats[idx]
                    neck_feats[idx] = None
                    fused = layer(hs) if fused is None else layer(fused, hs)
                    del hs
                hs_last = neck_feats[-1]
                neck_feats[-1] = None
                fused = fusion.final(fused, hs_last)
                del hs_last, neck_feats
                fusion.to("cpu")

            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
                head.to(device=dev, dtype=torch.float32)
                pred_depth = head(fused.float())
                del fused
                pred_depth_cpu = pred_depth.detach().float().cpu()
                del pred_depth
                head.to("cpu")

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype):
                # Stage 4: Optional FOV prediction head
                if use_fov and fov_m is not None and pv is not None and features_for_fov is not None:
                    fov_m.to(device=dev, dtype=dtype)
                    fov_out = fov_m(
                        pixel_values=pv,
                        global_features=features_for_fov.to(device=dev, dtype=dtype),
                    )
                    fov_m.to("cpu")
                    try:
                        fv = float(fov_out.detach().float().cpu().reshape(-1)[0].item())
                        if np.isfinite(fv) and 20.0 <= fv <= 115.0:
                            fov_deg = round(fv, 2)
                    except Exception:
                        fov_deg = None
                    del fov_out
        finally:
            for mod in (pe, ie, neck, fusion, head, fov_m):
                if mod is not None:
                    try:
                        mod.to("cpu")
                    except Exception:
                        pass
            del pv, features_for_fov
            torch.cuda.empty_cache()

        return pred_depth_cpu, fov_deg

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
            is_depth_pro = (
                "depthpro" in self._active_model_id.lower()
                or "depthpro" in type(self._model).__name__.lower()
            )
            stream_depth_pro = bool(
                is_cuda
                and is_depth_pro
                and self._amp_dtype in (torch.float16, torch.bfloat16)
                and _is_streamable_depth_pro(self._model)
            )

            if stream_depth_pro:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred_cpu, est_fov_deg = self._run_depth_pro_streamed(inputs["pixel_values"])
                if pred_cpu.ndim == 3:
                    pred_cpu = pred_cpu.unsqueeze(1)
                elif pred_cpu.ndim == 2:
                    pred_cpu = pred_cpu.unsqueeze(0).unsqueeze(0)
                finite_mask = torch.isfinite(pred_cpu)
                pred_min = float(pred_cpu[finite_mask].min().item()) if bool(finite_mask.any()) else 0.0
                pred_max = float(pred_cpu[finite_mask].max().item()) if bool(finite_mask.any()) else 1.0
                resized_cpu = F.interpolate(
                    pred_cpu,
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                if pred_max > pred_min:
                    resized_cpu = resized_cpu.clamp(min=pred_min, max=pred_max)
                raw_np = resized_cpu.numpy()
                del inputs, pred_cpu, resized_cpu
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                depth_np = _normalize_raw_depth_np(raw_np, clip_outliers=True)
                return DepthResult(
                    depth=depth_np,
                    inference_ms=round(elapsed_ms, 2),
                    backend="pytorch-cuda-streamed",
                    model_id=self._active_model_id,
                    device=self._device_label,
                    input_shape=(orig_h, orig_w),
                    fov_deg=est_fov_deg,
                )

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
            depth_np = _normalize_raw_depth_np(raw_np, clip_outliers=is_depth_pro)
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
