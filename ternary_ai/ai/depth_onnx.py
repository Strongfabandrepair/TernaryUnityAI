"""ONNX Runtime Depth Estimation for Edge NPU / DirectML / CUDA / CPU.

Targets ``onnx-community/depth-anything-v2-small`` (and compatible ONNX depth
models) with automatic Execution Provider priority:

1. ``VitisAIExecutionProvider`` (AMD Ryzen AI XDNA 2 NPU, disk-cached)
2. ``DmlExecutionProvider``     (AMD Radeon 890M iGPU / Windows DirectML)
3. ``CUDAExecutionProvider``    (NVIDIA CUDA)
4. ``CPUExecutionProvider``     (Universal CPU fallback)
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ternary_ai.ai.depth_gpu import DepthResult, normalize_depth, to_rgb_uint8
from ternary_ai.ai.models import default_models_dir, ensure_model, get_model_spec, resolve_cached_model_path
from ternary_ai.ai.xdna2_npu import (
    XDNA2QuantProfile,
    apply_xdna2_session_options,
    build_vitisai_provider_options,
    detect_xdna2_environment,
    get_xdna2_profile,
)

logger = logging.getLogger(__name__)

PROVIDER_PRIORITY: tuple[str, ...] = (
    "VitisAIExecutionProvider",
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _provider_backend_tag(provider: str) -> str:
    mapping = {
        "VitisAIExecutionProvider": "onnx-vitisai",
        "DmlExecutionProvider": "onnx-directml",
        "CUDAExecutionProvider": "onnx-cuda",
        "CPUExecutionProvider": "onnx-cpu",
    }
    return mapping.get(provider, f"onnx-{provider.lower()}")


def select_onnx_providers(
    preferred: str | None = None,
    cache_dir: Path | str | None = None,
    *,
    xdna2_profile: str | None = None,
    vaip_config_path: Path | str | None = None,
    model_key: str = "depth-v2-small-onnx",
) -> tuple[list[Any], list[str]]:
    """Build an ordered ONNX Runtime provider list based on available hardware.

    Returns ``(providers_for_session, available_provider_names)`` where VitisAI
    entries include XDNA 2 ``config_file``, ``cacheDir``, ``cacheKey``, and ``target``
    options so XDNA 2 NPU compilation is persisted per quantization profile.
    """
    import onnxruntime as ort

    available = list(ort.get_available_providers())
    ordered_names: list[str] = []

    if preferred:
        if preferred in available:
            ordered_names.append(preferred)
        else:
            logger.warning(
                "Requested ONNX provider %r is not available (available=%s); auto-selecting.",
                preferred,
                available,
            )

    for prov in PROVIDER_PRIORITY:
        if prov in available and prov not in ordered_names:
            ordered_names.append(prov)

    if not ordered_names:
        ordered_names = ["CPUExecutionProvider"]

    vitis_cache = Path(cache_dir) if cache_dir is not None else default_models_dir() / ".vitisai_cache"

    providers: list[Any] = []
    for name in ordered_names:
        if name == "VitisAIExecutionProvider":
            vitis_opts = build_vitisai_provider_options(
                vitis_cache,
                profile_name=xdna2_profile or "xdna2_int8_a16w8",
                vaip_config_path=vaip_config_path,
                model_key=model_key,
            )
            providers.append(("VitisAIExecutionProvider", vitis_opts))
        elif name == "DmlExecutionProvider":
            providers.append(("DmlExecutionProvider", {"device_id": 0}))
        else:
            providers.append(name)

    return providers, available


def _resize_rgb(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    except ImportError:
        pil = Image.fromarray(rgb, mode="RGB").resize(
            (target_w, target_h), resample=Image.Resampling.BICUBIC
        )
        return np.asarray(pil, dtype=np.uint8)


def _resize_depth(depth: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(depth.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    except ImportError:
        pil = Image.fromarray(depth.astype(np.float32), mode="F").resize(
            (target_w, target_h), resample=Image.Resampling.BICUBIC
        )
        return np.asarray(pil, dtype=np.float32)


def _ort_type_to_numpy(ort_type: str) -> np.dtype[Any]:
    if ort_type == "tensor(float16)":
        return np.dtype(np.float16)
    if ort_type == "tensor(double)":
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def _is_xdna2_compatible_model(model_path: Path, model_key: str) -> bool:
    """Return True if the resolved ONNX file/key is quantized or explicitly prepared for XDNA 2 NPU."""
    name_low = f"{model_key} {model_path.name}".lower()
    if "fp16" in name_low:
        return False
    return any(tok in name_low for tok in ("int8", "quantized", "xdna2", "a16w8", "a8w8", "bf16"))


def _resolve_family_candidate_keys(model_key: str, profile: XDNA2QuantProfile) -> list[str]:
    """Build candidate cache keys preserving the requested model family (e.g. Base vs Small)."""
    if "base" in model_key.lower() and "base" not in profile.model_key.lower():
        if profile.name == "xdna2_int8_a16w8":
            return ["depth-v2-base-onnx-xdna2-a16w8", "depth-v2-base-onnx-int8", model_key]
        if profile.name == "xdna2_int8_a8w8":
            return ["depth-v2-base-onnx-int8", model_key]
        return [model_key]
    return [profile.model_key, *profile.fallback_model_keys, model_key]


class ONNXDepthEstimator:
    """Edge-ready Depth Anything V2 Small estimator backed by ONNX Runtime.

    Dynamically inspects the ONNX graph's input tensor name, dimensions, and
    precision (FP32 / FP16) rather than hardcoding input shapes.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        model_key: str = "depth-v2-small-onnx",
        models_dir: Path | str | None = None,
        preferred_provider: str | None = None,
        cache_dir: Path | str | None = None,
        fallback_input_size: tuple[int, int] = (518, 518),
        npu_profile: str | None = None,
        vaip_config_path: Path | str | None = None,
    ) -> None:
        self._explicit_model_path = Path(model_path) if model_path is not None else None
        self.model_key = model_key
        self.models_dir = Path(models_dir) if models_dir is not None else default_models_dir()
        self.preferred_provider = preferred_provider
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.models_dir / ".vitisai_cache"
        self.fallback_input_size = fallback_input_size
        self.npu_profile_name = npu_profile or "auto"
        self.vaip_config_path = Path(vaip_config_path) if vaip_config_path is not None else None
        self._resolved_profile: XDNA2QuantProfile | None = None

        self._lock = threading.Lock()
        self._session: Any = None
        self._resolved_model_path: Path | None = None
        self._input_name: str = "pixel_values"
        self._input_hw: tuple[int, int] = fallback_input_size
        self._input_dtype: np.dtype[Any] = np.dtype(np.float32)
        self._active_provider: str | None = None
        self._available_providers: list[str] | None = None

    @property
    def available_providers(self) -> list[str]:
        if self._available_providers is None:
            try:
                import onnxruntime as ort

                self._available_providers = list(ort.get_available_providers())
            except ImportError:
                self._available_providers = []
        return list(self._available_providers)

    @property
    def active_provider(self) -> str:
        if self._active_provider is not None:
            return self._active_provider
        avail = self.available_providers
        if self.preferred_provider and self.preferred_provider in avail:
            return self.preferred_provider
        for prov in PROVIDER_PRIORITY:
            if prov in avail:
                return prov
        return "CPUExecutionProvider"

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_hw

    @property
    def model_id(self) -> str:
        if self._explicit_model_path is not None:
            return self._explicit_model_path.name
        try:
            spec = get_model_spec(self.model_key)
            if self._resolved_model_path is not None:
                return f"{spec.repo_id}/onnx/{self._resolved_model_path.name}"
            return f"{spec.repo_id}/{spec.filename}" if spec.filename else spec.repo_id
        except KeyError:
            return self.model_key

    def _resolve_input_hw(self, raw_shape: list[Any]) -> tuple[int, int]:
        """Extract ``(height, width)`` dynamically from ONNX input shape metadata."""
        default_h, default_w = self.fallback_input_size
        if len(raw_shape) >= 4:
            h_dim, w_dim = raw_shape[2], raw_shape[3]
            h = int(h_dim) if isinstance(h_dim, int) and h_dim > 0 else default_h
            w = int(w_dim) if isinstance(w_dim, int) and w_dim > 0 else default_w
            return (h, w)
        if len(raw_shape) == 3:
            h_dim, w_dim = raw_shape[1], raw_shape[2]
            h = int(h_dim) if isinstance(h_dim, int) and h_dim > 0 else default_h
            w = int(w_dim) if isinstance(w_dim, int) and w_dim > 0 else default_w
            return (h, w)
        return (default_h, default_w)

    def _ensure_session(self) -> None:
        if self._session is not None:
            return

        import onnxruntime as ort

        profile = get_xdna2_profile(self.npu_profile_name)
        self._resolved_profile = profile

        if self._explicit_model_path is not None:
            if not self._explicit_model_path.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {self._explicit_model_path}")
            model_file = self._explicit_model_path
        else:
            # Prefer a cached model matching the requested model family + XDNA 2 profile
            model_file = None
            candidate_keys = _resolve_family_candidate_keys(self.model_key, profile)
            for ck in candidate_keys:
                try:
                    cached = resolve_cached_model_path(ck, self.models_dir)
                except KeyError:
                    cached = None
                if cached is not None:
                    model_file = cached
                    break
            if model_file is None:
                model_file = ensure_model(self.model_key, self.models_dir)

        effective_pref = self.preferred_provider
        is_xdna2_ready_model = _is_xdna2_compatible_model(model_file, self.model_key)

        providers, available = select_onnx_providers(
            preferred=effective_pref,
            cache_dir=self.cache_dir,
            xdna2_profile=profile.name,
            vaip_config_path=self.vaip_config_path,
            model_key=self.model_key,
        )
        # If the selected ONNX graph is unquantized FP16/FP32 and user didn't force VitisAI,
        # avoid sending unquantized FP16 graphs through VAIP when DirectML is available.
        if effective_pref is None and not is_xdna2_ready_model and "DmlExecutionProvider" in available:
            providers = [
                p
                for p in providers
                if (p[0] if isinstance(p, tuple) else p) != "VitisAIExecutionProvider"
            ]
        self._available_providers = available

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        will_try_vitis = any(
            (p[0] if isinstance(p, tuple) else p) == "VitisAIExecutionProvider"
            for p in providers
        )
        if will_try_vitis:
            apply_xdna2_session_options(sess_opts, profile)

        logger.info("Loading ONNX depth session %s with providers=%s (profile=%s)", model_file, providers, profile.name)
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=providers,
            )
        except Exception as exc:
            non_vitis = [
                p
                for p in providers
                if (p[0] if isinstance(p, tuple) else p) != "VitisAIExecutionProvider"
            ]
            if will_try_vitis and non_vitis:
                logger.warning(
                    "VitisAIExecutionProvider init failed for %s (%s); falling back to %s.",
                    model_file.name,
                    exc,
                    non_vitis,
                )
                fallback_opts = ort.SessionOptions()
                fallback_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(
                    str(model_file),
                    sess_options=fallback_opts,
                    providers=non_vitis,
                )
            else:
                raise

        inp = session.get_inputs()[0]
        self._session = session
        self._resolved_model_path = model_file
        self._input_name = inp.name
        self._input_hw = self._resolve_input_hw(list(inp.shape))
        self._input_dtype = _ort_type_to_numpy(inp.type)
        active = session.get_providers()
        self._active_provider = active[0] if active else "CPUExecutionProvider"

        logger.info(
            "ONNXDepthEstimator ready: provider=%s input=%s shape=%s dtype=%s",
            self._active_provider,
            self._input_name,
            self._input_hw,
            self._input_dtype,
        )

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """Resize RGB uint8 image to session input size and normalize to NCHW tensor."""
        in_h, in_w = self._input_hw
        resized = _resize_rgb(rgb, in_w, in_h).astype(np.float32) / 255.0
        norm = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
        nchw = np.transpose(norm, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw, dtype=self._input_dtype)

    def estimate(self, image: np.ndarray | Image.Image) -> DepthResult:
        """Run ONNX depth estimation on an RGB image and return a ``DepthResult``."""
        rgb = to_rgb_uint8(image)
        orig_h, orig_w = rgb.shape[:2]

        with self._lock:
            self._ensure_session()
            assert self._session is not None
            assert self._active_provider is not None

            tensor = self.preprocess(rgb)
            t0 = time.perf_counter()
            outputs = self._session.run(None, {self._input_name: tensor})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw = np.asarray(outputs[0], dtype=np.float32)
        while raw.ndim > 2:
            raw = raw[0]

        if raw.shape != (orig_h, orig_w):
            raw = _resize_depth(raw, orig_w, orig_h)

        depth = normalize_depth(raw)
        return DepthResult(
            depth=depth,
            inference_ms=round(elapsed_ms, 2),
            backend=_provider_backend_tag(self._active_provider),
            model_id=self.model_id,
            device=self._active_provider,
            input_shape=(orig_h, orig_w),
        )

    def get_status(self) -> dict[str, Any]:
        """Return runtime diagnostics without forcing a model download."""
        prof = self._resolved_profile or get_xdna2_profile(self.npu_profile_name)
        return {
            "loaded": self.is_loaded,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "active_provider": self.active_provider,
            "available_providers": self.available_providers,
            "input_size": list(self._input_hw),
            "npu_profile": prof.name,
            "xdna2": detect_xdna2_environment(),
        }
