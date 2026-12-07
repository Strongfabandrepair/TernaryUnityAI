"""Lightweight FastAPI edge worker designed for ``microdesktop`` (Beelink SER9).

Runs on port ``8091`` (avoiding port 8000) with a ~1-2 GB RAM footprint using
ONNX Runtime (VitisAI XDNA 2 NPU -> DirectML Radeon 890M -> CPU fallback).
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image

from .schemas import EdgeInferenceResponse
from .telemetry import HardwareTelemetryCollector


def _decode_upload_rgb(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc


def _extract_depth_array(result: Any) -> tuple[np.ndarray, float, str, str]:
    """Normalize DepthResult or raw array from ONNXDepthEstimator."""
    if hasattr(result, "depth"):
        depth = np.asarray(result.depth, dtype=np.float32)
        inference_ms = float(getattr(result, "inference_ms", 0.0))
        provider = str(
            getattr(result, "backend", None)
            or getattr(result, "device", None)
            or "CPUExecutionProvider"
        )
        model_id = str(getattr(result, "model_id", "depth-v2-small-onnx"))
        return depth, inference_ms, provider, model_id
    depth = np.asarray(result, dtype=np.float32)
    return depth, 0.0, "CPUExecutionProvider", "depth-v2-small-onnx"


def _extract_segment_result(result: Any) -> tuple[np.ndarray, float, str]:
    """Normalize output from ForegroundSegmenter."""
    if isinstance(result, tuple) and len(result) >= 3:
        return np.asarray(result[0], dtype=np.float32), float(result[1]), str(result[2])
    if hasattr(result, "mask"):
        return (
            np.asarray(result.mask, dtype=np.float32),
            float(getattr(result, "inference_ms", 0.0)),
            str(getattr(result, "backend", "edge-segmenter")),
        )
    return np.asarray(result, dtype=np.float32), 0.0, "edge-segmenter"


class EdgeWorkerState:
    """Lazy-loading runtime state for the lightweight edge node."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        api_key: str | None = None,
        depth_estimator: Any | None = None,
        segmenter: Any | None = None,
        npu_profile: str | None = None,
    ) -> None:
        self.models_dir = models_dir or Path(
            os.environ.get("TERNARY_MODELS_DIR", "models")
        )
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("TERNARY_EDGE_API_KEY") or None)
        )
        self.npu_profile = npu_profile or os.environ.get("TERNARY_NPU_PROFILE") or "auto"
        self.telemetry = HardwareTelemetryCollector()
        self._depth_estimator = depth_estimator
        self._depth_estimators: dict[str, Any] = {}
        if depth_estimator is not None:
            self._depth_estimators["default"] = depth_estimator
        self._segmenter = segmenter
        self._depth_lock = asyncio.Lock()
        try:
            import onnxruntime as ort

            has_vitis = "VitisAIExecutionProvider" in ort.get_available_providers()
        except Exception:
            has_vitis = False
        # When XDNA 2 NPU handles depth and Radeon 890M DirectML handles BiRefNet segmentation,
        # keep separate locks so both accelerators execute concurrently!
        uses_vitis_for_depth = has_vitis and str(self.npu_profile).lower() != "fp16_dml"
        self._segment_lock = asyncio.Lock() if uses_vitis_for_depth else self._depth_lock
        self.loaded_models: list[str] = []
        self.active_requests: int = 0
        self.jobs_completed: int = 0
        self.last_inference_ms: float | None = None

    def _get_or_init_depth_estimator(self, quality: str = "fast") -> Any:
        # Respect explicitly injected estimator (e.g., tests or custom runner)
        if "default" in self._depth_estimators:
            return self._depth_estimators["default"]

        # Select Base ONNX for Balanced tier when cached on microdesktop (INT8 XDNA2 or FP16),
        # otherwise fall back cleanly to Small ONNX.
        want_base = (quality or "").lower() == "balanced"
        base_candidates = (
            self.models_dir / "depth-v2-base-onnx-xdna2-a16w8" / "onnx" / "model_xdna2_a16w8.onnx",
            self.models_dir / "depth-v2-base-onnx-int8" / "onnx" / "model_quantized.onnx",
            self.models_dir / "depth-v2-base-onnx" / "onnx" / "model_fp16.onnx",
        )
        has_base = want_base and any(p.is_file() and p.stat().st_size > 1024 for p in base_candidates)
        model_key = "depth-v2-base-onnx" if has_base else "depth-v2-small-onnx"

        if model_key in self._depth_estimators:
            return self._depth_estimators[model_key]

        from ternary_ai.ai.depth_onnx import ONNXDepthEstimator

        try:
            est = ONNXDepthEstimator(
                model_key=model_key,
                models_dir=self.models_dir,
                npu_profile=self.npu_profile,
            )
        except TypeError:
            est = ONNXDepthEstimator()
        self._depth_estimators[model_key] = est
        self._depth_estimator = est
        model_label = getattr(est, "model_id", model_key)
        if str(model_label) not in self.loaded_models:
            self.loaded_models.append(str(model_label))
        return est

    def _get_or_init_segmenter(self) -> Any:
        if self._segmenter is not None:
            return self._segmenter
        from ternary_ai.ai.segmentation import ForegroundSegmenter

        try:
            self._segmenter = ForegroundSegmenter(models_dir=self.models_dir)
        except TypeError:
            self._segmenter = ForegroundSegmenter()
        if "foreground-segmenter" not in self.loaded_models:
            self.loaded_models.append("foreground-segmenter")
        return self._segmenter

    def active_provider(self) -> str | None:
        provs = [
            str(getattr(est, "active_provider", ""))
            for est in self._depth_estimators.values()
            if getattr(est, "active_provider", None)
        ]
        if "VitisAIExecutionProvider" in provs:
            return "VitisAIExecutionProvider"
        if provs:
            return provs[0]
        if self._depth_estimator is not None:
            prov = getattr(self._depth_estimator, "active_provider", None)
            if prov:
                return str(prov)
        return None


def create_edge_app(
    *,
    models_dir: Path | None = None,
    api_key: str | None = None,
    depth_estimator: Any | None = None,
    segmenter: Any | None = None,
    npu_profile: str | None = None,
) -> FastAPI:
    """Create the lightweight FastAPI app for the ``microdesktop`` edge worker."""
    state = EdgeWorkerState(
        models_dir=models_dir,
        api_key=api_key,
        depth_estimator=depth_estimator,
        segmenter=segmenter,
        npu_profile=npu_profile,
    )

    app = FastAPI(
        title="TernaryUnityAI Edge Worker",
        description="Lightweight ONNX NPU/DirectML edge inference worker (Beelink SER9)",
        version="2.3.0",
    )
    app.state.edge_state = state

    @app.on_event("startup")
    async def _prewarm_edge_models() -> None:
        # Pre-warm Base ONNX in the background only when running as a live edge service
        # (never inside pytest TestClient!).
        if depth_estimator is not None or os.environ.get("PYTEST_CURRENT_TEST"):
            return
        async def _warm() -> None:
            try:
                dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                for tier in ("fast", "balanced"):
                    async with state._depth_lock:
                        est = await asyncio.to_thread(state._get_or_init_depth_estimator, tier)
                        await asyncio.to_thread(est.estimate, dummy)
            except Exception:
                pass
        asyncio.create_task(_warm())

    def verify_api_key(
        x_ternary_key: str | None = Header(default=None, alias="X-Ternary-Key"),
    ) -> None:
        if state.api_key and x_ternary_key != state.api_key:
            raise HTTPException(
                status_code=401, detail="Invalid or missing X-Ternary-Key header"
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        from ternary_ai.ai.xdna2_npu import detect_xdna2_environment, get_xdna2_profile

        metrics = state.telemetry.collect(
            include_gpu=False,
            loaded_models=state.loaded_models,
            active_onnx_provider=state.active_provider(),
        )
        xdna_env = detect_xdna2_environment()
        resolved_prof = get_xdna2_profile(state.npu_profile)
        data = metrics.model_dump()
        data["status"] = "ok"
        data["role"] = "edge"
        data["auth_enabled"] = bool(state.api_key)
        data["active_requests"] = state.active_requests
        data["jobs_completed"] = state.jobs_completed
        data["last_inference_ms"] = state.last_inference_ms
        data["npu_profile"] = resolved_prof.name
        data["xdna2_ready"] = bool(xdna_env.get("xdna2_ready", False))
        data["vitisai_available"] = bool(xdna_env.get("vitisai_provider_available", False))
        data["ryzen_ai_install_path"] = xdna_env.get("ryzen_ai_install_path")
        data["supported_npu_profiles"] = xdna_env.get("supported_profiles", [])
        return data

    @app.post(
        "/edge/v1/depth",
        response_model=EdgeInferenceResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def edge_depth(
        file: UploadFile = File(...),
        quality: str = Form(default="fast"),
        ternary_compress: bool = Form(default=False),
        ternary_ecc: bool = Form(default=False),
        stream_mode: str = Form(default="legacy"),
    ) -> EdgeInferenceResponse:
        raw = await file.read()
        rgb = _decode_upload_rgb(raw)

        state.active_requests += 1
        try:
            async with state._depth_lock:
                t0 = time.perf_counter()
                estimator = await asyncio.to_thread(
                    state._get_or_init_depth_estimator, quality
                )
                result = await asyncio.to_thread(estimator.estimate, rgb)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            state.active_requests = max(0, state.active_requests - 1)
            state.jobs_completed += 1
            state.last_inference_ms = round(elapsed_ms, 2) if "elapsed_ms" in locals() else None

        depth, est_ms, provider, model_id = _extract_depth_array(result)
        if est_ms <= 0:
            est_ms = elapsed_ms
        if getattr(estimator, "active_provider", None):
            provider = str(estimator.active_provider)

        h, w = int(depth.shape[0]), int(depth.shape[1])
        metrics = state.telemetry.collect(
            include_gpu=False,
            loaded_models=state.loaded_models,
            active_onnx_provider=provider,
        )

        if ternary_compress:
            if str(stream_mode).lower() == "hybrid":
                from ternary_ai.ternary_core.quantizer import encode_depth_hybrid_stream

                encoded = await asyncio.to_thread(
                    encode_depth_hybrid_stream, depth, use_ecc=ternary_ecc
                )
                payload_b64 = str(encoded["payload_b64"])
                ternary_meta = {k: v for k, v in encoded.items() if k != "payload_b64"}
                return EdgeInferenceResponse(
                    task="depth",
                    node_hostname=metrics.hostname,
                    provider=provider,
                    model_id=model_id,
                    inference_ms=round(est_ms, 2),
                    width=w,
                    height=h,
                    encoding="hybrid_f16_ternary",
                    payload_b64=payload_b64,
                    ternary_meta=ternary_meta,
                )

            from ternary_ai.ternary_core.quantizer import encode_depth_ternary

            encoded = await asyncio.to_thread(
                encode_depth_ternary, depth, use_ecc=ternary_ecc
            )
            payload_b64 = str(encoded["payload_b64"])
            ternary_meta = {k: v for k, v in encoded.items() if k != "payload_b64"}
            return EdgeInferenceResponse(
                task="depth",
                node_hostname=metrics.hostname,
                provider=provider,
                model_id=model_id,
                inference_ms=round(est_ms, 2),
                width=w,
                height=h,
                encoding="ternary_5trit",
                payload_b64=payload_b64,
                ternary_meta=ternary_meta,
            )

        depth_f16 = np.clip(depth, 0.0, 1.0).astype(np.float16)
        payload_b64 = base64.b64encode(depth_f16.tobytes()).decode("ascii")
        return EdgeInferenceResponse(
            task="depth",
            node_hostname=metrics.hostname,
            provider=provider,
            model_id=model_id,
            inference_ms=round(est_ms, 2),
            width=w,
            height=h,
            encoding="float16_b64",
            payload_b64=payload_b64,
            ternary_meta=None,
        )

    @app.post(
        "/edge/v1/segment",
        response_model=EdgeInferenceResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def edge_segment(
        file: UploadFile = File(...),
    ) -> EdgeInferenceResponse:
        raw = await file.read()
        rgb = _decode_upload_rgb(raw)

        state.active_requests += 1
        try:
            async with state._segment_lock:
                t0 = time.perf_counter()
                segmenter = await asyncio.to_thread(state._get_or_init_segmenter)
                if hasattr(segmenter, "segment"):
                    res = await asyncio.to_thread(segmenter.segment, rgb)
                else:
                    res = await asyncio.to_thread(segmenter, rgb)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            state.active_requests = max(0, state.active_requests - 1)
            state.jobs_completed += 1
            state.last_inference_ms = round(elapsed_ms, 2) if "elapsed_ms" in locals() else None

        alpha, est_ms, backend = _extract_segment_result(res)
        if est_ms <= 0:
            est_ms = elapsed_ms

        h, w = int(alpha.shape[0]), int(alpha.shape[1])
        mask_u8 = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
        payload_b64 = base64.b64encode(mask_u8.tobytes()).decode("ascii")
        metrics = state.telemetry.collect(
            include_gpu=False,
            loaded_models=state.loaded_models,
            active_onnx_provider=state.active_provider(),
        )

        return EdgeInferenceResponse(
            task="segment",
            node_hostname=metrics.hostname,
            provider=backend,
            model_id="birefnet-or-saliency",
            inference_ms=round(est_ms, 2),
            width=w,
            height=h,
            encoding="uint8_b64",
            payload_b64=payload_b64,
            ternary_meta=None,
        )

    return app
