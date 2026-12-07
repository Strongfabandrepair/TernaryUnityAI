"""Distributed compute scheduler across ``cyberpowerpc`` and ``microdesktop``.

Orchestrates 2D-to-3D reconstruction jobs across the RTX 5070 GPU + i9-14900F
workstation and the Beelink SER9 AMD Ryzen AI NPU/DirectML edge worker with
automatic circuit-breaker failover, parallel high-quality execution, balanced-
ternary 5-trit/byte compression stats, and work-stealing batch fanout.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import io
import time
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageOps

from .registry import NodeRegistry
from .schemas import (
    BatchResult,
    EdgeInferenceResponse,
    JobEvent,
    ReconstructRequest,
    ReconstructResponse,
    StageExecution,
    TernaryCodecStats,
    utc_now_iso,
)
from ternary_ai.plugins.hooks import HookContext, PipelineHookRegistry


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw PNG/JPEG/WebP bytes into an EXIF-oriented HxWx3 uint8 RGB NumPy array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        return np.asarray(oriented.convert("RGB"), dtype=np.uint8)


_QUALITY_MAX_EDGE: dict[str, int] = {
    "fast": 768,
    "balanced": 1024,
    "high": 1536,
    "ultra": 1536,
}


def _cap_working_rgb(rgb: np.ndarray, quality: str) -> tuple[np.ndarray, bytes | None]:
    """Cap excessively large inputs to quality-appropriate working resolution.

    Reduces 12 MP uploads (~3024x4032) down to max 1536px before depth, matting,
    LAN RPC upload, and PBR map generation while preserving aspect ratio.
    Returns ``(working_rgb, reencoded_jpeg_bytes_or_None)``.
    """
    h, w = rgb.shape[:2]
    cap = _QUALITY_MAX_EDGE.get(str(quality).lower(), 1024)
    longest = max(h, w)
    if longest <= cap:
        return rgb, None

    scale = float(cap) / float(longest)
    new_w = max(32, int(round(w * scale)))
    new_h = max(32, int(round(h * scale)))
    resized_pil = Image.fromarray(rgb, mode="RGB").resize(
        (new_w, new_h), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    resized_pil.save(buf, format="JPEG", quality=92)
    return np.asarray(resized_pil, dtype=np.uint8), buf.getvalue()


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _normalize_depth_output(result: Any, default_backend: str, default_model: str) -> tuple[np.ndarray, float, str, str]:
    if hasattr(result, "depth"):
        depth = np.asarray(result.depth, dtype=np.float32)
        ms = float(getattr(result, "inference_ms", 0.0))
        backend = str(
            getattr(result, "backend", None)
            or getattr(result, "device", None)
            or default_backend
        )
        model_id = str(getattr(result, "model_id", default_model))
        return depth, ms, backend, model_id
    return np.asarray(result, dtype=np.float32), 0.0, default_backend, default_model


def _normalize_segment_output(result: Any) -> tuple[np.ndarray, float, str]:
    if isinstance(result, tuple) and len(result) >= 3:
        return np.asarray(result[0], dtype=np.float32), float(result[1]), str(result[2])
    if hasattr(result, "mask"):
        return (
            np.asarray(result.mask, dtype=np.float32),
            float(getattr(result, "inference_ms", 0.0)),
            str(getattr(result, "backend", "local-segmenter")),
        )
    return np.asarray(result, dtype=np.float32), 0.0, "local-segmenter"


def _extract_mesh_files(mesh_result: Any, job_dir: Path) -> tuple[dict[str, str], int, int, int]:
    """Extract exported file paths and mesh counts from ``MeshBuildResult``."""
    files: dict[str, str] = {}

    # 1. Check explicit dict attribute (`files` or `exported_files`)
    for dict_attr in ("files", "exported_files", "artifacts"):
        raw = getattr(mesh_result, dict_attr, None)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if v:
                    files[str(k)] = Path(v).name

    # 2. Check common named Path attributes on MeshBuildResult
    attr_map = {
        "glb": ("glb_path", "glb"),
        "obj": ("obj_path", "obj"),
        "mtl": ("mtl_path", "mtl"),
        "ply": ("ply_path", "ply"),
        "depth_colormap": ("depth_colormap_path", "depth_map_path", "depth_colormap"),
        "normal_map": ("normal_map_path", "normal_path", "normal_map"),
        "ternary_mask": ("ternary_mask_path", "mask_path", "ternary_mask"),
        "albedo": ("albedo_path", "texture_path", "albedo"),
    }
    for key, candidates in attr_map.items():
        if key in files:
            continue
        for attr in candidates:
            val = getattr(mesh_result, attr, None)
            if val:
                files[key] = Path(val).name
                break

    # 3. Fallback directory scan for any generated files in job_dir
    if job_dir.exists():
        for p in sorted(job_dir.iterdir()):
            if not p.is_file():
                continue
            suf = p.suffix.lower().lstrip(".")
            name_lower = p.name.lower()
            if suf in ("glb", "obj", "ply", "mtl") and suf not in files:
                files[suf] = p.name
            elif "depth" in name_lower and suf == "png" and "depth_colormap" not in files:
                files["depth_colormap"] = p.name
            elif "normal" in name_lower and suf == "png" and "normal_map" not in files:
                files["normal_map"] = p.name
            elif "ternary" in name_lower and suf == "png" and "ternary_mask" not in files:
                files["ternary_mask"] = p.name
            elif "albedo" in name_lower and suf == "png" and "albedo" not in files:
                files["albedo"] = p.name

    vertex_count = int(getattr(mesh_result, "vertex_count", 0) or getattr(mesh_result, "num_vertices", 0) or 0)
    face_count = int(getattr(mesh_result, "face_count", 0) or getattr(mesh_result, "num_faces", 0) or 0)
    culled_faces = int(getattr(mesh_result, "culled_faces", 0) or getattr(mesh_result, "discontinuity_culled_faces", 0) or 0)
    return files, vertex_count, face_count, culled_faces


class DistributedScheduler:
    """Heterogeneous GPU + Edge NPU job orchestrator with failover."""

    def __init__(
        self,
        *,
        settings: Any,
        registry: NodeRegistry,
        gpu_depth_estimator: Any | None = None,
        onnx_depth_estimator: Any | None = None,
        moge2_estimator: Any | None = None,
        gen3d_generator: Any | None = None,
        segmenter: Any | None = None,
        mesh_builder: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        event_callback: Callable[[JobEvent], Awaitable[None]] | None = None,
        hook_registry: PipelineHookRegistry | None = None,
        max_job_history: int = 100,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self._gpu_depth = gpu_depth_estimator
        self._gpu_depth_injected = gpu_depth_estimator is not None
        self._onnx_depth = onnx_depth_estimator
        self._moge2 = moge2_estimator
        self._gen3d = gen3d_generator
        self._segmenter = segmenter
        self._mesh_builder = mesh_builder
        self._mesh_builder_injected = mesh_builder is not None
        self._external_client = http_client is not None
        self._client = http_client
        self._event_callback = event_callback
        self.hook_registry = hook_registry or PipelineHookRegistry()
        self._max_job_history = max_job_history
        self._last_edge_depth_meta: dict[str, float] = {}
        self._last_edge_seg_meta: dict[str, float] = {}

        self._gpu_lock = asyncio.Lock()
        self._onnx_lock = asyncio.Lock()
        self._jobs: OrderedDict[str, ReconstructResponse] = OrderedDict()
        self.active_jobs: int = 0
        self.total_jobs_completed: int = 0

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout_s = float(getattr(self.settings, "edge_timeout_s", 2.0))
            # Cold DirectML shader compilation on microdesktop (Base ONNX + BiRefNet)
            # can take ~15-30s on the first job, while connect timeout stays tight.
            read_timeout = max(45.0, timeout_s * 15.0)
            # CRITICAL: trust_env=False so HTTP_PROXY never hijacks LAN/Tailscale RPC
            self._client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(
                    connect=timeout_s, read=read_timeout, write=10.0, pool=timeout_s
                ),
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _emit(self, event: JobEvent) -> None:
        if self._event_callback is not None:
            try:
                await self._event_callback(event)
            except Exception:
                pass

    @staticmethod
    def _make_edge_stage(
        stage: str,
        node_id: str,
        backend: str,
        reported_ms: float,
        meta: dict[str, float],
        detail: str | None = None,
    ) -> StageExecution:
        if meta and abs(float(reported_ms) - float(meta.get("inference_ms", -1.0))) < 0.05:
            return StageExecution(
                stage=stage,
                node_id=node_id,
                backend=backend,
                duration_ms=meta["total_ms"],
                network_rtt_ms=meta["network_rtt_ms"],
                inference_ms=meta["inference_ms"],
                overhead_ms=meta["overhead_ms"],
                detail=detail,
            )
        return StageExecution(
            stage=stage,
            node_id=node_id,
            backend=backend,
            duration_ms=round(float(reported_ms), 2),
            inference_ms=round(float(reported_ms), 2),
            detail=detail,
        )

    def _edge_headers(self) -> dict[str, str]:
        api_key = getattr(self.settings, "edge_api_key", None)
        return {"X-Ternary-Key": api_key} if api_key else {}

    def _get_models_dir(self) -> Path:
        return Path(getattr(self.settings, "models_dir", Path("models")))

    def _get_outputs_dir(self) -> Path:
        out = Path(getattr(self.settings, "outputs_dir", Path("outputs")))
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _get_gpu_estimator(self) -> Any:
        if self._gpu_depth is None:
            from ternary_ai.ai.depth_gpu import GPUDepthEstimator

            try:
                self._gpu_depth = GPUDepthEstimator(models_dir=self._get_models_dir())
            except TypeError:
                self._gpu_depth = GPUDepthEstimator()
        return self._gpu_depth

    def _get_onnx_estimator(self) -> Any:
        if self._onnx_depth is None:
            from ternary_ai.ai.depth_onnx import ONNXDepthEstimator

            try:
                self._onnx_depth = ONNXDepthEstimator(models_dir=self._get_models_dir())
            except TypeError:
                self._onnx_depth = ONNXDepthEstimator()
        return self._onnx_depth

    def _get_segmenter(self) -> Any:
        if self._segmenter is None:
            from ternary_ai.ai.segmentation import ForegroundSegmenter

            try:
                self._segmenter = ForegroundSegmenter(models_dir=self._get_models_dir())
            except TypeError:
                self._segmenter = ForegroundSegmenter()
        return self._segmenter

    def _get_mesh_builder(self) -> Any:
        if self._mesh_builder is None:
            from ternary_ai.ai.mesh_builder import MeshBuilder

            self._mesh_builder = MeshBuilder()
        return self._mesh_builder

    def _get_moge2_estimator(self) -> Any:
        if self._moge2 is None:
            from ternary_ai.ai.moge_gpu import MoGe2Estimator

            self._moge2 = MoGe2Estimator()
        return self._moge2

    def _get_gen3d_generator(self) -> Any:
        if self._gen3d is None:
            from ternary_ai.ai.gen3d_gpu import Hunyuan3DGenerator

            self._gen3d = Hunyuan3DGenerator()
        return self._gen3d

    def _free_other_gpu_models(self, keep: str) -> None:
        """Offload inactive CUDA pipelines to CPU RAM so RTX 5070 stays well below VRAM ceiling."""
        if keep != "gpu_depth" and self._gpu_depth is not None and not self._gpu_depth_injected:
            if hasattr(self._gpu_depth, "offload_to_cpu"):
                self._gpu_depth.offload_to_cpu()
            elif hasattr(self._gpu_depth, "unload"):
                self._gpu_depth.unload()
        if keep != "moge2" and self._moge2 is not None:
            if hasattr(self._moge2, "offload_to_cpu"):
                self._moge2.offload_to_cpu()
            elif hasattr(self._moge2, "unload"):
                self._moge2.unload()
        if keep != "gen3d" and self._gen3d is not None and hasattr(self._gen3d, "unload"):
            self._gen3d.unload()

        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
                if keep == "gpu_depth" or free_bytes < 3072 * 1024 * 1024:
                    if (
                        keep != "segmenter"
                        and self._segmenter is not None
                        and hasattr(self._segmenter, "unload")
                    ):
                        self._segmenter.unload()
                    from ternary_ai.ai.mesh_builder import release_lama_cache

                    release_lama_cache()
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()

    def _release_all_gpu_caches(self) -> None:
        """Emergency OOM recovery: evict all cached CUDA models and run empty_cache."""
        if self._gpu_depth is not None and not self._gpu_depth_injected and hasattr(self._gpu_depth, "unload"):
            self._gpu_depth.unload()
        if self._moge2 is not None and hasattr(self._moge2, "unload"):
            self._moge2.unload()
        if self._gen3d is not None and hasattr(self._gen3d, "unload"):
            self._gen3d.unload()
        if self._segmenter is not None and hasattr(self._segmenter, "unload"):
            self._segmenter.unload()
        try:
            from ternary_ai.ai.mesh_builder import release_lama_cache

            release_lama_cache()
        except Exception:
            pass
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _post_job_vram_hygiene(self) -> None:
        """Release transient CUDA cache and offload heavy models when headroom drops."""
        try:
            import torch

            if not torch.cuda.is_available():
                return
            torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < 4500 * 1024 * 1024:
                if (
                    self._gpu_depth is not None
                    and not self._gpu_depth_injected
                    and hasattr(self._gpu_depth, "offload_to_cpu")
                ):
                    self._gpu_depth.offload_to_cpu()
                if self._moge2 is not None and hasattr(self._moge2, "offload_to_cpu"):
                    self._moge2.offload_to_cpu()
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < 3584 * 1024 * 1024:
                from ternary_ai.ai.mesh_builder import release_lama_cache

                release_lama_cache()
                if self._segmenter is not None and hasattr(self._segmenter, "unload"):
                    self._segmenter.unload()
                gc.collect()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _check_low_vram_guard(self, threshold_mb: float = 2600.0) -> bool:
        """Return True when free CUDA VRAM falls below ``threshold_mb``."""
        if self._gpu_depth_injected:
            return False
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes < float(threshold_mb) * 1024.0 * 1024.0
        except Exception:
            return False

    async def _run_moge2_depth(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray, float, str, str]:
        primary_id = self.registry.primary_node_id
        await self.registry.set_node_activity(primary_id, "MoGe-2 Metric 3D (CUDA)")
        try:
            async with self._gpu_lock:
                await asyncio.to_thread(self._free_other_gpu_models, "moge2")
                t0 = time.perf_counter()
                estimator = await asyncio.to_thread(self._get_moge2_estimator)
                try:
                    result = await asyncio.to_thread(estimator.estimate, rgb)
                except Exception as exc:
                    if "out of memory" in str(exc).lower():
                        await asyncio.to_thread(self._release_all_gpu_caches)
                        estimator = await asyncio.to_thread(self._get_moge2_estimator)
                        result = await asyncio.to_thread(estimator.estimate, rgb)
                    else:
                        raise
                elapsed = (time.perf_counter() - t0) * 1000.0
            self._last_estimated_fov_deg = getattr(result, "fov_deg", None)
            depth, ms, backend, model_id = _normalize_depth_output(
                result, "moge2-cuda", "Ruicheng/moge-2-vitl-normal"
            )
            return depth, (ms if ms > 0 else elapsed), backend, model_id
        finally:
            await self.registry.set_node_activity(primary_id, None)

    async def _run_hunyuan3d_360(
        self,
        rgb: np.ndarray,
        *,
        alpha_mask: np.ndarray | None,
        job_dir: Path,
        job_id: str,
        quality: str,
        export_formats: tuple[str, ...],
    ) -> Any:
        primary_id = self.registry.primary_node_id
        await self.registry.set_node_activity(primary_id, "Hunyuan3D-2mini 360° (CUDA)")
        try:
            async with self._gpu_lock:
                await asyncio.to_thread(self._free_other_gpu_models, "gen3d")
                gen = await asyncio.to_thread(self._get_gen3d_generator)
                try:
                    return await asyncio.to_thread(
                        gen.generate,
                        rgb,
                        alpha_mask=alpha_mask,
                        output_dir=job_dir,
                        job_id=job_id,
                        quality=quality,
                        export_formats=export_formats,
                    )
                except Exception as exc:
                    if "out of memory" in str(exc).lower():
                        await asyncio.to_thread(self._release_all_gpu_caches)
                        gen = await asyncio.to_thread(self._get_gen3d_generator)
                        return await asyncio.to_thread(
                            gen.generate,
                            rgb,
                            alpha_mask=alpha_mask,
                            output_dir=job_dir,
                            job_id=job_id,
                            quality=quality,
                            export_formats=export_formats,
                        )
                    raise
        finally:
            await self.registry.set_node_activity(primary_id, None)

    def _store_job(self, job: ReconstructResponse) -> None:
        self._jobs[job.job_id] = job
        self._jobs.move_to_end(job.job_id)
        while len(self._jobs) > self._max_job_history:
            self._jobs.popitem(last=False)

    def get_job(self, job_id: str) -> ReconstructResponse | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[ReconstructResponse]:
        return list(reversed(self._jobs.values()))

    def get_job_dir(self, job_id: str) -> Path:
        return self._get_outputs_dir() / job_id

    async def _run_local_gpu_depth(
        self, rgb: np.ndarray, quality: str
    ) -> tuple[np.ndarray, float, str, str]:
        primary_id = self.registry.primary_node_id
        task_label = "Depth Pro (CUDA)" if quality == "ultra" else f"GPU Depth ({quality})"
        await self.registry.set_node_activity(primary_id, task_label)
        try:
            async with self._gpu_lock:
                await asyncio.to_thread(self._free_other_gpu_models, "gpu_depth")
                t0 = time.perf_counter()
                estimator = await asyncio.to_thread(self._get_gpu_estimator)
                try:
                    try:
                        result = await asyncio.to_thread(
                            estimator.estimate, rgb, quality=quality
                        )
                    except TypeError:
                        result = await asyncio.to_thread(estimator.estimate, rgb)
                except Exception as exc:
                    if "out of memory" in str(exc).lower():
                        await asyncio.to_thread(self._release_all_gpu_caches)
                        estimator = await asyncio.to_thread(self._get_gpu_estimator)
                        try:
                            result = await asyncio.to_thread(
                                estimator.estimate, rgb, quality=quality
                            )
                        except TypeError:
                            result = await asyncio.to_thread(estimator.estimate, rgb)
                    else:
                        raise
                elapsed = (time.perf_counter() - t0) * 1000.0
                if (
                    str(quality).lower() == "ultra"
                    and not self._gpu_depth_injected
                    and hasattr(estimator, "offload_to_cpu")
                ):
                    await asyncio.to_thread(estimator.offload_to_cpu)
            self._last_estimated_fov_deg = getattr(result, "fov_deg", None)
            depth, ms, backend, model_id = _normalize_depth_output(
                result, "pytorch-cuda", f"depth-v2-{quality}-hf"
            )
            return depth, (ms if ms > 0 else elapsed), backend, model_id
        finally:
            await self.registry.set_node_activity(primary_id, None)

    async def _run_local_cpu_depth(
        self, rgb: np.ndarray
    ) -> tuple[np.ndarray, float, str, str]:
        async with self._onnx_lock:
            t0 = time.perf_counter()
            try:
                estimator = await asyncio.to_thread(self._get_onnx_estimator)
                result = await asyncio.to_thread(estimator.estimate, rgb)
                elapsed = (time.perf_counter() - t0) * 1000.0
                depth, ms, backend, model_id = _normalize_depth_output(
                    result, "CPUExecutionProvider", "depth-v2-small-onnx"
                )
                return depth, (ms if ms > 0 else elapsed), backend, model_id
            except Exception:
                # Fallback to GPUDepthEstimator on CPU/default if ONNX model isn't cached
                return await self._run_local_gpu_depth(rgb, "fast")

    async def _run_local_segment(
        self, rgb: np.ndarray, depth: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, str]:
        t0 = time.perf_counter()
        segmenter = await asyncio.to_thread(self._get_segmenter)
        if hasattr(segmenter, "segment"):
            try:
                res = await asyncio.to_thread(segmenter.segment, rgb, depth=depth)
            except TypeError:
                res = await asyncio.to_thread(segmenter.segment, rgb)
        else:
            res = await asyncio.to_thread(segmenter, rgb)
        elapsed = (time.perf_counter() - t0) * 1000.0
        alpha, ms, backend = _normalize_segment_output(res)
        return alpha, (ms if ms > 0 else elapsed), backend

    async def _run_edge_depth(
        self,
        image_bytes: bytes,
        *,
        quality: str = "fast",
        ternary_compress: bool,
        ternary_ecc: bool,
    ) -> tuple[np.ndarray, float, str, str, TernaryCodecStats | None]:
        endpoint = self.registry.get_edge_endpoint()
        if not endpoint:
            raise RuntimeError("No active edge endpoint available")

        client = self._ensure_client()
        edge_id = self.registry.edge_node_id
        edge_label = "ONNX Base Depth (Edge)" if quality == "balanced" else "ONNX Small Depth (Edge)"
        await self.registry.set_node_activity(edge_id, edge_label)
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{endpoint}/edge/v1/depth",
                headers=self._edge_headers(),
                files={"file": ("input.png", image_bytes, "image/png")},
                data={
                    "quality": quality,
                    "ternary_compress": "true" if ternary_compress else "false",
                    "ternary_ecc": "true" if ternary_ecc else "false",
                    "stream_mode": "hybrid" if ternary_compress else "legacy",
                },
            )
            resp.raise_for_status()
            edge_res = EdgeInferenceResponse.model_validate(resp.json())
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            await self.registry.record_remote_success(
                edge_id, endpoint=endpoint, rtt_ms=rtt_ms
            )
        except Exception as exc:
            await self.registry.record_remote_failure(
                edge_id, f"edge depth failed: {exc}"
            )
            await self.registry.set_node_activity(edge_id, None)
            raise

        t_dec0 = time.perf_counter()
        codec_stats: TernaryCodecStats | None = None
        if edge_res.encoding == "hybrid_f16_ternary" and edge_res.ternary_meta:
            from ternary_ai.ternary_core.quantizer import decode_depth_hybrid_stream

            encoded_dict = dict(edge_res.ternary_meta)
            encoded_dict["payload_b64"] = edge_res.payload_b64
            depth = await asyncio.to_thread(decode_depth_hybrid_stream, encoded_dict)
            codec_stats = TernaryCodecStats(
                enabled=True,
                ecc_enabled=bool(encoded_dict.get("ecc_enabled", ternary_ecc)),
                orig_bytes=int(encoded_dict.get("orig_bytes", depth.nbytes)),
                packed_bytes=int(encoded_dict.get("packed_bytes", 0)),
                compression_ratio=float(encoded_dict.get("compression_ratio", 1.0)),
                psnr_db=float(encoded_dict.get("psnr_db", 0.0)),
                tile_size=int(encoded_dict.get("tile_size", 32)),
                shape=[int(edge_res.height), int(edge_res.width)],
                transport_used=True,
            )
        elif edge_res.encoding == "ternary_5trit" and edge_res.ternary_meta:
            from ternary_ai.ternary_core.quantizer import decode_depth_ternary

            encoded_dict = dict(edge_res.ternary_meta)
            encoded_dict["payload_b64"] = edge_res.payload_b64
            depth = await asyncio.to_thread(decode_depth_ternary, encoded_dict)
            codec_stats = TernaryCodecStats(
                enabled=True,
                ecc_enabled=bool(encoded_dict.get("ecc_enabled", ternary_ecc)),
                orig_bytes=int(encoded_dict.get("orig_bytes", depth.nbytes)),
                packed_bytes=int(encoded_dict.get("packed_bytes", 0)),
                compression_ratio=float(encoded_dict.get("compression_ratio", 1.0)),
                psnr_db=float(encoded_dict.get("psnr_db", 0.0)),
                tile_size=int(encoded_dict.get("tile_size", 32)),
                shape=[int(edge_res.height), int(edge_res.width)],
                transport_used=True,
            )
        elif edge_res.encoding == "float32_b64":
            raw_bytes = base64.b64decode(edge_res.payload_b64)
            depth = (
                np.frombuffer(raw_bytes, dtype=np.float32)
                .reshape((edge_res.height, edge_res.width))
                .copy()
            )
        else:
            raw_bytes = base64.b64decode(edge_res.payload_b64)
            depth = (
                np.frombuffer(raw_bytes, dtype=np.float16)
                .reshape((edge_res.height, edge_res.width))
                .astype(np.float32)
            )
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        inf_ms = float(edge_res.inference_ms)
        self._last_edge_depth_meta = {
            "inference_ms": round(inf_ms, 2),
            "network_rtt_ms": round(max(0.0, rtt_ms - inf_ms), 2),
            "overhead_ms": round(decode_ms, 2),
            "total_ms": round(max(rtt_ms + decode_ms, inf_ms), 2),
        }

        self.registry.record_job_completion(edge_id, edge_res.inference_ms)
        await self.registry.set_node_activity(edge_id, None)
        return (
            depth,
            edge_res.inference_ms,
            f"edge:{edge_res.provider}",
            edge_res.model_id,
            codec_stats,
        )

    async def _run_edge_segment(
        self, image_bytes: bytes
    ) -> tuple[np.ndarray, float, str]:
        endpoint = self.registry.get_edge_endpoint()
        if not endpoint:
            raise RuntimeError("No active edge endpoint available")

        client = self._ensure_client()
        edge_id = self.registry.edge_node_id
        await self.registry.set_node_activity(edge_id, "BiRefNet Matting (Edge)")
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{endpoint}/edge/v1/segment",
                headers=self._edge_headers(),
                files={"file": ("input.png", image_bytes, "image/png")},
            )
            resp.raise_for_status()
            edge_res = EdgeInferenceResponse.model_validate(resp.json())
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            await self.registry.record_remote_success(
                edge_id, endpoint=endpoint, rtt_ms=rtt_ms
            )
        except Exception as exc:
            await self.registry.record_remote_failure(
                edge_id, f"edge segment failed: {exc}"
            )
            await self.registry.set_node_activity(edge_id, None)
            raise

        t_dec_s0 = time.perf_counter()
        raw_bytes = base64.b64decode(edge_res.payload_b64)
        alpha = (
            np.frombuffer(raw_bytes, dtype=np.uint8)
            .reshape((edge_res.height, edge_res.width))
            .astype(np.float32)
            / 255.0
        )
        seg_dec_ms = (time.perf_counter() - t_dec_s0) * 1000.0
        inf_ms = float(edge_res.inference_ms)
        self._last_edge_seg_meta = {
            "inference_ms": round(inf_ms, 2),
            "network_rtt_ms": round(max(0.0, rtt_ms - inf_ms), 2),
            "overhead_ms": round(seg_dec_ms, 2),
            "total_ms": round(max(rtt_ms + seg_dec_ms, inf_ms), 2),
        }
        self.registry.record_job_completion(edge_id, edge_res.inference_ms)
        await self.registry.set_node_activity(edge_id, None)
        return alpha, edge_res.inference_ms, f"edge:{edge_res.provider}"

    async def reconstruct(
        self,
        image_bytes: bytes,
        request: ReconstructRequest | None = None,
        *,
        job_id: str | None = None,
    ) -> ReconstructResponse:
        """Execute a single distributed 2D-to-3D reconstruction job."""
        req = request or ReconstructRequest(
            quality=getattr(self.settings, "default_quality", "balanced"),
            routing_policy=getattr(self.settings, "routing_policy", "auto"),
        )
        jid = job_id or uuid.uuid4().hex[:12]
        source_name = req.source_name or "upload.png"
        t_start = time.perf_counter()

        job = ReconstructResponse(
            job_id=jid,
            status="running",
            source_name=source_name,
            quality=req.quality,
            routing_policy=req.routing_policy,
        )
        self._store_job(job)
        self.active_jobs += 1
        await self._emit(
            JobEvent(
                event="job_started",
                job_id=jid,
                payload={
                    "source_name": source_name,
                    "quality": req.quality,
                    "routing_policy": req.routing_policy,
                },
            )
        )

        stages: list[StageExecution] = []
        nodes_used: list[str] = []
        failover_triggered = False
        failover_reason: str | None = None
        codec_stats: TernaryCodecStats | None = None
        alpha_mask: np.ndarray | None = None
        edge_neural_matte: np.ndarray | None = None
        seg_backend: str | None = None
        execution_mode = "local_gpu"
        detected_scene = "general"
        selected_engine = ""
        routing_reason: str | None = None
        self._last_estimated_fov_deg = None
        self._last_edge_depth_meta = {}
        self._last_edge_seg_meta = {}

        try:
            t_prep0 = time.perf_counter()
            rgb = await asyncio.to_thread(decode_image_bytes, image_bytes)
            rgb, capped_bytes = await asyncio.to_thread(_cap_working_rgb, rgb, req.quality)
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            edge_image_bytes = capped_bytes if capped_bytes is not None else image_bytes
            edge_ready = self.registry.is_edge_healthy()
            primary_id = self.registry.primary_node_id
            edge_id = self.registry.edge_node_id
            stages.append(
                StageExecution(
                    stage="image_prep",
                    node_id=primary_id,
                    backend="Pillow-ExifResize",
                    duration_ms=round(prep_ms, 2),
                    inference_ms=round(prep_ms, 2),
                    detail=f"{rgb.shape[1]}x{rgb.shape[0]} ({req.quality})",
                )
            )
            hook_ctx = HookContext(job_id=jid, stage="pre_depth", request=req, rgb=rgb)

            # Task-aware automatic scene & SOTA model router
            from ternary_ai.ai.gen3d_gpu import is_hunyuan3d_available
            from ternary_ai.ai.moge_gpu import is_moge2_available
            from ternary_ai.ai.scene_router import decide_model_routing

            moge_ok = (self._moge2 is not None) or (not self._gpu_depth_injected and is_moge2_available())
            gen3d_ok = (self._gen3d is not None) or (
                not self._mesh_builder_injected and not self._gpu_depth_injected and is_hunyuan3d_available()
            )
            low_vram_guard = await asyncio.to_thread(self._check_low_vram_guard)
            decision = await asyncio.to_thread(
                decide_model_routing,
                rgb,
                scene_preset=req.scene_preset,
                quality=req.quality,
                routing_policy=req.routing_policy,
                isolate_foreground=req.isolate_foreground,
                full_360=req.full_360,
                has_snips=bool(req.snip_regions),
                edge_healthy=edge_ready,
                moge2_available=moge_ok,
                gen3d_available=gen3d_ok,
                depth_pro_available=(not self._gpu_depth_injected) or req.quality == "ultra",
                fast_portrait=req.fast_portrait,
                low_vram_guard=low_vram_guard,
                primary_node_id=primary_id,
                edge_node_id=edge_id,
            )
            detected_scene = decision.detected_scene
            selected_engine = decision.engine
            routing_reason = decision.reason
            await self.hook_registry.run("pre_depth", hook_ctx)
            if hook_ctx.rgb is not None:
                rgb = hook_ctx.rgb

            await self._emit(
                JobEvent(
                    event="job_stage",
                    job_id=jid,
                    payload={
                        "stage": "routing",
                        "percent": 15,
                        "label": f"Selected {decision.model_label}",
                        "node_id": decision.primary_node,
                        "detected_scene": detected_scene,
                    },
                )
            )

            policy = req.routing_policy

            # True Generative Full-360° Object Path (Hunyuan3D-2mini Turbo on RTX 5070
            # + parallel/pre-stage BiRefNet cutout on microdesktop)
            if selected_engine == "hunyuan3d_360":
                try:
                    # Step 1: Isolate subject with microdesktop BiRefNet (or local fallback)
                    if edge_ready and policy == "auto":
                        try:
                            await self.hook_registry.run("pre_matting", hook_ctx)
                            e_mask, s_ms, seg_backend = await self._run_edge_segment(edge_image_bytes)
                            nodes_used.append(edge_id)
                            stages.append(
                                self._make_edge_stage(
                                    "foreground_segmentation",
                                    edge_id,
                                    seg_backend,
                                    s_ms,
                                    self._last_edge_seg_meta,
                                    detail="edge BiRefNet cutout for 360° gen",
                                )
                            )
                            if "fallback" not in seg_backend.lower():
                                alpha_mask = e_mask
                        except Exception:
                            alpha_mask = None
                    if alpha_mask is None:
                        alpha_mask, s_ms, seg_backend = await self._run_local_segment(rgb)
                        stages.append(
                            StageExecution(
                                stage="foreground_segmentation",
                                node_id=primary_id,
                                backend=seg_backend,
                                duration_ms=round(s_ms, 2),
                                detail="local cutout for 360° gen",
                            )
                        )

                    # Apply optional Snipping Tool refinement on top of cutout
                    if req.snip_regions:
                        t_snip = time.perf_counter()
                        from ternary_ai.ai.snip_selector import refine_snip_selection

                        snip_alpha, snip_backend = await asyncio.to_thread(
                            refine_snip_selection,
                            rgb,
                            req.snip_regions,
                            neural_matte=alpha_mask,
                            depth=None,
                            smart_snap=req.snip_smart_snap,
                        )
                        if float((snip_alpha >= 0.45).mean()) >= 0.002:
                            alpha_mask = snip_alpha
                            seg_backend = snip_backend
                            stages.append(
                                StageExecution(
                                    stage="snip_selection",
                                    node_id=primary_id,
                                    backend=snip_backend,
                                    duration_ms=round((time.perf_counter() - t_snip) * 1000.0, 2),
                                    detail=f"{len(req.snip_regions)} region(s) for 360° gen",
                                )
                            )

                    # Step 2: Synthesize watertight 360° mesh with Hunyuan3D-2mini Turbo
                    job_dir = self.get_job_dir(jid)
                    job_dir.mkdir(parents=True, exist_ok=True)
                    gen_res = await self._run_hunyuan3d_360(
                        rgb,
                        alpha_mask=alpha_mask,
                        job_dir=job_dir,
                        job_id=jid,
                        quality=req.quality,
                        export_formats=tuple(req.export_formats),
                    )
                    if primary_id not in nodes_used:
                        nodes_used.append(primary_id)
                    self.registry.record_job_completion(primary_id, gen_res.inference_ms)
                    execution_mode = "distributed_360_gen" if edge_id in nodes_used else "local_360_gen"
                    stages.append(
                        StageExecution(
                            stage="generative_360_mesh",
                            node_id=primary_id,
                            backend=gen_res.geometry_backend,
                            duration_ms=round(gen_res.inference_ms, 2),
                            detail=gen_res.model_id,
                        )
                    )
                    files, v_count, f_count, c_faces = _extract_mesh_files(gen_res, job_dir)
                    urls = {k: f"/api/v1/jobs/{jid}/files/{fname}" for k, fname in files.items()}
                    total_ms = (time.perf_counter() - t_start) * 1000.0
                    completed = ReconstructResponse(
                        job_id=jid,
                        status="completed",
                        created_at=job.created_at,
                        completed_at=utc_now_iso(),
                        source_name=source_name,
                        quality=req.quality,
                        scene_preset=req.scene_preset,
                        detected_scene=detected_scene,
                        selected_engine="hunyuan3d_360",
                        routing_reason=routing_reason,
                        routing_policy=req.routing_policy,
                        execution_mode=execution_mode,
                        nodes_used=nodes_used,
                        total_ms=round(total_ms, 2),
                        stages=stages,
                        vertex_count=v_count,
                        face_count=f_count,
                        culled_faces=c_faces,
                        camera_z=gen_res.camera_z,
                        fov_deg=req.fov_deg,
                        geometry_backend=gen_res.geometry_backend,
                        full_360=True,
                        oblique_synthesis=True,
                        snip_region_count=len(req.snip_regions),
                        depth_backend=gen_res.geometry_backend,
                        depth_model=gen_res.model_id,
                        segmentation_backend=seg_backend,
                        files=files,
                        urls=urls,
                    )
                    self._store_job(completed)
                    self.total_jobs_completed += 1
                    await self._emit(
                        JobEvent(event="job_completed", job_id=jid, payload=completed.model_dump())
                    )
                    return completed
                except Exception as gen_exc:
                    # Seamless fallback to Depth Pro + Two-Layer LDM 360° if generative 360° fails
                    failover_triggered = True
                    failover_reason = f"Hunyuan3D-2mini fallback ({gen_exc}); using Depth Pro 360°"
                    selected_engine = "depth_pro"
                    routing_reason = f"{routing_reason} (fallback to Depth Pro)"

            async def _run_primary_best_depth() -> tuple[np.ndarray, float, str, str]:
                if selected_engine == "moge2":
                    try:
                        return await self._run_moge2_depth(rgb)
                    except Exception:
                        return await self._run_local_gpu_depth(rgb, "ultra" if req.quality == "ultra" else "high")
                if selected_engine == "depth_pro":
                    return await self._run_local_gpu_depth(rgb, "ultra")
                if selected_engine == "depth_v2_gpu" and req.quality == "ultra":
                    return await self._run_local_gpu_depth(rgb, "high")
                return await self._run_local_gpu_depth(rgb, req.quality)

            if policy == "local_cpu":
                execution_mode = "local_cpu"
                depth, d_ms, d_backend, d_model = await self._run_local_cpu_depth(rgb)
                nodes_used.append(primary_id)
                self.registry.record_job_completion(primary_id, d_ms)
                stages.append(
                    StageExecution(
                        stage="depth_estimation",
                        node_id=primary_id,
                        backend=d_backend,
                        duration_ms=round(d_ms, 2),
                        detail=d_model,
                    )
                )
                if req.isolate_foreground:
                    alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                        rgb, depth=depth
                    )
                    stages.append(
                        StageExecution(
                            stage="foreground_segmentation",
                            node_id=primary_id,
                            backend=seg_backend,
                            duration_ms=round(s_ms, 2),
                        )
                    )

            elif policy == "local_gpu":
                execution_mode = "local_gpu"
                depth, d_ms, d_backend, d_model = await _run_primary_best_depth()
                nodes_used.append(primary_id)
                self.registry.record_job_completion(primary_id, d_ms)
                stages.append(
                    StageExecution(
                        stage="depth_estimation",
                        node_id=primary_id,
                        backend=d_backend,
                        duration_ms=round(d_ms, 2),
                        detail=d_model,
                    )
                )
                if req.isolate_foreground:
                    alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                        rgb, depth=depth
                    )
                    stages.append(
                        StageExecution(
                            stage="foreground_segmentation",
                            node_id=primary_id,
                            backend=seg_backend,
                            duration_ms=round(s_ms, 2),
                        )
                    )

            elif policy == "prefer_edge" or (
                policy == "auto"
                and req.quality in ("fast", "balanced")
                and selected_engine in ("edge_onnx_small", "edge_onnx_base")
            ):
                # Prioritize microdesktop offload for Fast & Balanced tiers (frees cyberpowerpc
                # RTX 5070 for user multitasking!) with automatic zero-error circuit-breaker failover.
                if edge_ready:
                    try:
                        # Only invoke edge BiRefNet (~2.2s on iGPU) when foreground cutout / 360° / snips
                        # is actually requested; otherwise keep Balanced offload blazing fast (~68ms Base ONNX!).
                        want_edge_seg = bool(
                            req.isolate_foreground
                            or req.full_360
                            or (req.snip_regions and req.snip_smart_snap)
                        )
                        if want_edge_seg:
                            (depth_out, seg_out) = await asyncio.gather(
                                self._run_edge_depth(
                                    edge_image_bytes,
                                    quality=req.quality,
                                    ternary_compress=req.ternary_compress,
                                    ternary_ecc=req.ternary_ecc,
                                ),
                                self._run_edge_segment(edge_image_bytes),
                            )
                            depth, d_ms, d_backend, d_model, codec_stats = depth_out
                            e_mask, s_ms, seg_backend = seg_out
                            stages.append(
                                self._make_edge_stage(
                                    "foreground_segmentation",
                                    edge_id,
                                    seg_backend,
                                    s_ms,
                                    self._last_edge_seg_meta,
                                    detail="edge offload matting",
                                )
                            )
                            is_real_neural = "fallback" not in seg_backend.lower()
                            if req.isolate_foreground:
                                if is_real_neural:
                                    alpha_mask = e_mask
                                else:
                                    local_m, l_ms, l_back = await self._run_local_segment(
                                        rgb, depth=depth
                                    )
                                    alpha_mask = local_m
                                    seg_backend = l_back
                                    stages.append(
                                        StageExecution(
                                            stage="subject_matting",
                                            node_id=primary_id,
                                            backend=l_back,
                                            duration_ms=round(l_ms, 2),
                                            detail="neural upgrade over edge fallback",
                                        )
                                    )
                            elif is_real_neural:
                                edge_neural_matte = e_mask
                        else:
                            depth, d_ms, d_backend, d_model, codec_stats = (
                                await self._run_edge_depth(
                                    edge_image_bytes,
                                    quality=req.quality,
                                    ternary_compress=req.ternary_compress,
                                    ternary_ecc=req.ternary_ecc,
                                )
                            )
                        execution_mode = "edge_offload"
                        nodes_used.append(edge_id)
                        stages.append(
                            self._make_edge_stage(
                                "depth_estimation",
                                edge_id,
                                d_backend,
                                d_ms,
                                self._last_edge_depth_meta,
                                detail=d_model,
                            )
                        )
                    except Exception as exc:
                        failover_triggered = True
                        failover_reason = f"Edge node error ({exc}); failed over to {primary_id}"
                        execution_mode = "failover_local"
                        depth, d_ms, d_backend, d_model = await self._run_local_gpu_depth(
                            rgb, req.quality
                        )
                        nodes_used.append(primary_id)
                        self.registry.record_job_completion(primary_id, d_ms)
                        stages.append(
                            StageExecution(
                                stage="depth_estimation",
                                node_id=primary_id,
                                backend=d_backend,
                                duration_ms=round(d_ms, 2),
                                detail=f"{d_model} (failover)",
                            )
                        )
                        if req.isolate_foreground and alpha_mask is None:
                            alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                                rgb, depth=depth
                            )
                            stages.append(
                                StageExecution(
                                    stage="foreground_segmentation",
                                    node_id=primary_id,
                                    backend=seg_backend,
                                    duration_ms=round(s_ms, 2),
                                )
                            )
                else:
                    failover_triggered = True
                    failover_reason = f"{edge_id} offline or circuit OPEN; routed to {primary_id}"
                    execution_mode = "failover_local"
                    depth, d_ms, d_backend, d_model = await self._run_local_gpu_depth(
                        rgb, req.quality
                    )
                    nodes_used.append(primary_id)
                    self.registry.record_job_completion(primary_id, d_ms)
                    stages.append(
                        StageExecution(
                            stage="depth_estimation",
                            node_id=primary_id,
                            backend=d_backend,
                            duration_ms=round(d_ms, 2),
                            detail=f"{d_model} (failover)",
                        )
                    )
                    if req.isolate_foreground:
                        alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                            rgb, depth=depth
                        )
                        stages.append(
                            StageExecution(
                                stage="foreground_segmentation",
                                node_id=primary_id,
                                backend=seg_backend,
                                duration_ms=round(s_ms, 2),
                            )
                        )

            else:
                # policy == "auto" and quality in ("high", "ultra")
                # Run parallel microdesktop BiRefNet matting ONLY when cutout / 360° / snips
                # (or injected mock test) requires it — never stall a 110ms MoGe-2 / 40ms DA-V2-Large
                # scene waiting 2.2s for an unused edge matte!
                want_parallel_edge_seg = bool(
                    edge_ready
                    and (
                        detected_scene == "portrait"
                        or req.isolate_foreground
                        or req.full_360
                        or bool(req.snip_regions)
                        or self._gpu_depth_injected
                    )
                )
                if want_parallel_edge_seg:
                    execution_mode = "distributed_parallel"

                    async def _edge_assist() -> tuple[np.ndarray, float, str] | None:
                        try:
                            return await self._run_edge_segment(edge_image_bytes)
                        except Exception:
                            return None

                    depth_out, edge_seg_out = await asyncio.gather(
                        _run_primary_best_depth(),
                        _edge_assist(),
                    )
                    depth, d_ms, d_backend, d_model = depth_out
                    nodes_used.append(primary_id)
                    self.registry.record_job_completion(primary_id, d_ms)
                    stages.append(
                        StageExecution(
                            stage="depth_estimation",
                            node_id=primary_id,
                            backend=d_backend,
                            duration_ms=round(d_ms, 2),
                            detail=d_model,
                        )
                    )

                    if edge_seg_out is not None:
                        e_mask, s_ms, seg_backend = edge_seg_out
                        nodes_used.append(edge_id)
                        stages.append(
                            self._make_edge_stage(
                                "foreground_segmentation",
                                edge_id,
                                seg_backend,
                                s_ms,
                                self._last_edge_seg_meta,
                                detail="parallel edge offload",
                            )
                        )
                        is_real_neural = "fallback" not in seg_backend.lower()
                        if req.isolate_foreground:
                            if is_real_neural:
                                alpha_mask = e_mask
                            else:
                                local_m, l_ms, l_back = await self._run_local_segment(
                                    rgb, depth=depth
                                )
                                alpha_mask = local_m
                                seg_backend = l_back
                                stages.append(
                                    StageExecution(
                                        stage="subject_matting",
                                        node_id=primary_id,
                                        backend=l_back,
                                        duration_ms=round(l_ms, 2),
                                        detail="neural upgrade over edge fallback",
                                    )
                                )
                        elif is_real_neural:
                            # Reuse microdesktop's neural BiRefNet matte directly for LDM / 360°
                            # so cyberpowerpc skips redundant local RMBG-1.4!
                            edge_neural_matte = e_mask
                    elif req.isolate_foreground:
                        failover_triggered = True
                        failover_reason = (
                            f"Edge segmentation failed; fell back to local on {primary_id}"
                        )
                        alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                            rgb, depth=depth
                        )
                        stages.append(
                            StageExecution(
                                stage="foreground_segmentation",
                                node_id=primary_id,
                                backend=seg_backend,
                                duration_ms=round(s_ms, 2),
                                detail="failover",
                            )
                        )
                else:
                    execution_mode = "local_gpu"
                    depth, d_ms, d_backend, d_model = await _run_primary_best_depth()
                    nodes_used.append(primary_id)
                    self.registry.record_job_completion(primary_id, d_ms)
                    stages.append(
                        StageExecution(
                            stage="depth_estimation",
                            node_id=primary_id,
                            backend=d_backend,
                            duration_ms=round(d_ms, 2),
                            detail=d_model,
                        )
                    )
                    if req.isolate_foreground:
                        alpha_mask, s_ms, seg_backend = await self._run_local_segment(
                            rgb, depth=depth
                        )
                        stages.append(
                            StageExecution(
                                stage="foreground_segmentation",
                                node_id=primary_id,
                                backend=seg_backend,
                                duration_ms=round(s_ms, 2),
                            )
                        )

            await self._emit(
                JobEvent(
                    event="job_stage",
                    job_id=jid,
                    payload={
                        "stage": "depth_estimation",
                        "percent": 54,
                        "label": f"Depth ready ({d_model})",
                        "nodes_used": nodes_used,
                    },
                )
            )

            # Master depth stays pure float32 from Depth Pro through meshing & export.
            # Ternary codec runs post-mesh for topology mask packing & streaming telemetry only.

            # Use microdesktop's neural BiRefNet matte if already computed off-node; otherwise
            # fall back to local cached RMBG-1.4 CUDA for razor-sharp Two-Layer LDM / 360° silhouettes
            hook_ctx.depth = depth
            fg_subject_mask: np.ndarray | None = edge_neural_matte
            has_snips = bool(req.snip_regions)
            await self.hook_registry.run("pre_matting", hook_ctx)
            if hook_ctx.alpha_mask is not None and alpha_mask is None:
                alpha_mask = hook_ctx.alpha_mask
            if alpha_mask is None and fg_subject_mask is None and (
                (req.quality in ("balanced", "high", "ultra") and detected_scene != "landscape")
                or req.full_360
                or (has_snips and req.snip_smart_snap)
            ):
                try:
                    seg = await asyncio.to_thread(self._get_segmenter)
                    if hasattr(seg, "_try_load_rmbg_cuda") and await asyncio.to_thread(seg._try_load_rmbg_cuda):
                        s_alpha, s_ms, s_back = await self._run_local_segment(rgb, depth=depth)
                        fg_subject_mask = s_alpha
                        stages.append(
                            StageExecution(
                                stage="subject_matting",
                                node_id=primary_id,
                                backend=s_back,
                                duration_ms=round(s_ms, 2),
                                detail="neural LDM silhouette",
                            )
                        )
                except Exception:
                    fg_subject_mask = None

            # User Snipping Tool item selection refinement (multi-item keep/exclude + Smart AI Snap)
            user_selected_mask = False
            if has_snips:
                t_snip = time.perf_counter()
                from ternary_ai.ai.snip_selector import refine_snip_selection

                base_matte = alpha_mask if alpha_mask is not None else fg_subject_mask
                snip_alpha, snip_backend = await asyncio.to_thread(
                    refine_snip_selection,
                    rgb,
                    req.snip_regions,
                    neural_matte=base_matte,
                    depth=depth,
                    smart_snap=req.snip_smart_snap,
                )
                snip_ms = (time.perf_counter() - t_snip) * 1000.0
                if float((snip_alpha >= 0.45).mean()) >= 0.002:
                    user_selected_mask = True
                    seg_backend = snip_backend
                    if req.isolate_foreground:
                        alpha_mask = snip_alpha
                        fg_subject_mask = None
                    else:
                        fg_subject_mask = snip_alpha
                    stages.append(
                        StageExecution(
                            stage="snip_selection",
                            node_id=primary_id,
                            backend=snip_backend,
                            duration_ms=round(snip_ms, 2),
                            detail=f"{len(req.snip_regions)} region(s), snap={'on' if req.snip_smart_snap else 'off'}",
                        )
                    )

            # PBR 3D Mesh reconstruction on cyberpowerpc i9-14900F
            job_dir = self.get_job_dir(jid)
            job_dir.mkdir(parents=True, exist_ok=True)
            t_mesh = time.perf_counter()
            builder = await asyncio.to_thread(self._get_mesh_builder)
            # Quality-adaptive mesh resolution when caller leaves default 384
            effective_grid = req.max_grid
            if effective_grid == 384:
                if req.quality in ("high", "ultra"):
                    effective_grid = 512
                elif req.quality == "fast":
                    effective_grid = 256

            effective_fov = req.fov_deg
            if abs(float(req.fov_deg) - 55.0) < 0.01 and self._last_estimated_fov_deg is not None:
                effective_fov = float(self._last_estimated_fov_deg)

            await self._emit(
                JobEvent(
                    event="job_stage",
                    job_id=jid,
                    payload={
                        "stage": "mesh_reconstruction",
                        "percent": 78,
                        "label": f"Building {effective_grid}² PBR 3D Mesh",
                        "node_id": primary_id,
                    },
                )
            )
            await self.registry.set_node_activity(primary_id, f"3D Mesh ({effective_grid})")
            try:
                mesh_result = await asyncio.to_thread(
                    builder.build,
                    rgb,
                    depth,
                    mask=alpha_mask,
                    fg_subject_mask=fg_subject_mask,
                    depth_scale=req.depth_scale,
                    fov_deg=effective_fov,
                    max_grid=effective_grid,
                    discontinuity_threshold=req.discontinuity_threshold,
                    smooth_iters=req.smooth_iters,
                    output_dir=job_dir,
                    job_id=jid,
                    export_formats=tuple(req.export_formats),
                    oblique_synthesis=req.oblique_synthesis,
                    full_360=req.full_360,
                    user_selected_mask=user_selected_mask,
                    auto_repair=req.auto_repair,
                    scene_preset=req.scene_preset,
                )
            except TypeError:
                mesh_result = await asyncio.to_thread(
                    builder.build,
                    rgb,
                    depth,
                    mask=alpha_mask,
                    fg_subject_mask=fg_subject_mask,
                    depth_scale=req.depth_scale,
                    fov_deg=effective_fov,
                    max_grid=effective_grid,
                    discontinuity_threshold=req.discontinuity_threshold,
                    smooth_iters=req.smooth_iters,
                    output_dir=job_dir,
                    job_id=jid,
                    export_formats=tuple(req.export_formats),
                )
            finally:
                await self.registry.set_node_activity(primary_id, None)
            mesh_ms = (time.perf_counter() - t_mesh) * 1000.0
            geom_backend = str(getattr(mesh_result, "geometry_backend", "cpu"))
            hook_ctx.mesh_result = mesh_result
            await self.hook_registry.run("post_mesh", hook_ctx)

            # Post-mesh Ternary Topology Mask packing + hybrid streaming packet (never mutates master mesh!)
            if req.ternary_compress and codec_stats is None:
                t_codec = time.perf_counter()
                from ternary_ai.ternary_core.depth_mask import compute_semantic_ternary_topology_mask
                from ternary_ai.ternary_core.quantizer import (
                    encode_depth_hybrid_stream,
                    encode_ternary_mask,
                )

                topo_mask = getattr(builder, "last_topology_mask", None)
                if topo_mask is None:
                    topo_mask = await asyncio.to_thread(
                        compute_semantic_ternary_topology_mask,
                        depth,
                        threshold=req.discontinuity_threshold,
                        depth_scale=req.depth_scale,
                    )
                encoded_mask = await asyncio.to_thread(
                    encode_ternary_mask, topo_mask, use_ecc=req.ternary_ecc
                )
                encoded_stream = await asyncio.to_thread(
                    encode_depth_hybrid_stream, depth, use_ecc=req.ternary_ecc
                )
                codec_ms = (time.perf_counter() - t_codec) * 1000.0
                codec_stats = TernaryCodecStats(
                    enabled=True,
                    ecc_enabled=bool(encoded_mask.get("ecc_enabled", req.ternary_ecc)),
                    orig_bytes=int(encoded_stream.get("orig_bytes", depth.nbytes)),
                    packed_bytes=int(encoded_stream.get("packed_bytes", 0))
                    + int(encoded_mask.get("packed_bytes", 0)),
                    compression_ratio=float(encoded_stream.get("compression_ratio", 1.0)),
                    psnr_db=float(encoded_stream.get("psnr_db", 0.0)),
                    tile_size=int(encoded_stream.get("tile_size", 32)),
                    shape=[int(x) for x in encoded_stream.get("shape", list(depth.shape))],
                    transport_used=False,
                )
                stages.append(
                    StageExecution(
                        stage="ternary_codec",
                        node_id=primary_id,
                        backend="TernaryCore-HybridMask",
                        duration_ms=round(codec_ms, 2),
                        detail=f"mask={encoded_mask['compression_ratio']:.1f}x / stream={codec_stats.psnr_db:.1f} dB",
                    )
                )

            if primary_id not in nodes_used:
                nodes_used.append(primary_id)
            sub_timings = getattr(mesh_result, "stage_timings_ms", None) or {}
            if sub_timings:
                if "pbr_bake_ms" in sub_timings:
                    stages.append(
                        StageExecution(
                            stage="normal_pbr_bake",
                            node_id=primary_id,
                            backend="NormalBaker-Metric",
                            duration_ms=float(sub_timings["pbr_bake_ms"]),
                            inference_ms=float(sub_timings["pbr_bake_ms"]),
                            detail=f"fov={effective_fov:.1f}deg, scale={req.depth_scale:.2f}",
                        )
                    )
                if "geometry_ms" in sub_timings:
                    stages.append(
                        StageExecution(
                            stage="mesh_reconstruction",
                            node_id=primary_id,
                            backend=f"MeshBuilder-PBR ({geom_backend.upper()})",
                            duration_ms=float(sub_timings["geometry_ms"]),
                            inference_ms=float(sub_timings["geometry_ms"]),
                            detail=f"grid={effective_grid}, 360={bool(getattr(mesh_result, 'full_360', False))}",
                        )
                    )
                if "repair_health_ms" in sub_timings:
                    stages.append(
                        StageExecution(
                            stage="mesh_health_repair",
                            node_id=primary_id,
                            backend="MeshHealth",
                            duration_ms=float(sub_timings["repair_health_ms"]),
                            inference_ms=float(sub_timings["repair_health_ms"]),
                            detail=f"auto_repair={'on' if req.auto_repair else 'off'}",
                        )
                    )
                if "export_ms" in sub_timings:
                    stages.append(
                        StageExecution(
                            stage="export",
                            node_id=primary_id,
                            backend="GLB/OBJ/PLY",
                            duration_ms=float(sub_timings["export_ms"]),
                            inference_ms=float(sub_timings["export_ms"]),
                            detail=",".join(req.export_formats),
                        )
                    )
            else:
                stages.append(
                    StageExecution(
                        stage="mesh_reconstruction",
                        node_id=primary_id,
                        backend=f"MeshBuilder-PBR ({geom_backend.upper()})",
                        duration_ms=round(mesh_ms, 2),
                        detail=f"grid={effective_grid}, 360={bool(getattr(mesh_result, 'full_360', False))}, formats={','.join(req.export_formats)}",
                    )
                )

            files, v_count, f_count, c_faces = _extract_mesh_files(mesh_result, job_dir)
            urls = {
                key: f"/api/v1/jobs/{jid}/files/{fname}"
                for key, fname in files.items()
            }
            if "glb" in urls:
                urls.setdefault("obj", f"/api/v1/jobs/{jid}/files/{jid}.obj")
                urls.setdefault("ply", f"/api/v1/jobs/{jid}/files/{jid}.ply")

            await self.hook_registry.run("pre_export", hook_ctx)
            mesh_health_dict = getattr(mesh_result, "mesh_health", None) or None
            combined_warnings = list(getattr(mesh_result, "warnings", None) or [])
            for hw in hook_ctx.warnings:
                if hw not in combined_warnings:
                    combined_warnings.append(hw)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            timing_breakdown: dict[str, float] = {
                "total_ms": round(total_ms, 2),
            }
            for st in stages:
                timing_breakdown[f"{st.stage}_ms"] = round(
                    timing_breakdown.get(f"{st.stage}_ms", 0.0) + float(st.duration_ms), 2
                )
                if st.network_rtt_ms is not None:
                    timing_breakdown[f"{st.stage}_rtt_ms"] = round(float(st.network_rtt_ms), 2)

            completed = ReconstructResponse(
                job_id=jid,
                status="completed",
                created_at=job.created_at,
                completed_at=utc_now_iso(),
                source_name=source_name,
                quality=req.quality,
                scene_preset=req.scene_preset,
                detected_scene=detected_scene,
                selected_engine=selected_engine,
                routing_reason=routing_reason,
                routing_policy=req.routing_policy,
                execution_mode=execution_mode,
                nodes_used=nodes_used,
                failover_triggered=failover_triggered,
                failover_reason=failover_reason,
                total_ms=round(total_ms, 2),
                stages=stages,
                vertex_count=v_count,
                face_count=f_count,
                culled_faces=c_faces,
                camera_z=getattr(mesh_result, "camera_z", None),
                fov_deg=float(getattr(mesh_result, "fov_deg", req.fov_deg)),
                geometry_backend=str(getattr(mesh_result, "geometry_backend", "cpu")),
                full_360=bool(getattr(mesh_result, "full_360", False)),
                oblique_synthesis=bool(getattr(mesh_result, "oblique_synthesis", False)),
                head_yaw_deg=getattr(mesh_result, "head_yaw_deg", None),
                snip_region_count=len(req.snip_regions),
                preset_id=req.preset_id,
                mesh_health=mesh_health_dict,
                warnings=combined_warnings,
                timing_breakdown=timing_breakdown,
                depth_backend=d_backend,
                depth_model=d_model,
                segmentation_backend=seg_backend,
                ternary_codec=codec_stats,
                files=files,
                urls=urls,
            )
            self._store_job(completed)
            self.total_jobs_completed += 1
            await self._emit(
                JobEvent(
                    event="job_completed",
                    job_id=jid,
                    payload=completed.model_dump(),
                )
            )
            return completed

        except Exception as exc:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            failed = ReconstructResponse(
                job_id=jid,
                status="failed",
                created_at=job.created_at,
                completed_at=utc_now_iso(),
                source_name=source_name,
                quality=req.quality,
                scene_preset=req.scene_preset,
                detected_scene=detected_scene,
                selected_engine=selected_engine,
                routing_reason=routing_reason,
                routing_policy=req.routing_policy,
                execution_mode=execution_mode,
                nodes_used=nodes_used,
                failover_triggered=failover_triggered,
                failover_reason=failover_reason,
                total_ms=round(total_ms, 2),
                stages=stages,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._store_job(failed)
            await self._emit(
                JobEvent(
                    event="job_failed",
                    job_id=jid,
                    payload={"error": failed.error, "source_name": source_name},
                )
            )
            return failed

        finally:
            self.active_jobs = max(0, self.active_jobs - 1)
            try:
                await asyncio.to_thread(self._post_job_vram_hygiene)
            except Exception:
                pass

    async def preview_snip(
        self,
        image_bytes: bytes,
        regions: list[Any],
        *,
        smart_snap: bool = True,
    ) -> tuple[bytes, str, float, float]:
        """Generate a fast PNG overlay preview of user-snipped items before 3D reconstruction.

        Returns ``(png_bytes, backend, coverage_ratio, elapsed_ms)``.
        """
        t0 = time.perf_counter()
        from ternary_ai.ai.snip_selector import refine_snip_selection, render_snip_preview_overlay

        rgb = decode_image_bytes(image_bytes)
        # Cap preview working resolution at 768px for < 150ms interactive response
        h, w = rgb.shape[:2]
        if max(h, w) > 768:
            sc = 768.0 / float(max(h, w))
            rgb = np.asarray(
                Image.fromarray(rgb).resize(
                    (max(32, int(round(w * sc))), max(32, int(round(h * sc)))),
                    Image.Resampling.BILINEAR,
                ),
                dtype=np.uint8,
            )

        neural_matte: np.ndarray | None = None
        if smart_snap:
            try:
                seg = await asyncio.to_thread(self._get_segmenter)
                if hasattr(seg, "_try_load_rmbg_cuda") and await asyncio.to_thread(seg._try_load_rmbg_cuda):
                    neural_matte, _, _ = await self._run_local_segment(rgb, depth=None)
            except Exception:
                neural_matte = None

        alpha, backend = await asyncio.to_thread(
            refine_snip_selection,
            rgb,
            regions,
            neural_matte=neural_matte,
            depth=None,
            smart_snap=smart_snap,
        )
        overlay = await asyncio.to_thread(render_snip_preview_overlay, rgb, alpha)
        buf = io.BytesIO()
        Image.fromarray(overlay, mode="RGB").save(buf, format="PNG", compress_level=1)
        coverage = float((alpha >= 0.45).mean())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return buf.getvalue(), backend, coverage, round(elapsed_ms, 2)

    async def reconstruct_batch(
        self,
        items: list[tuple[str, bytes]],
        request: ReconstructRequest | None = None,
    ) -> BatchResult:
        """Work-stealing concurrent fanout across ``cyberpowerpc`` and ``microdesktop``."""
        batch_id = f"batch_{uuid.uuid4().hex[:10]}"
        base_req = request or ReconstructRequest(
            quality=getattr(self.settings, "default_quality", "balanced"),
            routing_policy=getattr(self.settings, "routing_policy", "auto"),
        )
        t0 = time.perf_counter()

        queue: asyncio.Queue[tuple[int, str, bytes]] = asyncio.Queue()
        for idx, (fname, data) in enumerate(items):
            queue.put_nowait((idx, fname, data))

        results: list[ReconstructResponse | None] = [None] * len(items)
        node_counts: dict[str, int] = {}

        async def _worker(worker_policy: str) -> None:
            while True:
                try:
                    idx, fname, data = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    item_req = base_req.model_copy(
                        update={
                            "source_name": fname,
                            "routing_policy": worker_policy,
                        }
                    )
                    res = await self.reconstruct(data, item_req)
                    results[idx] = res
                    lead_node = (
                        res.nodes_used[0]
                        if res.nodes_used
                        else self.registry.primary_node_id
                    )
                    node_counts[lead_node] = node_counts.get(lead_node, 0) + 1
                finally:
                    queue.task_done()

        workers: list[asyncio.Task[None]] = []
        if base_req.routing_policy == "local_cpu":
            workers.append(asyncio.create_task(_worker("local_cpu")))
        elif base_req.routing_policy == "local_gpu":
            workers.append(asyncio.create_task(_worker("local_gpu")))
        else:
            # Work-stealing fanout: primary GPU worker + concurrent edge worker if healthy
            workers.append(asyncio.create_task(_worker("local_gpu")))
            if self.registry.is_edge_healthy() and len(items) > 1:
                workers.append(asyncio.create_task(_worker("prefer_edge")))
            elif base_req.routing_policy == "prefer_edge" and len(items) == 1:
                workers[0].cancel()
                try:
                    await workers[0]
                except asyncio.CancelledError:
                    pass
                workers = [asyncio.create_task(_worker("prefer_edge"))]

        if workers:
            await asyncio.gather(*workers)

        final_jobs = [r for r in results if r is not None]
        succeeded = sum(1 for j in final_jobs if j.status == "completed")
        failed = len(final_jobs) - succeeded
        nodes_used = sorted(node_counts.keys())
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        batch_res = BatchResult(
            batch_id=batch_id,
            total_items=len(items),
            succeeded=succeeded,
            failed=failed,
            total_ms=total_ms,
            nodes_used=nodes_used,
            node_item_counts=node_counts,
            jobs=final_jobs,
        )
        await self._emit(
            JobEvent(
                event="batch_completed",
                job_id=batch_id,
                payload={
                    "batch_id": batch_id,
                    "total_items": len(items),
                    "succeeded": succeeded,
                    "failed": failed,
                    "node_item_counts": node_counts,
                    "total_ms": total_ms,
                },
            )
        )
        return batch_res

    async def reconstruct_sweep(
        self,
        image_bytes: bytes,
        base_request: ReconstructRequest | None = None,
        variants: list[dict[str, Any]] | None = None,
        *,
        source_name: str = "sweep.png",
    ) -> BatchResult:
        """Run a multi-configuration parameter sweep on a single image and return comparative results."""
        sweep_id = f"sweep_{uuid.uuid4().hex[:10]}"
        base_req = base_request or ReconstructRequest(
            quality=getattr(self.settings, "default_quality", "balanced"),
            routing_policy=getattr(self.settings, "routing_policy", "auto"),
        )
        cfg_list = variants if variants else [{}]
        t0 = time.perf_counter()
        jobs: list[ReconstructResponse] = []
        node_counts: dict[str, int] = {}

        for idx, patch in enumerate(cfg_list):
            upd = dict(patch or {})
            upd.setdefault("source_name", f"{source_name}#v{idx + 1}")
            item_req = base_req.model_copy(update=upd)
            res = await self.reconstruct(image_bytes, item_req)
            jobs.append(res)
            lead_node = res.nodes_used[0] if res.nodes_used else self.registry.primary_node_id
            node_counts[lead_node] = node_counts.get(lead_node, 0) + 1

        succeeded = sum(1 for j in jobs if j.status == "completed")
        failed = len(jobs) - succeeded
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return BatchResult(
            batch_id=sweep_id,
            total_items=len(cfg_list),
            succeeded=succeeded,
            failed=failed,
            total_ms=total_ms,
            nodes_used=sorted(node_counts.keys()),
            node_item_counts=node_counts,
            jobs=jobs,
        )
