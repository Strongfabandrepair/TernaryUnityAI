"""Live hardware telemetry for Windows workstations (RTX 5070) and edge nodes.

Supports:
- NVIDIA GPU telemetry via ``pynvml`` (``nvidia-ml-py``), with fallbacks to
  ``torch.cuda`` and dynamic discovery of ``nvidia-smi.exe`` inside Windows
  DriverStore / System32 / Program Files (since ``nvidia-smi`` is often not on PATH).
- CPU usage, core counts, and RAM stats via ``psutil`` (with graceful fallback).
- Available ONNX Runtime execution providers (VitisAI NPU / DirectML / CUDA / CPU).
"""

from __future__ import annotations

import glob
import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from .schemas import NodeMetrics, utc_now_iso

_PROCESS_START_TIME = time.monotonic()

_NVIDIA_SMI_CANDIDATES = (
    r"C:\Windows\System32\nvidia-smi.exe",
    r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
)


def find_nvidia_smi() -> str | None:
    """Locate ``nvidia-smi.exe`` even when it is not on ``PATH``."""
    on_path = shutil.which("nvidia-smi")
    if on_path:
        return on_path

    for candidate in _NVIDIA_SMI_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate

    # Windows DriverStore dynamic lookup (e.g. RTX 5070 on Win11)
    driver_store_glob = (
        r"C:\Windows\System32\DriverStore\FileRepository\nv*\nvidia-smi.exe"
    )
    matches = sorted(glob.glob(driver_store_glob), reverse=True)
    if matches:
        return matches[0]
    return None


def get_onnx_providers() -> list[str]:
    """Return available ONNX Runtime execution providers without crashing."""
    try:
        import onnxruntime as ort  # type: ignore[import-untyped]

        return list(ort.get_available_providers())
    except Exception:
        return []


def select_best_onnx_provider(providers: list[str] | None = None) -> str | None:
    """Pick the highest-priority ONNX provider from available providers."""
    avail = providers if providers is not None else get_onnx_providers()
    priority = (
        "VitisAIExecutionProvider",
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )
    for pref in priority:
        if pref in avail:
            return pref
    return avail[0] if avail else None


class HardwareTelemetryCollector:
    """Collects live CPU, RAM, GPU, and ONNX provider metrics."""

    def __init__(self, start_time: float | None = None) -> None:
        self._start_time = start_time if start_time is not None else _PROCESS_START_TIME
        self._nvml_initialized = False
        self._nvml_failed = False
        self._nvidia_smi_path: str | None = None
        self._nvidia_smi_searched = False
        self._cpu_primed = False
        try:
            import psutil  # type: ignore[import-untyped]

            psutil.cpu_percent(interval=None)
            self._cpu_primed = True
        except Exception:
            pass

    def _query_pynvml(self) -> dict[str, Any] | None:
        if self._nvml_failed:
            return None
        try:
            import pynvml  # type: ignore[import-untyped]

            if not self._nvml_initialized:
                pynvml.nvmlInit()
                self._nvml_initialized = True

            count = pynvml.nvmlDeviceGetCount()
            if count <= 0:
                return None

            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = (
                raw_name.decode("utf-8", errors="replace")
                if isinstance(raw_name, bytes)
                else str(raw_name)
            )
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                temp = float(
                    pynvml.nvmlDeviceGetTemperature(
                        handle, pynvml.NVML_TEMPERATURE_GPU
                    )
                )
            except Exception:
                temp = None

            cc_str: str | None = None
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                cc_str = f"{major}.{minor}"
            except Exception:
                cc_str = None

            return {
                "gpu_available": True,
                "gpu_name": gpu_name,
                "gpu_vram_used_mb": round(mem.used / (1024 * 1024), 1),
                "gpu_vram_total_mb": round(mem.total / (1024 * 1024), 1),
                "gpu_utilization_percent": float(util.gpu),
                "gpu_temperature_c": temp,
                "gpu_compute_capability": cc_str,
            }
        except Exception:
            self._nvml_failed = True
            return None

    def _query_torch_cuda(self) -> dict[str, Any] | None:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
            used_bytes = max(0, total_bytes - free_bytes)
            return {
                "gpu_available": True,
                "gpu_name": props.name,
                "gpu_vram_used_mb": round(used_bytes / (1024 * 1024), 1),
                "gpu_vram_total_mb": round(total_bytes / (1024 * 1024), 1),
                "gpu_utilization_percent": None,
                "gpu_temperature_c": None,
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
        except Exception:
            return None

    def _query_nvidia_smi(self) -> dict[str, Any] | None:
        if not self._nvidia_smi_searched:
            self._nvidia_smi_path = find_nvidia_smi()
            self._nvidia_smi_searched = True
        if not self._nvidia_smi_path:
            return None
        try:
            proc = subprocess.run(
                [
                    self._nvidia_smi_path,
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return None
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                return None
            return {
                "gpu_available": True,
                "gpu_name": parts[0],
                "gpu_vram_used_mb": float(parts[1]),
                "gpu_vram_total_mb": float(parts[2]),
                "gpu_utilization_percent": float(parts[3]),
                "gpu_temperature_c": float(parts[4]),
                "gpu_compute_capability": None,
            }
        except Exception:
            return None

    def _collect_gpu(self) -> dict[str, Any]:
        for fn in (self._query_pynvml, self._query_torch_cuda, self._query_nvidia_smi):
            info = fn()
            if info:
                return info
        return {
            "gpu_available": False,
            "gpu_name": None,
            "gpu_vram_used_mb": 0.0,
            "gpu_vram_total_mb": 0.0,
            "gpu_utilization_percent": None,
            "gpu_temperature_c": None,
            "gpu_compute_capability": None,
        }

    def _collect_cpu_ram(self) -> dict[str, Any]:
        try:
            import psutil  # type: ignore[import-untyped]

            vm = psutil.virtual_memory()
            cpu_pct = float(psutil.cpu_percent(interval=None))
            physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
            logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
            return {
                "cpu_percent": round(cpu_pct, 1),
                "cpu_cores_physical": int(physical),
                "cpu_cores_logical": int(logical),
                "ram_used_gb": round(vm.used / (1024**3), 2),
                "ram_total_gb": round(vm.total / (1024**3), 2),
                "ram_percent": round(float(vm.percent), 1),
            }
        except Exception:
            cores = os.cpu_count() or 1
            return {
                "cpu_percent": 0.0,
                "cpu_cores_physical": cores,
                "cpu_cores_logical": cores,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "ram_percent": 0.0,
            }

    def collect(
        self,
        *,
        include_gpu: bool = True,
        loaded_models: list[str] | None = None,
        active_onnx_provider: str | None = None,
    ) -> NodeMetrics:
        """Collect a complete live ``NodeMetrics`` snapshot."""
        cpu_ram = self._collect_cpu_ram()
        gpu = (
            self._collect_gpu()
            if include_gpu
            else {
                "gpu_available": False,
                "gpu_name": None,
                "gpu_vram_used_mb": 0.0,
                "gpu_vram_total_mb": 0.0,
                "gpu_utilization_percent": None,
                "gpu_temperature_c": None,
                "gpu_compute_capability": None,
            }
        )
        providers = get_onnx_providers()
        best_provider = active_onnx_provider or select_best_onnx_provider(providers)

        return NodeMetrics(
            hostname=socket.gethostname(),
            platform=f"{platform.system()} {platform.release()}",
            **cpu_ram,
            **gpu,
            onnx_providers=providers,
            active_onnx_provider=best_provider,
            uptime_s=round(max(0.0, time.monotonic() - self._start_time), 1),
            loaded_models=list(loaded_models or []),
            collected_at=utc_now_iso(),
        )


_DEFAULT_COLLECTOR = HardwareTelemetryCollector()


def collect_local_telemetry(
    *,
    include_gpu: bool = True,
    loaded_models: list[str] | None = None,
    active_onnx_provider: str | None = None,
) -> NodeMetrics:
    """Convenience helper using the module-level telemetry collector."""
    return _DEFAULT_COLLECTOR.collect(
        include_gpu=include_gpu,
        loaded_models=loaded_models,
        active_onnx_provider=active_onnx_provider,
    )
