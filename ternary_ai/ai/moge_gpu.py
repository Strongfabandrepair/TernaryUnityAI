"""Microsoft MoGe-2 GPU estimator for landscapes, architecture, and open-world 3D.

Uses ``Ruicheng/moge-2-vitl-normal`` (CVPR Oral) to jointly predict metric 3D
point maps, high-accuracy surface normals, and camera focal length / FOV in a
single forward pass on CUDA (RTX 5070 BF16/FP16) or CPU fallback.
"""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .depth_gpu import normalize_depth, to_rgb_uint8

logger = logging.getLogger(__name__)

MOGE2_MODEL_ID = "Ruicheng/moge-2-vitl-normal"


@dataclass
class MoGe2Result:
    """Output bundle from Microsoft MoGe-2 inference."""

    depth: np.ndarray
    inference_ms: float
    backend: str
    model_id: str
    device: str
    input_shape: tuple[int, int]
    fov_deg: float | None = None
    normals: np.ndarray | None = None
    mask: np.ndarray | None = None


def is_moge2_available() -> bool:
    """Return True if the ``moge`` v2 package is importable."""
    try:
        from moge.model.v2 import MoGeModel  # noqa: F401

        return True
    except Exception:
        return False


class MoGe2Estimator:
    """Lazy-loading Microsoft MoGe-2 (ViT-L Normal) estimator."""

    def __init__(
        self,
        *,
        model_id: str = MOGE2_MODEL_ID,
        device: str | None = None,
        use_fp16: bool = True,
    ) -> None:
        self.model_id = model_id
        self._requested_device = device
        self.use_fp16 = use_fp16
        self._lock = threading.Lock()
        self._model: Any = None
        self._device: str | None = None
        self._device_label: str | None = None
        self._on_cpu: bool = False

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            if self._on_cpu and self._device:
                self._model.to(self._device)
                self._on_cpu = False
            return
        import torch
        from moge.model.v2 import MoGeModel

        if self._requested_device:
            dev = self._requested_device
        elif torch.cuda.is_available():
            dev = "cuda:0"
        else:
            dev = "cpu"

        self._device = dev
        if dev.startswith("cuda") and torch.cuda.is_available():
            self._device_label = f"{dev} ({torch.cuda.get_device_name(0)})"
        else:
            self._device_label = "cpu"

        source = self.model_id
        try:
            from pathlib import Path
            from huggingface_hub import snapshot_download

            snap_dir = snapshot_download(self.model_id, local_files_only=True)
            pt_file = Path(snap_dir) / "model.pt"
            if pt_file.is_file():
                source = str(pt_file)
        except Exception:
            source = self.model_id

        logger.info("Loading Microsoft MoGe-2 '%s' on %s", self.model_id, self._device_label)
        try:
            model = MoGeModel.from_pretrained(source)
        except Exception:
            model = MoGeModel.from_pretrained(self.model_id)
        model.to(dev)
        model.eval()
        self._model = model
        self._on_cpu = False

    def estimate(
        self,
        image: Any,
        *,
        resolution_level: int = 6,
    ) -> MoGe2Result:
        """Predict normalized inverse-depth disparity, normals, and FOV via MoGe-2."""
        import torch

        rgb = to_rgb_uint8(image)
        orig_h, orig_w = rgb.shape[:2]

        with self._lock:
            self._ensure_loaded()
            assert self._model is not None
            assert self._device is not None
            assert self._device_label is not None

            is_cuda = self._device.startswith("cuda")
            tensor = (
                torch.from_numpy(rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .to(self._device)
            )

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.inference_mode():
                output = self._model.infer(
                    tensor,
                    resolution_level=resolution_level,
                    use_fp16=bool(self.use_fp16 and is_cuda),
                )

            if is_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Metric distance in meters (smaller = nearer) -> normalized inverse depth (larger = nearer)
            raw_depth = output["depth"].detach().float().cpu().numpy()
            valid_mask = output.get("mask")
            mask_np: np.ndarray | None = None
            if valid_mask is not None:
                mask_np = valid_mask.detach().cpu().numpy().astype(bool)

            finite_sel = np.isfinite(raw_depth) & (raw_depth > 1e-4)
            if mask_np is not None and mask_np.shape == raw_depth.shape:
                finite_sel = finite_sel & mask_np

            finite_vals = raw_depth[finite_sel]
            if finite_vals.size > 0:
                d_lo = max(0.05, float(np.percentile(finite_vals, 0.5)))
                d_hi = max(d_lo + 0.1, float(np.percentile(finite_vals, 99.5)))
                clamped_m = np.clip(
                    np.nan_to_num(raw_depth, nan=d_hi, posinf=d_hi, neginf=d_lo),
                    d_lo,
                    d_hi,
                )
                inv_depth = 1.0 / clamped_m
            else:
                inv_depth = np.zeros((orig_h, orig_w), dtype=np.float32)

            depth_np = normalize_depth(inv_depth)

            # Extract direct neural surface normals if available (H, W, 3)
            normals_np: np.ndarray | None = None
            raw_norm = output.get("normal")
            if raw_norm is not None:
                try:
                    n = raw_norm.detach().float().cpu().numpy()
                    if n.ndim == 3 and n.shape[:2] == (orig_h, orig_w) and n.shape[2] == 3:
                        n = np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0)
                        n_len = np.linalg.norm(n, axis=-1, keepdims=True)
                        normals_np = (n / np.maximum(n_len, 1e-6)).astype(np.float32)
                except Exception:
                    normals_np = None

            # Extract horizontal camera FOV from normalized intrinsics matrix
            est_fov_deg: float | None = None
            intr = output.get("intrinsics")
            if intr is not None:
                try:
                    k = intr.detach().float().cpu().numpy()
                    fx = float(k[0, 0])
                    if np.isfinite(fx) and fx > 0.05:
                        fov_rad = 2.0 * math.atan(0.5 / fx)
                        fv = math.degrees(fov_rad)
                        if 20.0 <= fv <= 115.0:
                            est_fov_deg = round(fv, 2)
                except Exception:
                    est_fov_deg = None

            backend = "moge2-cuda" if is_cuda else "moge2-cpu"
            del tensor, output
            return MoGe2Result(
                depth=depth_np,
                inference_ms=round(elapsed_ms, 2),
                backend=backend,
                model_id=self.model_id,
                device=self._device_label,
                input_shape=(orig_h, orig_w),
                fov_deg=est_fov_deg,
                normals=normals_np,
                mask=mask_np,
            )

    def offload_to_cpu(self) -> None:
        """Move MoGe-2 weights to CPU RAM so CUDA VRAM clears with fast PCIe reload."""
        with self._lock:
            if self._model is not None and not self._on_cpu:
                self._model.to("cpu")
                self._on_cpu = True
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def unload(self) -> None:
        """Release model weights and reclaim CUDA VRAM."""
        with self._lock:
            self._model = None
            self._on_cpu = False
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
