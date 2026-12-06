"""Model registry, Hugging Face Hub downloader, and ONNX verification utilities.

Replaces the broken v1 ``download_models.py`` and ``verify_model.py`` scripts with
verified Hugging Face repository IDs, real SHA-256 checksum computation, dynamic
ONNX I/O inspection, and provider-accurate verification.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

ModelKind = Literal["onnx", "hf_transformers", "moge", "hunyuan3d"]
ModelTask = Literal["depth", "segmentation", "mesh_360"]


@dataclass(frozen=True)
class ModelSpec:
    """Immutable metadata for a verified Hugging Face model artifact."""

    key: str
    repo_id: str
    kind: ModelKind
    task: ModelTask
    approx_size_mb: float
    license: str
    description: str
    recommended_for: str
    filename: str | None = None
    fallback_filenames: tuple[str, ...] = ()
    default_input_size: tuple[int, int] = (518, 518)


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "depth-v2-small-onnx": ModelSpec(
        key="depth-v2-small-onnx",
        repo_id="onnx-community/depth-anything-v2-small",
        kind="onnx",
        task="depth",
        filename="onnx/model_fp16.onnx",
        fallback_filenames=("onnx/model.onnx", "onnx/model_quantized.onnx"),
        approx_size_mb=50.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (ONNX FP16) for ultra-fast NPU/DirectML/CPU depth estimation.",
        recommended_for="microdesktop edge worker (VitisAI NPU / DirectML iGPU) and fast previews",
        default_input_size=(518, 518),
    ),
    "depth-v2-base-onnx": ModelSpec(
        key="depth-v2-base-onnx",
        repo_id="onnx-community/depth-anything-v2-base",
        kind="onnx",
        task="depth",
        filename="onnx/model_fp16.onnx",
        fallback_filenames=("onnx/model.onnx", "onnx/model_int8.onnx"),
        approx_size_mb=195.0,
        license="CC-BY-NC-4.0",
        description="Depth Anything V2 Base (ONNX FP16, 97M params) for higher-detail microdesktop balanced offload.",
        recommended_for="microdesktop edge worker (DirectML Radeon 890M) — Balanced tier offload keeping RTX 5070 free",
        default_input_size=(518, 518),
    ),
    "depth-v2-base-onnx-int8": ModelSpec(
        key="depth-v2-base-onnx-int8",
        repo_id="onnx-community/depth-anything-v2-base",
        kind="onnx",
        task="depth",
        filename="onnx/model_quantized.onnx",
        fallback_filenames=("onnx/model_int8.onnx", "onnx/model.onnx"),
        approx_size_mb=98.0,
        license="CC-BY-NC-4.0",
        description="Depth Anything V2 Base (ONNX INT8 quantized) compact edge build.",
        recommended_for="Low-memory edge / AMD XDNA 2 NPU Balanced tier",
        default_input_size=(518, 518),
    ),
    "depth-v2-base-onnx-xdna2-a16w8": ModelSpec(
        key="depth-v2-base-onnx-xdna2-a16w8",
        repo_id="onnx-community/depth-anything-v2-base",
        kind="onnx",
        task="depth",
        filename="onnx/model_xdna2_a16w8.onnx",
        fallback_filenames=("onnx/model_quantized.onnx", "onnx/model_fp16.onnx"),
        approx_size_mb=105.0,
        license="CC-BY-NC-4.0",
        description="Depth Anything V2 Base (AMD XDNA 2 A16W8 static QDQ) quantized via `ternary-ai quantize-npu`.",
        recommended_for="Native AMD Ryzen AI XDNA 2 NPU Balanced tier on Beelink SER9",
        default_input_size=(518, 518),
    ),
    "depth-v2-small-onnx-fp32": ModelSpec(
        key="depth-v2-small-onnx-fp32",
        repo_id="onnx-community/depth-anything-v2-small",
        kind="onnx",
        task="depth",
        filename="onnx/model.onnx",
        fallback_filenames=("onnx/model_fp16.onnx",),
        approx_size_mb=99.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (ONNX FP32) full-precision cross-provider ONNX export.",
        recommended_for="CPU / universal ONNX Runtime fallback",
        default_input_size=(518, 518),
    ),
    "depth-v2-small-onnx-int8": ModelSpec(
        key="depth-v2-small-onnx-int8",
        repo_id="onnx-community/depth-anything-v2-small",
        kind="onnx",
        task="depth",
        filename="onnx/model_quantized.onnx",
        fallback_filenames=("onnx/model_int8.onnx", "onnx/model.onnx"),
        approx_size_mb=27.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (ONNX INT8 A8W8 quantized) compact edge build.",
        recommended_for="Low-memory edge / AMD XDNA 2 NPU (xdna2_int8_a8w8) / rapid batch throughput",
        default_input_size=(518, 518),
    ),
    "depth-v2-small-onnx-xdna2-a16w8": ModelSpec(
        key="depth-v2-small-onnx-xdna2-a16w8",
        repo_id="onnx-community/depth-anything-v2-small",
        kind="onnx",
        task="depth",
        filename="onnx/model_xdna2_a16w8.onnx",
        fallback_filenames=("onnx/model_quantized.onnx", "onnx/model_fp16.onnx"),
        approx_size_mb=32.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (AMD XDNA 2 A16W8 static QDQ) quantized via `ternary-ai quantize-npu`.",
        recommended_for="Native AMD Ryzen AI XDNA 2 NPU (Beelink SER9) — recommended ViT depth profile",
        default_input_size=(518, 518),
    ),
    "depth-v2-small-onnx-xdna2-bf16": ModelSpec(
        key="depth-v2-small-onnx-xdna2-bf16",
        repo_id="onnx-community/depth-anything-v2-small",
        kind="onnx",
        task="depth",
        filename="onnx/model_xdna2_bf16.onnx",
        fallback_filenames=("onnx/model_fp16.onnx", "onnx/model.onnx"),
        approx_size_mb=50.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (AMD XDNA 2 native BF16) zero-calibration-drop NPU profile.",
        recommended_for="Native AMD Ryzen AI XDNA 2 NPU (Beelink SER9) — maximum depth fidelity",
        default_input_size=(518, 518),
    ),
    "depth-v2-small-hf": ModelSpec(
        key="depth-v2-small-hf",
        repo_id="depth-anything/Depth-Anything-V2-Small-hf",
        kind="hf_transformers",
        task="depth",
        approx_size_mb=99.0,
        license="Apache-2.0",
        description="Depth Anything V2 Small (PyTorch / Transformers Safetensors).",
        recommended_for="Fast tier on CUDA GPU or CPU",
        default_input_size=(518, 518),
    ),
    "depth-v2-base-hf": ModelSpec(
        key="depth-v2-base-hf",
        repo_id="depth-anything/Depth-Anything-V2-Base-hf",
        kind="hf_transformers",
        task="depth",
        approx_size_mb=390.0,
        license="CC-BY-NC-4.0",
        description="Depth Anything V2 Base (97M params, PyTorch / Transformers).",
        recommended_for="Balanced quality/speed tier on RTX 5070",
        default_input_size=(518, 518),
    ),
    "depth-v2-large-hf": ModelSpec(
        key="depth-v2-large-hf",
        repo_id="depth-anything/Depth-Anything-V2-Large-hf",
        kind="hf_transformers",
        task="depth",
        approx_size_mb=1340.0,
        license="CC-BY-NC-4.0",
        description="Depth Anything V2 Large (335M params, PyTorch / Transformers).",
        recommended_for="High-quality studio reconstruction on RTX 5070 (BF16/FP16)",
        default_input_size=(518, 518),
    ),
    "depth-pro-hf": ModelSpec(
        key="depth-pro-hf",
        repo_id="apple/DepthPro-hf",
        kind="hf_transformers",
        task="depth",
        approx_size_mb=1900.0,
        license="Apple-AMLR (research / non-commercial)",
        description="Apple Depth Pro (High-Res Metric Depth + Auto Focal Length / FOV, razor-sharp hair & object edges).",
        recommended_for="Ultra / Portrait quality tier on RTX 5070 12 GB — sharpest boundaries and automatic camera FOV estimation",
        default_input_size=(1536, 1536),
    ),
    "moge-2-vitl-normal": ModelSpec(
        key="moge-2-vitl-normal",
        repo_id="Ruicheng/moge-2-vitl-normal",
        kind="moge",
        task="depth",
        approx_size_mb=1300.0,
        license="MIT",
        description="Microsoft MoGe-2 ViT-L Normal — metric 3D point maps, direct neural surface normals, and camera intrinsics.",
        recommended_for="Landscapes, architecture, interiors, and open-world scenes on RTX 5070 12 GB",
        default_input_size=(518, 518),
    ),
    "hunyuan3d-2mini-turbo": ModelSpec(
        key="hunyuan3d-2mini-turbo",
        repo_id="tencent/Hunyuan3D-2mini",
        kind="hunyuan3d",
        task="mesh_360",
        approx_size_mb=2600.0,
        license="Tencent Hunyuan3D-2 Community License",
        description="Tencent Hunyuan3D-2mini Turbo (0.6B DiT + ShapeVAE) — true generative watertight 360-degree 3D object meshes.",
        recommended_for="Isolated 360-degree objects, products, sculptures, and snipped items on RTX 5070 12 GB",
        default_input_size=(518, 518),
    ),
    "birefnet-onnx": ModelSpec(
        key="birefnet-onnx",
        repo_id="onnx-community/BiRefNet-ONNX",
        kind="onnx",
        task="segmentation",
        filename="onnx/model_fp16.onnx",
        fallback_filenames=("onnx/model.onnx",),
        approx_size_mb=490.0,
        license="MIT",
        description="BiRefNet ONNX (FP16) high-resolution dichotomous foreground segmentation.",
        recommended_for="Optional neural foreground matting on microdesktop or cyberpowerpc",
        default_input_size=(1024, 1024),
    ),
    "rmbg-1.4-hf": ModelSpec(
        key="rmbg-1.4-hf",
        repo_id="briaai/RMBG-1.4",
        kind="hf_transformers",
        task="segmentation",
        approx_size_mb=176.0,
        license="bria-rmbg-1.4 (non-commercial)",
        description="BRIA RMBG-1.4 PyTorch CUDA neural foreground matte for razor-sharp LDM silhouettes.",
        recommended_for="Optional RTX GPU subject matting for Two-Layer LDM (graceful depth fallback if absent)",
        default_input_size=(1024, 1024),
    ),
}

QUALITY_TO_HF_MODEL: dict[str, str] = {
    "fast": "depth-v2-small-hf",
    "balanced": "depth-v2-base-hf",
    "high": "depth-v2-large-hf",
    "ultra": "depth-pro-hf",
}


def default_models_dir() -> Path:
    """Return the default repository-local models directory."""
    return Path(__file__).resolve().parents[2] / "models"


def get_model_spec(model_key: str) -> ModelSpec:
    """Look up a registered model specification by key."""
    if model_key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise KeyError(f"Unknown model key {model_key!r}. Registered keys: {valid}")
    return MODEL_REGISTRY[model_key]


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the hex SHA-256 digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def resolve_cached_model_path(
    model_key: str,
    models_dir: Path | str | None = None,
) -> Path | None:
    """Return the local path to a cached model if present and valid, else None."""
    spec = get_model_spec(model_key)
    root = Path(models_dir) if models_dir is not None else default_models_dir()
    model_root = root / spec.key

    if spec.kind == "onnx":
        candidates: list[str] = []
        if spec.filename:
            candidates.append(spec.filename)
        candidates.extend(spec.fallback_filenames)

        for rel in candidates:
            for candidate_path in (model_root / rel, model_root / Path(rel).name):
                if candidate_path.is_file() and candidate_path.stat().st_size > 1024:
                    return candidate_path
        # Also detect any non-empty .onnx dropped directly into model_root
        if model_root.is_dir():
            for found in sorted(model_root.rglob("*.onnx")):
                if found.is_file() and found.stat().st_size > 1024:
                    return found
        return None

    # HuggingFace transformers directory
    config_file = model_root / "config.json"
    if config_file.is_file():
        has_weights = any(
            (model_root / name).is_file() and (model_root / name).stat().st_size > 1024
            for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
        )
        if has_weights:
            return model_root
    return None


def ensure_model(
    model_key: str,
    models_dir: Path | str | None = None,
    *,
    force: bool = False,
    revision: str | None = None,
) -> Path:
    """Ensure a model from ``MODEL_REGISTRY`` is downloaded locally and return its Path.

    - For ``kind="onnx"`` models: tries ``spec.filename`` and falls back across
      ``spec.fallback_filenames`` if a specific precision variant is unavailable.
      Returns the local ``.onnx`` file path.
    - For ``kind="hf_transformers"`` models: downloads the Hugging Face repository
      snapshot into ``models_dir / model_key`` and returns that directory path.
    """
    spec = get_model_spec(model_key)
    root = Path(models_dir) if models_dir is not None else default_models_dir()
    root.mkdir(parents=True, exist_ok=True)

    if not force:
        cached = resolve_cached_model_path(model_key, root)
        if cached is not None:
            logger.debug("Using cached model %s at %s", model_key, cached)
            return cached

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required to download models. "
            "Install it with `pip install huggingface-hub`."
        ) from exc

    model_root = root / spec.key
    model_root.mkdir(parents=True, exist_ok=True)

    if spec.kind == "onnx":
        filenames: list[str] = []
        if spec.filename:
            filenames.append(spec.filename)
        for fb in spec.fallback_filenames:
            if fb not in filenames:
                filenames.append(fb)
        if not filenames:
            raise ValueError(f"ONNX model spec {model_key!r} has no filename configured.")

        last_err: Exception | None = None
        for rel_filename in filenames:
            try:
                logger.info(
                    "Downloading ONNX model %s (%s:%s) -> %s",
                    model_key,
                    spec.repo_id,
                    rel_filename,
                    model_root,
                )
                downloaded = Path(
                    hf_hub_download(
                        repo_id=spec.repo_id,
                        filename=rel_filename,
                        revision=revision,
                        local_dir=str(model_root),
                        force_download=force,
                    )
                )
                if downloaded.is_file() and downloaded.stat().st_size > 1024:
                    return downloaded
                raise RuntimeError(f"Downloaded file appears empty/corrupt: {downloaded}")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed fetching %s from %s (%s); trying next fallback if any.",
                    rel_filename,
                    spec.repo_id,
                    exc,
                )
                last_err = exc

        raise RuntimeError(
            f"Could not download ONNX model {model_key!r} from {spec.repo_id} "
            f"(tried {filenames}): {last_err}"
        ) from last_err

    # Hugging Face Transformers snapshot
    logger.info("Downloading HF model snapshot %s (%s) -> %s", model_key, spec.repo_id, model_root)
    snapshot_path = Path(
        snapshot_download(
            repo_id=spec.repo_id,
            revision=revision,
            local_dir=str(model_root),
            force_download=force,
            ignore_patterns=["*.md", "*.png", "*.jpg", "flax_model*", "tf_model*", "*.ot"],
        )
    )
    return snapshot_path


def list_models(models_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return status and metadata dictionaries for every registered model."""
    root = Path(models_dir) if models_dir is not None else default_models_dir()
    entries: list[dict[str, Any]] = []
    for spec in MODEL_REGISTRY.values():
        cached_path = resolve_cached_model_path(spec.key, root)
        size_mb = round(_dir_size_bytes(cached_path) / (1024 * 1024), 2) if cached_path else None
        entries.append(
            {
                "key": spec.key,
                "repo_id": spec.repo_id,
                "kind": spec.kind,
                "task": spec.task,
                "filename": spec.filename,
                "license": spec.license,
                "approx_size_mb": spec.approx_size_mb,
                "description": spec.description,
                "recommended_for": spec.recommended_for,
                "default_input_size": list(spec.default_input_size),
                "cached": cached_path is not None,
                "local_path": str(cached_path) if cached_path is not None else None,
                "size_mb": size_mb,
            }
        )
    return entries


def _onnx_type_to_numpy(ort_type: str) -> np.dtype[Any]:
    mapping = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(uint8)": np.uint8,
        "tensor(bool)": np.bool_,
    }
    return np.dtype(mapping.get(ort_type, np.float32))


def _resolve_dynamic_shape(
    raw_shape: list[Any],
    default_hw: tuple[int, int] = (518, 518),
) -> tuple[int, ...]:
    """Resolve symbolic/dynamic ONNX input dims into concrete positive ints."""
    rank = len(raw_shape)
    resolved: list[int] = []
    for idx, dim in enumerate(raw_shape):
        if isinstance(dim, int) and dim > 0:
            resolved.append(dim)
        elif idx == 0:
            resolved.append(1)
        elif rank == 4 and idx == 1:
            resolved.append(3)
        elif rank == 4 and idx == 2:
            resolved.append(default_hw[0])
        elif rank == 4 and idx == 3:
            resolved.append(default_hw[1])
        else:
            resolved.append(1)
    return tuple(resolved)


def verify_onnx_model(
    path: Path | str,
    *,
    run_dummy_inference: bool = True,
    provider: str | None = None,
    cache_dir: Path | str | None = None,
    default_hw: tuple[int, int] = (518, 518),
) -> dict[str, Any]:
    """Validate an ONNX model file, inspect dynamic I/O, and run a real provider smoke test.

    Unlike the buggy v1 ``verify_model.py``:
    - Never hardcodes ``(1, 3, 518, 518)`` when the graph specifies static dims.
    - Never overwrites the selected accelerated provider with CPU before inference.
    - Gracefully skips ``onnx.checker`` if the optional ``onnx`` package is not installed.
    """
    model_path = Path(path)
    result: dict[str, Any] = {
        "path": str(model_path),
        "exists": model_path.is_file(),
        "valid": False,
        "size_bytes": 0,
        "size_mb": 0.0,
        "sha256": None,
        "onnx_checker": "not_run",
        "available_providers": [],
        "active_provider": None,
        "inputs": [],
        "outputs": [],
        "dummy_inference_ok": False,
        "inference_ms": None,
        "output_shapes": {},
        "error": None,
    }

    if not model_path.is_file():
        result["error"] = f"Model file does not exist: {model_path}"
        return result

    size_bytes = model_path.stat().st_size
    result["size_bytes"] = size_bytes
    result["size_mb"] = round(size_bytes / (1024 * 1024), 3)
    if size_bytes <= 0:
        result["error"] = "Model file is empty (0 bytes)."
        return result

    result["sha256"] = compute_sha256(model_path)

    # Optional structural validation via `onnx` package
    try:
        import onnx  # type: ignore[import-untyped]

        onnx.checker.check_model(str(model_path))
        result["onnx_checker"] = "passed"
    except ImportError:
        result["onnx_checker"] = "skipped (onnx package not installed)"
    except Exception as exc:  # noqa: BLE001
        result["onnx_checker"] = f"failed: {exc}"
        result["error"] = f"ONNX graph check failed: {exc}"
        return result

    try:
        import onnxruntime as ort
    except ImportError as exc:
        result["error"] = f"onnxruntime is not installed: {exc}"
        return result

    available = list(ort.get_available_providers())
    result["available_providers"] = available

    from ternary_ai.ai.depth_onnx import select_onnx_providers

    providers, _ = select_onnx_providers(preferred=provider, cache_dir=cache_dir)

    try:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=providers,
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"Failed to create ONNX Runtime session: {exc}"
        return result

    active_providers = session.get_providers()
    result["active_provider"] = active_providers[0] if active_providers else "unknown"
    result["inputs"] = [
        {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
        for inp in session.get_inputs()
    ]
    result["outputs"] = [
        {"name": out.name, "shape": list(out.shape), "type": out.type}
        for out in session.get_outputs()
    ]

    if not run_dummy_inference:
        result["valid"] = True
        return result

    try:
        rng = np.random.default_rng(42)
        feed: dict[str, np.ndarray] = {}
        for inp in session.get_inputs():
            concrete_shape = _resolve_dynamic_shape(list(inp.shape), default_hw=default_hw)
            np_dtype = _onnx_type_to_numpy(inp.type)
            if np.issubdtype(np_dtype, np.floating):
                tensor = rng.standard_normal(concrete_shape).astype(np_dtype)
            elif np.issubdtype(np_dtype, np.integer):
                tensor = rng.integers(0, 2, size=concrete_shape, dtype=np_dtype)
            else:
                tensor = np.zeros(concrete_shape, dtype=np_dtype)
            feed[inp.name] = tensor

        t0 = time.perf_counter()
        raw_outputs = session.run(None, feed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        out_shapes: dict[str, list[int]] = {}
        for out_meta, arr in zip(session.get_outputs(), raw_outputs):
            np_arr = np.asarray(arr)
            if not np.all(np.isfinite(np_arr)):
                result["error"] = f"Non-finite values in output {out_meta.name!r}"
                return result
            out_shapes[out_meta.name] = list(np_arr.shape)

        result["dummy_inference_ok"] = True
        result["inference_ms"] = round(elapsed_ms, 2)
        result["output_shapes"] = out_shapes
        result["valid"] = True
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"Dummy inference failed on {result['active_provider']}: {exc}"
        return result

    return result
