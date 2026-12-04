"""AI depth estimation, foreground matting, model registry, and 3D PBR mesh builder."""

from ternary_ai.ai.depth_gpu import DepthResult, GPUDepthEstimator, normalize_depth, to_rgb_uint8
from ternary_ai.ai.depth_onnx import ONNXDepthEstimator, PROVIDER_PRIORITY, select_onnx_providers
from ternary_ai.ai.mesh_builder import MeshBuilder, MeshBuildResult, compute_pbr_maps, depth_to_colormap
from ternary_ai.ai.models import (
    MODEL_REGISTRY,
    QUALITY_TO_HF_MODEL,
    ModelSpec,
    compute_sha256,
    ensure_model,
    get_model_spec,
    list_models,
    resolve_cached_model_path,
    verify_onnx_model,
)
from ternary_ai.ai.segmentation import ForegroundSegmenter

__all__ = [
    "DepthResult",
    "ForegroundSegmenter",
    "GPUDepthEstimator",
    "MODEL_REGISTRY",
    "MeshBuildResult",
    "MeshBuilder",
    "ModelSpec",
    "ONNXDepthEstimator",
    "PROVIDER_PRIORITY",
    "QUALITY_TO_HF_MODEL",
    "compute_pbr_maps",
    "compute_sha256",
    "depth_to_colormap",
    "ensure_model",
    "get_model_spec",
    "list_models",
    "normalize_depth",
    "resolve_cached_model_path",
    "select_onnx_providers",
    "to_rgb_uint8",
    "verify_onnx_model",
]
