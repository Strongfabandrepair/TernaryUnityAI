"""AI depth estimation, foreground matting, model registry, and 3D PBR mesh builder."""

from ternary_ai.ai.depth_gpu import DepthResult, GPUDepthEstimator, normalize_depth, to_rgb_uint8
from ternary_ai.ai.depth_onnx import ONNXDepthEstimator, PROVIDER_PRIORITY, select_onnx_providers
from ternary_ai.ai.gpu_geometry import (
    bilateral_depth_gpu,
    fit_ransac_line_gpu,
    fit_ransac_plane_gpu,
    is_cuda_geometry_available,
    solve_harmonic_interpolation_gpu,
    solve_screened_poisson_gpu,
)
from ternary_ai.ai.head_3dmm_360 import (
    Head3DMMFit,
    build_closed_360_back_shell,
    detect_ear_protrusion_mask,
    fit_3dmm_head_pose,
    synthesize_oblique_unwrapped_foreground,
)
from ternary_ai.ai.normal_baker import (
    bake_pbr_maps,
    compute_focal_length_px,
    disparity_to_z,
)
from ternary_ai.ai.mesh_builder import MeshBuilder, MeshBuildResult, compute_pbr_maps, depth_to_colormap
from ternary_ai.ai.mesh_health import MeshHealthReport, analyze_mesh_health, repair_mesh_topology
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
from ternary_ai.ai.snip_selector import (
    rasterize_snip_regions,
    refine_snip_selection,
    render_snip_preview_overlay,
)
from ternary_ai.ai.xdna2_npu import (
    XDNA2_QUANT_PROFILES,
    XDNA2QuantProfile,
    build_vitisai_provider_options,
    detect_xdna2_environment,
    generate_vaip_config,
    get_xdna2_profile,
    list_xdna2_profiles,
    quantize_onnx_for_xdna2,
)

__all__ = [
    "DepthResult",
    "ForegroundSegmenter",
    "GPUDepthEstimator",
    "Head3DMMFit",
    "MODEL_REGISTRY",
    "MeshBuildResult",
    "MeshBuilder",
    "MeshHealthReport",
    "ModelSpec",
    "ONNXDepthEstimator",
    "PROVIDER_PRIORITY",
    "QUALITY_TO_HF_MODEL",
    "XDNA2QuantProfile",
    "XDNA2_QUANT_PROFILES",
    "bake_pbr_maps",
    "bilateral_depth_gpu",
    "build_closed_360_back_shell",
    "build_vitisai_provider_options",
    "compute_focal_length_px",
    "compute_pbr_maps",
    "compute_sha256",
    "depth_to_colormap",
    "detect_ear_protrusion_mask",
    "detect_xdna2_environment",
    "disparity_to_z",
    "ensure_model",
    "fit_3dmm_head_pose",
    "fit_ransac_line_gpu",
    "fit_ransac_plane_gpu",
    "generate_vaip_config",
    "get_model_spec",
    "get_xdna2_profile",
    "is_cuda_geometry_available",
    "list_models",
    "list_xdna2_profiles",
    "normalize_depth",
    "quantize_onnx_for_xdna2",
    "rasterize_snip_regions",
    "refine_snip_selection",
    "render_snip_preview_overlay",
    "repair_mesh_topology",
    "analyze_mesh_health",
    "resolve_cached_model_path",
    "select_onnx_providers",
    "solve_harmonic_interpolation_gpu",
    "solve_screened_poisson_gpu",
    "synthesize_oblique_unwrapped_foreground",
    "to_rgb_uint8",
    "verify_onnx_model",
]
