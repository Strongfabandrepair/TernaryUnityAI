"""Pydantic v2 schemas for TernaryUnityAI distributed compute and REST/WS APIs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class NodeMetrics(BaseModel):
    """Live hardware metrics reported by a cluster node."""

    model_config = ConfigDict(extra="allow")

    hostname: str = "unknown"
    platform: str = "unknown"
    cpu_percent: float = 0.0
    cpu_cores_physical: int = 0
    cpu_cores_logical: int = 0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    gpu_available: bool = False
    gpu_name: str | None = None
    gpu_vram_used_mb: float = 0.0
    gpu_vram_total_mb: float = 0.0
    gpu_utilization_percent: float | None = None
    gpu_temperature_c: float | None = None
    gpu_compute_capability: str | None = None
    onnx_providers: list[str] = Field(default_factory=list)
    active_onnx_provider: str | None = None
    npu_profile: str | None = None
    xdna2_ready: bool = False
    uptime_s: float = 0.0
    loaded_models: list[str] = Field(default_factory=list)
    collected_at: str = Field(default_factory=utc_now_iso)


class NodeStatus(BaseModel):
    """Status and circuit-breaker state for a single cluster node."""

    model_config = ConfigDict(extra="allow")

    node_id: str
    name: str
    role: Literal["primary", "edge"] = "primary"
    hardware_label: str = ""
    status: Literal["online", "degraded", "offline"] = "offline"
    circuit_state: Literal["HEALTHY", "OPEN", "HALF_OPEN"] = "HEALTHY"
    active_endpoint: str | None = None
    endpoints: list[str] = Field(default_factory=list)
    rtt_ms: float | None = None
    consecutive_failures: int = 0
    last_checked_at: str | None = None
    last_healthy_at: str | None = None
    last_error: str | None = None
    jobs_completed: int = 0
    avg_inference_ms: float | None = None
    active_task: str | None = None
    metrics: NodeMetrics = Field(default_factory=NodeMetrics)


class SnipRegion(BaseModel):
    """Normalized [0, 1] user-drawn snip region selecting or excluding an item."""

    kind: Literal["rect", "lasso", "brush"] = "rect"
    mode: Literal["include", "exclude"] = "include"
    bbox: list[float] | None = None
    points: list[list[float]] | None = None
    radius: float = Field(default=0.035, ge=0.005, le=0.25)


class ReconstructRequest(BaseModel):
    """Parameters controlling a 2D-to-3D reconstruction job."""

    quality: Literal["fast", "balanced", "high", "ultra"] = "balanced"
    scene_preset: Literal["auto", "portrait", "landscape", "object_360", "general"] = "auto"
    routing_policy: Literal["auto", "prefer_edge", "local_gpu", "local_cpu"] = "auto"
    depth_scale: float = Field(default=1.0, ge=0.2, le=5.0)
    fov_deg: float = Field(default=55.0, ge=20.0, le=120.0)
    max_grid: int = Field(default=384, ge=64, le=512)
    discontinuity_threshold: float = Field(default=0.08, ge=0.005, le=0.5)
    smooth_iters: int = Field(default=2, ge=0, le=10)
    isolate_foreground: bool = False
    fast_portrait: bool = False
    oblique_synthesis: bool = True
    full_360: bool = False
    auto_repair: bool = True
    preset_id: str | None = None
    snip_regions: list[SnipRegion] = Field(default_factory=list)
    snip_smart_snap: bool = True
    ternary_compress: bool = True
    ternary_ecc: bool = False
    export_formats: list[Literal["glb", "obj", "ply"]] = Field(
        default_factory=lambda: ["glb", "obj", "ply"]
    )
    source_name: str | None = None


class StageExecution(BaseModel):
    """Timing and execution metadata for an individual pipeline stage."""

    stage: str
    node_id: str
    backend: str
    duration_ms: float
    network_rtt_ms: float | None = None
    inference_ms: float | None = None
    overhead_ms: float | None = None
    detail: str | None = None


class TernaryCodecStats(BaseModel):
    """Metrics produced by balanced-ternary 5-trit/byte depth quantization."""

    enabled: bool = True
    ecc_enabled: bool = False
    orig_bytes: int = 0
    packed_bytes: int = 0
    compression_ratio: float = 1.0
    psnr_db: float = 0.0
    tile_size: int = 32
    shape: list[int] = Field(default_factory=list)
    transport_used: bool = False


class ReconstructResponse(BaseModel):
    """Complete result of a 2D-to-3D reconstruction job."""

    model_config = ConfigDict(extra="allow")

    job_id: str
    status: Literal["queued", "running", "completed", "failed"] = "completed"
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None
    source_name: str = "upload.png"
    quality: Literal["fast", "balanced", "high", "ultra"] = "balanced"
    scene_preset: Literal["auto", "portrait", "landscape", "object_360", "general"] = "auto"
    detected_scene: str = "general"
    selected_engine: str = ""
    routing_reason: str | None = None
    routing_policy: Literal["auto", "prefer_edge", "local_gpu", "local_cpu"] = "auto"
    execution_mode: str = "local"
    nodes_used: list[str] = Field(default_factory=list)
    failover_triggered: bool = False
    failover_reason: str | None = None
    total_ms: float = 0.0
    stages: list[StageExecution] = Field(default_factory=list)
    vertex_count: int = 0
    face_count: int = 0
    culled_faces: int = 0
    camera_z: float | None = None
    fov_deg: float = 55.0
    geometry_backend: str = "cpu"
    full_360: bool = False
    oblique_synthesis: bool = False
    head_yaw_deg: float | None = None
    snip_region_count: int = 0
    preset_id: str | None = None
    mesh_health: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    timing_breakdown: dict[str, float] = Field(default_factory=dict)
    depth_backend: str = ""
    depth_model: str = ""
    segmentation_backend: str | None = None
    ternary_codec: TernaryCodecStats | None = None
    files: dict[str, str] = Field(default_factory=dict)
    urls: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


class BatchResult(BaseModel):
    """Aggregated response for a distributed batch reconstruction job."""

    batch_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    total_items: int
    succeeded: int
    failed: int
    total_ms: float
    nodes_used: list[str] = Field(default_factory=list)
    node_item_counts: dict[str, int] = Field(default_factory=dict)
    jobs: list[ReconstructResponse] = Field(default_factory=list)


class JobEvent(BaseModel):
    """Real-time job lifecycle event published over WebSockets."""

    event: Literal[
        "job_queued",
        "job_started",
        "job_stage",
        "job_completed",
        "job_failed",
        "batch_completed",
        "node_state_changed",
    ]
    job_id: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    payload: dict[str, Any] = Field(default_factory=dict)


class ClusterSnapshot(BaseModel):
    """Complete cluster topology and live telemetry snapshot."""

    timestamp: str = Field(default_factory=utc_now_iso)
    primary_node_id: str = "cyberpowerpc"
    routing_policy: str = "auto"
    default_quality: str = "balanced"
    edge_available: bool = False
    active_jobs: int = 0
    total_jobs_completed: int = 0
    nodes: list[NodeStatus] = Field(default_factory=list)


class EdgeInferenceResponse(BaseModel):
    """Response payload from the lightweight microdesktop edge worker."""

    model_config = ConfigDict(extra="allow")

    task: Literal["depth", "segment"]
    node_hostname: str
    provider: str
    model_id: str
    inference_ms: float
    width: int
    height: int
    encoding: Literal[
        "float16_b64",
        "float32_b64",
        "uint8_b64",
        "ternary_5trit",
        "hybrid_f16_ternary",
    ] = "float16_b64"
    payload_b64: str
    ternary_meta: dict[str, Any] | None = None
