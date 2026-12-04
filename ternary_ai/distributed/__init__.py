"""Distributed compute layer for TernaryUnityAI v2.

Provides hardware telemetry, dual-endpoint node registry with circuit breaker,
heterogeneous GPU+NPU job scheduling, lightweight edge worker server, and an
optional legacy ZeroMQ bridge.
"""

from .registry import CircuitState, NodeRegistry
from .scheduler import DistributedScheduler
from .schemas import (
    BatchResult,
    ClusterSnapshot,
    EdgeInferenceResponse,
    JobEvent,
    NodeMetrics,
    NodeStatus,
    ReconstructRequest,
    ReconstructResponse,
)
from .telemetry import HardwareTelemetryCollector, collect_local_telemetry

__all__ = [
    "BatchResult",
    "CircuitState",
    "ClusterSnapshot",
    "DistributedScheduler",
    "EdgeInferenceResponse",
    "HardwareTelemetryCollector",
    "JobEvent",
    "NodeMetrics",
    "NodeRegistry",
    "NodeStatus",
    "ReconstructRequest",
    "ReconstructResponse",
    "collect_local_telemetry",
]
