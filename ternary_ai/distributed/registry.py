"""Cluster node registry, dual-endpoint discovery, and circuit breaker.

Manages the primary workstation (``cyberpowerpc``) and the remote edge NPU/iGPU
worker (``microdesktop``, Beelink SER9 on port 8091).

Key networking guarantee:
All HTTP clients talking to LAN / Tailscale cluster peers explicitly pass
``trust_env=False`` to ``httpx.AsyncClient`` so local outbound HTTP proxies
(such as ``http_proxy=http://127.0.0.1:8399``) never intercept node-to-node RPCs.
"""

from __future__ import annotations

import asyncio
import enum
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .schemas import ClusterSnapshot, NodeMetrics, NodeStatus, utc_now_iso
from .telemetry import HardwareTelemetryCollector


class CircuitState(str, enum.Enum):
    """Per-node circuit-breaker state."""

    HEALTHY = "HEALTHY"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


@dataclass
class ManagedNode:
    """Internal mutable state for a registered cluster node."""

    node_id: str
    name: str
    role: str  # "primary" | "edge"
    hardware_label: str
    endpoints: list[str] = field(default_factory=list)
    active_endpoint: str | None = None
    status: str = "offline"
    circuit_state: CircuitState = CircuitState.HEALTHY
    consecutive_failures: int = 0
    opened_at_mono: float | None = None
    rtt_ms: float | None = None
    last_checked_at: str | None = None
    last_healthy_at: str | None = None
    last_error: str | None = None
    jobs_completed: int = 0
    total_inference_ms: float = 0.0
    active_task: str | None = None
    metrics: NodeMetrics = field(default_factory=NodeMetrics)

    def to_schema(self) -> NodeStatus:
        avg_ms = (
            round(self.total_inference_ms / self.jobs_completed, 2)
            if self.jobs_completed > 0
            else None
        )
        return NodeStatus(
            node_id=self.node_id,
            name=self.name,
            role="primary" if self.role == "primary" else "edge",
            hardware_label=self.hardware_label,
            status=self.status,  # type: ignore[arg-type]
            circuit_state=self.circuit_state.value,  # type: ignore[arg-type]
            active_endpoint=self.active_endpoint,
            endpoints=list(self.endpoints),
            rtt_ms=self.rtt_ms,
            consecutive_failures=self.consecutive_failures,
            last_checked_at=self.last_checked_at,
            last_healthy_at=self.last_healthy_at,
            last_error=self.last_error,
            jobs_completed=self.jobs_completed,
            avg_inference_ms=avg_ms,
            active_task=self.active_task,
            metrics=self.metrics,
        )


def _normalize_endpoint(host: str, port: int) -> str:
    cleaned = host.strip().rstrip("/")
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return f"http://{cleaned}:{port}"


class NodeRegistry:
    """Tracks cluster nodes, runs heartbeats, and enforces circuit breakers."""

    def __init__(
        self,
        *,
        primary_node_id: str = "cyberpowerpc",
        edge_node_id: str = "microdesktop",
        edge_host_lan: str | None = None,
        edge_host_tailscale: str | None = "microdesktop",
        edge_port: int = 8091,
        edge_api_key: str | None = None,
        heartbeat_interval_s: float = 5.0,
        probe_timeout_s: float = 1.5,
        failure_threshold: int = 2,
        recovery_cooldown_s: float = 15.0,
        telemetry_collector: HardwareTelemetryCollector | None = None,
        http_client: httpx.AsyncClient | None = None,
        on_state_change: Callable[[NodeStatus], Awaitable[None]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.primary_node_id = primary_node_id
        self.edge_node_id = edge_node_id
        self.edge_api_key = edge_api_key
        self.heartbeat_interval_s = heartbeat_interval_s
        self.probe_timeout_s = probe_timeout_s
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_cooldown_s = recovery_cooldown_s
        self._telemetry = telemetry_collector or HardwareTelemetryCollector()
        self._external_client = http_client is not None
        self._client = http_client
        self._on_state_change = on_state_change
        self._clock = clock or time.monotonic

        self._heartbeat_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._lock = asyncio.Lock()

        edge_endpoints: list[str] = []
        if edge_host_lan:
            edge_endpoints.append(_normalize_endpoint(edge_host_lan, edge_port))
        if edge_host_tailscale:
            ts_ep = _normalize_endpoint(edge_host_tailscale, edge_port)
            if ts_ep not in edge_endpoints:
                edge_endpoints.append(ts_ep)

        self._nodes: dict[str, ManagedNode] = {
            primary_node_id: ManagedNode(
                node_id=primary_node_id,
                name="cyberpowerpc (Primary)",
                role="primary",
                hardware_label="Intel i9-14900F + NVIDIA RTX 5070 12GB",
                endpoints=["local://cyberpowerpc"],
                active_endpoint="local://cyberpowerpc",
                status="online",
                circuit_state=CircuitState.HEALTHY,
                rtt_ms=0.0,
            ),
            edge_node_id: ManagedNode(
                node_id=edge_node_id,
                name="microdesktop (Beelink SER9 Edge)",
                role="edge",
                hardware_label="AMD Ryzen AI 9 HX 370 (XDNA 2 NPU + Radeon 890M)",
                endpoints=edge_endpoints,
                active_endpoint=None,
                status="offline",
                circuit_state=CircuitState.HEALTHY,
            ),
        }

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            # CRITICAL: trust_env=False prevents local HTTP_PROXY from hijacking
            # LAN or Tailscale peer traffic.
            self._client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(self.probe_timeout_s),
            )
        return self._client

    def _edge_headers(self) -> dict[str, str]:
        if self.edge_api_key:
            return {"X-Ternary-Key": self.edge_api_key}
        return {}

    async def start(self) -> None:
        """Start the background heartbeat task and collect initial state."""
        self.refresh_primary_metrics()
        self._stop_event.clear()
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(), name="ternary-node-heartbeat"
            )

    async def stop(self) -> None:
        """Stop the background heartbeat task and close owned HTTP clients."""
        self._stop_event.set()
        if self._heartbeat_task is not None:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
            self._heartbeat_task = None
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.refresh_primary_metrics()
                await self.probe_remote_node(self.edge_node_id, force=False)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(), timeout=self.heartbeat_interval_s
                )
            except asyncio.TimeoutError:
                continue

    def refresh_primary_metrics(
        self, loaded_models: list[str] | None = None
    ) -> NodeStatus:
        """Refresh local hardware telemetry for the primary workstation."""
        primary = self._nodes[self.primary_node_id]
        primary.metrics = self._telemetry.collect(
            include_gpu=True, loaded_models=loaded_models
        )
        primary.status = "online"
        primary.circuit_state = CircuitState.HEALTHY
        primary.last_checked_at = utc_now_iso()
        primary.last_healthy_at = primary.last_checked_at
        if primary.metrics.gpu_name:
            primary.hardware_label = (
                f"{primary.metrics.cpu_cores_logical}T CPU + {primary.metrics.gpu_name}"
            )
        return primary.to_schema()

    def get_node(self, node_id: str) -> NodeStatus | None:
        node = self._nodes.get(node_id)
        return node.to_schema() if node else None

    def list_nodes(self) -> list[NodeStatus]:
        return [node.to_schema() for node in self._nodes.values()]

    def is_edge_healthy(self, node_id: str | None = None) -> bool:
        """Return True iff the edge node is reachable and its circuit is closed."""
        target = node_id or self.edge_node_id
        node = self._nodes.get(target)
        if node is None:
            return False
        if node.circuit_state == CircuitState.OPEN:
            # Check if cooldown elapsed to allow HALF_OPEN recovery probe
            if (
                node.opened_at_mono is not None
                and (self._clock() - node.opened_at_mono) >= self.recovery_cooldown_s
            ):
                node.circuit_state = CircuitState.HALF_OPEN
            else:
                return False
        return (
            node.status == "online"
            and node.active_endpoint is not None
            and node.circuit_state in (CircuitState.HEALTHY, CircuitState.HALF_OPEN)
        )

    def get_edge_endpoint(self, node_id: str | None = None) -> str | None:
        target = node_id or self.edge_node_id
        node = self._nodes.get(target)
        if node is None:
            return None
        return node.active_endpoint

    def record_job_completion(self, node_id: str, duration_ms: float) -> None:
        """Update per-node job counter and running average latency."""
        node = self._nodes.get(node_id)
        if node is None:
            return
        node.jobs_completed += 1
        node.total_inference_ms += max(0.0, float(duration_ms))

    async def set_node_activity(self, node_id: str, active_task: str | None) -> None:
        """Update a node's live in-flight task label and push immediate WS telemetry."""
        node = self._nodes.get(node_id)
        if node is None:
            return
        if node.active_task == active_task:
            return
        node.active_task = active_task
        if self._on_state_change is not None:
            try:
                await self._on_state_change(node.to_schema())
            except Exception:
                pass

    async def record_remote_success(
        self,
        node_id: str,
        *,
        endpoint: str,
        rtt_ms: float,
        health_payload: dict[str, Any] | None = None,
    ) -> NodeStatus:
        """Mark a remote node healthy and close its circuit breaker."""
        notify_schema: NodeStatus | None = None
        async with self._lock:
            node = self._nodes[node_id]
            prev = (node.status, node.circuit_state)
            node.active_endpoint = endpoint
            node.rtt_ms = round(rtt_ms, 2)
            node.status = "online"
            node.circuit_state = CircuitState.HEALTHY
            node.consecutive_failures = 0
            node.opened_at_mono = None
            node.last_error = None
            now_iso = utc_now_iso()
            node.last_checked_at = now_iso
            node.last_healthy_at = now_iso

            if health_payload:
                node.metrics = self._parse_edge_metrics(health_payload)
                provider = node.metrics.active_onnx_provider or "CPUExecutionProvider"
                prov_short = provider.replace("ExecutionProvider", "")
                npu_prof = node.metrics.npu_profile
                xdna_tag = " · XDNA2 Ready" if (node.metrics.xdna2_ready and prov_short != "VitisAI") else ""
                node.hardware_label = (
                    f"Beelink SER9 Edge ({prov_short} · {npu_prof}{xdna_tag})"
                    if npu_prof
                    else f"Beelink SER9 Edge ({prov_short}{xdna_tag})"
                )
                remote_jobs = int(health_payload.get("jobs_completed") or 0)
                if remote_jobs > node.jobs_completed:
                    node.jobs_completed = remote_jobs
                    last_ms = float(health_payload.get("last_inference_ms") or 0.0)
                    if node.total_inference_ms == 0.0 and last_ms > 0.0:
                        node.total_inference_ms = remote_jobs * last_ms

            schema = node.to_schema()
            if (node.status, node.circuit_state) != prev:
                notify_schema = schema

        if notify_schema and self._on_state_change:
            await self._on_state_change(notify_schema)
        return schema

    async def record_remote_failure(self, node_id: str, error: str) -> NodeStatus:
        """Increment failure count and trip the circuit breaker at threshold."""
        notify_schema: NodeStatus | None = None
        async with self._lock:
            node = self._nodes[node_id]
            prev = (node.status, node.circuit_state)
            node.consecutive_failures += 1
            node.last_checked_at = utc_now_iso()
            node.last_error = error
            node.rtt_ms = None

            if (
                node.circuit_state == CircuitState.HALF_OPEN
                or node.consecutive_failures >= self.failure_threshold
            ):
                node.circuit_state = CircuitState.OPEN
                node.opened_at_mono = self._clock()
                node.status = "offline"
                node.active_endpoint = None
            else:
                node.status = "degraded"

            schema = node.to_schema()
            if (node.status, node.circuit_state) != prev:
                notify_schema = schema

        if notify_schema and self._on_state_change:
            await self._on_state_change(notify_schema)
        return schema

    @staticmethod
    def _parse_edge_metrics(payload: dict[str, Any]) -> NodeMetrics:
        return NodeMetrics(
            hostname=str(payload.get("hostname", "microdesktop")),
            platform=str(payload.get("platform", "Windows")),
            cpu_percent=float(payload.get("cpu_percent", 0.0)),
            cpu_cores_physical=int(payload.get("cpu_cores_physical", 0)),
            cpu_cores_logical=int(payload.get("cpu_cores_logical", 0)),
            ram_used_gb=float(payload.get("ram_used_gb", 0.0)),
            ram_total_gb=float(payload.get("ram_total_gb", 0.0)),
            ram_percent=float(payload.get("ram_percent", 0.0)),
            gpu_available=bool(payload.get("gpu_available", False)),
            gpu_name=payload.get("gpu_name"),
            onnx_providers=list(payload.get("onnx_providers", [])),
            active_onnx_provider=payload.get("active_onnx_provider"),
            npu_profile=payload.get("npu_profile"),
            xdna2_ready=bool(payload.get("xdna2_ready", False)),
            uptime_s=float(payload.get("uptime_s", 0.0)),
            loaded_models=list(payload.get("loaded_models", [])),
            collected_at=utc_now_iso(),
        )

    async def probe_remote_node(
        self, node_id: str | None = None, *, force: bool = False
    ) -> NodeStatus:
        """Probe a remote node across its LAN and Tailscale endpoints.

        Respects circuit-breaker cooldown unless ``force=True`` (e.g. manual
        ``POST /api/v1/nodes/probe``).
        """
        target = node_id or self.edge_node_id
        node = self._nodes[target]

        if not node.endpoints:
            return await self.record_remote_failure(
                target, "No remote endpoints configured"
            )

        # Check circuit breaker state before probing
        if node.circuit_state == CircuitState.OPEN:
            elapsed = (
                (self._clock() - node.opened_at_mono)
                if node.opened_at_mono is not None
                else self.recovery_cooldown_s
            )
            if not force and elapsed < self.recovery_cooldown_s:
                return node.to_schema()
            node.circuit_state = CircuitState.HALF_OPEN

        client = self._ensure_client()
        headers = self._edge_headers()
        last_err = "No endpoints responded"

        # Dual-endpoint discovery: LAN first, then Tailscale fallback
        for ep in node.endpoints:
            t0 = time.perf_counter()
            try:
                resp = await client.get(
                    f"{ep}/health",
                    headers=headers,
                    timeout=self.probe_timeout_s,
                )
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    data = resp.json()
                    return await self.record_remote_success(
                        target,
                        endpoint=ep,
                        rtt_ms=rtt_ms,
                        health_payload=data,
                    )
                last_err = f"{ep} returned HTTP {resp.status_code}"
            except Exception as exc:
                last_err = f"{ep}: {type(exc).__name__}: {exc}"

        return await self.record_remote_failure(target, last_err)

    async def probe_all(self, *, force: bool = True) -> list[NodeStatus]:
        """Refresh local primary node and actively probe all remote nodes."""
        self.refresh_primary_metrics()
        for node_id, node in self._nodes.items():
            if node.role == "edge":
                await self.probe_remote_node(node_id, force=force)
        return self.list_nodes()

    def snapshot(
        self,
        *,
        routing_policy: str = "auto",
        default_quality: str = "balanced",
        active_jobs: int = 0,
        total_jobs_completed: int = 0,
    ) -> ClusterSnapshot:
        """Build a serializable snapshot of cluster topology and health."""
        return ClusterSnapshot(
            primary_node_id=self.primary_node_id,
            routing_policy=routing_policy,
            default_quality=default_quality,
            edge_available=self.is_edge_healthy(),
            active_jobs=active_jobs,
            total_jobs_completed=total_jobs_completed,
            nodes=self.list_nodes(),
        )
