"""Comprehensive tests for TernaryUnityAI v2 distributed compute, edge worker, and FastAPI server."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ternary_ai.ai.depth_gpu import DepthResult
from ternary_ai.ai.mesh_builder import MeshBuilder
from ternary_ai.ai.segmentation import ForegroundSegmenter
from ternary_ai.cli import build_parser
from ternary_ai.config import ClusterSettings
from ternary_ai.distributed.edge_server import create_edge_app
from ternary_ai.distributed.legacy_zmq import LegacyZMQBridge
from ternary_ai.distributed.registry import CircuitState, NodeRegistry
from ternary_ai.distributed.scheduler import DistributedScheduler
from ternary_ai.distributed.schemas import ReconstructRequest
from ternary_ai.distributed.telemetry import collect_local_telemetry
from ternary_ai.server.app import create_app
from ternary_ai.ternary_core.quantizer import decode_depth_ternary


# ── Deterministic Test Fixtures & Fakes ──────────────────────────────────────


def make_test_png_bytes(width: int = 96, height: int = 72) -> bytes:
    """Create a synthetic scene PNG with a bright foreground circle on dark background."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.5, height * 0.5
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    # Background gradient
    rgb[:, :, 0] = np.clip((xx / width) * 60, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = 25
    rgb[:, :, 2] = 55
    # Foreground sphere
    fg = dist < min(width, height) * 0.3
    rgb[fg, 0] = 220
    rgb[fg, 1] = 190
    rgb[fg, 2] = 110
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def make_synthetic_depth(height: int, width: int) -> np.ndarray:
    """Deterministic depth map with clear foreground sphere & background plane."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width * 0.5, height * 0.5
    r = min(width, height) * 0.3
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    depth = np.full((height, width), 0.15, dtype=np.float32)
    fg = dist < r
    depth[fg] = 0.72 + 0.25 * np.sqrt(np.clip(1.0 - (dist[fg] / r) ** 2, 0.0, 1.0))
    return depth


class FakeGPUDepthEstimator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def estimate(self, image: np.ndarray, *, quality: str = "balanced") -> DepthResult:
        self.calls.append(quality)
        h, w = image.shape[:2]
        return DepthResult(
            depth=make_synthetic_depth(h, w),
            inference_ms=14.2,
            backend="pytorch-cuda-fake",
            model_id=f"depth-anything/Depth-Anything-V2-{quality.title()}-hf",
            device="cuda:0",
            input_shape=(h, w),
        )


class FakeONNXDepthEstimator:
    def __init__(self, provider: str = "DmlExecutionProvider") -> None:
        self.active_provider = provider
        self.available_providers = [provider, "CPUExecutionProvider"]
        self.model_id = "onnx-community/depth-anything-v2-small"
        self.calls: int = 0

    def estimate(self, image: np.ndarray) -> DepthResult:
        self.calls += 1
        h, w = image.shape[:2]
        return DepthResult(
            depth=make_synthetic_depth(h, w),
            inference_ms=9.5,
            backend=f"onnx:{self.active_provider}",
            model_id=self.model_id,
            device=self.active_provider,
            input_shape=(h, w),
        )


class FakeSegmenter:
    def __init__(self, backend: str = "saliency-fake") -> None:
        self.backend = backend
        self.calls: int = 0

    def segment(
        self, image: np.ndarray, *, depth: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, str]:
        self.calls += 1
        h, w = image.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2)
        mask = (dist < min(h, w) * 0.35).astype(np.float32)
        return mask, 4.1, self.backend


def _make_settings(tmp_path: Path) -> ClusterSettings:
    return ClusterSettings(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        edge_host_lan=None,
        edge_host_tailscale="microdesktop",
        edge_port=8091,
        routing_policy="auto",
        default_quality="balanced",
    )


# ── 1. Telemetry Tests ───────────────────────────────────────────────────────


def test_local_telemetry_collects_valid_metrics() -> None:
    metrics = collect_local_telemetry(include_gpu=True)
    assert metrics.hostname
    assert metrics.cpu_cores_logical >= 1
    assert metrics.ram_total_gb >= 0.0
    assert isinstance(metrics.onnx_providers, list)


# ── 2. NodeRegistry & Circuit Breaker Tests ──────────────────────────────────


@pytest.mark.asyncio
async def test_registry_dual_endpoint_lan_fallback_to_tailscale() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "192.0.2.10" in str(request.url):
            raise httpx.ConnectError("LAN unreachable")
        return httpx.Response(
            200,
            json={
                "hostname": "MICRODESKTOP",
                "active_onnx_provider": "DmlExecutionProvider",
                "onnx_providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
                "cpu_percent": 18.5,
                "ram_used_gb": 6.1,
                "ram_total_gb": 15.5,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
        reg = NodeRegistry(
            edge_host_lan="192.0.2.10",
            edge_host_tailscale="microdesktop",
            edge_port=8091,
            http_client=client,
        )
        status = await reg.probe_remote_node(force=True)
        assert status.status == "online"
        assert status.circuit_state == "HEALTHY"
        assert status.active_endpoint == "http://microdesktop:8091"
        assert status.metrics.active_onnx_provider == "DmlExecutionProvider"
        assert any("192.0.2.10:8091/health" in u for u in seen_urls)
        assert any("microdesktop:8091/health" in u for u in seen_urls)


@pytest.mark.asyncio
async def test_registry_internal_client_disables_proxy_env() -> None:
    reg = NodeRegistry(edge_host_tailscale="microdesktop", edge_port=8091)
    client = reg._ensure_client()
    try:
        assert client._trust_env is False
    finally:
        await reg.stop()


@pytest.mark.asyncio
async def test_circuit_breaker_full_lifecycle_transitions() -> None:
    """Verify HEALTHY -> degraded -> OPEN -> HALF_OPEN -> HEALTHY transitions."""
    now = [100.0]
    remote_online = [False]
    state_events: list[tuple[str, str]] = []

    async def on_change(node: Any) -> None:
        state_events.append((node.status, node.circuit_state))

    def handler(request: httpx.Request) -> httpx.Response:
        if remote_online[0]:
            return httpx.Response(
                200,
                json={"hostname": "MICRODESKTOP", "active_onnx_provider": "VitisAIExecutionProvider"},
            )
        raise httpx.ConnectTimeout("timed out")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), trust_env=False
    ) as client:
        reg = NodeRegistry(
            edge_host_tailscale="microdesktop",
            edge_port=8091,
            failure_threshold=2,
            recovery_cooldown_s=15.0,
            http_client=client,
            on_state_change=on_change,
            clock=lambda: now[0],
        )

        # Failure 1 -> degraded, circuit still HEALTHY
        s1 = await reg.probe_remote_node(force=False)
        assert s1.status == "degraded"
        assert s1.circuit_state == CircuitState.HEALTHY.value
        assert s1.consecutive_failures == 1

        # Failure 2 -> trips circuit to OPEN & offline
        s2 = await reg.probe_remote_node(force=False)
        assert s2.status == "offline"
        assert s2.circuit_state == CircuitState.OPEN.value
        assert reg.is_edge_healthy() is False

        # During cooldown (<15s), non-forced probe does NOT hit network and stays OPEN
        now[0] += 5.0
        remote_online[0] = True
        s3 = await reg.probe_remote_node(force=False)
        assert s3.circuit_state == CircuitState.OPEN.value

        # After cooldown (>=15s), probe transitions OPEN -> HALF_OPEN -> HEALTHY
        now[0] += 11.0
        s4 = await reg.probe_remote_node(force=False)
        assert s4.status == "online"
        assert s4.circuit_state == CircuitState.HEALTHY.value
        assert s4.consecutive_failures == 0
        assert reg.is_edge_healthy() is True

        # Verify HALF_OPEN failure trips immediately back to OPEN
        remote_online[0] = False
        await reg.probe_remote_node(force=False)  # degraded (1)
        await reg.probe_remote_node(force=False)  # OPEN (2)
        now[0] += 20.0
        s5 = await reg.probe_remote_node(force=False)  # HALF_OPEN -> fail -> OPEN
        assert s5.circuit_state == CircuitState.OPEN.value
        assert s5.status == "offline"

        # Forced manual probe bypasses cooldown and recovers immediately
        remote_online[0] = True
        s6 = await reg.probe_remote_node(force=True)
        assert s6.status == "online"
        assert s6.circuit_state == CircuitState.HEALTHY.value
        assert len(state_events) >= 3


# ── 3. Edge Worker Server Tests ──────────────────────────────────────────────


def test_edge_server_health_depth_ternary_segment_and_auth() -> None:
    fake_onnx = FakeONNXDepthEstimator(provider="VitisAIExecutionProvider")
    fake_seg = FakeSegmenter(backend="birefnet-onnx:VitisAIExecutionProvider")
    edge_app = create_edge_app(
        api_key="super-secret-test-token",
        depth_estimator=fake_onnx,
        segmenter=fake_seg,
    )
    img_bytes = make_test_png_bytes(64, 48)

    with TestClient(edge_app) as client:
        # Health endpoint
        r_health = client.get("/health")
        assert r_health.status_code == 200
        hdata = r_health.json()
        assert hdata["status"] == "ok"
        assert hdata["auth_enabled"] is True
        assert hdata["active_onnx_provider"] == "VitisAIExecutionProvider"

        # Auth rejected without key
        r_unauth = client.post(
            "/edge/v1/depth", files={"file": ("test.png", img_bytes, "image/png")}
        )
        assert r_unauth.status_code == 401

        headers = {"X-Ternary-Key": "super-secret-test-token"}

        # Depth raw float16
        r_raw = client.post(
            "/edge/v1/depth",
            headers=headers,
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"ternary_compress": "false"},
        )
        assert r_raw.status_code == 200
        d_raw = r_raw.json()
        assert d_raw["encoding"] == "float16_b64"
        assert d_raw["width"] == 64 and d_raw["height"] == 48

        # Depth ternary 5-trit/byte + ECC roundtrip
        r_tern = client.post(
            "/edge/v1/depth",
            headers=headers,
            files={"file": ("test.png", img_bytes, "image/png")},
            data={"ternary_compress": "true", "ternary_ecc": "true"},
        )
        assert r_tern.status_code == 200
        d_tern = r_tern.json()
        assert d_tern["encoding"] == "ternary_5trit"
        assert d_tern["ternary_meta"]["ecc_enabled"] is True
        assert d_tern["ternary_meta"]["compression_ratio"] > 5.0
        decoded = decode_depth_ternary(
            {**d_tern["ternary_meta"], "payload_b64": d_tern["payload_b64"]}
        )
        assert decoded.shape == (48, 64)

        # Segment endpoint
        r_seg = client.post(
            "/edge/v1/segment",
            headers=headers,
            files={"file": ("test.png", img_bytes, "image/png")},
        )
        assert r_seg.status_code == 200
        s_data = r_seg.json()
        assert s_data["encoding"] == "uint8_b64"
        raw_mask = np.frombuffer(base64.b64decode(s_data["payload_b64"]), dtype=np.uint8)
        assert raw_mask.size == 48 * 64


# ── 4. DistributedScheduler Routing, Parallelism & Failover Tests ────────────


@pytest.mark.asyncio
async def test_scheduler_fast_offloads_to_edge_and_fails_over_when_offline(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    fake_gpu = FakeGPUDepthEstimator()
    fake_onnx_edge = FakeONNXDepthEstimator(provider="DmlExecutionProvider")
    fake_seg_edge = FakeSegmenter(backend="edge-saliency")
    edge_app = create_edge_app(
        depth_estimator=fake_onnx_edge, segmenter=fake_seg_edge
    )

    transport = httpx.ASGITransport(app=edge_app)
    img_bytes = make_test_png_bytes(80, 60)

    async with httpx.AsyncClient(transport=transport, trust_env=False) as edge_client:
        reg = NodeRegistry(
            edge_host_tailscale="microdesktop",
            edge_port=8091,
            http_client=edge_client,
        )
        await reg.probe_remote_node(force=True)
        assert reg.is_edge_healthy() is True

        sched = DistributedScheduler(
            settings=settings,
            registry=reg,
            gpu_depth_estimator=fake_gpu,
            onnx_depth_estimator=FakeONNXDepthEstimator("CPUExecutionProvider"),
            segmenter=ForegroundSegmenter(use_onnx=False),
            mesh_builder=MeshBuilder(),
            http_client=edge_client,
        )

        # 1) auto + fast -> offloads to microdesktop with 5-trit ternary transport
        res_fast = await sched.reconstruct(
            img_bytes,
            ReconstructRequest(
                quality="fast",
                routing_policy="auto",
                max_grid=64,
                ternary_compress=True,
                source_name="fast_edge.png",
            ),
        )
        assert res_fast.status == "completed"
        assert res_fast.execution_mode == "edge_offload"
        assert res_fast.failover_triggered is False
        assert "microdesktop" in res_fast.nodes_used
        assert res_fast.ternary_codec is not None
        assert res_fast.ternary_codec.transport_used is True
        assert fake_onnx_edge.calls == 1
        assert len(fake_gpu.calls) == 0

        # Verify valid GLB header and artifacts on disk
        glb_path = sched.get_job_dir(res_fast.job_id) / res_fast.files["glb"]
        assert glb_path.is_file()
        assert glb_path.read_bytes()[:4] == b"glTF"
        assert res_fast.face_count > 0

        # 2) auto + high -> parallel GPU depth on cyberpowerpc + edge segment on microdesktop
        res_high = await sched.reconstruct(
            img_bytes,
            ReconstructRequest(
                quality="high",
                routing_policy="auto",
                max_grid=64,
                isolate_foreground=True,
                source_name="high_parallel.png",
            ),
        )
        assert res_high.status == "completed"
        assert res_high.execution_mode == "distributed_parallel"
        assert "cyberpowerpc" in res_high.nodes_used
        assert "microdesktop" in res_high.nodes_used
        assert fake_gpu.calls[-1] == "high"
        assert fake_seg_edge.calls == 1

        # 3) local_gpu stays strictly local even with edge online
        res_local = await sched.reconstruct(
            img_bytes,
            ReconstructRequest(
                quality="balanced",
                routing_policy="local_gpu",
                max_grid=64,
            ),
        )
        assert res_local.execution_mode == "local_gpu"
        assert res_local.nodes_used == ["cyberpowerpc"]

        # 4) Work-stealing batch fanout uses BOTH cyberpowerpc and microdesktop
        batch = await sched.reconstruct_batch(
            [(f"frame_{i}.png", img_bytes) for i in range(4)],
            ReconstructRequest(quality="fast", routing_policy="auto", max_grid=64),
        )
        assert batch.succeeded == 4
        assert batch.failed == 0
        assert "cyberpowerpc" in batch.node_item_counts
        assert "microdesktop" in batch.node_item_counts

    # 5) Failover test: edge is completely offline -> zero job errors!
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("edge offline")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(offline_handler), trust_env=False
    ) as dead_client:
        reg_off = NodeRegistry(
            edge_host_tailscale="microdesktop",
            edge_port=8091,
            http_client=dead_client,
        )
        await reg_off.probe_remote_node(force=True)
        await reg_off.probe_remote_node(force=True)
        assert reg_off.is_edge_healthy() is False

        sched_off = DistributedScheduler(
            settings=settings,
            registry=reg_off,
            gpu_depth_estimator=fake_gpu,
            segmenter=ForegroundSegmenter(use_onnx=False),
            mesh_builder=MeshBuilder(),
            http_client=dead_client,
        )
        res_failover = await sched_off.reconstruct(
            img_bytes,
            ReconstructRequest(
                quality="fast",
                routing_policy="prefer_edge",
                max_grid=64,
            ),
        )
        assert res_failover.status == "completed"
        assert res_failover.failover_triggered is True
        assert res_failover.execution_mode == "failover_local"
        assert res_failover.nodes_used == ["cyberpowerpc"]


# ── 5. FastAPI Server, WebSockets & Legacy ZMQ Tests ─────────────────────────


def test_fastapi_server_routes_and_websockets(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    reg = NodeRegistry(edge_host_tailscale="microdesktop", edge_port=8091)
    reg.refresh_primary_metrics()
    sched = DistributedScheduler(
        settings=settings,
        registry=reg,
        gpu_depth_estimator=FakeGPUDepthEstimator(),
        onnx_depth_estimator=FakeONNXDepthEstimator("CPUExecutionProvider"),
        segmenter=ForegroundSegmenter(use_onnx=False),
        mesh_builder=MeshBuilder(),
    )
    app = create_app(
        settings=settings,
        registry=reg,
        scheduler=sched,
        start_background_tasks=False,
    )
    img_bytes = make_test_png_bytes(80, 60)

    with TestClient(app) as client:
        # Static studio UI & favicon
        assert client.get("/").status_code == 200
        assert client.get("/favicon.ico").status_code in (200, 204)

        # Health, nodes, models, samples, ternary benchmark
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_nodes = client.get("/api/v1/nodes")
        assert r_nodes.status_code == 200
        assert len(r_nodes.json()["nodes"]) == 2

        r_models = client.get("/api/v1/models")
        assert r_models.status_code == 200
        assert isinstance(r_models.json()["models"], list)

        r_samples = client.get("/api/v1/samples")
        assert r_samples.status_code == 200
        samples = r_samples.json()["samples"]
        assert len(samples) >= 3
        if any(s["name"] == "studio_sculpture" and s["available"] for s in samples):
            assert client.get("/api/v1/samples/studio_sculpture/image").status_code == 200
            r_sample_rec = client.post(
                "/api/v1/samples/studio_sculpture/reconstruct",
                json={"quality": "fast", "routing_policy": "local_gpu", "max_grid": 64},
            )
            assert r_sample_rec.status_code == 200
            assert r_sample_rec.json()["status"] == "completed"

        r_bench = client.get("/api/v1/ternary/benchmark")
        assert r_bench.status_code == 200
        assert r_bench.json()["status"] == "ok"

        # Reconstruct upload -> job lookup -> file download
        r_rec = client.post(
            "/api/v1/reconstruct",
            files={"file": ("scene.png", img_bytes, "image/png")},
            data={
                "quality": "balanced",
                "routing_policy": "local_gpu",
                "max_grid": "64",
                "ternary_compress": "true",
            },
        )
        assert r_rec.status_code == 200
        job = r_rec.json()
        jid = job["job_id"]
        assert job["status"] == "completed"
        assert "glb" in job["urls"]

        assert client.get(f"/api/v1/jobs/{jid}").status_code == 200
        assert len(client.get("/api/v1/jobs").json()["jobs"]) >= 1

        # Download GLB (and verify Unity alias `{job_id}.glb` works)
        r_glb = client.get(f"/api/v1/jobs/{jid}/files/{jid}.glb")
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"

        # Path traversal guard
        r_bad = client.get(f"/api/v1/jobs/{jid}/files/..%5Csecret.txt")
        assert r_bad.status_code in (400, 403, 404)

        # Batch upload
        r_batch = client.post(
            "/api/v1/batch",
            files=[
                ("files", ("a.png", img_bytes, "image/png")),
                ("files", ("b.png", img_bytes, "image/png")),
            ],
            data={"routing_policy": "local_gpu", "quality": "fast"},
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["succeeded"] == 2

        # Unity WebSocket protocol
        with client.websocket_connect("/ws/unity") as ws:
            hello = ws.receive_json()
            assert hello["event"] == "connected"
            ws.send_json({"command": "ping"})
            pong = ws.receive_json()
            assert pong["event"] == "pong"
            ws.send_json({"command": "status"})
            snap = ws.receive_json()
            assert snap["event"] == "cluster_snapshot"

        # Telemetry WebSocket stream
        with client.websocket_connect("/ws/telemetry") as ws:
            msg = ws.receive_json()
            assert msg["event"] == "cluster_snapshot"
            assert "cluster" in msg


@pytest.mark.asyncio
async def test_legacy_zmq_bridge_handler(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    reg = NodeRegistry(edge_host_tailscale="microdesktop", edge_port=8091)
    sched = DistributedScheduler(
        settings=settings,
        registry=reg,
        gpu_depth_estimator=FakeGPUDepthEstimator(),
        segmenter=ForegroundSegmenter(use_onnx=False),
        mesh_builder=MeshBuilder(),
    )
    bridge = LegacyZMQBridge(sched, port=5555)
    ping = await bridge.handle_payload({"command": "ping"})
    assert ping["status"] == "ok"

    b64_img = base64.b64encode(make_test_png_bytes(64, 48)).decode("ascii")
    rec = await bridge.handle_payload(
        {
            "command": "reconstruct",
            "image_b64": b64_img,
            "routing_policy": "local_gpu",
            "quality": "fast",
        }
    )
    assert rec["status"] == "completed"
    assert rec["result"]["face_count"] > 0


def test_cli_subcommands_parse_cleanly() -> None:
    parser = build_parser()
    assert parser.parse_args(["serve", "--port", "8080"]).command == "serve"
    assert parser.parse_args(["edge", "--port", "8091"]).command == "edge"
    assert parser.parse_args(["reconstruct", "img.png", "--quality", "high"]).command == "reconstruct"
    assert parser.parse_args(["batch", "examples/sample_scenes"]).command == "batch"
    assert parser.parse_args(["doctor", "--json"]).command == "doctor"
    assert parser.parse_args(["download-models", "--all"]).command == "download-models"
    assert parser.parse_args(["benchmark"]).command == "benchmark"
