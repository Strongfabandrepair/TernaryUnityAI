"""End-to-end smoke tests for TernaryUnityAI v2.0.

Covers:
- Static branding assets (`/`, `/favicon.ico` ICO header, `/static/logo.svg`)
- REST endpoints (`/api/v1/health`, `/api/v1/nodes`, `/api/v1/nodes/probe`,
  `/api/v1/samples`, `/api/v1/samples/studio_sculpture/reconstruct`,
  `/api/v1/batch`, `/api/v1/jobs/{id}/files/{id}.glb`, `/api/v1/ternary/benchmark`)
- Routing policies (`auto`, `local_gpu`, `prefer_edge` offload & failover when edge unreachable)
- Live Uvicorn HTTP + WebSocket (`/ws/telemetry`, `/ws/unity`) end-to-end server run
- CLI smoke checks (`python -m ternary_ai doctor --json`, `python -m ternary_ai benchmark`)
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import trimesh
import uvicorn
import websockets.sync.client as ws_sync
from fastapi.testclient import TestClient

from ternary_ai.ai.depth_gpu import DepthResult
from ternary_ai.ai.mesh_builder import MeshBuilder
from ternary_ai.ai.segmentation import ForegroundSegmenter
from ternary_ai.config import ClusterSettings
from ternary_ai.distributed.edge_server import create_edge_app
from ternary_ai.distributed.registry import NodeRegistry
from ternary_ai.distributed.scheduler import DistributedScheduler
from ternary_ai.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "examples" / "sample_scenes"


# ── Deterministic Lightweight Estimators for Fast, CI-Safe E2E Tests ─────────


def _synthetic_depth_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Create a realistic stepped depth map derived from image luminance + radial falloff."""
    h, w = rgb.shape[:2]
    gray = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    ) / 255.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    radial = np.sqrt(((xx - w * 0.5) / (w * 0.45)) ** 2 + ((yy - h * 0.5) / (h * 0.45)) ** 2)
    fg = (radial < 0.72).astype(np.float32)
    depth = np.clip(0.12 + 0.55 * fg + 0.28 * gray * fg, 0.0, 1.0)
    return depth.astype(np.float32)


class _SmokeGPUDepthEstimator:
    def estimate(self, image: np.ndarray, *, quality: str = "balanced") -> DepthResult:
        h, w = image.shape[:2]
        return DepthResult(
            depth=_synthetic_depth_from_rgb(image),
            inference_ms=11.5,
            backend="pytorch-cuda-smoke",
            model_id=f"depth-anything/Depth-Anything-V2-{quality.title()}-hf",
            device="cuda:0",
            input_shape=(h, w),
        )


class _SmokeONNXDepthEstimator:
    def __init__(self, provider: str = "DmlExecutionProvider") -> None:
        self.active_provider = provider
        self.available_providers = [provider, "CPUExecutionProvider"]
        self.model_id = "onnx-community/depth-anything-v2-small"

    def estimate(self, image: np.ndarray) -> DepthResult:
        h, w = image.shape[:2]
        return DepthResult(
            depth=_synthetic_depth_from_rgb(image),
            inference_ms=68.4,
            backend=f"onnx:{self.active_provider}",
            model_id=self.model_id,
            device=self.active_provider,
            input_shape=(h, w),
        )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_smoke_app(
    tmp_path: Path,
    *,
    edge_client: httpx.AsyncClient | None = None,
    edge_host: str = "127.0.0.1",
    edge_port: int = 8091,
) -> Any:
    settings = ClusterSettings(
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        edge_host_lan=None,
        edge_host_tailscale=edge_host,
        edge_port=edge_port,
        routing_policy="auto",
        default_quality="balanced",
        edge_timeout_s=1.0,
    )
    registry = NodeRegistry(
        edge_host_lan=None,
        edge_host_tailscale=edge_host,
        edge_port=edge_port,
        probe_timeout_s=0.5,
        http_client=edge_client,
    )
    registry.refresh_primary_metrics()
    scheduler = DistributedScheduler(
        settings=settings,
        registry=registry,
        gpu_depth_estimator=_SmokeGPUDepthEstimator(),
        onnx_depth_estimator=_SmokeONNXDepthEstimator("CPUExecutionProvider"),
        segmenter=ForegroundSegmenter(use_onnx=False),
        mesh_builder=MeshBuilder(),
        http_client=edge_client,
    )
    return create_app(
        settings=settings,
        registry=registry,
        scheduler=scheduler,
        start_background_tasks=False,
    )


# ── 1. Branding, Static Assets & Core REST Endpoints (TestClient) ────────────


def test_e2e_branding_health_nodes_samples_and_benchmark(tmp_path: Path) -> None:
    app = _build_smoke_app(tmp_path, edge_host="127.0.0.1", edge_port=_find_free_port())

    with TestClient(app) as client:
        # Dashboard HTML
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "TernaryUnityAI" in r_index.text

        # Favicon ICO magic bytes (00 00 01 00)
        r_ico = client.get("/favicon.ico")
        assert r_ico.status_code == 200
        assert len(r_ico.content) >= 64
        assert r_ico.content[:4] == b"\x00\x00\x01\x00", "Invalid Windows ICO magic header"

        # SVG Logo
        r_svg = client.get("/static/logo.svg")
        assert r_svg.status_code == 200
        assert "<svg" in r_svg.text

        # Health & Nodes
        r_health = client.get("/api/v1/health")
        assert r_health.status_code == 200
        hdata = r_health.json()
        from ternary_ai import __version__

        assert hdata["status"] == "ok"
        assert hdata["service"] == "TernaryUnityAI"
        assert hdata["version"] == __version__

        r_nodes = client.get("/api/v1/nodes")
        assert r_nodes.status_code == 200
        nodes = r_nodes.json()["nodes"]
        assert len(nodes) == 2
        assert {n["role"] for n in nodes} == {"primary", "edge"}

        # Active node probe endpoint
        r_probe = client.post("/api/v1/nodes/probe")
        assert r_probe.status_code == 200
        assert len(r_probe.json()["nodes"]) == 2

        # Samples listing & image retrieval
        r_samples = client.get("/api/v1/samples")
        assert r_samples.status_code == 200
        sample_map = {s["name"]: s for s in r_samples.json()["samples"]}
        for required in ("studio_sculpture", "cyber_archway", "mountain_vista"):
            assert required in sample_map
            assert sample_map[required]["available"] is True
            r_img = client.get(f"/api/v1/samples/{required}/image")
            assert r_img.status_code == 200
            assert r_img.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Ternary Core live benchmark endpoint
        r_bench = client.get("/api/v1/ternary/benchmark")
        assert r_bench.status_code == 200
        bdata = r_bench.json()
        assert bdata["status"] == "ok"
        bench = bdata["benchmark"]
        assert bench["ecc"]["single_error_corrected"] is True
        assert bench["vm"]["result"] == 6765
        assert bench["codec"]["compression_ratio"] > 10.0


# ── 2. Routing Policies, Edge Offload, Automatic Failover & Batch Fanout ─────


def test_e2e_routing_policies_failover_batch_and_glb_validation(tmp_path: Path) -> None:
    # 2A: Live ASGI edge worker simulating microdesktop (DmlExecutionProvider)
    edge_app = create_edge_app(
        depth_estimator=_SmokeONNXDepthEstimator("DmlExecutionProvider"),
        segmenter=ForegroundSegmenter(use_onnx=False),
    )
    edge_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=edge_app), trust_env=False
    )
    app_online = _build_smoke_app(tmp_path / "online", edge_client=edge_client)

    with TestClient(app_online) as client:
        # Probe brings microdesktop online
        probe = client.post("/api/v1/nodes/probe").json()
        assert probe["edge_available"] is True

        # Policy: local_gpu
        r_gpu = client.post(
            "/api/v1/samples/studio_sculpture/reconstruct",
            json={
                "quality": "balanced",
                "routing_policy": "local_gpu",
                "max_grid": 96,
                "ternary_compress": True,
            },
        )
        assert r_gpu.status_code == 200
        j_gpu = r_gpu.json()
        assert j_gpu["status"] == "completed"
        assert j_gpu["execution_mode"] == "local_gpu"
        assert j_gpu["nodes_used"] == ["cyberpowerpc"]
        assert j_gpu["vertex_count"] > 100
        assert j_gpu["face_count"] > 100
        assert j_gpu["culled_faces"] > 0

        # Download GLB via Unity `{job_id}.glb` alias & verify glTF magic + trimesh reload
        jid = j_gpu["job_id"]
        r_glb = client.get(f"/api/v1/jobs/{jid}/files/{jid}.glb")
        assert r_glb.status_code == 200
        assert r_glb.content[:4] == b"glTF"
        glb_tmp = tmp_path / "downloaded.glb"
        glb_tmp.write_bytes(r_glb.content)
        reloaded = trimesh.load(glb_tmp, force="mesh")
        assert len(reloaded.faces) == j_gpu["face_count"]

        # Verify OBJ and PLY downloads too
        assert client.get(f"/api/v1/jobs/{jid}/files/{jid}.obj").status_code == 200
        assert client.get(f"/api/v1/jobs/{jid}/files/{jid}.ply").status_code == 200

        # Policy: auto + fast -> offloads to microdesktop with 5-trit/byte wire transport
        r_auto_fast = client.post(
            "/api/v1/samples/studio_sculpture/reconstruct",
            json={
                "quality": "fast",
                "routing_policy": "auto",
                "max_grid": 96,
                "ternary_compress": True,
            },
        )
        assert r_auto_fast.status_code == 200
        j_edge = r_auto_fast.json()
        assert j_edge["execution_mode"] == "edge_offload"
        assert "microdesktop" in j_edge["nodes_used"]
        assert j_edge["ternary_codec"]["transport_used"] is True
        assert j_edge["ternary_codec"]["compression_ratio"] > 10.0

        # Policy: auto + high -> distributed parallel across BOTH nodes
        r_high = client.post(
            "/api/v1/samples/studio_sculpture/reconstruct",
            json={
                "quality": "high",
                "routing_policy": "auto",
                "isolate_foreground": True,
                "max_grid": 96,
            },
        )
        assert r_high.status_code == 200
        j_high = r_high.json()
        assert j_high["execution_mode"] == "distributed_parallel"
        assert "cyberpowerpc" in j_high["nodes_used"]
        assert "microdesktop" in j_high["nodes_used"]

        # Batch fanout across 3 sample scenes
        r_batch = client.post(
            "/api/v1/batch",
            files=[
                ("files", ("studio_sculpture.png", (SAMPLES_DIR / "studio_sculpture.png").read_bytes(), "image/png")),
                ("files", ("cyber_archway.png", (SAMPLES_DIR / "cyber_archway.png").read_bytes(), "image/png")),
                ("files", ("mountain_vista.png", (SAMPLES_DIR / "mountain_vista.png").read_bytes(), "image/png")),
            ],
            data={"quality": "fast", "routing_policy": "auto"},
        )
        assert r_batch.status_code == 200
        b_res = r_batch.json()
        assert b_res["succeeded"] == 3
        assert b_res["failed"] == 0
        assert "cyberpowerpc" in b_res["node_item_counts"]
        assert "microdesktop" in b_res["node_item_counts"]

    # 2B: Unreachable edge -> prefer_edge fails over cleanly to cyberpowerpc (0 errors)
    def _offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("microdesktop unreachable")

    dead_client = httpx.AsyncClient(
        transport=httpx.MockTransport(_offline_handler), trust_env=False
    )
    app_failover = _build_smoke_app(tmp_path / "failover", edge_client=dead_client)

    with TestClient(app_failover) as client:
        client.post("/api/v1/nodes/probe")
        r_fo = client.post(
            "/api/v1/samples/studio_sculpture/reconstruct",
            json={
                "quality": "fast",
                "routing_policy": "prefer_edge",
                "max_grid": 64,
            },
        )
        assert r_fo.status_code == 200
        j_fo = r_fo.json()
        assert j_fo["status"] == "completed"
        assert j_fo["failover_triggered"] is True
        assert j_fo["execution_mode"] == "failover_local"
        assert j_fo["nodes_used"] == ["cyberpowerpc"]


# ── 3. Live Uvicorn Server HTTP & WebSocket E2E Test ─────────────────────────


def test_e2e_live_uvicorn_http_and_websockets(tmp_path: Path) -> None:
    port = _find_free_port()
    dead_port = _find_free_port()
    app = _build_smoke_app(tmp_path / "live", edge_host="127.0.0.1", edge_port=dead_port)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_http = f"http://127.0.0.1:{port}"
    base_ws = f"ws://127.0.0.1:{port}"

    try:
        # Wait for live uvicorn socket
        ready = False
        with httpx.Client(trust_env=False, timeout=2.0) as http:
            for _ in range(40):
                try:
                    r = http.get(f"{base_http}/api/v1/health")
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    time.sleep(0.1)
            assert ready, "Live uvicorn server failed to start within 4s"

            # Verify favicon & sample reconstruction over live TCP HTTP
            r_ico = http.get(f"{base_http}/favicon.ico")
            assert r_ico.status_code == 200 and r_ico.content[:4] == b"\x00\x00\x01\x00"

            r_rec = http.post(
                f"{base_http}/api/v1/samples/studio_sculpture/reconstruct",
                json={"quality": "fast", "routing_policy": "local_gpu", "max_grid": 64},
                timeout=30.0,
            )
            assert r_rec.status_code == 200
            jid = r_rec.json()["job_id"]
            r_glb = http.get(f"{base_http}/api/v1/jobs/{jid}/files/{jid}.glb")
            assert r_glb.status_code == 200 and r_glb.content[:4] == b"glTF"

        # Live /ws/telemetry WebSocket (proxy=None bypasses local HTTP_PROXY env vars)
        with ws_sync.connect(
            f"{base_ws}/ws/telemetry", open_timeout=5, close_timeout=5, proxy=None
        ) as ws:
            msg = json.loads(ws.recv(timeout=5))
            assert msg["event"] == "cluster_snapshot"
            assert "cluster" in msg

        # Live /ws/unity WebSocket
        with ws_sync.connect(
            f"{base_ws}/ws/unity", open_timeout=5, close_timeout=5, proxy=None
        ) as ws:
            hello = json.loads(ws.recv(timeout=5))
            assert hello["event"] == "connected"
            assert hello["version"] == "2.0.0"

            ws.send(json.dumps({"command": "ping"}))
            assert json.loads(ws.recv(timeout=5))["event"] == "pong"

            ws.send(json.dumps({"command": "status"}))
            snap = json.loads(ws.recv(timeout=5))
            assert snap["event"] == "cluster_snapshot"

            ws.send(
                json.dumps(
                    {
                        "command": "reconstruct_sample",
                        "sample": "cyber_archway",
                        "quality": "fast",
                        "routing_policy": "local_gpu",
                    }
                )
            )
            # May receive broadcast job_started/job_completed before reconstruct_result
            found_result = None
            for _ in range(10):
                frame = json.loads(ws.recv(timeout=15))
                if frame.get("event") == "reconstruct_result":
                    found_result = frame["result"]
                    break
            assert found_result is not None
            assert found_result["status"] == "completed"
            assert found_result["face_count"] > 0
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# ── 4. CLI Subprocess Smoke Tests (`doctor` & `benchmark`) ───────────────────


def test_e2e_cli_doctor_and_benchmark() -> None:
    # python -m ternary_ai benchmark
    proc_bench = subprocess.run(
        [sys.executable, "-m", "ternary_ai", "benchmark"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc_bench.returncode == 0, f"benchmark stderr: {proc_bench.stderr}"
    bench_data = json.loads(proc_bench.stdout)
    assert bench_data["ecc"]["single_error_corrected"] is True
    assert bench_data["vm"]["result"] == 6765
    assert bench_data["codec"]["compression_ratio"] > 10.0

    # python -m ternary_ai doctor --json
    proc_doc = subprocess.run(
        [sys.executable, "-m", "ternary_ai", "doctor", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc_doc.returncode == 0, f"doctor stderr: {proc_doc.stderr}"
    doc_data = json.loads(proc_doc.stdout)
    assert "python" in doc_data
    assert "local_metrics" in doc_data
    assert "torch" in doc_data
    assert "edge_probe" in doc_data
