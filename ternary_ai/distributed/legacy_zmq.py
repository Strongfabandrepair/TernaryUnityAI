"""Optional ZeroMQ REP bridge for legacy Unity v1 clients (port 5555).

Forwards incoming JSON requests over ``tcp://*:{zmq_port}`` directly into the
v2 :class:`DistributedScheduler`, allowing older Unity REQ/REP scripts to work
alongside the modern FastAPI + WebSocket + glTFast API.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

from .scheduler import DistributedScheduler
from .schemas import ReconstructRequest


class LegacyZMQBridge:
    """Async ZeroMQ REP listener wrapping :class:`DistributedScheduler`."""

    def __init__(
        self,
        scheduler: DistributedScheduler,
        *,
        port: int = 5555,
        bind_host: str = "*",
    ) -> None:
        self.scheduler = scheduler
        self.port = port
        self.bind_host = bind_host
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._context: Any = None
        self._socket: Any = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> bool:
        """Start the ZMQ REP server if ``pyzmq`` is installed."""
        try:
            import zmq
            import zmq.asyncio
        except ImportError:
            return False

        self._stop_event.clear()
        self._context = zmq.asyncio.Context.instance()
        self._socket = self._context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(f"tcp://{self.bind_host}:{self.port}")
        self._task = asyncio.create_task(self._serve_loop(), name="ternary-legacy-zmq")
        return True

    async def stop(self) -> None:
        """Gracefully shut down the ZeroMQ REP listener."""
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._socket is not None:
            try:
                self._socket.close(linger=0)
            except Exception:
                pass
            self._socket = None

    async def handle_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a parsed legacy JSON request into the v2 scheduler."""
        cmd = str(payload.get("command") or payload.get("action") or "ping").lower()

        if cmd in ("ping", "health"):
            snap = self.scheduler.registry.snapshot(
                active_jobs=self.scheduler.active_jobs,
                total_jobs_completed=self.scheduler.total_jobs_completed,
            )
            return {"status": "ok", "version": "2.0.0", "cluster": snap.model_dump()}

        if cmd == "nodes":
            return {
                "status": "ok",
                "nodes": [n.model_dump() for n in self.scheduler.registry.list_nodes()],
            }

        if cmd == "reconstruct":
            image_bytes: bytes | None = None
            source_name = str(payload.get("source_name") or "zmq_upload.png")
            if "image_b64" in payload:
                image_bytes = base64.b64decode(payload["image_b64"])
            elif "image_path" in payload:
                p = Path(payload["image_path"])
                if not p.is_file():
                    return {"status": "error", "error": f"File not found: {p}"}
                image_bytes = p.read_bytes()
                source_name = p.name

            if not image_bytes:
                return {
                    "status": "error",
                    "error": "Provide 'image_b64' or 'image_path'",
                }

            req = ReconstructRequest(
                quality=payload.get("quality", "balanced"),
                routing_policy=payload.get("routing_policy", "auto"),
                depth_scale=float(payload.get("depth_scale", 1.5)),
                discontinuity_threshold=float(
                    payload.get("discontinuity_threshold", 0.08)
                ),
                isolate_foreground=bool(payload.get("isolate_foreground", False)),
                ternary_compress=bool(payload.get("ternary_compress", True)),
                ternary_ecc=bool(payload.get("ternary_ecc", False)),
                source_name=source_name,
            )
            res = await self.scheduler.reconstruct(image_bytes, req)
            return {"status": res.status, "result": res.model_dump()}

        return {"status": "error", "error": f"Unknown legacy ZMQ command: {cmd}"}

    async def _serve_loop(self) -> None:
        import zmq

        while not self._stop_event.is_set() and self._socket is not None:
            try:
                if await self._socket.poll(timeout=250) == 0:
                    continue
                raw = await self._socket.recv_string()
                try:
                    req_obj = json.loads(raw)
                    if not isinstance(req_obj, dict):
                        resp = {"status": "error", "error": "Payload must be a JSON object"}
                    else:
                        resp = await self.handle_payload(req_obj)
                except Exception as exc:
                    resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                await self._socket.send_string(json.dumps(resp))
            except asyncio.CancelledError:
                raise
            except zmq.ZMQError:
                await asyncio.sleep(0.1)
            except Exception:
                await asyncio.sleep(0.1)
