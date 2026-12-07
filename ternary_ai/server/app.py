"""Main FastAPI application for TernaryUnityAI v2 Orchestrator & Web Studio.

Serves:
- REST API under ``/api/v1/*``
- Live cluster telemetry WebSocket at ``/ws/telemetry``
- Unity / Meta Quest 3 live command & mesh-ready stream at ``/ws/unity``
- Interactive Three.js PBR Web Studio Dashboard at ``/``
"""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import (
    Body,
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ternary_ai.distributed.legacy_zmq import LegacyZMQBridge
from ternary_ai.distributed.registry import NodeRegistry
from ternary_ai.distributed.scheduler import DistributedScheduler
from ternary_ai.distributed.schemas import (
    BatchResult,
    ClusterSnapshot,
    JobEvent,
    NodeStatus,
    ReconstructRequest,
    ReconstructResponse,
    SnipRegion,
)
from ternary_ai.plugins.hooks import PipelineHookRegistry
from ternary_ai.presets import PresetProfile, PresetStore

STATIC_DIR = Path(__file__).resolve().parent / "static"

SAMPLE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "studio_sculpture": {
        "title": "Studio Sculpture",
        "subtitle": "High-contrast studio lighting with crisp foreground bust & pedestal",
    },
    "cyber_archway": {
        "title": "Cyber Archway",
        "subtitle": "Layered neon corridor with deep perspective & crisp occlusion cliffs",
    },
    "mountain_vista": {
        "title": "Mountain Vista",
        "subtitle": "Multi-plane alpine terrain testing gradual depth & silhouette ridges",
    },
}


def _find_samples_dir() -> Path:
    """Locate ``examples/sample_scenes`` relative to the package or CWD."""
    candidates = [
        Path(__file__).resolve().parents[2] / "examples" / "sample_scenes",
        Path.cwd() / "examples" / "sample_scenes",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return candidates[0]


def _default_settings() -> Any:
    try:
        from ternary_ai.config import load_settings

        return load_settings()
    except Exception:
        from dataclasses import dataclass

        @dataclass
        class _FallbackSettings:
            host: str = "0.0.0.0"
            port: int = 8080
            edge_host_lan: str | None = None
            edge_host_tailscale: str = "microdesktop"
            edge_port: int = 8091
            edge_api_key: str | None = None
            routing_policy: str = "auto"
            default_quality: str = "balanced"
            models_dir: Path = Path("models")
            outputs_dir: Path = Path("outputs")
            enable_zmq: bool = False
            zmq_port: int = 5555
            edge_timeout_s: float = 2.0
            heartbeat_interval_s: float = 5.0

        return _FallbackSettings()


class ConnectionHub:
    """Broadcasts JSON events to connected telemetry and Unity WebSocket clients."""

    def __init__(self) -> None:
        self.telemetry_clients: set[WebSocket] = set()
        self.unity_clients: set[WebSocket] = set()

    async def broadcast(self, clients: set[WebSocket], message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    async def broadcast_event(self, event: JobEvent) -> None:
        data = event.model_dump()
        await self.broadcast(self.telemetry_clients, data)
        if event.event in (
            "job_started",
            "job_completed",
            "job_failed",
            "node_state_changed",
        ):
            await self.broadcast(self.unity_clients, data)


def _media_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".glb":
        return "model/gltf-binary"
    if ext == ".gltf":
        return "model/gltf+json"
    if ext == ".obj":
        return "text/plain; charset=utf-8"
    if ext == ".ply":
        return "application/octet-stream"
    if ext == ".mtl":
        return "text/plain; charset=utf-8"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _parse_export_formats(raw: str | None) -> list[str]:
    if not raw:
        return ["glb", "obj", "ply"]
    valid = {"glb", "obj", "ply"}
    parsed = [part.strip().lower() for part in raw.split(",") if part.strip().lower() in valid]
    return parsed or ["glb", "obj", "ply"]


def create_app(
    *,
    settings: Any | None = None,
    registry: NodeRegistry | None = None,
    scheduler: DistributedScheduler | None = None,
    start_background_tasks: bool = True,
) -> FastAPI:
    """Create and wire the TernaryUnityAI v2 FastAPI orchestrator application."""
    cfg = settings or _default_settings()
    hub = ConnectionHub()

    async def _on_node_change(node: NodeStatus) -> None:
        await hub.broadcast_event(
            JobEvent(
                event="node_state_changed",
                payload=node.model_dump(),
            )
        )

    async def _on_job_event(event: JobEvent) -> None:
        await hub.broadcast_event(event)

    node_registry = registry or NodeRegistry(
        edge_host_lan=getattr(cfg, "edge_host_lan", None),
        edge_host_tailscale=getattr(cfg, "edge_host_tailscale", "microdesktop"),
        edge_port=int(getattr(cfg, "edge_port", 8091)),
        edge_api_key=getattr(cfg, "edge_api_key", None),
        heartbeat_interval_s=float(getattr(cfg, "heartbeat_interval_s", 5.0)),
        probe_timeout_s=min(1.5, float(getattr(cfg, "edge_timeout_s", 2.0))),
        on_state_change=_on_node_change,
    )

    hook_registry = PipelineHookRegistry()
    preset_store = PresetStore()

    job_scheduler = scheduler or DistributedScheduler(
        settings=cfg,
        registry=node_registry,
        event_callback=_on_job_event,
        hook_registry=hook_registry,
    )
    if scheduler is not None:
        if job_scheduler._event_callback is None:
            job_scheduler._event_callback = _on_job_event
        hook_registry = getattr(job_scheduler, "hook_registry", hook_registry)

    zmq_bridge: LegacyZMQBridge | None = None
    if bool(getattr(cfg, "enable_zmq", False)):
        zmq_bridge = LegacyZMQBridge(
            job_scheduler, port=int(getattr(cfg, "zmq_port", 5555))
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_background_tasks:
            await node_registry.start()
            if zmq_bridge is not None:
                await zmq_bridge.start()
        else:
            node_registry.refresh_primary_metrics()
        try:
            yield
        finally:
            if zmq_bridge is not None:
                await zmq_bridge.stop()
            await job_scheduler.close()
            if start_background_tasks:
                await node_registry.stop()

    app = FastAPI(
        title="TernaryUnityAI v2.3 Studio",
        description="Distributed Multi-Model 2D-to-3D Spatial AI Studio (Depth Pro + MoGe-2 + Hunyuan3D-2mini + Ryzen AI NPU)",
        version="2.3.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.registry = node_registry
    app.state.scheduler = job_scheduler
    app.state.hub = hub
    app.state.zmq_bridge = zmq_bridge
    app.state.hooks = hook_registry
    app.state.presets = preset_store

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _build_snapshot() -> ClusterSnapshot:
        return node_registry.snapshot(
            routing_policy=str(getattr(cfg, "routing_policy", "auto")),
            default_quality=str(getattr(cfg, "default_quality", "balanced")),
            active_jobs=job_scheduler.active_jobs,
            total_jobs_completed=job_scheduler.total_jobs_completed,
        )

    # ── Static UI & Favicon ──────────────────────────────────────────────────

    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        index_html = STATIC_DIR / "index.html"
        if not index_html.is_file():
            return JSONResponse(
                {"service": "TernaryUnityAI v2", "docs": "/docs", "ui": "missing"}
            )
        return FileResponse(index_html, media_type="text/html; charset=utf-8")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        ico_path = STATIC_DIR / "favicon.ico"
        if ico_path.is_file():
            return FileResponse(ico_path, media_type="image/x-icon")
        return Response(status_code=204)

    # ── Cluster Health, Nodes & Models ───────────────────────────────────────

    @app.get("/api/v1/health")
    async def api_health() -> dict[str, Any]:
        node_registry.refresh_primary_metrics()
        snap = _build_snapshot()
        return {
            "status": "ok",
            "service": "TernaryUnityAI",
            "version": "2.3.0",
            "primary_node": snap.primary_node_id,
            "edge_available": snap.edge_available,
            "zmq_enabled": bool(zmq_bridge and zmq_bridge.is_running),
            "cluster": snap.model_dump(),
        }

    @app.get("/api/v1/nodes", response_model=ClusterSnapshot)
    async def api_nodes() -> ClusterSnapshot:
        node_registry.refresh_primary_metrics()
        return _build_snapshot()

    @app.post("/api/v1/nodes/probe", response_model=ClusterSnapshot)
    async def api_nodes_probe() -> ClusterSnapshot:
        await node_registry.probe_all(force=True)
        snap = _build_snapshot()
        await hub.broadcast(
            hub.telemetry_clients,
            {"event": "cluster_snapshot", "cluster": snap.model_dump()},
        )
        return snap

    @app.get("/api/v1/models")
    async def api_models() -> dict[str, Any]:
        models_dir = Path(getattr(cfg, "models_dir", Path("models")))
        try:
            from ternary_ai.ai.models import list_models

            models = list_models(models_dir)
        except Exception as exc:
            models = []
            return {
                "models_dir": str(models_dir),
                "models": models,
                "warning": str(exc),
            }
        return {"models_dir": str(models_dir), "models": models}

    @app.get("/api/v1/npu/profiles")
    async def api_npu_profiles() -> dict[str, Any]:
        from ternary_ai.ai.xdna2_npu import detect_xdna2_environment, list_xdna2_profiles

        return {
            "environment": detect_xdna2_environment(),
            "profiles": list_xdna2_profiles(),
        }

    # ── Presets, Custom Profiles & Lifecycle Hooks ──────────────────────────

    @app.get("/api/v1/presets")
    async def api_list_presets() -> dict[str, Any]:
        return {"presets": [p.model_dump() for p in app.state.presets.list_presets()]}

    @app.post("/api/v1/presets")
    async def api_save_preset(profile: PresetProfile = Body(...)) -> dict[str, Any]:
        try:
            saved = app.state.presets.save_custom(profile)
            return {"status": "ok", "preset": saved.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/presets/{preset_id}")
    async def api_delete_preset(preset_id: str) -> dict[str, Any]:
        try:
            deleted = app.state.presets.delete_custom(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Custom preset '{preset_id}' not found")
        return {"status": "deleted", "preset_id": preset_id}

    @app.post("/api/v1/presets/diff")
    async def api_diff_preset(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        preset_id = str(body.get("preset_id") or "portrait")
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        try:
            diff = app.state.presets.diff_params(preset_id, params)
            return diff.model_dump()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/hooks")
    async def api_list_hooks() -> dict[str, Any]:
        return {"hooks": app.state.hooks.list_hooks()}

    # ── Reconstruction & Batch Endpoints ─────────────────────────────────────

    @app.post("/api/v1/reconstruct", response_model=ReconstructResponse)
    async def api_reconstruct(
        file: UploadFile = File(...),
        quality: str = Form(default="balanced"),
        scene_preset: str = Form(default="auto"),
        routing_policy: str = Form(default="auto"),
        depth_scale: float = Form(default=1.0),
        fov_deg: float = Form(default=55.0),
        max_grid: int = Form(default=384),
        discontinuity_threshold: float = Form(default=0.08),
        smooth_iters: int = Form(default=2),
        isolate_foreground: bool = Form(default=False),
        fast_portrait: bool = Form(default=False),
        oblique_synthesis: bool = Form(default=True),
        full_360: bool = Form(default=False),
        auto_repair: bool = Form(default=True),
        preset_id: str | None = Form(default=None),
        snip_regions: str | None = Form(default=None),
        snip_smart_snap: bool = Form(default=True),
        ternary_compress: bool = Form(default=True),
        ternary_ecc: bool = Form(default=False),
        export_formats: str = Form(default="glb,obj,ply"),
    ) -> ReconstructResponse:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty")
        parsed_snips: list[SnipRegion] = []
        if snip_regions:
            try:
                raw_snips = json.loads(snip_regions)
                if isinstance(raw_snips, list):
                    parsed_snips = [SnipRegion.model_validate(item) for item in raw_snips]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid snip_regions JSON: {exc}") from exc
        req = ReconstructRequest(
            quality=quality,  # type: ignore[arg-type]
            scene_preset=scene_preset,  # type: ignore[arg-type]
            routing_policy=routing_policy,  # type: ignore[arg-type]
            depth_scale=depth_scale,
            fov_deg=fov_deg,
            max_grid=max_grid,
            discontinuity_threshold=discontinuity_threshold,
            smooth_iters=smooth_iters,
            isolate_foreground=isolate_foreground,
            fast_portrait=fast_portrait,
            oblique_synthesis=oblique_synthesis,
            full_360=full_360,
            auto_repair=auto_repair,
            preset_id=preset_id,
            snip_regions=parsed_snips,
            snip_smart_snap=snip_smart_snap,
            ternary_compress=ternary_compress,
            ternary_ecc=ternary_ecc,
            export_formats=_parse_export_formats(export_formats),  # type: ignore[arg-type]
            source_name=file.filename or "upload.png",
        )
        res = await job_scheduler.reconstruct(raw, req)
        if res.status == "failed":
            raise HTTPException(status_code=500, detail=res.error or "Reconstruction failed")
        return res

    @app.post("/api/v1/snip/preview")
    async def api_snip_preview(
        file: UploadFile = File(...),
        snip_regions: str = Form(...),
        snip_smart_snap: bool = Form(default=True),
    ) -> Response:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty")
        try:
            raw_snips = json.loads(snip_regions)
            parsed_snips = [
                SnipRegion.model_validate(item)
                for item in (raw_snips if isinstance(raw_snips, list) else [])
            ]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid snip_regions JSON: {exc}") from exc
        png_bytes, backend, coverage, elapsed_ms = await job_scheduler.preview_snip(
            raw, parsed_snips, smart_snap=snip_smart_snap
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Snip-Backend": backend,
                "X-Snip-Coverage": f"{coverage:.4f}",
                "X-Snip-Ms": f"{elapsed_ms:.1f}",
            },
        )

    @app.post("/api/v1/batch", response_model=BatchResult)
    async def api_batch(
        files: list[UploadFile] = File(...),
        quality: str = Form(default="fast"),
        scene_preset: str = Form(default="auto"),
        routing_policy: str = Form(default="auto"),
        depth_scale: float = Form(default=1.0),
        discontinuity_threshold: float = Form(default=0.08),
        isolate_foreground: bool = Form(default=False),
        ternary_compress: bool = Form(default=True),
        ternary_ecc: bool = Form(default=False),
    ) -> BatchResult:
        if not files:
            raise HTTPException(status_code=400, detail="At least one image file is required")
        items: list[tuple[str, bytes]] = []
        for f in files:
            data = await f.read()
            if data:
                items.append((f.filename or f"item_{len(items)}.png", data))
        if not items:
            raise HTTPException(status_code=400, detail="All uploaded files were empty")
        req = ReconstructRequest(
            quality=quality,  # type: ignore[arg-type]
            scene_preset=scene_preset,  # type: ignore[arg-type]
            routing_policy=routing_policy,  # type: ignore[arg-type]
            depth_scale=depth_scale,
            discontinuity_threshold=discontinuity_threshold,
            isolate_foreground=isolate_foreground,
            ternary_compress=ternary_compress,
            ternary_ecc=ternary_ecc,
        )
        return await job_scheduler.reconstruct_batch(items, req)

    @app.post("/api/v1/sweep", response_model=BatchResult)
    async def api_sweep(
        file: UploadFile = File(...),
        base_request: str | None = Form(default=None),
        variants: str = Form(default="[]"),
    ) -> BatchResult:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty")
        try:
            base_dict = json.loads(base_request) if base_request else {}
            base_req = ReconstructRequest.model_validate(base_dict if isinstance(base_dict, dict) else {})
            parsed_variants = json.loads(variants)
            if not isinstance(parsed_variants, list):
                raise ValueError("variants must be a JSON array")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid sweep payload: {exc}") from exc
        return await job_scheduler.reconstruct_sweep(
            raw,
            base_req,
            [v for v in parsed_variants if isinstance(v, dict)],
            source_name=file.filename or "sweep.png",
        )

    # ── Job History & File Downloads ─────────────────────────────────────────

    @app.get("/api/v1/jobs")
    async def api_list_jobs() -> dict[str, Any]:
        return {"jobs": [j.model_dump() for j in job_scheduler.list_jobs()]}

    @app.get("/api/v1/jobs/{job_id}", response_model=ReconstructResponse)
    async def api_get_job(job_id: str) -> ReconstructResponse:
        job = job_scheduler.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job

    @app.get("/api/v1/jobs/{job_id}/files/{filename}")
    async def api_get_job_file(job_id: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename or ".." in job_id:
            raise HTTPException(status_code=400, detail="Invalid filename")

        job_dir = job_scheduler.get_job_dir(job_id).resolve()
        if not job_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Job directory '{job_id}' not found")

        target = (job_dir / filename).resolve()
        if not str(target).startswith(str(job_dir)):
            raise HTTPException(status_code=403, detail="Access denied")

        # Alias support for Unity clients requesting `{job_id}.glb` / `.obj` / `.ply`
        if not target.is_file():
            ext = Path(filename).suffix.lower().lstrip(".")
            job = job_scheduler.get_job(job_id)
            if job and ext in job.files:
                candidate = (job_dir / job.files[ext]).resolve()
                if candidate.is_file():
                    target = candidate
            elif ext in ("glb", "obj", "ply"):
                matches = sorted(job_dir.glob(f"*.{ext}"))
                if matches:
                    target = matches[0]
                elif ext in ("obj", "ply"):
                    # On-demand conversion from cached GLB when interactive render skipped eager OBJ/PLY
                    glbs = sorted(job_dir.glob("*.glb"))
                    if glbs:
                        import trimesh

                        lazy_path = job_dir / f"{job_id}.{ext}"
                        loaded = trimesh.load(str(glbs[0]), force="mesh")
                        loaded.export(str(lazy_path), file_type=ext)
                        if lazy_path.is_file():
                            target = lazy_path

        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"File '{filename}' not found")

        return FileResponse(target, media_type=_media_type_for(target), filename=target.name)

    # ── Built-in Sample Scenes ───────────────────────────────────────────────

    def _resolve_sample_path(name: str) -> Path | None:
        samples_dir = _find_samples_dir()
        if not samples_dir.is_dir():
            return None
        safe_stem = Path(name).stem
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            p = samples_dir / f"{safe_stem}{ext}"
            if p.is_file():
                return p
        return None

    @app.get("/api/v1/samples")
    async def api_list_samples() -> dict[str, Any]:
        samples_dir = _find_samples_dir()
        items: list[dict[str, Any]] = []
        seen: set[str] = set()

        for key, meta in SAMPLE_DESCRIPTIONS.items():
            path = _resolve_sample_path(key)
            if path:
                seen.add(path.stem)
            items.append(
                {
                    "name": key,
                    "title": meta["title"],
                    "subtitle": meta["subtitle"],
                    "filename": path.name if path else f"{key}.png",
                    "available": path is not None,
                    "preview_url": f"/api/v1/samples/{key}/image",
                }
            )

        if samples_dir.is_dir():
            for p in sorted(samples_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    if p.stem not in seen:
                        items.append(
                            {
                                "name": p.stem,
                                "title": p.stem.replace("_", " ").title(),
                                "subtitle": "Sample scene image",
                                "filename": p.name,
                                "available": True,
                                "preview_url": f"/api/v1/samples/{p.stem}/image",
                            }
                        )
        return {"samples": items, "samples_dir": str(samples_dir)}

    @app.get("/api/v1/samples/{name}/image")
    async def api_sample_image(name: str) -> FileResponse:
        path = _resolve_sample_path(name)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Sample '{name}' not found")
        return FileResponse(path, media_type=_media_type_for(path))

    @app.post("/api/v1/samples/{name}/reconstruct", response_model=ReconstructResponse)
    async def api_reconstruct_sample(
        name: str,
        body: ReconstructRequest | None = Body(default=None),
    ) -> ReconstructResponse:
        path = _resolve_sample_path(name)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Sample '{name}' not found")
        req = (body or ReconstructRequest()).model_copy(update={"source_name": path.name})
        res = await job_scheduler.reconstruct(path.read_bytes(), req)
        if res.status == "failed":
            raise HTTPException(status_code=500, detail=res.error or "Reconstruction failed")
        return res

    @app.post("/api/v1/samples/{name}/snip/preview")
    async def api_sample_snip_preview(
        name: str,
        body: dict[str, Any] = Body(...),
    ) -> Response:
        path = _resolve_sample_path(name)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Sample '{name}' not found")
        raw_snips = body.get("snip_regions", [])
        smart_snap = bool(body.get("snip_smart_snap", True))
        try:
            parsed_snips = [
                SnipRegion.model_validate(item)
                for item in (raw_snips if isinstance(raw_snips, list) else [])
            ]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid snip_regions: {exc}") from exc
        png_bytes, backend, coverage, elapsed_ms = await job_scheduler.preview_snip(
            path.read_bytes(), parsed_snips, smart_snap=smart_snap
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Snip-Backend": backend,
                "X-Snip-Coverage": f"{coverage:.4f}",
                "X-Snip-Ms": f"{elapsed_ms:.1f}",
            },
        )

    # ── Balanced-Ternary Core Live Benchmark ─────────────────────────────────

    @app.get("/api/v1/ternary/benchmark")
    async def api_ternary_benchmark() -> dict[str, Any]:
        try:
            from ternary_ai.ternary_core import run_ternary_benchmark

            result = await asyncio.to_thread(run_ternary_benchmark)
            return {"status": "ok", "benchmark": result}
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Ternary benchmark unavailable: {exc}"
            ) from exc

    # ── WebSockets: /ws/telemetry & /ws/unity ────────────────────────────────

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        hub.telemetry_clients.add(websocket)

        async def _push_loop() -> None:
            while True:
                node_registry.refresh_primary_metrics()
                await websocket.send_json(
                    {
                        "event": "cluster_snapshot",
                        "cluster": _build_snapshot().model_dump(),
                    }
                )
                await asyncio.sleep(2.0)

        pusher = asyncio.create_task(_push_loop())
        try:
            while True:
                msg = await websocket.receive_json()
                if isinstance(msg, dict) and msg.get("command") == "probe":
                    await node_registry.probe_all(force=True)
                    await websocket.send_json(
                        {
                            "event": "cluster_snapshot",
                            "cluster": _build_snapshot().model_dump(),
                        }
                    )
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            pusher.cancel()
            try:
                await pusher
            except asyncio.CancelledError:
                pass
            hub.telemetry_clients.discard(websocket)

    @app.websocket("/ws/unity")
    async def ws_unity(websocket: WebSocket) -> None:
        await websocket.accept()
        hub.unity_clients.add(websocket)
        try:
            node_registry.refresh_primary_metrics()
            await websocket.send_json(
                {
                    "event": "connected",
                    "service": "TernaryUnityAI",
                    "version": "2.0.0",
                    "cluster": _build_snapshot().model_dump(),
                }
            )
            while True:
                msg = await websocket.receive_json()
                if not isinstance(msg, dict):
                    continue
                cmd = str(msg.get("command") or msg.get("action") or "").lower()

                if cmd == "ping":
                    await websocket.send_json({"event": "pong", "version": "2.0.0"})
                elif cmd in ("status", "nodes"):
                    node_registry.refresh_primary_metrics()
                    await websocket.send_json(
                        {
                            "event": "cluster_snapshot",
                            "cluster": _build_snapshot().model_dump(),
                        }
                    )
                elif cmd == "probe":
                    await node_registry.probe_all(force=True)
                    await websocket.send_json(
                        {
                            "event": "cluster_snapshot",
                            "cluster": _build_snapshot().model_dump(),
                        }
                    )
                elif cmd == "reconstruct_sample":
                    sample_name = str(msg.get("sample", "studio_sculpture"))
                    path = _resolve_sample_path(sample_name)
                    if path is None:
                        await websocket.send_json(
                            {"event": "error", "error": f"Sample '{sample_name}' not found"}
                        )
                        continue
                    req = ReconstructRequest(
                        quality=msg.get("quality", "balanced"),
                        routing_policy=msg.get("routing_policy", "auto"),
                        depth_scale=float(msg.get("depth_scale", 1.0)),
                        isolate_foreground=bool(msg.get("isolate_foreground", False)),
                        ternary_compress=bool(msg.get("ternary_compress", True)),
                        source_name=path.name,
                    )
                    res = await job_scheduler.reconstruct(path.read_bytes(), req)
                    await websocket.send_json(
                        {"event": "reconstruct_result", "result": res.model_dump()}
                    )
                elif cmd == "reconstruct" and "image_b64" in msg:
                    img_bytes = base64.b64decode(msg["image_b64"])
                    req = ReconstructRequest(
                        quality=msg.get("quality", "balanced"),
                        routing_policy=msg.get("routing_policy", "auto"),
                        depth_scale=float(msg.get("depth_scale", 1.0)),
                        isolate_foreground=bool(msg.get("isolate_foreground", False)),
                        ternary_compress=bool(msg.get("ternary_compress", True)),
                        source_name=str(msg.get("source_name", "unity_capture.png")),
                    )
                    res = await job_scheduler.reconstruct(img_bytes, req)
                    await websocket.send_json(
                        {"event": "reconstruct_result", "result": res.model_dump()}
                    )
                else:
                    await websocket.send_json(
                        {"event": "error", "error": f"Unsupported Unity command: {cmd}"}
                    )
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            hub.unity_clients.discard(websocket)

    return app
