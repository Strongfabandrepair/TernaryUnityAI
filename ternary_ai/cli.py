"""Command-line interface for TernaryUnityAI v2.

Subcommands:
- ``serve``: Launch the primary orchestrator FastAPI backend & Web Studio UI.
- ``edge``: Launch the lightweight Beelink SER9 ONNX edge worker (port 8091).
- ``reconstruct``: Reconstruct a single 2D image into 3D PBR GLB/OBJ/PLY assets.
- ``batch``: Reconstruct a directory of images via distributed work-stealing fanout.
- ``doctor``: Run full hardware, CUDA sm_120 kernel, ONNX, edge-node, and model checks.
- ``download-models``: Download and verify Hugging Face / ONNX models.
- ``benchmark``: Run the Balanced Ternary Core ALU/VM/ECC/Codec benchmark.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any


def _load_cfg(config_path: str | None = None) -> Any:
    from ternary_ai.config import load_settings

    return load_settings(Path(config_path) if config_path else None)


def _cmd_serve(args: argparse.Namespace) -> int:
    import os

    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "max_split_size_mb:64,garbage_collection_threshold:0.55",
    )
    import uvicorn

    from ternary_ai.server.app import create_app

    cfg = _load_cfg(args.config)
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.enable_zmq:
        cfg.enable_zmq = True
    if args.edge_host_lan:
        cfg.edge_host_lan = args.edge_host_lan
    if args.edge_host_tailscale:
        cfg.edge_host_tailscale = args.edge_host_tailscale
    if args.edge_port:
        cfg.edge_port = args.edge_port

    print(
        f"[TernaryUnityAI v2] Starting Studio & Orchestrator on http://{cfg.host}:{cfg.port}"
    )
    print(
        f"[TernaryUnityAI v2] Edge target: LAN={cfg.edge_host_lan or 'unset'} | Tailscale={cfg.edge_host_tailscale}:{cfg.edge_port}"
    )
    app = create_app(settings=cfg)
    uvicorn.run(app, host=cfg.host, port=int(cfg.port), log_level=args.log_level)
    return 0


def _cmd_edge(args: argparse.Namespace) -> int:
    import uvicorn

    from ternary_ai.distributed.edge_server import create_edge_app

    models_dir = Path(args.models_dir) if args.models_dir else None
    app = create_edge_app(
        models_dir=models_dir,
        api_key=args.api_key,
        npu_profile=getattr(args, "npu_profile", None),
    )
    print(
        f"[TernaryUnityAI Edge] Starting lightweight ONNX worker on http://{args.host}:{args.port} "
        f"(npu_profile={getattr(args, 'npu_profile', 'auto')})"
    )
    uvicorn.run(app, host=args.host, port=int(args.port), log_level=args.log_level)
    return 0


async def _run_reconstruct_async(args: argparse.Namespace) -> int:
    from ternary_ai.distributed.registry import NodeRegistry
    from ternary_ai.distributed.scheduler import DistributedScheduler
    from ternary_ai.distributed.schemas import ReconstructRequest

    cfg = _load_cfg(args.config)
    if args.output_dir:
        cfg.outputs_dir = Path(args.output_dir)

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"Error: input image not found: {image_path}", file=sys.stderr)
        return 1

    registry = NodeRegistry(
        edge_host_lan=cfg.edge_host_lan,
        edge_host_tailscale=cfg.edge_host_tailscale,
        edge_port=cfg.edge_port,
        edge_api_key=cfg.edge_api_key,
    )
    if args.routing in ("auto", "prefer_edge"):
        await registry.probe_all(force=True)
    else:
        registry.refresh_primary_metrics()

    scheduler = DistributedScheduler(settings=cfg, registry=registry)
    try:
        req = ReconstructRequest(
            quality=args.quality,
            routing_policy=args.routing,
            depth_scale=args.depth_scale,
            discontinuity_threshold=args.discontinuity_threshold,
            isolate_foreground=args.isolate_foreground,
            oblique_synthesis=not getattr(args, "no_oblique_synthesis", False),
            full_360=bool(getattr(args, "full_360", False)),
            ternary_compress=not args.no_ternary,
            ternary_ecc=args.ecc,
            source_name=image_path.name,
        )
        res = await scheduler.reconstruct(image_path.read_bytes(), req)
        if args.json:
            print(json.dumps(res.model_dump(), indent=2))
        else:
            print(f"Job ID:       {res.job_id}")
            print(f"Status:       {res.status}")
            print(f"Mode:         {res.execution_mode} ({', '.join(res.nodes_used)})")
            if res.failover_triggered:
                print(f"Failover:     {res.failover_reason}")
            print(f"Total Time:   {res.total_ms:.1f} ms")
            print(
                f"Geometry:     {res.vertex_count:,} vertices, {res.face_count:,} faces (culled {res.culled_faces:,})"
            )
            if res.ternary_codec:
                tc = res.ternary_codec
                print(
                    f"TernaryCodec: {tc.compression_ratio:.2f}x ({tc.orig_bytes} -> {tc.packed_bytes} B, PSNR={tc.psnr_db:.2f} dB, ECC={tc.ecc_enabled})"
                )
            print(f"Output Dir:   {scheduler.get_job_dir(res.job_id)}")
            for k, fname in res.files.items():
                print(f"  - {k}: {fname}")
        return 0 if res.status == "completed" else 1
    finally:
        await scheduler.close()
        await registry.stop()


async def _run_batch_async(args: argparse.Namespace) -> int:
    from ternary_ai.distributed.registry import NodeRegistry
    from ternary_ai.distributed.scheduler import DistributedScheduler
    from ternary_ai.distributed.schemas import ReconstructRequest

    cfg = _load_cfg(args.config)
    if args.output_dir:
        cfg.outputs_dir = Path(args.output_dir)

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: input directory not found: {input_dir}", file=sys.stderr)
        return 1

    # Deduplicate case-insensitively on Windows
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    seen: set[str] = set()
    files: list[Path] = []
    for p in sorted(input_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in valid_exts:
            norm = str(p.resolve()).lower()
            if norm not in seen:
                seen.add(norm)
                files.append(p)

    if not files:
        print(f"No supported image files found in {input_dir}", file=sys.stderr)
        return 1

    registry = NodeRegistry(
        edge_host_lan=cfg.edge_host_lan,
        edge_host_tailscale=cfg.edge_host_tailscale,
        edge_port=cfg.edge_port,
        edge_api_key=cfg.edge_api_key,
    )
    await registry.probe_all(force=True)

    scheduler = DistributedScheduler(settings=cfg, registry=registry)
    try:
        items = [(p.name, p.read_bytes()) for p in files]
        req = ReconstructRequest(
            quality=args.quality,
            routing_policy=args.routing,
            isolate_foreground=args.isolate_foreground,
            ternary_compress=not args.no_ternary,
        )
        batch_res = await scheduler.reconstruct_batch(items, req)
        if args.json:
            print(json.dumps(batch_res.model_dump(), indent=2))
        else:
            print(f"Batch ID:   {batch_res.batch_id}")
            print(
                f"Completed:  {batch_res.succeeded}/{batch_res.total_items} succeeded ({batch_res.failed} failed) in {batch_res.total_ms:.1f} ms"
            )
            print(f"Node Split: {batch_res.node_item_counts}")
        return 0 if batch_res.failed == 0 else 1
    finally:
        await scheduler.close()
        await registry.stop()


async def _run_doctor_async(args: argparse.Namespace) -> int:
    from ternary_ai.distributed.registry import NodeRegistry
    from ternary_ai.distributed.telemetry import collect_local_telemetry, find_nvidia_smi

    cfg = _load_cfg(args.config)
    metrics = collect_local_telemetry(include_gpu=True)

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "nvidia_smi": find_nvidia_smi(),
        "local_metrics": metrics.model_dump(),
        "torch": {},
        "edge_probe": None,
        "models": [],
    }

    # Verify PyTorch + CUDA kernel execution (critical for Blackwell sm_120!)
    try:
        import torch

        torch_info: dict[str, Any] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "kernel_matmul_ok": False,
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            torch_info["device_name"] = props.name
            torch_info["compute_capability"] = f"{props.major}.{props.minor}"
            t0 = time.perf_counter()
            a = torch.randn(512, 512, device="cuda")
            b = torch.randn(512, 512, device="cuda")
            c = a @ b
            torch.cuda.synchronize()
            torch_info["kernel_matmul_ok"] = bool(c.shape == (512, 512))
            torch_info["kernel_matmul_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        report["torch"] = torch_info
    except Exception as exc:
        report["torch"] = {"error": str(exc)}

    # Probe remote edge node with trust_env=False
    registry = NodeRegistry(
        edge_host_lan=cfg.edge_host_lan,
        edge_host_tailscale=cfg.edge_host_tailscale,
        edge_port=cfg.edge_port,
        edge_api_key=cfg.edge_api_key,
    )
    try:
        edge_status = await registry.probe_remote_node(force=True)
        report["edge_probe"] = edge_status.model_dump()
    finally:
        await registry.stop()

    # Inspect XDNA 2 NPU environment
    try:
        from ternary_ai.ai.xdna2_npu import detect_xdna2_environment

        report["xdna2"] = detect_xdna2_environment()
    except Exception as exc:
        report["xdna2"] = {"error": str(exc)}

    # Inspect models
    try:
        from ternary_ai.ai.models import list_models

        report["models"] = list_models(Path(cfg.models_dir))
    except Exception as exc:
        report["models"] = [{"error": str(exc)}]

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("=== TernaryUnityAI v2 System Doctor ===")
    print(f"Python:      {report['python']} ({report['platform']})")
    t_info = report["torch"]
    print(
        f"PyTorch:     {t_info.get('version', 'missing')} | CUDA={t_info.get('cuda_available')} ({t_info.get('cuda_version')})"
    )
    if t_info.get("cuda_available"):
        print(
            f"GPU Kernel:  {t_info.get('device_name')} (sm_{str(t_info.get('compute_capability','')).replace('.','')}) | 512x512 matmul={t_info.get('kernel_matmul_ok')} ({t_info.get('kernel_matmul_ms')} ms)"
        )
    print(
        f"Hardware:    CPU {metrics.cpu_cores_physical}C/{metrics.cpu_cores_logical}T ({metrics.cpu_percent}%) | RAM {metrics.ram_used_gb}/{metrics.ram_total_gb} GB | VRAM {metrics.gpu_vram_used_mb}/{metrics.gpu_vram_total_mb} MB"
    )
    print(f"ONNX Runtime:{metrics.onnx_providers}")
    xdna = report.get("xdna2") or {}
    if isinstance(xdna, dict) and "recommended_profile" in xdna:
        print(
            f"XDNA 2 NPU:  ready={xdna.get('xdna2_ready')} | recommended={xdna.get('recommended_profile')} | profiles={','.join(xdna.get('supported_profiles', []))}"
        )
    edge = report["edge_probe"]
    print(
        f"Edge Node:   {edge['node_id']} -> {edge['status']} (circuit={edge['circuit_state']}, endpoint={edge['active_endpoint']}, rtt={edge['rtt_ms']} ms)"
    )
    if edge.get("last_error"):
        print(f"  Last Err:  {edge['last_error']}")
    print(f"Models Dir:  {cfg.models_dir} ({len(report['models'])} entries)")
    return 0


def _cmd_download_models(args: argparse.Namespace) -> int:
    from ternary_ai.ai.models import MODEL_REGISTRY, ensure_model, verify_onnx_model

    cfg = _load_cfg(args.config)
    models_dir = Path(args.models_dir) if args.models_dir else Path(cfg.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    targets = list(MODEL_REGISTRY.keys()) if args.all else list(args.model or ["depth-v2-small-onnx"])
    for key in targets:
        print(f"[download-models] Ensuring '{key}' into {models_dir} ...")
        path = ensure_model(key, models_dir)
        print(f"  -> Ready: {path}")
        if path.is_file() and path.suffix.lower() == ".onnx":
            info = verify_onnx_model(path)
            print(f"  -> Verified ONNX: {json.dumps(info)}")
    return 0


def _cmd_quantize_npu(args: argparse.Namespace) -> int:
    from ternary_ai.ai.models import ensure_model
    from ternary_ai.ai.xdna2_npu import get_xdna2_profile, quantize_onnx_for_xdna2

    cfg = _load_cfg(args.config)
    models_dir = Path(args.models_dir) if args.models_dir else Path(cfg.models_dir)
    profile = get_xdna2_profile(args.profile)
    base_model_key = getattr(args, "model", None) or "depth-v2-small-onnx-fp32"

    if args.input:
        src = Path(args.input)
    else:
        src = ensure_model(base_model_key, models_dir)

    if args.output:
        dst = Path(args.output)
    else:
        family = "depth-v2-base-onnx" if "base" in base_model_key else "depth-v2-small-onnx"
        suffix_map = {
            "xdna2_int8_a16w8": "model_xdna2_a16w8.onnx",
            "xdna2_int8_a8w8": "model_quantized.onnx",
            "xdna2_bf16": "model_xdna2_bf16.onnx",
        }
        out_key = f"{family}-xdna2-a16w8" if profile.name == "xdna2_int8_a16w8" else (
            f"{family}-int8" if profile.name == "xdna2_int8_a8w8" else f"{family}-xdna2-bf16"
        )
        dst = models_dir / out_key / "onnx" / suffix_map.get(profile.name, f"model_{profile.name}.onnx")

    cal_imgs: list[Path] | None = None
    cal_dir_raw = getattr(args, "calibration_dir", None)
    cal_dirs = [Path(cal_dir_raw)] if cal_dir_raw else [
        Path("examples/sample_scenes"),
        Path(__file__).resolve().parents[1] / "examples" / "sample_scenes",
    ]
    for cd in cal_dirs:
        if cd.is_dir():
            found = [
                p for p in sorted(cd.iterdir())
                if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            ]
            if found:
                cal_imgs = found[:16]
                break

    res = quantize_onnx_for_xdna2(
        src,
        dst,
        profile_name=profile.name,
        calibration_images=cal_imgs,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from ternary_ai.ternary_core import run_ternary_benchmark

    res = run_ternary_benchmark()
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ternary-ai",
        description="TernaryUnityAI v2 — Distributed 2D-to-3D Spatial AI CLI",
    )
    parser.add_argument("--config", default=None, help="Path to cluster YAML config")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Run primary orchestrator & Web Studio")
    p_serve.add_argument("--host", default=None, help="Bind host (default from config)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default 8080)")
    p_serve.add_argument("--edge-host-lan", default=None, help="Optional LAN IP/host of microdesktop")
    p_serve.add_argument("--edge-host-tailscale", default=None, help="Tailscale hostname/IP of microdesktop")
    p_serve.add_argument("--edge-port", type=int, default=None, help="Edge worker port (default 8091)")
    p_serve.add_argument("--enable-zmq", action="store_true", help="Enable legacy ZeroMQ REP bridge on port 5555")
    p_serve.add_argument("--log-level", default="info")
    p_serve.set_defaults(func=_cmd_serve)

    # edge
    p_edge = sub.add_parser("edge", help="Run lightweight ONNX edge worker (microdesktop)")
    p_edge.add_argument("--host", default="0.0.0.0")
    p_edge.add_argument("--port", type=int, default=8091)
    p_edge.add_argument("--models-dir", default=None)
    p_edge.add_argument("--api-key", default=None, help="Optional X-Ternary-Key secret")
    p_edge.add_argument(
        "--npu-profile",
        default="auto",
        choices=["auto", "xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16", "fp16_dml"],
        help="AMD XDNA 2 NPU / DirectML quantization profile",
    )
    p_edge.add_argument("--log-level", default="info")
    p_edge.set_defaults(func=_cmd_edge)

    # reconstruct
    p_rec = sub.add_parser("reconstruct", help="Reconstruct a single 2D image into 3D meshes")
    p_rec.add_argument("image", help="Path to input image (PNG/JPG/WebP)")
    p_rec.add_argument("--quality", choices=["fast", "balanced", "high"], default="balanced")
    p_rec.add_argument("--routing", choices=["auto", "prefer_edge", "local_gpu", "local_cpu"], default="auto")
    p_rec.add_argument("--depth-scale", type=float, default=1.5)
    p_rec.add_argument("--discontinuity-threshold", type=float, default=0.08)
    p_rec.add_argument("--isolate-foreground", action="store_true")
    p_rec.add_argument("--full-360", action="store_true", help="Synthesize closed 360-degree watertight volume")
    p_rec.add_argument("--no-oblique-synthesis", action="store_true", help="Disable 3DMM oblique texture unwrapping")
    p_rec.add_argument("--no-ternary", action="store_true")
    p_rec.add_argument("--ecc", action="store_true", help="Enable SECDED ternary ECC")
    p_rec.add_argument("--output-dir", default=None)
    p_rec.add_argument("--json", action="store_true")
    p_rec.set_defaults(func=lambda a: asyncio.run(_run_reconstruct_async(a)))

    # batch
    p_batch = sub.add_parser("batch", help="Batch-reconstruct a directory across the cluster")
    p_batch.add_argument("input_dir", help="Directory containing images")
    p_batch.add_argument("--quality", choices=["fast", "balanced", "high"], default="fast")
    p_batch.add_argument("--routing", choices=["auto", "prefer_edge", "local_gpu", "local_cpu"], default="auto")
    p_batch.add_argument("--isolate-foreground", action="store_true")
    p_batch.add_argument("--no-ternary", action="store_true")
    p_batch.add_argument("--output-dir", default=None)
    p_batch.add_argument("--json", action="store_true")
    p_batch.set_defaults(func=lambda a: asyncio.run(_run_batch_async(a)))

    # doctor
    p_doc = sub.add_parser("doctor", help="Diagnose GPU, CUDA sm_120, ONNX, edge node, and models")
    p_doc.add_argument("--json", action="store_true")
    p_doc.set_defaults(func=lambda a: asyncio.run(_run_doctor_async(a)))

    # download-models
    p_dl = sub.add_parser("download-models", help="Download and verify depth/segmentation models")
    p_dl.add_argument("--model", action="append", help="Model registry key (repeatable)")
    p_dl.add_argument("--all", action="store_true", help="Download all registered models")
    p_dl.add_argument("--models-dir", default=None)
    p_dl.set_defaults(func=_cmd_download_models)

    # quantize-npu
    p_qnpu = sub.add_parser(
        "quantize-npu",
        help="Quantize ONNX depth model & generate VAIP config for AMD XDNA 2 NPU",
    )
    p_qnpu.add_argument(
        "--profile",
        default="xdna2_int8_a16w8",
        choices=["xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16"],
        help="Target AMD XDNA 2 quantization profile",
    )
    p_qnpu.add_argument(
        "--model",
        default="depth-v2-small-onnx-fp32",
        help="Source ONNX registry key to download/quantize (when --input is omitted)",
    )
    p_qnpu.add_argument("--input", default=None, help="Input ONNX path (overrides --model)")
    p_qnpu.add_argument("--output", default=None, help="Output quantized ONNX path")
    p_qnpu.add_argument("--calibration-dir", default=None, help="Optional folder of calibration images")
    p_qnpu.add_argument("--models-dir", default=None)
    p_qnpu.add_argument("--dry-run", action="store_true", help="Generate VAIP config & profile manifest without quantizing weights")
    p_qnpu.set_defaults(func=_cmd_quantize_npu)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run Balanced Ternary Core benchmark")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
