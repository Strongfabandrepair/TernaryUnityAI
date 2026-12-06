"""Closed-loop HTTP, geometry, VRAM, routing, and UI benchmark runner.

Usage examples:
  python scripts/bench_loop.py --iter 0 --tier high --mode portrait --scenes all --out reports/iter_000.json
  python scripts/bench_loop.py --iter 1 --fast-proxy --out reports/proxy_001.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mesh_metrics import (  # noqa: E402
    analyze_depth_pbr_and_codec,
    analyze_glb_continuity,
    print_comparison,
    score_report,
    verify_ternary_codec_and_ecc,
)

DEFAULT_SAMPLES = ("studio_sculpture", "cyber_archway", "mountain_vista")
PORTRAIT_FIXTURE_NAME = "20160707_185119 Copy.JPG"


class VramSampler:
    """Background 100ms NVML VRAM sampler for true peak & headroom tracking."""

    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        self.total_mb = 0.0
        self.initial_used_mb = 0.0
        self.peak_used_mb = 0.0
        self.min_free_mb = 0.0
        self._handle: Any = None

    def start(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mi = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            self.available = True
            self.total_mb = mi.total / (1024.0 * 1024.0)
            self.initial_used_mb = mi.used / (1024.0 * 1024.0)
            self.peak_used_mb = self.initial_used_mb
            self.min_free_mb = mi.free / (1024.0 * 1024.0)
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            self.available = False

    def _loop(self) -> None:
        import pynvml

        while not self._stop.is_set():
            try:
                mi = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used_mb = mi.used / (1024.0 * 1024.0)
                free_mb = mi.free / (1024.0 * 1024.0)
                if used_mb > self.peak_used_mb:
                    self.peak_used_mb = used_mb
                if free_mb < self.min_free_mb:
                    self.min_free_mb = free_mb
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return {
            "nvml_available": bool(self.available),
            "vram_total_gb": round(self.total_mb / 1024.0, 3),
            "initial_vram_gb": round(self.initial_used_mb / 1024.0, 3),
            "peak_vram_gb": round(self.peak_used_mb / 1024.0, 3),
            "vram_headroom_mb": round(self.min_free_mb, 1),
            "server_vram_peak_delta_mb": round(
                max(0.0, self.peak_used_mb - self.initial_used_mb), 1
            ),
        }


def ensure_portrait_fixture(explicit_path: Path | None) -> Path:
    """Locate or materialize the gitignored 3024x4032 portrait fixture locally."""
    if explicit_path and explicit_path.is_file():
        return explicit_path

    fixture_path = REPO_ROOT / "outputs" / "fixtures" / PORTRAIT_FIXTURE_NAME
    if fixture_path.is_file():
        return fixture_path

    candidates = [
        REPO_ROOT / "outputs" / "dd96341b06dd" / "albedo.png",
    ]
    # Also scan any completed job folder in outputs/ matching 20160707 or 3024x4032
    outputs_dir = REPO_ROOT / "outputs"
    if outputs_dir.is_dir():
        for p in sorted(outputs_dir.glob("*/albedo.png")):
            if p not in candidates:
                candidates.append(p)

    for cand in candidates:
        if cand.is_file():
            try:
                with Image.open(cand) as im:
                    if im.size == (3024, 4032) or cand.parent.name == "dd96341b06dd":
                        fixture_path.parent.mkdir(parents=True, exist_ok=True)
                        im.convert("RGB").save(fixture_path, format="JPEG", quality=96)
                        return fixture_path
            except Exception:
                continue

    raise FileNotFoundError(
        f"Portrait fixture '{PORTRAIT_FIXTURE_NAME}' not found at {fixture_path} "
        "and outputs/dd96341b06dd/albedo.png is missing."
    )


def _check_exports(
    client: httpx.Client, base_url: str, urls: dict[str, str]
) -> dict[str, Any]:
    """Verify GLB, OBJ, and PLY downloads return HTTP 200 and non-empty payloads."""
    results: dict[str, Any] = {}
    tested = 0
    passed = 0
    for fmt in ("glb", "obj", "ply"):
        url = urls.get(fmt)
        tested += 1
        if not url:
            results[fmt] = {"ok": False, "status": 0, "bytes": 0, "error": "missing_url"}
            continue
        t0 = time.perf_counter()
        try:
            r = client.get(f"{base_url}{url}")
            elapsed = (time.perf_counter() - t0) * 1000.0
            ok = r.status_code == 200 and len(r.content) > 64
            if fmt == "glb" and ok:
                ok = r.content[:4] == b"glTF"
            if ok:
                passed += 1
            results[fmt] = {
                "ok": ok,
                "status": r.status_code,
                "bytes": len(r.content),
                "download_ms": round(elapsed, 1),
            }
        except Exception as exc:
            results[fmt] = {"ok": False, "status": 0, "bytes": 0, "error": str(exc)}
    return {"tested": tested, "passed": passed, "details": results}


def _evaluate_scene_result(
    client: httpx.Client,
    base_url: str,
    scene_id: str,
    job: dict[str, Any],
    wall_ms: float,
    *,
    is_portrait_fixture: bool = False,
    verify_exports: bool = True,
) -> dict[str, Any]:
    """Download/locate job GLB + maps and compute continuity & depth/PBR stats."""
    jid = job.get("job_id", "")
    job_dir = REPO_ROOT / "outputs" / jid
    glb_rel = (job.get("files") or {}).get("glb") or f"{jid}.glb"
    glb_path = job_dir / glb_rel

    if not glb_path.is_file() and (job.get("urls") or {}).get("glb"):
        # Download GLB if server wrote to a different cwd
        resp = client.get(f"{base_url}{job['urls']['glb']}")
        if resp.status_code == 200:
            job_dir.mkdir(parents=True, exist_ok=True)
            glb_path.write_bytes(resp.content)

    continuity = (
        analyze_glb_continuity(
            glb_path,
            is_portrait_or_isolated=(
                is_portrait_fixture or bool(job.get("full_360"))
            ),
        )
        if glb_path.is_file()
        else None
    )
    depth_pbr = (
        analyze_depth_pbr_and_codec(job_dir if job_dir.is_dir() else None, continuity)
        if continuity is not None
        else None
    )
    exports = (
        _check_exports(client, base_url, job.get("urls") or {})
        if verify_exports and job.get("status") == "completed"
        else {"tested": 0, "passed": 0, "details": {}}
    )

    stages_map = {
        s["stage"]: s["duration_ms"] for s in (job.get("stages") or []) if "stage" in s
    }
    return {
        "scene_id": scene_id,
        "job_id": jid,
        "status": job.get("status", "failed"),
        "source_name": job.get("source_name"),
        "quality": job.get("quality"),
        "scene_preset": job.get("scene_preset"),
        "detected_scene": job.get("detected_scene"),
        "selected_engine": job.get("selected_engine"),
        "execution_mode": job.get("execution_mode"),
        "routing_reason": job.get("routing_reason"),
        "nodes_used": job.get("nodes_used") or [],
        "server_total_ms": round(float(job.get("total_ms") or 0.0), 2),
        "total_wall_ms": round(wall_ms, 2),
        "stage_ms": stages_map,
        "vertex_count": job.get("vertex_count", 0),
        "face_count": job.get("face_count", 0),
        "culled_faces": job.get("culled_faces", 0),
        "fov_deg": job.get("fov_deg"),
        "is_portrait_fixture": is_portrait_fixture,
        "ternary_codec_psnr_db": (job.get("ternary_codec") or {}).get("psnr_db"),
        "continuity": continuity,
        "depth_pbr": depth_pbr,
        "exports": exports,
    }


def _check_routing_policies(
    client: httpx.Client, base_url: str, edge_online: bool
) -> dict[str, Any]:
    """Test auto, prefer_edge, local_gpu, and local_cpu deterministically."""
    checks: list[tuple[str, str, dict[str, Any]]] = [
        ("auto", "auto", {"quality": "balanced", "routing_policy": "auto", "scene_preset": "auto", "export_formats": ["glb"]}),
        ("prefer_edge", "prefer_edge", {"quality": "fast", "routing_policy": "prefer_edge", "scene_preset": "auto", "export_formats": ["glb"]}),
        ("local_gpu", "local_gpu", {"quality": "fast", "routing_policy": "local_gpu", "scene_preset": "auto", "export_formats": ["glb"]}),
        ("local_cpu", "local_cpu", {"quality": "fast", "routing_policy": "local_cpu", "scene_preset": "auto", "export_formats": ["glb"]}),
    ]
    out: dict[str, Any] = {}
    for key, _, payload in checks:
        t0 = time.perf_counter()
        try:
            r = client.post(
                f"{base_url}/api/v1/samples/studio_sculpture/reconstruct",
                json=payload,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                out[key] = {"passed": False, "status": r.status_code, "error": r.text[:200]}
                continue
            d = r.json()
            nodes = d.get("nodes_used") or []
            mode = d.get("execution_mode", "")
            backend = (d.get("depth_backend") or "").lower()
            if key in ("auto", "prefer_edge") and edge_online:
                ok = "microdesktop" in nodes and mode == "edge_offload"
            elif key == "local_gpu":
                ok = nodes == ["cyberpowerpc"] and mode == "local_gpu"
            elif key == "local_cpu":
                ok = "cyberpowerpc" in nodes and mode == "local_cpu" and (
                    "cpu" in backend or "onnx" in backend
                )
            else:
                ok = d.get("status") == "completed"
            out[key] = {
                "passed": bool(ok),
                "execution_mode": mode,
                "nodes_used": nodes,
                "depth_backend": d.get("depth_backend"),
                "depth_model": d.get("depth_model"),
                "wall_ms": round(ms, 1),
            }
        except Exception as exc:
            out[key] = {"passed": False, "error": str(exc)}
    return out


def _check_ui_and_static(client: httpx.Client, base_url: str) -> dict[str, Any]:
    """Verify UI endpoints, JS syntax, version/label consistency, and clarity controls."""
    from ternary_ai import __version__ as pkg_version

    assets = ["/", "/static/app.js", "/static/styles.css", "/static/settings-guide.js", "/static/snip-tool.js"]
    asset_ok = {}
    html_text = ""
    for path in assets:
        try:
            r = client.get(f"{base_url}{path}")
            asset_ok[path] = r.status_code == 200 and len(r.text) > 100
            if path == "/" and r.status_code == 200:
                html_text = r.text
        except Exception:
            asset_ok[path] = False

    # Check JS syntax with node --check
    js_ok = True
    for js_name in ("app.js", "settings-guide.js", "snip-tool.js"):
        js_path = REPO_ROOT / "ternary_ai" / "server" / "static" / js_name
        if js_path.is_file():
            proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            if proc.returncode != 0:
                js_ok = False

    # UI clarity & consistency checks
    major_minor = ".".join(pkg_version.split(".")[:2])
    version_consistent = f"v{major_minor}" in html_text
    has_microdesktop = "microdesktop" in html_text and "Beelink SER9" in html_text
    has_loader = "gen-progress-overlay" in html_text and "gen-progress-fill" in html_text
    has_preset_badge = "preset-active-badge" in html_text
    has_scene_mode = "scene-segment" in html_text

    # Award 0..15 pts objectively across these checks
    pts = 0.0
    if all(asset_ok.values()):
        pts += 4.0
    if js_ok:
        pts += 3.0
    if version_consistent:
        pts += 2.0
    if has_microdesktop and has_loader and has_preset_badge and has_scene_mode:
        pts += 6.0

    return {
        "assets_200": asset_ok,
        "js_syntax_ok": js_ok,
        "pkg_version": pkg_version,
        "version_consistent_in_html": version_consistent,
        "has_microdesktop_beelink_naming": has_microdesktop,
        "has_3d_loader": has_loader,
        "has_preset_badge": has_preset_badge,
        "has_scene_mode": has_scene_mode,
        "score_15": round(pts, 2),
    }


def _reason_consistent(scene_entry: dict[str, Any]) -> bool:
    reason = (scene_entry.get("routing_reason") or "").lower()
    nodes = [str(n).lower() for n in (scene_entry.get("nodes_used") or [])]
    if not reason:
        return True
    if "microdesktop" in reason and "microdesktop" not in nodes:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="TernaryUnityAI closed-loop benchmark runner.")
    parser.add_argument("--iter", type=int, default=0, help="Iteration index")
    parser.add_argument("--tier", default="high", choices=["fast", "balanced", "high", "ultra"])
    parser.add_argument("--mode", default="auto", choices=["auto", "portrait", "landscape", "object_360", "general"])
    parser.add_argument("--mode-all", action="store_true", help="Apply --mode to sample scenes as well as portrait fixture")
    parser.add_argument("--scenes", default="all", help="'all', 'portrait', or comma-separated scene names")
    parser.add_argument("--fast-proxy", action="store_true", help="Run rapid inner-loop proxy benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--edge-url", default="http://microdesktop:8091")
    parser.add_argument("--portrait-fixture", type=Path, default=None)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    portrait_path = ensure_portrait_fixture(args.portrait_fixture)

    # IMPORTANT: trust_env=False prevents sandbox HTTP_PROXY from hijacking localhost/microdesktop
    client = httpx.Client(trust_env=False, timeout=httpx.Timeout(240.0, connect=5.0))

    pre_health = client.get(f"{args.base_url}/api/v1/health").json()
    pre_edge_node = next(
        (n for n in (pre_health.get("cluster") or {}).get("nodes", []) if n.get("node_id") == "microdesktop"),
        None,
    )
    pre_edge_jobs = int((pre_edge_node or {}).get("jobs_completed") or 0)
    edge_online = False
    try:
        eh = client.get(f"{args.edge_url}/health", timeout=3.0).json()
        edge_online = eh.get("status") == "ok"
    except Exception:
        eh = {"status": "offline"}

    sampler = VramSampler(interval_s=0.1)
    sampler.start()

    scene_results: list[dict[str, Any]] = []
    proxy_run_ms: float | None = None

    if args.fast_proxy:
        # Fast inner loop (~5-12s): studio_sculpture balanced + downsampled 1024px portrait proxy
        t0 = time.perf_counter()
        r_sc = client.post(
            f"{args.base_url}/api/v1/samples/studio_sculpture/reconstruct",
            json={"quality": "balanced", "scene_preset": "auto", "routing_policy": "auto", "export_formats": ["glb"]},
        )
        ms_sc = (time.perf_counter() - t0) * 1000.0
        proxy_run_ms = ms_sc
        scene_results.append(
            _evaluate_scene_result(client, args.base_url, "studio_sculpture(proxy)", r_sc.json(), ms_sc)
        )

        # Downsampled 1024px portrait proxy
        with Image.open(portrait_path) as pim:
            pim = pim.convert("RGB")
            sc = 1024.0 / max(pim.size)
            small_im = pim.resize((int(pim.width * sc), int(pim.height * sc)), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            small_im.save(buf, format="JPEG", quality=90)
        t0 = time.perf_counter()
        r_pt = client.post(
            f"{args.base_url}/api/v1/reconstruct",
            files={"file": (PORTRAIT_FIXTURE_NAME, buf.getvalue(), "image/jpeg")},
            data={
                "quality": "high",
                "scene_preset": "portrait",
                "routing_policy": "auto",
                "export_formats": "glb",
            },
        )
        ms_pt = (time.perf_counter() - t0) * 1000.0
        scene_results.append(
            _evaluate_scene_result(
                client,
                args.base_url,
                PORTRAIT_FIXTURE_NAME,
                r_pt.json(),
                ms_pt,
                is_portrait_fixture=True,
            )
        )
    else:
        raw_scenes = args.scenes.strip()
        if raw_scenes == "all":
            samples_to_run = list(DEFAULT_SAMPLES)
            run_portrait = True
        elif raw_scenes == "portrait":
            samples_to_run = []
            run_portrait = True
        else:
            parts = [p.strip() for p in raw_scenes.split(",") if p.strip()]
            samples_to_run = [p for p in parts if p in DEFAULT_SAMPLES]
            run_portrait = "portrait" in parts or PORTRAIT_FIXTURE_NAME in parts

        for sname in samples_to_run:
            spreset = args.mode if args.mode_all else "auto"
            t0 = time.perf_counter()
            r = client.post(
                f"{args.base_url}/api/v1/samples/{sname}/reconstruct",
                json={
                    "quality": args.tier,
                    "scene_preset": spreset,
                    "routing_policy": "auto",
                    "export_formats": ["glb"],
                },
            )
            ms = (time.perf_counter() - t0) * 1000.0
            scene_results.append(
                _evaluate_scene_result(client, args.base_url, sname, r.json(), ms)
            )

        if run_portrait:
            raw_bytes = portrait_path.read_bytes()
            t0 = time.perf_counter()
            r_p = client.post(
                f"{args.base_url}/api/v1/reconstruct",
                files={"file": (PORTRAIT_FIXTURE_NAME, raw_bytes, "image/jpeg")},
                data={
                    "quality": args.tier,
                    "scene_preset": "portrait" if args.mode == "auto" else args.mode,
                    "routing_policy": "auto",
                    "export_formats": "glb",
                },
            )
            ms_p = (time.perf_counter() - t0) * 1000.0
            if r_p.status_code == 200:
                scene_results.append(
                    _evaluate_scene_result(
                        client,
                        args.base_url,
                        PORTRAIT_FIXTURE_NAME,
                        r_p.json(),
                        ms_p,
                        is_portrait_fixture=True,
                    )
                )
            else:
                scene_results.append(
                    {
                        "scene_id": PORTRAIT_FIXTURE_NAME,
                        "status": "failed",
                        "error": f"HTTP {r_p.status_code}: {r_p.text[:300]}",
                        "total_wall_ms": round(ms_p, 2),
                        "is_portrait_fixture": True,
                    }
                )

    # Routing policies + proxy_run_ms (auto balanced acts as fast proxy timing check too!)
    routing_policies = _check_routing_policies(client, args.base_url, edge_online)
    if proxy_run_ms is None:
        proxy_run_ms = float((routing_policies.get("auto") or {}).get("wall_ms") or 3000.0)

    vram_stats = sampler.stop()
    post_health = client.get(f"{args.base_url}/api/v1/health").json()

    # Check telemetry honesty & population
    edge_node = next(
        (n for n in (post_health.get("cluster") or {}).get("nodes", []) if n.get("node_id") == "microdesktop"),
        None,
    )
    edge_metrics = (edge_node or {}).get("metrics") or {}
    post_edge_jobs = int((edge_node or {}).get("jobs_completed") or 0)
    reasons_ok = all(_reason_consistent(s) for s in scene_results)
    telemetry_checks = {
        "pre_edge_jobs_completed": pre_edge_jobs,
        "edge_jobs_completed": post_edge_jobs,
        "edge_jobs_delta": max(0, post_edge_jobs - pre_edge_jobs),
        "edge_avg_inference_ms": (edge_node or {}).get("avg_inference_ms"),
        "edge_rtt_ms": (edge_node or {}).get("rtt_ms"),
        "edge_npu_profile": edge_metrics.get("npu_profile"),
        "edge_active_onnx_provider": edge_metrics.get("active_onnx_provider"),
        "edge_jobs_incremented": bool(
            edge_node and post_edge_jobs > pre_edge_jobs and edge_node.get("avg_inference_ms") is not None
        ),
        "routing_reason_consistent": reasons_ok,
        "edge_metrics_populated": bool(
            edge_node
            and edge_node.get("rtt_ms") is not None
            and edge_metrics.get("active_onnx_provider")
            and edge_metrics.get("npu_profile") is not None
        ),
    }

    # Aggregate export totals across evaluated scenes
    exp_tested = sum(int((s.get("exports") or {}).get("tested", 0)) for s in scene_results)
    exp_passed = sum(int((s.get("exports") or {}).get("passed", 0)) for s in scene_results)
    ui_checks = _check_ui_and_static(client, args.base_url)

    codec_check = verify_ternary_codec_and_ecc()
    high_times = [s["total_wall_ms"] for s in scene_results if s.get("status") == "completed"]
    eff = {
        **vram_stats,
        "proxy_run_ms": round(float(proxy_run_ms), 2),
        "high_avg_wall_ms": round(sum(high_times) / max(len(high_times), 1), 2),
    }

    report: dict[str, Any] = {
        "iter": args.iter,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tier": args.tier,
        "mode": args.mode,
        "fast_proxy": bool(args.fast_proxy),
        "pre_health_version": pre_health.get("version"),
        "scenes": scene_results,
        "ternary_codec_check": codec_check,
        "efficiency": eff,
        "routing_telemetry_ui": {
            "policies": routing_policies,
            "telemetry": telemetry_checks,
            "exports": {"tested": exp_tested, "passed": exp_passed},
            "ui": ui_checks,
        },
    }
    report["scores"] = score_report(report)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_comparison(report, None)
    print(f"\nWrote benchmark report to: {args.out}")


if __name__ == "__main__":
    main()
