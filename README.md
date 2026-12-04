<p align="center">
  <img src="assets/branding/hero-banner.png" alt="TernaryUnityAI v2.0 — Distributed 2D-to-3D Spatial AI Studio" width="100%" />
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8%20(sm__120)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA 12.8" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-VitisAI%20%7C%20DirectML-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Web%20Studio%20%26%20WS-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="UnityProject/README.md"><img src="https://img.shields.io/badge/Unity%20URP-2022.3%20LTS%20%7C%20Unity%206%20%7C%20Quest%203-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity URP Quest 3" /></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-66%2F66%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest 66/66 Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22D3EE?style=for-the-badge" alt="MIT License" /></a>
</p>

---

# TernaryUnityAI v2.0

**Turn any 2D photo or concept art into a clean, PBR-textured 3D mesh (`.glb`, `.obj`, `.ply`) in milliseconds—ready for the browser, Unity URP, and Meta Quest 3—powered by a Balanced Ternary (`{-1, 0, +1}`) core and a self-healing GPU + Edge NPU cluster.**

---

## Why TernaryUnityAI v2?

Most monocular 2D-to-3D scripts produce torn "rubber-sheet" geometry, lock you into a single heavyweight GPU, and leave you writing brittle glue code to get meshes into Unity or VR. **TernaryUnityAI v2.0 solves all three out of the box:**

* **Zero Rubber-Sheet Artifacts via Balanced Ternary (`{-1, 0, +1}`) Geometry Culling**: Every depth pixel is classified into `-1` (background/occluded drop), `0` (smooth continuous surface → fuse triangles), or `+1` (foreground silhouette ridge → cut cliff edge), stripping stretched background triangles before exporting clean glTF 2.0 PBR meshes with analytical Normal, AO, and Roughness maps.
* **20× Smaller Depth Payloads with Real `TernaryCore` Codec + SECDED ECC**: Packs 5 balanced trits per byte ($3^5 = 243 \le 256$, 1.6 bits/trit, >31 dB PSNR) with optional GF(3) single-trit error correction and double-trit detection—backed by a full, unit-tested 30-opcode Balanced Ternary VM, ALU, and 729-word ECC memory engine.
* **Works on One PC, Scales Automatically to Two**: Run standalone on a single workstation, or pair a primary **NVIDIA RTX 5070** workstation (`cyberpowerpc`) with a low-power **AMD Ryzen AI 9 HX 370** edge node (`microdesktop`, Beelink SER9) over LAN/Tailscale. A **3-state circuit breaker** (`HEALTHY → OPEN → HALF_OPEN`) delivers **zero failed jobs** even if your edge machine goes to sleep mid-batch.
* **Instant Browser Studio + Native Unity / Meta Quest 3 Streaming**: Inspect interactive Three.js PBR meshes, depth colormaps, tangent-space normals, and `{-1, 0, +1}` ternary masks directly at `http://localhost:8080`—or stream `.glb` assets straight into Unity URP and Meta Quest 3 via `com.unity.cloud.gltfast` with VR-safe Holographic and Toon HLSL shaders and OpenXR Hand Tracking.

---

## Live Studio & Pipeline Showcase

> **Live Web Studio Dashboard (`/`):** Real capture showing `cyberpowerpc` (NVIDIA RTX 5070) + `microdesktop` (`DmlExecutionProvider`, `CIRCUIT: HEALTHY`) online over WebSocket telemetry alongside an interactive Three.js PBR `.glb` mesh of `studio_sculpture.png` (`810 ms`, `48,973` vertices, `95,311` faces, `2,099` cliff faces culled).

![TernaryUnityAI v2 Live Web Studio](assets/screenshots/web-studio-live.png)

> **Multi-Stage Reconstruction Pipeline Showcase:** Real end-to-end outputs across `studio_sculpture`, `cyber_archway`, and `mountain_vista` (**Original 2D → AI Depth Map → PBR Normal Map → Balanced Ternary `-1/0/+1` Discontinuity Mask**) with measured latencies, triangle culling, and 20× 5-trit/byte compression metrics.

![TernaryUnityAI v2 Reconstruction Pipeline Showcase](assets/screenshots/pipeline-showcase.png)

---

## Key Features at a Glance

| Pillar | What You Get in v2.0 |
| :--- | :--- |
| **Neural Depth & Matting** | Depth Anything V2 Small/Base/Large (PyTorch CUDA 12.8 BF16/FP16 on RTX 5070 `sm_120`), ONNX FP16/FP32/INT8 (`VitisAI NPU → DirectML iGPU → CPU`), and BiRefNet / depth-saliency foreground isolation. |
| **Balanced Ternary Core** | Complete `TernaryCore` (`Trit`, `Tryte`, `Word`, `TernaryALU`, 30-opcode `TernaryVM`, GF(3) SECDED `TernaryECCMemory`), BitNet b1.58-style 5-trit/byte depth codec (**~20× compression**), and `{-1, 0, +1}` discontinuity mask classifier. |
| **Distributed Self-Healing Cluster** | Dual-endpoint LAN → Tailscale MagicDNS discovery, proxy-safe RPC (`trust_env=False`), 3-state circuit breaker failover, parallel `high`-tier execution (GPU depth + Edge matting simultaneously), and work-stealing batch fanout. |
| **Edge-Aware PBR Mesh Builder** | Perspective unprojection, ternary cliff culling, vectorized Laplacian smoothing, analytical tangent-space Normal/AO/Roughness synthesis, and multi-format export (`.glb`, `.obj`+`.mtl`, `.ply`). |
| **Interactive Web Studio (`/`)** | Dark-mode glassmorphic dashboard with live 2s WebSocket telemetry, Three.js PBR viewport (orbit/pan/zoom/wireframe/studio lighting), 3 built-in 1024×768 sample scenes, and live Ternary Benchmark runner. |
| **Unity URP & Meta Quest 3** | Unity 2022.3 LTS / Unity 6 client with async `glTFast` `.glb` streaming, Single-Pass Instanced VR `HolographicURP` & `ToonURP` HLSL shaders, OpenXR Hand Tracking (`QuestXRController`), VR-safe `DepthAnimator`, and zero-GC `ClusterHudOverlay`. |

---

## Distributed Architecture

![TernaryUnityAI v2 Distributed Architecture](assets/branding/architecture-diagram.png)

1. **Primary Workstation (`cyberpowerpc`, port `8080`)**: Runs the FastAPI orchestrator, Web Studio UI, WebSocket hubs (`/ws/telemetry`, `/ws/unity`), PyTorch CUDA 12.8 (`sm_120`) depth inference, `TernaryCore`, and multi-format PBR mesh generation.
2. **Edge NPU / iGPU Worker (`microdesktop`, port `8091`)**: Lightweight (~1–2 GB RAM) FastAPI + ONNX Runtime worker targeting AMD Ryzen AI 9 HX 370 (`VitisAIExecutionProvider` → `DmlExecutionProvider` → `CPUExecutionProvider`) for fast depth offload, parallel foreground segmentation, and batch fanout.
3. **Resilient Failover**: If `microdesktop` is absent, offline, or trips 2 consecutive health/RPC errors, its circuit opens (`OPEN`) and all traffic routes transparently to `cyberpowerpc` with zero failed jobs, automatically recovering after a 15-second `HALF_OPEN` probe.

Read the full deep dive in **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Verified Hardware & End-to-End Benchmarks

All numbers below were measured live on **1024×768** scenes exporting **256-grid PBR `.glb` + `.obj` + `.ply`** assets across `cyberpowerpc` (Intel Core i9-14900F + NVIDIA RTX 5070 12 GB, PyTorch `2.11.0+cu128` `sm_120`) and `microdesktop` (Beelink SER9 AMD Ryzen AI 9 HX 370, `onnxruntime-directml`, port `8091`), with **66/66 pytest unit, integration, and E2E tests passing**:

| Workload / Stage | Execution Node & Provider | Warm Latency | Measured Output / Notes |
| :--- | :--- | ---: | :--- |
| **Depth (`fast` — Small)** | `cyberpowerpc` RTX 5070 (`sm_120`, BF16) | **11.45 ms** | Warm `11.24–11.65 ms` (512×512 CUDA matmul verified) |
| **Depth (`balanced` — Base)** | `cyberpowerpc` RTX 5070 (`sm_120`, BF16) | **23.14 ms** | Warm `23.09–23.19 ms` |
| **Edge Depth (`fast` — ONNX FP16)** | `microdesktop` Beelink SER9 (`DmlExecutionProvider`) | **68.40 ms** | Warm `67.30–71.65 ms`; `160 ms` full RTT incl. **20.00×** 5-trit wire transport (`30.59 dB` PSNR; `15.88×` w/ ECC) |
| **Full E2E Pipeline (`local_gpu` Balanced)** | `cyberpowerpc` (RTX 5070 + i9-14900F) | **862–1,163 ms** | `studio_sculpture`: `48,973` verts / `95,311` faces / `2,099` culled; `cyber_archway`: `48,966` verts / `2,441` culled; `mountain_vista`: `49,152` verts |
| **Full E2E Pipeline (`auto` Fast Edge Offload)** | `microdesktop` (DirectML) + `cyberpowerpc` (MeshBuilder) | **962.65 ms** | Edge depth `67.21 ms` + 5-trit transport (`19.9999×`, `30.59 dB`) + MeshBuilder `684.14 ms` (`48,915` verts / `3,054` culled) |
| **Distributed Parallel (`auto` + Foreground)** | `cyberpowerpc` GPU Depth (`22.03 ms`) ‖ `microdesktop` Seg (`67.61 ms`) | **921.38 ms** | Concurrent GPU depth + Edge segmentation; `16,699` verts / `30,619` faces (`66,791` bg + cliff faces culled) |
| **Work-Stealing Batch Fanout (3 Scenes)** | `cyberpowerpc` (1 scene) + `microdesktop` (2 scenes) | **2,039.11 ms** | **3/3 succeeded** (~`680 ms/scene` effective cluster throughput) |
| **Circuit-Breaker Failover (`prefer_edge`)** | Simulated `microdesktop` outage → `cyberpowerpc` GPU | **0 failed jobs** | Automatic `HEALTHY → OPEN → HALF_OPEN` failover & recovery verified in `tests/test_e2e_smoke.py` |
| **TernaryCore 5-Trit/Byte Depth Codec** | `cyberpowerpc` (`1024×768` depth: `3.15 MB → 157 KB`) | **24.0–26.1 ms** | **19.9999× compression** (`30.18–44.97 dB` PSNR); 256×256 bench: `2.25 ms`, `19.9988×`, `31.23 dB` |
| **TernaryCore ALU / VM / SECDED ECC** | `cyberpowerpc` i9-14900F (`ternary-ai benchmark`) | **0.62 ms** (`fib(20)`) | **85,580 ALU ops/s**, **273,773 VM cycles/s** (`fib(20)=6765`), **100% single-trit GF(3) SECDED fix** (`0.047 ms`) |

---

## Quick Start

### 1. Single-Machine Workstation Install (Windows 11 + RTX 50-Series / CUDA)

```powershell
git clone https://github.com/Strongfabandrepair/TernaryUnityAI.git
cd TernaryUnityAI

# Automated Python 3.12 + PyTorch CUDA 12.8 (sm_120) + diagnostics installer
.\deployment\install_cyberpowerpc.ps1 -DownloadDefaultModels

# Launch Web Studio & Orchestrator
.\.venv\Scripts\python.exe -m ternary_ai serve --host 0.0.0.0 --port 8080
```

Open **`http://localhost:8080`**, click any built-in sample scene (**Studio Sculpture**, **Cyber Archway**, or **Mountain Vista**), and hit **Generate 3D PBR Mesh**.

### 2. Optional: Add Edge NPU / iGPU Node (`microdesktop` Beelink SER9)

Deploy remotely over SSH from `cyberpowerpc` in one command (uses port `8091` to avoid port `8000` conflicts):

```powershell
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -StartBackground
```

Verify the full two-node cluster and RTX 5070 `sm_120` CUDA kernels:

```powershell
.\.venv\Scripts\python.exe -m ternary_ai doctor
```

### 3. CLI Power Commands

```powershell
# Reconstruct a single image to GLB + OBJ + PLY with foreground isolation & SECDED ECC
.\.venv\Scripts\python.exe -m ternary_ai reconstruct examples/sample_scenes/studio_sculpture.png --quality high --isolate-foreground --ecc

# Distributed work-stealing batch across cyberpowerpc + microdesktop
.\.venv\Scripts\python.exe -m ternary_ai batch examples/sample_scenes --quality fast --routing auto

# Run Balanced Ternary ALU / VM / SECDED ECC / 5-Trit Codec benchmark
.\.venv\Scripts\python.exe -m ternary_ai benchmark
```

### 4. Unity URP & Meta Quest 3

1. Open [`UnityProject/`](UnityProject/) in **Unity 2022.3 LTS (`2022.3.50f1`)** or **Unity 6 (`6000.0+`)**.
2. Set `TernaryApiClient.ServerBaseUrl` to your workstation address (e.g., `http://cyberpowerpc:8080`).
3. Follow [`UnityProject/README.md`](UnityProject/README.md) and [`docs/INSTALLATION.md`](docs/INSTALLATION.md#5-unity--meta-quest-3-setup) to enable URP, OpenXR, XR Hands, and Quest 3 Vulkan Single-Pass Instanced rendering.

---

## Documentation

| Guide | What It Covers |
| :--- | :--- |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | Distributed cluster topology, LAN→Tailscale discovery, 3-state circuit breaker, parallel/work-stealing scheduling, `TernaryCore` internals, and Unity/Quest 3 streaming. |
| **[`docs/INSTALLATION.md`](docs/INSTALLATION.md)** | Step-by-step setup for `cyberpowerpc` (RTX 5070 `cu128`), `microdesktop` (Beelink SER9 VitisAI/DirectML), single-machine mode, and Unity + Meta Quest 3. |
| **[`docs/USAGE.md`](docs/USAGE.md)** | Web Studio dashboard walkthrough, all 7 CLI subcommands, routing policies & quality tiers, Unity C# component wiring, and troubleshooting. |
| **[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)** | Complete REST (`/api/v1/*`, `/edge/v1/*`), WebSocket (`/ws/telemetry`, `/ws/unity`), and Legacy ZMQ (`:5555`) reference with `curl` & JSON examples. |
| **[`UnityProject/README.md`](UnityProject/README.md)** | Quick Unity Editor setup, URP shader inventory, OpenXR/XR Hands configuration, and icon slots. |
| **[`deployment/edge_service_setup.md`](deployment/edge_service_setup.md)** | Edge worker deployment, Windows Scheduled Task auto-start, firewall rules, and shared-secret auth. |
| **[`CONTRIBUTING.md`](CONTRIBUTING.md)** | Developer setup, running `pytest` & `ruff`, and Python/C#/URP HLSL shader guidelines. |

---

## Repository Layout

```text
TernaryUnityAI/
├── ternary_ai/
│   ├── ternary_core/        # Balanced ternary primitives, ALU, 30-op VM, SECDED ECC, 5-trit codec, {-1,0,+1} mask
│   ├── ai/                  # GPU/ONNX Depth Anything V2, BiRefNet/saliency segmentation, PBR MeshBuilder, model registry
│   ├── distributed/         # NodeRegistry, circuit breaker, DistributedScheduler, edge_server (:8091), telemetry, legacy ZMQ
│   ├── server/              # FastAPI REST + WebSocket server and glassmorphic Three.js Web Studio UI
│   ├── cli.py               # `ternary-ai` CLI (serve, edge, reconstruct, batch, doctor, download-models, benchmark)
│   └── config.py            # Pydantic Settings (`TERNARY_*` env vars + YAML cluster config)
├── UnityProject/            # Unity 2022.3 LTS / Unity 6 URP + Meta Quest 3 OpenXR/XR Hands + glTFast client
├── deployment/              # PowerShell installers for cyberpowerpc, microdesktop, and SSH remote deploy
├── config/                  # `cluster.example.yaml` (copy to gitignored `cluster.yaml`)
├── examples/sample_scenes/  # Built-in 1024x768 showcase scenes (studio_sculpture, cyber_archway, mountain_vista)
├── assets/branding/         # Vector logo, icon suite, hero banner, and architecture diagram
├── docs/                    # Architecture, Installation, Usage, and API Reference guides
└── tests/                   # Pytest unit & integration suites (TernaryCore, AI Pipeline, Distributed Server)
```

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.  
*(Note: Pretrained model weights downloaded at runtime retain their upstream licenses—Apache-2.0 for Depth Anything V2 Small ONNX/HF, CC-BY-NC-4.0 for Depth Anything V2 Base/Large, MIT for BiRefNet ONNX.)*
