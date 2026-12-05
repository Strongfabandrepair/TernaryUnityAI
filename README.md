<p align="center">
  <img src="assets/branding/hero-banner.png" alt="TernaryUnityAI v2.0 — Distributed 2D-to-3D Spatial AI Studio" width="100%" />
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8%20(sm__120)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA 12.8" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-VitisAI%20%7C%20DirectML-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Web%20Studio%20%26%20WS-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="UnityProject/README.md"><img src="https://img.shields.io/badge/Unity%20URP-2022.3%20LTS%20%7C%20Unity%206%20%7C%20Quest%203-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity URP Quest 3" /></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-73%2F73%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest 73/73 Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22D3EE?style=for-the-badge" alt="MIT License" /></a>
</p>

---

# TernaryUnityAI v2.0

**Turn any 2D photo or concept art into a clean, PBR-textured 3D mesh (`.glb`, `.obj`, `.ply`) in milliseconds—ready for the browser, Unity URP, and Meta Quest 3—powered by a Balanced Ternary (`{-1, 0, +1}`) core and a self-healing GPU + Edge NPU cluster.**

---

## Why TernaryUnityAI v2?

Most monocular 2D-to-3D scripts produce torn "rubber-sheet" geometry, lock you into a single heavyweight GPU, and leave you writing brittle glue code to get meshes into Unity or VR. **TernaryUnityAI v2.0 solves all three out of the box:**

* **Seamless Two-Layer Layered Depth Mesh (`layered-depth-mesh`) + Balanced Ternary (`{-1, 0, +1}`) Cliff Classification**: Replaces torn single-layer heightfields with a watertight two-layer 3D reconstruction—true `1/Z` inverse-depth perspective unprojection, cached **`RMBG-1.4`** neural foreground matting + **`Big-LaMa`** CUDA background inpainting (with graceful CPU/OpenCV fallback on fresh installs), RANSAC planar background fitting, Screened Poisson harmonic dome inflation, 2D isotropic face smoothing, and native-resolution 2-primitive glTF 2.0 (`.glb`) export with denoised PBR Normal, AO, and Roughness maps.
* **20× Smaller Depth Payloads with Real `TernaryCore` Codec + SECDED ECC**: Packs 5 balanced trits per byte ($3^5 = 243 \le 256$, 1.6 bits/trit, >31 dB PSNR) with optional GF(3) single-trit error correction and double-trit detection—backed by a full, unit-tested 30-opcode Balanced Ternary VM, ALU, and 729-word ECC memory engine.
* **Works on One PC, Scales Automatically to Two**: Run standalone on a single workstation, or pair a primary **NVIDIA RTX 5070** workstation (`cyberpowerpc`) with a low-power **AMD Ryzen AI 9 HX 370** edge node (`microdesktop`, Beelink SER9) over LAN/Tailscale. A **3-state circuit breaker** (`HEALTHY → OPEN → HALF_OPEN`) delivers **zero failed jobs** even if your edge machine goes to sleep mid-batch.
* **Plain-English Web Studio + Native Unity / Meta Quest 3 Streaming**: Inspect interactive Three.js PBR meshes under neutral Studio lighting (`NeutralToneMapping`) with exact optical-axis camera alignment at `http://localhost:8080`—complete with **Quick Use-Case Presets** (*Natural Portrait*, *Room / Landscape*, *Isolated 3D Prop*, *Quick Draft*), per-setting `?` info popovers, and a searchable **Settings & Workflow Guide** drawer—or stream `.glb` assets straight into Unity URP and Meta Quest 3 via `com.unity.cloud.gltfast` with VR-safe Holographic and Toon HLSL shaders and OpenXR Hand Tracking.

---

## Live Studio & Pipeline Showcase

> **Live Web Studio Dashboard (`/`):** Real capture showing `cyberpowerpc` (NVIDIA RTX 5070) + `microdesktop` (`DmlExecutionProvider`, `CIRCUIT: HEALTHY`) online over WebSocket telemetry alongside a seamless two-layer 384-grid PBR `.glb` mesh of `studio_sculpture.png` under neutral Studio lighting (`141,546` vertices, `280,692` faces, `3,267` cliff faces culled), **Quick Use-Case Presets**, and the **Settings Guide** header action.

![TernaryUnityAI v2 Live Web Studio](assets/screenshots/web-studio-live.png)

> **Multi-Stage Reconstruction Pipeline Showcase:** Real end-to-end 384-grid Two-Layer LDM outputs across `studio_sculpture`, `cyber_archway`, and `mountain_vista` (**Original 2D → AI Depth Map → Denoised PBR Normal Map → Balanced Ternary `-1/0/+1` Discontinuity Mask**) with RANSAC planar backdrops, Big-LaMa inpainting, native 2-primitive GLB export, and 20× 5-trit/byte compression metrics.

![TernaryUnityAI v2 Reconstruction Pipeline Showcase](assets/screenshots/pipeline-showcase.png)

---

## Key Features at a Glance

| Pillar | What You Get in v2.0 |
| :--- | :--- |
| **Neural Depth, Matting & Inpainting** | Depth Anything V2 Small/Base/Large (PyTorch CUDA 12.8 BF16/FP16 on RTX 5070 `sm_120`), ONNX FP16/FP32/INT8 (`VitisAI NPU → DirectML iGPU → CPU`), optional cached **`RMBG-1.4`** CUDA matting & **`Big-LaMa`** CUDA background inpainting, plus `BiRefNet ONNX` / zero-download depth-saliency & OpenCV fallbacks. |
| **Balanced Ternary Core** | Complete `TernaryCore` (`Trit`, `Tryte`, `Word`, `TernaryALU`, 30-opcode `TernaryVM`, GF(3) SECDED `TernaryECCMemory`), BitNet b1.58-style 5-trit/byte depth codec (**~20× compression**), and `{-1, 0, +1}` discontinuity mask classifier. |
| **Distributed Self-Healing Cluster** | Dual-endpoint LAN → Tailscale MagicDNS discovery, proxy-safe RPC (`trust_env=False`), 3-state circuit breaker failover, parallel `high`-tier execution (GPU depth + Edge matting simultaneously), and work-stealing batch fanout. |
| **Seamless Two-Layer LDM Builder** | True `1/Z` inverse-depth projection, quality-adaptive grids (`256`/`384`/`512`), RANSAC planar background fitting, Screened Poisson harmonic dome inflation, 2D isotropic face smoothing, native-resolution 2-primitive `.glb` export (plus `.obj`+`.mtl` and `.ply`), and denoised PBR Normal/AO/Roughness maps. |
| **Plain-English Web Studio (`/`)** | Dark-mode glassmorphic dashboard with live 2s WebSocket telemetry, **Quick Use-Case Presets** (*Natural Portrait*, *Room / Landscape*, *Isolated 3D Prop*, *Quick Draft*), per-setting `?` info popovers, searchable **Settings Guide** drawer, neutral Studio PBR Three.js viewport with exact optical-axis camera framing, 3 built-in samples, and live Ternary Benchmark. |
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

All numbers below were measured live on **1024×768** scenes across `cyberpowerpc` (Intel Core i9-14900F + NVIDIA RTX 5070 12 GB, PyTorch `2.11.0+cu128` `sm_120`) and `microdesktop` (Beelink SER9 AMD Ryzen AI 9 HX 370, `onnxruntime-directml`, port `8091`), with **67/67 pytest unit, integration, fresh-install fallback, and E2E tests passing**:

| Workload / Stage | Execution Node & Provider | Warm Latency | Measured Output / Notes |
| :--- | :--- | ---: | :--- |
| **Depth (`fast` — Small)** | `cyberpowerpc` RTX 5070 (`sm_120`, BF16) | **11.45 ms** | Warm `11.24–11.65 ms` (512×512 CUDA matmul verified) |
| **Depth (`balanced` — Base)** | `cyberpowerpc` RTX 5070 (`sm_120`, BF16) | **23.14 ms** | Warm `23.09–23.19 ms` |
| **Edge Depth (`fast` — ONNX FP16)** | `microdesktop` Beelink SER9 (`DmlExecutionProvider`) | **68.40 ms** | Warm `67.30–71.65 ms`; `160 ms` full RTT incl. **20.00×** 5-trit wire transport (`30.59 dB` PSNR; `15.88×` w/ ECC) |
| **Seamless Two-Layer LDM (`balanced`, 384-grid)** | `cyberpowerpc` RTX 5070 (CUDA Poisson + RANSAC + Big-LaMa) | **923 ms** *(613 ms GLB)* | Full 2-layer LDM + GPU Screened Poisson + GPU Batched RANSAC + fixed 512² Big-LaMa CUDA + 3DMM Oblique UV synthesis + native GLB/OBJ/PLY (`studio_sculpture`: `141,546` verts / `280,692` faces; down from `6.5–8.2 s`) |
| **Fast Single-Layer E2E (`auto` Fast, 256-grid)** | `microdesktop` (DirectML) + `cyberpowerpc` (MeshBuilder) | **962.65 ms** | Edge depth `67.21 ms` + 5-trit transport (`19.9999×`, `30.59 dB`) + 256-grid MeshBuilder `684.14 ms` (`48,915` verts / `3,054` culled) |
| **Distributed Parallel (`auto` + Foreground)** | `cyberpowerpc` GPU Depth (`22.03 ms`) ‖ `microdesktop` Seg (`67.61 ms`) | **921.38 ms** | Concurrent GPU depth + Edge segmentation (`256`-grid isolated foreground cutout: `16,699` verts / `30,619` faces) |
| **Work-Stealing Batch Fanout (3 Scenes)** | `cyberpowerpc` (1 scene) + `microdesktop` (2 scenes) | **2,039.11 ms** | **3/3 succeeded** (~`680 ms/scene` effective cluster throughput at `fast` 256-grid tier) |
| **Circuit-Breaker Failover (`prefer_edge`)** | Simulated `microdesktop` outage → `cyberpowerpc` GPU | **0 failed jobs** | Automatic `HEALTHY → OPEN → HALF_OPEN` failover & recovery verified in `tests/test_e2e_smoke.py` |
| **TernaryCore 5-Trit/Byte Depth Codec** | `cyberpowerpc` (`1024×768` depth: `3.15 MB → 157 KB`) | **24.0–26.1 ms** | **19.9999× compression** (`30.18–44.97 dB` PSNR); 256×256 bench: `2.25 ms`, `19.9988×`, `31.23 dB` |
| **TernaryCore ALU / VM / SECDED ECC** | `cyberpowerpc` i9-14900F (`ternary-ai benchmark`) | **0.62 ms** (`fib(20)`) | **85,580 ALU ops/s**, **273,773 VM cycles/s** (`fib(20)=6765`), **100% single-trit GF(3) SECDED fix** (`0.047 ms`) |

---

## v2.1 Spatial Reconstruction & Hardware Upgrades

All four previously listed v2.0 limitations are now implemented and verified (`73/73` pytest passing):

1. **Foreshortened Oblique Stretching Mitigation (`oblique_synthesis=True`, `ternary_ai/ai/head_3dmm_360.py`)**: Fits a parametric 3DMM cranial pose (yaw, center, semi-axes, mid-sagittal symmetry plane), gently regularizes turned-away cheek geometry, equalizes horizontal 3D arc-length UVs (reducing oblique UV stretch by 17–26%), and synthesizes illumination-matched grazing cheek/temple skin micro-texture with strict facial-landmark exclusion.
2. **Closed 360° Watertight Volume Synthesis & 72°–90° Ear-Rim Stabilization (`full_360=True`, `--full-360`)**: Protects protruding lateral ear rims from backward Poisson roll near 72°–90° silhouettes, and provides an optional watertight, winding-consistent 360° back-shell synthesis stage (Dirichlet-everywhere Screened Poisson rear dome, GPU harmonic rim mid-plane interpolation, GPU Taubin interior smoothing, and background-free non-Janus rear hair/garment/sculpture texture synthesis) for both Two-Layer LDM and Isolated Foreground cutouts.
3. **Native AMD XDNA 2 VitisAI NPU Quantization Profiles (`ternary_ai/ai/xdna2_npu.py`)**: Expands `VitisAIExecutionProvider` with four named quantization profiles (`xdna2_int8_a16w8`, `xdna2_int8_a8w8`, `xdna2_bf16`, and `fp16_dml`), automated VAIP `vaip_config.json` generation, AMD Ryzen AI XCLBIN firmware discovery, static-shape ONNX free-dimension overrides, a Quark/ORT static QDQ quantization CLI (`ternary-ai quantize-npu`), `/api/v1/npu/profiles`, and `/health` + `doctor` telemetry.
4. **Sub-1s GPU-Accelerated Two-Layer LDM Pipeline (`ternary_ai/ai/gpu_geometry.py`)**: Moves Screened Poisson inflation (zero-sync 2-level coarse-to-fine CUDA PCG), batched RANSAC plane & line fitting, constant-time Bilateral Grid filtering, Taubin smoothing, and vertex normals onto PyTorch CUDA, pairs with fixed-shape 512×512 Big-LaMa CUDA inpainting and concurrent PNG/GLB/OBJ/PLY exports—cutting warm 384-grid Two-Layer LDM builds from `6.5–8.2 s` down to **~923 ms** (**~613 ms** GLB-only) on RTX 5070 with seamless CPU fallback.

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
*(Note: Pretrained model weights downloaded at runtime retain their upstream licenses—Apache-2.0 for Depth Anything V2 Small ONNX/HF and optional Big-LaMa, CC-BY-NC-4.0 for Depth Anything V2 Base/Large, MIT for BiRefNet ONNX, and `bria-rmbg-1.4` non-commercial license for optional BRIA RMBG-1.4.)*
