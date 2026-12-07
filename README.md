<p align="center">
  <img src="assets/branding/hero-banner.png" alt="TernaryUnityAI v2.0 — Distributed 2D-to-3D Spatial AI Studio" width="100%" />
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8%20(sm__120)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA 12.8" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-VitisAI%20%7C%20DirectML-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-Web%20Studio%20%26%20WS-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="UnityProject/README.md"><img src="https://img.shields.io/badge/Unity%20URP-2022.3%20LTS%20%7C%20Unity%206%20%7C%20Quest%203-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity URP Quest 3" /></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-103%2F103%20Passed-10B981?style=for-the-badge&logo=pytest&logoColor=white" alt="Pytest 103/103 Passed" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-D8A456?style=for-the-badge" alt="MIT License" /></a>
</p>

---

# TernaryUnityAI v2.3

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
| **Task-Aware Multi-Model AI Stack** | **Smart Scene Router** (`ternary_ai/ai/scene_router.py`) selects the optimal SOTA engine per photo across both devices: **Apple Depth Pro** (`apple/DepthPro-hf`, stage-wise GPU-streamed 1536px metric depth + auto FOV + sharp hair/glasses for portraits & `ultra` — **~7.81 GB total peak VRAM** / `4.23 GB` free headroom on RTX 5070), optional **Low-VRAM Fast Portrait** (`Depth-Anything-V2-Large` toggle + automatic `< 2,600 MB` free-VRAM headroom guard), **Microsoft MoGe-2** (`Ruicheng/moge-2-vitl-normal`, metric 3D point maps + direct neural surface normals + exact camera intrinsics for landscapes/architecture), **Tencent Hunyuan3D-2mini Turbo** (`tencent/Hunyuan3D-2mini`, true watertight generative 360° meshes for isolated/snipped props), **Depth Anything V2 Small/Base/Large** (CUDA 12.8 BF16 with `use_fast=True`), and **`microdesktop` DirectML + XDNA 2 runtime** (`onnxruntime-vitisai` + `DmlExecutionProvider` with `Depth-V2-Base ONNX FP16` for Balanced, `Small ONNX FP16` for Fast, and `BiRefNet ONNX FP16` matting) so `cyberpowerpc` stays free while multitasking. |
| **Balanced Ternary Core** | Complete `TernaryCore` (`Trit`, `Tryte`, `Word`, `TernaryALU`, 30-opcode `TernaryVM`, GF(3) SECDED `TernaryECCMemory`), BitNet b1.58-style 5-trit/byte depth codec (**~20× compression**), and `{-1, 0, +1}` discontinuity mask classifier. |
| **Distributed Self-Healing Cluster** | Dual-endpoint LAN → Tailscale MagicDNS discovery, proxy-safe RPC (`trust_env=False`), 3-state circuit breaker failover, parallel `high`-tier execution (GPU depth + Edge matting simultaneously), and work-stealing batch fanout. |
| **Seamless Two-Layer LDM Builder** | True `1/Z` inverse-depth projection, quality-adaptive grids (`256`/`384`/`512`), RANSAC planar background fitting, Screened Poisson harmonic dome inflation, 2D isotropic face smoothing, native-resolution 2-primitive `.glb` export (plus `.obj`+`.mtl` and `.ply`), and denoised PBR Normal/AO/Roughness maps. |
| **Plain-English Web Studio (`/`)** | **Obsidian-Aurora Pro Studio UI** (cool obsidian slate `#07090F` with electric cyan, radiant violet, and luminous emerald accents, `Space Grotesk` + `Plus Jakarta Sans` + `JetBrains Mono` typography), **3D spatial perspective tilt hover micro-animations** with Z-layer parallax, **custom 3D Balanced-Ternary Gyro-Prism loader & real-time stage progress bar** (live WebSocket stage stepper + elapsed timer), **custom 3D spatial `?` hover & click popovers with flowing rainbow gradient text**, **scroll-progress bars** & **scroll-spy Settings Guide drawer**, **cursor spotlight hover**, **gliding segmented pills**, live `WORKING` pulse + offloaded job/latency telemetry, **Scene Mode** router selector, **Interactive Snipping Tool**, and Three.js PBR viewport. |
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

All numbers below were measured live on **1024×768** scenes across `cyberpowerpc` (Intel Core i9-14900F + NVIDIA RTX 5070 12 GB, PyTorch `2.11.0+cu128` `sm_120`) and `microdesktop` (Beelink SER9 AMD Ryzen AI 9 HX 370, AMD Ryzen AI 1.6.1 `onnxruntime-vitisai` + `DmlExecutionProvider`, port `8091`), with **93/93 pytest unit, integration, regression, fresh-install fallback, and E2E tests passing**:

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

### Closed-Loop Quality, Continuity & Performance Optimization (`iter_000` → `iter_003`)

Measured across all 3 showcase scenes (`studio_sculpture`, `cyber_archway`, `mountain_vista`) plus a 12.2 MP (`3024×4032`) portrait fixture at `high` tier using `scripts/bench_loop.py` and `scripts/mesh_metrics.py`:

| Iteration | Continuity (30%) | Depth / PBR / Ternary (25%) | Latency & VRAM (25%) | Routing, Telemetry & UI (20%) | **Composite (0–100)** | Peak VRAM / Headroom |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`iter_000` (Baseline)** | 0.00 | 9.69 | 75.66 | 63.00 | **33.94** | `11.514 GB` / `436.7 MB` free *(stale 9.98 GB server footprint caused live `high` / `local_gpu` OOMs; portrait `78,561 ms`, `LCR 0.8446`, `bg_pullthrough 0.0847`)* |
| **`iter_001` (VRAM Lifecycle + Continuity)** | 95.49 | 93.56 | 69.14 | 100.00 | **89.32** | `11.030 GB` / `932.0 MB` free *(all 4 `high` scenes & `4/4` routing policies pass; `avg_high_wall 4,526.6 ms`, `proxy 961.9 ms`, portrait `4,520.8 ms`)* |
| **`iter_002` (CPU-RAM Swap + Bowtie & Slope Fix)** | 96.74 | 93.56 | 80.70 | 100.00 | **92.59** | `9.679 GB` / `2,315.4 MB` free *(`weighted_lcr = 1.0000`, `hole_and_clip = 0.0000`, `spikes = 0.0000`, `avg_high_wall = 4,017.1 ms`, portrait `6,730.6 ms`)* |
| **`iter_003` (Lipschitz Backdrop + Streamed Depth Pro + XDNA 2 Runtime)** | **99.47** | **93.56** | **81.42** | **100.00** | **93.59** | **`7.806 GB` / `4,233.2 MB` free** *(portrait bg `edge_stretch_ratio` `0.01279 -> 0.000008` `-99.94%`, `weighted_stretch = 0.00085`, `proxy 1,250.2 ms`, portrait `4,987.1 ms` / `fast_portrait` `4,837.6 ms`)* |

Key v2.3.2 – v2.3.3 optimization fixes included in **`93.59 / 100`**:
* **VRAM Lifecycle, CPU-RAM Swap & Streamed Depth Pro**: `PYTORCH_CUDA_ALLOC_CONF` (`max_split_size_mb:64,garbage_collection_threshold:0.55`), direct BF16/FP16 Hugging Face weight loading (`low_cpu_mem_usage=True`), CPU-RAM offload caching (`offload_to_cpu()`), stage-wise GPU streaming (`_run_depth_pro_streamed()` keeping Depth Pro weights on CPU RAM and chunking 35 ViT patches in groups of 5, dropping total RTX 5070 peak VRAM from `9.68 GB` down to **`7.81 GB` / `4.23 GB` free**), optional **Low-VRAM Fast Portrait** toggle (`fast_portrait`) + automatic `< 2,600 MB` free-VRAM guard (`_check_low_vram_guard()`), zero-idle-VRAM `Big-LaMa`, quality-adaptive resolution capping (`768` / `1024` / `1536`), and automatic OOM cache eviction + retry.
* **Geometry Continuity & Horizon Stretch Elimination**: Face-edge connected-component shard pruning (`_prune_disconnected_mesh_shards`) eliminating single-vertex bowtie fragments, primary-subject corner-island filtering, rim sliver culling, dilated-halo + post-Taubin Layer A clearance, and **far-horizon `tanh` Z compression + 3-pass bidirectional 2D Lipschitz slope clamping (`_enforce_background_lipschitz_slope_2d()`)** cutting portrait background stretch from `0.01279` down to **`0.000008` (`-99.94%`)**.
* **AMD XDNA 2 NPU Runtime (`microdesktop`) & Ternary Telemetry**: Installed AMD Ryzen AI 1.6.1 `.venv-xdna2` (`onnxruntime-vitisai==1.23.2` + `voe==1.6.1`, `VitisAIExecutionProvider` + `DmlExecutionProvider` both active, `quicktest.py` verified at 398 NPU ops on Strix Point XDNA 2; Depth Anything V2 ViT/DPT runs via ~64 ms Radeon 890M FP16 DirectML due to VAIP 1.6.1's 2.83% AIE coverage on its DPT graph while quantized INT8 models remain cached), 2-step Lloyd-Max threshold & scale refinement (`20×` packing, `0` unrecovered GF(3) SECDED errors), truthful `routing_reason` reporting, and live free-VRAM headroom indicators.

---

## v2.1 – v2.3 Spatial Reconstruction, Multi-Model SOTA Router & Studio Upgrades

All major pipeline, multi-model routing, hybrid Float32/Ternary geometry, UI, and edge-service upgrades are verified end-to-end (**103/103 pytest passing**: 101 core/integration/E2E tests + 2 automated Phase 3 portrait mesh quality & hybrid codec tests):

* **Hybrid Float32 / Ternary Portrait Continuity (`v2.3.4`)**:
  * **Pure `float32` Geometry Core (`depth_gpu.py`, `mesh_builder.py`, `scheduler.py`)**: Keeps Depth Pro's `fusion_stage` in `bfloat16`/`float16` (`eff_chunk=8`) and casts only the final `head` + `fused.float()` to `torch.float32`, eliminating BF16 contour terracing (**`1,020` -> `197,025` unique face ROI depth values**, 193× gain) at **`3.76 GB` peak VRAM**.
  * **Joint Guided Depth-to-Matte Fusion (`depth_matte_fusion.py`)**: Aligns `microdesktop` BiRefNet alpha with `cyberpowerpc` `float32` depth via Fast Guided Filtering (RGB + alpha guidance) and morphological depth-edge snapping.
  * **Semantic Ternary Topology Mask & Post-Mesh Streaming (`depth_mask.py`, `quantizer.py`, `ecc.py`)**: Repurposes Ternary logic to a scale-invariant `|∇(1/Z)|` 3-state topology mask (`-1` background, `0` protected foreground/face interior, `+1` true occlusion seam) plus post-mesh lossless mask packing and delta-`uint16` + zlib hybrid residual streaming (`> 88 dB` PSNR, vectorized GF(3) SECDED ECC) without mutating exported master geometry.
  * **Min-Gradient Triangulation, Masked Taubin & Clean Normals (`mesh_builder.py`, `mesh_health.py`, `gpu_geometry.py`, `head_3dmm_360.py`, `normal_baker.py`)**: Min-gradient quad diagonal splitting, masked Taubin smoothing strictly on `ternary_grid == 0`, `>= 16 px` cosine-feathered 3DMM oblique synthesis, `[0, 1]` relief boost tapering, angle- and area-weighted vertex normals, `< 0.5%` micro-island pruning, and curvature-continuous sagitta hole filling.
  * **Measured Portrait Results (`IMG_1147.JPG` Portrait/High)**: Warm runtime **`10.93 s`** (`6.50–11.51 s` warm, **`6.65 s`** isolated, down from `68.11 s` Studio / `18.60 s` headless), **`0`** interior culled triangles, **`1`** connected foreground component, **`0`** non-manifold edges/holes, and **`0.457%`** face dihedral jumps `> 20°` (detailed in [`artifacts/final_report.md`](artifacts/final_report.md)).

0. **Task-Aware Multi-Model SOTA Router & Edge-First Multitasking Offload (`scene_router.py`, `moge_gpu.py`, `gen3d_gpu.py`, `depth_gpu.py`, `edge_server.py`)**:
   - **Portraits / Ultra** → **Apple Depth Pro (`apple/DepthPro-hf`)** on RTX 5070 (`use_fast=True` `DepthProImageProcessorFast`, 1536×1536 metric depth + auto camera FOV) + parallel **`BiRefNet ONNX FP16`** matting on `microdesktop`.
   - **Landscapes / Architecture / Interiors** → **Microsoft MoGe-2 (`Ruicheng/moge-2-vitl-normal`)** on RTX 5070 (metric 3D point maps + direct neural surface normals + exact camera intrinsics).
   - **Isolated / Snipped Full-360° Objects** → **`microdesktop` BiRefNet ONNX** cutout + **Tencent Hunyuan3D-2mini Turbo (`tencent/Hunyuan3D-2mini`)** on RTX 5070 (~5 GB VRAM FP16) for true watertight 360° mesh synthesis with photo-projected front/rear albedo blending.
   - **Fast & Balanced Multitasking (`auto` mode)** → Prioritizes **`microdesktop` Beelink SER9 Radeon 890M DirectML** (`Depth-V2-Base ONNX FP16` at **~65–68 ms** warm with startup pre-warm for Balanced, `Small ONNX FP16` for Fast), plus lazy on-demand `.OBJ`/`.PLY` export from `.GLB` for **~816 ms** warm interactive Balanced end-to-end renders (`cyberpowerpc` stays free while you multitask; `BiRefNet ONNX FP16` runs only when cutout/360°/snips is active rather than blocking non-cutout scenes).
1. **Interactive Photo Snipping & Multi-Item Isolation Tool (`ternary_ai/ai/snip_selector.py`, `static/snip-tool.js`)**: Draw **Rectangle Boxes (`B`)**, **Freeform Lassos (`L`)**, or **Brush Strokes (`P`)** directly on any uploaded photo or sample in **`+ Keep Item`** or **`− Cut Out`** mode. **Smart AI Snap** combines cached CUDA `RMBG-1.4` for primary subjects with fast OpenCV GrabCut + depth pruning for arbitrary mid-ground/background objects, includes an instant dimmed-background **Preview Cutout** (`/api/v1/snip/preview`), and isolates single or multiple user-snipped objects cleanly into standalone 3D / 360° meshes or Two-Layer LDM layers.
2. **Real-Photograph Discontinuity Purification & Unobstructed 360° Orbits (`mesh_builder.py`, `head_3dmm_360.py`, `scheduler.py`)**:
   - **Depth-verified hole preservation & tendril pruning**: Keeps genuine background through-holes (e.g., hair/ponytail gaps, arm loops, lawn-chair webbing slots) open while still filling foreground matte dropouts, prunes thin recessed clutter tendrils sticking off limbs/hips, and runs per-component rim depth stabilization.
   - **Full-body 360° closed shell & unobstructed 180° orbits**: Cut-aware Dirichlet Screened Poisson rear dome capped to local limb width, row-banded non-Janus back texture synthesis (preserving hair → garment → lower-body bands without upper-torso hand/skin bleed), single-sided (`doubleSided=False`) background planes in `full_360` mode so orbiting past 90° transparently culls the backdrop, and automatic local CUDA `RMBG-1.4` upgrade whenever an edge node only has `saliency-fallback`.
3. **Foreshortened Oblique Stretching Mitigation (`oblique_synthesis=True`, `ternary_ai/ai/head_3dmm_360.py`)**: Fits a parametric 3DMM cranial pose (yaw, center, semi-axes, mid-sagittal symmetry plane), gently regularizes turned-away cheek geometry, equalizes horizontal 3D arc-length UVs (reducing oblique UV stretch by 17–26%), and synthesizes illumination-matched grazing cheek/temple skin micro-texture with strict facial-landmark exclusion.
4. **Sub-1s GPU-Accelerated Two-Layer LDM Pipeline (`ternary_ai/ai/gpu_geometry.py`)**: Zero-sync 2-level coarse-to-fine CUDA PCG Screened Poisson, GPU harmonic Laplace interpolation, GPU batched RANSAC plane & line fitting, constant-time CUDA Bilateral Grid filtering, CUDA Taubin smoothing & normals, and fixed-shape 512² Big-LaMa CUDA inpainting—cutting warm 384-grid Two-Layer LDM builds from `6.5–8.2 s` down to **~923 ms** (**~613 ms** GLB-only) on RTX 5070.
5. **Native AMD XDNA 2 VitisAI NPU Profiles & NSSM Auto-Starting Edge Service (`ternary_ai/ai/xdna2_npu.py`, `deployment/install_edge_nssm_service.ps1`)**: Four named quantization profiles (`xdna2_int8_a16w8`, `xdna2_int8_a8w8`, `xdna2_bf16`, `fp16_dml`), automated VAIP config & Quark/ORT QDQ CLI (`ternary-ai quantize-npu`), `/api/v1/npu/profiles`, and an idempotent NSSM Windows service installer (`TernaryUnityAI-Edge`) with crash auto-restart and 10 MB log rotation.
6. **Obsidian-Aurora Pro Web Studio UI**: Multi-accent obsidian slate (`#07090F`) + electric cyan, radiant violet, and emerald workspace (`Space Grotesk` + `Plus Jakarta Sans` + `JetBrains Mono`), spring-physics `?` popovers with staggered bullet reveals, top & drawer scroll-progress bars, scroll-spy section jump pills, `IntersectionObserver` scroll-reveal cards, cursor-tracked specular spotlight hover, and gliding segmented indicator pills honoring `prefers-reduced-motion`.

---

## Known Limitations & Recommended Next Steps

Because TernaryUnityAI reconstructs 3D geometry from a **single monocular 2D photograph** at interactive latency, several physical and runtime boundaries remain by design:

| Area | Current Behavior / Limitation | Best Practice & Recommended Next Steps |
| :--- | :--- | :--- |
| **Cold Model-Load Startup (`DepthPro-hf`)** | Initial process startup loads ~1.9 GB `DepthPro-hf` weights and compiles initial CUDA kernels once (`~15–38 s` `warmup_ms` on Windows); subsequent warm `High` portrait builds run in **6.5–11.5 s** (**4.1–6.6 s** isolated). | Keep the Web Studio server running (`ternary-ai serve`) as a warm daemon. **Next step:** add an optional background startup pre-warm hook for `DepthPro-hf` when VRAM headroom allows. |
| **360° Rear-Side Extrapolation** | Isolated props (`object_360`) use **Hunyuan3D-2mini Turbo** for watertight 360° geometry; single-view portraits with `full_360=false` infer unseen back-side depth behind `±35°+` silhouettes. | Use **Isolated 3D Prop** (`object_360`) or enable `full_360=true` when full 360° orbits are needed; use **Natural Portrait** for frontal/oblique depth-relief portraits. |
| **Fine Hair vs. Matte Edge Alignment** | Fast Guided Filtering + 3 px snapping cleans shoulder/collar bleed, while wispy backlit hair strands can still exhibit minor depth-to-alpha offset (`IoU ≈ 0.256`). | Use the **Snipping Tool** (`+ Keep Item` / `− Cut Out`) on complex backlit hair or overlapping limbs. **Next step:** evaluate higher-resolution `1024px` matting guidance when VRAM > 6 GB is free. |
| **Planar Background Layer (Layer A)** | Full-scene Two-Layer LDM models the background sheet using 1–2 GPU RANSAC planes; multi-object outdoor terrain left outside the foreground mask flattens toward the dominant ground/wall plane. | Snip additional mid-ground objects into Layer B with **Keep Item**, or enable **Foreground Isolation** when only the subject is needed. |
| **Native AMD XDNA 2 NPU Runtime** | `microdesktop` (Beelink SER9) runs **AMD Ryzen AI 1.6.1** (`VitisAIExecutionProvider` + `DmlExecutionProvider`), but VAIP 1.6.1 currently partitions only **2.83%** of Depth Anything V2's ViT/DPT graph onto AIE (`~508 ms` CPU fallback vs `~64 ms` Radeon 890M FP16 DirectML). | Keep `NpuProfile = fp16_dml` active by default for ~64 ms DirectML throughput while retaining cached XDNA 2 INT8 ONNX models. **Next step:** re-benchmark Depth Anything V2 ONNX partitioning on newer Ryzen AI VAIP releases. |
| **Framework Deprecations (`torch.jit.load` & FastAPI `on_event`)** | `big-lama.pt` loads via `torch.jit.load` and `edge_server.py` uses `@app.on_event("startup")`, emitting non-fatal deprecation warnings in PyTorch 2.11 / FastAPI. | **Next step:** migrate `edge_server.py` startup to FastAPI `lifespan` context handlers and export `big-lama` via `torch.export` / AOTInductor when upgrading PyTorch. |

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

# Run closed-loop continuity, VRAM, routing, and UI benchmark harness
.\.venv\Scripts\python.exe scripts/bench_loop.py --iter 3 --fast-proxy --out reports/proxy_check.json
.\.venv\Scripts\python.exe scripts/bench_loop.py --iter 3 --tier high --mode portrait --scenes all --out reports/iter_003.json
.\.venv\Scripts\python.exe scripts/mesh_metrics.py --baseline reports/iter_002.json --candidate reports/iter_003.json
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
│   ├── ternary_core/        # Balanced ternary primitives, ALU, 30-op VM, batch SECDED ECC, hybrid/5-trit codecs, semantic {-1,0,+1} mask
│   ├── ai/                  # GPU/ONNX Depth Pro/MoGe-2/DA-V2, depth_matte_fusion, mesh_health, normal_baker, gpu_geometry, head_3dmm_360, MeshBuilder
│   ├── distributed/         # NodeRegistry, circuit breaker, DistributedScheduler, edge_server (:8091), telemetry, legacy ZMQ
│   ├── server/              # FastAPI REST + WebSocket server and Obsidian-Aurora Three.js Web Studio UI (+ snip-tool.js, inspector-tools.js)
│   ├── cli.py               # `ternary-ai` CLI (serve, edge, reconstruct, batch, doctor, download-models, quantize-npu, benchmark)
│   ├── presets.py           # Built-in & custom reconstruction preset loader (`config/presets.yaml`)
│   └── config.py            # Pydantic Settings (`TERNARY_*` env vars + YAML cluster config)
├── UnityProject/            # Unity 2022.3 LTS / Unity 6 URP + Meta Quest 3 OpenXR/XR Hands + glTFast client
├── tools/                   # Headless portrait mesh diagnostics & CUDA 4-view renderer (`diagnose_portrait_mesh.py`)
├── artifacts/               # Portrait continuity audit, loop log, baseline/final diagnostics JSONs & reports
├── scripts/                 # Closed-loop benchmark & continuity scoring (`bench_loop.py`, `mesh_metrics.py`)
├── reports/                 # Saved iteration scorecards (`iter_000.json` -> `iter_003.json`)
├── deployment/              # PowerShell installers for cyberpowerpc, microdesktop, NSSM edge service, and SSH remote deploy
├── config/                  # `presets.yaml` and `cluster.example.yaml` (copy to gitignored `cluster.yaml`)
├── examples/sample_scenes/  # Built-in 1024x768 showcase scenes (studio_sculpture, cyber_archway, mountain_vista)
├── assets/branding/         # Vector logo, icon suite, hero banner, and architecture diagram
├── docs/                    # Architecture, Installation, Usage, and API Reference guides
└── tests/                   # Pytest suites (TernaryCore, AI Pipeline, Portrait Mesh Quality Gates, Studio Upgrades, Distributed Server)
```

---

## License

Licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.  
*(Note: Pretrained model weights downloaded at runtime retain their upstream licenses—Apache-2.0 for Depth Anything V2 Small ONNX/HF and optional Big-LaMa, CC-BY-NC-4.0 for Depth Anything V2 Base/Large, MIT for BiRefNet ONNX, and `bria-rmbg-1.4` non-commercial license for optional BRIA RMBG-1.4.)*
