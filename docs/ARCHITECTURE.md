# System Architecture — TernaryUnityAI v2.0

TernaryUnityAI v2.0 is a **distributed 2D-to-3D spatial AI reconstruction platform** combining modern neural monocular depth & foreground matting, a **Balanced Ternary (`{-1, 0, +1}`) computing & compression core**, an **interactive Three.js Web Studio**, and a **Unity URP / Meta Quest 3** runtime streaming client.

It is engineered to scale seamlessly from a **single GPU workstation** up to a **heterogeneous two-node cluster** pairing a high-throughput NVIDIA Blackwell workstation (`cyberpowerpc`) with a low-power AMD Ryzen AI edge node (`microdesktop`).

![TernaryUnityAI v2 Distributed Architecture](../assets/branding/architecture-diagram.png)

---

## 1. High-Level Cluster Topology

| Role | Illustrative Hostname | Reference Hardware | Runtime Stack | Default Port | Primary Responsibilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary Orchestrator & GPU Worker** | `cyberpowerpc` | Intel Core i9-14900F (24C/32T) + NVIDIA GeForce RTX 5070 (12 GB VRAM, Blackwell `sm_120`) | Python 3.12, PyTorch CUDA 12.8 (`cu128`), FastAPI, Uvicorn, Trimesh, OpenCV, PyNVML | `8080` (HTTP/WS)<br>`5555` (Optional ZMQ) | Web Studio UI (`/`), REST/WS APIs, Depth Anything V2 Small/Base/Large (BF16/FP16), PBR mesh reconstruction, `TernaryCore`, distributed job scheduling |
| **Edge NPU / iGPU Worker** | `microdesktop` | Beelink SER9 — AMD Ryzen AI 9 HX 370 (XDNA 2 NPU + Radeon 890M iGPU, 16 GB RAM) | Python 3.12 (`.venv-xdna2`), AMD Ryzen AI 1.6.1 `onnxruntime-vitisai` (`VitisAI` + `DirectML` + `CPU`), FastAPI | `8091` *(avoids port `8000`)* | Lightweight ONNX depth (`depth-v2-small/base-onnx`), BiRefNet / saliency foreground matting, 5-trit/byte ternary depth compression (~1–2 GB RAM footprint) |
| **XR & Studio Clients** | Browser / Meta Quest 3 / CLI | Three.js WebGL2 / Unity 2022.3 LTS or Unity 6 URP / OpenXR | REST (`/api/v1/*`), WebSocket (`/ws/telemetry`, `/ws/unity`), `com.unity.cloud.gltfast` | Client | Interactive 3D PBR inspection, live cluster telemetry HUD, async `.glb` streaming, XR Hands manipulation |

---

## 2. Distributed Networking, Discovery & Circuit Breaker

Cluster coordination lives in [`ternary_ai/distributed/registry.py`](../ternary_ai/distributed/registry.py) (`NodeRegistry`) and [`ternary_ai/distributed/scheduler.py`](../ternary_ai/distributed/scheduler.py) (`DistributedScheduler`).

### Dual-Endpoint Discovery (LAN → Tailscale)

Each remote edge node maintains an ordered endpoint list built by `ClusterSettings.edge_endpoints` in [`ternary_ai/config.py`](../ternary_ai/config.py):

1. **Direct LAN endpoint** (`edge_host_lan`, optional): Tried first for sub-millisecond local RTT when both machines share a LAN segment.
2. **Tailscale MagicDNS endpoint** (`edge_host_tailscale`, default `microdesktop` → `http://microdesktop:8091`): Automatic fallback that works across subnets, Wi-Fi/Ethernet transitions, and remote networks without hardcoding private IPs.

> **Proxy Bypass Guarantee (`trust_env=False`)**: Both `NodeRegistry` and `DistributedScheduler` construct their `httpx.AsyncClient` with `trust_env=False`. This ensures that workstation outbound HTTP proxies (`HTTP_PROXY` / `HTTPS_PROXY`) never hijack or reject local LAN/Tailscale cluster RPC traffic.

### 3-State Circuit Breaker & Zero-Error Failover

`NodeRegistry` runs an asynchronous background heartbeat every `heartbeat_interval_s` (default `5.0s`) with a tight probe timeout (`<= 1.5s`, configurable via `edge_timeout_s`). Every node tracks a 3-state circuit breaker:

```mermaid
stateDiagram-v2
    [*] --> HEALTHY
    HEALTHY --> DEGRADED: 1 failure (timeout / HTTP error)
    DEGRADED --> HEALTHY: Probe or RPC succeeds
    DEGRADED --> OPEN: 2 consecutive failures (failure_threshold=2)
    OPEN --> HALF_OPEN: 15s recovery cooldown OR POST /api/v1/nodes/probe
    HALF_OPEN --> HEALTHY: Recovery probe succeeds
    HALF_OPEN --> OPEN: Recovery probe fails (reset 15s cooldown)
```

* **Zero Failed Jobs**: Whenever `microdesktop` is offline, sleeping, rebooting, or trips `OPEN`, `DistributedScheduler` immediately bypasses remote RPCs without waiting for timeouts and routes 100% of inference locally to `cyberpowerpc` (RTX 5070 CUDA → CPU fallback). The job response records `failover_triggered: true` and `failover_reason` for complete observability.
* **Automatic Recovery**: Once `microdesktop` comes back online, the `HALF_OPEN` probe closes the circuit and restores edge acceleration automatically—no server restart required.
* **Optional Shared-Secret Auth**: Setting `TERNARY_EDGE_API_KEY` on both nodes enforces `X-Ternary-Key` header verification on `/edge/v1/depth` and `/edge/v1/segment`.

---

## 3. Scheduling Modes & Execution Patterns

`DistributedScheduler` supports four routing policies (`auto`, `prefer_edge`, `local_gpu`, `local_cpu`) and three quality tiers (`fast`, `balanced`, `high`):

| Routing Policy | Quality Tier | Execution Mode | Node Partitioning Behavior |
| :--- | :--- | :--- | :--- |
| `auto` | `fast` | `edge_offload` *(or `failover_local`)* | Offloads ONNX depth (and foreground segmentation if requested) to `microdesktop`, returning 5-trit/byte compressed depth. Auto-fails over to `cyberpowerpc` GPU if edge is offline. |
| `auto` | `balanced` | `local_gpu` *(or `distributed_parallel` if foreground isolation enabled)* | Runs `Depth-Anything-V2-Base` on RTX 5070; if `isolate_foreground=true` and `microdesktop` is healthy, runs segmentation in parallel on edge. |
| `auto` | `high` | `distributed_parallel` | Runs `Depth-Anything-V2-Large` (BF16/FP16) on `cyberpowerpc` RTX 5070 **concurrently** (`asyncio.gather`) with foreground segmentation on `microdesktop` NPU/iGPU, then builds the PBR mesh on `cyberpowerpc` i9-14900F. |
| `prefer_edge` | Any | `edge_offload` *(or `failover_local`)* | Always prefers `microdesktop` ONNX depth & segmentation; falls back transparently to `cyberpowerpc` GPU on error. |
| `local_gpu` | Any | `local_gpu` | Forces PyTorch CUDA execution strictly on `cyberpowerpc` RTX 5070 (with CPU fallback if no CUDA GPU exists). |
| `local_cpu` | Any | `local_cpu` | Runs local ONNX Runtime CPU depth (`depth-v2-small-onnx`), falling back to PyTorch fast tier if ONNX model is uncached. |

### Work-Stealing Batch Fanout

For multi-image batches (`POST /api/v1/batch` or `ternary-ai batch`), `DistributedScheduler.reconstruct_batch()` populates an `asyncio.Queue` and spawns concurrent node workers:

* **Worker 1 (`local_gpu`)**: Continuously pulls items onto `cyberpowerpc` RTX 5070.
* **Worker 2 (`prefer_edge`)**: Spawned concurrently whenever `microdesktop` is healthy and `len(items) > 1`.

Because each worker pulls the next image only as soon as it finishes the current one, faster nodes naturally process a larger share of the batch (**work-stealing**), maximizing aggregate cluster throughput without static sharding skew.

* **EXIF Orientation, Resolution Capping, Low-VRAM Guard & Parallel Portrait Offload**: `DistributedScheduler` auto-orients EXIF uploads (`ImageOps.exif_transpose`), caps working inputs by quality tier (`768px` fast, `1024px` balanced, `1536px` high/ultra) before inference and edge RPC, and pairs RTX 5070 streamed `Depth Pro` with parallel `BiRefNet` matting on `microdesktop` for high/ultra portraits under `auto` policy. Enabling **Low-VRAM Fast Portrait** (`fast_portrait=True`)—or triggering `_check_low_vram_guard(threshold_mb=2600.0)` automatically when free VRAM is tight—routes portraits/ultra to `Depth-Anything-V2-Large` + parallel `microdesktop` BiRefNet. `NodeRegistry._parse_edge_metrics()` preserves `npu_profile` and `xdna2_ready` (labeling `Beelink SER9 Edge (Dml · fp16_dml · XDNA2 Ready)`) while syncing remote `jobs_completed` on startup, and `scene_router.py` keeps `edge_assist` and `routing_reason` aligned with actual execution stages.

---

## 4. End-to-End 5-Stage Reconstruction Pipeline

```mermaid
flowchart LR
    A["01. Input Image<br/>(RGB PNG/JPG/WebP)"] --> B["02. Neural Depth &amp; Matting<br/>RTX 5070 PyTorch / Edge ONNX"]
    B --> C["03. TernaryCore<br/>5-Trit Codec + {-1,0,+1} Mask"]
    C --> D["04. Edge-Aware PBR Mesh<br/>Cliff Culling + Normals/AO/Rough"]
    D --> E["05. Multi-Format Export<br/>GLB / OBJ+MTL / PLY -> Studio &amp; Quest 3"]
```

### Stage 1 — Depth Estimation (`ternary_ai/ai/depth_gpu.py`, `moge_gpu.py`, `depth_onnx.py`)
* **Workstation GPU (`GPUDepthEstimator`, `MoGe2Estimator`)**: Sets `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64,garbage_collection_threshold:0.55`, loads HF weights directly in `BF16`/`FP16` with `low_cpu_mem_usage=True` (`use_fast=True`), and resolves local HF snapshots for `Ruicheng/moge-2-vitl-normal`. Apple Depth Pro executes via **stage-wise GPU streaming** (`_run_depth_pro_streamed()`), keeping BF16 weights resident on CPU RAM and streaming one submodule at a time (`patch_encoder` in 5-patch micro-batches → `image_encoder` → `neck` → `fusion_stage` → `head` → `fov_model`), reducing total peak RTX 5070 VRAM to `~7.81 GB` (`4.23 GB` free headroom) with zero accuracy delta (`max_diff = 0.000000`). Inactive heavy CUDA pipelines offload cleanly to CPU RAM (`offload_to_cpu()`), and `_release_all_gpu_caches()` provides automatic CUDA OOM recovery with one-shot retry.
* **Edge ONNX (`ONNXDepthEstimator`)**: Runs `onnx-community/depth-anything-v2-small` / `base` (`model_fp16.onnx`, `model.onnx`, or XDNA 2 INT8 QDQ graphs) inside AMD Ryzen AI 1.6.1 `.venv-xdna2` on `microdesktop`, supporting both `VitisAIExecutionProvider` (`target="X2"` / `"VAIML"`, persistent disk `cacheDir`) and `DmlExecutionProvider` (~64 ms Radeon 890M FP16 DirectML, active under `fp16_dml` while VAIP 1.6.1's DPT `ConvTranspose`/loop subgraph support matures).

### Stage 2 — Foreground Segmentation & Subject Matting (`ternary_ai/ai/segmentation.py`)
* `ForegroundSegmenter` supports a three-tier cascade with zero-download safety on fresh installs:
  1. **BRIA `RMBG-1.4` CUDA (`rmbg-1.4-hf`)**: Optional lazy-loaded PyTorch CUDA foreground matte (~280 ms on RTX 5070), strictly gated by CUDA availability + local cache unless `auto_download=True`. In `balanced`/`high` full-scene builds, `DistributedScheduler` automatically passes a cached `RMBG-1.4` subject mask (`fg_subject_mask`) into the Two-Layer LDM builder for razor-sharp subject silhouettes without clipping hair or temples.
  2. **BiRefNet ONNX (`birefnet-onnx`)**: High-resolution ONNX Runtime foreground segmentation when cached locally (or on `microdesktop`).
  3. **Depth-and-Border-Contrast Saliency (`depth-saliency-fallback`)**: Zero-download fallback ensuring foreground isolation always succeeds on CPU-only or offline environments.

### Stage 3 — Balanced Ternary Core (`ternary_ai/ternary_core/`)
Unlike superficial wrappers, `TernaryCore` is both a complete balanced-ternary computing engine and an active stage inside the 3D pipeline:

| Module | Responsibilities |
| :--- | :--- |
| `trit.py` | Balanced ternary primitives (`Trit` in `{-1, 0, +1}`, symbols `T`/`0`/`1`), 6-trit `Tryte` (`[-364, +364]`), 27-trit `Word`, conversions. |
| `alu.py` | `TernaryALU` — half/full trit adders, ripple-carry `add`/`sub`, shift-and-add `mul`, `divmod`, tritwise `min`/`max`/`consensus`/`any`, shifts, 3-way `cmp`, and status flags. |
| `ecc.py` | `TernaryECCMemory` — systematic **GF(3) SECDED** (`27 data + 7 parity = 34 trits`, $d_{\min} \ge 4$): 100% single-trit error correction across all 34 positions and 100% double-trit error detection across all 2,244 error pairs. |
| `vm.py` | `TernaryVM` — unified **30-opcode Balanced Ternary ISA** (`Opcode`), 9 registers (`R0`–`R8`), 729-word ($3^6$) ECC memory, text mini-assembler `assemble()`, and `run_ternary_benchmark()`. |
| `quantizer.py` | **BitNet b1.58-style Centered AbsMean + 2-Step Lloyd-Max Quantizer & 5-Trit/Byte Base-3 Codec**: initializes centered AbsMean ternary levels and refines thresholds (`±0.5 * scale`) with 2 Lloyd-Max iterations, packing 5 trits per byte ($3^5 = 243 \le 256$, 1.6 bits/trit → **~20× smaller than FP32** with >30 dB real-scene depth PSNR), with optional SECDED ECC protection for resilient `microdesktop` ↔ `cyberpowerpc` depth transport. |
| `depth_mask.py` | **Balanced Ternary Depth-Discontinuity Classifier (`{-1, 0, +1}`)**: compares every pixel's 4-neighbor jump against `discontinuity_threshold` and classifies it as `-1` (background/occluded drop), `0` (smooth surface → fuse triangles), or `+1` (foreground silhouette ridge → cut mesh edge). |

### Stage 4 — Seamless Two-Layer Layered Depth Mesh (`ternary_ai/ai/mesh_builder.py`)
`MeshBuilder.build()` (`reconstructed_with="layered-depth-mesh"`) replaces fragile single-layer heightfields with a watertight two-layer PBR mesh pipeline:
1. **Pure Depth-Space Denoising & Inverse-Depth (`1/Z`) Projection**: Applies edge-preserving bilateral depth filtering (eliminating RGB-to-depth texture embossing) and robust percentile soft-clamping, then unprojects disparity into physically calibrated 3D camera space aligned to `fov_deg` (default `55.0°`), `depth_scale` (default `1.0`), optical-axis `camera_z` pivot, and quality-adaptive mesh resolution (`max_grid` default `384`; automatically maps `fast → 256`, `balanced → 384`, `high → 512` when left at `384`).
2. **Balanced-Ternary Discontinuity & Two-Layer Separation**: Uses the `{-1, 0, +1}` mask (from percentile-aligned depth) and depth-purified `RMBG-1.4` / `BiRefNet` subject masks (`_purify_foreground_mask_with_depth` distinguishing connected head/torso anatomy from detached 2D border clutter), followed by **face-edge connected-component shard pruning** (`_prune_disconnected_mesh_shards`) and boundary sliver culling to eliminate single-vertex bowtie islands.
3. **Foreground Geometry Refinement**: Applies upper-head vertical pitch leveling, bounded-slope **Screened Poisson** harmonic dome inflation (`(-Δ + λ²)h = λ²`), pure 2D isotropic gradient-weighted face & body slope diffusion, downhill internal-skirt UV biasing, sub-pixel iso-contour snapping, rim-normal smoothing, and shrink-free Taubin surface smoothing.
4. **RANSAC Planar Background, Zero Pull-Through, Horizon Lipschitz Clamping & `Big-LaMa` CUDA Inpainting**: Fits architectural background planes via GPU RANSAC with widened bevel smoothing, enforces dilated-halo + global floor clearance, applies **far-horizon `tanh` Z compression (`z_bg_max_span`) + 3-pass bidirectional 2D Lipschitz slope clamping (`_enforce_background_lipschitz_slope_2d`)** + isotropic slope diffusion (cutting outdoor portrait backdrop stretch from `0.012794` to `0.000008`), re-clamps world Z post-Taubin so background planes never protrude in front of foreground subjects, and inpaints behind the subject using **zero-idle-VRAM Big-LaMa TorchScript** (`models/big-lama/big-lama.pt`, swapped cleanly between CPU RAM and CUDA), gracefully falling back to layered OpenCV inpainting on CPU/fresh installs.
5. **Native 2-Primitive GLB, PBR Maps & Studio Viewport**: Exports foreground and background as separate full-resolution glTF 2.0 primitives (`trimesh.Scene({"foreground", "background"})`) so neither layer loses resolution to atlas halving, synthesizes denoised cliff-zeroed tangent-space **Normal**, **AO**, and **Roughness** maps, and returns `camera_z` + `fov_deg` so the Three.js Web Studio (`NeutralToneMapping`, neutral Studio default lights) frames the mesh along its exact optical axis. Also exports Wavefront `.obj` + `.mtl`, vertex-colored `.ply`, and diagnostic PNGs (`albedo.png`, `depth_colormap.png`, `normal_map.png`, `ternary_mask.png`, `ao_map.png`, `roughness_map.png`). Optional `open3d` Screened Poisson surface reconstruction is also supported when installed.

---

## 5. Hardware Telemetry & Observability

`HardwareTelemetryCollector` (`ternary_ai/distributed/telemetry.py`) gathers real-time node stats:
* **NVIDIA GPU**: Queries `pynvml` (`nvidia-ml-py`) for VRAM usage/total, GPU utilization, and temperature, with graceful fallbacks to `torch.cuda` and dynamic Windows DriverStore `nvidia-smi.exe` discovery (even when `nvidia-smi` is not on `PATH`).
* **CPU / RAM / ONNX**: Reports physical/logical cores, CPU %, RAM GB/%, and available/active ONNX Runtime providers via `psutil` and `onnxruntime`.
* **Live Push**: Broadcasts `cluster_snapshot` every 2 seconds on `/ws/telemetry` and job/node lifecycle events on both `/ws/telemetry` and `/ws/unity`.

---

## 6. Unity URP & Meta Quest 3 Streaming Pipeline

The Unity client (`UnityProject/`) avoids fragile v1 ZeroMQ binary mesh serialization by streaming standards-compliant **glTF 2.0 (`.glb`)** assets over HTTP + WebSocket:

1. **`TernaryApiClient.cs`**: Sends images via multipart `POST /api/v1/reconstruct` (or triggers samples via `POST /api/v1/samples/{name}/reconstruct`) and listens to `/ws/unity` for real-time `job_completed` and `node_state_changed` events.
2. **`DistributedMeshLoader.cs`**: Downloads `/api/v1/jobs/{job_id}/files/{job_id}.glb` and instantiates it asynchronously with **`com.unity.cloud.gltfast`** (`GLTFast.GltfImport.LoadGltfBinary`), with a procedural balanced-ternary discontinuity-culled fallback when `TERNARY_NO_GLTFAST` is defined.
3. **VR-Ready URP HLSL Shaders**:
   * `HolographicURP.shader` (`TernaryUnityAI/HolographicURP`): Fresnel rim glow, world-space scanlines, tri-phase chromatic pulse, stereo-aware soft depth fade, SRP Batcher `UnityPerMaterial` CBUFFER, and Single-Pass Instanced VR stereo macros.
   * `ToonURP.shader` (`TernaryUnityAI/ToonURP`): 4-pass URP cel shader (`ToonForward`, `ToonOutline` via `SRPDefaultUnlit`, `ShadowCaster`, `DepthOnly`), `GetMainLight()`, `SampleSH()` ambient floor, safe `saturate()` specular, SRP Batcher compatibility, and Single-Pass Instanced VR stereo across all passes.
4. **Quest 3 Comfort & Interaction**:
   * `QuestXRController.cs`: OpenXR controller + `XRHandSubsystem` pinch-rotate, two-hand pinch-scale, proximity grab-reposition, snap-turn comfort defaults, and comfort vignette.
   * `DepthAnimator.cs`: Orbit, Vertigo dolly-zoom, parallax breathing, and Unity Timeline (`PlayableDirector`) support—automatically moving the `MeshStage` instead of the HMD camera when `XRSettings.isDeviceActive` is true.
   * `ClusterHudOverlay.cs`: Zero-GC-allocation World-Space TextMeshPro HUD (`StringBuilder` + `SetText`) displaying live `cyberpowerpc` + `microdesktop` telemetry and ternary compression stats.
