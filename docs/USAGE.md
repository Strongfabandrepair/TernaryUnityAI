# Usage Guide — TernaryUnityAI v2.0

This guide covers day-to-day workflows across the **Web Studio Dashboard**, the **`ternary-ai` CLI**, **distributed routing policies**, **Unity / Meta Quest 3 scene wiring**, and **troubleshooting**.

---

## 1. Web Studio Dashboard (`/`)

Start the orchestrator on `cyberpowerpc`:

```powershell
.\.venv\Scripts\python.exe -m ternary_ai serve --host 0.0.0.0 --port 8080
```

Then open **`http://localhost:8080`** (or `http://cyberpowerpc:8080` from any machine on your LAN/Tailscale network).

### Dashboard Capabilities

* **Live Cluster Topology Bar**: Displays real-time hardware telemetry over `/ws/telemetry` (2-second push):
  * **`cyberpowerpc` (Primary)**: RTX 5070 VRAM usage, GPU utilization & temperature, CPU/RAM meters.
  * **LAN / Tailscale RPC Link**: Active circuit-breaker badge (`HEALTHY` / `OPEN` / `HALF_OPEN`), measured RTT (ms), active endpoint, and a **Probe Nodes** button (`POST /api/v1/nodes/probe`).
  * **`microdesktop` (Edge NPU)**: Active ONNX Execution Provider (`VitisAI` / `DirectML` / `CPU`), CPU %, and 16 GB RAM meter.
* **Input Scene & One-Click Built-In Samples**:
  * Drag-and-drop any local `PNG`, `JPG`, or `WebP` image—or click one of the three bundled 1024×768 showcase scenes (`studio_sculpture`, `cyber_archway`, `mountain_vista`) to reconstruct immediately with zero prep.
* **Reconstruction Controls**:
  * **Quality Tier**: `Fast` | `Balanced` | `High`
  * **Distributed Routing Policy**: `auto` | `prefer_edge` | `local_gpu` | `local_cpu`
  * **Depth Relief Scale** (`0.3`–`3.5`, default `1.50`): Scales Z-axis relief in camera space.
  * **Discontinuity Culling Threshold** (`0.01`–`0.25`, default `0.08`): Sensitivity of the `{-1, 0, +1}` balanced-ternary cliff culler. Lower values cut more aggressively around silhouettes; higher values keep more triangles fused.
  * **Foreground Isolation**: Enables BiRefNet / saliency alpha matting (executes in parallel on `microdesktop` under `auto` + `high`/`balanced`).
  * **Ternary 5-Trit/Byte Codec** & **Ternary SECDED ECC**: Computes live BitNet b1.58-style quantized depth transport compression ratio, PSNR (dB), and optional GF(3) error correction.
* **5 Interactive Inspection Tabs & One-Click Exports**:
  1. **3D Mesh Viewport**: Interactive Three.js PBR `.glb` viewer (Left-drag Orbit, Right-drag Pan, Scroll Zoom, Auto-Rotate, Wireframe overlay, Studio Lighting cycle, Camera Reset, live vertex/face/culled counts).
  2. **Depth Map**: Side-by-side Source Albedo RGB vs. Inferno depth colormap.
  3. **PBR Normal Map**: Analytical tangent-space normal map preview.
  4. **Ternary Mask (`-1 / 0 / +1`)**: Color-coded discontinuity map—Coral (`-1` background drop), Dark Slate (`0` smooth surface), Cyan (`+1` foreground silhouette ridge).
  5. **Pipeline & Ternary Stats**: Per-stage latency breakdown (which node ran which stage, failover indicators), 5-trit/byte codec telemetry, and a one-click **Run Live Benchmark** panel for `TernaryALU`, `TernaryVM`, `TernaryECCMemory`, and the 5-trit codec.
  * **Export Bar**: One-click downloads for **`.glb`**, **`.obj`**, and **`.ply`**.

---

## 2. CLI Reference (`ternary-ai` / `python -m ternary_ai`)

After editable install, invoke either `.\.venv\Scripts\ternary-ai.exe <command>` or `.\.venv\Scripts\python.exe -m ternary_ai <command>`. Every command accepts the global `--config <path>` flag before the subcommand.

### `serve` — Start Primary Orchestrator & Web Studio
```powershell
ternary-ai serve --host 0.0.0.0 --port 8080
```
Flags:
* `--host <addr>` / `--port <int>` — Bind host/port (defaults from config: `0.0.0.0:8080`).
* `--edge-host-lan <ip-or-host>` — Optional LAN endpoint for `microdesktop` (tried first).
* `--edge-host-tailscale <host>` — Tailscale MagicDNS host (default `microdesktop`).
* `--edge-port <int>` — Edge worker port (default `8091`).
* `--enable-zmq` — Also start the legacy ZeroMQ REP bridge on TCP port `5555`.
* `--log-level <level>` — Uvicorn log level (`info`, `debug`, `warning`).

### `edge` — Start Lightweight Edge Worker (on `microdesktop`)
```powershell
ternary-ai edge --host 0.0.0.0 --port 8091
```
Flags:
* `--host <addr>` (default `0.0.0.0`), `--port <int>` (default `8091`)
* `--models-dir <path>` — Custom model cache directory (defaults to `TERNARY_MODELS_DIR` or `models/`).
* `--api-key <secret>` — Optional shared secret (defaults to `TERNARY_EDGE_API_KEY`).
* `--log-level <level>`

### `reconstruct` — Reconstruct a Single Image from the CLI
```powershell
ternary-ai reconstruct examples/sample_scenes/studio_sculpture.png `
  --quality balanced `
  --routing auto `
  --depth-scale 1.5 `
  --discontinuity-threshold 0.08 `
  --isolate-foreground `
  --ecc
```
Flags:
* `--quality {fast,balanced,high}` (default `balanced`)
* `--routing {auto,prefer_edge,local_gpu,local_cpu}` (default `auto`)
* `--depth-scale <float>` (default `1.5`)
* `--discontinuity-threshold <float>` (default `0.08`)
* `--isolate-foreground` — Enable foreground alpha matting.
* `--no-ternary` — Disable balanced-ternary 5-trit codec metrics.
* `--ecc` — Enable GF(3) SECDED error correction on ternary depth packets.
* `--output-dir <path>` — Override output root (default `outputs/`).
* `--json` — Print the full `ReconstructResponse` JSON payload.

### `batch` — Distributed Work-Stealing Directory Processing
```powershell
ternary-ai batch examples/sample_scenes --quality fast --routing auto
```
Flags:
* `--quality {fast,balanced,high}` (default `fast`)
* `--routing {auto,prefer_edge,local_gpu,local_cpu}` (default `auto`)
* `--isolate-foreground`, `--no-ternary`, `--output-dir <path>`, `--json`

> On Windows, `batch` automatically deduplicates case-insensitive file extensions (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) and fans out work concurrently across `cyberpowerpc` GPU and `microdesktop` NPU/iGPU when healthy.

### `doctor` — Hardware, CUDA `sm_120`, Edge & Model Diagnostics
```powershell
ternary-ai doctor          # Human-readable diagnostic report
ternary-ai doctor --json   # Machine-readable JSON output
```
Verifies Python version, PyTorch CUDA availability, executes a live `512×512` CUDA matrix multiply on the RTX 5070 to validate `sm_120` kernels, reports VRAM/RAM/CPU/ONNX providers, actively probes `microdesktop` with `trust_env=False`, and lists cached models.

### `download-models` — Pre-Fetch & Verify Models from Hugging Face
```powershell
# Download the default fast ONNX model
ternary-ai download-models

# Download specific models (repeatable --model flag)
ternary-ai download-models --model depth-v2-small-onnx --model depth-v2-base-hf --model birefnet-onnx

# Download every registered model
ternary-ai download-models --all
```
Registered model keys (`ternary_ai/ai/models.py`):

| Model Key | Hugging Face Repo | Kind | Approx. Size | License | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `depth-v2-small-onnx` | `onnx-community/depth-anything-v2-small` (`model_fp16.onnx`) | ONNX | ~50 MB | Apache-2.0 | Edge worker (`microdesktop`) & fast previews |
| `depth-v2-small-onnx-fp32` | `onnx-community/depth-anything-v2-small` (`model.onnx`) | ONNX | ~99 MB | Apache-2.0 | Universal CPU/ONNX fallback |
| `depth-v2-small-onnx-int8` | `onnx-community/depth-anything-v2-small` (`model_quantized.onnx`) | ONNX | ~27 MB | Apache-2.0 | Low-RAM edge / XDNA 2 NPU |
| `depth-v2-small-hf` | `depth-anything/Depth-Anything-V2-Small-hf` | PyTorch | ~99 MB | Apache-2.0 | `fast` tier on GPU/CPU |
| `depth-v2-base-hf` | `depth-anything/Depth-Anything-V2-Base-hf` | PyTorch | ~390 MB | CC-BY-NC-4.0 | `balanced` tier on RTX 5070 |
| `depth-v2-large-hf` | `depth-anything/Depth-Anything-V2-Large-hf` | PyTorch | ~1.34 GB | CC-BY-NC-4.0 | `high` studio tier on RTX 5070 (BF16/FP16) |
| `birefnet-onnx` | `onnx-community/BiRefNet-ONNX` (`model_fp16.onnx`) | ONNX | ~490 MB | MIT | Neural foreground segmentation |

### `benchmark` — Balanced Ternary Core Benchmark
```powershell
ternary-ai benchmark
```
Executes `TernaryALU` throughput, `TernaryECCMemory` SECDED single-trit correction & double-trit detection verification, `TernaryVM` `fibonacci(20)` (`6765` in 169 cycles), and 5-trit/byte depth codec compression/PSNR measurement.

---

## 3. Choosing Routing Policies & Quality Tiers

| Scenario | Recommended Settings | Why |
| :--- | :--- | :--- |
| **Interactive previews & rapid iteration** | `--quality fast --routing auto` | Offloads to `microdesktop` NPU/DirectML with 5-trit/byte compressed depth return, keeping RTX 5070 free. |
| **Everyday 3D asset creation** | `--quality balanced --routing auto` | Uses Depth Anything V2 Base on RTX 5070 (~10–25 ms GPU inference) with crisp normal/AO/roughness maps. |
| **Hero assets & isolated subjects** | `--quality high --routing auto --isolate-foreground` | Runs Depth Anything V2 Large on RTX 5070 **in parallel** with foreground segmentation on `microdesktop`. |
| **Bulk folder / dataset conversion** | `batch --quality fast --routing auto` | Work-stealing fanout saturates both `cyberpowerpc` and `microdesktop` simultaneously. |
| **Offline / laptop / single-PC work** | `--routing local_gpu` (or `local_cpu`) | Bypasses remote edge entirely; zero network dependency. |

---

## 4. Unity & Meta Quest 3 Component Wiring

All C# scripts live in `UnityProject/Assets/Scripts/` under `namespace TernaryUnityAI`.

### Recommended Scene Hierarchy

```text
SceneRoot
├── XR Origin (OpenXR Camera Rig + Left/Right Hand & Controller Interactors)
├── TernaryClusterManager
│   └── TernaryApiClient          # ServerBaseUrl = "http://cyberpowerpc:8080"
├── MeshStage (pos: 0, 1.4, 1.5)
│   ├── DistributedMeshLoader     # Assign HolographicURP & ToonURP materials
│   ├── DepthAnimator             # Orbit / Vertigo / Breathing / Timeline
│   └── QuestXRController         # Pinch-rotate, 2-hand scale, grab, snap-turn
└── ClusterHudCanvas (World-Space, 1.2 m distance, scale 0.001)
    └── ClusterHudOverlay         # Link to TernaryApiClient & TMP_Text fields
```

### Runtime Shader Switching & Quest 3 Controls
* **Shader Modes (`DistributedMeshLoader`)**: Switch live between **PBR** (embedded glTF 2.0 metallic-roughness), **Holographic** (`TernaryUnityAI/HolographicURP`), and **Toon** (`TernaryUnityAI/ToonURP`) while automatically preserving the reconstructed albedo texture.
* **Quest 3 Controls (`QuestXRController`)**:
  * **One-Hand Pinch / Grip**: Rotate the reconstructed 3D mesh smoothly in place.
  * **Two-Hand Pinch**: Scale the mesh intuitively.
  * **Proximity Grab**: Reposition `MeshStage` anywhere in your room.
  * **Controller Trigger / Secondary Action**: Cycle PBR ↔ Holographic ↔ Toon shaders or trigger a new sample reconstruction on the cluster.
  * **Thumbstick**: Comfort snap-turn with optional vignette driver.

---

## 5. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `CUDA error: no kernel image is available for execution on the device` on RTX 5070 | Installed PyTorch `cu124`/`cu126` instead of `cu128` | Reinstall PyTorch from `--index-url https://download.pytorch.org/whl/cu128` inside `.venv` and run `ternary-ai doctor`. |
| `microdesktop` shows `offline` even though it is running | Firewall blocking TCP `8091`, wrong hostname, or Tailscale disconnected | Run `.\deployment\install_microdesktop.ps1 -EdgePort 8091 -ConfigureFirewall`, verify `ssh microdesktop "Invoke-RestMethod http://127.0.0.1:8091/health"`, and click **Probe Nodes** in the UI. |
| Edge requests return `401 Unauthorized` | `TERNARY_EDGE_API_KEY` mismatch between nodes | Set the same `TERNARY_EDGE_API_KEY` environment variable on both `cyberpowerpc` and `microdesktop` and restart. |
| `onnxruntime` missing `DmlExecutionProvider` on `microdesktop` | Standard `onnxruntime` overwrote `onnxruntime-directml` | Recreate `.venv-edge` and install only `requirements-edge.txt` (`onnxruntime-directml`), never `onnxruntime` alongside it. |
| Mesh has stretched triangles between foreground and background | `discontinuity_threshold` is too high for the scene | Lower `discontinuity_threshold` (e.g., `0.04`–`0.06`) and enable **Foreground Isolation** to tighten cliff culling. |
| Unity Quest 3 cannot reach `http://cyberpowerpc:8080` | Quest is on a different subnet or Android blocks cleartext HTTP | Connect Quest 3 to the same LAN/Tailscale network, open TCP `8080` on `cyberpowerpc` Windows Firewall (Private profile), and allow cleartext HTTP in Unity Player Settings (or use HTTPS). |
