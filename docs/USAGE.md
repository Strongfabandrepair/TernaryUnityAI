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
  * **`cyberpowerpc` (Primary)**: RTX 5070 VRAM usage + live free headroom indicator, GPU utilization & temperature, CPU/RAM meters.
  * **LAN / Tailscale RPC Link**: Active circuit-breaker badge (`HEALTHY` / `OPEN` / `HALF_OPEN`), measured RTT (ms), active endpoint, and a **Probe Nodes** button (`POST /api/v1/nodes/probe`).
  * **`microdesktop` (Beelink SER9 Edge NPU)**: Active ONNX Execution Provider + NPU profile (`Dml · fp16_dml` / `VitisAI` / `CPU`), synced offloaded job count & latency badge, CPU %, and 16 GB RAM meter.
* **Input Scene & One-Click Built-In Samples**:
  * Drag-and-drop any local `PNG`, `JPG`, or `WebP` image—or click one of the three bundled 1024×768 showcase scenes (`studio_sculpture`, `cyber_archway`, `mountain_vista`) to reconstruct immediately with zero prep.
* **Plain-English UX, Quick Presets & Settings Guide**:
  * **Quick Use-Case Presets**: One-click cards automatically configure Quality, Depth Relief, Edge Separation, and Foreground Cutout for your photo type:
    * **Natural Portrait**: `high` (512-grid), `depth_scale=1.0`, `discontinuity_threshold=0.08`, full seamless 2-layer scene using pure `float32` Depth Pro head + guided BiRefNet fusion + semantic `Ternary Mask == 0` face continuity protection (zero interior tears).
    * **Room / Landscape**: `balanced` (384-grid), `depth_scale=1.25`, `discontinuity_threshold=0.14`, smooth walls and deep perspective.
    * **Isolated 3D Prop**: `balanced` (384-grid), `depth_scale=1.05`, `discontinuity_threshold=0.06`, `isolate_foreground=true` for standalone VR/Unity cutouts.
    * **Quick Draft**: `fast` (256-grid), `depth_scale=1.0`, `discontinuity_threshold=0.10` for rapid framing previews.
  * **Per-Setting `?` Info Popovers & Live Zone Pills**: Click any `?` badge next to a control, viewport tab, or export format for plain-English explanations and real-world guidance; sliders display live zone badges (e.g., `Natural 1.00`, `Balanced 0.080`).
  * **Searchable Settings & Workflow Guide Drawer**: Click **Settings Guide** in the top header (or **Guide** above the controls) to search every setting, hardware routing mode, and export format (e.g., `"Quest 3"`, `"holes"`, `"portrait"`) and apply presets directly from the drawer.
* **Reconstruction Controls**:
  * **Quality Tier**: `Fast` (`256`-grid) | `Balanced` (`384`-grid) | `High` (`512`-grid)
  * **Distributed Routing Policy**: `auto` | `prefer_edge` | `local_gpu` | `local_cpu`
  * **Depth Relief Scale** (`0.3`–`3.5`, default `1.00`): Calibrated Z-axis relief in inverse-depth (`1/Z`) camera space (`1.00` produces natural proportions for portraits and rooms).
  * **Edge Separation / Discontinuity Culling Threshold** (`0.01`–`0.25`, default `0.08`): Sensitivity of the `{-1, 0, +1}` balanced-ternary cliff classifier. Lower values slice silhouettes more aggressively; higher values keep surfaces fused.
  * **Foreground Isolation**: Enables `RMBG-1.4` / `BiRefNet` / saliency alpha matting to remove the background completely (executes in parallel on `microdesktop` under `auto` + `high`/`balanced`).
  * **Low-VRAM Fast Portrait**: Optional toggle (`fast_portrait=true`) routing `portrait` / `ultra` jobs directly to `Depth-Anything-V2-Large` (+ parallel `microdesktop` BiRefNet) instead of streamed Apple Depth Pro when running other GPU-intensive apps concurrently; also engages automatically if free RTX VRAM drops below `2,600 MB`.
  * **Ternary 5-Trit/Byte Codec** & **Ternary SECDED ECC**: Computes live BitNet b1.58-style quantized depth transport compression ratio, PSNR (dB), and optional GF(3) error correction.
* **5 Interactive Inspection Tabs & One-Click Exports**:
  1. **3D Mesh Viewport**: Interactive Three.js PBR `.glb` viewer framed on the exact optical axis (`camera_z` / `fov_deg`) with neutral **Studio** lighting (`NeutralToneMapping`) by default—cycle `Studio → Ternary Neon → Daylight`, Left-drag Orbit, Right-drag Pan, Scroll Zoom, Auto-Rotate, Wireframe overlay, Camera Reset, and live vertex/face/culled counts.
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
  --depth-scale 1.0 `
  --discontinuity-threshold 0.08 `
  --isolate-foreground `
  --ecc
```
Flags:
* `--quality {fast,balanced,high}` (default `balanced`; maps to `256` / `384` / `512` mesh grids)
* `--routing {auto,prefer_edge,local_gpu,local_cpu}` (default `auto`)
* `--depth-scale <float>` (CLI flag default `1.5`; use `1.0` to match the calibrated REST API & Web Studio default)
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
| `depth-v2-base-onnx-xdna2-a16w8` | Local quantized (`ternary-ai quantize-npu --model depth-v2-base-onnx-fp32`) | ONNX QDQ | ~99 MB | CC-BY-NC-4.0 | XDNA 2 `A16W8` Base cache |
| `depth-v2-base-onnx-int8` | Local quantized (`ternary-ai quantize-npu --model depth-v2-base-onnx-fp32 --profile xdna2_int8_a8w8`) | ONNX QDQ | ~99 MB | CC-BY-NC-4.0 | XDNA 2 `A8W8` Base cache |
| `depth-v2-small-hf` | `depth-anything/Depth-Anything-V2-Small-hf` | PyTorch | ~99 MB | Apache-2.0 | `fast` tier on GPU/CPU |
| `depth-v2-base-hf` | `depth-anything/Depth-Anything-V2-Base-hf` | PyTorch | ~390 MB | CC-BY-NC-4.0 | `balanced` tier on RTX 5070 |
| `depth-v2-large-hf` | `depth-anything/Depth-Anything-V2-Large-hf` | PyTorch | ~1.34 GB | CC-BY-NC-4.0 | `high` studio tier on RTX 5070 (BF16/FP16) |
| `birefnet-onnx` | `onnx-community/BiRefNet-ONNX` (`model_fp16.onnx`) | ONNX | ~490 MB | MIT | Neural foreground segmentation |
| `rmbg-1.4-hf` | `briaai/RMBG-1.4` | PyTorch | ~176 MB | `bria-rmbg-1.4` (non-commercial) | Optional RTX CUDA subject matting for razor-sharp Two-Layer LDM silhouettes (graceful fallback if absent) |

> **Optional Local Big-LaMa Background Inpainter**: If a TorchScript Big-LaMa checkpoint is cached at `models/big-lama/big-lama.pt` on a CUDA workstation, `MeshBuilder` automatically uses it (~100 ms on RTX 5070) to photorealistically inpaint occluded background geometry behind foreground subjects. On CPU-only machines or fresh installs without `big-lama.pt`, it falls back automatically to depth-layer-separated OpenCV inpainting with zero downloads required.

### `benchmark` — Balanced Ternary Core Benchmark
```powershell
ternary-ai benchmark
```
Executes `TernaryALU` throughput, `TernaryECCMemory` SECDED single-trit correction & double-trit detection verification, `TernaryVM` `fibonacci(20)` (`6765` in 169 cycles), and 5-trit/byte depth codec compression/PSNR measurement.

### Closed-Loop Benchmark & Continuity Scoring Harness (`scripts/bench_loop.py`, `scripts/mesh_metrics.py`)
Evaluate mesh continuity (`largest_component_ratio`, `edge_stretch_ratio`, `depth_jump_spikes`, `bg_pullthrough_ratio`, `hole_and_clip_rate`), depth/normal/ternary codec fidelity, peak NVML VRAM headroom, routing policy determinism, export reliability, and Studio UI checks end-to-end against a running server (`http://127.0.0.1:8080`):
```powershell
# Fast inner-loop proxy pass (sample + 1024px portrait proxy)
.\.venv\Scripts\python.exe scripts/bench_loop.py --iter 3 --fast-proxy --out reports/proxy_003.json

# Full high-tier verification across all sample scenes + portrait fixture
.\.venv\Scripts\python.exe scripts/bench_loop.py --iter 3 --tier high --mode portrait --scenes all --out reports/iter_003.json

# Compare score deltas between iterations
.\.venv\Scripts\python.exe scripts/mesh_metrics.py --baseline reports/iter_002.json --candidate reports/iter_003.json

# Run headless portrait mesh quality diagnostics & CUDA 4-view renders
.\.venv\Scripts\python.exe tools/diagnose_portrait_mesh.py --out-json artifacts/final_diagnostics.json --render-dir artifacts/final_renders --modes portrait_high,portrait_isolated,natural_portrait_preset,sample_sculpture

# Run automated Phase 3 portrait continuity & hybrid codec gates
.\.venv\Scripts\python.exe -m pytest tests/test_portrait_mesh_quality.py -v -s
```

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
| First `High` portrait job takes ~15–38 s | One-time `DepthPro-hf` disk weight load + CUDA kernel JIT | Keep `ternary-ai serve` running as a warm daemon; subsequent warm `High` portrait jobs run in ~6.5–11.5 s (~4.1–6.6 s isolated). |
