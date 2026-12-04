# Installation & Cluster Setup — TernaryUnityAI v2.0

TernaryUnityAI v2.0 runs cleanly in **two modes**:
1. **Single-Machine Mode**: Run everything on one GPU workstation (or CPU laptop)—zero edge node required.
2. **Distributed Cluster Mode**: Pair a primary GPU workstation (e.g., `cyberpowerpc` with NVIDIA RTX 5070) with a lightweight edge NPU/iGPU node (e.g., `microdesktop` Beelink SER9 with AMD Ryzen AI 9 HX 370) over LAN and/or Tailscale.

---

## Prerequisites

| Component | Primary Workstation (`cyberpowerpc`) | Edge NPU Node (`microdesktop`, Optional) | Unity / Quest 3 Client (Optional) |
| :--- | :--- | :--- | :--- |
| **OS** | Windows 11 (64-bit) *(Linux/macOS also supported for CPU/CUDA)* | Windows 11 (64-bit) | Windows 11 / macOS |
| **Python** | **Python 3.12** *(recommended)* | **Python 3.11 or 3.12** | N/A |
| **Package Manager** | [`uv`](https://docs.astral.sh/uv/getting-started/installation/) *(recommended)* or `pip` | `uv` or `pip` | Unity Hub |
| **GPU / NPU Drivers** | NVIDIA Driver **R570+** for RTX 50-series Blackwell (`sm_120`) | AMD Adrenalin / Ryzen AI NPU driver | Meta Quest Link / ADB (for Quest 3) |
| **Networking** | Direct LAN and/or [Tailscale](https://tailscale.com/) | Direct LAN and/or Tailscale | Same LAN or Tailscale tailnet |

> **Important Packaging Rules**
> 1. **RTX 50-Series (Blackwell `sm_120`) requires PyTorch CUDA 12.8 (`cu128`) or newer.** Older `cu124`/`cu126` wheels fail at runtime with `no kernel image is available for execution on the device`.
> 2. **Never mix `onnxruntime`, `onnxruntime-gpu`, and `onnxruntime-directml` in the same virtual environment**—they share the `onnxruntime` module namespace and overwrite each other. Always use separate venvs and requirement files (`requirements-gpu.txt` vs `requirements-edge.txt`).

---

## 1. Primary Workstation Setup (`cyberpowerpc`)

Clone the repository:

```powershell
git clone https://github.com/Strongfabandrepair/TernaryUnityAI.git
cd TernaryUnityAI
```

### Option A: Automated One-Command Installer (Recommended)

Run the PowerShell installer, which creates an isolated Python 3.12 `.venv` via `uv`, installs PyTorch `cu128`, installs `requirements-gpu.txt`, installs `ternary-unity-ai` in editable mode, and runs `ternary-ai doctor`:

```powershell
.\deployment\install_cyberpowerpc.ps1 -DownloadDefaultModels
```

Installer options:
* `-PythonVersion "3.12"` — Target Python version for `uv venv`.
* `-TorchIndexUrl "https://download.pytorch.org/whl/cu128"` — PyTorch wheel index (use `cu128` for RTX 50-series).
* `-DownloadDefaultModels` — Pre-downloads and verifies `depth-v2-small-onnx`.

### Option B: Manual Setup with `uv`

```powershell
# 1. Create isolated Python 3.12 virtual environment
uv venv --python 3.12 .venv

# 2. Install PyTorch with CUDA 12.8 FIRST (required for RTX 5070 sm_120)
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. Install GPU orchestrator dependencies
uv pip install --python .\.venv\Scripts\python.exe -r requirements-gpu.txt

# 4. Install TernaryUnityAI package in editable mode
uv pip install --python .\.venv\Scripts\python.exe -e . --no-deps

# 5. Download default models (optional — models also lazy-download on first use)
.\.venv\Scripts\python.exe -m ternary_ai download-models --model depth-v2-small-onnx --model depth-v2-small-hf

# 6. Verify GPU CUDA kernels, telemetry, and environment
.\.venv\Scripts\python.exe -m ternary_ai doctor
```

---

## 2. Single-Machine Mode (No Edge Node)

TernaryUnityAI v2 works **100% standalone** without an edge machine. Simply start the orchestrator & Web Studio:

```powershell
.\.venv\Scripts\python.exe -m ternary_ai serve --host 0.0.0.0 --port 8080
```

Open **`http://localhost:8080`** in your browser. If no edge worker is running, the circuit breaker cleanly marks the edge node offline and executes all reconstructions locally on your GPU (or CPU if no CUDA GPU is available) with zero errors.

To disable edge probing altogether in single-machine deployments, set `routing_policy: "local_gpu"` (or `"local_cpu"`) in `config/cluster.yaml` or via environment variable:

```powershell
$env:TERNARY_ROUTING_POLICY = "local_gpu"
.\.venv\Scripts\python.exe -m ternary_ai serve --port 8080
```

---

## 3. Edge NPU / iGPU Worker Setup (`microdesktop` — Beelink SER9)

Adding an AMD Ryzen AI 9 HX 370 (XDNA 2 NPU + Radeon 890M iGPU) edge worker accelerates fast previews, parallel high-quality foreground matting, and work-stealing batch throughput while using only **~1–2 GB RAM**.

> **Why Port `8091`?** Port `8000` is frequently occupied on Windows edge mini-PCs by local management services. The edge worker defaults to **TCP port `8091`** to avoid conflicts.

### Option A: One-Command Remote Deploy over SSH (from `cyberpowerpc`)

If passwordless SSH key auth is configured in `~/.ssh/config` for host alias `microdesktop`:

```powershell
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -StartBackground
```

What `deploy_edge_ssh.ps1` does:
1. Verifies passwordless SSH connectivity (`ssh -o BatchMode=yes`).
2. Bundles only lightweight runtime files (`pyproject.toml`, `requirements-edge.txt`, `ternary_ai/`, `deployment/install_microdesktop.ps1`)—excluding `.venv`, `.git`, `models`, and `outputs`.
3. Uploads and extracts to `C:\TernaryUnityAI-Edge` on `microdesktop`.
4. Runs `install_microdesktop.ps1 -EdgePort 8091 -DownloadEdgeModel`.
5. Launches the edge worker in the background and verifies `http://127.0.0.1:8091/health`.

To enable shared-secret authentication between nodes (never commit keys to git):

```powershell
$env:TERNARY_EDGE_API_KEY = "replace-with-strong-random-token"
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -StartBackground
```

### Option B: Direct Local Install on `microdesktop`

Run directly on the Beelink SER9:

```powershell
git clone https://github.com/Strongfabandrepair/TernaryUnityAI.git C:\TernaryUnityAI-Edge
cd C:\TernaryUnityAI-Edge

# DirectML iGPU (zero-friction default, uses Radeon 890M via onnxruntime-directml)
.\deployment\install_microdesktop.ps1 -EdgePort 8091 -ConfigureFirewall -DownloadEdgeModel

# OR preserve an existing AMD Ryzen AI VitisAI (XDNA 2 NPU) runtime:
.\deployment\install_microdesktop.ps1 -EdgePort 8091 -UseExistingVitisAI -ConfigureFirewall -DownloadEdgeModel

# Launch the edge worker
.\.venv-edge\Scripts\python.exe -m ternary_ai edge --host 0.0.0.0 --port 8091
```

#### ONNX Execution Provider Cascade on `microdesktop`

At startup, `ONNXDepthEstimator` automatically selects the highest-priority available provider:
1. **`VitisAIExecutionProvider`** — AMD Ryzen AI XDNA 2 NPU (caches compiled graphs on disk under `models/.vitisai_cache`).
2. **`DmlExecutionProvider`** — AMD Radeon 890M iGPU via DirectML (`onnxruntime-directml`).
3. **`CUDAExecutionProvider`** — NVIDIA CUDA ONNX (if running on an NVIDIA edge host).
4. **`CPUExecutionProvider`** — Universal fallback.

For Windows Scheduled Task auto-start at login, see [`deployment/edge_service_setup.md`](../deployment/edge_service_setup.md).

---

## 4. Cluster Configuration (`config/cluster.yaml` & `TERNARY_*` Env Vars)

Copy the example config (note: `config/cluster.yaml` is gitignored so your local hostnames/keys stay private):

```powershell
Copy-Item config\cluster.example.yaml config\cluster.yaml
```

Configuration precedence (highest → lowest):
1. Environment variables prefixed with `TERNARY_` (e.g., `TERNARY_EDGE_HOST_TAILSCALE`, `TERNARY_EDGE_API_KEY`, `TERNARY_ROUTING_POLICY`)
2. Explicit `--config <path>` or auto-discovered `config/cluster.yaml`
3. Built-in defaults in [`ternary_ai/config.py`](../ternary_ai/config.py)

Key settings:

```yaml
host: "0.0.0.0"
port: 8080

# Dual-endpoint discovery: optional LAN host/IP tried first, then Tailscale MagicDNS
edge_host_lan: null                 # e.g., "192.168.x.x" (optional, keep out of git)
edge_host_tailscale: "microdesktop" # Tailscale MagicDNS hostname
edge_port: 8091
edge_api_key: null                  # Prefer setting $env:TERNARY_EDGE_API_KEY

routing_policy: "auto"              # auto | prefer_edge | local_gpu | local_cpu
default_quality: "balanced"         # fast | balanced | high
models_dir: "models"
outputs_dir: "outputs"

enable_zmq: false                   # Optional legacy ZeroMQ bridge (port 5555)
zmq_port: 5555

edge_timeout_s: 2.0
heartbeat_interval_s: 5.0
```

Verify the full cluster link from `cyberpowerpc`:

```powershell
.\.venv\Scripts\python.exe -m ternary_ai doctor
```

---

## 5. Unity & Meta Quest 3 Setup

The Unity project lives in [`UnityProject/`](../UnityProject/) and targets **Unity `2022.3.50f1` (2022.3 LTS)** or **Unity 6 (`6000.0+`)**.

### Step 1 — Open the Project
1. Open **Unity Hub** → **Add** → **Add project from disk** → select `TernaryUnityAI/UnityProject`.
2. Open with Unity 2022.3 LTS or Unity 6. `UnityProject/Packages/manifest.json` automatically resolves official Unity Registry packages:
   * `com.unity.render-pipelines.universal` (URP)
   * `com.unity.xr.management`, `com.unity.xr.openxr`, `com.unity.xr.hands`
   * `com.unity.cloud.gltfast` (runtime async `.glb` loader)
   * `com.unity.inputsystem`, `com.unity.textmeshpro`, `com.unity.timeline`, `com.unity.nuget.newtonsoft-json`

### Step 2 — Configure App Icons
In **Edit → Project Settings → Player → Icon**:
* **Default Icon**: `Assets/Icons/TernaryUnityAI_Icon_512.png`
* **Adaptive / Secondary Icon Layer**: `Assets/Icons/TernaryUnityAI_Icon_256.png`

### Step 3 — Configure URP & OpenXR for Meta Quest 3
1. **Graphics (URP)**:
   * Assign a URP Pipeline Asset in **Project Settings → Graphics** and **Quality**.
   * Enable **SRP Batcher**, **MSAA 4x**, and **Linear** color space; disable HDR for Quest 3 frame-rate headroom.
   * Enable **Depth Texture** on the URP Asset for soft geometry depth-fade on `HolographicURP.shader` (degrades gracefully if disabled).
2. **XR Plug-in Management**:
   * Enable **OpenXR** on both **PC, Mac & Linux Standalone** and **Android** tabs.
   * Under **OpenXR → Features**, enable:
     * **Meta Quest Support**
     * **Hand Tracking Subsystem**
     * **Meta Hand Tracking Aim**
     * **Oculus Touch Controller Profile**
   * Set **Stereo Rendering Mode** to **Single Pass Instanced / Multiview**.
3. **Player Settings (Android / Quest 3)**:
   * Graphics API: **Vulkan** (primary)
   * Color Space: **Linear**
   * Scripting Backend: **IL2CPP**, Target Architecture: **ARM64**
   * Active Input Handling: **Input System Package (New)** (or **Both**)
   * Allow HTTP downloads over LAN/Tailscale if not using TLS: set **Allow downloads over HTTP** to *Always allowed* (development/LAN) or front `cyberpowerpc` with HTTPS/Tailscale Serve.

### Step 4 — Connect to Your Workstation
Point `TernaryApiClient.ServerBaseUrl` in the Inspector to your `cyberpowerpc` LAN or Tailscale URL (e.g., `http://cyberpowerpc:8080`), then press **Play** or build & deploy to Quest 3. See [`docs/USAGE.md`](USAGE.md#5-unity--meta-quest-3-component-wiring) for complete scene wiring.
