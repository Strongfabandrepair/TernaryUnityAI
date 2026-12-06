# Edge Worker Setup Guide — `microdesktop` (Beelink SER9)

This guide configures the lightweight **TernaryUnityAI v2 Edge Worker** on a Beelink SER9 (AMD Ryzen AI 9 HX 370 with XDNA 2 NPU + Radeon 890M iGPU) running Windows 11, connected to the primary workstation (`cyberpowerpc`) over LAN and Tailscale.

---

## Key Operational Constraints

1. **Port `8091` (not `8000`)**: Port `8000` is commonly occupied on `microdesktop` by existing system/manager services. The edge worker defaults to **`8091`**.
2. **Lightweight Memory Footprint (~1–2 GB)**: Only ONNX Runtime + FastAPI + `depth-v2-small-onnx` (~27–99 MB) + foreground segmentation are loaded on the edge node. Heavy PyTorch models and 3D mesh construction stay on `cyberpowerpc`.
3. **Proxy Bypass (`trust_env=False`)**: Node-to-node RPC calls from `cyberpowerpc` explicitly bypass `HTTP_PROXY`/`HTTPS_PROXY` via `httpx.AsyncClient(trust_env=False)` so local outbound proxies never intercept LAN or Tailscale traffic.
4. **Never Mix ONNX Runtime Packages**: Do not install `onnxruntime`, `onnxruntime-gpu`, and `onnxruntime-directml` inside the same virtual environment — they share the `onnxruntime` namespace.

---

## Option A: One-Command Deploy from `cyberpowerpc` over SSH

Ensure passwordless SSH is configured in `~/.ssh/config` for host alias `microdesktop`, then run from the repository root on `cyberpowerpc`:

```powershell
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -StartBackground
```

If you want shared-secret authentication between nodes, set `TERNARY_EDGE_API_KEY` in both environments (never commit the secret to git):

```powershell
$env:TERNARY_EDGE_API_KEY = "replace-with-strong-random-token"
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -StartBackground
```

---

## Option B: Direct Local Setup on `microdesktop`

1. Clone or copy the repository to `C:\TernaryUnityAI-Edge`.
2. Run the edge installer:

```powershell
.\deployment\install_microdesktop.ps1 -EdgePort 8091 -ConfigureFirewall -DownloadEdgeModel
```

3. Start the edge worker:

```powershell
.\.venv-edge\Scripts\python.exe -m ternary_ai edge --host 0.0.0.0 --port 8091
```

---

## Execution Provider Selection Order

The edge worker automatically picks the best available ONNX Runtime execution provider at runtime:

1. **`VitisAIExecutionProvider`** — AMD Ryzen AI XDNA 2 NPU (requires AMD Ryzen AI Software stack; run installer with `-UseExistingVitisAI`).
2. **`DmlExecutionProvider`** — AMD Radeon 890M iGPU via DirectML (default zero-friction install via `onnxruntime-directml`).
3. **`CPUExecutionProvider`** — Universal fallback if GPU/NPU providers are unavailable.

---

## Native AMD Ryzen AI 1.6.1 XDNA 2 Runtime (`.venv-xdna2` on `microdesktop`)

When **AMD Ryzen AI Software 1.6.1+** (`C:\Program Files\RyzenAI\1.6.1`, Strix Point XDNA 2 NPU) is installed on `microdesktop`, `install_edge_nssm_service.ps1` automatically prefers an isolated Python 3.12 `.venv-xdna2` environment containing **both** `VitisAIExecutionProvider` and `DmlExecutionProvider` (`onnxruntime-vitisai==1.23.2`, `voe==1.6.1`, `numpy==1.26.4`):

1. **Required VitisAI DLL Copy**: `uv pip install` does not execute AMD's `installer.py`, so `install_edge_nssm_service.ps1` automatically copies `aiecompiler_client.dll`, `dyn_dispatch_core.dll`, `onnxruntime_vitisai_ep.dll`, and `onnxruntime_vitis_ai_custom_ops.dll` from `C:\Program Files\RyzenAI\1.6.1\onnxruntime\bin\` into `.venv-xdna2\Lib\site-packages\onnxruntime\capi\`.
2. **Isolate User Site-Packages (`PYTHONNOUSERSITE=1`)**: Always run with `PYTHONNOUSERSITE=1` (or `python -s`) so user-installed NumPy 2.x wheels under `%APPDATA%` never shadow `.venv-xdna2`'s NumPy 1.26.4 ABI required by `onnxruntime_vitisai`.
3. **Safe `PATH` Ordering**: **Never prepend** `C:\Program Files\RyzenAI\1.6.1\deployment` to `PATH` (its bundled `D3D12Core.dll`/`DirectML.dll` shadow `System32` and crash `DmlExecutionProvider`). `install_edge_nssm_service.ps1` appends `$RaiDir\xrt;$RaiDir\onnxruntime\bin;<venv>\Library\bin` to the **end** of `PATH`.
4. **Verified XDNA 2 NPU vs. Depth Anything V2 Profile Choice**:
   * AMD's Ryzen AI `quicktest.py` passes inside `.venv-xdna2` with **398 NPU operators** (`Actually running on NPU 1`).
   * For Depth Anything V2 (DINOv2 ViT-S/14 + DPT), empirical benchmarks against Ryzen AI VAIP 1.6.1 (`target="X2"` for QDQ INT8 and `"VAIML"` for BF16/MLIR) achieve `2.83%` AIE op coverage due to DPT `ConvTranspose`/loop subgraph fallback (`~508–1222 ms` CPU fallback vs. **`~64 ms`** warm on Radeon 890M FP16 DirectML).
   * Consequently, the production `TernaryUnityAI-Edge` service runs inside `.venv-xdna2` with `-NpuProfile fp16_dml` (`xdna2_ready: true`, `vitisai_available: true`, **64 ms DirectML throughput**), while quantized `xdna2_int8_a16w8` / `xdna2_int8_a8w8` models remain cached on disk for opt-in testing or future VAIP 1.7+ upgrades.

---

## Auto-Start on Boot (NSSM Windows Service — Recommended)

To run the edge worker as an automatic, self-healing Windows service on `microdesktop` (starts on boot before login, auto-restarts on failure, 10 MB online log rotation, auto-wired `.venv-xdna2` environment when present):

### From `cyberpowerpc` over SSH:
```powershell
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -SkipInstall -InstallService
```

### Directly on `microdesktop` (Administrator PowerShell):
```powershell
.\deployment\install_edge_nssm_service.ps1 -EdgeDir "C:\TernaryUnityAI-Edge" -EdgePort 8091 -NpuProfile fp16_dml
```

Manage the installed `TernaryUnityAI-Edge` service anytime with:
```powershell
Get-Service TernaryUnityAI-Edge
nssm status TernaryUnityAI-Edge
nssm restart TernaryUnityAI-Edge
```

### Alternative: User-Login Scheduled Task
If you prefer a non-service user-session task instead of NSSM:

```powershell
$Action = New-ScheduledTaskAction `
    -Execute "C:\TernaryUnityAI-Edge\.venv-edge\Scripts\python.exe" `
    -Argument "-m ternary_ai edge --host 0.0.0.0 --port 8091 --npu-profile auto" `
    -WorkingDirectory "C:\TernaryUnityAI-Edge"

$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName "TernaryUnityAI-EdgeWorker" `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "TernaryUnityAI v2.1 Lightweight ONNX Edge Worker (port 8091)"
```

---

## Dual-Endpoint Cluster Configuration on `cyberpowerpc`

In `config/cluster.yaml` (copied from `config/cluster.example.yaml`) or via environment variables:

```yaml
edge_host_lan: null          # Optional direct LAN IP/hostname tried first
edge_host_tailscale: microdesktop
edge_port: 8091
routing_policy: auto
heartbeat_interval_s: 5.0
edge_timeout_s: 2.0
```

`cyberpowerpc` probes `edge_host_lan` first (if set) and falls back to `edge_host_tailscale`. If `microdesktop` is offline or unreachable for 2 consecutive checks, its circuit breaker opens (`HEALTHY -> OPEN`) and all jobs fail over transparently to `cyberpowerpc` RTX 5070 with zero errors. Every 15 seconds (or on `POST /api/v1/nodes/probe`), the registry enters `HALF_OPEN` and automatically restores edge acceleration as soon as `microdesktop` comes back online.
