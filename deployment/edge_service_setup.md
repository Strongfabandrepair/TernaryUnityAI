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

## Auto-Start on Boot (NSSM Windows Service — Recommended)

To run the edge worker as an automatic, self-healing Windows service on `microdesktop` (starts on boot before login, auto-restarts on failure, 10 MB online log rotation):

### From `cyberpowerpc` over SSH:
```powershell
.\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091 -SkipInstall -InstallService
```

### Directly on `microdesktop` (Administrator PowerShell):
```powershell
.\deployment\install_edge_nssm_service.ps1 -EdgeDir "C:\TernaryUnityAI-Edge" -EdgePort 8091 -NpuProfile auto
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
