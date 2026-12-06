<#
.SYNOPSIS
    Installs and starts the TernaryUnityAI Edge Worker as an auto-starting Windows service via NSSM.
.DESCRIPTION
    Locates or installs NSSM (via Chocolatey or Winget), stops any ad-hoc edge worker on the target
    port, registers the `TernaryUnityAI-Edge` Windows service with automatic startup, crash restart,
    and 10 MB online log rotation, and verifies local `/health`.
.EXAMPLE
    .\deployment\install_edge_nssm_service.ps1 -EdgeDir "C:\TernaryUnityAI-Edge" -EdgePort 8091
#>
[CmdletBinding()]
param(
    [string]$ServiceName = "TernaryUnityAI-Edge",
    [string]$EdgeDir = "",
    [int]$EdgePort = 8091,
    [ValidateSet("auto", "xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16", "fp16_dml")]
    [string]$NpuProfile = "auto",
    [string]$ApiKey = $env:TERNARY_EDGE_API_KEY
)

$ErrorActionPreference = "Stop"

if (-not $EdgeDir) {
    $EdgeDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$XdnaCondaPy = Join-Path $EdgeDir ".venv-xdna2\python.exe"
$XdnaScriptsPy = Join-Path $EdgeDir ".venv-xdna2\Scripts\python.exe"
$LegacyVenvPy = Join-Path $EdgeDir ".venv-edge\Scripts\python.exe"
if (Test-Path $XdnaCondaPy) {
    $PyExe = $XdnaCondaPy
} elseif (Test-Path $XdnaScriptsPy) {
    $PyExe = $XdnaScriptsPy
} else {
    $PyExe = $LegacyVenvPy
}
if (-not (Test-Path $PyExe)) {
    throw "Edge python not found at '$PyExe'. Run install_microdesktop.ps1 or provision .venv-xdna2 first."
}

$IsAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $IsAdmin) {
    throw "Administrator privileges are required to install an NSSM Windows service."
}

function Resolve-NssmPath {
    $cmd = Get-Command nssm -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    foreach ($root in @("C:\ProgramData\chocolatey", "C:\Program Files", "C:\tools")) {
        if (Test-Path $root) {
            $hit = Get-ChildItem -Path $root -Filter "nssm.exe" -Recurse -Depth 5 -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match "win64" } |
                Select-Object -First 1 -ExpandProperty FullName
            if ($hit) { return $hit }
            $hitAny = Get-ChildItem -Path $root -Filter "nssm.exe" -Recurse -Depth 5 -ErrorAction SilentlyContinue |
                Select-Object -First 1 -ExpandProperty FullName
            if ($hitAny) { return $hitAny }
        }
    }
    return $null
}

$NssmExe = Resolve-NssmPath
if (-not $NssmExe) {
    if (Get-Command choco -ErrorAction SilentlyContinue) {
        Write-Host "[1/4] Installing NSSM via Chocolatey ..." -ForegroundColor Yellow
        & choco install nssm -y --no-progress | Out-Host
    } elseif (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "[1/4] Installing NSSM via Winget ..." -ForegroundColor Yellow
        & winget install --id NSSM.NSSM --accept-source-agreements --accept-package-agreements --silent | Out-Host
    } else {
        throw "NSSM not found and neither Chocolatey nor Winget is available. Install NSSM manually and re-run."
    }
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
    $NssmExe = Resolve-NssmPath
}
if (-not $NssmExe) {
    throw "Failed to locate nssm.exe after installation."
}
Write-Host "Using NSSM: $NssmExe" -ForegroundColor Cyan

# Stop and remove any previous version of the service cleanly
$Existing = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($Existing) {
    Write-Host "[2/4] Updating existing service '$ServiceName' ..." -ForegroundColor Yellow
    if ($Existing.Status -ne "Stopped") {
        & $NssmExe stop $ServiceName | Out-Host
        Start-Sleep -Seconds 2
    }
    & $NssmExe remove $ServiceName confirm | Out-Host
}

# Stop any ad-hoc python edge worker still bound to the port
Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -match "ternary_ai\s+edge" } |
    ForEach-Object {
        Write-Host "  Stopping ad-hoc edge worker PID=$($_.ProcessId)" -ForegroundColor DarkYellow
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
Start-Sleep -Seconds 1

$OutLog = Join-Path $EdgeDir "edge_out.log"
$ErrLog = Join-Path $EdgeDir "edge_err.log"
$ModelsDir = Join-Path $EdgeDir "models"

Write-Host "[3/4] Registering NSSM Windows service '$ServiceName' ..." -ForegroundColor Yellow
& $NssmExe install $ServiceName $PyExe "-m ternary_ai edge --host 0.0.0.0 --port $EdgePort --npu-profile $NpuProfile" | Out-Host
& $NssmExe set $ServiceName AppDirectory $EdgeDir | Out-Host
& $NssmExe set $ServiceName DisplayName "TernaryUnityAI Edge Worker" | Out-Host
& $NssmExe set $ServiceName Description "TernaryUnityAI v2.1 Lightweight ONNX NPU/DirectML Edge Worker (port $EdgePort)" | Out-Host
& $NssmExe set $ServiceName Start SERVICE_AUTO_START | Out-Host
& $NssmExe set $ServiceName AppStdout $OutLog | Out-Host
& $NssmExe set $ServiceName AppStderr $ErrLog | Out-Host
& $NssmExe set $ServiceName AppStdoutCreationDisposition 4 | Out-Host
& $NssmExe set $ServiceName AppStderrCreationDisposition 4 | Out-Host
& $NssmExe set $ServiceName AppRotateFiles 1 | Out-Host
& $NssmExe set $ServiceName AppRotateOnline 1 | Out-Host
& $NssmExe set $ServiceName AppRotateBytes 10485760 | Out-Host
& $NssmExe set $ServiceName AppExit Default Restart | Out-Host
& $NssmExe set $ServiceName AppRestartDelay 5000 | Out-Host

$EnvLines = @(
    "PYTHONNOUSERSITE=1",
    "TERNARY_MODELS_DIR=$ModelsDir",
    "TERNARY_NPU_PROFILE=$NpuProfile"
)
# Auto-wire latest AMD Ryzen AI XDNA 2 runtime DLLs & environment variables when installed
$RyzenRoot = @("C:\Program Files\RyzenAI", "C:\Program Files\AMD RyzenAI") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($RyzenRoot) {
    $LatestRai = Get-ChildItem $RyzenRoot -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    $RaiDir = if ($LatestRai) { $LatestRai } else { $RyzenRoot }
    $EnvLines += "RYZEN_AI_INSTALLATION_PATH=$RaiDir"

    # Copy required VitisAI runtime DLLs from RyzenAI\onnxruntime\bin into onnxruntime\capi
    $PyParent = Split-Path -Parent $PyExe
    $VenvRoot = if ((Split-Path -Leaf $PyParent) -eq "Scripts") { Split-Path -Parent $PyParent } else { $PyParent }
    $OrtCapi = Join-Path $VenvRoot "Lib\site-packages\onnxruntime\capi"
    $VitisDlls = @(
        "aiecompiler_client.dll",
        "dyn_dispatch_core.dll",
        "onnxruntime_vitisai_ep.dll",
        "onnxruntime_vitis_ai_custom_ops.dll"
    )
    if (Test-Path $OrtCapi) {
        foreach ($dllName in $VitisDlls) {
            $dllSrc = Join-Path $RaiDir "onnxruntime\bin\$dllName"
            $dllDst = Join-Path $OrtCapi $dllName
            if ((Test-Path $dllSrc) -and (-not (Test-Path $dllDst))) {
                Copy-Item -Path $dllSrc -Destination $dllDst -Force
            }
        }
    }

    # Append XRT + ORT bins AFTER System32 (never prepend deployment\, which shadows D3D12Core/DirectML!)
    $ExtraBins = @(
        (Join-Path $RaiDir "xrt"),
        (Join-Path $RaiDir "onnxruntime\bin"),
        (Join-Path $VenvRoot "Library\bin"),
        "C:\ProgramData\miniforge3\envs\ryzen-ai-1.6.1\Library\bin"
    )
    $ValidBins = $ExtraBins | Where-Object { Test-Path $_ }
    if ($ValidBins) {
        $MergedPath = ($env:Path.TrimEnd(";") + ";" + ($ValidBins -join ";"))
        $EnvLines += "PATH=$MergedPath"
    }
}
if ($ApiKey) {
    $EnvLines += "TERNARY_EDGE_API_KEY=$ApiKey"
}
& $NssmExe set $ServiceName AppEnvironmentExtra @EnvLines | Out-Host

# Ensure inbound firewall rule exists for EdgePort
$RuleName = "TernaryUnityAI Edge Worker ($EdgePort)"
if (-not (Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Protocol TCP -LocalPort $EdgePort -Action Allow -Profile Any | Out-Null
}

Write-Host "[4/4] Starting service '$ServiceName' and verifying /health ..." -ForegroundColor Yellow
& $NssmExe start $ServiceName | Out-Host
Start-Sleep -Seconds 3

$Svc = Get-Service -Name $ServiceName
Write-Host ("Service: {0} | Status={1} | StartType={2}" -f $Svc.Name, $Svc.Status, $Svc.StartType) -ForegroundColor Green

$Health = Invoke-RestMethod -TimeoutSec 5 -Uri "http://127.0.0.1:$EdgePort/health"
Write-Host ("Local /health OK: status={0} provider={1} profile={2}" -f $Health.status, $Health.active_onnx_provider, $Health.npu_profile) -ForegroundColor Green
