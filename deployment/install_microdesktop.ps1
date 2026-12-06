<#
.SYNOPSIS
    Installs the lightweight TernaryUnityAI v2 Edge Worker on microdesktop (Beelink SER9).
.DESCRIPTION
    Targets AMD Ryzen AI 9 HX 370 (XDNA 2 NPU + Radeon 890M iGPU) with a small RAM
    footprint (~1-2 GB), using port 8091 (avoiding port 8000).
    Uses DirectML (onnxruntime-directml) by default or preserves an existing AMD Ryzen AI
    VitisAI runtime when -UseExistingVitisAI is specified.
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.11",
    [int]$EdgePort = 8091,
    [ValidateSet("auto", "xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16", "fp16_dml")]
    [string]$NpuProfile = "auto",
    [string]$VenvName = ".venv-edge",
    [switch]$UseExistingVitisAI,
    [switch]$ConfigureFirewall,
    [switch]$DownloadEdgeModel
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

Write-Host "=== TernaryUnityAI v2 Edge Worker Installer (microdesktop / Beelink SER9) ===" -ForegroundColor Cyan
Write-Host "Repo Root: $RepoRoot | Target Port: $EdgePort | Venv: $VenvName"

$HasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if ($HasUv) {
    Write-Host "`n[1/4] Creating Python $PythonVersion venv ($VenvName) via uv ..." -ForegroundColor Yellow
    uv venv --python $PythonVersion $VenvName
    $VenvPy = Join-Path $RepoRoot "$VenvName\Scripts\python.exe"
    $PipInstall = { param($PipArgs) uv pip install --python $VenvPy @PipArgs }
} else {
    Write-Host "`n[1/4] Creating venv ($VenvName) via python -m venv ..." -ForegroundColor Yellow
    python -m venv $VenvName
    $VenvPy = Join-Path $RepoRoot "$VenvName\Scripts\python.exe"
    $PipInstall = { param($PipArgs) & $VenvPy -m pip install @PipArgs }
}

Write-Host "`n[2/4] Installing lightweight edge requirements ..." -ForegroundColor Yellow
if ($UseExistingVitisAI) {
    Write-Host "  Skipping onnxruntime-directml to preserve AMD VitisAIExecutionProvider." -ForegroundColor DarkCyan
    $FilteredReq = Get-Content requirements-edge.txt | Where-Object { $_ -notmatch "onnxruntime" }
    $TempReq = Join-Path $env:TEMP "ternary-edge-vitisai-req.txt"
    $FilteredReq | Set-Content -Encoding UTF8 $TempReq
    & $PipInstall @("-r", $TempReq)
} else {
    & $PipInstall @("-r", "requirements-edge.txt")
}

Write-Host "`n[3/4] Installing ternary-unity-ai package (editable, no-deps) ..." -ForegroundColor Yellow
& $PipInstall @("-e", ".", "--no-deps")

if ($DownloadEdgeModel) {
    Write-Host "`n[3b] Pre-downloading depth-v2-small-onnx ..." -ForegroundColor Yellow
    & $VenvPy -m ternary_ai download-models --model depth-v2-small-onnx
}

if ($ConfigureFirewall) {
    Write-Host "`n[4/4] Opening Windows Firewall inbound TCP port $EdgePort (Private profile) ..." -ForegroundColor Yellow
    $RuleName = "TernaryUnityAI Edge Worker ($EdgePort)"
    if (-not (Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue)) {
        New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Protocol TCP -LocalPort $EdgePort -Action Allow -Profile Private | Out-Null
    }
}

Write-Host "`nEdge worker setup complete! Launch with:" -ForegroundColor Green
Write-Host "  .\$VenvName\Scripts\python.exe -m ternary_ai edge --host 0.0.0.0 --port $EdgePort --npu-profile $NpuProfile" -ForegroundColor White
