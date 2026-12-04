<#
.SYNOPSIS
    Installs TernaryUnityAI v2 on the primary Windows workstation (cyberpowerpc, RTX 5070).
.DESCRIPTION
    Creates an isolated Python 3.12 virtual environment via `uv`, installs PyTorch with
    CUDA 12.8+ support for NVIDIA Blackwell (sm_120), installs GPU orchestrator dependencies,
    installs `ternary-unity-ai` in editable mode, and runs `ternary-ai doctor`.
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.12",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128",
    [switch]$DownloadDefaultModels
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

Write-Host "=== TernaryUnityAI v2 Primary Workstation Installer (cyberpowerpc) ===" -ForegroundColor Cyan
Write-Host "Repo Root: $RepoRoot"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required. Install it from https://docs.astral.sh/uv/getting-started/installation/"
}

Write-Host "`n[1/5] Creating Python $PythonVersion virtual environment at .venv ..." -ForegroundColor Yellow
uv venv --python $PythonVersion .venv

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

Write-Host "`n[2/5] Installing PyTorch CUDA (RTX 5070 Blackwell sm_120) from $TorchIndexUrl ..." -ForegroundColor Yellow
uv pip install --python $VenvPy torch torchvision --index-url $TorchIndexUrl

Write-Host "`n[3/5] Installing GPU orchestrator requirements ..." -ForegroundColor Yellow
uv pip install --python $VenvPy -r requirements-gpu.txt

Write-Host "`n[4/5] Installing ternary-unity-ai package in editable mode ..." -ForegroundColor Yellow
uv pip install --python $VenvPy -e . --no-deps

if ($DownloadDefaultModels) {
    Write-Host "`n[4b] Downloading default Depth Anything V2 Small ONNX model ..." -ForegroundColor Yellow
    & $VenvPy -m ternary_ai download-models --model depth-v2-small-onnx
}

Write-Host "`n[5/5] Running system diagnostics (ternary-ai doctor) ..." -ForegroundColor Yellow
& $VenvPy -m ternary_ai doctor

Write-Host "`nSetup complete! Start the Web Studio & Orchestrator with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe -m ternary_ai serve --port 8080" -ForegroundColor White
