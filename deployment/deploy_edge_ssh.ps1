<#
.SYNOPSIS
    Deploys and starts the TernaryUnityAI v2 Edge Worker on microdesktop over SSH.
.DESCRIPTION
    Packages only the lightweight runtime files (excluding .venv, models, outputs, .git),
    copies them via SSH/SCP to the configured SSH host alias (default: microdesktop),
    installs edge dependencies, and starts the worker on port 8091.
    Never embeds hardcoded passwords, private keys, or personal IP addresses.
.EXAMPLE
    .\deployment\deploy_edge_ssh.ps1 -TargetHost microdesktop -EdgePort 8091
#>
[CmdletBinding()]
param(
    [string]$TargetHost = "microdesktop",
    [string]$RemoteDir = "C:\TernaryUnityAI-Edge",
    [int]$EdgePort = 8091,
    [ValidateSet("auto", "xdna2_int8_a16w8", "xdna2_int8_a8w8", "xdna2_bf16", "fp16_dml")]
    [string]$NpuProfile = "auto",
    [string]$ApiKey = $env:TERNARY_EDGE_API_KEY,
    [switch]$SkipInstall,
    [switch]$StartBackground,
    [switch]$InstallService
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

Write-Host "=== Deploying TernaryUnityAI Edge Worker to '$TargetHost' ===" -ForegroundColor Cyan

# 1. Verify passwordless SSH connectivity
Write-Host "[1/5] Verifying SSH connectivity to $TargetHost ..." -ForegroundColor Yellow
$RemoteHostName = ssh -o BatchMode=yes -o ConnectTimeout=5 $TargetHost "hostname"
if ($LASTEXITCODE -ne 0) {
    throw "SSH to '$TargetHost' failed. Ensure ~/.ssh/config has key-based auth configured."
}
Write-Host "  Connected to remote host: $RemoteHostName" -ForegroundColor Green

# 2. Bundle minimal runtime archive (no .venv, .git, models, outputs)
$BundlePath = Join-Path $env:TEMP "ternary_edge_bundle.tar.gz"
if (Test-Path $BundlePath) { Remove-Item $BundlePath -Force }

Write-Host "[2/5] Packaging lightweight edge runtime bundle ..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    tar -czf $BundlePath `
        pyproject.toml `
        requirements-edge.txt `
        ternary_ai `
        deployment/install_microdesktop.ps1 `
        deployment/install_edge_nssm_service.ps1
} finally {
    Pop-Location
}

# 3. Transfer and extract on remote edge node
Write-Host "[3/5] Uploading bundle to ${TargetHost}:${RemoteDir} ..." -ForegroundColor Yellow
ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -Command `"New-Item -ItemType Directory -Force -Path '$RemoteDir' | Out-Null`""
scp -o BatchMode=yes $BundlePath "${TargetHost}:$RemoteDir/ternary_edge_bundle.tar.gz"
ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -Command `"Set-Location '$RemoteDir'; tar -xzf ternary_edge_bundle.tar.gz; Remove-Item ternary_edge_bundle.tar.gz -Force`""
Remove-Item $BundlePath -Force

# 4. Run remote edge installer
if (-not $SkipInstall) {
    Write-Host "[4/5] Running install_microdesktop.ps1 on $TargetHost ..." -ForegroundColor Yellow
    ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -ExecutionPolicy Bypass -File `"$RemoteDir\deployment\install_microdesktop.ps1`" -EdgePort $EdgePort -DownloadEdgeModel"
} else {
    Write-Host "[4/5] Skipping remote install (-SkipInstall set)." -ForegroundColor DarkGray
}

# 5. Optionally register/restart NSSM Windows service OR start detached background worker
if ($InstallService) {
    Write-Host "[5/5] Installing/restarting NSSM service 'TernaryUnityAI-Edge' on port $EdgePort ..." -ForegroundColor Yellow
    $KeyArg = if ($ApiKey) { " -ApiKey '$ApiKey'" } else { "" }
    ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -ExecutionPolicy Bypass -File `"$RemoteDir\deployment\install_edge_nssm_service.ps1`" -EdgeDir `"$RemoteDir`" -EdgePort $EdgePort -NpuProfile $NpuProfile$KeyArg"
} elseif ($StartBackground) {
    Write-Host "[5/5] Starting detached edge worker on port $EdgePort ..." -ForegroundColor Yellow
    $KeyEnvLine = if ($ApiKey) { "`$env:TERNARY_EDGE_API_KEY = '$ApiKey'" } else { "" }
    $RemoteLaunchScript = @"
$KeyEnvLine
`$dir = '$RemoteDir'
`$py  = Join-Path `$dir '.venv-edge\Scripts\python.exe'
`$out = Join-Path `$dir 'edge_out.log'
`$err = Join-Path `$dir 'edge_err.log'
Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Where-Object { `$_.CommandLine -match 'ternary_ai\s+edge' } | ForEach-Object { Stop-Process -Id `$_.ProcessId -Force -ErrorAction SilentlyContinue }
`$cmdLine = "cmd.exe /c `"`"`$py`" -m ternary_ai edge --host 0.0.0.0 --port $EdgePort > `"`$out`" 2> `"`$err`"`""
`$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = `$cmdLine; CurrentDirectory = `$dir }
if (`$res.ReturnValue -ne 0) { throw "Win32_Process Create failed with ReturnValue=`$(`$res.ReturnValue)" }
Write-Host "  Spawned detached edge worker PID=`$(`$res.ProcessId)"
"@
    $EncodedLaunch = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($RemoteLaunchScript))
    ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -EncodedCommand $EncodedLaunch"
    Start-Sleep -Seconds 3

    Write-Host "  Probing http://${TargetHost}:${EdgePort}/health (bypassing proxy) ..." -ForegroundColor Cyan
    $HealthCheck = ssh -o BatchMode=yes $TargetHost "powershell -NoProfile -Command `"Invoke-RestMethod -Uri 'http://127.0.0.1:$EdgePort/health' | ConvertTo-Json -Compress`""
    Write-Host "  Remote /health response: $HealthCheck" -ForegroundColor Green
} else {
    Write-Host "[5/5] Bundle synced! Start remotely with:" -ForegroundColor Green
    Write-Host "  ssh $TargetHost `"cd $RemoteDir && .\.venv-edge\Scripts\python.exe -m ternary_ai edge --host 0.0.0.0 --port $EdgePort`"" -ForegroundColor White
}
