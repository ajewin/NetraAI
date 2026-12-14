$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$backendScript = Join-Path $PSScriptRoot "start_backend.ps1"
$cctvScript = Join-Path $PSScriptRoot "run_cctv.ps1"

Write-Host "Launching FastAPI Backend & Web Dashboard in a new PowerShell window..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$backendScript`""

Start-Sleep -Seconds 2
& $cctvScript
