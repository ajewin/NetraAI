$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pythonExe = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "[ERROR] Virtual environment not found at $pythonExe" -ForegroundColor Red
    exit 1
}

Write-Host "Starting AI-Powered Incident Surveillance Backend & Dashboard..." -ForegroundColor Cyan
Write-Host "Dashboard URL: http://127.0.0.1:8000/" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000/"
& $pythonExe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
