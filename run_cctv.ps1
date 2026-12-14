param(
    [string]$Video = ""
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pythonExe = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "[ERROR] Virtual environment not found at $pythonExe" -ForegroundColor Red
    exit 1
}

if (-not $Video) {
    Write-Host ""
    Write-Host "=====================================================" -ForegroundColor Cyan
    Write-Host "  AI-Powered Incident Surveillance - CCTV Launcher   " -ForegroundColor Cyan
    Write-Host "=====================================================" -ForegroundColor Cyan
    Write-Host "  1. Crowd Demo Video       (test_videos/crowd.mp4)"
    Write-Host "  2. Fire & Smoke Demo      (test_videos/fire.mp4)"
    Write-Host "  3. Traffic Accident Demo  (test_videos/accident_demo.mp4)"
    Write-Host "  4. Flood Demo Video       (test_videos/flood_demo.mp4)"
    Write-Host "  5. Live PC Webcam         (index 0)"
    Write-Host "  6. IP CCTV Camera         (custom RTSP / HTTP URL)"
    Write-Host "  7. Custom Local Video     (enter file path)"
    Write-Host ""
    $choice = Read-Host "Select source [1-7] (default: 3)"
    if (-not $choice) { $choice = "3" }

    switch ($choice) {
        "1" { & $pythonExe -m ai.detect --video "test_videos/crowd.mp4" --loop; exit $LASTEXITCODE }
        "2" { & $pythonExe -m ai.detect --video "test_videos/fire.mp4" --loop; exit $LASTEXITCODE }
        "3" { & $pythonExe -m ai.detect --video "test_videos/accident_demo.mp4" --loop; exit $LASTEXITCODE }
        "4" { & $pythonExe -m ai.detect --video "test_videos/flood_demo.mp4" --loop; exit $LASTEXITCODE }
        "5" { & $pythonExe -m ai.detect --video "0"; exit $LASTEXITCODE }
        "6" {
            $rtsp = Read-Host "Enter IP CCTV RTSP/HTTP URL (e.g. rtsp://user:pass@192.168.1.50:554/stream1)"
            & $pythonExe -m ai.detect --video $rtsp
            exit $LASTEXITCODE
        }
        "7" {
            $customPath = Read-Host "Enter path to video file"
            & $pythonExe -m ai.detect --video $customPath --loop
            exit $LASTEXITCODE
        }
        default {
            Write-Host "[ERROR] Invalid selection '$choice'." -ForegroundColor Red
            exit 1
        }
    }
} else {
    & $pythonExe -m ai.detect --video $Video --loop
    exit $LASTEXITCODE
}
