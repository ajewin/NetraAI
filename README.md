# NetraAI — Real-Time AI Incident Surveillance System

NetraAI turns existing CCTV cameras, laptop webcams, and smartphones into an automated real-time incident detection and operator review platform.

## Core Capabilities

- **Fire & Smoke Detection** (`models/fire.pt`, 3-frame confirmation persistence)
- **Crowd Surge Detection** (`models/yolov8n.pt`, configurable person threshold)
- **Traffic Accident Detection** (`models/accident.pt` paired with `yolov8n.pt` vehicle proximity/IoU verification, 4-frame persistence, `0.80` confidence threshold)
- **Flood Risk Detection** (`models/flood.pt`, bottom-50% ground ROI analysis, `0.40` noise floor, `0.75` trigger over 5 consecutive frames)
- **Zero-Touch Mobile CCTV Mode** via the React Native (Expo) app (`mobile-app/`) or the browser camera streamer at `/cam`
- **Operator Authentication & Audit Trail** via SQLite (`incidents.db`) with `Confirm` / `False Alarm` incident review and live WebSocket alerts (`/ws/alerts`)

## Quick Start (Windows)

1. Double-click `Launch_Surveillance.bat` (or the **AI Surveillance** Desktop shortcut), or run:
   ```powershell
   .\venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. Open `http://127.0.0.1:8000` in your browser.
3. Sign in with one of the seeded operator accounts:
   - **System Admin:** `admin` / `admin123`
   - **Duty Operator:** `operator` / `op123`

## CLI Demo Modes

Run standalone OpenCV detection directly if needed:

```powershell
# Recorded CCTV demos
.\venv\Scripts\python.exe -m ai.detect --video test_videos/fire.mp4 --loop
.\venv\Scripts\python.exe -m ai.detect --video test_videos/crowd.mp4 --loop
.\venv\Scripts\python.exe -m ai.detect --video test_videos/accident_demo.mp4 --loop
.\venv\Scripts\python.exe -m ai.detect --video test_videos/flood_demo.mp4 --loop

# Live Smartphone IP Webcam (HTTP stream)
.\venv\Scripts\python.exe -m ai.detect --video http://<PHONE_IP>:8080/video

# Laptop Webcam
.\venv\Scripts\python.exe -m ai.detect --video 0
```

## Mobile App & Browser CCTV

- **Browser Camera Streamer:** Connect your phone to the same Wi-Fi/hotspot and open `http://<LAPTOP_IP>:8000/cam` to stream directly without installing an app.
- **Expo Mobile App (`mobile-app/`):** Double-click `mobile-app/Run_Mobile_App.bat` to launch Expo LAN preview, switch between **Act as CCTV** and **Monitor & Log**, and verify alerts in real time.

## Credits

Developed by Ajesh Pandey, Hrishav Kumar Satyal & Shruti Singh.
