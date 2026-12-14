"""FastAPI application for NetraAI Incident Surveillance."""

import asyncio
import base64
from contextlib import asynccontextmanager
import os
from pathlib import Path, PurePath
import secrets
import socket
import threading
import time

from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from backend.database import ensure_schema_and_seed, get_db, verify_password
from backend.models import AuthSession, Incident, User, utc_now
from backend.schemas import (
    AuthResponse,
    DeleteResponse,
    IncidentCreate,
    IncidentResponse,
    IncidentReviewRequest,
    IncidentStats,
    LoginRequest,
    SettingsUpdateRequest,
    StreamModelsRequest,
    StreamStartRequest,
    UserInfo,
)
from backend.stream_manager import SurveillanceStreamManager

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
INCIDENTS_DIR = Path(os.getenv("INCIDENTS_DIR", str(BASE_DIR / "incidents")))
if not INCIDENTS_DIR.is_absolute():
    INCIDENTS_DIR = BASE_DIR / INCIDENTS_DIR
FRONTEND_DIR = BASE_DIR / "frontend"

INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

FIRE_SMOKE_TYPES = ("fire", "smoke", "fire/smoke")
STREAM_STALE_SECONDS = 3.0


class _LiveFrameStore:
    """Thread-safe in-memory buffer for external CLI frame relay."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.frame_bytes: bytes | None = None
        self.source: str = ""
        self.updated_monotonic: float = 0.0
        self.seq: int = 0

    def update(self, frame_bytes: bytes, source: str) -> None:
        with self._lock:
            self.frame_bytes = frame_bytes
            self.source = source
            self.updated_monotonic = time.monotonic()
            self.seq += 1

    def snapshot(self) -> tuple[bytes | None, str, float, int]:
        with self._lock:
            return self.frame_bytes, self.source, self.updated_monotonic, self.seq


def get_local_ipv4_addresses() -> list[str]:
    """Return non-loopback local IPv4 addresses for LAN / hotspot mobile pairing."""
    found: list[str] = []

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            primary_ip = sock.getsockname()[0]
            if primary_ip and not primary_ip.startswith(("127.", "169.254.")):
                found.append(primary_ip)
    except OSError:
        pass

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in found:
                found.append(ip)
    except OSError:
        pass

    return found


class AlertWebSocketManager:
    """Thread-safe WebSocket manager broadcasting incident updates to connected clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Store the FastAPI main asyncio loop for cross-thread broadcasts."""
        with self._lock:
            self._loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a WebSocket client."""
        await websocket.accept()
        with self._lock:
            self._clients.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        """Remove a disconnected WebSocket client."""
        with self._lock:
            self._clients.discard(websocket)

    async def broadcast(self, payload: dict[str, object]) -> None:
        """Broadcast a JSON alert payload to all connected WebSocket clients."""
        with self._lock:
            clients = list(self._clients)
        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            with self._lock:
                for ws in stale:
                    self._clients.discard(ws)

    def broadcast_from_thread(self, payload: dict[str, object]) -> None:
        """Schedule an alert broadcast safely from a background worker thread."""
        with self._lock:
            loop = self._loop
            has_clients = bool(self._clients)
        if loop is None or not has_clients or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), loop)
        except Exception:
            pass


live_stream_store = _LiveFrameStore()
stream_manager = SurveillanceStreamManager()
alert_ws_manager = AlertWebSocketManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema, seed operators, warm up models, and print LAN IPs."""
    INCIDENTS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_schema_and_seed()
    alert_ws_manager.set_loop(asyncio.get_running_loop())
    stream_manager.set_on_incident_callback(alert_ws_manager.broadcast_from_thread)
    stream_manager.preload_models_async()

    lan_ips = get_local_ipv4_addresses()
    if lan_ips:
        print("---------------------------------------------------------")
        for ip in lan_ips:
            print(f"NetraAI Mobile Connect IP: {ip}  (http://{ip}:8000)")
        print("---------------------------------------------------------")
    else:
        print("[INFO] No LAN IPv4 detected; mobile access requires Wi-Fi or Hotspot.")

    try:
        yield
    finally:
        stream_manager.set_on_incident_callback(None)
        stream_manager.shutdown()


app = FastAPI(
    title="NetraAI — Incident Surveillance",
    description="Real-time AI incident surveillance API, operator verification, and live camera streaming.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/evidence", StaticFiles(directory=str(INCIDENTS_DIR)), name="evidence")


def _extract_bearer_token(
    authorization: str | None = Header(default=None),
    x_auth_token: str | None = Header(default=None),
) -> str | None:
    """Extract a session token from Authorization Bearer header or X-Auth-Token."""
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    if x_auth_token:
        return x_auth_token.strip()
    return None


def get_optional_user(
    token: str | None = Depends(_extract_bearer_token),
    db: Session = Depends(get_db),
) -> User | None:
    """Return the signed-in User for the token if valid, else None."""
    if not token:
        return None
    session_row = db.query(AuthSession).filter(AuthSession.token == token).first()
    if session_row is None:
        return None
    return db.query(User).filter(User.id == session_row.user_id).first()


def require_authenticated_user(
    user: User | None = Depends(get_optional_user),
) -> User:
    """Require a valid authenticated operator session."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in to perform operator actions.",
        )
    return user


def _serialize_incident(incident: Incident) -> dict[str, object]:
    """Build a consistent JSON dictionary for REST and WebSocket payloads."""
    ts = incident.created_at or incident.timestamp
    ts_iso = ts.isoformat() if ts else ""
    filename = incident.screenshot_filename or PurePath(
        incident.screenshot_path.replace("\\", "/")
    ).name
    return {
        "id": incident.id,
        "incident_type": incident.incident_type,
        "camera_name": incident.camera_name,
        "timestamp": ts_iso,
        "created_at": ts_iso,
        "people_count": incident.people_count,
        "person_count": incident.person_count,
        "vehicle_count": incident.vehicle_count,
        "confidence": incident.confidence,
        "alert_sent": incident.alert_sent,
        "alert_status": incident.alert_status,
        "screenshot_path": incident.screenshot_path,
        "screenshot_filename": filename,
        "evidence_url": f"/evidence/{filename}",
        "video_source": incident.video_source or incident.camera_name,
        "source_video": incident.video_source or incident.camera_name,
        "status": incident.status,
        "reviewed_by": incident.reviewed_by,
        "review_note": incident.review_note,
        "details": incident.details,
    }


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the NetraAI web console."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frontend console (frontend/index.html) not found.",
        )
    return FileResponse(str(index_path))


@app.get("/cam", response_class=HTMLResponse, include_in_schema=False)
def serve_browser_camera() -> HTMLResponse:
    """Serve a lightweight HTML5 phone browser camera streamer for QR pairing."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0" />
  <title>NetraAI — Browser Camera Feed</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f4f4f5;
      color: #18181b;
      padding: 16px;
    }
    .card {
      max-width: 520px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #e4e4e7;
      border-radius: 12px;
      overflow: hidden;
    }
    .head {
      padding: 16px 18px;
      border-bottom: 1px solid #e4e4e7;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .brand { font-size: 20px; font-weight: 800; letter-spacing: -0.02em; }
    .brand span { color: #4f46e5; }
    .sub { font-size: 10px; letter-spacing: 0.14em; color: #71717a; text-transform: uppercase; margin-top: 2px; }
    .pill {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
      border: 1px solid #e4e4e7;
      background: #f4f4f5;
      color: #52525b;
    }
    .pill.live { background: #eef2ff; border-color: #c7d2fe; color: #4f46e5; }
    .video-box {
      background: #18181b;
      aspect-ratio: 16 / 9;
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    video { width: 100%; height: 100%; object-fit: cover; display: block; }
    .body { padding: 16px 18px; display: flex; flex-direction: column; gap: 10px; }
    .note { font-size: 13px; color: #52525b; }
    .btn {
      width: 100%;
      padding: 12px 16px;
      border-radius: 8px;
      border: 1px solid #18181b;
      background: #18181b;
      color: #ffffff;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-secondary {
      background: #ffffff;
      color: #18181b;
      border-color: #e4e4e7;
    }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  </style>
</head>
<body>
  <div class="card">
    <div class="head">
      <div>
        <div class="brand">Netra<span>AI</span></div>
        <div class="sub">INCIDENT SURVEILLANCE</div>
      </div>
      <span class="pill" id="status-pill">STANDBY</span>
    </div>
    <div class="video-box">
      <video id="cam-video" autoplay playsinline muted></video>
    </div>
    <div class="body">
      <p class="note" id="note-text">Tap Start Camera below to stream frames directly to NetraAI on your laptop.</p>
      <button class="btn" id="btn-start" type="button">Start Camera Stream</button>
      <button class="btn btn-secondary" id="btn-stop" type="button" disabled>Stop Stream</button>
    </div>
  </div>
  <canvas id="cap-canvas" style="display:none;"></canvas>
  <script>
    const videoEl = document.getElementById("cam-video");
    const canvasEl = document.getElementById("cap-canvas");
    const statusPill = document.getElementById("status-pill");
    const noteText = document.getElementById("note-text");
    const btnStart = document.getElementById("btn-start");
    const btnStop = document.getElementById("btn-stop");

    let mediaStream = null;
    let running = false;
    let sentCount = 0;

    async function pumpFrames() {
      const ctx = canvasEl.getContext("2d");
      while (running && mediaStream) {
        if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
          const w = Math.min(640, videoEl.videoWidth);
          const h = Math.round((w / videoEl.videoWidth) * videoEl.videoHeight);
          canvasEl.width = w;
          canvasEl.height = h;
          ctx.drawImage(videoEl, 0, 0, w, h);
          const blob = await new Promise((resolve) => canvasEl.toBlob(resolve, "image/jpeg", 0.55));
          if (blob && running) {
            const fd = new FormData();
            fd.append("frame", blob, "frame.jpg");
            fd.append("source_label", "Camera 02 — Phone CCTV");
            try {
              const res = await fetch("/api/stream/push-frame", { method: "POST", body: fd });
              if (res.ok) {
                sentCount += 1;
                noteText.textContent = `Streaming live to NetraAI (${sentCount} frames sent).`;
              } else {
                const err = await res.json().catch(() => ({}));
                noteText.textContent = err.detail || `Server returned HTTP ${res.status}`;
              }
            } catch (e) {
              noteText.textContent = "Connection error — retrying...";
            }
          }
        }
        await new Promise((r) => setTimeout(r, 220));
      }
    }

    btnStart.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        noteText.textContent = "Browser camera access requires HTTPS or localhost. Use the NetraAI mobile app over LAN.";
        return;
      }
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
        videoEl.srcObject = mediaStream;
        running = true;
        sentCount = 0;
        statusPill.textContent = "LIVE";
        statusPill.classList.add("live");
        btnStart.disabled = true;
        btnStop.disabled = false;
        pumpFrames();
      } catch (err) {
        noteText.textContent = `Could not access camera: ${err.message}`;
      }
    });

    btnStop.addEventListener("click", async () => {
      running = false;
      if (mediaStream) {
        mediaStream.getTracks().forEach((t) => t.stop());
        mediaStream = null;
      }
      videoEl.srcObject = null;
      statusPill.textContent = "STANDBY";
      statusPill.classList.remove("live");
      btnStart.disabled = false;
      btnStop.disabled = true;
      noteText.textContent = "Camera stream stopped.";
      await fetch("/api/stream/disconnect-mobile", { method: "POST" }).catch(() => {});
    });
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.post("/api/auth/login", response_model=AuthResponse, tags=["Authentication"])
def auth_login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
    """Authenticate an operator or admin and issue a session token."""
    username = payload.username.strip().lower()
    user = db.query(User).filter(func.lower(User.username) == username).first()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )

    token = secrets.token_urlsafe(32)
    db.add(AuthSession(token=token, user_id=user.id))
    db.commit()
    return AuthResponse(
        token=token,
        username=user.username,
        full_name=user.full_name,
        role=user.role,
    )


@app.get("/api/auth/me", response_model=UserInfo, tags=["Authentication"])
def auth_me(user: User = Depends(require_authenticated_user)) -> UserInfo:
    """Return the currently authenticated operator profile."""
    return UserInfo(
        username=user.username,
        full_name=user.full_name,
        role=user.role,
    )


@app.post("/api/auth/logout", tags=["Authentication"])
def auth_logout(
    token: str | None = Depends(_extract_bearer_token),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Revoke the active authentication token."""
    if token:
        db.query(AuthSession).filter(AuthSession.token == token).delete()
        db.commit()
    return {"message": "Signed out."}


@app.post("/api/stream/frame", status_code=status.HTTP_204_NO_CONTENT, tags=["Live Stream"])
async def push_stream_frame(request: Request) -> Response:
    """Receive the latest annotated CCTV JPEG frame from the standalone CLI pipeline."""
    body = await request.body()
    if not body:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image frame payload.",
        )
    source = request.headers.get("X-Video-Source", "Camera 01")[:255]
    live_stream_store.update(body, source)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.get("/api/stream/status", tags=["Live Stream"])
def get_stream_status() -> dict[str, object]:
    """Report live background surveillance status, telemetry, and active settings."""
    status_payload = stream_manager.get_status()
    if status_payload["running"] or status_payload["starting"]:
        return status_payload

    frame_bytes, source, updated_at, _seq = live_stream_store.snapshot()
    if frame_bytes is not None and updated_at > 0.0:
        age = max(0.0, time.monotonic() - updated_at)
        if age <= STREAM_STALE_SECONDS:
            status_payload["active"] = True
            status_payload["running"] = True
            status_payload["source"] = source
            status_payload["source_label"] = source
    return status_payload


@app.post("/api/stream/start", tags=["Live Stream"])
def start_stream(payload: StreamStartRequest) -> dict[str, object]:
    """Validate source and start background YOLO surveillance without blocking."""
    try:
        return stream_manager.start(
            source=payload.source,
            label=payload.label,
            crowd_threshold=payload.crowd_threshold,
            loop=payload.loop,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not start surveillance stream: {exc}",
        ) from exc


@app.post("/api/stream/stop", tags=["Live Stream"])
def stop_stream() -> dict[str, object]:
    """Stop the active camera or video stream cleanly."""
    return stream_manager.stop()


@app.post("/api/stream/push-frame", tags=["Live Stream"])
async def push_mobile_frame(request: Request) -> dict[str, object]:
    """Receive a live JPEG frame from mobile/browser camera and auto-start AI processing."""
    content_type = (request.headers.get("content-type") or "").lower()
    image_bytes: bytes = b""
    source_label = "Camera 02 — Phone CCTV"

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            uploaded = form.get("frame")
            if uploaded is None:
                for val in form.values():
                    if hasattr(val, "read"):
                        uploaded = val
                        break
            if uploaded is not None and hasattr(uploaded, "read"):
                image_bytes = await uploaded.read()
            raw_label = form.get("source_label")
            if isinstance(raw_label, str) and raw_label.strip():
                source_label = raw_label.strip()[:120]
        elif "application/json" in content_type:
            data = await request.json()
            raw_b64 = str(data.get("image_base64") or "").strip()
            if "," in raw_b64 and raw_b64.lower().startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            if raw_b64:
                image_bytes = base64.b64decode(raw_b64)
            raw_label = data.get("source_label")
            if isinstance(raw_label, str) and raw_label.strip():
                source_label = raw_label.strip()[:120]
        else:
            image_bytes = await request.body()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid frame payload: {exc}",
        ) from exc

    try:
        status_payload = stream_manager.push_mobile_frame(
            image_bytes, source_label=source_label
        )
        return {"accepted": True, **status_payload}
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@app.post("/api/stream/disconnect-mobile", tags=["Live Stream"])
def disconnect_mobile_stream() -> dict[str, object]:
    """Stop Mobile CCTV mode cleanly and reset the server to Idle."""
    return stream_manager.disconnect_mobile()


@app.post("/api/stream/test-alert", tags=["Live Stream"])
def trigger_test_alert() -> dict[str, object]:
    """Trigger an immediate test alert with snapshot and broadcast via WebSocket."""
    return stream_manager.send_test_alert()


@app.post("/api/settings", tags=["Settings"])
def update_settings(payload: SettingsUpdateRequest) -> dict[str, object]:
    """Update live crowd threshold without restarting."""
    return stream_manager.update_settings(crowd_threshold=payload.crowd_threshold)


@app.post("/api/stream/models", tags=["Live Stream"])
def update_stream_models(payload: StreamModelsRequest) -> dict[str, object]:
    """Enable or disable individual detectors (fire, crowd, accident, flood) live."""
    return stream_manager.update_models(
        enable_fire=payload.enable_fire,
        enable_crowd=payload.enable_crowd,
        enable_accident=payload.enable_accident,
        enable_flood=payload.enable_flood,
    )


@app.get("/api/stream/demos", tags=["Live Stream"])
def list_available_demos() -> dict[str, bool]:
    """Report which built-in demo videos are present in test_videos/."""
    videos_dir = BASE_DIR / "test_videos"
    return {
        "fire": (videos_dir / "fire.mp4").is_file(),
        "crowd": (videos_dir / "crowd.mp4").is_file(),
        "accident": (videos_dir / "accident_demo.mp4").is_file(),
        "flood": (videos_dir / "flood_demo.mp4").is_file(),
    }


@app.get("/api/stream/latest.jpg", tags=["Live Stream"])
def get_latest_stream_frame() -> Response:
    """Return the most recent annotated CCTV JPEG frame (or standby placeholder)."""
    frame_bytes, _seq, is_running, _is_starting = stream_manager.get_feed_jpeg()
    if not is_running:
        ext_bytes, _source, updated_at, _ext_seq = live_stream_store.snapshot()
        if ext_bytes is not None and (time.monotonic() - updated_at) <= STREAM_STALE_SECONDS:
            frame_bytes = ext_bytes
    return Response(
        content=frame_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


def _sync_mjpeg_response() -> StreamingResponse:
    """Synchronous MJPEG streaming response that cleanly supersedes older connections."""
    client_id = stream_manager.register_feed_client()
    return StreamingResponse(
        stream_manager.iter_mjpeg_frames(client_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/stream/feed", tags=["Live Stream"])
def stream_feed() -> StreamingResponse:
    """Stream live annotated JPEG frames (or standby placeholder) as MJPEG."""
    return _sync_mjpeg_response()


@app.get("/api/stream/mjpeg", tags=["Live Stream"])
def stream_mjpeg() -> StreamingResponse:
    """Alias for /api/stream/feed."""
    return _sync_mjpeg_response()


@app.get("/api/network-info", tags=["Network"])
def get_network_info() -> dict[str, object]:
    """Return local IPv4 addresses and pairing URLs for Mobile Connect."""
    ips = get_local_ipv4_addresses()
    primary = ips[0] if ips else "127.0.0.1"
    return {
        "ips": ips,
        "primary_ip": primary,
        "port": 8000,
        "app_url": f"http://{primary}:8000",
        "cam_url": f"http://{primary}:8000/cam",
    }


@app.get("/api/network/ips", tags=["Network"])
def get_network_ips() -> dict[str, object]:
    """Alias returning local IPv4 addresses for mobile app pairing."""
    return {"ips": get_local_ipv4_addresses(), "port": 8000}


@app.websocket("/ws/alerts")
async def alerts_websocket(websocket: WebSocket) -> None:
    """Push newly logged surveillance incidents in real time to connected clients."""
    await alert_ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        alert_ws_manager.disconnect(websocket)
    except Exception:
        alert_ws_manager.disconnect(websocket)


@app.post(
    "/api/incidents",
    response_model=IncidentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Incidents"],
)
def create_incident(
    payload: IncidentCreate,
    db: Session = Depends(get_db),
) -> Incident:
    """Log a new detected incident from an external AI surveillance pipeline."""
    now_utc = payload.timestamp or utc_now()
    filename = PurePath(payload.screenshot_path.replace("\\", "/")).name
    people = payload.person_count if payload.person_count is not None else payload.people_count
    cam_name = payload.camera_name or payload.video_source or "Camera 01"

    incident = Incident(
        incident_type=payload.incident_type.strip().lower(),
        camera_name=cam_name,
        timestamp=now_utc,
        created_at=now_utc,
        people_count=people,
        person_count=people,
        vehicle_count=payload.vehicle_count,
        confidence=payload.confidence,
        alert_sent=payload.alert_sent,
        alert_status=payload.alert_status.strip(),
        screenshot_path=payload.screenshot_path.strip(),
        screenshot_filename=filename,
        video_source=payload.video_source or cam_name,
        status="unreviewed",
        details=payload.details,
    )
    db.add(incident)
    db.commit()
    db.refresh(incident)

    alert_ws_manager.broadcast_from_thread(_serialize_incident(incident))
    return incident


@app.patch(
    "/api/incidents/{incident_id}/review",
    response_model=IncidentResponse,
    tags=["Incidents"],
)
def review_incident(
    incident_id: int,
    payload: IncidentReviewRequest,
    user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> Incident:
    """Mark an incident as confirmed or false_alarm with operator attribution."""
    incident = db.query(Incident).filter(Incident.id == incident_id).first()
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident with id {incident_id} was not found.",
        )

    reviewer = (
        payload.reviewed_by.strip()
        if payload.reviewed_by and payload.reviewed_by.strip()
        else (user.full_name if user is not None else "Operator")
    )
    incident.status = payload.status
    incident.reviewed_by = reviewer
    incident.review_note = payload.review_note.strip() if payload.review_note else None
    db.commit()
    db.refresh(incident)

    alert_ws_manager.broadcast_from_thread(_serialize_incident(incident))
    return incident


@app.get(
    "/api/incidents/stats",
    response_model=IncidentStats,
    tags=["Incidents"],
)
def get_incident_stats(db: Session = Depends(get_db)) -> IncidentStats:
    """Return aggregate counts for NetraAI overview metrics."""
    total_incidents = db.query(func.count(Incident.id)).scalar() or 0
    fire_smoke_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.incident_type).in_(FIRE_SMOKE_TYPES))
        .scalar()
        or 0
    )
    crowd_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.incident_type) == "crowd")
        .scalar()
        or 0
    )
    accident_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.incident_type) == "accident")
        .scalar()
        or 0
    )
    flood_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.incident_type) == "flood")
        .scalar()
        or 0
    )
    confirmed_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.status) == "confirmed")
        .scalar()
        or 0
    )
    unreviewed_count = (
        db.query(func.count(Incident.id))
        .filter(func.lower(Incident.status) == "unreviewed")
        .scalar()
        or 0
    )

    return IncidentStats(
        total_incidents=total_incidents,
        fire_smoke_count=fire_smoke_count,
        crowd_count=crowd_count,
        accident_count=accident_count,
        flood_count=flood_count,
        confirmed_count=confirmed_count,
        unreviewed_count=unreviewed_count,
    )


@app.get(
    "/api/incidents",
    response_model=list[IncidentResponse],
    tags=["Incidents"],
)
def list_incidents(
    incident_type: str | None = Query(
        default=None,
        description="Optional filter: 'crowd', 'fire', 'smoke', 'fire/smoke', 'accident', or 'flood'",
    ),
    review_status: str | None = Query(
        default=None,
        description="Optional status filter: 'unreviewed', 'confirmed', or 'false_alarm'",
    ),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[Incident]:
    """List logged incidents ordered from newest to oldest."""
    query = db.query(Incident)

    if incident_type and incident_type.strip().lower() not in {"all", ""}:
        normalized = incident_type.strip().lower()
        if normalized in {"fire/smoke", "fire_smoke"}:
            query = query.filter(
                or_(*(func.lower(Incident.incident_type) == t for t in FIRE_SMOKE_TYPES))
            )
        else:
            query = query.filter(func.lower(Incident.incident_type) == normalized)

    if review_status and review_status.strip().lower() not in {"all", ""}:
        query = query.filter(func.lower(Incident.status) == review_status.strip().lower())

    return (
        query.order_by(Incident.timestamp.desc(), Incident.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@app.delete(
    "/api/incidents/{incident_id}",
    response_model=DeleteResponse,
    tags=["Incidents"],
)
def delete_incident(
    incident_id: int,
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete an incident record and remove its local evidence screenshot if present."""
    incident = db.query(Incident).filter(Incident.id == incident_id).first()
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident with id {incident_id} was not found.",
        )

    filename = incident.screenshot_filename or PurePath(
        incident.screenshot_path.replace("\\", "/")
    ).name
    candidate_file = (INCIDENTS_DIR / filename).resolve()
    try:
        incidents_root = INCIDENTS_DIR.resolve()
        if candidate_file.parent == incidents_root and candidate_file.is_file():
            candidate_file.unlink()
    except OSError:
        pass

    db.delete(incident)
    db.commit()

    return DeleteResponse(message="Incident deleted successfully.", id=incident_id)
