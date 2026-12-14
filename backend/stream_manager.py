"""Background surveillance stream manager and smart camera URL normalizer."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path, PurePath
import re
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np
from ultralytics import YOLO

from ai import config
from ai.alert import AlertManager
from ai.detect import (
    DetectionState,
    FrameAnalysis,
    _is_placeholder_rtsp,
    analyze_frame,
    load_models,
    open_video_capture,
    reconnect_live_stream,
)
from ai.screenshot import save_evidence_screenshot
from backend.database import SessionLocal
from backend.models import Incident, utc_now

_HOST_PORT_PATTERN = re.compile(
    r"^(?:[a-zA-Z0-9.-]+|\d{1,3}(?:\.\d{1,3}){3})(?::\d{1,5})?(?:/.*)?$"
)


def normalize_camera_source(
    raw_source: str,
    label: str | None = None,
) -> tuple[int | str, str, bool, str]:
    """Normalize user-entered video paths, webcams, phone IPs, and RTSP URLs.

    Examples:
        "192.168.1.67"             -> "http://192.168.1.67:8080/video"
        "192.168.1.67:8080"        -> "http://192.168.1.67:8080/video"
        "http://192.168.1.67:8080" -> "http://192.168.1.67:8080/video"
        "0"                        -> 0
        "test_videos/crowd.mp4"    -> "<BASE_DIR>/test_videos/crowd.mp4"

    Returns (cv2_source, display_label, is_live_stream, raw_for_reconnect).
    """
    cleaned = (raw_source or "").strip()
    if not cleaned:
        raise ValueError("Please enter a camera IP, webcam index, or video path.")

    if cleaned.isdigit():
        cam_idx = int(cleaned)
        return cam_idx, label or f"Laptop Webcam ({cam_idx})", True, cleaned

    lowered = cleaned.lower()
    if lowered.startswith(("rtsp://", "rtsps://")):
        if _is_placeholder_rtsp(cleaned):
            raise RuntimeError(
                f"'{cleaned}' is an example placeholder RTSP URL. "
                "Replace it with your real IP camera's RTSP URL."
            )
        parsed = urlparse(cleaned)
        host = parsed.hostname or "RTSP"
        return cleaned, label or f"Live RTSP CCTV ({host})", True, cleaned

    if lowered.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        host = parsed.hostname or "Phone"
        scheme = parsed.scheme
        netloc = parsed.netloc
        path = parsed.path or ""
        if ":" not in netloc and scheme == "http":
            netloc = f"{netloc}:8080"
        if path in ("", "/"):
            path = "/video"
        normalized_url = f"{scheme}://{netloc}{path}"
        if parsed.query:
            normalized_url = f"{normalized_url}?{parsed.query}"
        return normalized_url, label or f"Live Phone CCTV ({host})", True, normalized_url

    # Check if cleaned refers to an existing local file first
    candidate_path = Path(cleaned)
    if not candidate_path.is_absolute():
        candidate_path = config.BASE_DIR / candidate_path
    if candidate_path.is_file():
        return str(candidate_path), label or candidate_path.name, False, cleaned

    # Treat bare IP / host[:port][/path] as a smartphone IP Webcam HTTP stream
    if _HOST_PORT_PATTERN.match(cleaned) and not cleaned.lower().endswith(
        (".mp4", ".avi", ".mov", ".mkv", ".webm")
    ):
        host_part, _, rest_path = cleaned.partition("/")
        if ":" not in host_part:
            host_part = f"{host_part}:8080"
        path_part = f"/{rest_path}" if rest_path else "/video"
        normalized_url = f"http://{host_part}{path_part}"
        host_only = host_part.split(":", 1)[0]
        return normalized_url, label or f"Live Phone CCTV ({host_only})", True, normalized_url

    available = sorted(p.name for p in (config.BASE_DIR / "test_videos").glob("*.mp4"))
    hint = f" Available demos: {', '.join(available)}." if available else ""
    raise FileNotFoundError(f"Video source '{raw_source}' was not found.{hint}")


def _build_placeholder_jpeg(
    headline: str = "Camera Disconnected",
    subtitle: str = "Click a source above to start live AI monitoring",
    dot_color: tuple[int, int, int] = (220, 38, 38),
) -> bytes:
    """Render a clean 16:9 standby JPEG frame when idle or starting."""
    width, height = 960, 540
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 27)  # #18181b dark zinc background

    cv2.rectangle(canvas, (18, 18), (width - 18, height - 18), (52, 52, 60), 1)
    cv2.circle(canvas, (width // 2, height // 2 - 58), 34, (45, 45, 55), -1)
    cv2.circle(canvas, (width // 2, height // 2 - 58), 12, dot_color, -1)

    for text, y_pos, scale, color, thickness in (
        (headline, height // 2 + 12, 0.95, (244, 244, 245), 2),
        (subtitle, height // 2 + 52, 0.56, (161, 161, 170), 1),
    ):
        (tw, _th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x_pos = max(24, (width - tw) // 2)
        cv2.putText(
            canvas,
            text,
            (x_pos, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class SurveillanceStreamManager:
    """Manages a non-blocking YOLO surveillance worker and synchronous MJPEG stream."""

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._feed_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._active_feed_id: int = 0
        self._generation: int = 0

        # Cached YOLO models (warmed up in background or lazily on first stream)
        self._models: tuple[YOLO, YOLO | None, YOLO | None, YOLO | None] | None = None

        # Runtime settings & telemetry
        self._running: bool = False
        self._starting: bool = False
        self._source_label: str = "Idle"
        self._fps: float = 0.0
        self._people_count: int = 0
        self._vehicle_count: int = 0
        self._flood_risk: float = 0.0
        self._crowd_threshold: int = config.CROWD_THRESHOLD
        self._enable_fire: bool = True
        self._enable_crowd: bool = True
        self._enable_accident: bool = True
        self._enable_flood: bool = True
        self._alert_manager = AlertManager(
            cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
        )
        self._last_alert: dict[str, object] | None = None
        self._last_error: str | None = None
        self._on_incident_callback: Callable[[dict[str, object]], None] | None = None

        # Mobile CCTV push-frame state
        self._mobile_cctv_active: bool = False
        self._mobile_frame_event = threading.Event()
        self._pending_mobile_bgr: np.ndarray | None = None
        self._mobile_last_frame_at: float = 0.0

        # Frame buffers
        self._idle_placeholder_jpeg: bytes = _build_placeholder_jpeg(
            "NetraAI Standby",
            "Select a camera feed from the console to start monitoring",
            dot_color=(90, 90, 100),
        )
        self._starting_placeholder_jpeg: bytes = _build_placeholder_jpeg(
            "Starting Camera Stream...",
            "Loading detection models and connecting to feed",
            dot_color=(229, 70, 79),
        )
        self._latest_jpeg: bytes | None = None
        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0

    def _ensure_models(self) -> tuple[YOLO, YOLO | None, YOLO | None, YOLO | None]:
        """Load YOLO models once in a thread-safe manner."""
        with self._model_lock:
            if self._models is None:
                self._models = load_models()
            return self._models

    def set_on_incident_callback(
        self, callback: Callable[[dict[str, object]], None] | None
    ) -> None:
        """Register a callback invoked whenever a new incident is persisted."""
        self._on_incident_callback = callback

    def preload_models_async(self) -> None:
        """Warm up YOLO models in a daemon thread right after server startup."""

        def _warm() -> None:
            try:
                self._ensure_models()
                print("[INFO] Background AI model warmup complete.")
            except Exception as exc:
                print(f"[WARNING] Model warmup failed: {exc}")

        threading.Thread(target=_warm, daemon=True, name="yolo-model-warmup").start()

    def register_feed_client(self) -> int:
        """Register a new MJPEG viewer connection and supersede older ones."""
        with self._feed_lock:
            self._active_feed_id += 1
            return self._active_feed_id

    def iter_mjpeg_frames(self, client_id: int) -> Iterator[bytes]:
        """Synchronous MJPEG generator that closes cleanly when superseded or stopped."""
        last_seq = -1
        last_placeholder_emit = 0.0
        last_placeholder_mode = ""

        while not self._shutdown_event.is_set():
            with self._feed_lock:
                if client_id != self._active_feed_id:
                    break

            frame_bytes, seq, is_running, is_starting = self.get_feed_jpeg()
            if is_running and seq != last_seq:
                last_seq = seq
                last_placeholder_mode = ""
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.04)
                continue

            if not is_running:
                mode = "starting" if is_starting else "idle"
                now = time.monotonic()
                if mode != last_placeholder_mode or (now - last_placeholder_emit) >= 1.0:
                    last_placeholder_mode = mode
                    last_placeholder_emit = now
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                    )
                time.sleep(0.2)
                continue

            time.sleep(0.04)

    def start(
        self,
        source: str,
        label: str | None = None,
        crowd_threshold: int | None = None,
        loop: bool = True,
    ) -> dict[str, object]:
        """Validate source and start background surveillance immediately without blocking."""
        cv_source, display_label, is_live, reconnect_raw = normalize_camera_source(source, label)
        self.stop()

        if crowd_threshold is not None:
            with self._state_lock:
                self._crowd_threshold = max(2, min(50, int(crowd_threshold)))

        self._stop_event.clear()
        is_laptop_webcam = str(source).strip() == "0"
        with self._state_lock:
            self._generation += 1
            gen = self._generation
            self._running = False
            self._starting = True
            self._source_label = display_label
            self._fps = 0.0
            self._people_count = 0
            self._vehicle_count = 0
            self._last_error = None
            self._latest_jpeg = None
            self._frame_seq += 1
            if is_laptop_webcam:
                self._enable_fire = True
                self._enable_crowd = True
                self._enable_accident = False
                self._enable_flood = False
            else:
                self._enable_fire = True
                self._enable_crowd = True
                self._enable_accident = True
                self._enable_flood = True

        thread = threading.Thread(
            target=self._run_loop,
            args=(gen, cv_source, reconnect_raw, display_label, is_live, loop),
            daemon=True,
            name=f"surveillance-worker-{gen}",
        )
        self._worker_thread = thread
        thread.start()
        return self.get_status()

    def stop(self) -> dict[str, object]:
        """Stop the active surveillance stream and release OpenCV resources."""
        self._stop_event.set()
        self._mobile_frame_event.set()
        thread = self._worker_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=4.0)
        self._worker_thread = None

        with self._state_lock:
            self._generation += 1
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._running = False
            self._starting = False
            self._mobile_cctv_active = False
            self._pending_mobile_bgr = None
            self._source_label = "Idle"
            self._fps = 0.0
            self._people_count = 0
            self._vehicle_count = 0
            self._flood_risk = 0.0
            self._latest_jpeg = None
            self._frame_seq += 1

        return self.get_status()

    def push_mobile_frame(
        self,
        image_bytes: bytes,
        source_label: str = "Camera 02 — Phone CCTV",
    ) -> dict[str, object]:
        """Accept a live JPEG frame from the mobile app and auto-start AI processing."""
        if not image_bytes:
            raise ValueError("Empty image frame payload.")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid JPEG/image frame payload.")

        start_worker_gen: int | None = None
        with self._state_lock:
            if (self._running or self._starting) and not self._mobile_cctv_active:
                raise RuntimeError(
                    f"Another source ('{self._source_label}') is currently active on the server."
                )

            self._pending_mobile_bgr = frame
            self._mobile_last_frame_at = time.monotonic()

            if not self._mobile_cctv_active:
                self._stop_event.clear()
                self._generation += 1
                start_worker_gen = self._generation
                self._mobile_cctv_active = True
                self._starting = True
                self._running = False
                self._source_label = source_label
                self._fps = 0.0
                self._people_count = 0
                self._vehicle_count = 0
                self._last_error = None
                self._latest_jpeg = None
                self._frame_seq += 1
                self._enable_fire = True
                self._enable_crowd = True
                self._enable_accident = True
                self._enable_flood = True

        self._mobile_frame_event.set()

        if start_worker_gen is not None:
            thread = threading.Thread(
                target=self._run_mobile_loop,
                args=(start_worker_gen, source_label),
                daemon=True,
                name=f"mobile-cctv-worker-{start_worker_gen}",
            )
            self._worker_thread = thread
            thread.start()

        return self.get_status()

    def disconnect_mobile(self) -> dict[str, object]:
        """Cleanly stop Mobile CCTV streaming and reset the server to Idle."""
        with self._state_lock:
            is_mobile = self._mobile_cctv_active
        if is_mobile:
            return self.stop()
        return self.get_status()

    def shutdown(self) -> None:
        """Stop all active streams and MJPEG generators on server shutdown."""
        self._shutdown_event.set()
        self.stop()

    def update_settings(
        self,
        crowd_threshold: int | None = None,
    ) -> dict[str, object]:
        """Update live crowd threshold without restarting."""
        with self._state_lock:
            if crowd_threshold is not None:
                self._crowd_threshold = max(2, min(50, int(crowd_threshold)))
        return self.get_status()

    def update_models(
        self,
        enable_fire: bool | None = None,
        enable_crowd: bool | None = None,
        enable_accident: bool | None = None,
        enable_flood: bool | None = None,
    ) -> dict[str, object]:
        """Toggle individual incident detectors on or off live."""
        with self._state_lock:
            if enable_fire is not None:
                self._enable_fire = bool(enable_fire)
            if enable_crowd is not None:
                self._enable_crowd = bool(enable_crowd)
            if enable_accident is not None:
                self._enable_accident = bool(enable_accident)
            if enable_flood is not None:
                self._enable_flood = bool(enable_flood)
        return self.get_status()

    def get_status(self) -> dict[str, object]:
        """Return live telemetry, settings, and most recent alert summary."""
        with self._state_lock:
            models_ready = self._models is not None
            return {
                "running": self._running,
                "starting": self._starting,
                "active": self._running or self._starting,
                "mode": "mobile_cctv" if self._mobile_cctv_active else ("stream" if (self._running or self._starting) else "idle"),
                "models_ready": models_ready,
                "source": self._source_label if (self._running or self._starting) else "",
                "source_label": self._source_label,
                "fps": round(self._fps, 1),
                "people_count": self._people_count,
                "person_count": self._people_count,
                "vehicle_count": self._vehicle_count,
                "flood_risk": round(self._flood_risk * 100),
                "crowd_threshold": self._crowd_threshold,
                "enable_fire": self._enable_fire,
                "enable_crowd": self._enable_crowd,
                "enable_accident": self._enable_accident,
                "enable_flood": self._enable_flood,
                "last_alert": self._last_alert,
                "error": self._last_error,
            }

    def get_feed_jpeg(self) -> tuple[bytes, int, bool, bool]:
        """Return (jpeg_bytes, sequence_id, is_running, is_starting)."""
        with self._state_lock:
            if self._running and self._latest_jpeg is not None:
                return self._latest_jpeg, self._frame_seq, True, False
            if self._starting:
                return self._starting_placeholder_jpeg, self._frame_seq, False, True
            return self._idle_placeholder_jpeg, self._frame_seq, False, False

    def _record_incident(
        self,
        *,
        annotated_frame: np.ndarray,
        incident_type: str,
        cooldown_key: str,
        people_count: int,
        vehicle_count: int,
        video_source: str,
        confidence: float | None = None,
        details: str | None = None,
        bypass_cooldown: bool = False,
    ) -> dict[str, object] | None:
        """Save evidence screenshot, dispatch alert, and persist to DB."""
        if not bypass_cooldown and not self._alert_manager.can_trigger(cooldown_key):
            return None

        saved_path = save_evidence_screenshot(annotated_frame, incident_type)
        screenshot_str = str(saved_path).replace("\\", "/")
        filename = PurePath(screenshot_str).name

        alert_sent, alert_status = self._alert_manager.dispatch_alert(
            incident_type=incident_type,
            people_count=people_count,
            vehicle_count=vehicle_count,
            video_source=video_source,
            confidence=confidence,
            screenshot_path=screenshot_str,
            cooldown_key=cooldown_key,
            bypass_cooldown=bypass_cooldown,
        )

        now_utc = utc_now()
        db = SessionLocal()
        try:
            incident = Incident(
                incident_type=incident_type.strip().lower(),
                camera_name=video_source,
                timestamp=now_utc,
                created_at=now_utc,
                people_count=people_count,
                person_count=people_count,
                vehicle_count=vehicle_count,
                confidence=confidence,
                alert_sent=alert_sent,
                alert_status=alert_status,
                screenshot_path=screenshot_str,
                screenshot_filename=filename,
                video_source=video_source,
                status="unreviewed",
                details=details,
            )
            db.add(incident)
            db.commit()
            db.refresh(incident)

            ts = incident.created_at or incident.timestamp
            if ts.tzinfo is None:
                from datetime import timezone as _tz
                ts = ts.replace(tzinfo=_tz.utc)
            summary = {
                "id": incident.id,
                "incident_type": incident.incident_type,
                "camera_name": incident.camera_name,
                "timestamp": ts.isoformat(),
                "created_at": ts.isoformat(),
                "people_count": incident.people_count,
                "person_count": incident.person_count,
                "vehicle_count": incident.vehicle_count,
                "confidence": incident.confidence,
                "alert_sent": incident.alert_sent,
                "alert_status": incident.alert_status,
                "screenshot_path": incident.screenshot_path,
                "screenshot_filename": filename,
                "evidence_url": f"/evidence/{filename}",
                "video_source": incident.video_source,
                "source_video": incident.video_source,
                "status": incident.status,
                "reviewed_by": incident.reviewed_by,
                "review_note": incident.review_note,
                "details": incident.details,
            }
            with self._state_lock:
                self._last_alert = summary
            if self._on_incident_callback is not None:
                try:
                    self._on_incident_callback(summary)
                except Exception:
                    pass
            return summary
        finally:
            db.close()

    def send_test_alert(self) -> dict[str, object]:
        """Trigger an immediate test incident alert with a snapshot."""
        with self._state_lock:
            frame = self._latest_frame.copy() if self._latest_frame is not None else None
            source_label = self._source_label if self._running else "Camera 01 — Console Test"
            people_count = self._people_count
            vehicle_count = self._vehicle_count

        if frame is None:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            frame[:] = (24, 24, 27)
            now_txt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(
                frame,
                "NetraAI - SYSTEM TEST ALERT",
                (44, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Operator alert channel verified at {now_txt}",
                (44, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (161, 161, 170),
                1,
                cv2.LINE_AA,
            )

        summary = self._record_incident(
            annotated_frame=frame,
            incident_type="test_alert",
            cooldown_key="test_alert",
            people_count=people_count,
            vehicle_count=vehicle_count,
            video_source=source_label,
            confidence=1.0,
            details="Manual test alert triggered from NetraAI console",
            bypass_cooldown=True,
        )
        return summary or {}

    def _process_and_publish_frame(
        self,
        *,
        gen: int,
        frame: np.ndarray,
        fps: float,
        display_label: str,
        models: tuple[YOLO, YOLO | None, YOLO | None, YOLO | None],
        state: DetectionState,
    ) -> None:
        """Run YOLO detectors on one frame, update MJPEG buffers, and record incidents."""
        general_model, fire_model, accident_model, flood_model = models
        with self._state_lock:
            crowd_threshold = self._crowd_threshold
            enable_fire = self._enable_fire
            enable_crowd = self._enable_crowd
            enable_accident = self._enable_accident
            enable_flood = self._enable_flood

        analysis: FrameAnalysis = analyze_frame(
            frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=fps,
            crowd_threshold=crowd_threshold,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label=display_label,
            state=state,
            enable_crowd=enable_crowd,
            enable_fire=enable_fire,
            enable_accident=enable_accident,
            enable_flood=enable_flood,
            draw_hud=False,
        )

        annotated = analysis.annotated
        ok_jpg, buf = cv2.imencode(
            ".jpg",
            annotated,
            [int(cv2.IMWRITE_JPEG_QUALITY), 80],
        )
        if ok_jpg:
            with self._state_lock:
                if gen == self._generation:
                    self._latest_jpeg = buf.tobytes()
                    self._latest_frame = annotated.copy()
                    self._fps = fps
                    self._people_count = analysis.people_count
                    self._vehicle_count = analysis.vehicle_count
                    self._flood_risk = analysis.flood_prob
                    self._frame_seq += 1

        if analysis.is_crowd:
            self._record_incident(
                annotated_frame=annotated,
                incident_type="crowd",
                cooldown_key="crowd",
                people_count=analysis.people_count,
                vehicle_count=analysis.vehicle_count,
                video_source=display_label,
                details=f"Threshold {crowd_threshold} exceeded; vehicles=[{analysis.vehicle_summary}]",
            )

        if analysis.fire_confirmed:
            self._record_incident(
                annotated_frame=annotated,
                incident_type=analysis.fire_type,
                cooldown_key="fire_smoke",
                people_count=analysis.people_count,
                vehicle_count=analysis.vehicle_count,
                video_source=display_label,
                confidence=round(analysis.max_fire_conf, 4),
                details=f"Detected {analysis.fire_details}; vehicles=[{analysis.vehicle_summary}]",
            )

        if analysis.accident_confirmed:
            self._record_incident(
                annotated_frame=annotated,
                incident_type="accident",
                cooldown_key="accident",
                people_count=analysis.people_count,
                vehicle_count=analysis.vehicle_count,
                video_source=display_label,
                confidence=round(analysis.max_accident_conf, 4),
                details=f"Detected {analysis.accident_boxes} accident region(s); vehicles=[{analysis.vehicle_summary}]",
            )

        if analysis.flood_confirmed:
            self._record_incident(
                annotated_frame=annotated,
                incident_type="flood",
                cooldown_key="flood",
                people_count=analysis.people_count,
                vehicle_count=analysis.vehicle_count,
                video_source=display_label,
                confidence=round(analysis.flood_prob, 4),
                details=f"Flood scene probability {analysis.flood_prob:.1%} confirmed over {analysis.flood_streak} frames",
            )

    def _run_mobile_loop(self, gen: int, display_label: str) -> None:
        """Process pushed frames from the mobile app's Act as CCTV camera mode."""
        try:
            models = self._ensure_models()
            if self._stop_event.is_set() or self._shutdown_event.is_set():
                return

            with self._state_lock:
                if gen != self._generation:
                    return
                self._starting = False
                self._running = True

            state = DetectionState()
            prev_time = time.perf_counter()
            fps = 0.0

            while not self._stop_event.is_set() and not self._shutdown_event.is_set():
                self._mobile_frame_event.wait(timeout=0.5)
                self._mobile_frame_event.clear()

                with self._state_lock:
                    if gen != self._generation:
                        break
                    frame = self._pending_mobile_bgr
                    self._pending_mobile_bgr = None
                    last_at = self._mobile_last_frame_at

                if frame is None:
                    if (time.monotonic() - last_at) > 20.0:
                        break
                    continue

                now = time.perf_counter()
                dt = now - prev_time
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)
                prev_time = now

                self._process_and_publish_frame(
                    gen=gen,
                    frame=frame,
                    fps=fps,
                    display_label=display_label,
                    models=models,
                    state=state,
                )
        except Exception as exc:
            print(f"[WARNING] Mobile CCTV worker error: {exc}")
            with self._state_lock:
                if gen == self._generation:
                    self._last_error = str(exc)
        finally:
            with self._state_lock:
                if gen == self._generation:
                    self._running = False
                    self._starting = False
                    self._mobile_cctv_active = False
                    self._pending_mobile_bgr = None
                    self._source_label = "Idle"
                    self._fps = 0.0
                    self._people_count = 0
                    self._vehicle_count = 0
                    self._latest_jpeg = None
                    self._frame_seq += 1

    def _run_loop(
        self,
        gen: int,
        cv_source: int | str,
        reconnect_raw: str,
        display_label: str,
        is_live: bool,
        loop: bool,
    ) -> None:
        """Background worker that loads models, opens camera, and streams detections."""
        local_cap: cv2.VideoCapture | None = None
        try:
            models = self._ensure_models()
            if self._stop_event.is_set() or self._shutdown_event.is_set():
                return

            local_cap = open_video_capture(cv_source, reconnect_raw)
            if self._stop_event.is_set() or self._shutdown_event.is_set():
                return

            with self._state_lock:
                if gen != self._generation:
                    return
                self._cap = local_cap
                self._starting = False
                self._running = True

            state = DetectionState()
            prev_time = time.perf_counter()
            fps = 0.0

            while not self._stop_event.is_set() and not self._shutdown_event.is_set():
                with self._state_lock:
                    if gen != self._generation:
                        break
                    cap = self._cap
                if cap is None:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    if loop and not is_live:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    if is_live:
                        cap.release()
                        reconnected_cap, recovered_frame = reconnect_live_stream(
                            cv_source,
                            reconnect_raw,
                            max_retries=5,
                            delay_seconds=2.0,
                        )
                        if reconnected_cap is not None and recovered_frame is not None:
                            local_cap = reconnected_cap
                            with self._state_lock:
                                if gen != self._generation:
                                    reconnected_cap.release()
                                    break
                                self._cap = reconnected_cap
                            frame = recovered_frame
                        else:
                            with self._state_lock:
                                if gen == self._generation:
                                    self._last_error = (
                                        f"Lost connection to '{display_label}' after 5 reconnect attempts."
                                    )
                            break
                    else:
                        break

                now = time.perf_counter()
                dt = now - prev_time
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)
                prev_time = now

                self._process_and_publish_frame(
                    gen=gen,
                    frame=frame,
                    fps=fps,
                    display_label=display_label,
                    models=models,
                    state=state,
                )

                if not is_live:
                    time.sleep(0.03)
        except Exception as exc:
            print(f"[WARNING] Stream worker error for '{display_label}': {exc}")
            with self._state_lock:
                if gen == self._generation:
                    self._last_error = str(exc)
        finally:
            if local_cap is not None:
                try:
                    local_cap.release()
                except Exception:
                    pass
            with self._state_lock:
                if gen == self._generation:
                    self._cap = None
                    self._running = False
                    self._starting = False
                    self._mobile_cctv_active = False
                    self._source_label = "Idle"
                    self._fps = 0.0
                    self._people_count = 0
                    self._vehicle_count = 0
                    self._latest_jpeg = None
                    self._frame_seq += 1
