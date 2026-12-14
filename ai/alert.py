"""Cooldown tracking, alert dispatch, and backend logging for NetraAI."""

from datetime import datetime, timezone
import threading
import time

import cv2
import numpy as np
import requests

from ai import config


class IncidentCooldown:
    """Tracks per-incident cooldown windows to prevent duplicate alert spam."""

    def __init__(self, cooldown_seconds: int = config.ALERT_COOLDOWN_SECONDS) -> None:
        self.cooldown_seconds = max(0, cooldown_seconds)
        self._last_triggered: dict[str, float] = {}

    def remaining_seconds(self, incident_key: str) -> float:
        """Return remaining cooldown seconds for the given incident key, or 0.0 if ready."""
        key = incident_key.strip().lower()
        last = self._last_triggered.get(key)
        if last is None:
            return 0.0
        elapsed = time.monotonic() - last
        return max(0.0, self.cooldown_seconds - elapsed)

    def can_trigger(self, incident_key: str) -> bool:
        """Return True if enough time has passed since the last trigger for this key."""
        return self.remaining_seconds(incident_key) <= 0.0

    def mark_triggered(self, incident_key: str) -> None:
        """Record the current monotonic timestamp for the given incident key."""
        self._last_triggered[incident_key.strip().lower()] = time.monotonic()


class AlertManager:
    """Coordinates cooldown-gated incident alerts across WebSocket and console."""

    def __init__(self, cooldown_seconds: int = config.ALERT_COOLDOWN_SECONDS) -> None:
        self.cooldown = IncidentCooldown(cooldown_seconds=cooldown_seconds)

    def can_trigger(self, incident_key: str) -> bool:
        """Return True if the cooldown window for incident_key has elapsed."""
        return self.cooldown.can_trigger(incident_key)

    def dispatch_alert(
        self,
        incident_type: str,
        people_count: int,
        vehicle_count: int,
        video_source: str,
        confidence: float | None = None,
        screenshot_path: str | None = None,
        cooldown_key: str | None = None,
        bypass_cooldown: bool = False,
    ) -> tuple[bool, str]:
        """Gate an incident alert via cooldown and return (dispatched, status_label)."""
        key = cooldown_key or incident_type
        if not bypass_cooldown:
            if not self.cooldown.can_trigger(key):
                return False, "cooldown"
            self.cooldown.mark_triggered(key)

        conf_str = f" conf={confidence:.0%}" if confidence is not None else ""
        print(
            f"[NetraAI ALERT] type={incident_type.upper()} source='{video_source}' "
            f"people={people_count} vehicles={vehicle_count}{conf_str} "
            f"evidence={screenshot_path or 'none'}"
        )
        return True, "dispatched"


def log_incident_to_api(
    incident_type: str,
    people_count: int,
    vehicle_count: int,
    alert_sent: bool,
    alert_status: str,
    screenshot_path: str,
    video_source: str,
    confidence: float | None = None,
    details: str | None = None,
) -> bool:
    """POST the incident metadata to the NetraAI FastAPI backend database."""
    endpoint = f"{config.API_BASE_URL}/api/incidents"
    payload = {
        "incident_type": incident_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "people_count": people_count,
        "person_count": people_count,
        "vehicle_count": vehicle_count,
        "confidence": confidence,
        "alert_sent": alert_sent,
        "alert_status": alert_status,
        "screenshot_path": screenshot_path.replace("\\", "/"),
        "video_source": video_source,
        "camera_name": video_source,
        "details": details,
    }

    try:
        response = requests.post(endpoint, json=payload, timeout=5)
        if response.status_code in (200, 201):
            return True
        print(
            f"[WARNING] Backend returned HTTP {response.status_code} when logging incident: "
            f"{response.text}"
        )
        return False
    except requests.RequestException as exc:
        print(f"[WARNING] Could not reach backend API at {endpoint}: {exc}")
        return False


class LiveStreamPublisher:
    """Non-blocking background publisher that relays annotated CCTV frames to NetraAI."""

    def __init__(self, enabled: bool = config.STREAM_PUBLISH_ENABLED, min_interval: float = 0.15) -> None:
        self.enabled = enabled
        self.min_interval = min_interval
        self._endpoint = f"{config.API_BASE_URL}/api/stream/frame"
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_source: str = ""
        self._last_submit = 0.0
        self._stop_event = threading.Event()
        self._notify = threading.Event()
        self._thread: threading.Thread | None = None

        if self.enabled:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def publish(self, frame: np.ndarray, source_label: str) -> None:
        """Encode and queue the latest annotated frame if the interval has elapsed."""
        if not self.enabled:
            return
        now = time.monotonic()
        if (now - self._last_submit) < self.min_interval:
            return
        self._last_submit = now

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            return

        with self._lock:
            self._latest_jpeg = buf.tobytes()
            self._latest_source = source_label
        self._notify.set()

    def _worker(self) -> None:
        """Send queued frames to the FastAPI backend without blocking inference."""
        session = requests.Session()
        while not self._stop_event.is_set():
            if not self._notify.wait(timeout=0.5):
                continue
            self._notify.clear()

            with self._lock:
                payload = self._latest_jpeg
                source_label = self._latest_source
                self._latest_jpeg = None

            if not payload:
                continue

            try:
                session.post(
                    self._endpoint,
                    data=payload,
                    headers={
                        "Content-Type": "image/jpeg",
                        "X-Video-Source": source_label,
                    },
                    timeout=1.5,
                )
            except requests.RequestException:
                pass

    def close(self) -> None:
        """Stop the background publisher thread cleanly."""
        self._stop_event.set()
        self._notify.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
