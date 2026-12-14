"""Configuration settings for the NetraAI surveillance detection pipeline."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw_path: str) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(raw_path)
    return path if path.is_absolute() else (BASE_DIR / path)


def _get_bool(key: str, default: bool) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Backend API
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

# Model paths
YOLO_MODEL_PATH: Path = _resolve_path(os.getenv("YOLO_MODEL_PATH", "models/yolov8n.pt"))
FIRE_MODEL_PATH: Path = _resolve_path(os.getenv("FIRE_MODEL_PATH", "models/fire.pt"))
ACCIDENT_MODEL_PATH: Path = _resolve_path(os.getenv("ACCIDENT_MODEL_PATH", "models/accident.pt"))
FLOOD_MODEL_PATH: Path = _resolve_path(os.getenv("FLOOD_MODEL_PATH", "models/flood.pt"))

# Detection thresholds & persistence
CROWD_THRESHOLD: int = int(os.getenv("CROWD_THRESHOLD", "7"))
YOLO_CONFIDENCE: float = float(os.getenv("YOLO_CONFIDENCE", "0.35"))
FIRE_CONFIDENCE: float = float(os.getenv("FIRE_CONFIDENCE", "0.50"))
FIRE_CONFIRM_FRAMES: int = int(os.getenv("FIRE_CONFIRM_FRAMES", "3"))
ACCIDENT_CONFIDENCE: float = float(
    os.getenv("ACCIDENT_CONF_THRESHOLD", os.getenv("ACCIDENT_CONFIDENCE", "0.80"))
)
ACCIDENT_CONFIRM_FRAMES: int = int(os.getenv("ACCIDENT_CONFIRM_FRAMES", "4"))
FLOOD_NOISE_FLOOR: float = float(os.getenv("FLOOD_NOISE_FLOOR", "0.40"))
FLOOD_CONFIDENCE: float = float(os.getenv("FLOOD_CONFIDENCE", "0.75"))
FLOOD_CONFIRM_FRAMES: int = int(os.getenv("FLOOD_CONFIRM_FRAMES", "5"))

# Alerting & cooldown
ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "30"))

# Storage & video defaults
INCIDENTS_DIR: Path = _resolve_path(os.getenv("INCIDENTS_DIR", "incidents"))
DEFAULT_VIDEO: str = os.getenv("DEFAULT_VIDEO", "test_videos/crowd.mp4")
SHOW_VIDEO_WINDOW: bool = _get_bool("SHOW_VIDEO_WINDOW", True)
STREAM_PUBLISH_ENABLED: bool = _get_bool("STREAM_PUBLISH_ENABLED", True)

# Monitored object classes from YOLOv8n (COCO)
PERSON_CLASS: str = "person"
VEHICLE_CLASSES: frozenset[str] = frozenset({"car", "bus", "truck", "motorcycle"})
MONITORED_CLASSES: frozenset[str] = frozenset({PERSON_CLASS}) | VEHICLE_CLASSES
