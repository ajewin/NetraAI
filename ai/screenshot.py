"""Evidence screenshot capture utilities for surveillance incidents."""

from datetime import datetime, timezone
from pathlib import Path
import re

import cv2
import numpy as np

from ai import config


def _sanitize_label(label: str) -> str:
    """Convert an incident label into a filesystem-safe lowercase token."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip().lower())
    return cleaned.strip("_") or "incident"


def save_evidence_screenshot(
    frame: np.ndarray,
    incident_type: str,
    output_dir: Path | None = None,
) -> Path:
    """Save an annotated video frame to the incidents directory with a timestamped name.

    Returns the saved file path (relative to project root when possible).
    """
    target_dir = output_dir or config.INCIDENTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    safe_type = _sanitize_label(incident_type)
    filename = f"{safe_type}_{timestamp_str}.jpg"
    file_path = target_dir / filename

    success = cv2.imwrite(
        str(file_path),
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    if not success:
        raise RuntimeError(f"Failed to write evidence screenshot to {file_path}")

    try:
        return file_path.relative_to(config.BASE_DIR)
    except ValueError:
        return file_path
