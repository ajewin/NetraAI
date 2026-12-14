"""Real-time CCTV, RTSP & webcam AI incident detection pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import time

# Configure fast 5s RTSP/FFMPEG timeout before importing/opening cv2 streams
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

import cv2
import numpy as np
from ultralytics import YOLO

from ai import config
from ai.alert import (
    IncidentCooldown,
    LiveStreamPublisher,
    log_incident_to_api,
)
from ai.screenshot import save_evidence_screenshot

# BGR color palette for OpenCV annotations
COLOR_PERSON = (0, 220, 120)
COLOR_CROWD = (0, 80, 255)
COLOR_VEHICLE = (255, 190, 0)
COLOR_FIRE = (0, 50, 255)
COLOR_SMOKE = (0, 165, 255)
COLOR_ACCIDENT = (40, 40, 255)
COLOR_FLOOD = (255, 160, 0)
COLOR_HUD_BG = (18, 22, 30)
COLOR_TEXT = (240, 244, 248)
COLOR_MUTED = (165, 175, 190)

STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the detection script."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Incident Surveillance System (Crowd, Vehicles, Fire/Smoke, Accident, Flood)"
    )
    parser.add_argument(
        "--video",
        type=str,
        default=config.DEFAULT_VIDEO,
        help="Video file path, webcam index (e.g. 0), or RTSP/HTTP CCTV stream URL.",
    )
    parser.add_argument(
        "--crowd-threshold",
        type=int,
        default=config.CROWD_THRESHOLD,
        help=f"Minimum people count to trigger a crowd incident (default: {config.CROWD_THRESHOLD}).",
    )
    parser.add_argument(
        "--fire-conf",
        type=float,
        default=config.FIRE_CONFIDENCE,
        help=f"Confidence threshold for fire/smoke detections (default: {config.FIRE_CONFIDENCE}).",
    )
    parser.add_argument(
        "--accident-conf",
        type=float,
        default=config.ACCIDENT_CONFIDENCE,
        help=f"Confidence threshold for accident detections (default: {config.ACCIDENT_CONFIDENCE}).",
    )
    parser.add_argument(
        "--flood-conf",
        type=float,
        default=config.FLOOD_CONFIDENCE,
        help=f"Probability threshold for flood classification (default: {config.FLOOD_CONFIDENCE}).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=config.ALERT_COOLDOWN_SECONDS,
        help=f"Per-incident cooldown in seconds (default: {config.ALERT_COOLDOWN_SECONDS}).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop recorded video files continuously for CCTV demo monitoring.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening the OpenCV preview window.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable publishing live annotated CCTV frames to the web dashboard.",
    )
    return parser.parse_args()


def resolve_video_source(video_arg: str) -> tuple[int | str, str, bool]:
    """Convert CLI --video argument into (cv2_source, display_label, is_live_stream)."""
    stripped = video_arg.strip()
    if stripped.isdigit():
        cam_index = int(stripped)
        return cam_index, f"Webcam ({cam_index})", True

    lowered = stripped.lower()
    if lowered.startswith(("rtsp://", "rtsps://")):
        return stripped, "Live RTSP CCTV", True

    if lowered.startswith(("http://", "https://")):
        return stripped, "Live IP Cam", True

    video_path = Path(stripped)
    if not video_path.is_absolute():
        candidate = config.BASE_DIR / video_path
        if candidate.exists():
            video_path = candidate

    if not video_path.exists():
        available = sorted(
            p.name for p in (config.BASE_DIR / "test_videos").glob("*.mp4")
        )
        hint = f" Available clips in test_videos/: {', '.join(available)}." if available else ""
        raise FileNotFoundError(
            f"Video source not found: '{video_arg}'.{hint} "
            "Provide an existing video file path, '0' for webcam, or a real RTSP/HTTP URL."
        )
    return str(video_path), video_path.name, False


def _is_placeholder_rtsp(url: str) -> bool:
    """Detect unmodified documentation example RTSP URLs."""
    lowered = url.lower()
    return "username:password@192.168.1.100" in lowered or "user:pass@ip" in lowered


def _set_cv_log_silent(silent: bool) -> None:
    """Suppress noisy C++ OpenCV camera-probe logs during device checks."""
    try:
        level = (
            cv2.utils.logging.LOG_LEVEL_SILENT
            if silent
            else cv2.utils.logging.LOG_LEVEL_ERROR
        )
        cv2.utils.logging.setLogLevel(level)
    except Exception:
        pass


def open_video_capture(source: int | str, raw_arg: str) -> cv2.VideoCapture:
    """Open a video file, webcam, or RTSP/HTTP stream with clean diagnostics."""
    if isinstance(source, int):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        _set_cv_log_silent(True)
        try:
            for backend in backends:
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        return cap
                cap.release()
        finally:
            _set_cv_log_silent(False)

        available = sorted(p.name for p in (config.BASE_DIR / "test_videos").glob("*.mp4"))
        clips_msg = (
            f" Try one of the included test clips instead, e.g.:\n"
            f"  python -m ai.detect --video test_videos/{available[0]} --loop"
            if available
            else ""
        )
        raise RuntimeError(
            f"No working webcam found at camera index {source} on this PC.{clips_msg}"
        )

    if source.lower().startswith(STREAM_PREFIXES):
        if _is_placeholder_rtsp(source):
            raise RuntimeError(
                f"'{raw_arg}' is an example placeholder RTSP URL. "
                "Replace it with your real IP camera's RTSP URL (e.g. from your DVR/NVR or camera app)."
            )
        stream_backends = (
            [cv2.CAP_FFMPEG]
            if source.lower().startswith(("rtsp://", "rtsps://"))
            else [cv2.CAP_FFMPEG, cv2.CAP_ANY]
        )
        _set_cv_log_silent(True)
        try:
            for backend in stream_backends:
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    return cap
                cap.release()
        finally:
            _set_cv_log_silent(False)
        raise RuntimeError(
            f"Could not connect to live camera stream '{raw_arg}' within 5 seconds. "
            "Verify the camera IP, port, Wi-Fi/network connection, and stream path (e.g. /video)."
        )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: '{raw_arg}'.")
    return cap


def reconnect_live_stream(
    source: int | str,
    raw_arg: str,
    max_retries: int = 5,
    delay_seconds: float = 2.0,
) -> tuple[cv2.VideoCapture | None, np.ndarray | None]:
    """Attempt to reconnect a dropped live stream up to max_retries times."""
    for attempt in range(1, max_retries + 1):
        print(
            f"[WARNING] Live stream read failed. Reconnecting ({attempt}/{max_retries}) "
            f"in {delay_seconds:.0f}s..."
        )
        time.sleep(delay_seconds)
        try:
            new_cap = open_video_capture(source, raw_arg)
            ok, frame = new_cap.read()
            if ok and frame is not None:
                print(f"[INFO] Reconnected to live stream on attempt {attempt}/{max_retries}.")
                return new_cap, frame
            new_cap.release()
        except Exception as exc:
            print(f"[WARNING] Reconnect attempt {attempt}/{max_retries} failed: {exc}")
    return None, None


def _load_optional_model(model_path: Path, description: str) -> YOLO | None:
    """Load an optional custom YOLO model or log a warning if missing/corrupt."""
    if model_path.is_file():
        print(f"[INFO] Loading {description}: {model_path}")
        try:
            return YOLO(str(model_path))
        except Exception as exc:
            print(
                f"[WARNING] Failed to load {description} at '{model_path}': {exc}. "
                f"Continuing without {description} enabled."
            )
            return None
    print(
        f"[WARNING] {description.capitalize()} not found at '{model_path}'. "
        f"Continuing without {description} enabled."
    )
    return None


def load_models() -> tuple[YOLO, YOLO | None, YOLO | None, YOLO | None]:
    """Load YOLOv8n general detector and optional fire, accident, and flood models."""
    config.YOLO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Loading general object detector: {config.YOLO_MODEL_PATH}")
    general_model = YOLO(str(config.YOLO_MODEL_PATH))

    fire_model = _load_optional_model(config.FIRE_MODEL_PATH, "custom fire/smoke detector")
    accident_model = _load_optional_model(config.ACCIDENT_MODEL_PATH, "custom accident detector")
    flood_model = _load_optional_model(config.FLOOD_MODEL_PATH, "custom flood classifier")
    return general_model, fire_model, accident_model, flood_model


def draw_labeled_box(
    frame: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a clean bounding box with a filled label header."""
    x1, y1, x2, y2 = box_xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1
    )
    label_y1 = max(0, y1 - text_h - baseline - 6)
    cv2.rectangle(
        frame,
        (x1, label_y1),
        (x1 + text_w + 8, y1),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, max(text_h + 2, y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_hud_overlay(
    frame: np.ndarray,
    fps: float,
    people_count: int,
    crowd_threshold: int,
    vehicle_count: int,
    fire_active: bool,
    accident_active: bool,
    flood_active: bool,
    flood_prob: float,
    active_banner: str | None,
    source_label: str,
) -> None:
    """Render live surveillance metrics and alert status onto the frame."""
    overlay = frame.copy()
    panel_w = min(490, frame.shape[1] - 20)
    panel_h = 152 if active_banner else 128
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

    crowd_color = COLOR_CROWD if people_count >= crowd_threshold else COLOR_PERSON
    display_src = source_label if len(source_label) <= 38 else "..." + source_label[-35:]

    cv2.putText(
        frame,
        f"Source: {display_src}",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:5.1f}  |  Vehicles: {vehicle_count}  |  Flood Risk: {flood_prob:.0%}",
        (24, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        COLOR_FLOOD if flood_prob >= config.FLOOD_CONFIDENCE else COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"People: {people_count} / {crowd_threshold} (Crowd Limit)",
        (24, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        crowd_color,
        2 if people_count >= crowd_threshold else 1,
        cv2.LINE_AA,
    )

    model_flags = [
        f"Fire:{'ON' if fire_active else 'OFF'}",
        f"Accident:{'ON' if accident_active else 'OFF'}",
        f"Flood:{'ON' if flood_active else 'OFF'}",
    ]
    cv2.putText(
        frame,
        "Models | " + "  ".join(model_flags),
        (24, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        COLOR_PERSON if (fire_active or accident_active or flood_active) else COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )

    if active_banner:
        cv2.putText(
            frame,
            active_banner,
            (24, 134),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (0, 90, 255),
            2,
            cv2.LINE_AA,
        )


def handle_incident_trigger(
    annotated_frame: np.ndarray,
    incident_type: str,
    cooldown_key: str,
    cooldown: IncidentCooldown,
    people_count: int,
    vehicle_count: int,
    video_source: str,
    confidence: float | None = None,
    details: str | None = None,
) -> bool:
    """Capture evidence, send push alert, and log to backend if cooldown has elapsed."""
    if not cooldown.can_trigger(cooldown_key):
        return False

    cooldown.mark_triggered(cooldown_key)
    saved_path = save_evidence_screenshot(annotated_frame, incident_type)
    screenshot_str = str(saved_path).replace("\\", "/")

    logged = log_incident_to_api(
        incident_type=incident_type,
        people_count=people_count,
        vehicle_count=vehicle_count,
        alert_sent=True,
        alert_status="dispatched",
        screenshot_path=screenshot_str,
        video_source=video_source,
        confidence=confidence,
        details=details,
    )

    print(
        f"[INCIDENT] type={incident_type} people={people_count} vehicles={vehicle_count} "
        f"db_logged={logged} evidence={screenshot_str}"
    )
    return True


def _extract_flood_probability(flood_result) -> float:
    """Return the predicted probability for the flooded class from a YOLOv8-cls result."""
    probs = getattr(flood_result, "probs", None)
    if probs is None:
        return 0.0
    names = flood_result.names or {}
    data = probs.data.tolist()
    for idx, name in names.items():
        lowered = str(name).strip().lower()
        if "flood" in lowered and "non" not in lowered and "normal" not in lowered:
            if 0 <= int(idx) < len(data):
                return float(data[int(idx)])
    return 0.0


@dataclass
class DetectionState:
    """Temporal streak counters across consecutive frames."""

    fire_streak: int = 0
    accident_streak: int = 0
    flood_streak: int = 0


@dataclass
class FrameAnalysis:
    """Detection outputs and annotated frame for a single processed video frame."""

    annotated: np.ndarray
    people_count: int = 0
    vehicle_count: int = 0
    vehicle_summary: str = "none"
    is_crowd: bool = False
    fire_confirmed: bool = False
    fire_type: str = "fire"
    fire_details: str = ""
    max_fire_conf: float = 0.0
    accident_confirmed: bool = False
    accident_boxes: int = 0
    max_accident_conf: float = 0.0
    flood_confirmed: bool = False
    flood_prob: float = 0.0
    flood_streak: int = 0


def _box_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union (IoU) between two xyxy bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0 else 0.0


def _accident_matches_vehicle(
    acc_box: tuple[int, int, int, int],
    vehicle_boxes: list[tuple[int, int, int, int]],
    min_iou: float = 0.05,
) -> bool:
    """Return True only if an accident box overlaps or is proximate to a detected vehicle."""
    if not vehicle_boxes:
        return False

    ax1, ay1, ax2, ay2 = acc_box
    acx = (ax1 + ax2) / 2.0
    acy = (ay1 + ay2) / 2.0
    a_diag = float(np.hypot(ax2 - ax1, ay2 - ay1))

    for vbox in vehicle_boxes:
        if _box_iou(acc_box, vbox) > min_iou:
            return True
        vx1, vy1, vx2, vy2 = vbox
        vcx = (vx1 + vx2) / 2.0
        vcy = (vy1 + vy2) / 2.0
        if (vx1 <= acx <= vx2 and vy1 <= acy <= vy2) or (ax1 <= vcx <= ax2 and ay1 <= vcy <= ay2):
            return True
        v_diag = float(np.hypot(vx2 - vx1, vy2 - vy1))
        center_dist = float(np.hypot(acx - vcx, acy - vcy))
        if center_dist <= 0.45 * (a_diag + v_diag):
            return True
    return False


def _should_suppress_flood(
    frame: np.ndarray,
    person_boxes: list[tuple[tuple[int, int, int, int], float]],
) -> bool:
    """Suppress flood scoring when a close-up person or heavy window glare dominates."""
    h, w = frame.shape[:2]
    frame_area = float(max(1, h * w))

    # 1. Close-up person/upper-body filling the webcam frame
    for (x1, y1, x2, y2), _conf in person_boxes:
        box_area = float(max(0, x2 - x1) * max(0, y2 - y1))
        if (box_area / frame_area) >= 0.35:
            return True

    # 2. Bright blown-out window/reflection glare dominating the scene
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bright_ratio = float(np.mean(gray >= 235))
    if bright_ratio >= 0.35:
        return True

    return False


def analyze_frame(
    frame: np.ndarray,
    general_model: YOLO,
    fire_model: YOLO | None,
    accident_model: YOLO | None,
    flood_model: YOLO | None,
    *,
    fps: float,
    crowd_threshold: int,
    fire_conf: float,
    accident_conf: float,
    flood_conf: float,
    source_label: str,
    state: DetectionState,
    enable_crowd: bool = True,
    enable_fire: bool = True,
    enable_accident: bool = True,
    enable_flood: bool = True,
    draw_hud: bool = True,
) -> FrameAnalysis:
    """Run all enabled YOLO detectors on a single frame and render HUD/boxes."""
    annotated = frame.copy()
    people_count = 0
    vehicle_count = 0
    vehicle_breakdown: Counter[str] = Counter()
    person_boxes: list[tuple[tuple[int, int, int, int], float]] = []
    vehicle_boxes: list[tuple[int, int, int, int]] = []

    results = general_model.predict(
        frame,
        conf=config.YOLO_CONFIDENCE,
        verbose=False,
    )
    if results:
        result = results[0]
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = str(names.get(cls_id, cls_id)).lower()
            if cls_name not in config.MONITORED_CLASSES:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if cls_name == config.PERSON_CLASS:
                people_count += 1
                person_boxes.append(((x1, y1, x2, y2), conf))
            elif cls_name in config.VEHICLE_CLASSES:
                vehicle_count += 1
                vehicle_breakdown[cls_name] += 1
                vehicle_boxes.append((x1, y1, x2, y2))
                draw_labeled_box(
                    annotated,
                    (x1, y1, x2, y2),
                    f"{cls_name} {conf:.2f}",
                    COLOR_VEHICLE,
                )

    is_crowd = enable_crowd and (people_count >= crowd_threshold)
    person_color = COLOR_CROWD if is_crowd else COLOR_PERSON
    for coords, conf in person_boxes:
        draw_labeled_box(annotated, coords, f"person {conf:.2f}", person_color)

    fire_detected_types: set[str] = set()
    max_fire_conf = 0.0
    if enable_fire and fire_model is not None:
        fire_results = fire_model.predict(frame, conf=fire_conf, verbose=False)
        if fire_results:
            fire_res = fire_results[0]
            fire_names = fire_res.names
            for box in fire_res.boxes:
                cls_id = int(box.cls[0])
                raw_name = str(fire_names.get(cls_id, "fire")).lower()
                conf = float(box.conf[0])
                if conf < fire_conf:
                    continue

                label_type = "smoke" if "smoke" in raw_name else "fire"
                fire_detected_types.add(label_type)
                max_fire_conf = max(max_fire_conf, conf)

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                box_color = COLOR_SMOKE if label_type == "smoke" else COLOR_FIRE
                draw_labeled_box(
                    annotated,
                    (x1, y1, x2, y2),
                    f"{raw_name} {conf:.2f}",
                    box_color,
                )
    state.fire_streak = (state.fire_streak + 1) if (enable_fire and fire_detected_types) else 0
    fire_confirmed = enable_fire and (state.fire_streak >= config.FIRE_CONFIRM_FRAMES)

    # Accident requires >=1 vehicle in frame AND box overlap/proximity with a vehicle
    accident_detected = False
    max_accident_conf = 0.0
    accident_boxes = 0
    if enable_accident and accident_model is not None and vehicle_boxes:
        acc_results = accident_model.predict(frame, conf=accident_conf, verbose=False)
        if acc_results:
            acc_res = acc_results[0]
            acc_names = acc_res.names
            for box in acc_res.boxes:
                cls_id = int(box.cls[0])
                raw_name = str(acc_names.get(cls_id, "accident")).strip().lower()
                if "non" in raw_name:
                    continue
                conf = float(box.conf[0])
                if conf < accident_conf:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                if not _accident_matches_vehicle((x1, y1, x2, y2), vehicle_boxes):
                    continue

                accident_detected = True
                accident_boxes += 1
                max_accident_conf = max(max_accident_conf, conf)
                draw_labeled_box(
                    annotated,
                    (x1, y1, x2, y2),
                    f"ACCIDENT {conf:.2f}",
                    COLOR_ACCIDENT,
                )
    state.accident_streak = (
        (state.accident_streak + 1) if (enable_accident and accident_detected) else 0
    )
    accident_confirmed = enable_accident and (
        state.accident_streak >= config.ACCIDENT_CONFIRM_FRAMES
    )

    flood_prob = 0.0
    flood_confirmed = False
    if enable_flood and flood_model is not None:
        if _should_suppress_flood(frame, person_boxes):
            state.flood_streak = 0
        else:
            # Restrict flood classification to the bottom 50% ground/floor region
            h = frame.shape[0]
            flood_roi = frame[h // 2 :, :]
            if flood_roi.size > 0:
                flood_results = flood_model.predict(flood_roi, verbose=False)
                if flood_results:
                    raw_flood_prob = _extract_flood_probability(flood_results[0])
                    flood_prob = (
                        raw_flood_prob if raw_flood_prob >= config.FLOOD_NOISE_FLOOR else 0.0
                    )
                    state.flood_streak = (
                        state.flood_streak + 1 if flood_prob >= flood_conf else 0
                    )
                    if state.flood_streak >= config.FLOOD_CONFIRM_FRAMES:
                        flood_confirmed = True
                        fh, fw = annotated.shape[:2]
                        cv2.rectangle(annotated, (4, fh // 2), (fw - 4, fh - 4), COLOR_FLOOD, 4)
    else:
        state.flood_streak = 0

    if draw_hud:
        banners: list[str] = []
        if fire_confirmed:
            banners.append("FIRE/SMOKE")
        if accident_confirmed:
            banners.append("ACCIDENT")
        if flood_confirmed:
            banners.append(f"FLOOD ({flood_prob:.0%})")
        if is_crowd:
            banners.append("CROWD")
        active_banner = "ALERT: " + " + ".join(banners) if banners else None

        draw_hud_overlay(
            annotated,
            fps=fps,
            people_count=people_count,
            crowd_threshold=crowd_threshold,
            vehicle_count=vehicle_count,
            fire_active=(enable_fire and fire_model is not None),
            accident_active=(enable_accident and accident_model is not None),
            flood_active=(enable_flood and flood_model is not None),
            flood_prob=flood_prob,
            active_banner=active_banner,
            source_label=source_label,
        )

    vehicle_summary = (
        ", ".join(f"{k}:{v}" for k, v in sorted(vehicle_breakdown.items()))
        if vehicle_breakdown
        else "none"
    )
    if fire_detected_types == {"fire", "smoke"}:
        fire_type = "fire/smoke"
    elif fire_detected_types:
        fire_type = next(iter(fire_detected_types))
    else:
        fire_type = "fire"

    return FrameAnalysis(
        annotated=annotated,
        people_count=people_count,
        vehicle_count=vehicle_count,
        vehicle_summary=vehicle_summary,
        is_crowd=is_crowd,
        fire_confirmed=fire_confirmed,
        fire_type=fire_type,
        fire_details=", ".join(sorted(fire_detected_types)),
        max_fire_conf=max_fire_conf,
        accident_confirmed=accident_confirmed,
        accident_boxes=accident_boxes,
        max_accident_conf=max_accident_conf,
        flood_confirmed=flood_confirmed,
        flood_prob=flood_prob,
        flood_streak=state.flood_streak,
    )


def process_stream(args: argparse.Namespace) -> None:
    """Run the real-time frame capture, detection, HUD rendering, and alerting loop."""
    source, source_label, is_live_stream = resolve_video_source(args.video)
    cap = open_video_capture(source, args.video)
    try:
        general_model, fire_model, accident_model, flood_model = load_models()
    except Exception:
        cap.release()
        raise

    cooldown = IncidentCooldown(cooldown_seconds=args.cooldown)
    stream_publisher = LiveStreamPublisher(
        enabled=(config.STREAM_PUBLISH_ENABLED and not args.no_stream)
    )

    show_window = config.SHOW_VIDEO_WINDOW and not args.no_display
    prev_time = time.perf_counter()
    fps = 0.0
    frame_count = 0
    state = DetectionState()

    print(
        f"[INFO] Starting surveillance on '{source_label}' "
        f"(crowd>={args.crowd_threshold}, fire>={args.fire_conf:.2f}, "
        f"accident>={args.accident_conf:.2f}, flood>={args.flood_conf:.2f}, "
        f"cooldown={args.cooldown}s)"
    )
    if show_window:
        print("[INFO] Press 'q' or 'ESC' in the video window to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if args.loop and not is_live_stream:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if is_live_stream:
                    cap.release()
                    reconnected_cap, recovered_frame = reconnect_live_stream(
                        source,
                        args.video,
                        max_retries=5,
                        delay_seconds=2.0,
                    )
                    if reconnected_cap is not None and recovered_frame is not None:
                        cap = reconnected_cap
                        frame = recovered_frame
                    else:
                        print("[ERROR] Live stream lost after 5 reconnect attempts. Exiting.")
                        break
                else:
                    print("[INFO] End of video stream reached.")
                    break

            frame_count += 1
            now = time.perf_counter()
            dt = now - prev_time
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)
            prev_time = now

            analysis = analyze_frame(
                frame,
                general_model,
                fire_model,
                accident_model,
                flood_model,
                fps=fps,
                crowd_threshold=args.crowd_threshold,
                fire_conf=args.fire_conf,
                accident_conf=args.accident_conf,
                flood_conf=args.flood_conf,
                source_label=source_label,
                state=state,
            )
            annotated = analysis.annotated

            if analysis.is_crowd:
                handle_incident_trigger(
                    annotated_frame=annotated,
                    incident_type="crowd",
                    cooldown_key="crowd",
                    cooldown=cooldown,
                    people_count=analysis.people_count,
                    vehicle_count=analysis.vehicle_count,
                    video_source=source_label,
                    details=f"Threshold {args.crowd_threshold} exceeded; vehicles=[{analysis.vehicle_summary}]",
                )

            if analysis.fire_confirmed:
                handle_incident_trigger(
                    annotated_frame=annotated,
                    incident_type=analysis.fire_type,
                    cooldown_key="fire_smoke",
                    cooldown=cooldown,
                    people_count=analysis.people_count,
                    vehicle_count=analysis.vehicle_count,
                    video_source=source_label,
                    confidence=round(analysis.max_fire_conf, 4),
                    details=f"Detected {analysis.fire_details}; vehicles=[{analysis.vehicle_summary}]",
                )

            if analysis.accident_confirmed:
                handle_incident_trigger(
                    annotated_frame=annotated,
                    incident_type="accident",
                    cooldown_key="accident",
                    cooldown=cooldown,
                    people_count=analysis.people_count,
                    vehicle_count=analysis.vehicle_count,
                    video_source=source_label,
                    confidence=round(analysis.max_accident_conf, 4),
                    details=f"Detected {analysis.accident_boxes} accident region(s); vehicles=[{analysis.vehicle_summary}]",
                )

            if analysis.flood_confirmed:
                handle_incident_trigger(
                    annotated_frame=annotated,
                    incident_type="flood",
                    cooldown_key="flood",
                    cooldown=cooldown,
                    people_count=analysis.people_count,
                    vehicle_count=analysis.vehicle_count,
                    video_source=source_label,
                    confidence=round(analysis.flood_prob, 4),
                    details=f"Flood scene probability {analysis.flood_prob:.1%} confirmed over {analysis.flood_streak} frames",
                )

            # 7. Relay annotated frame to live web dashboard + optional local OpenCV window
            stream_publisher.publish(annotated, source_label)

            if show_window:
                cv2.imshow("AI-Powered Incident Surveillance", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("[INFO] Quit signal received from user.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Surveillance interrupted by user.")
    finally:
        stream_publisher.close()
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        print(f"[INFO] Processed {frame_count} frames. Exiting cleanly.")


def main() -> int:
    """Entrypoint for the AI surveillance CLI."""
    args = parse_args()
    try:
        process_stream(args)
        return 0
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected surveillance failure: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
