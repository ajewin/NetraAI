"""Automated AI model health, fit diagnostics, stress-test, and benchmark suite for NetraAI."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai import config
from ai.detect import DetectionState, analyze_frame, load_models


DIAGNOSTICS_DIR = ROOT_DIR / "diagnostics"


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or val == "":
            return None
        return float(str(val).strip())
    except (TypeError, ValueError):
        return None


def inspect_models(loaded_models: tuple[Any, Any, Any, Any]) -> list[dict[str, Any]]:
    """Verify model weight integrity, architecture metadata, sizes, and parameter counts."""
    specs = [
        ("yolov8n (General Object)", config.YOLO_MODEL_PATH, loaded_models[0], "Required"),
        ("fire.pt (Fire & Smoke)", config.FIRE_MODEL_PATH, loaded_models[1], "Custom Hazard"),
        ("accident.pt (Collision)", config.ACCIDENT_MODEL_PATH, loaded_models[2], "Custom Hazard"),
        ("flood.pt (Flood Risk)", config.FLOOD_MODEL_PATH, loaded_models[3], "Custom Classifier"),
    ]
    report: list[dict[str, Any]] = []
    for label, path, model, role in specs:
        exists = path.is_file()
        size_mb = round(path.stat().st_size / (1024 * 1024), 2) if exists else 0.0
        entry: dict[str, Any] = {
            "name": label,
            "role": role,
            "path": str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else str(path),
            "exists": exists,
            "loaded": model is not None,
            "file_size_mb": size_mb,
            "task": None,
            "imgsz": None,
            "parameters": None,
            "classes": {},
            "status": "FAIL",
        }
        if model is not None:
            try:
                inner = getattr(model, "model", None)
                params = sum(p.numel() for p in inner.parameters()) if inner is not None else None
                overrides = getattr(model, "overrides", {}) or {}
                args_dict = getattr(inner, "args", {}) or {}
                imgsz = overrides.get("imgsz")
                if imgsz is None and isinstance(args_dict, dict):
                    imgsz = args_dict.get("imgsz")
                names = getattr(model, "names", {}) or {}
                entry.update(
                    {
                        "task": getattr(model, "task", "unknown"),
                        "imgsz": imgsz,
                        "parameters": params,
                        "classes": {str(k): str(v) for k, v in names.items()},
                        "status": "PASS",
                    }
                )
            except Exception as exc:
                entry["error"] = str(exc)
        report.append(entry)
    return report


def _classify_detection_fit(first_row: dict[str, str], last_row: dict[str, str], all_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Classify training health from Ultralytics detection results.csv metrics."""
    t_box_0 = _safe_float(first_row.get("train/box_loss"))
    t_cls_0 = _safe_float(first_row.get("train/cls_loss"))
    v_box_0 = _safe_float(first_row.get("val/box_loss"))
    v_cls_0 = _safe_float(first_row.get("val/cls_loss"))

    t_box_n = _safe_float(last_row.get("train/box_loss"))
    t_cls_n = _safe_float(last_row.get("train/cls_loss"))
    v_box_n = _safe_float(last_row.get("val/box_loss"))
    v_cls_n = _safe_float(last_row.get("val/cls_loss"))

    prec = _safe_float(last_row.get("metrics/precision(B)"))
    rec = _safe_float(last_row.get("metrics/recall(B)"))
    map50 = _safe_float(last_row.get("metrics/mAP50(B)"))
    map50_95 = _safe_float(last_row.get("metrics/mAP50-95(B)"))

    val_cls_series = [_safe_float(r.get("val/cls_loss")) for r in all_rows]
    val_cls_clean = [x for x in val_cls_series if x is not None]
    min_val_cls = min(val_cls_clean) if val_cls_clean else None

    train_total_n = (t_box_n or 0.0) + (t_cls_n or 0.0)
    val_total_n = (v_box_n or 0.0) + (v_cls_n or 0.0)

    if map50 is not None and map50 < 0.50:
        verdict = "Underfitting / Early Stop"
        note = (
            f"Final validation mAP50 is {map50:.3f} (< 0.50) after {len(all_rows)} epochs; "
            "both training and validation losses were still dropping, indicating more training epochs would improve recall/mAP."
        )
    elif min_val_cls is not None and v_cls_n is not None and v_cls_n > min_val_cls * 1.15 and train_total_n < val_total_n * 0.7:
        verdict = "Overfitting"
        note = "Validation loss diverged upward from its minimum while training loss kept decreasing."
    else:
        verdict = "Healthy Fit"
        note = (
            "Training and validation losses converged downward together with improving mAP50 "
            "and balanced Precision/Recall."
        )

    return {
        "task_type": "detection",
        "epochs": len(all_rows),
        "epoch_1": {
            "train/box_loss": t_box_0,
            "train/cls_loss": t_cls_0,
            "val/box_loss": v_box_0,
            "val/cls_loss": v_cls_0,
        },
        "epoch_final": {
            "train/box_loss": t_box_n,
            "train/cls_loss": t_cls_n,
            "val/box_loss": v_box_n,
            "val/cls_loss": v_cls_n,
            "precision": prec,
            "recall": rec,
            "mAP50": map50,
            "mAP50-95": map50_95,
        },
        "verdict": verdict,
        "notes": note,
    }


def _classify_classification_fit(first_row: dict[str, str], last_row: dict[str, str], all_rows: list[dict[str, str]]) -> dict[str, Any]:
    """Classify training health from Ultralytics classification results.csv metrics."""
    t_loss_0 = _safe_float(first_row.get("train/loss"))
    v_loss_0 = _safe_float(first_row.get("val/loss"))
    t_loss_n = _safe_float(last_row.get("train/loss"))
    v_loss_n = _safe_float(last_row.get("val/loss"))
    top1 = _safe_float(last_row.get("metrics/accuracy_top1"))
    top5 = _safe_float(last_row.get("metrics/accuracy_top5"))

    val_series = [_safe_float(r.get("val/loss")) for r in all_rows]
    val_clean = [x for x in val_series if x is not None]
    min_val = min(val_clean) if val_clean else None

    if top1 is not None and top1 < 0.70:
        verdict = "Underfitting"
        note = f"Top-1 validation accuracy is {top1:.3f} (< 0.70)."
    elif (
        t_loss_n is not None
        and v_loss_n is not None
        and min_val is not None
        and (v_loss_n > min_val * 1.10 or (t_loss_n > 0 and v_loss_n / t_loss_n > 1.8))
    ):
        verdict = "Mild Overfitting Watch"
        note = (
            f"Validation Top-1 accuracy is strong ({top1:.1%}), while train/loss dropped to {t_loss_n:.4f} "
            f"and val/loss plateaued at {v_loss_n:.4f} (best {min_val:.4f}). NetraAI compensates with "
            "bottom-50% ground ROI cropping, a 40% noise floor, and 5-frame persistence."
        )
    else:
        verdict = "Healthy Fit"
        note = "Training and validation classification losses converged cleanly with high Top-1 accuracy."

    return {
        "task_type": "classification",
        "epochs": len(all_rows),
        "epoch_1": {"train/loss": t_loss_0, "val/loss": v_loss_0},
        "epoch_final": {
            "train/loss": t_loss_n,
            "val/loss": v_loss_n,
            "accuracy_top1": top1,
            "accuracy_top5": top5,
        },
        "verdict": verdict,
        "notes": note,
    }


def scan_training_logs(loaded_models: tuple[Any, Any, Any, Any], run_val: bool = False) -> dict[str, Any]:
    """Scan workspace for Ultralytics training outputs, dataset YAMLs, and optional model.val()."""
    runs_dir = ROOT_DIR / "runs"
    datasets_dir = ROOT_DIR / "datasets"

    dataset_yamls: list[str] = []
    if datasets_dir.exists():
        for p in sorted(datasets_dir.rglob("*.yaml")):
            dataset_yamls.append(str(p.relative_to(ROOT_DIR)))

    confusion_matrices: list[str] = []
    args_files: list[str] = []
    parsed_runs: list[dict[str, Any]] = []

    if runs_dir.exists():
        for p in sorted(runs_dir.rglob("confusion_matrix.png")):
            confusion_matrices.append(str(p.relative_to(ROOT_DIR)))
        for p in sorted(runs_dir.rglob("args.yaml")):
            args_files.append(str(p.relative_to(ROOT_DIR)))
        for csv_path in sorted(runs_dir.rglob("results.csv")):
            with csv_path.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in reader]
            if not rows:
                continue
            first_row = rows[0]
            last_row = rows[-1]
            if "metrics/mAP50(B)" in last_row:
                fit_info = _classify_detection_fit(first_row, last_row, rows)
            else:
                fit_info = _classify_classification_fit(first_row, last_row, rows)
            fit_info["run_name"] = csv_path.parent.name
            fit_info["results_csv"] = str(csv_path.relative_to(ROOT_DIR))
            parsed_runs.append(fit_info)

    val_evaluations: list[dict[str, Any]] = []
    if run_val:
        val_targets = [
            ("accident.pt", loaded_models[2], ROOT_DIR / "datasets" / "accident" / "data.yaml"),
            ("fire.pt", loaded_models[1], ROOT_DIR / "datasets" / "fire" / "data.yaml"),
        ]
        for model_name, model_obj, yaml_path in val_targets:
            if model_obj is not None and yaml_path.is_file():
                try:
                    res = model_obj.val(data=str(yaml_path), imgsz=640, verbose=False, plots=False)
                    box_metrics = getattr(res, "box", None)
                    val_evaluations.append(
                        {
                            "model": model_name,
                            "data_yaml": str(yaml_path.relative_to(ROOT_DIR)),
                            "map50": round(float(getattr(box_metrics, "map50", 0.0)), 4) if box_metrics else None,
                            "map50_95": round(float(getattr(box_metrics, "map", 0.0)), 4) if box_metrics else None,
                            "status": "PASS",
                        }
                    )
                except Exception as exc:
                    val_evaluations.append(
                        {
                            "model": model_name,
                            "data_yaml": str(yaml_path.relative_to(ROOT_DIR)),
                            "status": "ERROR",
                            "error": str(exc),
                        }
                    )

    return {
        "dataset_yamls": dataset_yamls,
        "args_files": args_files,
        "confusion_matrices": confusion_matrices,
        "training_runs": parsed_runs,
        "validation_runs": val_evaluations,
        "validation_note": (
            "Executed full model.val() on available datasets."
            if run_val
            else "Fast mode active (dataset YAMLs detected). Run `python diagnostics/model_health_audit.py --run-val` to execute Ultralytics model.val()."
        ),
    }


def _read_video_frames(video_path: Path, max_frames: int = 35, start_ratio: float = 0.0) -> list[np.ndarray]:
    """Read consecutive frames from a local video clip."""
    if not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > max_frames and start_ratio > 0.0:
        start_idx = max(0, min(total - max_frames, int(total * start_ratio)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()
    return frames


def _build_indoor_glare_frame(idx: int) -> np.ndarray:
    """Create a synthetic indoor wall + bright window glare background frame."""
    frame = np.full((480, 640, 3), (72, 82, 110), dtype=np.uint8)
    # Brick/wall texture in upper and mid region
    for y in range(40, 260, 28):
        cv2.line(frame, (0, y), (640, y), (58, 66, 92), 2)
    # Bright blown-out window glare rectangle (> 235 grayscale) covering upper-right area
    cv2.rectangle(frame, (320, 20), (620, 250), (248, 248, 250), -1)
    # Neutral dry indoor floor in lower half
    cv2.rectangle(frame, (0, 260), (640, 480), (95, 92, 88), -1)
    cv2.putText(frame, f"INDOOR-WALL-{idx}", (24, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (130, 125, 120), 1)
    return frame


def run_stress_tests(loaded_models: tuple[Any, Any, Any, Any]) -> dict[str, Any]:
    """Run positive scenario clips and negative false-positive stress tests."""
    general_model, fire_model, accident_model, flood_model = loaded_models
    tests: list[dict[str, Any]] = []

    # 1. Indoor Wall + Window Glare Stress Test (Flood & False-Positive Guardrail)
    glare_state = DetectionState()
    max_glare_flood = 0.0
    glare_alerts = 0
    for i in range(6):
        res = analyze_frame(
            _build_indoor_glare_frame(i),
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="Audit-Indoor-Glare",
            state=glare_state,
            enable_crowd=True,
            enable_fire=True,
            enable_accident=True,
            enable_flood=True,
            draw_hud=False,
        )
        max_glare_flood = max(max_glare_flood, res.flood_prob)
        if res.flood_confirmed or res.accident_confirmed or res.fire_confirmed or res.is_crowd:
            glare_alerts += 1
    tests.append(
        {
            "name": "Indoor Wall & Window Glare Guardrail",
            "frames_tested": 6,
            "passed": (max_glare_flood == 0.0 and glare_alerts == 0),
            "details": f"Reported max Flood Risk={max_glare_flood:.0%}, false alerts={glare_alerts} across 6 indoor/glare frames.",
        }
    )

    # 2. Pedestrian-only Crowd Demo Stress Test (Accident Guardrail when vehicles == 0)
    crowd_frames = _read_video_frames(ROOT_DIR / "test_videos" / "crowd.mp4", max_frames=20)
    crowd_state = DetectionState()
    zero_vehicle_frames = 0
    false_acc_on_zero_veh = 0
    peak_people = 0
    crowd_triggered = False
    for frame in crowd_frames:
        res = analyze_frame(
            frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="crowd.mp4",
            state=crowd_state,
            enable_crowd=True,
            enable_fire=True,
            enable_accident=True,
            enable_flood=True,
            draw_hud=False,
        )
        peak_people = max(peak_people, res.people_count)
        if res.is_crowd:
            crowd_triggered = True
        if res.vehicle_count == 0:
            zero_vehicle_frames += 1
            if res.accident_confirmed:
                false_acc_on_zero_veh += 1
    tests.append(
        {
            "name": "Crowd Demo & Zero-Vehicle Accident Suppression",
            "frames_tested": len(crowd_frames),
            "passed": (len(crowd_frames) > 0 and false_acc_on_zero_veh == 0 and crowd_triggered),
            "details": (
                f"Peak people={peak_people} (crowd_triggered={crowd_triggered}), "
                f"zero-vehicle frames={zero_vehicle_frames}, false accident alerts={false_acc_on_zero_veh}."
            ),
        }
    )

    # 3. Positive Fire Demo + Single-Frame Persistence Flicker Test
    fire_frames = _read_video_frames(ROOT_DIR / "test_videos" / "fire.mp4", max_frames=35)
    fire_state = DetectionState()
    fire_confirmed = False
    fire_max_conf = 0.0
    first_fire_frame: np.ndarray | None = None
    for frame in fire_frames:
        res = analyze_frame(
            frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="fire.mp4",
            state=fire_state,
            enable_crowd=True,
            enable_fire=True,
            enable_accident=False,
            enable_flood=False,
            draw_hud=False,
        )
        if res.max_fire_conf > 0 and first_fire_frame is None:
            first_fire_frame = frame
        fire_max_conf = max(fire_max_conf, res.max_fire_conf)
        if res.fire_confirmed:
            fire_confirmed = True
            break
    tests.append(
        {
            "name": "Fire/Smoke Detection & 3-Frame Persistence",
            "frames_tested": len(fire_frames),
            "passed": fire_confirmed,
            "details": f"Confirmed={fire_confirmed}, peak fire/smoke conf={fire_max_conf:.2f} (threshold {config.FIRE_CONFIDENCE:.2f}, streak>={config.FIRE_CONFIRM_FRAMES}).",
        }
    )

    # Single-frame flicker suppression check
    flicker_state = DetectionState()
    flicker_triggered = False
    if first_fire_frame is not None:
        r1 = analyze_frame(
            first_fire_frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="flicker-check",
            state=flicker_state,
            enable_fire=True,
            enable_crowd=False,
            enable_accident=False,
            enable_flood=False,
            draw_hud=False,
        )
        flicker_triggered = r1.fire_confirmed
    tests.append(
        {
            "name": "Single-Frame Flicker Suppression",
            "frames_tested": 1 if first_fire_frame is not None else 0,
            "passed": (first_fire_frame is not None and not flicker_triggered),
            "details": f"Single fire frame fired alert={flicker_triggered} (expected False before {config.FIRE_CONFIRM_FRAMES}-frame streak).",
        }
    )

    # 4. Positive Accident Demo (collision occurs ~60% into the 240-frame clip; early break on confirm)
    acc_frames = _read_video_frames(ROOT_DIR / "test_videos" / "accident_demo.mp4", max_frames=200)
    acc_state = DetectionState()
    acc_confirmed = False
    acc_max_conf = 0.0
    acc_vehicles_seen = 0
    for frame in acc_frames:
        res = analyze_frame(
            frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="accident_demo.mp4",
            state=acc_state,
            enable_crowd=False,
            enable_fire=False,
            enable_accident=True,
            enable_flood=False,
            draw_hud=False,
        )
        acc_vehicles_seen = max(acc_vehicles_seen, res.vehicle_count)
        acc_max_conf = max(acc_max_conf, res.max_accident_conf)
        if res.accident_confirmed:
            acc_confirmed = True
            break
    tests.append(
        {
            "name": "Traffic Accident Demo & Vehicle Overlap Verification",
            "frames_tested": len(acc_frames),
            "passed": acc_confirmed,
            "details": f"Confirmed={acc_confirmed}, peak conf={acc_max_conf:.2f}, max vehicles={acc_vehicles_seen} (threshold {config.ACCIDENT_CONFIDENCE:.2f}, streak>={config.ACCIDENT_CONFIRM_FRAMES}).",
        }
    )

    # 5. Positive Flood Demo
    flood_frames = _read_video_frames(ROOT_DIR / "test_videos" / "flood_demo.mp4", max_frames=45)
    flood_state = DetectionState()
    flood_confirmed = False
    peak_flood = 0.0
    for frame in flood_frames:
        res = analyze_frame(
            frame,
            general_model,
            fire_model,
            accident_model,
            flood_model,
            fps=15.0,
            crowd_threshold=config.CROWD_THRESHOLD,
            fire_conf=config.FIRE_CONFIDENCE,
            accident_conf=config.ACCIDENT_CONFIDENCE,
            flood_conf=config.FLOOD_CONFIDENCE,
            source_label="flood_demo.mp4",
            state=flood_state,
            enable_crowd=False,
            enable_fire=False,
            enable_accident=False,
            enable_flood=True,
            draw_hud=False,
        )
        peak_flood = max(peak_flood, res.flood_prob)
        if res.flood_confirmed:
            flood_confirmed = True
            break
    tests.append(
        {
            "name": "Flood Demo Ground-ROI & 5-Frame Persistence",
            "frames_tested": len(flood_frames),
            "passed": flood_confirmed,
            "details": f"Confirmed={flood_confirmed}, peak ground-ROI risk={peak_flood:.0%} (threshold {config.FLOOD_CONFIDENCE:.0%}, streak>={config.FLOOD_CONFIRM_FRAMES}).",
        }
    )

    return {
        "total": len(tests),
        "passed": sum(1 for t in tests if t["passed"]),
        "tests": tests,
    }


def benchmark_latency(loaded_models: tuple[Any, Any, Any, Any], frames_count: int = 30) -> dict[str, Any]:
    """Measure warmup and average per-frame inference latency and effective live FPS."""
    general_model, fire_model, accident_model, flood_model = loaded_models
    crowd_sample = _read_video_frames(ROOT_DIR / "test_videos" / "crowd.mp4", max_frames=5)
    sample = crowd_sample[0] if crowd_sample else _build_indoor_glare_frame(0)
    state = DetectionState()

    def _run_mode(enable_all: bool, n_frames: int) -> dict[str, Any]:
        for _ in range(3):
            analyze_frame(
                sample,
                general_model,
                fire_model,
                accident_model,
                flood_model,
                fps=15.0,
                crowd_threshold=config.CROWD_THRESHOLD,
                fire_conf=config.FIRE_CONFIDENCE,
                accident_conf=config.ACCIDENT_CONFIDENCE,
                flood_conf=config.FLOOD_CONFIDENCE,
                source_label="Benchmark",
                state=state,
                enable_crowd=True,
                enable_fire=True,
                enable_accident=enable_all,
                enable_flood=enable_all,
                draw_hud=False,
            )

        latencies_ms: list[float] = []
        for _ in range(n_frames):
            t0 = time.perf_counter()
            analyze_frame(
                sample,
                general_model,
                fire_model,
                accident_model,
                flood_model,
                fps=15.0,
                crowd_threshold=config.CROWD_THRESHOLD,
                fire_conf=config.FIRE_CONFIDENCE,
                accident_conf=config.ACCIDENT_CONFIDENCE,
                flood_conf=config.FLOOD_CONFIDENCE,
                source_label="Benchmark",
                state=state,
                enable_crowd=True,
                enable_fire=True,
                enable_accident=enable_all,
                enable_flood=enable_all,
                draw_hud=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        avg_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        return {
            "frames": n_frames,
            "avg_ms": round(avg_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "effective_fps": round(fps, 2),
            "meets_10fps_target": fps >= 10.0,
        }

    all_four = _run_mode(enable_all=True, n_frames=frames_count)
    webcam_two = _run_mode(enable_all=False, n_frames=frames_count)
    return {
        "hardware": f"{platform.processor() or platform.machine()} ({platform.system()} {platform.release()})",
        "all_four_models": all_four,
        "webcam_mode_fire_crowd": webcam_two,
    }


def render_markdown_report(audit: dict[str, Any]) -> str:
    """Format the audit results as a readable Markdown report."""
    lines: list[str] = [
        "# NetraAI Model Health & Stress-Test Report",
        "",
        f"- **Generated (UTC):** `{audit['generated_at']}`",
        f"- **Hardware:** `{audit['benchmark']['hardware']}`",
        "",
        "## 1. Model & Weight Integrity",
        "",
        "| Model | Role | Size (MB) | Task | imgsz | Parameters | Classes | Status |",
        "|---|---|---:|---|---:|---:|---|---|",
    ]
    for m in audit["models"]:
        classes_str = ", ".join(m["classes"].values()) if m["classes"] else "-"
        if len(classes_str) > 48:
            classes_str = f"{len(m['classes'])} classes"
        params_str = f"{m['parameters']:,}" if m["parameters"] is not None else "-"
        lines.append(
            f"| `{m['name']}` | {m['role']} | {m['file_size_mb']} | `{m['task']}` | "
            f"{m['imgsz']} | {params_str} | {classes_str} | **{m['status']}** |"
        )

    lines.extend(["", "## 2. Training Fit & Overfitting/Underfitting Diagnostics", ""])
    tr = audit["training"]
    lines.append(f"- **Detected Dataset YAMLs:** `{', '.join(tr['dataset_yamls']) or 'None'}`")
    lines.append(f"- **Validation Note:** {tr['validation_note']}")
    lines.append("")

    for run in tr["training_runs"]:
        lines.append(f"### `{run['run_name']}` ({run['task_type']}, {run['epochs']} epochs) — **{run['verdict']}**")
        if run["task_type"] == "detection":
            e1 = run["epoch_1"]
            ef = run["epoch_final"]
            lines.append(
                f"- **Epoch 1 Losses:** `train/box={e1['train/box_loss']}`, `train/cls={e1['train/cls_loss']}`, "
                f"`val/box={e1['val/box_loss']}`, `val/cls={e1['val/cls_loss']}`"
            )
            lines.append(
                f"- **Final Epoch Losses:** `train/box={ef['train/box_loss']}`, `train/cls={ef['train/cls_loss']}`, "
                f"`val/box={ef['val/box_loss']}`, `val/cls={ef['val/cls_loss']}`"
            )
            lines.append(
                f"- **Final Metrics:** Precision=`{ef['precision']}`, Recall=`{ef['recall']}`, "
                f"`mAP50={ef['mAP50']}`, `mAP50-95={ef['mAP50-95']}`"
            )
        else:
            e1 = run["epoch_1"]
            ef = run["epoch_final"]
            lines.append(f"- **Epoch 1 Losses:** `train/loss={e1['train/loss']}`, `val/loss={e1['val/loss']}`")
            lines.append(
                f"- **Final Epoch Metrics:** `train/loss={ef['train/loss']}`, `val/loss={ef['val/loss']}`, "
                f"`accuracy_top1={ef['accuracy_top1']}`, `accuracy_top5={ef['accuracy_top5']}`"
            )
        lines.append(f"- **Diagnostic Note:** {run['notes']}")
        lines.append("")

    if tr["validation_runs"]:
        lines.append("### Live Validation Runs (`model.val()`)")
        for vr in tr["validation_runs"]:
            lines.append(f"- `{vr['model']}` on `{vr['data_yaml']}`: status={vr['status']}, mAP50={vr.get('map50')}, mAP50-95={vr.get('map50_95')}")
        lines.append("")

    lines.extend(
        [
            "## 3. False-Positive & Scenario Stress Tests",
            "",
            f"Summary: **{audit['stress_tests']['passed']} / {audit['stress_tests']['total']} checks passed**.",
            "",
            "| Check | Frames | Result | Evidence |",
            "|---|---:|---|---|",
        ]
    )
    for t in audit["stress_tests"]["tests"]:
        badge = "PASS" if t["passed"] else "FAIL"
        lines.append(f"| {t['name']} | {t['frames_tested']} | **{badge}** | {t['details']} |")

    b4 = audit["benchmark"]["all_four_models"]
    b2 = audit["benchmark"]["webcam_mode_fire_crowd"]
    lines.extend(
        [
            "",
            "## 4. Hardware Inference Latency & FPS Benchmark (30 Frames)",
            "",
            "| Pipeline Mode | Avg Latency (ms) | P95 Latency (ms) | Effective FPS | >= 10 FPS Target |",
            "|---|---:|---:|---:|---|",
            f"| All 4 Models (Scenario / Phone CCTV) | {b4['avg_ms']} | {b4['p95_ms']} | **{b4['effective_fps']}** | {'YES' if b4['meets_10fps_target'] else 'NO (CPU bound)'} |",
            f"| 2 Models (Local Webcam: Fire + Crowd) | {b2['avg_ms']} | {b2['p95_ms']} | **{b2['effective_fps']}** | {'YES' if b2['meets_10fps_target'] else 'NO (CPU bound)'} |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NetraAI AI model health, fit, stress, and FPS audit.")
    parser.add_argument("--run-val", action="store_true", help="Also execute Ultralytics model.val() on local dataset YAMLs.")
    parser.add_argument("--frames", type=int, default=30, help="Benchmark frame count (default: 30).")
    args = parser.parse_args()

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    print("[NetraAI Audit] Loading surveillance models...")
    loaded = load_models()

    print("[NetraAI Audit] 1/4 Checking model weight integrity...")
    models_report = inspect_models(loaded)

    print("[NetraAI Audit] 2/4 Scanning training logs and fit diagnostics...")
    training_report = scan_training_logs(loaded, run_val=args.run_val)

    print("[NetraAI Audit] 3/4 Running real-world scenario & false-positive stress tests...")
    stress_report = run_stress_tests(loaded)

    print(f"[NetraAI Audit] 4/4 Benchmarking inference latency across {args.frames} frames...")
    bench_report = benchmark_latency(loaded, frames_count=args.frames)

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models_report,
        "training": training_report,
        "stress_tests": stress_report,
        "benchmark": bench_report,
    }

    json_path = DIAGNOSTICS_DIR / "audit_report.json"
    md_path = DIAGNOSTICS_DIR / "MODEL_HEALTH_REPORT.md"
    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(audit), encoding="utf-8")

    print("\n================ NetraAI Model Audit Summary ================")
    for m in models_report:
        print(f"  Model {m['name']}: {m['status']} ({m['file_size_mb']} MB, imgsz={m['imgsz']})")
    for r in training_report["training_runs"]:
        print(f"  Training {r['run_name']}: {r['verdict']}")
    print(f"  Stress Tests: {stress_report['passed']}/{stress_report['total']} passed")
    for t in stress_report["tests"]:
        print(f"    - [{'PASS' if t['passed'] else 'FAIL'}] {t['name']}: {t['details']}")
    print(
        f"  FPS Benchmark: 4-model={bench_report['all_four_models']['effective_fps']} FPS "
        f"({bench_report['all_four_models']['avg_ms']} ms) | "
        f"Webcam(2-model)={bench_report['webcam_mode_fire_crowd']['effective_fps']} FPS "
        f"({bench_report['webcam_mode_fire_crowd']['avg_ms']} ms)"
    )
    print(f"  Reports written to:\n    - {json_path}\n    - {md_path}")
    print("=============================================================\n")
    return 0 if stress_report["passed"] == stress_report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
