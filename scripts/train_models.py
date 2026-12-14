"""Train custom YOLOv8 models for accident object detection and flood classification.

Outputs:
- `models/accident.pt` (YOLOv8n object detector trained on `datasets/accident/data.yaml`)
- `models/flood.pt` (YOLOv8n-cls classifier trained on `datasets/flood/`)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
RUNS_DIR = BASE_DIR / "runs"


def parse_args() -> argparse.Namespace:
    """Parse training CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 accident and flood surveillance models."
    )
    parser.add_argument(
        "--only",
        choices=("all", "accident", "flood", "fire"),
        default="all",
        help="Which model(s) to train (default: all).",
    )
    parser.add_argument("--accident-epochs", type=int, default=10)
    parser.add_argument("--accident-imgsz", type=int, default=320)
    parser.add_argument("--accident-batch", type=int, default=16)
    parser.add_argument("--fire-epochs", type=int, default=8)
    parser.add_argument("--fire-imgsz", type=int, default=320)
    parser.add_argument("--fire-batch", type=int, default=16)
    parser.add_argument("--flood-epochs", type=int, default=10)
    parser.add_argument("--flood-imgsz", type=int, default=224)
    parser.add_argument("--flood-batch", type=int, default=32)
    return parser.parse_args()


def train_flood_classifier(epochs: int, imgsz: int, batch: int) -> Path:
    """Train YOLOv8n-cls on `datasets/flood/` and export `models/flood.pt`."""
    flood_dir = DATASETS_DIR / "flood"
    if not (flood_dir / "train").is_dir():
        raise FileNotFoundError(
            f"Flood dataset not found at {flood_dir}. Run `python scripts/prepare_datasets.py` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_weights = MODELS_DIR / "yolov8n-cls.pt"
    if not base_weights.exists():
        # Let ultralytics download yolov8n-cls.pt into MODELS_DIR
        model = YOLO(str(base_weights))
    else:
        model = YOLO(str(base_weights))

    print(f"[TRAIN] Starting flood classifier training (epochs={epochs}, imgsz={imgsz}, batch={batch})")
    results = model.train(
        data=str(flood_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=2,
        patience=5,
        project=str(RUNS_DIR / "classify"),
        name="flood_cls",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    target_pt = MODELS_DIR / "flood.pt"
    shutil.copy2(best_pt, target_pt)
    print(f"[EXPORT] Saved flood classifier weights to {target_pt}")

    # Evaluate on held-out test split if available
    if (flood_dir / "test").is_dir():
        eval_model = YOLO(str(target_pt))
        metrics = eval_model.val(data=str(flood_dir), split="test", imgsz=imgsz)
        print(
            f"[EVAL] Flood test top1={metrics.top1:.4f}, top5={metrics.top5:.4f}"
        )
    return target_pt


def train_accident_detector(epochs: int, imgsz: int, batch: int) -> Path:
    """Train YOLOv8n object detector on `datasets/accident/data.yaml` and export `models/accident.pt`."""
    data_yaml = DATASETS_DIR / "accident" / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Accident data.yaml not found at {data_yaml}. Run `python scripts/prepare_datasets.py` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    base_weights = MODELS_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights))

    print(f"[TRAIN] Starting accident detector training (epochs={epochs}, imgsz={imgsz}, batch={batch})")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=2,
        patience=5,
        project=str(RUNS_DIR / "detect"),
        name="accident_det",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    target_pt = MODELS_DIR / "accident.pt"
    shutil.copy2(best_pt, target_pt)
    print(f"[EXPORT] Saved accident detector weights to {target_pt}")

    eval_model = YOLO(str(target_pt))
    metrics = eval_model.val(data=str(data_yaml), split="test", imgsz=imgsz)
    print(
        f"[EVAL] Accident test mAP50={metrics.box.map50:.4f}, "
        f"mAP50-95={metrics.box.map:.4f}, precision={metrics.box.mp:.4f}, recall={metrics.box.mr:.4f}"
    )
    return target_pt


def train_fire_detector(epochs: int, imgsz: int, batch: int) -> Path:
    """Train YOLOv8n object detector on `datasets/fire/data.yaml` and export `models/fire.pt`."""
    data_yaml = DATASETS_DIR / "fire" / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Fire/smoke data.yaml not found at {data_yaml}. Run `python scripts/prepare_datasets.py` first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODELS_DIR / "yolov8n.pt"))

    print(f"[TRAIN] Starting fire/smoke detector training (epochs={epochs}, imgsz={imgsz}, batch={batch})")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=2,
        patience=5,
        project=str(RUNS_DIR / "detect"),
        name="fire_det",
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(results.save_dir) / "weights" / "last.pt"
    target_pt = MODELS_DIR / "fire.pt"
    shutil.copy2(best_pt, target_pt)
    print(f"[EXPORT] Saved fire/smoke detector weights to {target_pt}")

    eval_model = YOLO(str(target_pt))
    metrics = eval_model.val(data=str(data_yaml), split="test", imgsz=imgsz)
    print(
        f"[EVAL] Fire/Smoke test mAP50={metrics.box.map50:.4f}, "
        f"mAP50-95={metrics.box.map:.4f}, precision={metrics.box.mp:.4f}, recall={metrics.box.mr:.4f}"
    )
    return target_pt


def main() -> int:
    """Run training for requested surveillance models."""
    args = parse_args()
    try:
        if args.only in ("all", "flood"):
            train_flood_classifier(args.flood_epochs, args.flood_imgsz, args.flood_batch)
        if args.only in ("all", "accident"):
            train_accident_detector(args.accident_epochs, args.accident_imgsz, args.accident_batch)
        if args.only in ("all", "fire"):
            train_fire_detector(args.fire_epochs, args.fire_imgsz, args.fire_batch)
        return 0
    except Exception as exc:
        print(f"[ERROR] Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
