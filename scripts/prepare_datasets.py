"""Download and convert public HuggingFace datasets for accident and flood detection.

Datasets downloaded (no authentication required):
1. `justjuu/traffic-accident-cctv-object-detection` (CC0-1.0)
   -> Converted to YOLOv8 object-detection format in `datasets/accident/`
2. `TheNetherWatcher/DisasterClassification`
   -> Converted to YOLOv8 image-classification format in `datasets/flood/`

Also generates short held-out test-split demo videos in `test_videos/`:
- `test_videos/accident_demo.mp4`
- `test_videos/flood_demo.mp4`
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
TEST_VIDEOS_DIR = BASE_DIR / "test_videos"

ACCIDENT_FILES = {
    "train": [
        "https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/resolve/main/data/train-00000-of-00002.parquet",
        "https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/resolve/main/data/train-00001-of-00002.parquet",
    ],
    "val": [
        "https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/resolve/main/data/validation-00000-of-00001.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/resolve/main/data/test-00000-of-00001.parquet",
    ],
}

FLOOD_FILES = {
    "train": [
        "https://huggingface.co/datasets/TheNetherWatcher/DisasterClassification/resolve/main/data/train-00000-of-00001.parquet",
    ],
    "val": [
        "https://huggingface.co/datasets/TheNetherWatcher/DisasterClassification/resolve/main/data/validation-00000-of-00001.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/TheNetherWatcher/DisasterClassification/resolve/main/data/test-00000-of-00001.parquet",
    ],
}

FLOOD_CLASS_NAMES = {0: "flooded", 1: "non_flooded"}

FIREVIEWER_FILES = {
    "train": [
        "https://huggingface.co/datasets/fireviewer/fireviewer_fire_smoke_flame_v3_native/resolve/main/data/train-00000-of-00052.parquet",
    ],
    "val": [
        "https://huggingface.co/datasets/fireviewer/fireviewer_fire_smoke_flame_v3_native/resolve/main/data/validation-00000-of-00005.parquet",
    ],
    "test": [
        "https://huggingface.co/datasets/fireviewer/fireviewer_fire_smoke_flame_v3_native/resolve/main/data/test-00000-of-00005.parquet",
    ],
}
FIRE_MAX_ROWS = {"train": 2000, "val": 350, "test": 350}


def _download_parquet_bytes(url: str) -> bytes:
    """Download a remote Parquet shard with streaming progress."""
    print(f"[DOWNLOAD] {url}")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        chunks: list[bytes] = []
        downloaded = 0
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                chunks.append(chunk)
                downloaded += len(chunk)
        print(f"  -> Downloaded {downloaded / (1024 * 1024):.1f} MB")
        return b"".join(chunks)


def _save_rgb_jpeg(image_bytes: bytes, out_path: Path) -> tuple[int, int]:
    """Decode image bytes, convert to RGB JPEG, and return (width, height)."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        rgb.save(out_path, format="JPEG", quality=92)
        return width, height


def _coco_bbox_to_yolo(
    bbox: list[float], img_w: int, img_h: int
) -> tuple[float, float, float, float] | None:
    """Convert COCO [x_min, y_min, width, height] pixels to normalized YOLO coordinates."""
    if img_w <= 0 or img_h <= 0:
        return None
    x_min, y_min, w, h = map(float, bbox)
    x_max = min(float(img_w), max(0.0, x_min + w))
    y_max = min(float(img_h), max(0.0, y_min + h))
    x_min = max(0.0, min(float(img_w), x_min))
    y_min = max(0.0, min(float(img_h), y_min))

    box_w = x_max - x_min
    box_h = y_max - y_min
    if box_w <= 1.0 or box_h <= 1.0:
        return None

    x_center = (x_min + box_w / 2.0) / img_w
    y_center = (y_min + box_h / 2.0) / img_h
    norm_w = box_w / img_w
    norm_h = box_h / img_h
    return (
        min(1.0, max(0.0, x_center)),
        min(1.0, max(0.0, y_center)),
        min(1.0, max(0.0, norm_w)),
        min(1.0, max(0.0, norm_h)),
    )


def prepare_accident_dataset() -> Path:
    """Prepare YOLOv8 object-detection dataset for CCTV traffic accidents."""
    out_root = DATASETS_DIR / "accident"
    data_yaml_path = out_root / "data.yaml"
    marker = out_root / ".prepared"
    if marker.exists() and data_yaml_path.exists():
        print(f"[SKIP] Accident dataset already prepared at {out_root}")
        return out_root

    sample_idx = 0
    split_counts: dict[str, int] = {}

    for split, urls in ACCIDENT_FILES.items():
        img_dir = out_root / "images" / split
        lbl_dir = out_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for url in urls:
            raw = _download_parquet_bytes(url)
            table = pq.read_table(io.BytesIO(raw))
            for row in table.to_pylist():
                img_bytes = row["image"]["bytes"]
                stem = f"acc_{split}_{sample_idx:05d}"
                img_path = img_dir / f"{stem}.jpg"
                lbl_path = lbl_dir / f"{stem}.txt"

                img_w, img_h = _save_rgb_jpeg(img_bytes, img_path)

                objs = row.get("objects") or {}
                bboxes = objs.get("bbox") or []
                cats = objs.get("category") or []

                yolo_lines: list[str] = []
                for bbox, cat in zip(bboxes, cats):
                    converted = _coco_bbox_to_yolo(bbox, img_w, img_h)
                    if converted is None:
                        continue
                    xc, yc, bw, bh = converted
                    yolo_lines.append(f"{int(cat)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")
                sample_idx += 1
                count += 1
        split_counts[split] = count

    yaml_content = (
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: accident\n"
        "  1: non_accident\n"
    )
    data_yaml_path.write_text(yaml_content, encoding="utf-8")
    marker.write_text("ok", encoding="utf-8")
    print(f"[DONE] Accident dataset prepared: {split_counts} -> {out_root}")
    return out_root


def prepare_flood_dataset() -> Path:
    """Prepare YOLOv8 image-classification dataset for flooded vs non-flooded scenes."""
    out_root = DATASETS_DIR / "flood"
    marker = out_root / ".prepared"
    if marker.exists():
        print(f"[SKIP] Flood dataset already prepared at {out_root}")
        return out_root

    sample_idx = 0
    split_counts: dict[str, dict[str, int]] = {}

    for split, urls in FLOOD_FILES.items():
        counts = {name: 0 for name in FLOOD_CLASS_NAMES.values()}
        for cls_name in FLOOD_CLASS_NAMES.values():
            (out_root / split / cls_name).mkdir(parents=True, exist_ok=True)

        for url in urls:
            raw = _download_parquet_bytes(url)
            table = pq.read_table(io.BytesIO(raw))
            for row in table.to_pylist():
                label_id = int(row["label"])
                cls_name = FLOOD_CLASS_NAMES.get(label_id)
                if cls_name is None:
                    continue
                img_bytes = row["image"]["bytes"]
                out_path = out_root / split / cls_name / f"flood_{split}_{sample_idx:05d}.jpg"
                _save_rgb_jpeg(img_bytes, out_path)
                sample_idx += 1
                counts[cls_name] += 1
        split_counts[split] = counts

    marker.write_text("ok", encoding="utf-8")
    print(f"[DONE] Flood dataset prepared: {split_counts} -> {out_root}")
    return out_root


def _build_demo_video_from_images(
    image_paths: list[Path],
    output_path: Path,
    frames_per_image: int = 24,
    fps: float = 12.0,
    size: tuple[int, int] = (640, 480),
) -> None:
    """Create a smooth CCTV-style demo MP4 clip from held-out test images."""
    if output_path.exists() or not image_paths:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
    try:
        for img_path in image_paths:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            for _ in range(frames_per_image):
                writer.write(resized)
    finally:
        writer.release()
    print(f"[DEMO] Created held-out test video: {output_path}")


def prepare_fire_dataset() -> Path:
    """Prepare YOLOv8 object-detection dataset for fire and smoke."""
    out_root = DATASETS_DIR / "fire"
    data_yaml_path = out_root / "data.yaml"
    marker = out_root / ".prepared"
    if marker.exists() and data_yaml_path.exists():
        print(f"[SKIP] Fire/smoke dataset already prepared at {out_root}")
        return out_root

    sample_idx = 0
    split_counts: dict[str, int] = {}

    for split, urls in FIREVIEWER_FILES.items():
        img_dir = out_root / "images" / split
        lbl_dir = out_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        limit = FIRE_MAX_ROWS[split]
        for url in urls:
            raw = _download_parquet_bytes(url)
            table = pq.read_table(io.BytesIO(raw))
            for row in table.to_pylist():
                if count >= limit:
                    break
                img_bytes = row["image"]["bytes"]
                stem = f"fire_{split}_{sample_idx:05d}"
                img_path = img_dir / f"{stem}.jpg"
                lbl_path = lbl_dir / f"{stem}.txt"

                img_w, img_h = _save_rgb_jpeg(img_bytes, img_path)
                objs = row.get("objects") or {}
                bboxes = objs.get("bbox") or []
                cats = objs.get("category") or []

                yolo_lines: list[str] = []
                for bbox, cat in zip(bboxes, cats):
                    converted = _coco_bbox_to_yolo(bbox, img_w, img_h)
                    if converted is None:
                        continue
                    xc, yc, bw, bh = converted
                    yolo_lines.append(f"{int(cat)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")
                sample_idx += 1
                count += 1
        split_counts[split] = count

    # Also add Simuletic CCTV fire/smoke images into train & val for CCTV angle diversity
    try:
        api_resp = requests.get(
            "https://huggingface.co/api/datasets/Simuletic/CCTV-Smoke-Fire-Emergency-Detection-Dataset",
            timeout=20,
        )
        if api_resp.ok:
            siblings = [s["rfilename"] for s in api_resp.json().get("siblings", [])]
            img_rel_paths = sorted(p for p in siblings if "/images/" in p and p.lower().endswith((".png", ".jpg", ".jpeg")))
            sim_added = 0
            for idx_s, rel_img in enumerate(img_rel_paths):
                rel_lbl = rel_img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                img_url = f"https://huggingface.co/datasets/Simuletic/CCTV-Smoke-Fire-Emergency-Detection-Dataset/resolve/main/{rel_img}"
                lbl_url = f"https://huggingface.co/datasets/Simuletic/CCTV-Smoke-Fire-Emergency-Detection-Dataset/resolve/main/{rel_lbl}"
                r_img = requests.get(img_url, timeout=20)
                if not r_img.ok:
                    continue
                target_split = "val" if (idx_s % 6 == 0) else "train"
                stem = f"sim_cctv_{idx_s:04d}"
                _save_rgb_jpeg(r_img.content, out_root / "images" / target_split / f"{stem}.jpg")
                r_lbl = requests.get(lbl_url, timeout=20)
                lbl_txt = r_lbl.text.strip() if r_lbl.ok else ""
                (out_root / "labels" / target_split / f"{stem}.txt").write_text(lbl_txt, encoding="utf-8")
                split_counts[target_split] += 1
                sim_added += 1
            print(f"[INFO] Added {sim_added} Simuletic CCTV fire/smoke samples.")
    except requests.RequestException as exc:
        print(f"[WARNING] Could not fetch optional Simuletic CCTV samples: {exc}")

    yaml_content = (
        f"path: {out_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: fire\n"
        "  1: smoke\n"
    )
    data_yaml_path.write_text(yaml_content, encoding="utf-8")
    marker.write_text("ok", encoding="utf-8")
    print(f"[DONE] Fire/smoke dataset prepared: {split_counts} -> {out_root}")
    return out_root


def create_demo_videos(accident_root: Path, flood_root: Path, fire_root: Path) -> None:
    """Build short demo test videos from held-out test images if none exist yet."""
    # Accident demo: held-out test images containing accident labels (class 0)
    acc_test_imgs = sorted((accident_root / "images" / "test").glob("*.jpg"))
    acc_selected: list[Path] = []
    for img_p in acc_test_imgs:
        lbl_p = accident_root / "labels" / "test" / f"{img_p.stem}.txt"
        if lbl_p.exists() and any(
            line.startswith("0 ") for line in lbl_p.read_text(encoding="utf-8").splitlines()
        ):
            acc_selected.append(img_p)
        if len(acc_selected) >= 10:
            break
    _build_demo_video_from_images(
        acc_selected,
        TEST_VIDEOS_DIR / "accident_demo.mp4",
        frames_per_image=24,
    )

    # Flood demo: non-flooded then flooded held-out test images
    non_flood = sorted((flood_root / "test" / "non_flooded").glob("*.jpg"))[:3]
    flooded = sorted((flood_root / "test" / "flooded").glob("*.jpg"))[:8]
    _build_demo_video_from_images(
        non_flood + flooded,
        TEST_VIDEOS_DIR / "flood_demo.mp4",
        frames_per_image=24,
    )

    # Fire demo: held-out test images containing fire/smoke annotations
    fire_test_imgs = sorted((fire_root / "images" / "test").glob("*.jpg"))
    fire_selected: list[Path] = []
    for img_p in fire_test_imgs:
        lbl_p = fire_root / "labels" / "test" / f"{img_p.stem}.txt"
        if lbl_p.exists() and lbl_p.read_text(encoding="utf-8").strip():
            fire_selected.append(img_p)
        if len(fire_selected) >= 10:
            break
    _build_demo_video_from_images(
        fire_selected,
        TEST_VIDEOS_DIR / "fire.mp4",
        frames_per_image=24,
    )

    # Crowd demo: download sample crowd images from UniDataPro/crowd-counting if crowd.mp4 missing
    crowd_video = TEST_VIDEOS_DIR / "crowd.mp4"
    if not crowd_video.exists():
        crowd_tmp_dir = DATASETS_DIR / "_crowd_samples"
        crowd_tmp_dir.mkdir(parents=True, exist_ok=True)
        crowd_imgs: list[Path] = []
        try:
            api_r = requests.get("https://huggingface.co/api/datasets/UniDataPro/crowd-counting", timeout=20)
            if api_r.ok:
                img_files = [
                    s["rfilename"]
                    for s in api_r.json().get("siblings", [])
                    if s["rfilename"].startswith("images/") and s["rfilename"].lower().endswith(".jpg")
                ][:10]
                for idx_c, rel in enumerate(img_files):
                    url = f"https://huggingface.co/datasets/UniDataPro/crowd-counting/resolve/main/{rel}"
                    resp = requests.get(url, timeout=20)
                    if resp.ok:
                        out_c = crowd_tmp_dir / f"crowd_{idx_c:02d}.jpg"
                        _save_rgb_jpeg(resp.content, out_c)
                        crowd_imgs.append(out_c)
        except requests.RequestException as exc:
            print(f"[WARNING] Could not download sample crowd images: {exc}")
        _build_demo_video_from_images(crowd_imgs, crowd_video, frames_per_image=24)


def main() -> int:
    """Download datasets and prepare YOLO training directories and demo test videos."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    accident_root = prepare_accident_dataset()
    flood_root = prepare_flood_dataset()
    fire_root = prepare_fire_dataset()
    create_demo_videos(accident_root, flood_root, fire_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
