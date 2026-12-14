# NetraAI Model Health & Stress-Test Report

- **Generated (UTC):** `2026-12-14T17:37:05.904036+00:00`
- **Hardware:** `Intel64 Family 6 Model 140 Stepping 2, GenuineIntel (Windows 10)`

## 1. Model & Weight Integrity

| Model | Role | Size (MB) | Task | imgsz | Parameters | Classes | Status |
|---|---|---:|---|---:|---:|---|---|
| `yolov8n (General Object)` | Required | 6.25 | `detect` | 640 | 3,157,200 | 80 classes | **PASS** |
| `fire.pt (Fire & Smoke)` | Custom Hazard | 6.16 | `detect` | 320 | 3,138,246 | fire, smoke | **PASS** |
| `accident.pt (Collision)` | Custom Hazard | 6.16 | `detect` | 320 | 3,138,246 | accident, non_accident | **PASS** |
| `flood.pt (Flood Risk)` | Custom Classifier | 2.83 | `classify` | 224 | 1,440,850 | flooded, non_flooded | **PASS** |

## 2. Training Fit & Overfitting/Underfitting Diagnostics

- **Detected Dataset YAMLs:** `datasets\accident\data.yaml, datasets\fire\data.yaml`
- **Validation Note:** Fast mode active (dataset YAMLs detected). Run `python diagnostics/model_health_audit.py --run-val` to execute Ultralytics model.val().

### `flood_cls` (classification, 8 epochs) — **Mild Overfitting Watch**
- **Epoch 1 Losses:** `train/loss=0.39415`, `val/loss=0.19294`
- **Final Epoch Metrics:** `train/loss=0.08533`, `val/loss=0.18685`, `accuracy_top1=0.92056`, `accuracy_top5=1.0`
- **Diagnostic Note:** Validation Top-1 accuracy is strong (92.1%), while train/loss dropped to 0.0853 and val/loss plateaued at 0.1868 (best 0.1672). NetraAI compensates with bottom-50% ground ROI cropping, a 40% noise floor, and 5-frame persistence.

### `accident_det` (detection, 8 epochs) — **Healthy Fit**
- **Epoch 1 Losses:** `train/box=1.44428`, `train/cls=2.29921`, `val/box=1.5657`, `val/cls=2.12222`
- **Final Epoch Losses:** `train/box=1.02639`, `train/cls=0.95587`, `val/box=1.18546`, `val/cls=1.20149`
- **Final Metrics:** Precision=`0.60359`, Recall=`0.57883`, `mAP50=0.56641`, `mAP50-95=0.3796`
- **Diagnostic Note:** Training and validation losses converged downward together with improving mAP50 and balanced Precision/Recall.

### `fire_det` (detection, 8 epochs) — **Underfitting / Early Stop**
- **Epoch 1 Losses:** `train/box=1.79717`, `train/cls=3.02028`, `val/box=2.261`, `val/cls=4.23829`
- **Final Epoch Losses:** `train/box=1.55785`, `train/cls=1.62329`, `val/box=1.90442`, `val/cls=1.90663`
- **Final Metrics:** Precision=`0.63665`, Recall=`0.39613`, `mAP50=0.4391`, `mAP50-95=0.20271`
- **Diagnostic Note:** Final validation mAP50 is 0.439 (< 0.50) after 8 epochs; both training and validation losses were still dropping, indicating more training epochs would improve recall/mAP.

## 3. False-Positive & Scenario Stress Tests

Summary: **6 / 6 checks passed**.

| Check | Frames | Result | Evidence |
|---|---:|---|---|
| Indoor Wall & Window Glare Guardrail | 6 | **PASS** | Reported max Flood Risk=0%, false alerts=0 across 6 indoor/glare frames. |
| Crowd Demo & Zero-Vehicle Accident Suppression | 20 | **PASS** | Peak people=9 (crowd_triggered=True), zero-vehicle frames=20, false accident alerts=0. |
| Fire/Smoke Detection & 3-Frame Persistence | 35 | **PASS** | Confirmed=True, peak fire/smoke conf=0.82 (threshold 0.50, streak>=3). |
| Single-Frame Flicker Suppression | 1 | **PASS** | Single fire frame fired alert=False (expected False before 3-frame streak). |
| Traffic Accident Demo & Vehicle Overlap Verification | 200 | **PASS** | Confirmed=True, peak conf=0.95, max vehicles=8 (threshold 0.80, streak>=4). |
| Flood Demo Ground-ROI & 5-Frame Persistence | 45 | **PASS** | Confirmed=True, peak ground-ROI risk=96% (threshold 75%, streak>=5). |

## 4. Hardware Inference Latency & FPS Benchmark (30 Frames)

| Pipeline Mode | Avg Latency (ms) | P95 Latency (ms) | Effective FPS | >= 10 FPS Target |
|---|---:|---:|---:|---|
| All 4 Models (Scenario / Phone CCTV) | 70.1 | 77.91 | **14.27** | YES |
| 2 Models (Local Webcam: Fire + Crowd) | 60.34 | 69.48 | **16.57** | YES |
