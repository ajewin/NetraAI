# NetraAI: Incident Surveillance — Master Technical Documentation

**Team Credits:** Ajesh Pandey, Hrishav Kumar Satyal & Shruti Singh  
**Platform Stack:** Python 3.11 · FastAPI · SQLAlchemy (SQLite) · Ultralytics YOLOv8 · OpenCV · React Native (Expo)

---

## Section 1 — Project Overview & System Architecture

**NetraAI** is a real-time, edge-deployable AI incident surveillance platform engineered to upgrade existing CCTV cameras, laptop webcams, and smartphones into automated hazard detection nodes without specialized hardware. It monitors four safety-critical categories plus density thresholds:

1. **Fire & Smoke (`FIRE_SMOKE`):** Custom YOLOv8 object detector (`models/fire.pt`).
2. **Crowd Surge (`CROWD`):** Person counting via COCO-pretrained `models/yolov8n.pt` against an adjustable operator limit (`CROWD_THRESHOLD`, default `7`).
3. **Traffic Collision (`ACCIDENT`):** Custom YOLOv8 detector (`models/accident.pt`) cross-verified against `yolov8n.pt` vehicle detections.
4. **Flood Risk (`FLOOD`):** Custom YOLOv8 image classifier (`models/flood.pt`) restricted to the lower ground-plane region of interest.

### End-to-End Data Flow

```text
+-------------------------------------------------------------------+
|                        CAMERA INPUT LAYER                         |
|  - Local Webcam (0)           - Recorded Scenario Feeds (.mp4)    |
|  - RTSP / IP Webcam Streams   - Browser Webcam (/cam)             |
|  - React Native App ("Act as CCTV" -> POST /api/stream/push-frame)|
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|              SurveillanceStreamManager (Thread-Safe)              |
|  - Smart source URL normalizer & non-blocking background warmup   |
|  - Smart detector defaults by camera source                       |
|  - Synchronous MJPEG streamer (GET /api/stream/feed)              |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|             AI INFERENCE & GUARDRAIL ENGINE (ai/detect.py)        |
|  1. YOLOv8n -> People & Vehicle Boxes (car, bus, truck, moto)     |
|  2. Fire/Smoke -> 3-frame consecutive streak confirmation         |
|  3. Accident -> >=1 vehicle overlap/proximity + conf >=0.80 + 4f  |
|  4. Flood -> Bottom-50% ROI + glare/close-up filter + >=75% + 5f  |
+---------------------------------+---------------------------------+
                                  |
             +--------------------+--------------------+
             v                                         v
+--------------------------+             +--------------------------+
| EVIDENCE & DATABASE LAYER|             | REAL-TIME ALERT ENGINE   |
| - Annotated .jpg evidence|             | - Cooldown deduplication |
|   saved to incidents/    |             |   (30s per incident key) |
| - SQLite incidents.db    |             | - WebSocket broadcast    |
|   (User, AuthSession,    |             |   (/ws/alerts)           |
|    Incident audit state) |             | - Haptic + Modal popup   |
+-------------+------------+             +-------------+------------+
              |                                        |
              +--------------------+-------------------+
                                   v
+-------------------------------------------------------------------+
|                        OPERATOR INTERFACES                        |
|  - NetraAI Web Console (frontend/index.html)                      |
|  - NetraAI Mobile App (mobile-app/App.js - Act as CCTV + Monitor) |
+-------------------------------------------------------------------+
```

---

## Section 2 — Step-by-Step Build & Execution Workflow

### Step 1: Model Preparation & Training Artifacts
- **General Object Backbone (`models/yolov8n.pt`):** Standard Ultralytics YOLOv8-nano detection model (80 COCO classes, filtering to `person`, `car`, `bus`, `truck`, and `motorcycle`).
- **Custom Detectors (`models/fire.pt`, `models/accident.pt`):** Fine-tuned YOLOv8n detection checkpoints trained on curated hazard datasets (`datasets/fire/data.yaml`, `datasets/accident/data.yaml`), storing Ultralytics logs under `runs/detect/fire_det/` and `runs/detect/accident_det/`.
- **Custom Flood Classifier (`models/flood.pt`):** Fine-tuned `yolov8n-cls` binary classifier (`flooded` vs. `non_flooded`) trained on `datasets/flood/`, logging metrics under `runs/classify/flood_cls/`.

### Step 2: Frame Processing Pipeline (`ai/detect.py` & `backend/stream_manager.py`)
1. `SurveillanceStreamManager` binds incoming streams (`start()` for local webcams, `.mp4` scenario clips, RTSP/IP URLs; or `push_mobile_frame()` for Expo mobile JPEG frames).
2. Background model loading (`preload_models_async()`) warms up all four PyTorch/Ultralytics weights in a daemon thread so HTTP `POST /api/stream/start` returns immediately without browser timeout.
3. Every decoded BGR frame is passed into `analyze_frame()` alongside a per-stream `DetectionState` holding `fire_streak`, `accident_streak`, and `flood_streak` counters.
4. Annotated JPEG bytes update `_latest_jpeg` and increment `_frame_seq`, waking the synchronous MJPEG generator (`iter_mjpeg_frames`) for `GET /api/stream/feed`.
5. Confirmed hazards pass through `AlertManager` (`ALERT_COOLDOWN_SECONDS=30`), save timestamped JPEG evidence to `incidents/`, commit an `Incident` row (`status="unreviewed"`) to SQLite, and broadcast the event JSON over `@app.websocket("/ws/alerts")`.

### Step 3: Authentication & Role-Based Operator Control (`backend/database.py`, `backend/main.py`)
- Two accounts are seeded idempotently by `ensure_schema_and_seed()` using salted PBKDF2-HMAC-SHA256 hashes (`hash_password`):
  - **System Admin:** `admin` / `admin123` (`role="admin"`)
  - **Duty Operator:** `operator` / `op123` (`role="operator"`)
- `POST /api/auth/login` verifies credentials and creates an `AuthSession` bearer token row in SQLite; `GET /api/auth/me` resolves the current operator; `POST /api/auth/logout` revokes the token.

### Step 4: Incident Verification & Media Retention Workflow
- **Live Verification (`PATCH /api/incidents/{incident_id}/review`):** Logged-in operators inspect the captured evidence thumbnail in the Web Console or Mobile App and classify each `unreviewed` alert as either `confirmed` or `false_alarm`, recording `reviewed_by` and `review_note` in SQLite.
- **Evidence Protection & Retention Architecture:**
  - Currently, NetraAI writes annotated `.jpg` evidence snapshots on confirmed hazard triggers (`ai/screenshot.py`) gated by the 30-second cooldown timer (`AlertManager`), avoiding continuous disk video recording.
  - For extended multi-camera NVR deployments, NetraAI's schema supports extending snapshot storage into a rolling **60-frame RAM ring buffer** that writes 5-second `.mp4` clips only when an incident fires, sets an `is_protected = True` lock on `confirmed` incidents, and runs periodic retention cleanup over expired `unreviewed` and `false_alarm` media files.

---

## Section 3 — Complete Engineering Problems & Solutions Log

| # | Problem Encountered | Root Cause | Engineered Solution |
|---|---|---|---|
| 1 | **False Accident Alerts on Pedestrians (Zero Vehicles)** | Stand-alone `accident.pt` triggered on indoor limbs, furniture, or dense posture overlap when `vehicles == 0`. | Added a mandatory **vehicle-context guardrail** (`_accident_matches_vehicle` requiring at least 1 `car`/`bus`/`truck`/`motorcycle` box with IoU `> 0.05` or center proximity), raised `ACCIDENT_CONF_THRESHOLD` to `0.80`, and enforced a **4-frame consecutive streak**. |
| 2 | **False Flood Alerts (`39%`) on Indoor Walls & Windows** | Whole-frame classification mistook textured indoor brick walls, skin tones, and bright blown-out window glare for water reflections. | Restricted `flood.pt` inference to the **bottom 50% ground-plane ROI** (`frame[h // 2 :, :]`), added `_should_suppress_flood` for close-up persons (`>= 35%` area) and window glare (`>= 35%` pixels `>= 235` gray), applied a **`40%` noise floor** (displaying `0%`), and required **`>= 75%` for 5 consecutive frames**. |
| 3 | **Source-Specific False Triggers During Indoor Demos** | Running outdoor road/flood detectors on a desk webcam increased compute load and indoor false-trigger surface. | Implemented **smart model defaults by source** inside `SurveillanceStreamManager.start()`: `Local Webcam ("0")` initializes `Fire=ON, Crowd=ON, Accident=OFF, Flood=OFF`, whereas scenario clips and `Phone CCTV` enable all 4 models (each toggleable live via `POST /api/stream/models`). |
| 4 | **Backend Server Restarting Mid-Stream (`Failed to fetch`)** | Running `uvicorn --reload` watched the project folder and restarted the FastAPI worker whenever `incidents.db` or `incidents/*.jpg` was written. | Removed `--reload` from `Launch_Surveillance.bat`, `start.bat`, and `launcher.py`, moved model loading out of HTTP request handlers into a daemon warmup thread, and used a non-blocking `def` MJPEG generator. |
| 5 | **Complex Multi-App Setup for Phone CCTV Streaming** | Requiring separate third-party IP Webcam apps, firewall rules, and manual URL formatting caused setup friction and frame-queue lag on budget phones. | Built a 1-tap **`Act as CCTV`** mode directly into `mobile-app/App.js` using `expo-camera` + `useKeepAwake` + sequential `takePictureAsync({ quality: 0.35, skipProcessing: true })` `FormData` uploads (waiting for each HTTP response before capturing the next frame to prevent OOM/buffer bloat on devices such as Realme C11), paired with auto-start `POST /api/stream/push-frame` and `/cam` browser fallback. |
| 6 | **Campus/Institutional Wi-Fi Isolation & Cleartext HTTP** | Institutional Wi-Fi networks enforce client isolation (AP isolation) between laptops and phones, and Android blocks `http://` LAN traffic by default. | Configured **Mobile Hotspot** pairing, printed all local IPv4 addresses at startup (`GET /api/network-info` + QR codes in `Mobile Connect`), bound Uvicorn to `0.0.0.0:8000`, and enabled `usesCleartextTraffic: true` via `expo-build-properties` in `mobile-app/app.json`. |
| 7 | **Storage Exhaustion vs. Evidence Preservation** | Continuous raw CCTV recording fills local storage rapidly, while deleting everything loses legal/audit evidence. | Used **trigger-only evidence saving** (`incidents/` snapshots) with a 30s per-incident cooldown plus SQLite `Confirmed` / `False Alarm` audit states (`PATCH /api/incidents/{id}/review`), ready to pair with a 60-frame RAM ring buffer (`is_protected = True` locking for confirmed 5-second `.mp4` clips and scheduled expiry for unconfirmed alerts). |

---

## Section 4 — How to Interpret Model Health (For Reports & Viva Defense)

1. **Loss Curves (`train/box_loss`, `train/cls_loss` vs. `val/box_loss`, `val/cls_loss`):**
   - **Underfitting:** Both training loss and validation loss plateau at high values with low `mAP50` (`< 0.50`). This happens when the model is too small, lacks epochs, or sees noisy labels. *(Note: Run `diagnostics/model_health_audit.py` to inspect exact epoch-1 vs. epoch-8 trajectories for `fire_det` and `accident_det`.)*
   - **Overfitting:** Training loss approaches near-zero while validation loss stops improving and bends upward (memorizing training backgrounds instead of generalizing).
   - **Healthy Fit:** Training and validation losses decrease together smoothly with a small generalization gap and steadily climbing `mAP50`.
2. **Precision, Recall & `mAP`:**
   - **Precision** $= \frac{TP}{TP + FP}$ answers *"When NetraAI raises an alert, how often is it truly a hazard?"* Context guardrails (`vehicles >= 1`, ground ROI, persistence streaks) directly boost operational Precision.
   - **Recall** $= \frac{TP}{TP + FN}$ answers *"Out of all real incidents in the feed, what fraction did the detector catch?"*
   - **`mAP50` / `mAP50-95`:** Mean Average Precision at 0.50 IoU threshold (and averaged across 0.50 to 0.95 IoU), measuring both classification accuracy and localization tightness.
3. **Confusion Matrix (`runs/*/confusion_matrix.png`):**
   - Diagonal cells show correct predictions; off-diagonal cells reveal background false positives (e.g., bright window predicted as fire/flood) or missed foreground objects (`background FN`), guiding threshold calibration and negative-sample augmentation.

---

## Section 5 — Viva & Examiner Q&A Reference

- **Q: Why did you choose YOLOv8n over heavier models (YOLOv8x, Faster R-CNN, or Vision Transformers)?**  
  **A:** Surveillance systems must run continuously on standard CPUs or entry-level laptops at low latency. YOLOv8n contains ~3.0–3.2M parameters (~6.5 MB weights), delivering significantly lower per-frame latency than two-stage detectors (Faster R-CNN) or large ViT models while running multiple hazard models concurrently.
- **Q: Why did you exclude Retrieval-Augmented Generation (RAG) or VLM API calls from the live video loop?**  
  **A:** Invoking large Vision-Language Models or vector-store RAG pipelines per frame adds hundreds to thousands of milliseconds of round-trip latency and network dependency, collapsing real-time FPS below usable thresholds. NetraAI keeps real-time vision inference strictly deterministic and local, using structured rules and database audit logs instead.
- **Q: How does NetraAI prevent false positives in real indoor lighting?**  
  **A:** Through four layered guardrails in `ai/detect.py`: (1) spatial vehicle-box IoU/proximity verification for accidents, (2) bottom-50% ground-plane ROI cropping + glare/close-up suppression + `40%` noise floor for flood scoring, (3) `FIRE_CONFIRM_FRAMES=3`, `ACCIDENT_CONFIRM_FRAMES=4`, and `FLOOD_CONFIRM_FRAMES=5` temporal streak requirements, and (4) 30-second cooldown deduplication.
- **Q: How does mobile streaming avoid crashing low-RAM phones like Realme C11?**  
  **A:** Instead of opening a heavy WebRTC/RTSP server on the phone, NetraAI's `Act as CCTV` tab runs sequential `await fetch()` `FormData` JPEG uploads at `quality: 0.35`, capturing the next frame only after the server acknowledges the previous one so in-flight memory stays bounded to a single frame.
- **Q: What is the future scope of NetraAI?**  
  **A:** Exporting models to ONNX Runtime / TensorRT FP16 on edge GPUs, enabling multi-stream RTSP worker pools, adding automatic 5-second `.mp4` ring-buffer archival with `is_protected` expiry cleanup, and integrating encrypted remote syslog/webhooks for multi-site command centers.
