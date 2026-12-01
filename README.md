<div align="center">

# Helmet Violation Detection

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-111F68?style=flat-square&logoColor=white)
![PyTorch CPU / ONNX Runtime](https://img.shields.io/badge/PyTorch_CPU_%2F_ONNX_Runtime-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Status: Live](https://img.shields.io/badge/Status-Live-brightgreen?style=flat-square)

**Helmet and no-helmet detection with ByteTrack rider tracking, confirmed-violation logging and per-session isolation.**

[Live Demo](https://nilotpal-ai.duckdns.org/) · [GitHub Repo](https://github.com/nilotpaldhar2004/helmet-violation-detection) · [API Docs](https://nilotpal-ai.duckdns.org/docs)

</div>

Detects riders **with / without helmets** in images, videos and a live webcam, tracks each rider with **ByteTrack**,
and logs every confirmed violation (timestamp, track ID, confidence, snapshot) to **SQLite**.

![demo](docs/demo.gif)

🚀 **[Live Web App (HTTPS)](https://nilotpal-ai.duckdns.org/)**

> **Demo note:** The live demo runs over plain HTTP on AWS EC2, with per-session isolation and automatic 20-minute cleanup. Please do not upload sensitive footage to the public demo. Browsers generally allow camera access only on HTTPS or localhost, so live webcam mode may not work on the HTTP demo; image and video uploads are unaffected, and webcam mode works when you run the app locally.

## Highlights
- **Two-stage motorcycle gate:** a `yolo11n` detector (COCO class 3, motorcycle) restricts head/helmet boxes to rider zones above and around motorcycles, so heads and helmets elsewhere in the frame are ignored. Controlled by `MOTO_GATE_ENABLED` and `MOTO_CONF`.
- **Class-aware confidence filtering:** helmet-class detections below `HELMET_MIN_CONF` (default `0.72`) are filtered out.
- **Temporal smoothing:** a rolling majority vote over `SMOOTH_WINDOW` frames (default `7`) stabilises each track's label before violation logic runs.
- **Violation confirmation:** a track is a confirmed violation only after `MIN_HITS` (default `5`) `no_helmet` frames and at least 50% of its frames. Each track is logged once, with a snapshot.
- **Browser-compatible video output:** tracked videos are re-encoded with `ffmpeg` (H.264 `libx264`, `yuv420p`, `+faststart`) so they play directly in the dashboard.
- **Per-session isolation:** runs, events, snapshots and media are scoped per session (`X-Session-ID` header or `session_id` parameter) in SQLite and on disk.
- **Automatic cleanup:** the dashboard calls `POST /api/cleanup` with `navigator.sendBeacon` on tab close or refresh, `DELETE /api/history` clears a session on demand, and `cleanup_expired` removes expired sessions (default `20` minutes).
- **CPU-friendly Docker image:** `python:3.10-slim` with CPU PyTorch, `onnxruntime` and `ffmpeg`; the ONNX export runs during the image build.

## Results (held-out test set)

Model: `B_n_unfrozen_s1` (best seed of the best setup, selected on **validation** mAP50-95; the test set was used only for the final report).

| Precision | Recall | mAP@0.5 | mAP@0.5:95 | Params |
|---|---|---|---|---|
| 0.763 | 0.763 | 0.776 | 0.467 | 2.61 M |

Per-class AP@0.5: helmet 0.834, no_helmet 0.719

### Ablation: mean ± std over 3 seeds
| setup        |   seeds | val mAP50-95   | test precision   | test recall   | test mAP50    | test mAP50-95   |
|:-------------|--------:|:---------------|:-----------------|:--------------|:--------------|:----------------|
| B_n_unfrozen |       3 | 0.490 ± 0.003  | 0.747 ± 0.015    | 0.779 ± 0.019 | 0.758 ± 0.019 | 0.455 ± 0.011   |
| C_s_unfrozen |       3 | 0.468 ± 0.016  | 0.757 ± 0.050    | 0.747 ± 0.057 | 0.753 ± 0.011 | 0.442 ± 0.011   |

_With only about 115 test images, small differences between runs can be noise._

<details><summary>All runs</summary>

| run             |   params_M |   val mAP50-95 |   test precision |   test recall |   test mAP50 |   test mAP50-95 |   GPU ms (val, model only) | selected   |
|:----------------|-----------:|---------------:|-----------------:|--------------:|-------------:|----------------:|---------------------------:|:-----------|
| B_n_unfrozen_s0 |       2.61 |          0.49  |            0.733 |         0.8   |        0.739 |           0.452 |                        5.7 |            |
| B_n_unfrozen_s1 |       2.61 |          0.493 |            0.763 |         0.763 |        0.776 |           0.467 |                        5.2 | yes        |
| B_n_unfrozen_s2 |       2.61 |          0.487 |            0.744 |         0.773 |        0.76  |           0.447 |                        5.4 |            |
| C_s_unfrozen_s0 |       9.43 |          0.484 |            0.798 |         0.712 |        0.759 |           0.454 |                       13.7 |            |
| C_s_unfrozen_s1 |       9.43 |          0.452 |            0.702 |         0.813 |        0.759 |           0.431 |                       13.8 |            |
| C_s_unfrozen_s2 |       9.43 |          0.467 |            0.772 |         0.717 |        0.74  |           0.442 |                       13.5 |            |

</details>

### Dataset split
| split   |   images |   helmet |   no_helmet |
|:--------|---------:|---------:|------------:|
| train   |      835 |      658 |         889 |
| val     |      113 |      167 |          55 |
| test    |      114 |      127 |          88 |

### Inference speed
| setup                 |   ms / frame |   FPS |
|:----------------------|-------------:|------:|
| PyTorch GPU (T4), 640 |         10.6 |  94.6 |
| PyTorch CPU, 640      |         56.6 |  17.7 |
| PyTorch CPU, 416      |         35.4 |  28.3 |
| ONNX Runtime CPU, 640 |         61.2 |  16.3 |

_Single-image, end-to-end latency (includes pre/post-processing). Numbers vary between runs and hardware._

![confusion matrix](docs/confusion_matrix.png)
![training curves](docs/training_curves.png)

## Error analysis (test set, IoU 0.5, conf 0.25)
Overall recall: **0.726** · false positives: **49** · missed boxes: **59**

Recall by object size
| bucket   |   boxes |   recall |
|:---------|--------:|---------:|
| small    |      72 |    0.486 |
| medium   |      71 |    0.831 |
| large    |      72 |    0.861 |

Recall by image brightness
| bucket   |   boxes |   recall |
|:---------|--------:|---------:|
| dark     |      72 |    0.639 |
| medium   |      72 |    0.764 |
| bright   |      71 |    0.775 |

Recall by class
| cls       |   boxes |   recall |
|:----------|--------:|---------:|
| helmet    |     127 |    0.709 |
| no_helmet |      88 |    0.75  |

![failure cases](docs/failure_cases.png)

### Observations
- **Small boxes are the main weakness.** Recall is 0.486 for small boxes versus 0.831 (medium) and 0.861 (large). At 640 px input, a distant rider's head covers few pixels after downsampling, and the 2.61 M-parameter nano model has limited capacity to resolve such detail. This is the likely cause, not a verified one.
- **Dark images lose recall too** (0.639 versus 0.764 medium and 0.775 bright), most likely because low contrast hides head and helmet edges. The brightness distribution of the training split has not been checked, so under-representation of low-light data is untested.
- **Helmet versus no_helmet recall** (0.709 versus 0.750) differs by about 0.04 on 127 and 88 boxes, which is within the noise expected at this test size. These figures were measured at conf 0.25, so they do not include the stricter runtime `HELMET_MIN_CONF=0.72` filter. Raising the helmet threshold trades helmet-class recall for precision, so helmet recall in the deployed app should be lower than 0.709. The end-to-end effect of that filter has not been measured.
- **Next steps:**
  1. Feed the detector higher-resolution or cropped rider regions (the motorcycle gate already localises them) to help small boxes.
  2. Add low-light training data or brightness augmentation, then re-check the dark bucket.
  3. Calibrate `HELMET_MIN_CONF`, `MIN_HITS` and `SMOOTH_WINDOW` on the validation set, and report the test set once at the end.

## How violations are counted
Every rider gets a ByteTrack ID. Detections pass through the motorcycle gate (rider zones only) and the class-aware confidence filter (`HELMET_MIN_CONF`), and each track's label is smoothed with a rolling majority vote over the last `SMOOTH_WINDOW` frames. A track becomes a **confirmed violation** once it is classified `no_helmet`
in at least `MIN_HITS` frames (default 5) and in at least 50% of its frames. Each track is logged **once**, with a snapshot.
Compliance rate = riders without a violation / confirmed riders.

## Architecture
```mermaid
flowchart LR
  A["Image / Video / Webcam"] --> B["FastAPI"]
  B --> C["YOLO11 helmet / no_helmet detector"]
  B --> M["yolo11n motorcycle gate (COCO class 3)"]
  C --> G["Rider-zone filter + HELMET_MIN_CONF"]
  M --> G
  G --> D["ByteTrack"]
  D --> S["Majority-vote smoothing (SMOOTH_WINDOW)"]
  S --> E["Violation logic (MIN_HITS, 50% ratio)"]
  E --> F[("SQLite events, per session")]
  E --> H["Dashboard + snapshots"]
  E --> V["ffmpeg H.264 tracked video"]
```

## API
Send an `X-Session-ID` header (or the `session_id` parameter) so runs, events, snapshots and media stay isolated per session. Interactive documentation for the live demo is at [http://13.211.188.82/docs](http://13.211.188.82/docs).

| Endpoint | Purpose |
|---|---|
| `POST /api/detect/image` | detect helmets in an image |
| `POST /api/detect/video` | track riders and log violations in a video |
| `WS /ws` | live webcam detection |
| `GET /api/runs`, `/api/events`, `/api/stats` | history and analytics |
| `DELETE /api/history` | clear the current session's runs, events, snapshots and media |
| `POST /api/cleanup` | session cleanup, called by the dashboard via `navigator.sendBeacon` on tab close or refresh |
| `GET /docs` | interactive API documentation |

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| `MOTO_GATE_ENABLED` | `1` | Turn the motorcycle gate on or off |
| `MOTO_CONF` | `0.25` | Confidence threshold for the motorcycle detector |
| `HELMET_MIN_CONF` | `0.72` | Minimum confidence for helmet-class detections |
| `SMOOTH_WINDOW` | `7` | Frames in the rolling majority-vote window |
| `MIN_HITS` | `5` | Minimum `no_helmet` frames before a track can be a confirmed violation |
| `DB_PATH` | `data/events.db` | Path of the SQLite database file |
| `RESULTS_DIR` | `results` | Output directory for snapshots and tracked media |
| `MAX_VIDEO_FRAMES` | `1500` | Maximum number of frames processed per video |

A track must also be `no_helmet` in at least 50% of its frames. Expired sessions are removed by `cleanup_expired` (default 20 minutes).

## Run it
```bash
pip install -r requirements.txt
uvicorn app.api:app --port 8000      # open http://localhost:8000
```
Docker (listens on port `7860`, so open http://localhost:7860):
```bash
docker build -t helmet . && docker run -p 7860:7860 helmet
```
The image is based on `python:3.10-slim` with CPU PyTorch, `onnxruntime` and `ffmpeg`, and exports the ONNX model during the build.

Tests: `pip install -r requirements-dev.txt && pytest -q` (7 passed in 4.89s)

## Project structure
```
app/api.py            FastAPI routes, session handling, cleanup endpoints
app/engine.py         detection, motorcycle gate, filtering, smoothing, tracking, violation logic
app/db.py             SQLite store for runs, events and sessions, expired-session cleanup
app/static/index.html dashboard UI
tests/test_api.py     API tests
tests/sample.jpg      sample image for the tests
conftest.py           pytest configuration
docs/                 demo.gif, confusion_matrix.png, training_curves.png, failure_cases.png
Dockerfile            CPU image (python:3.10-slim, ffmpeg, onnxruntime, ONNX export at build)
requirements.txt      runtime dependencies
requirements-dev.txt  test dependencies
```

## Limitations
- Small dataset (about 1062 images): results are noisy and may not transfer to other cameras, countries or lighting.
- The reported metrics evaluate the detector on the held-out test set. They do not measure the full pipeline with the motorcycle gate, confidence filter and smoothing.
- The motorcycle gate depends on a COCO motorcycle detection: a rider whose motorcycle is missed or heavily occluded can be filtered out.
- The model detects `helmet` / `no_helmet` per person or head; it does not link a rider to a specific motorcycle or detect triple riding.
- ID switches or occlusion can double-count a rider; `MIN_HITS` and smoothing reduce, but do not remove, false violations.
- Webcam inference runs on the server, so speed depends on the host and network.
- Check the dataset licence before redistributing the data or weights.

## Dataset
*Helmet Detection* (Kaggle, `andrewmvd/helmet-detection`), converted from Pascal VOC to YOLO format, with a seeded 70/15/15 split.

## Author / Repository
Built by **Nilotpal Dhar** ([@nilotpaldhar2004](https://github.com/nilotpaldhar2004)), focused on Python, AI/ML and deep learning.

- **Live Demo:** [Try Real-Time Helmet Violation Detection](https://nilotpal-ai.duckdns.org/)
- Repository: [https://github.com/nilotpaldhar2004/helmet-violation-detection](https://github.com/nilotpaldhar2004/helmet-violation-detection)
- GitHub profile: [https://github.com/nilotpaldhar2004](https://github.com/nilotpaldhar2004)
