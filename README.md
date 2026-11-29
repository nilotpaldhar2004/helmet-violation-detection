# Helmet Violation Detection & Tracking

Detects riders **with / without helmets** in images, videos and a live webcam, tracks each rider with **ByteTrack**,
and logs every confirmed violation (timestamp, track ID, confidence, snapshot) to **SQLite**.

![demo](docs/demo.gif)

**Live demo:** _add your Hugging Face Space link here_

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

_TODO: add 4-5 sentences of your own observations (what fails, why, what you would try next)._

## How violations are counted
Every rider gets a ByteTrack ID. A track becomes a **confirmed violation** once it is classified `no_helmet`
in at least `MIN_HITS` frames (default 5) and in at least 50% of its frames. Each track is logged **once**, with a snapshot.
Compliance rate = riders without a violation / confirmed riders.

## Architecture
```mermaid
flowchart LR
  A[Image / Video / Webcam] --> B[FastAPI]
  B --> C[YOLO11 detector]
  C --> D[ByteTrack]
  D --> E[Violation logic]
  E --> F[(SQLite events)]
  E --> G[Dashboard + snapshots]
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /api/detect/image` | detect helmets in an image |
| `POST /api/detect/video` | track riders and log violations in a video |
| `WS /ws` | live webcam detection |
| `GET /api/runs`, `/api/events`, `/api/stats` | history and analytics |
| `GET /docs` | interactive API documentation |

## Run it
```bash
pip install -r requirements.txt
uvicorn app.api:app --port 8000      # open http://localhost:8000
```
Docker: `docker build -t helmet . && docker run -p 7860:7860 helmet`
Tests: `pip install -r requirements-dev.txt && pytest -q` (7 passed in 4.89s)

## Limitations
- Small dataset (about 1062 images): results are noisy and may not transfer to other cameras, countries or lighting.
- The model detects `helmet` / `no_helmet` per person or head; it does not link a rider to a specific motorcycle or detect triple riding.
- ID switches or occlusion can double-count a rider; `MIN_HITS` reduces, but does not remove, false violations.
- Webcam inference runs on the server, so speed depends on the host and network.
- Check the dataset licence before redistributing the data or weights.

## Dataset
*Helmet Detection* (Kaggle, `andrewmvd/helmet-detection`), converted from Pascal VOC to YOLO format, with a seeded 70/15/15 split.
