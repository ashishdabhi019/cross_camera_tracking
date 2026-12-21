# Cross-Camera Person Tracking

Multi-camera person detection, tracking, and cross-camera re-identification (`TraceGrid`) designed for local execution on GPU, Apple Silicon (MPS), or NVIDIA Jetson / edge hardware.

Each camera stream runs single-camera detection and tracking independently, filters out blurred or heavily occluded crops, extracts appearance descriptors with `osnet_ain_x1_0`, splits ID-switched tracklets, and assigns consistent Global IDs across cameras using constrained agglomerative clustering.

## Output Footage Showcase (`outputs/showcase/`)

Annotated H.264 (`960x540 @ 6.25 fps`) output videos rendered directly from our `full_2hr` run (`1,695` tracklets -> `432` Global IDs, `61` cross-camera) on the assigned 4-camera reference recordings (~30 minutes per camera, compressed below GitHub's file-size limit):

- **Full ~30-Min Synchronized 4-Camera Mosaics** (`00:00–30:10`): [`mosaic_4cam_00m_10m.mp4`](outputs/showcase/mosaic_4cam_00m_10m.mp4) (`35.57 MB`), [`mosaic_4cam_10m_20m.mp4`](outputs/showcase/mosaic_4cam_10m_20m.mp4) (`35.52 MB`), [`mosaic_4cam_20m_30m.mp4`](outputs/showcase/mosaic_4cam_20m_30m.mp4) (`36.10 MB`)
- **Per-Camera Annotated Feeds (`00:00–10:00`)**: [`bullpen_camera_1.mp4`](outputs/showcase/annotated/bullpen_camera_1.mp4), [`bullpen_camera_2.mp4`](outputs/showcase/annotated/bullpen_camera_2.mp4), [`entrance_camera_1.mp4`](outputs/showcase/annotated/entrance_camera_1.mp4), [`entrance_camera_2.mp4`](outputs/showcase/annotated/entrance_camera_2.mp4)
- **Visual Galleries & Metrics**: 61 cross-camera contact sheets in [`outputs/showcase/gallery/`](outputs/showcase/gallery/) (e.g. [`G026.jpg`](outputs/showcase/gallery/G026.jpg), [`G029.jpg`](outputs/showcase/gallery/G029.jpg), [`G023.jpg`](outputs/showcase/gallery/G023.jpg), [`G030.jpg`](outputs/showcase/gallery/G030.jpg)), [`timeline.png`](outputs/showcase/timeline.png), [`similarity_hist.png`](outputs/showcase/similarity_hist.png), [`metrics.md`](outputs/showcase/metrics.md) — see [`outputs/showcase/README.md`](outputs/showcase/README.md) for the full index.

## Pipeline Overview

1. **Detection & Single-Camera Tracking** (`tracking.py`)
   - YOLOv11 (`yolo11m.pt`, `imgsz=640`, `iou=0.45`) with BoT-SORT or ByteTrack (`track_buffer_sec=3.0`, scaled to effective FPS).
2. **Quality-Gated Re-ID Extraction** (`quality.py`, `reid.py`, `extract.py`)
   - Rejects tiny, low-confidence, blurred, border-truncated, or heavily occluded (`>35%` overlap) boxes before computing embeddings.
   - Extracts 1536-d `pre_relu_parts` features (global BNNeck + upper/lower body halves) with horizontal flip TTA using `osnet_ain_x1_0` (`torchreid` or exported `onnx` runtime), plus HSV torso/legs color signatures.
3. **Tracklet Purifier & Deduplication** (`tracklets.py`)
   - Splits raw tracker tracks when appearance similarity drops across candidate cut points (`center_for_split=true`, `threshold=0.40`).
   - Merges duplicate overlapping NMS bounding tracks inside the same camera (`dedup`).
4. **Constrained Global Association** (`association.py`)
   - Centers embeddings (`center_mode=global`) to remove shared backbone bias.
   - Scores tracklet pairs with `0.65 * cos(mean) + 0.35 * chamfer(prototypes)` plus same-camera motion continuity bonuses.
   - Applies hard cannot-link overlap constraints, dual-part HSV clothing vetoes, short-tracklet evidence gates, and ambiguity deferral so uncertain lookalikes stay separate instead of forming false identity chains.
5. **Local Monitoring Dashboard (`TraceGrid`)** (`dashboard_api.py`, `frontend/`)
   - Lightweight React + Vite + Python HTTP UI serving real pipeline artifacts (`tracks.csv`, `tracklets.csv`, `similarity.npz`, `metrics.json`, annotated MP4s, gallery sheets) and live `psutil` hardware telemetry.

## Repository Structure

```text
configs/default.yaml        Pipeline hyperparameters and backend switches
data/
  videos/                   Input camera footage (<camera>.mp4)
  ground_truth/             Tuning and held-out MOT boxes & CSV track labels
  tracks/                   Optional precomputed single-camera MOT track files
docs/                       Tuning guide, deployment architecture, report template
frontend/                   React + Vite monitoring & analytics dashboard UI
models/                     Downloaded detection and Re-ID checkpoints
outputs/                    Saved per-run caches, CSVs, videos, reports, metrics
scripts/                    CLI entry points (pipeline, dashboard, tuning, evaluation)
src/cctrack/                Core tracking, Re-ID, association, rendering & API package
tests/                      Unit and synthetic end-to-end tests
```

## Setup

Python 3.10+ (and Node.js 18+ if building the dashboard UI).

```bash
python -m venv .venv
source .venv/bin/activate

# Install PyTorch matching your system (CUDA / Apple MPS / CPU) first, then:
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: pytest + onnx export verification

# Download YOLOv11m + OSNet-AIN x1.0 (MSMT17) weights
python scripts/download_models.py --check
```

### Build the Local Dashboard UI

```bash
npm --prefix frontend install
npm --prefix frontend run build
```

## Usage

### 1. Run the Tracking Pipeline

Place camera videos under `data/videos/` (filename stem becomes the camera name):

```bash
python scripts/run_pipeline.py --videos-dir data/videos --run-name full_run
```

Skip rendering videos for faster iteration or override any config key:

```bash
python scripts/run_pipeline.py \
  --videos-dir data/videos \
  --run-name exp1 \
  --set detector.vid_stride=2 \
  --set detector.device=mps \
  --set reid.device=mps \
  --no-render
```

Detections and embeddings are cached under `outputs/<run_name>/cache/` with a signature covering model weights and config parameters. Re-running with association or tracklet changes reuses the cache cleanly in seconds.

### 2. Launch the Dashboard

```bash
python scripts/run_dashboard.py --host 127.0.0.1 --port 8787
```

Open `http://127.0.0.1:8787` to inspect live camera feeds, scrub frame-by-frame overlays, audit uncertain pairs, review identities (saved to `review_log.json`), and monitor CPU/memory/GPU state.

### 3. Evaluate & Tune

```bash
# Generate blind contact sheets + CSV for track-level labeling
python scripts/make_label_template.py --run outputs/full_run

# Evaluate against MOT boxes or track labels
python scripts/evaluate.py --run outputs/full_run --gt data/ground_truth/test_boxes

# Plot same-person vs different-person similarity distributions
python scripts/similarity_report.py --run outputs/full_run --gt data/ground_truth/test_boxes

# Sweep association thresholds on cached tracklets (CPU only)
python scripts/tune.py --run outputs/full_run --gt data/ground_truth/tune_boxes \
  --grid association.cross_cam_threshold=0.32,0.35,0.38 \
  --grid association.pair_floor_margin=0.14,0.17,0.20

# Inspect remaining false matches, missed matches, and impure tracklets
python scripts/analyze_errors.py --run outputs/full_run --gt data/ground_truth/test_boxes
```

## Validated Results (Held-Out `test_boxes` Split)

| Run | Tracklets | GIDs (Multi-Cam) | Identity Acc | Pooled IDF1 | Cluster Purity | Cross-Cam False / Missed |
|---|---|---|---|---|---|---|
| `first10` (baseline) | 474 | 79 (23) | 59.82% | 59.56% | 60.71% | 61 / 8 |
| `first10_improved` | 629 | 213 (40) | 71.96% | 65.81% | 83.18% | 12 / 8 |
| `full_2hr` (4 cams, ~2h) | 1695 | 432 (61) | 72.38% | 65.80% | 86.67% | 8 / 10 |

See [`docs/TUNING.md`](docs/TUNING.md) for threshold tuning rules and [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for ONNX / TensorRT export notes.

## Key Configuration (`configs/default.yaml`)

| Parameter | Default | Purpose |
|---|---|---|
| `detector.weights` / `imgsz` / `iou` | `yolo11m.pt` / `640` / `0.45` | Person detector resolution and overlap NMS cutoff |
| `tracker.type` / `track_buffer_sec` | `botsort` / `3.0` | FPS-scaled active track retention time |
| `reid.model_name` / `feature_mode` | `osnet_ain_x1_0` / `pre_relu_parts` | Global + upper/lower half BNNeck embeddings |
| `quality.max_occlusion` / `min_quality` | `0.35` / `0.35` | Prevents occluded or blurry crops from polluting gallery features |
| `association.cross_cam_threshold` | `0.35` | Centered cosine threshold for merging across cameras |
| `association.confirmed_threshold` | `0.46` | Score required for `confirmed` identity tier |
| `association.color_veto_threshold` | `0.45` | Dual torso + legs HSV color check blocking mismatched outfits |
| `association.ambiguity_margin` | `0.03` | Defers borderline merges when two rivals are nearly tied |

## Tests

```bash
python -m pytest tests/ -v
```

`tests/test_dashboard_api.py` and the synthetic/unit suite run without GPU weights (1 ONNX roundtrip test skips automatically if `onnx` is not installed). A standalone smoke demo also runs on CPU without real videos:

```bash
python scripts/demo_synthetic.py
```
