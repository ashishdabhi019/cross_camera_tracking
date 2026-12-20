# Deployment Guide

Local batch processing and model export are ready out of the box across CUDA GPUs, Apple Silicon (MPS), and CPU. Section 3 outlines how the same tracking and association core scales to live multi-camera RTSP streams.

## 1. Batch Processing (Offline Footage)

```text
videos -> [GPU/MPS] YOLO11 + BoT-SORT -> crop quality gate -> OSNet-AIN -> cache
       -> [CPU]     tracklet purifier -> constrained clustering -> CSV/MOT/reports -> Dashboard UI
```

* Detection and Re-ID features run once per video and are cached with config and weight file signatures (`outputs/<run>/cache/`).
* Re-association, error analysis, threshold sweeps, and web dashboard inspection run completely on CPU.
* Docker run (mount `./models`, `./data`, and `./outputs`):

```bash
docker build -t tracegrid .
docker run --gpus all -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" tracegrid
```

## 2. Export & Speed Optimization

1. **Profile each stage** before tuning down resolution: detector inference (`detector.imgsz`, `detector.vid_stride`) and Re-ID crop batching (`quality.embed_stride`) dominate runtime.
2. **Export for TensorRT / ONNX Runtime** (`scripts/export_models.py`):
   ```bash
   python scripts/export_models.py reid --model-name osnet_ain_x1_0 --weights models/osnet_ain_x1_0_msmt17.pt
   python scripts/export_models.py yolo --yolo yolo11m.pt --format engine --imgsz 640
   ```
   Then run with `--set reid.backend=onnx --set reid.onnx_path=models/osnet_ain_x1_0_msmt17.onnx`.
   > Note: `scripts/export_models.py reid` exports the standard model backbone output; verify `reid.feature_mode` and re-run `scripts/evaluate.py` whenever precision changes (`FP16`/`INT8`) because cosine score scales can shift slightly.
3. **Saturated stationary tracks**: tracks already holding `max_embeds_per_track` samples automatically throttle refresh embeddings to `embed_stride * 8` frames while still re-embedding immediately on occlusion recovery.

## 3. Live RTSP Multi-Stream Architecture (Target Edge Design)

```text
RTSP cam 1..N -> decode -> YOLO11 + BoT-SORT (per stream) --+
                                                             +-> shared batch Re-ID worker
quality gate (size, blur, border, occlusion) ----------------+              |
                                                                            v
                         online global gallery  <--  tracklet summaries every ~1-2 s
                                    |
                                    v
                       REST / MJPEG dashboard & alerts
```

Design rules when adapting the offline clustering core to live streams:
* Use stricter matching thresholds plus a **tentative -> confirmed** promotion rule (promote only after multiple unoccluded crops agree and surpass `ambiguity_margin`).
* Maintain bounded FIFO + quality-weighted prototypes per Global ID with TTL eviction for inactive identities.
* Keep `gmc_method: none` on fixed cameras and enforce per-camera topology / minimum transition intervals where known.
* Monitor per-stream effective FPS, embedding queue depth, percentage of orphan tracks, and cross-camera score histograms to detect camera drift early.

## 4. Privacy & Compliance

Person re-identification processes biometric-like visual descriptors. Store embeddings and IDs locally, enforce retention schedules, restrict host access to authorized operators, and comply with site privacy policies and local regulations.
