# Deployment approach

> The deployable pieces in this repo are the batch pipeline, the ONNX export, and the Dockerfile. The real-time design in
> section 3 is a proposal (not implemented here). The Dockerfile and export scripts have not been executed in the build environment.

## 1. Batch (offline footage) - what the repo does today
```
videos → [GPU] YOLO11 + tracker → crops → quality gate → OSNet → cache
       → [CPU] tracklets → constrained clustering → CSV/MOT, annotated videos, report
```
* GPU time is spent once per video (cached); re-association and tuning are CPU-only and take seconds.
* Run: `docker build -t cctrack . && docker run --gpus all -v $PWD/data:/app/data -v $PWD/outputs:/app/outputs cctrack`

## 2. Speed: profile first, then optimise
1. Measure per stage (detector ms/frame, embedding ms/crop, association s) - expect detection + embedding to dominate.
2. `scripts/export_models.py yolo --format engine` (TensorRT FP16) and `reid` (ONNX → `reid.backend=onnx`, TensorRT EP).
3. Reduce work without touching accuracy much: `detector.vid_stride: 2`, `quality.embed_stride` ↑, `max_embeds_per_track` ↓, smaller input `imgsz`.
4. **After every export or precision change, re-run `scripts/evaluate.py`** - FP16/INT8 shift similarity scores and thresholds may need re-tuning.
5. Batch embeddings across cameras on one GPU; one process per camera for decode + detect, one shared embedding worker.

## 3. Real-time (multiple live streams) - proposed architecture
```
RTSP cam 1..N → decode (NVDEC) → detector+tracker (per camera) ─┐
                                                                ├→ crop queue → batched Re-ID (one GPU worker)
quality gate (per box) ─────────────────────────────────────────┘          │
                                                                           ▼
                                     online gallery (global IDs)  ←  tracklet snapshots (embedding sets) every ~1-2 s
                                                                           │
                                                                           ▼
                                                           events / API (camera, local id, global id, bbox, time)
```
* Same similarity function, same cannot-link rule, same thresholds as the offline code; the difference is that identity
  decisions are made **incrementally** on growing tracklets, so use a *stricter* threshold plus a "tentative → confirmed" state
  (confirm a global ID only after N good embeddings agree) and allow later merges of two global IDs.
* Gallery maintenance: store a handful of prototypes per identity, drop prototypes older than T, cap size; time-to-live for identities.
* Fixed cameras: `gmc_method: none`; use camera topology / transition times as an extra constraint when known.
* Monitoring: per-stream FPS and queue depth, share of tracklets without embeddings, histogram of matched similarities (drift alarm), identity-switch rate on a labelled sample.
* Sizing is empirical: measure ms/frame of *your* detector size and ms/crop of OSNet on *your* GPU before promising a stream count.

## 4. Privacy / compliance
Re-identification of people is sensitive biometric-like processing. Keep only embeddings and IDs where possible, set retention limits,
restrict access, document the purpose, and check local law (e.g. GDPR / DPDP Act) and site policy before deploying outside a test.
