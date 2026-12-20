# Cross-Camera Tracking - Technical Report

_Template used by `scripts/make_report.py` (`outputs/<run>/metrics.md` fills the measured section)._

## 1. Problem and Setup

Maintain consistent Global Person IDs across overlapping and non-overlapping camera feeds without merging distinct people who wear similar outfits or pass through tight doorways together.

{{RUN_SUMMARY}}

## 2. Pipeline Architecture

1. **Detection** — YOLOv11 (`yolo11m.pt`, `imgsz=640`, `iou=0.45`) tuned to suppress duplicate boxes while retaining hallway recall.
2. **Single-Camera Tracking** — BoT-SORT with `gmc_method: none` (fixed cameras) and dynamic `track_buffer_sec` scaled to effective frame rate (`fps / vid_stride`).
3. **Quality-Gated Re-ID** — Rejects crops failing size, aspect ratio, confidence, border-truncation, sharpness, or `>35%` mutual occlusion checks; weighs accepted crops by composite quality.
4. **OSNet-AIN Features** — `osnet_ain_x1_0` (`pre_relu_parts`, 1536-d global BNNeck + upper/lower halves with horizontal flip TTA) paired with torso/legs HSV clothing signatures.
5. **Tracklets & Deduplication** — Splits raw tracks where centered embedding similarity drops across candidate cuts; merges overlapping twin NMS detections inside the same camera.
6. **Constrained Global Association** — Centers features (`center_mode: global`), scores tracklets via `0.65 * cos(mean) + 0.35 * chamfer(prototypes)`, and runs average-linkage agglomerative clustering under hard same-camera overlap cannot-link constraints, dual-part HSV vetoes, short-tracklet evidence floors, and ambiguity deferral.

## 3. Evaluation Methodology

* **Ground Truth Splits**: Separate `tune_boxes` and held-out `test_boxes` MOT ground-truth splits under `data/ground_truth/` (plus optional CSV track labels).
* **Detection**: Precision, Recall, F1, AP@0.5 against tracker output boxes.
* **Tracking**: Per-camera CLEAR-MOT (MOTA, MOTP, FP, FN, ID switches).
* **Cross-Camera Identity**: Pooled IDF1/IDP/IDR, HOTA (DetA, AssA), identity accuracy, cluster purity/completeness, cross-camera false/missed match counts, and Rank-1 / mAP retrieval.
* **Baselines**: Every run compares Global IDs against the raw per-camera tracker (`raw_tracker`).
* **Test Suite**: Automated unit, API/security, and synthetic pipeline tests verified via `pytest`.

## 4. Results (Measured)

{{METRICS}}

## 5. Engineering Findings & Limitations

* **Doorway ID separation & twin boxes**: Tightening detector NMS IoU (`0.45`), adding tracklet NMS deduplication, and tuning `track_buffer_sec` eliminate twin boxes and cut false cross-camera merges sharply.
* **Raw cosine crowding**: Off-the-shelf Re-ID vectors sit in a narrow positive cone, compressing different-person similarities near threshold; global centering separates same- vs different-person score distributions cleanly.
* **Conservative mismatch prevention**: Requiring dual torso/leg color consistency (`color_veto_threshold`), multi-frame cross-camera evidence (`min_cross_frames`, `min_cross_embeddings`), and rival ambiguity deferral prevents chain collapses (`G45 -> G15`, `G28 -> G17` recovered cleanly).
* **Known limits**: Subjects wearing near-identical clothing (e.g., white shirts + dark trousers) across low-resolution or top-down views remain challenging for appearance-only Re-ID and benefit most from target-domain fine-tuning.

## 6. Deployment & Monitoring

Run offline batches via `scripts/run_pipeline.py` and explore outputs interactively in the local `TraceGrid` dashboard (`scripts/run_dashboard.py`). See `docs/DEPLOYMENT.md` for ONNX/TensorRT export and live RTSP edge design.
