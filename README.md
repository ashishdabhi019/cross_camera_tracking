# Cross-Camera Person Tracking

Detect, track and **re-identify the same person across several camera videos**, keeping identities consistent
and false matches low. YOLO11 (detection) → BoT-SORT / ByteTrack (per-camera tracking) → OSNet Re-ID embeddings
(cosine similarity) → constrained global association → annotated videos, identity gallery, report, evaluation.

> **Read this first - what is and is not verified**
> * Verified here (34 automated tests, plus runs on a synthetic 3-camera scene with exact ground truth):
>   the association logic, tracklet splitting, evaluation metrics, label/GT tooling, rendering, the ONNX path.
> * **Not executed in the environment that produced this code** (no GPU, no PyTorch, no real videos):
>   the YOLO11/BoT-SORT call (`tracking.py`), the OSNet/torchreid loader (`reid.py`), model download and export scripts.
>   They follow the documented APIs of ultralytics / torchreid and are small, but expect to fix a line or two on first run.
> * **No accuracy number for your footage exists yet.** Nobody can promise 97 % without your videos and labelled
>   ground truth. This repo gives you the means to *measure* it honestly and the levers to push it up (section 6).

## 1. How it works (one paragraph per stage)

| Stage | What happens | Why it reduces errors |
|---|---|---|
| 1 Detect + track (per camera) | YOLO11 person boxes, BoT-SORT or ByteTrack IDs (tuned params, `configs/default.yaml`) | the tracker only has to be good *inside one camera* |
| 2 Quality-gated Re-ID | every N-th box is cropped; crops that are small, blurry, truncated or occluded are **not embedded**; OSNet (+ flip TTA) gives a 512-d L2-normalised vector | bad crops are the #1 cause of false matches |
| 3 Tracklets | one raw track = one tracklet; if its appearance changes abruptly it is **split** (= the tracker swapped two people) | one swapped ID would otherwise poison every later decision |
| 4 Global association | all tracklet pairs are scored (mean-embedding cosine blended with prototype "chamfer" similarity, + motion bonus for same-camera continuations); **constrained average-linkage clustering** merges tracklets while: similarity ≥ threshold, no member pair is far below it, and the *cannot-link* rule holds (one person cannot be two overlapping tracklets in one camera) | offline, whole-tracklet evidence, hard constraints, no chaining |
| 5 Outputs | `tracks.csv`, MOT files, annotated videos, multi-camera mosaic, per-identity gallery, timeline, HTML report | easy to inspect and demonstrate |

Why not the classic "match every frame to a gallery"? One wrong frame-level decision creates a wrong identity that
persists; tracklet-level, constrained clustering makes one decision per tracklet pair with all the evidence.

## 2. Folder layout

```
configs/default.yaml        every tunable in one place
data/videos/                <- PUT YOUR VIDEOS HERE  (camera name = file name)
data/ground_truth/          optional MOT-format GT  <camera>.txt
data/tracks/                optional: tracks you already have (MOT format), see section 8
models/                     weights (downloaded)
outputs/<run_name>/         everything a run produces
scripts/                    run_pipeline, evaluate, tune, similarity_report, analyze_errors, make_label_template,
                            download_models, export_models, demo_synthetic, make_report
src/cctrack/                library  (tracking, extract, reid, quality, tracklets, association, render, evaluation/)
tests/                      pytest suite + synthetic scene generator
docs/                       REPORT.md (deliverable template), TUNING.md, DEPLOYMENT.md
Dockerfile
```

## 3. Install

Python ≥ 3.10. A CUDA GPU is strongly recommended (CPU works, slowly).

```bash
python -m venv .venv && source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # choose your CUDA from pytorch.org
pip install -r requirements.txt
pip install git+https://github.com/KaiyangZhou/deep-person-reid.git                # torchreid (OSNet)
python scripts/download_models.py --check                    # YOLO11m + OSNet x1.0 (MSMT17), loads them as a sanity check
```

No GPU / no torchreid yet? `python scripts/demo_synthetic.py` runs the whole chain on a built-in synthetic scene
and `python -m pytest tests -q` runs the tests - neither needs weights.

## 4. Run on your videos

```bash
cp /path/to/your/videos/*.mp4 data/videos/          # one file per camera
python scripts/run_pipeline.py                      # -> outputs/run1/report.html
```
Open `outputs/run1/report.html`: mosaic video, per-camera annotated videos, identity timeline, **identity gallery**
(crops of each global ID - mistakes are visible at a glance), summary.

Detections + embeddings are cached in `outputs/<run>/cache/`. Changing association/splitting settings and re-running is
then fast; changing detector / tracker / Re-ID / quality settings re-extracts automatically.

```bash
python scripts/run_pipeline.py --run-name exp2 --set association.cross_cam_threshold=0.68 --set tracker.type=bytetrack
```

## 5. Ground truth and evaluation (how the accuracy is measured)

Pick one - the cheaper one is enough to get a trustworthy identity number:

**A. Label tracks (recommended, ~minutes).**
```bash
python scripts/make_label_template.py --run outputs/run1     # contact sheets + labels_template.csv
# fill true_id: same integer for the same real person in EVERY camera; -1 = not a person.
# a track containing two people -> one row per person with start_frame / end_frame.
# Do not look at the system's predicted IDs while labelling (the sheets don't show them).
python scripts/evaluate.py --run outputs/run1 --labels outputs/run1/labels_template.csv
```
**B. Frame-level boxes** (CVAT, MOT export) → `data/ground_truth/<camera>.txt` with `frame,id,x,y,w,h,1,1,1`
(`id` = global identity, same in all cameras, frames 1-based):
```bash
python scripts/evaluate.py --run outputs/run1 --gt data/ground_truth
```
B additionally gives **detection** (precision / recall / F1 / AP50) and **tracking** (MOTA, MOTP, ID switches) numbers.

What you get (`outputs/run1/metrics.md|json`), always **ours vs. the raw tracker**:

| Metric | Meaning |
|---|---|
| identity accuracy / IDF1 (pooled over all cameras) | share of detections with the right identity under the best 1-to-1 mapping. *This is the headline number.* |
| ID switches | identity changes along a true person's trajectory |
| false matches / missed matches | cross-camera tracklet pairs wrongly merged / wrongly kept apart |
| purity / completeness | are identities clean / is a person kept in one piece |
| Rank-1 / mAP | quality of the Re-ID embedding alone (independent of thresholds) |
| precision / recall / F1 / AP50, MOTA | detection and single-camera tracking quality (needs box GT) |

`python scripts/make_report.py --run outputs/run1` fills `docs/REPORT.md` with these numbers.

## 6. Getting the number up (and being honest about it)

Run this loop; stop when the metric stops moving or you run out of data:

1. `python scripts/similarity_report.py --run outputs/run1 --labels ...` - histogram of *same-person* vs *different-person* similarity.
   Overlap between the two = the embedding is the limit; a clean gap = pick the threshold in the gap.
2. `python scripts/tune.py --run outputs/run1 --labels ... --grid association.cross_cam_threshold=0.5,0.55,0.6,0.65,0.7 --grid association.pair_floor_margin=0.15,0.25,0.35`
   (seconds - uses the cache, no GPU).
3. **If tuning does not move the number, the errors are upstream** (impure tracklets, detection, tracker). Run
   `python scripts/analyze_errors.py --run outputs/run1 --labels ...` and look at the false-match / missed-match / impure images.
4. Levers that matter, in rough order of impact: better Re-ID model (`osnet_ain_x1_0`, fine-tuning on your cameras),
   quality gating (`quality.*`), `reid.camera_white_balance`, tracker settings (`tracker.*`, BoT-SORT with GMC off for fixed cameras),
   larger `detector.imgsz` / `yolo11l`, tracklet splitting thresholds, `tracklets.split.cut_at_interactions`. Each is A/B-testable by `--set`.
5. Report the number that matches how you got it: tuned and evaluated on the same videos = **optimistic**. Tune on some cameras or
   time ranges, evaluate on the rest, and write which you did. Scores near 97 % are plausible with few people, clean views and
   good cameras; with crowds, strong viewpoint changes or similar clothing they are not, and no code changes that.

Details: `docs/TUNING.md`.

## 7. Main config knobs (`configs/default.yaml`)

| Key | Default | Effect |
|---|---|---|
| `association.cross_cam_threshold` | 0.62 | merge threshold across cameras (OSNet scale; **descriptor-specific** - tune it) |
| `association.same_cam_threshold` | 0.55 | merge threshold for stitching fragments inside one camera |
| `association.pair_floor_margin` | 0.30 | no merge if any member pair is below `threshold - margin` (smaller = stricter, fewer chains) |
| `quality.*` | see file | which crops may produce embeddings |
| `tracklets.split.threshold` | 0.45 | cut a track where the two halves are less similar than this |
| `reid.camera_white_balance` | false | gray-world colour normalisation per camera (large effect on the synthetic test; A/B it) |
| `tracker.type` | botsort | `botsort` or `bytetrack` |
| `reid.backend` | torchreid | `torchreid`, `onnx`, or `color_hist` (weak baseline) |

## 8. Using tracks you already have

Your existing ByteTrack / BoT-SORT output can be reused (MOT text: `frame,id,x,y,w,h,conf,...`, one file per camera named like the video):
```bash
python scripts/run_pipeline.py --set tracker.backend=precomputed --set tracker.precomputed_dir=data/tracks
```
This keeps your detector/tracker and only adds the Re-ID + global association part - a fair way to show the improvement.

## 9. Tests

```bash
pip install pytest onnx && python -m pytest tests -q          # 34 tests, ~10 s, no GPU
```

## 10. Deliverables map

| Deliverable | Where |
|---|---|
| Implementation | `src/cctrack`, `scripts/run_pipeline.py` |
| Techniques and approach | section 1, `docs/REPORT.md` |
| Detection / tracking / identity evaluation | `scripts/evaluate.py` → `metrics.md` |
| Findings, challenges, limitations | `docs/REPORT.md` (+ your `analyze_errors.py` output) |
| How accuracy was measured and validated | section 5, `docs/REPORT.md` |
| Deployment approach and demo | `docs/DEPLOYMENT.md`, `Dockerfile`, `outputs/<run>/report.html` |
