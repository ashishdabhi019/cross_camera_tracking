# Tuning guide

## Principle
Change **one thing at a time**, measure on labelled data, keep what helps. Use `scripts/tune.py` for anything that
only affects stages 3-4 (seconds, uses the cache); anything upstream needs a new `run_pipeline.py --run-name ...`.

## Symptom → cause → lever

| You see | Likely cause | Try |
|---|---|---|
| **False matches** with *high* similarity | look-alike clothing, or a tracklet that mixes two people | raise `cross_cam_threshold`; lower `pair_floor_margin`; check `analyze_errors` for impure tracklets; stricter `quality.max_occlusion` |
| **False matches** with *low* similarity | merge via a bridge tracklet or via orphan attachment | lower `pair_floor_margin`; raise `orphan_min_sim`; set `attach_orphans: false` to test |
| **Missed matches** just below the threshold | strict threshold or domain gap (colour cast, viewpoint) | lower threshold slightly; `reid.camera_white_balance: true`; `osnet_ain_x1_0` (better domain generalisation); fine-tune Re-ID on your cameras |
| Accuracy **flat** across thresholds | errors are upstream of matching | impure tracklets → `tracklets.split.threshold` ↑, `split.min_support` ↓, try `split.cut_at_interactions: true`; detector `imgsz`/model ↑; tracker params |
| Many tiny tracklets | tracker drops IDs / `track_buffer` too small | `tracker.params.track_buffer` ↑, `match_thresh` ↓, `with_reid`; BoT-SORT instead of ByteTrack |
| Same person gets several IDs *inside one camera* | fragmentation | `same_cam_threshold` ↓, `spatiotemporal.max_gap_sec` ↑ |
| Different people share an ID *inside one camera* | tracker ID switch not repaired | `split.threshold` ↑; `cut_at_interactions: true` |
| Re-ID Rank-1 low (< ~0.8) | the embedding, not the matching, is the limit | better/fine-tuned model, better crops (`quality.*`), white balance |

## Protocol that keeps the number honest
1. Label identities once (`make_label_template.py`). Keep the labels fixed.
2. Split: tune on a subset of cameras/time ranges, report on the rest (or label two clips and use one for tuning). If your data is too small to split, say so and call the number "tuned".
3. Fix the *threshold* from `similarity_report.py` first, then explore the others - not a 10-dimensional grid on a handful of identities (overfits instantly).
4. Record every experiment (`--run-name`, the `--set` list, the metric). Keep the failures; they are findings.

## Fine-tuning the Re-ID model (the single biggest lever when cameras differ a lot)
Crop labelled tracklets per identity into an ImageFolder (`<identity>/<img>.jpg`) from the thumbnails/labels, fine-tune OSNet with torchreid
(`torchreid.engine.ImageSoftmaxEngine` or `ImageTripletEngine`) for a few epochs from the MSMT17 weights, export, then point `reid.weights` at the result.
**Never evaluate on identities you trained on.** Hold out identities (or whole cameras), otherwise the score is meaningless.
