# Evaluation

Ground truth type: **frame_level**  |  cameras: bullpen_camera_1, bullpen_camera_2, entrance_camera_1, entrance_camera_2

## Identity matching (headline)

| system | identity accuracy | ID switches | IDF1 (pooled) | IDP | IDR | HOTA | DetA | AssA |
|---|---|---|---|---|---|---|---|---|
| **ours (global IDs)** | 0.7238 | 4 | 0.658 | 0.6441 | 0.6726 | 0.686 | 0.7627 | 0.6247 |
| raw tracker (per-camera IDs) | 0.7429 | 8 | 0.6753 | 0.661 | 0.6903 | 0.7003 | 0.7627 | 0.6514 |

_identity accuracy = share of labelled detections carrying the correct identity under the best 1-to-1 identity mapping (IDF1 with detections taken as given)._

## Detection (IoU 0.5, on tracker output boxes)

| camera | precision | recall | F1 | AP50 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| bullpen_camera_1 | 0.909 | 0.909 | 0.909 | 0.905 | 60 | 6 | 6 |
| bullpen_camera_2 | 0.773 | 0.944 | 0.850 | 0.881 | 17 | 5 | 1 |
| entrance_camera_1 | 0.857 | 0.923 | 0.889 | 0.879 | 12 | 2 | 1 |
| entrance_camera_2 | 1.000 | 1.000 | 1.000 | 1.000 | 16 | 0 | 0 |
| ALL | 0.890 | 0.929 | 0.909 | 0.916 | 105 | 13 | 8 |

## Tracking (CLEAR-MOT, per camera)

| system | camera | MOTA | MOTP | FP | FN | IDSW |
|---|---|---|---|---|---|---|
| raw_tracker | bullpen_camera_1 | 0.712 | 0.888 | 6 | 6 | 7 |
| raw_tracker | bullpen_camera_2 | 0.611 | 0.919 | 5 | 1 | 1 |
| raw_tracker | entrance_camera_1 | 0.769 | 0.900 | 2 | 1 | 0 |
| raw_tracker | entrance_camera_2 | 1.000 | 0.953 | 0 | 0 | 0 |
| raw_tracker | ALL | 0.743 | 0.904 | 13 | 8 | 8 |
| final | bullpen_camera_1 | 0.773 | 0.888 | 6 | 6 | 3 |
| final | bullpen_camera_2 | 0.611 | 0.919 | 5 | 1 | 1 |
| final | entrance_camera_1 | 0.769 | 0.900 | 2 | 1 | 0 |
| final | entrance_camera_2 | 1.000 | 0.953 | 0 | 0 | 0 |
| final | ALL | 0.779 | 0.904 | 13 | 8 | 4 |

## Cross-camera tracklet matching

- labelled tracklets: 71, true identities: 55, predicted identities: 53
- tracklet purity (frame-weighted): 0.9238  (tracklets with <90% purity: 6)
- cluster purity: 0.8667  |  completeness: 0.8952
- cross-camera pairs: precision 0.3333, recall 0.2857, F1 0.3077
- **false matches: 8**  |  **missed matches: 10**  (of 1754 cross-camera pairs)
- frame-weighted cross-camera pair F1: 0.3077

## Re-ID embedding quality (retrieval across cameras)

Rank-1 **0.5909**, Rank-5 0.9091, mAP 0.6996  (22 queries)
