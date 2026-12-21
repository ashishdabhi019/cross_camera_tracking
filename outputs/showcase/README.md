# Output Footage Showcase (`full_2hr` on Reference Videos)

All files in this directory are genuine outputs produced by running our `full_2hr` pipeline (`configs/default.yaml`: `yolo11m.pt` + BoT-SORT + `osnet_ain_x1_0` `pre_relu_parts` + constrained global association) on the four assigned ~30-minute reference camera recordings (~2 hours total footage):

- `bullpen_camera_1.mp4` (`1920x1080`, `25.0 fps`, `45,096` frames)
- `bullpen_camera_2.mp4` (`1920x1080`, `25.0 fps`, `45,250` frames)
- `entrance_camera_1.mp4` (`1920x1080`, `25.0 fps`, `45,000` frames)
- `entrance_camera_2.mp4` (`1920x1080`, `25.0 fps`, `45,029` frames)

Because full-resolution uncompressed renders exceed GitHub's 100 MB per-file limit, the overlays saved in `outputs/full_2hr` (`1,695` tracklets -> `432` Global IDs, `61` seen across multiple cameras) are exported here in browser-playable **H.264 (`960x540`, `6.25 fps`)** so every single file stays under 40 MB.

## 1. Synchronized 4-Camera Mosaics (Full ~30-Minute Coverage)

2x2 view (`entrance_camera_2`, `entrance_camera_1`, `bullpen_camera_1`, `bullpen_camera_2`) spanning the complete ~30-minute recordings across all cameras:

| File | Time Window | Frames | Resolution / Codec | Size |
|---|---|---|---|---|
| [`mosaic_4cam_00m_10m.mp4`](mosaic_4cam_00m_10m.mp4) | `00:00 – 10:00` | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.57 MB |
| [`mosaic_4cam_10m_20m.mp4`](mosaic_4cam_10m_20m.mp4) | `10:00 – 20:00` | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.52 MB |
| [`mosaic_4cam_20m_30m.mp4`](mosaic_4cam_20m_30m.mp4) | `20:00 – 30:10` | 3813 | `960x540`, H.264 (`6.25 fps`) | 36.10 MB |

## 2. Per-Camera Individual Annotated Streams (`00:00 – 10:00`)

Higher-detail single-camera renders covering the first 10 minutes (peak entrance-to-bullpen transition wave):

| Camera | File | Frames | Resolution / Codec | Size |
|---|---|---|---|---|
| `bullpen_camera_1` | [`annotated/bullpen_camera_1.mp4`](annotated/bullpen_camera_1.mp4) | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.59 MB |
| `bullpen_camera_2` | [`annotated/bullpen_camera_2.mp4`](annotated/bullpen_camera_2.mp4) | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.36 MB |
| `entrance_camera_1` | [`annotated/entrance_camera_1.mp4`](annotated/entrance_camera_1.mp4) | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.38 MB |
| `entrance_camera_2` | [`annotated/entrance_camera_2.mp4`](annotated/entrance_camera_2.mp4) | 3750 | `960x540`, H.264 (`6.25 fps`) | 35.44 MB |

## 3. Sample Cross-Camera Identity Proof & Reports

Example consistent Global IDs tracked between entrance and bullpen cameras (`gallery/` holds all 61 multi-camera identity contact sheets):

| Global ID `G26` | Global ID `G29` | Global ID `G23` | Global ID `G30` |
|---|---|---|---|
| ![G026](gallery/G026.jpg) | ![G029](gallery/G029.jpg) | ![G023](gallery/G023.jpg) | ![G030](gallery/G030.jpg) |

- Evaluation metrics: [`metrics.md`](metrics.md) / [`metrics.json`](metrics.json)
- Global timeline plot: [`timeline.png`](timeline.png)
- Re-ID similarity separation histogram: [`similarity_hist.png`](similarity_hist.png)
