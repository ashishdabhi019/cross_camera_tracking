#!/usr/bin/env python
"""Create a labelling sheet so you can build ground truth cheaply (and honestly).

Instead of drawing boxes frame by frame you label whole tracker TRACKS with the real person identity.
For every camera this writes
    <run>/labeling/<camera>_sheet_N.jpg   contact sheets: best crops of each track, captioned "local_id | frames"
    <run>/labels_template.csv             one row per track; fill in the true_id column

How to label (important for a trustworthy number):
  * give each real person one integer (1, 2, 3, ...) - the SAME integer in every camera
  * true_id = -1 for tracks that are not a person (false detections)
  * the sheets deliberately do NOT show the system's predicted identity - do not look at the
    system's output while labelling, or you will bias the ground truth towards its mistakes
  * if one track visibly contains two people (an ID switch), add one row per person with
    start_frame / end_frame (inclusive) for each part
Then:  python scripts/evaluate.py --run <run> --labels <run>/labels_template.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.extract import F, TID, load_camera


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--min-frames", type=int, default=10)
    ap.add_argument("--per-sheet", type=int, default=24)
    a = ap.parse_args()
    setup_logging()
    run = Path(a.run)
    out_dir = run / "labeling"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for pkl in sorted((run / "cache").glob("*.pkl")):
        cd = load_camera(pkl)
        cam = pkl.stem
        tracks = []
        for tid in np.unique(cd.obs[:, TID]).astype(int):
            fr = cd.obs[cd.obs[:, TID] == tid, F]
            if len(fr) < a.min_frames:
                continue
            tracks.append((tid, int(fr.min()), int(fr.max()), len(fr)))
            rows.append([cam, tid, "", "", len(fr), ""])
        tiles = []
        for tid, f0, f1, n in tracks:
            th = sorted(cd.thumbs.get(tid, []), key=lambda t: t[1])[:3]
            ims = [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for _, _, b in th if b]
            ims = [cv2.resize(i, (int(i.shape[1] * 128 / i.shape[0]), 128)) for i in ims if i is not None]
            strip = np.concatenate(ims, 1) if ims else np.full((128, 60, 3), 200, np.uint8)
            cap = np.full((20, max(strip.shape[1], 170), 3), 255, np.uint8)
            cv2.putText(cap, f"id {tid} | f{f0}-{f1} | n={n}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            w = max(strip.shape[1], cap.shape[1])
            tile = np.full((128 + 20 + 4, w + 6, 3), 255, np.uint8)
            tile[:20, 3:3 + cap.shape[1]] = cap
            tile[20:148, 3:3 + strip.shape[1]] = strip
            cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (180, 180, 180), 1)
            tiles.append(tile)
        for s in range(0, len(tiles), a.per_sheet):
            chunk = tiles[s:s + a.per_sheet]
            cols = 4
            grid = []
            for i in range(0, len(chunk), cols):
                r = chunk[i:i + cols]
                h = max(t.shape[0] for t in r)
                r = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in r]
                grid.append(np.concatenate(r, 1))
            W = max(g.shape[1] for g in grid)
            grid = [np.pad(g, ((0, 0), (0, W - g.shape[1]), (0, 0)), constant_values=255) for g in grid]
            cv2.imwrite(str(out_dir / f"{cam}_sheet_{s // a.per_sheet + 1}.jpg"), np.concatenate(grid, 0))
    with open(run / "labels_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "local_id", "start_frame", "end_frame", "n_obs", "true_id"])
        w.writerows(rows)
    print(f"{len(rows)} tracks to label.\nsheets: {out_dir}\nfill the true_id column in: {run / 'labels_template.csv'}")


if __name__ == "__main__":
    main()
