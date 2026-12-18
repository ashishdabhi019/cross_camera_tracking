"""Ground-truth / prediction I/O for evaluation.

Two kinds of ground truth are supported (use whichever you can afford to make):

1. Frame-level MOT files   data/ground_truth/<camera>.txt
       frame,id,x,y,w,h,conf,class,visibility      (id = GLOBAL person identity, same in all cameras)
   -> enables detection, tracking (MOTA, ID switches) and cross-camera IDF1.

2. Track labels CSV        labels.csv
       camera,local_id,start_frame,end_frame,true_id     (start/end optional; blank = whole track)
       true_id = -1  means "not a person / false detection"
   -> enables identity-matching metrics (accuracy, false/missed matches, purity, Re-ID retrieval).
   Much cheaper to produce: you label whole tracker tracks instead of drawing boxes.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CamBoxes:
    frames: np.ndarray            # (n,) int, 0-based
    boxes: np.ndarray             # (n,4) xyxy
    ids: np.ndarray               # (n,) int  (gt: global identity; pred: set by caller)
    conf: np.ndarray              # (n,)

    def __len__(self) -> int:
        return len(self.frames)


def read_mot_gt(path: Path, frame_base: int = 1) -> CamBoxes:
    fr, ids, bx, cf = [], [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.replace(" ", "").split(",")
            if len(p) >= 7 and float(p[6]) == 0:        # MOT convention: conf 0 = ignore
                continue
            fr.append(int(float(p[0])) - frame_base)
            ids.append(int(float(p[1])))
            x, y, w, h = (float(v) for v in p[2:6])
            bx.append((x, y, x + w, y + h))
            cf.append(1.0)
    return CamBoxes(np.array(fr, int), np.array(bx, float).reshape(-1, 4), np.array(ids, int), np.array(cf, float))


def load_gt_dir(gt_dir: Path, cameras: list[str], frame_base: int = 1) -> dict[str, CamBoxes]:
    out = {}
    for cam in cameras:
        p = Path(gt_dir) / f"{cam}.txt"
        if p.exists():
            out[cam] = read_mot_gt(p, frame_base)
    return out


def read_track_labels(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tid = (r.get("true_id") or "").strip()
            if tid == "":
                continue
            s = (r.get("start_frame") or "").strip()
            e = (r.get("end_frame") or "").strip()
            rows.append(dict(camera=r["camera"].strip(), local_id=int(r["local_id"]),
                             start=int(s) if s else None, end=int(e) if e else None, true_id=int(float(tid))))
    return rows


def labels_to_obs_gt(cam: str, frames: np.ndarray, local_ids: np.ndarray, labels: list[dict]) -> np.ndarray:
    """GT identity for each observation from track labels. -2 = unlabeled, -1 = false detection."""
    out = np.full(len(frames), -2, dtype=int)
    for r in labels:
        if r["camera"] != cam:
            continue
        m = local_ids == r["local_id"]
        if r["start"] is not None:
            m &= frames >= r["start"]
        if r["end"] is not None:
            m &= frames <= r["end"]
        out[m] = r["true_id"]
    return out


def read_pred_table(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """tracks.csv written by the pipeline -> {camera: {column: array}}"""
    cols: dict[str, list] = {}
    cams: list[str] = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            for k, v in r.items():
                cols.setdefault(k, []).append(v)
    cam_arr = np.array(cols["camera"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for cam in dict.fromkeys(cam_arr.tolist()):
        m = cam_arr == cam
        d = {
            "frame": np.array(cols["frame"], int)[m],
            "local_id": np.array(cols["local_id"], int)[m],
            "tracklet_id": np.array(cols["tracklet_id"], int)[m],
            "global_id": np.array(cols["global_id"], int)[m],
            "boxes": np.stack([np.array(cols[k], float)[m] for k in ("x1", "y1", "x2", "y2")], 1),
            "conf": np.array(cols["conf"], float)[m],
        }
        out[cam] = d
    return out
