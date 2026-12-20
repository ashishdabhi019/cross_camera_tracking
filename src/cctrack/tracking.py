"""Single-camera detection + tracking backends.

Every backend yields, per processed frame:
    (frame_idx, frame_bgr, boxes_xyxy[n,4] float, track_ids[n] int, confs[n] float)

ultralytics   YOLO11 detector + BoT-SORT / ByteTrack (what you already use, tuned)
precomputed   read tracks you already have in MOT-format text files, e.g. exported
              from your existing pipeline: <camera>.txt  ->  frame,id,x,y,w,h,conf,...
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import yaml

from .config import resolve_path
from .reid import resolve_device

log = logging.getLogger("cctrack.tracking")

TrackedFrame = tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def video_meta(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    meta = dict(
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 25.0),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    )
    cap.release()
    if meta["fps"] <= 1e-3 or meta["fps"] > 240:
        meta["fps"] = 25.0
    return meta


def write_tracker_yaml(tcfg, out_dir: Path, effective_fps: float | None = None) -> Path:
    """Materialise the tracker params as an ultralytics tracker yaml."""
    params = dict(tcfg.params)
    buf_sec = float(tcfg.get("track_buffer_sec", 0.0) or 0.0)
    if effective_fps is not None and buf_sec > 0:
        params["track_buffer"] = max(8, int(round(buf_sec * float(effective_fps))))
    if tcfg.type == "botsort":
        data = {"tracker_type": "botsort", **params}
    elif tcfg.type == "bytetrack":
        keep = ("track_high_thresh", "track_low_thresh", "new_track_thresh",
                "track_buffer", "match_thresh", "fuse_score")
        data = {"tracker_type": "bytetrack", **{k: v for k, v in params.items() if k in keep}}
    else:
        raise ValueError(f"unknown tracker.type: {tcfg.type}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tcfg.type}_tuned.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return path


def iter_ultralytics(cfg, video_path: Path, work_dir: Path) -> Iterator[TrackedFrame]:
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("ultralytics is not installed: pip install ultralytics") from e

    d = cfg.detector
    stride = max(int(d.vid_stride), 1)
    effective_fps = None
    if Path(video_path).exists():
        try:
            effective_fps = video_meta(video_path)["fps"] / stride
        except Exception:
            effective_fps = None
    device = resolve_device(d.device)
    tracker_yaml = write_tracker_yaml(cfg.tracker, work_dir, effective_fps=effective_fps)
    model = YOLO(d.weights)  # fresh model per video => fresh tracker state
    stream = model.track(
        source=str(video_path), stream=True, persist=True, classes=[0],
        conf=d.conf, iou=d.iou, imgsz=d.imgsz, device=device,
        half=bool(d.half) and device.startswith("cuda"),
        tracker=str(tracker_yaml), vid_stride=int(d.vid_stride), verbose=False,
    )
    stride = int(d.vid_stride)
    for k, r in enumerate(stream):
        frame_idx = k * stride
        b = r.boxes
        if b is None or len(b) == 0 or b.id is None:
            yield frame_idx, r.orig_img, np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, np.float32)
            continue
        yield (frame_idx, r.orig_img,
               b.xyxy.cpu().numpy().astype(np.float32),
               b.id.cpu().numpy().astype(int),
               b.conf.cpu().numpy().astype(np.float32))


def read_mot_txt(path: Path, frame_base: int = 1) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """MOT text -> {frame0: (boxes_xyxy, ids, conf)}  (frame converted to 0-based)."""
    rows: dict[int, list] = defaultdict(list)
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.replace(" ", "").split(",")
            fr = int(float(p[0])) - frame_base
            tid = int(float(p[1]))
            x, y, w, h = (float(v) for v in p[2:6])
            conf = float(p[6]) if len(p) > 6 else 1.0
            rows[fr].append((x, y, x + w, y + h, tid, conf))
    out = {}
    for fr, r in rows.items():
        a = np.asarray(r, dtype=np.float64)
        out[fr] = (a[:, :4].astype(np.float32), a[:, 4].astype(int), a[:, 5].astype(np.float32))
    return out


def iter_precomputed(cfg, video_path: Path, camera: str) -> Iterator[TrackedFrame]:
    path = resolve_path(cfg.tracker.precomputed_dir) / f"{camera}.txt"
    if not path.exists():
        raise FileNotFoundError(f"precomputed tracks not found: {path}")
    tracks = read_mot_txt(path, int(cfg.tracker.precomputed_frame_base))
    cap = cv2.VideoCapture(str(video_path))
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx in tracks:
            boxes, ids, conf = tracks[fidx]
        else:
            boxes, ids, conf = np.zeros((0, 4), np.float32), np.zeros(0, int), np.zeros(0, np.float32)
        yield fidx, frame, boxes, ids, conf
        fidx += 1
    cap.release()


def iter_tracked_frames(cfg, video_path: Path, camera: str, work_dir: Path) -> Iterator[TrackedFrame]:
    if cfg.tracker.backend == "ultralytics":
        return iter_ultralytics(cfg, video_path, work_dir)
    if cfg.tracker.backend == "precomputed":
        return iter_precomputed(cfg, video_path, camera)
    raise ValueError(f"unknown tracker.backend: {cfg.tracker.backend}")
