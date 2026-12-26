"""Local HTTP API and annotated frame-streaming server for cross-camera tracking outputs.

Serves only real persisted pipeline artifacts (summary.json, tracklets.csv, tracks.csv,
similarity.npz, metrics.json, gallery sheets, videos) plus live psutil telemetry.
"""
from __future__ import annotations

import colorsys
import csv
import json
import mimetypes
import os
import pickle
import re
import shutil
import threading
import time
from collections import OrderedDict, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np
import psutil

from .config import ROOT, load_config
from .tracking import video_meta

_TRACKLET_CACHE_LOCK = threading.Lock()
_RUN_CACHE: dict[str, "RunStore"] = {}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(float(v))
    except Exception:
        return default


def _run_root() -> Path:
    return ROOT / "outputs"


def _resolve_run_dir(run_name: str | None) -> Path:
    out = _run_root()
    if run_name:
        cand = (out / Path(run_name).name).resolve()
        if cand.is_dir() and cand.parent == out.resolve():
            return cand
    for preferred in ("full_2hr_v3", "full_2hr_v2", "full_2hr", "first10_improved", "first10", "synthetic_demo"):
        p = out / preferred
        if (p / "summary.json").is_file():
            return p
    for p in sorted(out.iterdir()) if out.exists() else []:
        if p.is_dir() and (p / "summary.json").is_file():
            return p
    raise FileNotFoundError("No completed pipeline run found under outputs/")


def _discover_video_sources(run_dir: Path, cameras: list[str], meta_hint: dict | None = None) -> dict[str, Path]:
    """Locate original source videos matching a run without hardcoding camera names."""
    sources: dict[str, Path] = {}
    cache_dir = run_dir / "cache"
    for cam in cameras:
        pkl = cache_dir / f"{cam}.pkl"
        if pkl.is_file():
            try:
                with open(pkl, "rb") as f:
                    cd = pickle.load(f)
                vp = Path(cd.video_path)
                if not vp.is_absolute():
                    vp = (ROOT / vp).resolve()
                if vp.is_file():
                    sources[cam] = vp
                    if meta_hint is not None:
                        meta_hint[cam] = dict(cd.meta, stride=getattr(cd, "stride", 1))
                    continue
            except Exception:
                pass
        for folder in ("data/videos", "data/clips_10min", "data/synthetic"):
            for ext in (".mp4", ".avi", ".mov", ".mkv", ".m4v"):
                cand = ROOT / folder / f"{cam}{ext}"
                if cand.is_file():
                    sources[cam] = cand
                    break
            if cam in sources:
                break
    return sources


class VideoPool:
    """Thread-safe sequential/seek VideoCapture pool plus small LRU JPEG cache."""

    def __init__(self, max_frames: int = 160, max_crops: int = 600) -> None:
        self._caps: dict[str, tuple[cv2.VideoCapture, int, threading.Lock]] = {}
        self._pool_lock = threading.Lock()
        self._frames: OrderedDict[tuple, bytes] = OrderedDict()
        self._crops: OrderedDict[tuple, bytes] = OrderedDict()
        self._lru_lock = threading.Lock()
        self._max_frames = max_frames
        self._max_crops = max_crops

    def read_frame(self, video_path: Path, frame_idx: int) -> np.ndarray | None:
        key = str(video_path)
        with self._pool_lock:
            entry = self._caps.get(key)
            if entry is None:
                cap = cv2.VideoCapture(key)
                if not cap.isOpened():
                    return None
                entry = (cap, -1, threading.Lock())
                self._caps[key] = entry
        cap, cur_pos, lock = entry
        target = max(0, int(frame_idx))
        with lock:
            if cur_pos < 0 or target < cur_pos or target - cur_pos > 12:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            elif target > cur_pos:
                for _ in range(target - cur_pos):
                    cap.grab()
            ok, fr = cap.read()
            new_pos = target + 1 if ok else -1
            with self._pool_lock:
                self._caps[key] = (cap, new_pos, lock)
            return fr if ok else None

    def get_cached_frame(self, key: tuple) -> bytes | None:
        with self._lru_lock:
            val = self._frames.get(key)
            if val is not None:
                self._frames.move_to_end(key)
            return val

    def put_cached_frame(self, key: tuple, data: bytes) -> None:
        with self._lru_lock:
            self._frames[key] = data
            self._frames.move_to_end(key)
            while len(self._frames) > self._max_frames:
                self._frames.popitem(last=False)

    def get_cached_crop(self, key: tuple) -> bytes | None:
        with self._lru_lock:
            val = self._crops.get(key)
            if val is not None:
                self._crops.move_to_end(key)
            return val

    def put_cached_crop(self, key: tuple, data: bytes) -> None:
        with self._lru_lock:
            self._crops[key] = data
            self._crops.move_to_end(key)
            while len(self._crops) > self._max_crops:
                self._crops.popitem(last=False)


_POOL = VideoPool()


class RunStore:
    """In-memory indexed view of one pipeline output run directory."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.name = run_dir.name
        self.summary = json.loads((run_dir / "summary.json").read_text())
        self.cameras: list[str] = list(self.summary.get("cameras", []))
        self.meta: dict[str, dict] = {}
        self.sources = _discover_video_sources(run_dir, self.cameras, self.meta)
        for cam, vp in self.sources.items():
            if cam not in self.meta:
                try:
                    m = video_meta(vp)
                    m["stride"] = 1
                    self.meta[cam] = m
                except Exception:
                    pass

        self.metrics = None
        mp = run_dir / "metrics.json"
        if mp.is_file():
            self.metrics = json.loads(mp.read_text())

        self.report_md = (run_dir / "REPORT.md").read_text() if (run_dir / "REPORT.md").is_file() else ""
        self.review_path = run_dir / "review_log.json"

        # Parse tracklets.csv
        self.tracklets: list[dict] = []
        self.tracklets_by_tid: dict[int, dict] = {}
        self.tracklets_by_gid: dict[int, list[dict]] = defaultdict(list)
        with open(run_dir / "tracklets.csv", newline="") as f:
            for row in csv.DictReader(f):
                t = {
                    "tracklet_id": int(row["tracklet_id"]),
                    "camera": row["camera"],
                    "local_id": int(row["local_id"]),
                    "segment": int(row["segment"]),
                    "start_frame": int(row["start_frame"]),
                    "end_frame": int(row["end_frame"]),
                    "n_obs": int(row["n_obs"]),
                    "n_embeddings": int(row["n_embeddings"]),
                    "mean_quality": _safe_float(row["mean_quality"]),
                    "global_id": int(row["global_id"]),
                    "purity": _safe_float(row.get("purity", 1.0), 1.0),
                    "confidence": row.get("confidence") or ("orphan" if int(row["n_embeddings"]) == 0 else "single"),
                }
                fps = _safe_float(self.meta.get(t["camera"], {}).get("fps"), 12.5)
                t["start_sec"] = round(t["start_frame"] / max(fps, 1.0), 2)
                t["end_sec"] = round(t["end_frame"] / max(fps, 1.0), 2)
                self.tracklets.append(t)
                self.tracklets_by_tid[t["tracklet_id"]] = t
                self.tracklets_by_gid[t["global_id"]].append(t)

        # Parse tracks.csv once into fast per-camera frame map and stats
        self.frames_by_cam: dict[str, dict[int, list[tuple]]] = {c: defaultdict(list) for c in self.cameras}
        self.active_frames: dict[str, list[int]] = {}
        self.cam_stats: dict[str, dict] = {
            c: {"detections": 0, "conf_sum": 0.0, "gids": set(), "lids": set(), "max_frame": 0, "max_sec": 0.0}
            for c in self.cameras
        }
        self.gid_stats: dict[int, dict] = defaultdict(
            lambda: {"detections": 0, "conf_sum": 0.0, "first_sec": 1e9, "last_sec": -1.0, "samples": {}}
        )
        self.activity_bins: dict[str, dict[int, set[int]]] = {c: defaultdict(set) for c in self.cameras}
        self.total_detections = 0

        conf_by_tid_sum: dict[int, float] = defaultdict(float)
        conf_by_tid_n: dict[int, int] = defaultdict(int)
        with open(run_dir / "tracks.csv", newline="") as f:
            for r in csv.DictReader(f):
                cam = r["camera"]
                fr = int(r["frame"])
                tsec = float(r["time_sec"])
                lid = int(r["local_id"])
                tid = int(r["tracklet_id"])
                gid = int(r["global_id"])
                box = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]), float(r["conf"]), gid, lid, tid)
                self.frames_by_cam.setdefault(cam, defaultdict(list))[fr].append(box)
                st = self.cam_stats.setdefault(
                    cam, {"detections": 0, "conf_sum": 0.0, "gids": set(), "lids": set(), "max_frame": 0, "max_sec": 0.0}
                )
                st["detections"] += 1
                st["conf_sum"] += box[4]
                st["gids"].add(gid)
                st["lids"].add(lid)
                if fr > st["max_frame"]:
                    st["max_frame"] = fr
                if tsec > st["max_sec"]:
                    st["max_sec"] = tsec

                gs = self.gid_stats[gid]
                gs["detections"] += 1
                gs["conf_sum"] += box[4]
                if tsec < gs["first_sec"]:
                    gs["first_sec"] = tsec
                if tsec > gs["last_sec"]:
                    gs["last_sec"] = tsec
                if tid not in gs["samples"] or box[4] > gs["samples"][tid][4]:
                    gs["samples"][tid] = (cam, fr, tsec, lid, box[4], box[0], box[1], box[2], box[3])

                self.activity_bins.setdefault(cam, defaultdict(set))[int(tsec // 60)].add(gid)
                conf_by_tid_sum[tid] += box[4]
                conf_by_tid_n[tid] += 1
                self.total_detections += 1

        for t in self.tracklets:
            tid = t["tracklet_id"]
            n_c = conf_by_tid_n.get(tid, 0)
            t["mean_conf"] = round(conf_by_tid_sum[tid] / n_c, 3) if n_c else 0.0
            samp = self.gid_stats[t["global_id"]]["samples"].get(tid)
            if samp:
                t["sample_frame"] = samp[1]
                t["sample_box"] = [round(samp[5], 1), round(samp[6], 1), round(samp[7], 1), round(samp[8], 1)]

        for cam, fmap in self.frames_by_cam.items():
            self.active_frames[cam] = sorted(fmap.keys())
            if cam not in self.meta:
                fps = (st_max := self.cam_stats[cam]["max_frame"]) / max(self.cam_stats[cam]["max_sec"], 1e-3) if self.cam_stats[cam]["max_sec"] > 0 else 12.5
                self.meta[cam] = {"fps": round(fps, 2), "width": 1920, "height": 1080, "n_frames": st_max + 1, "stride": 1}

        # Similarity matrix (optional npz)
        self._sim: np.ndarray | None = None
        self._sim_gids: np.ndarray | None = None
        self._sim_tids: np.ndarray | None = None
        self._tid_to_sim_idx: dict[int, int] = {}
        sp = run_dir / "similarity.npz"
        if sp.is_file():
            z = np.load(sp)
            self._sim = z["S"]
            self._sim_gids = z["gids"]
            self._sim_tids = z["tracklet_ids"]
            self._tid_to_sim_idx = {int(tid): i for i, tid in enumerate(self._sim_tids)}

        # Precompute transitions & enriched global identities
        self.identities_list: list[dict] = []
        self.transitions_events: list[dict] = []
        self._build_identities_and_transitions()

    def _build_identities_and_transitions(self) -> None:
        gallery_dir = self.run_dir / "gallery"
        tier_rank = {"confirmed": 0, "probable": 1, "uncertain": 2, "rejected": 3, "single": 4, "orphan": 5}
        for gid in sorted(self.tracklets_by_gid.keys()):
            ts = sorted(self.tracklets_by_gid[gid], key=lambda x: (x["start_sec"], x["camera"]))
            cams = sorted({t["camera"] for t in ts})
            gs = self.gid_stats[gid]
            mean_q = sum(t["mean_quality"] for t in ts) / len(ts)
            mean_p = sum(t["purity"] for t in ts) / len(ts)
            mean_c = gs["conf_sum"] / max(gs["detections"], 1)
            best_tier = min((t["confidence"] for t in ts), key=lambda c: tier_rank.get(c, 9))

            # Cross-camera transitions sorted in chronological time
            transitions = []
            for a, b in zip(ts, ts[1:]):
                if a["camera"] != b["camera"]:
                    ev = {
                        "global_id": gid,
                        "from_camera": a["camera"],
                        "to_camera": b["camera"],
                        "from_end_sec": a["end_sec"],
                        "to_start_sec": b["start_sec"],
                        "gap_sec": round(b["start_sec"] - a["end_sec"], 2),
                        "from_local_id": a["local_id"],
                        "to_local_id": b["local_id"],
                        "confidence": b["confidence"],
                        "matching_score": self.pair_similarity(a["tracklet_id"], b["tracklet_id"]),
                    }
                    transitions.append(ev)
                    self.transitions_events.append(ev)

            # Collect up to 8 real crop URLs prioritized across distinct cameras
            snapshots = []
            seen_cam = set()
            ordered_samples = sorted(gs["samples"].values(), key=lambda x: (-x[4], x[2]))
            for s in ordered_samples:
                if s[0] not in seen_cam:
                    seen_cam.add(s[0])
                    snapshots.append({
                        "camera": s[0], "frame": s[1], "time_sec": round(s[2], 2),
                        "local_id": s[3], "conf": round(s[4], 3),
                        "box": [round(s[5], 1), round(s[6], 1), round(s[7], 1), round(s[8], 1)],
                    })
            for s in ordered_samples:
                if len(snapshots) >= 8:
                    break
                if all(not (x["camera"] == s[0] and x["frame"] == s[1]) for x in snapshots):
                    snapshots.append({
                        "camera": s[0], "frame": s[1], "time_sec": round(s[2], 2),
                        "local_id": s[3], "conf": round(s[4], 3),
                        "box": [round(s[5], 1), round(s[6], 1), round(s[7], 1), round(s[8], 1)],
                    })

            g_img = gallery_dir / f"G{gid:03d}.jpg"
            if not g_img.is_file():
                g_img = gallery_dir / f"id_{gid:04d}.jpg"

            self.identities_list.append({
                "global_id": gid,
                "cameras": cams,
                "camera_count": len(cams),
                "tracklet_count": len(ts),
                "detection_count": gs["detections"],
                "first_sec": round(gs["first_sec"], 2) if gs["detections"] else 0.0,
                "last_sec": round(gs["last_sec"], 2) if gs["detections"] else 0.0,
                "mean_conf": round(mean_c, 3),
                "mean_quality": round(mean_q, 3),
                "mean_purity": round(mean_p, 3),
                "confidence": best_tier,
                "local_ids": {c: sorted({t["local_id"] for t in ts if t["camera"] == c}) for c in cams},
                "transitions": transitions,
                "snapshots": snapshots,
                "gallery_file": f"gallery/{g_img.name}" if g_img.is_file() else None,
            })

        self.transitions_events.sort(key=lambda e: (e["to_start_sec"], e["global_id"]))

    def pair_similarity(self, tid_a: int, tid_b: int) -> float | None:
        if self._sim is None:
            return None
        ia = self._tid_to_sim_idx.get(tid_a)
        ib = self._tid_to_sim_idx.get(tid_b)
        if ia is None or ib is None:
            return None
        val = float(self._sim[ia, ib])
        return round(val, 4) if val > -1e6 else None

    def boxes_near_frame(self, camera: str, frame: int) -> tuple[int, list[tuple]]:
        fmap = self.frames_by_cam.get(camera, {})
        if frame in fmap:
            return frame, fmap[frame]
        stride = max(_safe_int(self.meta.get(camera, {}).get("stride"), 1), 1)
        for delta in range(1, stride + 2):
            if frame - delta in fmap:
                return frame - delta, fmap[frame - delta]
            if frame + delta in fmap:
                return frame + delta, fmap[frame + delta]
        return frame, []

    def load_reviews(self) -> dict[str, dict]:
        if self.review_path.is_file():
            try:
                return json.loads(self.review_path.read_text())
            except Exception:
                return {}
        return {}

    def save_review(self, gid: int, status: str, note: str) -> dict:
        with _TRACKLET_CACHE_LOCK:
            reviews = self.load_reviews()
            reviews[str(gid)] = {
                "global_id": gid,
                "status": status,
                "note": note,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self.review_path.write_text(json.dumps(reviews, indent=2))
            return reviews[str(gid)]


def get_run_store(run_name: str | None) -> RunStore:
    rdir = _resolve_run_dir(run_name)
    key = str(rdir)
    with _TRACKLET_CACHE_LOCK:
        st = _RUN_CACHE.get(key)
        if st is None:
            st = RunStore(rdir)
            _RUN_CACHE[key] = st
        return st


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(tot / (1024 * 1024), 2)


def _box_color_bgr(gid: int, tier: str = "") -> tuple[int, int, int]:
    """Deterministic golden-ratio HSV colour per Global ID (BGR for OpenCV)."""
    idx = abs(int(gid))
    h = (idx * 0.6180339887498949) % 1.0
    s = 0.78 + (idx % 3) * 0.07
    v = 0.94 - ((idx // 3) % 2) * 0.10
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(round(b * 255)), int(round(g * 255)), int(round(r * 255))


def _draw_overlay(frame: np.ndarray, boxes: list[tuple], camera: str, frame_idx: int,
                  fps: float, gid_filter: int | None = None,
                  tid_conf_map: dict[int, str] | None = None) -> np.ndarray:
    im = frame.copy()
    h, w = im.shape[:2]
    k = max(0.75, min(1.85, w / 960.0))
    lbl_scale = 0.64 * k
    lbl_thick = 2 if k >= 0.85 else 1
    pad_x = max(7, int(round(9 * k)))
    pad_y = max(5, int(round(6 * k)))

    # Draw larger boxes first so foreground boxes never hide smaller background IDs/pills
    ordered = sorted(boxes, key=lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1])), reverse=True)
    for x1, y1, x2, y2, conf, gid, lid, tid in ordered:
        tier = (tid_conf_map or {}).get(tid, "")
        xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
        if gid_filter is not None and gid != gid_filter:
            cv2.rectangle(im, (xi1, yi1), (xi2, yi2), (110, 118, 132), 1)
            continue
        color = _box_color_bgr(gid, tier)
        thick = max(3, int(round(3.2 * k))) if gid_filter == gid else max(2, int(round(2.5 * k)))
        cv2.rectangle(im, (xi1, yi1), (xi2, yi2), (12, 14, 18), thick + 2)
        cv2.rectangle(im, (xi1, yi1), (xi2, yi2), color, thick)

        label = f"G{gid}  {int(round(conf * 100))}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, lbl_thick)
        pill_w = tw + pad_x * 2
        pill_h = th + pad_y * 2 + 2
        px = min(max(0, xi1), max(0, w - pill_w))
        py_bot = max(pill_h + 2, yi1)
        py_top = py_bot - pill_h

        cv2.rectangle(im, (px, py_top), (px + pill_w, py_bot), color, -1)
        cv2.rectangle(im, (px, py_top), (px + pill_w, py_bot), (12, 14, 18), 1)
        b_c, g_c, r_c = color
        lum = 0.114 * b_c + 0.587 * g_c + 0.299 * r_c
        txt_color = (16, 18, 22) if lum > 158 else (255, 255, 255)
        cv2.putText(
            im, label, (px + pad_x, py_bot - pad_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, txt_color, lbl_thick, cv2.LINE_AA,
        )

    t_s = frame_idx / max(fps, 1.0)
    mm, ss = divmod(int(t_s), 60)
    hh, mm = divmod(mm, 60)
    hud = f"{camera}  |  f {frame_idx}  |  {hh:02d}:{mm:02d}:{ss:02d}  |  det {len(boxes)}"
    hud_scale = 0.62 * k
    hud_thick = 2 if k >= 0.90 else 1
    (hw, hh_t), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, hud_scale, hud_thick)
    hx1, hy1 = 12, 12
    hx2 = min(w - 8, hx1 + hw + 24)
    hy2 = hy1 + hh_t + 16
    cv2.rectangle(im, (hx1, hy1), (hx2, hy2), (20, 20, 24), -1)
    cv2.rectangle(im, (hx1, hy1), (hx1 + 4, hy2), (136, 148, 13), -1)
    cv2.rectangle(im, (hx1, hy1), (hx2, hy2), (68, 72, 82), 1)
    cv2.putText(im, hud, (hx1 + 12, hy2 - 8), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (248, 250, 252), hud_thick, cv2.LINE_AA)
    return im


def _encode_jpeg(img: np.ndarray, target_width: int | None = None, quality: int = 84) -> bytes:
    if target_width and img.shape[1] > target_width:
        nh = max(2, int(img.shape[0] * target_width / img.shape[1]))
        img = cv2.resize(img, (target_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _render_frame_jpeg(store: RunStore, camera: str, frame_idx: int, annotate: bool,
                       gid_filter: int | None, width: int | None) -> bytes | None:
    ckey = (store.name, camera, frame_idx, annotate, gid_filter, width)
    cached = _POOL.get_cached_frame(ckey)
    if cached is not None:
        return cached
    vp = store.sources.get(camera)
    if vp is None or not vp.is_file():
        return None
    fr = _POOL.read_frame(vp, frame_idx)
    if fr is None:
        return None
    scale = 1.0
    if width and fr.shape[1] > width:
        scale = width / fr.shape[1]
        nh = max(2, int(fr.shape[0] * scale))
        fr = cv2.resize(fr, (width, nh), interpolation=cv2.INTER_AREA)
    if annotate:
        _, boxes = store.boxes_near_frame(camera, frame_idx)
        if scale != 1.0:
            boxes = [
                (x1 * scale, y1 * scale, x2 * scale, y2 * scale, conf, gid, lid, tid)
                for (x1, y1, x2, y2, conf, gid, lid, tid) in boxes
            ]
        fps = _safe_float(store.meta.get(camera, {}).get("fps"), 25.0)
        tier_map = {t["tracklet_id"]: t["confidence"] for t in store.tracklets if t["camera"] == camera}
        fr = _draw_overlay(fr, boxes, camera, frame_idx, fps, gid_filter, tier_map)
    data = _encode_jpeg(fr, None)
    if data:
        _POOL.put_cached_frame(ckey, data)
    return data


def _render_crop_jpeg(store: RunStore, camera: str, frame_idx: int,
                      x1: float, y1: float, x2: float, y2: float) -> bytes | None:
    ckey = (store.name, camera, frame_idx, round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1))
    cached = _POOL.get_cached_crop(ckey)
    if cached is not None:
        return cached
    vp = store.sources.get(camera)
    if vp is None:
        return None
    fr = _POOL.read_frame(vp, frame_idx)
    if fr is None:
        return None
    h, w = fr.shape[:2]
    bw, bh = max(x2 - x1, 4.0), max(y2 - y1, 4.0)
    pad_x, pad_y = bw * 0.10, bh * 0.06
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w, int(x2 + pad_x))
    cy2 = min(h, int(y2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = fr[cy1:cy2, cx1:cx2]
    th = 220
    tw = max(48, int(crop.shape[1] * th / max(crop.shape[0], 1)))
    resized = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
    data = _encode_jpeg(resized, quality=88)
    if data:
        _POOL.put_cached_crop(ckey, data)
    return data


def build_analytics_payload(store: RunStore) -> dict:
    """Compute real histograms and analytics directly from similarity.npz & tracklets/tracks."""
    sim_hist = {"bins": [], "same_cross": [], "diff_cross": [], "same_intra": [], "diff_intra": [], "thresholds": {}}
    cfg = store.summary.get("config", {})
    assoc_cfg = cfg.get("association", {})
    sim_hist["thresholds"] = {
        "cross_cam": _safe_float(assoc_cfg.get("cross_cam_threshold"), 0.35),
        "same_cam": _safe_float(assoc_cfg.get("same_cam_threshold"), 0.31),
        "confirmed": _safe_float(assoc_cfg.get("confirmed_threshold"), 0.46),
    }
    if store._sim is not None and len(store._sim) >= 2:
        S = store._sim
        n = len(S)
        iu = np.triu_indices(n, 1)
        vals = S[iu]
        valid = vals > -1e6
        tids = store._sim_tids
        cams = np.array([store.tracklets_by_tid[int(t)]["camera"] for t in tids])
        gids = store._sim_gids
        same_g = (gids[:, None] == gids[None, :])[iu]
        same_c = (cams[:, None] == cams[None, :])[iu]
        edges = np.linspace(-0.3, 1.0, 27)
        sim_hist["bins"] = [round(float((edges[i] + edges[i + 1]) / 2), 3) for i in range(len(edges) - 1)]
        for key, mask in [
            ("same_cross", valid & same_g & ~same_c),
            ("diff_cross", valid & ~same_g & ~same_c),
            ("same_intra", valid & same_g & same_c),
            ("diff_intra", valid & ~same_g & same_c),
        ]:
            counts, _ = np.histogram(vals[mask], bins=edges)
            sim_hist[key] = counts.astype(int).tolist()

    # Quality & confidence histograms (10 bins across 0..1)
    q_edges = np.linspace(0.0, 1.0, 11)
    qs = np.array([t["mean_quality"] for t in store.tracklets if t["n_embeddings"] > 0], float)
    cs = np.array([t["mean_conf"] for t in store.tracklets if t["mean_conf"] > 0], float)
    ps = np.array([t["purity"] for t in store.tracklets], float)
    q_cnt, _ = np.histogram(qs, bins=q_edges) if len(qs) else (np.zeros(10, int), None)
    c_cnt, _ = np.histogram(cs, bins=q_edges) if len(cs) else (np.zeros(10, int), None)
    p_cnt, _ = np.histogram(ps, bins=q_edges) if len(ps) else (np.zeros(10, int), None)

    # Active people per minute per camera
    max_min = max((max(bins.keys(), default=0) for bins in store.activity_bins.values()), default=0)
    minutes = list(range(max_min + 1))
    activity = {
        cam: [len(store.activity_bins.get(cam, {}).get(m, set())) for m in minutes]
        for cam in store.cameras
    }

    # Gather baseline metrics across runs for honest comparison
    run_comparisons = []
    for rname in ("first10", "first10_improved", "full_2hr", "full_2hr_v2"):
        rp = _run_root() / rname
        if (rp / "metrics.json").is_file() and (rp / "summary.json").is_file():
            mj = json.loads((rp / "metrics.json").read_text())
            sj = json.loads((rp / "summary.json").read_text())
            ident = mj.get("identity", {}).get("final", {})
            tl = mj.get("tracklet_level", {})
            cc = tl.get("pairs_cross_camera", {})
            det = mj.get("detection", {}).get("ALL", {})
            run_comparisons.append({
                "run": rname,
                "n_tracklets": sj.get("n_tracklets", 0),
                "n_identities": sj.get("n_identities", 0),
                "multi_camera": sj.get("n_identities_multi_camera", 0),
                "accuracy": ident.get("accuracy"),
                "idf1": ident.get("idf1"),
                "hota": ident.get("hota"),
                "assa": ident.get("assa"),
                "cluster_purity": tl.get("cluster", {}).get("purity"),
                "false_matches": cc.get("false_matches"),
                "missed_matches": cc.get("missed_matches"),
                "det_precision": det.get("precision"),
                "det_recall": det.get("recall"),
                "reid_rank1": mj.get("reid_retrieval", {}).get("rank1"),
            })

    return {
        "similarity_histogram": sim_hist,
        "quality_bins": {
            "labels": [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in range(10)],
            "quality": q_cnt.astype(int).tolist(),
            "confidence": c_cnt.astype(int).tolist(),
            "purity": p_cnt.astype(int).tolist(),
        },
        "activity_per_minute": {"minutes": minutes, "series": activity},
        "metrics": store.metrics,
        "run_comparisons": run_comparisons,
    }


def build_system_payload() -> dict:
    """Collect real local hardware telemetry and backend config/run throughput stats."""
    import torch

    vm = psutil.virtual_memory()
    du = shutil.disk_usage(ROOT)
    cpu_per_core = psutil.cpu_percent(interval=0.05, percpu=True)
    cfg = load_config(None)

    models_info = []
    for p in sorted((ROOT / "models").glob("*")) + sorted(ROOT.glob("*.pt")):
        if p.is_file() and not p.name.startswith("."):
            models_info.append({"name": p.name, "path": str(p.relative_to(ROOT)), "size_mb": round(p.stat().st_size / 1e6, 2)})

    # Compute actual run throughput stats from cached pkl metadata and timestamps
    run_perf = []
    for rdir in sorted(_run_root().iterdir()) if _run_root().exists() else []:
        if not (rdir / "summary.json").is_file():
            continue
        sj = json.loads((rdir / "summary.json").read_text())
        reid_c = sj.get("config", {}).get("reid", {})
        cdir = rdir / "cache"
        cam_pkls = sorted(cdir.glob("*.pkl")) if cdir.exists() else []
        run_perf.append({
            "run": rdir.name,
            "cameras": len(sj.get("cameras", [])),
            "n_tracklets": sj.get("n_tracklets", 0),
            "n_identities": sj.get("n_identities", 0),
            "reid_model": reid_c.get("model_name"),
            "feature_mode": reid_c.get("feature_mode", "default"),
            "device": reid_c.get("device", "auto"),
            "disk_mb": _dir_size_mb(rdir),
            "cache_mb": _dir_size_mb(cdir),
            "cached_cameras": len(cam_pkls),
        })

    return {
        "cpu": {
            "percent": round(float(np.mean(cpu_per_core)) if cpu_per_core else psutil.cpu_percent(), 1),
            "per_core": [round(float(x), 1) for x in cpu_per_core],
            "cores_logical": psutil.cpu_count(logical=True),
            "cores_physical": psutil.cpu_count(logical=False),
        },
        "memory": {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "percent": round(vm.percent, 1),
        },
        "disk": {
            "total_gb": round(du.total / (1024 ** 3), 2),
            "used_gb": round(du.used / (1024 ** 3), 2),
            "free_gb": round(du.free / (1024 ** 3), 2),
            "percent": round(100.0 * du.used / max(du.total, 1), 1),
        },
        "accelerator": {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "mps_built": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_built()),
            "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
            "torch_version": torch.__version__,
        },
        "pipeline_config": {
            "detector_weights": cfg.detector.weights,
            "detector_imgsz": cfg.detector.imgsz,
            "detector_iou": cfg.detector.iou,
            "tracker_type": cfg.tracker.type,
            "track_buffer_sec": cfg.tracker.get("track_buffer_sec"),
            "reid_model": cfg.reid.model_name,
            "reid_feature_mode": cfg.reid.get("feature_mode"),
            "cross_cam_threshold": cfg.association.cross_cam_threshold,
            "confirmed_threshold": cfg.association.get("confirmed_threshold"),
        },
        "models": models_info,
        "runs": run_perf,
    }


def _list_runs_payload() -> dict:
    out = _run_root()
    runs = []
    for rdir in sorted(out.iterdir()) if out.exists() else []:
        if not (rdir / "summary.json").is_file():
            continue
        sj = json.loads((rdir / "summary.json").read_text())
        ann_dir = rdir / "annotated"
        gal_dir = rdir / "gallery"
        runs.append({
            "name": rdir.name,
            "cameras": sj.get("cameras", []),
            "n_tracklets": sj.get("n_tracklets", 0),
            "n_identities": sj.get("n_identities", 0),
            "n_identities_multi_camera": sj.get("n_identities_multi_camera", 0),
            "n_uncertain_pairs": sj.get("n_uncertain_pairs", 0),
            "has_metrics": (rdir / "metrics.json").is_file(),
            "has_annotated_videos": ann_dir.is_dir() and any(ann_dir.glob("*.mp4")),
            "has_mosaic": (rdir / "mosaic.mp4").is_file(),
            "gallery_count": len(list(gal_dir.glob("*.jpg"))) if gal_dir.is_dir() else 0,
            "disk_mb": _dir_size_mb(rdir),
            "updated_at": time.strftime("%Y-%m-%d %H:%M", time.localtime((rdir / "summary.json").stat().st_mtime)),
        })
    default_run = _resolve_run_dir(None).name if runs else None
    return {"default_run": default_run, "runs": runs}


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP handler serving API endpoints, MJPEG/frame previews, byte-range videos, and SPA assets."""

    dist_dir: Path = ROOT / "frontend" / "dist"

    def log_message(self, format: str, *args) -> None:
        return  # suppress per-frame console spam

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _serve_range_file(self, path: Path) -> None:
        size = path.stat().st_size
        rng = self.headers.get("Range")
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                if start > end or start >= size:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(path, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, length=65536)

    def _ann(self):
        from . import annotate
        annotate.ROOT = ROOT
        return annotate

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        run = qs.get("run", [None])[0]
        try:
            if parsed.path == "/api/identities/review":
                body = self._read_json_body()
                gid = int(body["global_id"])
                status = str(body.get("status", "verified"))
                note = str(body.get("note", ""))[:500]
                store = get_run_store(run)
                rec = store.save_review(gid, status, note)
                return self._send_json({"ok": True, "review": rec})

            ann = self._ann()
            if parsed.path == "/api/annotate/upload":
                body = self._read_json_body()
                added = ann.upload_images(body.get("files") or [])
                return self._send_json({"ok": True, "added": added, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/import_run":
                body = self._read_json_body()
                store = get_run_store(run or body.get("run"))
                added = ann.import_run_frames(
                    store,
                    camera=body.get("camera") or None,
                    limit=_safe_int(body.get("limit"), 8),
                    low_conf_first=bool(body.get("low_conf_first", True)),
                )
                return self._send_json({"ok": True, "added": added, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/save":
                body = self._read_json_body()
                rec = ann.save_image_annotations(
                    str(body["image_id"]),
                    body.get("boxes") or [],
                    str(body.get("status", "labeled")),
                )
                return self._send_json({"ok": True, "image": rec, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/batch_status":
                body = self._read_json_body()
                updated = ann.batch_update_status(
                    [str(x) for x in (body.get("image_ids") or [])],
                    str(body.get("status", "reviewed")),
                )
                return self._send_json({"ok": True, "updated": updated, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/delete":
                body = self._read_json_body()
                ann.delete_annotation_image(str(body["image_id"]))
                return self._send_json({"ok": True, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/prelabel":
                body = self._read_json_body()
                ct = _safe_float(body.get("conf_thresh"), -1.0)
                updated = ann.prelabel_images(
                    body.get("image_ids") or None,
                    match_reid=bool(body.get("match_reid", True)),
                    conf_thresh=(ct if ct > 0 else None),
                )
                return self._send_json({"ok": True, "updated": updated, **ann.get_dataset_summary()})
            if parsed.path == "/api/annotate/export":
                body = self._read_json_body()
                meta = ann.export_dataset(str(body.get("format", "reid")))
                return self._send_json({"ok": True, "export": meta})
            if parsed.path == "/api/annotate/retrain":
                body = self._read_json_body()
                job = ann.start_retraining(
                    epochs=_safe_int(body.get("epochs"), 12),
                    lr=_safe_float(body.get("lr"), 1.5e-5),
                )
                return self._send_json({"ok": True, "job": job})
        except FileNotFoundError as e:
            return self._send_json({"error": str(e)}, status=404)
        except Exception as e:
            return self._send_json({"error": str(e)}, status=400)
        self._send_json({"error": "Not found"}, status=404)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        run = qs.get("run", [None])[0]

        try:
            if path == "/api/runs":
                return self._send_json(_list_runs_payload())
            if path == "/api/system":
                return self._send_json(build_system_payload())
            if path == "/api/annotate/state":
                return self._send_json(self._ann().get_workspace_state())
            if path == "/api/annotate/image":
                img_path = self._ann().get_image_file(qs.get("id", [""])[0])
                ctype = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
                return self._send_bytes(img_path.read_bytes(), ctype, cache="public, max-age=120")
            if path == "/api/annotate/download":
                fmt = qs.get("format", ["yolo"])[0]
                blob = self._ann().build_export_zip(fmt)
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="dataset_{fmt}.zip"')
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            if path == "/api/annotate/train_status":
                return self._send_json(self._ann().get_train_status())

            if path.startswith("/api/"):
                store = get_run_store(run)
                if path == "/api/overview":
                    return self._handle_overview(store)
                if path == "/api/cameras":
                    return self._handle_cameras(store)
                if path == "/api/frame":
                    return self._handle_frame(store, qs)
                if path == "/api/frame_detections":
                    return self._handle_frame_detections(store, qs)
                if path == "/api/stream":
                    return self._handle_stream(store, qs)
                if path == "/api/crop":
                    return self._handle_crop(store, qs)
                if path == "/api/identities":
                    return self._handle_identities(store, qs)
                if path == "/api/identity":
                    return self._handle_identity_detail(store, qs)
                if path == "/api/transitions":
                    return self._handle_transitions(store)
                if path == "/api/detections":
                    return self._handle_detections(store, qs)
                if path == "/api/mismatches":
                    return self._handle_mismatches(store)
                if path == "/api/analytics":
                    return self._send_json(build_analytics_payload(store))
                if path == "/api/videos":
                    return self._handle_videos(store)
                if path == "/api/video_file":
                    return self._handle_video_file(qs)
                if path == "/api/asset":
                    return self._handle_asset(store, qs)
                return self._send_json({"error": "Unknown API endpoint"}, status=404)

            return self._serve_static(path)
        except FileNotFoundError as e:
            return self._send_json({"error": str(e)}, status=404)
        except ValueError as e:
            return self._send_json({"error": str(e)}, status=400)
        except BrokenPipeError:
            return
        except Exception as e:
            return self._send_json({"error": str(e)}, status=500)

    def _handle_overview(self, store: RunStore) -> None:
        mean_q = round(sum(t["mean_quality"] for t in store.tracklets if t["n_embeddings"] > 0) /
                       max(sum(1 for t in store.tracklets if t["n_embeddings"] > 0), 1), 3)
        mean_p = round(sum(t["purity"] for t in store.tracklets) / max(len(store.tracklets), 1), 3)
        cam_rows = []
        for cam in store.cameras:
            st = store.cam_stats[cam]
            m = store.meta.get(cam, {})
            fps = _safe_float(m.get("fps"), 12.5)
            nf = _safe_int(m.get("n_frames"), st["max_frame"] + 1)
            cam_rows.append({
                "camera": cam,
                "detections": st["detections"],
                "mean_conf": round(st["conf_sum"] / max(st["detections"], 1), 3),
                "unique_global_ids": len(st["gids"]),
                "unique_local_ids": len(st["lids"]),
                "tracklets": sum(1 for t in store.tracklets if t["camera"] == cam),
                "fps": round(fps, 2),
                "width": _safe_int(m.get("width"), 1920),
                "height": _safe_int(m.get("height"), 1080),
                "n_frames": nf,
                "duration_sec": round(nf / max(fps, 1.0), 1),
                "sample_frame": store.active_frames[cam][len(store.active_frames[cam]) // 3] if store.active_frames.get(cam) else 0,
            })
        self._send_json({
            "run": store.name,
            "summary": {k: v for k, v in store.summary.items() if k != "identities"},
            "total_detections": store.total_detections,
            "mean_quality": mean_q,
            "mean_purity": mean_p,
            "cameras": cam_rows,
            "metrics": store.metrics,
            "top_identities": sorted(store.identities_list, key=lambda x: (-x["camera_count"], -x["detection_count"]))[:12],
        })

    def _handle_cameras(self, store: RunStore) -> None:
        cams = []
        for cam in store.cameras:
            st = store.cam_stats[cam]
            m = store.meta.get(cam, {})
            fps = _safe_float(m.get("fps"), 12.5)
            nf = _safe_int(m.get("n_frames"), st["max_frame"] + 1)
            af = store.active_frames.get(cam, [])
            cams.append({
                "camera": cam,
                "width": _safe_int(m.get("width"), 1920),
                "height": _safe_int(m.get("height"), 1080),
                "fps": round(fps, 2),
                "stride": _safe_int(m.get("stride"), 1),
                "n_frames": nf,
                "duration_sec": round(nf / max(fps, 1.0), 1),
                "detections": st["detections"],
                "unique_global_ids": len(st["gids"]),
                "unique_local_ids": len(st["lids"]),
                "mean_conf": round(st["conf_sum"] / max(st["detections"], 1), 3),
                "has_source_video": cam in store.sources,
                "has_annotated_video": (store.run_dir / "annotated" / f"{cam}.mp4").is_file(),
                "sample_frame": af[len(af) // 4] if af else 0,
                "active_frame_step_hint": [af[i] for i in range(0, len(af), max(1, len(af) // 40))],
            })
        self._send_json({"run": store.name, "cameras": cams})

    def _handle_frame(self, store: RunStore, qs: dict) -> None:
        cam = qs.get("camera", [store.cameras[0]])[0]
        frame_idx = _safe_int(qs.get("frame", [0])[0], 0)
        annotate = qs.get("annotate", ["1"])[0] != "0"
        gid_s = qs.get("gid", [""])[0]
        gid_filter = _safe_int(gid_s) if gid_s else None
        width = _safe_int(qs.get("width", ["960"])[0], 960)
        data = _render_frame_jpeg(store, cam, frame_idx, annotate, gid_filter, width if width > 0 else None)
        if not data:
            return self._send_json({"error": f"Frame unavailable for {cam} @ {frame_idx}"}, status=404)
        self._send_bytes(data, "image/jpeg", cache="no-store")

    def _handle_frame_detections(self, store: RunStore, qs: dict) -> None:
        cam = qs.get("camera", [store.cameras[0]])[0]
        frame_idx = _safe_int(qs.get("frame", [0])[0], 0)
        used_fr, boxes = store.boxes_near_frame(cam, frame_idx)
        m = store.meta.get(cam, {})
        fps = _safe_float(m.get("fps"), 12.5)
        dets = []
        for x1, y1, x2, y2, conf, gid, lid, tid in boxes:
            trk = store.tracklets_by_tid.get(tid, {})
            dets.append({
                "global_id": gid,
                "local_id": lid,
                "tracklet_id": tid,
                "conf": round(conf, 3),
                "confidence": trk.get("confidence", ""),
                "purity": trk.get("purity", 1.0),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
        self._send_json({
            "camera": cam, "requested_frame": frame_idx, "matched_frame": used_fr,
            "time_sec": round(used_fr / max(fps, 1.0), 2), "width": m.get("width", 1920),
            "height": m.get("height", 1080), "detections": dets,
        })

    def _handle_stream(self, store: RunStore, qs: dict) -> None:
        cam = qs.get("camera", [store.cameras[0]])[0]
        start = _safe_int(qs.get("start", [0])[0], 0)
        step = max(1, _safe_int(qs.get("step", [4])[0], 4))
        fps_out = max(1.0, min(15.0, _safe_float(qs.get("fps", [6])[0], 6.0)))
        annotate = qs.get("annotate", ["1"])[0] != "0"
        gid_s = qs.get("gid", [""])[0]
        gid_filter = _safe_int(gid_s) if gid_s else None
        width = _safe_int(qs.get("width", ["720"])[0], 720)
        nf = _safe_int(store.meta.get(cam, {}).get("n_frames"), 7500)
        af = store.active_frames.get(cam, [])
        if start <= 0 and af:
            start = af[0]

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        cur = start
        period = 1.0 / fps_out
        while True:
            t0 = time.time()
            data = _render_frame_jpeg(store, cam, cur, annotate, gid_filter, width)
            if not data:
                cur = af[0] if af else 0
                data = _render_frame_jpeg(store, cam, cur, annotate, gid_filter, width)
                if not data:
                    break
            part = (
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
            )
            self.wfile.write(part)
            self.wfile.flush()
            cur += step
            if cur >= nf:
                cur = af[0] if af else 0
            slp = period - (time.time() - t0)
            if slp > 0:
                time.sleep(slp)

    def _handle_crop(self, store: RunStore, qs: dict) -> None:
        cam = qs.get("camera", [""])[0]
        frame_idx = _safe_int(qs.get("frame", [0])[0], 0)
        if all(k in qs for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = (_safe_float(qs[k][0]) for k in ("x1", "y1", "x2", "y2"))
        else:
            tid_s = qs.get("tid", [""])[0]
            gid_s = qs.get("gid", [""])[0]
            _, boxes = store.boxes_near_frame(cam, frame_idx)
            hit = None
            for b in boxes:
                if tid_s and b[7] == _safe_int(tid_s):
                    hit = b; break
                if gid_s and b[5] == _safe_int(gid_s):
                    hit = b; break
            if hit is None and boxes:
                hit = boxes[0]
            if hit is None:
                return self._send_json({"error": "No bounding box found for crop"}, status=404)
            x1, y1, x2, y2 = hit[:4]
        data = _render_crop_jpeg(store, cam, frame_idx, x1, y1, x2, y2)
        if not data:
            return self._send_json({"error": "Crop unavailable"}, status=404)
        self._send_bytes(data, "image/jpeg", cache="public, max-age=300")

    def _handle_identities(self, store: RunStore, qs: dict) -> None:
        q = qs.get("q", [""])[0].strip().lower()
        multi_only = qs.get("multi_only", ["0"])[0] == "1"
        conf_filter = qs.get("confidence", [""])[0].strip().lower()
        cam_filter = qs.get("camera", [""])[0].strip()
        sort_by = qs.get("sort", ["detections"])[0]
        limit = min(500, max(1, _safe_int(qs.get("limit", ["60"])[0], 60)))
        offset = max(0, _safe_int(qs.get("offset", ["0"])[0], 0))
        reviews = store.load_reviews()

        items = []
        for it in store.identities_list:
            if multi_only and it["camera_count"] < 2:
                continue
            if conf_filter and it["confidence"] != conf_filter:
                continue
            if cam_filter and cam_filter not in it["cameras"]:
                continue
            if q:
                gid_str = f"g{it['global_id']}"
                lid_str = " ".join(f"l{l}" for ls in it["local_ids"].values() for l in ls)
                cam_str = " ".join(it["cameras"])
                if q not in gid_str and q not in str(it["global_id"]) and q not in lid_str and q not in cam_str.lower():
                    continue
            row = dict(it)
            row["review"] = reviews.get(str(it["global_id"]))
            items.append(row)

        if sort_by == "cameras":
            items.sort(key=lambda x: (-x["camera_count"], -x["detection_count"]))
        elif sort_by == "gid":
            items.sort(key=lambda x: x["global_id"])
        elif sort_by == "quality":
            items.sort(key=lambda x: (-x["mean_quality"], -x["detection_count"]))
        elif sort_by == "first_seen":
            items.sort(key=lambda x: (x["first_sec"], x["global_id"]))
        else:
            items.sort(key=lambda x: (-x["detection_count"], x["global_id"]))

        self._send_json({
            "run": store.name,
            "total": len(items),
            "limit": limit,
            "offset": offset,
            "items": items[offset:offset + limit],
        })

    def _handle_identity_detail(self, store: RunStore, qs: dict) -> None:
        gid = _safe_int(qs.get("gid", ["1"])[0], 1)
        item = next((x for x in store.identities_list if x["global_id"] == gid), None)
        if item is None:
            return self._send_json({"error": f"Global ID G{gid} not found"}, status=404)
        ts = sorted(store.tracklets_by_gid[gid], key=lambda x: (x["start_sec"], x["camera"]))
        tids = [t["tracklet_id"] for t in ts]
        sim_matrix = [
            [1.0 if a == b else store.pair_similarity(a, b) for b in tids]
            for a in tids
        ]
        uncertain = [
            p for p in store.summary.get("uncertain_pairs", [])
            if p.get("tid_a") in tids or p.get("tid_b") in tids
        ]
        reviews = store.load_reviews()
        self._send_json({
            "identity": item,
            "review": reviews.get(str(gid)),
            "tracklets": ts,
            "similarity_matrix": {"tids": tids, "values": sim_matrix},
            "uncertain_pairs": uncertain,
        })

    def _handle_transitions(self, store: RunStore) -> None:
        pair_counts: dict[tuple[str, str], list[float]] = defaultdict(list)
        for ev in store.transitions_events:
            pair_counts[(ev["from_camera"], ev["to_camera"])].append(ev["gap_sec"])
        matrix = []
        for c1 in store.cameras:
            for c2 in store.cameras:
                if c1 == c2:
                    continue
                gaps = pair_counts.get((c1, c2), [])
                matrix.append({
                    "from": c1, "to": c2, "count": len(gaps),
                    "median_gap_sec": round(float(np.median(gaps)), 1) if gaps else None,
                    "min_gap_sec": round(float(min(gaps)), 1) if gaps else None,
                    "max_gap_sec": round(float(max(gaps)), 1) if gaps else None,
                })
        self._send_json({
            "run": store.name,
            "cameras": store.cameras,
            "matrix": matrix,
            "events": store.transitions_events,
            "total_events": len(store.transitions_events),
        })

    def _handle_detections(self, store: RunStore, qs: dict) -> None:
        cam_filter = qs.get("camera", [""])[0].strip()
        gid_s = qs.get("gid", [""])[0].strip()
        gid_filter = _safe_int(gid_s) if gid_s else None
        min_conf = _safe_float(qs.get("min_conf", ["0"])[0], 0.0)
        limit = min(200, max(1, _safe_int(qs.get("limit", ["48"])[0], 48)))
        offset = max(0, _safe_int(qs.get("offset", ["0"])[0], 0))

        items = []
        for t in store.tracklets:
            if cam_filter and t["camera"] != cam_filter:
                continue
            if gid_filter is not None and t["global_id"] != gid_filter:
                continue
            if t.get("mean_conf", 0.0) < min_conf:
                continue
            if "sample_frame" not in t:
                continue
            items.append({
                "tracklet_id": t["tracklet_id"],
                "global_id": t["global_id"],
                "local_id": t["local_id"],
                "camera": t["camera"],
                "frame": t["sample_frame"],
                "time_sec": round(t["sample_frame"] / max(_safe_float(store.meta.get(t["camera"], {}).get("fps"), 12.5), 1.0), 2),
                "box": t["sample_box"],
                "n_obs": t["n_obs"],
                "n_embeddings": t["n_embeddings"],
                "mean_conf": t["mean_conf"],
                "mean_quality": t["mean_quality"],
                "purity": t["purity"],
                "confidence": t["confidence"],
            })
        items.sort(key=lambda x: (-x["n_obs"], x["global_id"]))
        self._send_json({"run": store.name, "total": len(items), "items": items[offset:offset + limit]})

    def _handle_mismatches(self, store: RunStore) -> None:
        reviews = store.load_reviews()
        uncertain_enriched = []
        for p in store.summary.get("uncertain_pairs", []):
            ta = store.tracklets_by_tid.get(p["tid_a"])
            tb = store.tracklets_by_tid.get(p["tid_b"])
            if not ta or not tb:
                continue
            uncertain_enriched.append({
                **p,
                "tracklet_a": ta,
                "tracklet_b": tb,
                "review_a": reviews.get(str(ta["global_id"])),
                "review_b": reviews.get(str(tb["global_id"])),
            })

        low_purity = sorted(
            [t for t in store.tracklets if t["n_embeddings"] >= 3 and t["purity"] < 0.78],
            key=lambda x: (x["purity"], -x["n_obs"]),
        )

        same_cam_dups = []
        for gid, ts in store.tracklets_by_gid.items():
            by_cam = defaultdict(list)
            for t in ts:
                by_cam[t["camera"]].append(t)
            for cam, cts in by_cam.items():
                if len(cts) >= 3:
                    same_cam_dups.append({
                        "global_id": gid, "camera": cam, "fragments": len(cts),
                        "total_obs": sum(t["n_obs"] for t in cts),
                        "confidence": cts[0]["confidence"],
                    })
        same_cam_dups.sort(key=lambda x: -x["fragments"])

        self._send_json({
            "run": store.name,
            "confidence_tiers": store.summary.get("confidence_tiers", {}),
            "n_uncertain_pairs": store.summary.get("n_uncertain_pairs", len(uncertain_enriched)),
            "uncertain_pairs": uncertain_enriched,
            "low_purity_tracklets": low_purity,
            "fragmented_identities": same_cam_dups,
        })

    def _handle_videos(self, store: RunStore) -> None:
        vids = []
        mosaic = store.run_dir / "mosaic.mp4"
        if mosaic.is_file():
            vids.append({
                "id": f"{store.name}_mosaic", "label": "Multi-Camera Synchronized Mosaic",
                "camera": "mosaic", "kind": "rendered_mosaic",
                "rel_path": str(mosaic.relative_to(ROOT)),
                "size_mb": round(mosaic.stat().st_size / 1e6, 2),
                "has_overlay_stream": False,
            })
        for cam in store.cameras:
            ann = store.run_dir / "annotated" / f"{cam}.mp4"
            if ann.is_file():
                m = store.meta.get(cam, {})
                vids.append({
                    "id": f"{store.name}_ann_{cam}", "label": f"{cam} (Annotated MP4)",
                    "camera": cam, "kind": "annotated_mp4",
                    "rel_path": str(ann.relative_to(ROOT)),
                    "size_mb": round(ann.stat().st_size / 1e6, 2),
                    "fps": m.get("fps", 12.5), "n_frames": m.get("n_frames", 0),
                    "width": m.get("width", 1920), "height": m.get("height", 1080),
                    "has_overlay_stream": True,
                })
            src = store.sources.get(cam)
            if src and src.is_file():
                m = store.meta.get(cam, {})
                vids.append({
                    "id": f"{store.name}_src_{cam}", "label": f"{cam} (Live Box Overlay Player)",
                    "camera": cam, "kind": "source_with_overlay",
                    "rel_path": str(src.relative_to(ROOT)),
                    "size_mb": round(src.stat().st_size / 1e6, 2),
                    "fps": m.get("fps", 25.0), "n_frames": m.get("n_frames", 0),
                    "stride": m.get("stride", 1),
                    "width": m.get("width", 1920), "height": m.get("height", 1080),
                    "has_overlay_stream": True,
                })
        self._send_json({"run": store.name, "videos": vids})

    def _handle_video_file(self, qs: dict) -> None:
        rel = qs.get("path", [""])[0]
        target = (ROOT / unquote(rel)).resolve()
        if ROOT.resolve() not in target.parents or not target.is_file() or target.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
            return self._send_json({"error": "Invalid video path"}, status=404)
        self._serve_range_file(target)

    def _handle_asset(self, store: RunStore, qs: dict) -> None:
        rel = qs.get("file", [""])[0]
        target = (store.run_dir / unquote(rel)).resolve()
        if store.run_dir.resolve() not in target.parents or not target.is_file():
            return self._send_json({"error": "Asset not found"}, status=404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send_bytes(target.read_bytes(), ctype, cache="public, max-age=120")

    def _serve_static(self, req_path: str) -> None:
        clean = req_path.lstrip("/") or "index.html"
        target = (self.dist_dir / clean).resolve()
        if self.dist_dir.resolve() not in target.parents and target != self.dist_dir.resolve():
            return self._send_json({"error": "Forbidden"}, status=403)
        if not target.is_file():
            target = self.dist_dir / "index.html"
        if not target.is_file():
            msg = b"Frontend not built yet. Run: npm --prefix frontend run build"
            return self._send_bytes(msg, "text/plain; charset=utf-8")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        cache = "public, max-age=3600" if clean.startswith("assets/") else "no-store"
        self._send_bytes(target.read_bytes(), ctype, cache=cache)


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve(host: str = "127.0.0.1", port: int = 8787, dist_dir: Path | None = None) -> ThreadingHTTPServer:
    """Create and return the configured ThreadingHTTPServer."""
    if dist_dir is not None:
        DashboardHandler.dist_dir = Path(dist_dir)
    return _ReusableHTTPServer((host, port), DashboardHandler)
