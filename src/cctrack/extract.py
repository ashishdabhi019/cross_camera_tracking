"""Stage 1: run detection + single-camera tracking + quality-gated Re-ID embedding on one video.

The result (CameraData) is cached to disk, so association / tuning / evaluation can be re-run in
seconds without touching the GPU again.
"""
from __future__ import annotations

import logging
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .quality import blur_score, cheap_quality, crop_box, full_quality
from .reid import ColorHistEmbedder, Embedder
from .tracking import iter_tracked_frames, video_meta

log = logging.getLogger("cctrack.extract")

# columns of CameraData.obs
F, TID, X1, Y1, X2, Y2, CONF, Q, EMB, OCC = range(10)
CACHE_VERSION = 3


@dataclass
class CameraData:
    camera: str
    video_path: str
    meta: dict
    obs: np.ndarray                      # (N, 10): frame, track_id, x1,y1,x2,y2, conf, quality, emb_row(-1 = none), occlusion
    embs: np.ndarray                     # (M, D) float32, L2-normalised
    thumbs: dict = field(default_factory=dict)   # track_id -> [(quality, frame, jpg_bytes), ...]
    stride: int = 1
    color_sigs: np.ndarray | None = None         # (M, 152) float32, L2-normed torso[:76] + legs[76:] HSV


def estimate_camera_gains(video_path: Path, n_samples: int = 24) -> np.ndarray:
    """Gray-world per-channel gains (BGR) of a camera, from frames sampled over the whole video."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    means = []
    for k in range(n_samples):
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * total / n_samples))
        ok, fr = cap.read()
        if not ok:
            break
        means.append(fr.reshape(-1, 3).mean(0))
    cap.release()
    if not means:
        return np.ones(3, np.float32)
    m = np.mean(means, 0)
    return (m.mean() / np.maximum(m, 1e-3)).astype(np.float32)


def _apply_gains(crop: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return np.clip(crop.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)


def _thumb(crop: np.ndarray) -> bytes:
    h = 128
    w = max(8, int(crop.shape[1] * h / crop.shape[0]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes() if ok else b""


def _drop_densest_temporal(items: list[tuple], max_len: int, frame_fn, qual_fn) -> tuple | None:
    """When exceeding max_len, prune lowest-quality item from the most crowded temporal bin.

    Preserves uniform start-to-end coverage across long or ID-switched tracks.
    """
    if len(items) <= max_len:
        return None
    n_bins = max(4, min(max_len, 16))
    frames = [frame_fn(x) for x in items]
    f0, f1 = min(frames), max(frames)
    first_i, last_i = int(np.argmin(frames)), int(np.argmax(frames))
    span = max(f1 - f0, 1)
    bins: dict[int, list[int]] = defaultdict(list)
    for idx, fr in enumerate(frames):
        b = min(n_bins - 1, int((fr - f0) * n_bins / (span + 1e-6)))
        bins[b].append(idx)
    crowded = max(bins.values(), key=lambda idxs: (len(idxs), -min(qual_fn(items[i]) for i in idxs)))
    cands = [i for i in crowded if i not in (first_i, last_i)] or crowded
    victim = min(cands, key=lambda i: qual_fn(items[i]))
    return items.pop(victim)


def extract_camera(cfg, video_path: Path, camera: str, embedder: Embedder, work_dir: Path) -> CameraData:
    q = cfg.quality
    meta = video_meta(video_path)
    stride = int(cfg.detector.vid_stride) if cfg.tracker.backend == "ultralytics" else 1

    wb_gains = estimate_camera_gains(video_path)
    gains = wb_gains if cfg.reid.get("camera_white_balance", False) else None
    if gains is not None:
        log.info("[%s] white-balance gains (BGR): %s", camera, np.round(gains, 3))

    color_hist = ColorHistEmbedder()
    obs: list[list[float]] = []
    emb_store: list[np.ndarray | None] = []
    color_store: list[np.ndarray | None] = []
    per_track: dict[int, list[tuple[float, int, int, int]]] = defaultdict(list)   # tid -> [(q, fidx, obs_idx, emb_row)]
    last_embed_k: dict[int, int] = {}
    prev_occ: dict[int, float] = {}
    thumbs: dict[int, list] = defaultdict(list)

    total = meta["n_frames"] // max(stride, 1) or None
    it = iter_tracked_frames(cfg, video_path, camera, work_dir)
    for k, (fidx, frame, boxes, ids, confs) in enumerate(tqdm(it, total=total, desc=f"[{camera}]", unit="f")):
        if len(boxes) == 0:
            continue
        keep = (boxes[:, 3] - boxes[:, 1]) >= cfg.detector.min_box_height
        # safety: a track id can only appear once per frame (external MOT files may violate this)
        _, first = np.unique(ids, return_index=True)
        dedup = np.zeros(len(ids), bool)
        dedup[first] = True
        keep &= dedup
        boxes, ids, confs = boxes[keep], ids[keep], confs[keep]
        if len(boxes) == 0:
            continue
        cq, ok, occ = cheap_quality(frame.shape, boxes, confs, q)

        # Throttle re-embedding once a stationary track fills its sample budget,
        # but always re-embed immediately after emerging from occlusion.
        due = []
        for i in range(len(boxes)):
            tid = int(ids[i])
            was_occ = prev_occ.get(tid, 0.0)
            prev_occ[tid] = float(occ[i])
            if not ok[i]:
                continue
            n_have = len(per_track[tid])
            step = q.embed_stride if n_have < q.max_embeds_per_track else q.embed_stride * 8
            recovered = was_occ > 0.25 and float(occ[i]) <= 0.15
            if recovered or (k - last_embed_k.get(tid, -10**9) >= step):
                due.append(i)

        crops, due_ok = [], []
        for i in due:
            c = crop_box(frame, boxes[i])
            if c is None:
                continue
            b = blur_score(c, q.blur_ref)
            fq = full_quality(float(cq[i]), b)
            if fq < q.min_quality:
                continue
            crops.append(c)
            due_ok.append((i, fq))

        first_obs_idx = len(obs)
        for i in range(len(boxes)):
            obs.append([fidx, int(ids[i]), *map(float, boxes[i]), float(confs[i]), float(cq[i]), -1, float(occ[i])])

        if crops:
            wb_crops = [_apply_gains(c, wb_gains) for c in crops]
            feats = embedder.embed(wb_crops if gains is not None else crops)
            csigs = color_hist.embed_parts(wb_crops)
            for (i, fq), feat, csig, crop in zip(due_ok, feats, csigs, crops):
                tid = int(ids[i])
                oi = first_obs_idx + i
                row = len(emb_store)
                emb_store.append(feat.astype(np.float32))
                color_store.append(csig.astype(np.float32))
                obs[oi][EMB] = row
                obs[oi][Q] = fq
                last_embed_k[tid] = k
                lst = per_track[tid]
                lst.append((fq, fidx, oi, row))
                dropped = _drop_densest_temporal(lst, q.max_embeds_per_track, lambda t: t[1], lambda t: t[0])
                if dropped is not None:
                    _, _, doi, drow = dropped
                    obs[doi][EMB] = -1
                    emb_store[drow] = None
                    color_store[drow] = None
                th = thumbs[tid]
                th.append((fq, fidx, _thumb(crop)))
                _drop_densest_temporal(th, 8, lambda t: t[1], lambda t: t[0])

    obs_a = np.asarray(obs, dtype=np.float64).reshape(-1, 10)
    # compact the embedding & color-signature tables
    alive = [i for i, e in enumerate(emb_store) if e is not None]
    remap = {old: new for new, old in enumerate(alive)}
    if alive:
        embs = np.stack([emb_store[i] for i in alive]).astype(np.float32)
        color_sigs = np.stack([color_store[i] for i in alive]).astype(np.float32)
    else:
        embs = np.zeros((0, getattr(embedder, "dim", 1) or 1), np.float32)
        color_sigs = np.zeros((0, color_hist.dim), np.float32)
    rows = obs_a[:, EMB].astype(int)
    obs_a[:, EMB] = np.array([remap.get(r, -1) if r >= 0 else -1 for r in rows], dtype=np.float64)
    log.info("[%s] %d detections, %d track ids, %d embeddings", camera, len(obs_a),
             len(np.unique(obs_a[:, TID])) if len(obs_a) else 0, len(embs))
    return CameraData(camera, str(video_path), meta, obs_a, embs, dict(thumbs), stride, color_sigs=color_sigs)


def save_camera(cd: CameraData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cd, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_camera(path: Path) -> CameraData:
    with open(path, "rb") as f:
        return pickle.load(f)
