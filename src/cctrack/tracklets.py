"""Stage 2: turn raw tracker tracks into clean, embedded tracklets.

A raw single-camera track can be *impure* (the tracker swapped two people) - one wrong ID switch
poisons every later cross-camera decision. So we split a raw track wherever the appearance
changes abruptly, and let the global association (stage 3) re-merge pieces that really belong together.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .extract import CONF, EMB, F, OCC, Q, TID, X1, X2, Y1, Y2, CameraData
from .reid import l2norm


@dataclass
class Tracklet:
    tid: int                       # unique tracklet id (index in the global list)
    camera: str
    cam_idx: int
    local_id: int                  # id given by the single-camera tracker
    seg: int                       # segment index after splitting (0 = whole/first)
    obs: np.ndarray                # (n, 9) rows of CameraData.obs, sorted by frame
    embs: np.ndarray               # (m, D)
    emb_q: np.ndarray              # (m,)
    emb_frames: np.ndarray         # (m,)
    descriptor: np.ndarray | None = None   # (D,)  quality-weighted mean, L2-normalised
    protos: np.ndarray | None = None       # (k, D) temporal-bin prototypes
    thumbs: list = field(default_factory=list)
    fps: float = 25.0

    @property
    def start(self) -> int:
        return int(self.obs[0, F])

    @property
    def end(self) -> int:
        return int(self.obs[-1, F])

    @property
    def n(self) -> int:
        return len(self.obs)

    @property
    def has_embedding(self) -> bool:
        return self.descriptor is not None

    @property
    def first_box(self) -> np.ndarray:
        return self.obs[0, X1:Y2 + 1]

    @property
    def last_box(self) -> np.ndarray:
        return self.obs[-1, X1:Y2 + 1]

    @property
    def mean_quality(self) -> float:
        return float(self.emb_q.mean()) if len(self.emb_q) else 0.0


def _weighted_mean(e: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.maximum(w, 1e-3)
    return l2norm((e * w[:, None]).sum(0))


def find_split_points(embs: np.ndarray, quals: np.ndarray, thr: float, min_support: int,
                      max_splits: int) -> list[int]:
    """Indices (into embs) at which a new segment starts. Recursive best-cut search."""
    m = len(embs)
    if m < 2 * min_support:
        return []
    w = np.maximum(quals, 1e-3)[:, None]
    P = np.concatenate([np.zeros((1, embs.shape[1])), np.cumsum(embs * w, axis=0)], 0)
    cuts: list[int] = []

    def rec(lo: int, hi: int) -> None:
        if len(cuts) >= max_splits or hi - lo < 2 * min_support:
            return
        best_i, best_s = -1, 2.0
        for i in range(lo + min_support, hi - min_support + 1):
            left, right = P[i] - P[lo], P[hi] - P[i]
            s = float(l2norm(left) @ l2norm(right))
            if s < best_s:
                best_i, best_s = i, s
        if best_i >= 0 and best_s < thr:
            cuts.append(best_i)
            rec(lo, best_i)
            rec(best_i, hi)

    rec(0, m)
    return sorted(cuts)


def interaction_cut_frames(frames: np.ndarray, occ: np.ndarray, thr: float, min_run: int, min_piece: int) -> list[float]:
    """Frames at which to cut a track because it was heavily occluded by another person.

    ID switches overwhelmingly happen while two people overlap, and during the overlap the crops are
    (rightly) excluded from embedding, so appearance alone cannot reveal the swap. We therefore cut in the
    middle of every occlusion run; stage 3 re-links the pieces if they really are the same person.
    """
    hot = occ >= thr
    n = len(frames)
    cuts, i = [], 0
    while i < n:
        if hot[i]:
            j = i
            while j + 1 < n and hot[j + 1] and frames[j + 1] - frames[j] <= 3:
                j += 1
            if j - i + 1 >= min_run:
                cuts.append((frames[i] + frames[j]) / 2.0)
            i = j + 1
        else:
            i += 1
    accepted, last = [], -np.inf
    for c in cuts:
        left = int(np.sum((frames > last) & (frames <= c)))
        right = int(np.sum(frames > c))
        if left >= min_piece and right >= min_piece:
            accepted.append(c)
            last = c
    return accepted


def _build_descriptors(t: Tracklet, max_protos: int) -> None:
    if len(t.embs) == 0:
        return
    t.descriptor = _weighted_mean(t.embs, t.emb_q)
    k = int(min(max_protos, len(t.embs)))
    protos = []
    for idx in np.array_split(np.arange(len(t.embs)), k):
        if len(idx):
            protos.append(_weighted_mean(t.embs[idx], t.emb_q[idx]))
    t.protos = np.stack(protos).astype(np.float32)
    t.descriptor = t.descriptor.astype(np.float32)


def build_tracklets(cfg, cams: dict[str, CameraData]) -> list[Tracklet]:
    tc = cfg.tracklets
    out: list[Tracklet] = []
    for cam_idx, (cam, cd) in enumerate(cams.items()):
        if len(cd.obs) == 0:
            continue
        order = np.lexsort((cd.obs[:, F], cd.obs[:, TID]))
        obs = cd.obs[order]
        ids = obs[:, TID].astype(int)
        for local_id in np.unique(ids):
            rows = obs[ids == local_id]
            if cfg.association.drop_short_tracklets and len(rows) < tc.min_frames:
                continue                       # very short raw tracks are almost always false positives
            erow = rows[:, EMB].astype(int)
            has = erow >= 0
            e_all = cd.embs[erow[has]] if has.any() else np.zeros((0, cd.embs.shape[1] if cd.embs.ndim == 2 else 1), np.float32)
            e_fr = rows[has, F]
            e_q = rows[has, Q]

            frame_cuts: list[float] = []
            if tc.split.enabled and len(e_all) >= 2 * tc.split.min_support:
                cuts = find_split_points(e_all, e_q, tc.split.threshold, tc.split.min_support, tc.split.max_splits)
                frame_cuts = [(e_fr[i - 1] + e_fr[i]) / 2.0 for i in cuts]

            sp = tc.split
            if sp.get("cut_at_interactions", False):
                frame_cuts += interaction_cut_frames(rows[:, F], rows[:, OCC], sp.interaction_occ,
                                                     sp.min_interaction_frames, sp.min_piece_obs)
                frame_cuts = sorted(set(frame_cuts))

            bounds = [-np.inf] + frame_cuts + [np.inf]
            for seg in range(len(bounds) - 1):
                lo, hi = bounds[seg], bounds[seg + 1]
                rmask = (rows[:, F] > lo) & (rows[:, F] <= hi)
                emask = (e_fr > lo) & (e_fr <= hi)
                if not rmask.any():
                    continue
                t = Tracklet(
                    tid=-1, camera=cam, cam_idx=cam_idx, local_id=int(local_id), seg=seg,
                    obs=rows[rmask], embs=e_all[emask], emb_q=e_q[emask], emb_frames=e_fr[emask],
                    thumbs=[th for th in cd.thumbs.get(int(local_id), [])
                            if lo < th[1] <= hi] or list(cd.thumbs.get(int(local_id), [])),
                    fps=cd.meta["fps"],
                )
                _build_descriptors(t, tc.max_prototypes)
                out.append(t)
    for i, t in enumerate(out):
        t.tid = i
    return out
