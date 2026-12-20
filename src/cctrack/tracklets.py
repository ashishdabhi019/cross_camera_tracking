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
    obs: np.ndarray                # (n, 10) rows of CameraData.obs sorted by frame
    embs: np.ndarray               # (m, D)
    emb_q: np.ndarray              # (m,)
    emb_frames: np.ndarray         # (m,)
    descriptor: np.ndarray | None = None   # (D,)  quality-weighted mean, L2-normalised
    protos: np.ndarray | None = None       # (k, D) temporal-bin prototypes
    thumbs: list = field(default_factory=list)
    fps: float = 25.0
    color_torso: np.ndarray | None = None  # (76,) L2-normed torso HSV
    color_legs: np.ndarray | None = None   # (76,) L2-normed legs HSV
    purity: float = 1.0
    confidence: str = "single"             # confirmed | probable | uncertain | rejected | single | orphan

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


def _compute_purity(embs: np.ndarray, mu_split: np.ndarray | None) -> float:
    """Mean cosine agreement around the tracklet mean vector (1.0 = completely consistent)."""
    if len(embs) < 2:
        return 1.0
    ec = l2norm(embs - mu_split) if mu_split is not None else embs
    mean_v = l2norm(ec.mean(axis=0))
    return float(np.mean(ec @ mean_v))


def _build_descriptors(t: Tracklet, max_protos: int, color_sigs: np.ndarray | None = None,
                       mu_split: np.ndarray | None = None) -> None:
    if len(t.embs) == 0:
        return
    t.descriptor = _weighted_mean(t.embs, t.emb_q).astype(np.float32)
    k = int(min(max_protos, len(t.embs)))
    protos = []
    for idx in np.array_split(np.arange(len(t.embs)), k):
        if len(idx):
            protos.append(_weighted_mean(t.embs[idx], t.emb_q[idx]))
    t.protos = np.stack(protos).astype(np.float32)
    t.purity = _compute_purity(t.embs, mu_split)
    if color_sigs is not None and len(color_sigs):
        half = color_sigs.shape[1] // 2
        t.color_torso = _weighted_mean(color_sigs[:, :half], t.emb_q).astype(np.float32)
        t.color_legs = _weighted_mean(color_sigs[:, half:], t.emb_q).astype(np.float32)


def overlap_median_iou(a: Tracklet, b: Tracklet) -> tuple[int, float]:
    """Return (n_common_frames, median_IoU) on shared frame indices."""
    fa, fb = a.obs[:, F].astype(int), b.obs[:, F].astype(int)
    common, ia, ib = np.intersect1d(fa, fb, assume_unique=False, return_indices=True)
    if len(common) == 0:
        return 0, 0.0
    ba, bb = a.obs[ia, X1:Y2 + 1], b.obs[ib, X1:Y2 + 1]
    ix1 = np.maximum(ba[:, 0], bb[:, 0])
    iy1 = np.maximum(ba[:, 1], bb[:, 1])
    ix2 = np.minimum(ba[:, 2], bb[:, 2])
    iy2 = np.minimum(ba[:, 3], bb[:, 3])
    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    aa = (ba[:, 2] - ba[:, 0]) * (ba[:, 3] - ba[:, 1])
    ab = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
    iou = inter / np.maximum(aa + ab - inter, 1e-6)
    return int(len(common)), float(np.median(iou))


def _dedup_camera_tracklets(ts: list[Tracklet], max_protos: int, mu_split: np.ndarray | None,
                            min_iou: float, min_sim: float, min_ov: int) -> list[Tracklet]:
    """Merge overlapping duplicate detector tracks belonging to the same person in one camera."""
    n = len(ts)
    if n < 2:
        return ts
    merged_into: dict[int, int] = {}
    # Order longest / highest-quality first as primary anchors
    order = sorted(range(n), key=lambda i: -(ts[i].n * (0.5 + ts[i].mean_quality)))
    for pos_a, ia in enumerate(order):
        if ia in merged_into:
            continue
        ta = ts[ia]
        for ib in order[pos_a + 1:]:
            if ib in merged_into:
                continue
            tb = ts[ib]
            if min(ta.end, tb.end) - max(ta.start, tb.start) + 1 < min_ov:
                continue
            n_common, med_iou = overlap_median_iou(ta, tb)
            if n_common < min_ov or med_iou < min_iou:
                continue
            if not (ta.has_embedding and tb.has_embedding):
                continue
            da = l2norm(ta.descriptor - mu_split) if mu_split is not None else ta.descriptor
            db = l2norm(tb.descriptor - mu_split) if mu_split is not None else tb.descriptor
            if float(da @ db) < min_sim:
                continue
            # Merge tb into ta cleanly (keep best-conf observation per frame, combine embeddings)
            merged_into[ib] = ia
            by_f: dict[int, np.ndarray] = {int(r[F]): r for r in ta.obs}
            for r in tb.obs:
                fr = int(r[F])
                if fr not in by_f or r[CONF] > by_f[fr][CONF]:
                    by_f[fr] = r
            ta.obs = np.stack([by_f[k] for k in sorted(by_f)])
            # Combine embeddings in frame order
            all_e = np.concatenate([ta.embs, tb.embs], axis=0)
            all_q = np.concatenate([ta.emb_q, tb.emb_q], axis=0)
            all_f = np.concatenate([ta.emb_frames, tb.emb_frames], axis=0)
            eo = np.argsort(all_f, kind="stable")
            ta.embs, ta.emb_q, ta.emb_frames = all_e[eo], all_q[eo], all_f[eo]
            ta.thumbs = sorted(ta.thumbs + tb.thumbs, key=lambda x: x[1])[:8]
            _build_descriptors(ta, max_protos, mu_split=mu_split)
    return [ts[i] for i in range(n) if i not in merged_into]


def _global_split_mean(cams: dict[str, CameraData]) -> np.ndarray | None:
    mats = [cd.embs for cd in cams.values() if getattr(cd, "embs", None) is not None and len(cd.embs)]
    if not mats:
        return None
    all_e = np.concatenate(mats, axis=0)
    if len(all_e) < 10:
        return None
    return all_e.mean(axis=0).astype(np.float32)


def build_tracklets(cfg, cams: dict[str, CameraData]) -> list[Tracklet]:
    tc = cfg.tracklets
    sp = tc.split
    mu_split = _global_split_mean(cams) if sp.get("center_for_split", True) else None
    dedup = tc.get("dedup", None)
    do_dedup = bool(dedup.get("enabled", False)) if dedup is not None else False
    out: list[Tracklet] = []
    for cam_idx, (cam, cd) in enumerate(cams.items()):
        if len(cd.obs) == 0:
            continue
        order = np.lexsort((cd.obs[:, F], cd.obs[:, TID]))
        obs = cd.obs[order]
        ids = obs[:, TID].astype(int)
        csigs = getattr(cd, "color_sigs", None)
        cam_ts: list[Tracklet] = []
        for local_id in np.unique(ids):
            rows = obs[ids == local_id]
            if cfg.association.drop_short_tracklets and len(rows) < tc.min_frames:
                continue                       # very short raw tracks are almost always false positives
            erow = rows[:, EMB].astype(int)
            has = erow >= 0
            e_all = cd.embs[erow[has]] if has.any() else np.zeros((0, cd.embs.shape[1] if cd.embs.ndim == 2 else 1), np.float32)
            c_all = csigs[erow[has]] if (has.any() and csigs is not None and len(csigs)) else None
            e_fr = rows[has, F]
            e_q = rows[has, Q]

            frame_cuts: list[float] = []
            if sp.enabled and len(e_all) >= 2 * sp.min_support:
                e_for_split = l2norm(e_all - mu_split).astype(np.float32) if mu_split is not None else e_all
                cuts = find_split_points(e_for_split, e_q, sp.threshold, sp.min_support, sp.max_splits)
                frame_cuts = [(e_fr[i - 1] + e_fr[i]) / 2.0 for i in cuts]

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
                seg_thumbs = [th for th in cd.thumbs.get(int(local_id), []) if lo < th[1] <= hi]
                t = Tracklet(
                    tid=-1, camera=cam, cam_idx=cam_idx, local_id=int(local_id), seg=seg,
                    obs=rows[rmask], embs=e_all[emask], emb_q=e_q[emask], emb_frames=e_fr[emask],
                    thumbs=seg_thumbs, fps=cd.meta["fps"],
                )
                seg_csig = c_all[emask] if c_all is not None else None
                _build_descriptors(t, tc.max_prototypes, color_sigs=seg_csig, mu_split=mu_split)
                cam_ts.append(t)
        if do_dedup:
            cam_ts = _dedup_camera_tracklets(
                cam_ts, tc.max_prototypes, mu_split,
                min_iou=float(dedup.min_iou), min_sim=float(dedup.min_sim),
                min_ov=int(dedup.min_overlap_frames),
            )
        out.extend(cam_ts)
    for i, t in enumerate(out):
        t.tid = i
    return out
