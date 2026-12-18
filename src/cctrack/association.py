"""Stage 3: global identity assignment across cameras.

Why constrained agglomerative clustering (and not frame-by-frame gallery matching)?
  * the videos are offline, so we can use *all* evidence of a tracklet at once;
  * one decision per tracklet-pair instead of one per frame => far fewer chances to be wrong;
  * hard constraints are enforced: one person cannot be two overlapping tracklets in the same camera;
  * average linkage + a pair floor stops "chaining" (A~B, B~C, but A!~C) which creates false matches;
  * the same step repairs within-camera fragmentation and tracker ID switches.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

from .reid import l2norm
from .tracklets import Tracklet

log = logging.getLogger("cctrack.association")
NEG = -1e9


# ---------------------------------------------------------------------------------------------
def apply_camera_centering(tracklets: list[Tracklet]) -> None:
    """Optional: subtract the per-camera mean descriptor (reduces camera-specific bias)."""
    by_cam: dict[str, list[Tracklet]] = {}
    for t in tracklets:
        if t.has_embedding:
            by_cam.setdefault(t.camera, []).append(t)
    for ts in by_cam.values():
        if len(ts) < 3:
            continue
        mu = np.mean([t.descriptor for t in ts], axis=0)
        for t in ts:
            t.descriptor = l2norm(t.descriptor - mu).astype(np.float32)
            t.protos = l2norm(t.protos - mu, axis=1).astype(np.float32)


def pairwise_similarity(tracklets: list[Tracklet], mean_weight: float = 0.7) -> np.ndarray:
    """S[i,j] = w*cos(descriptor_i, descriptor_j) + (1-w)*chamfer(protos_i, protos_j).

    Tracklets without embedding get NEG rows/cols.
    """
    n = len(tracklets)
    S = np.full((n, n), NEG, dtype=np.float64)
    idx = [i for i, t in enumerate(tracklets) if t.has_embedding]
    if not idx:
        return S
    D = np.stack([tracklets[i].descriptor for i in idx]).astype(np.float64)
    mean_sim = D @ D.T

    K = max(len(tracklets[i].protos) for i in idx)
    d = D.shape[1]
    J = len(idx)
    P = np.zeros((J, K, d), dtype=np.float32)
    M = np.zeros((J, K), dtype=bool)
    for a, i in enumerate(idx):
        p = tracklets[i].protos
        P[a, :len(p)] = p
        M[a, :len(p)] = True
    Pflat = P.reshape(-1, d)

    cham = np.zeros_like(mean_sim)
    for a in range(J):
        Ka = int(M[a].sum())
        sim = (Pflat @ P[a, :Ka].T).reshape(J, K, Ka)          # (j, proto l of j, proto k of a)
        sim = np.where(M[:, :, None], sim, -np.inf)            # ignore padded prototypes of j
        mean_a = sim.max(axis=1).mean(axis=1)                  # for each a-proto: best j-proto
        best_for_j = sim.max(axis=2)                           # for each j-proto: best a-proto
        mean_j = np.where(M, best_for_j, 0.0).sum(1) / np.maximum(M.sum(1), 1)
        cham[a] = 0.5 * (mean_a + mean_j)

    w = float(mean_weight)
    full = w * mean_sim + (1 - w) * cham
    S[np.ix_(idx, idx)] = full
    return S


def forbid_matrix(tracklets: list[Tracklet], max_overlap_frames: int) -> np.ndarray:
    """True where two tracklets can't be the same person (same camera, overlapping in time)."""
    n = len(tracklets)
    F = np.zeros((n, n), dtype=bool)
    cams = np.array([t.cam_idx for t in tracklets])
    st = np.array([t.start for t in tracklets])
    en = np.array([t.end for t in tracklets])
    for i in range(n):
        same = cams == cams[i]
        overlap = np.minimum(en[i], en) - np.maximum(st[i], st) + 1
        F[i] = same & (overlap > max_overlap_frames)
    np.fill_diagonal(F, True)
    return F


def _center_h(box: np.ndarray) -> tuple[np.ndarray, float]:
    c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    return c, float(box[3] - box[1])


def motion_compat(a: Tracklet, b: Tracklet, max_gap_sec: float, max_dist_ratio: float) -> float:
    """0..1: how plausible is it that one tracklet continues the other (same camera)?
    0 = impossible / too far apart in time / unknown."""
    if a.camera != b.camera:
        return 0.0
    if a.end < b.start:
        first, second = a, b
    elif b.end < a.start:
        first, second = b, a
    else:
        return 0.0                                              # overlapping in time
    gap_s = (second.start - first.end) / first.fps
    if gap_s > max_gap_sec:
        return 0.0
    ca, ha = _center_h(first.last_box)
    cb, hb = _center_h(second.first_box)
    h = max((ha + hb) / 2.0, 1.0)
    allowed = max_dist_ratio * h * (1.0 + gap_s)
    dist = float(np.linalg.norm(ca - cb))
    return float(max(0.0, 1.0 - dist / allowed))


def spatiotemporal_bonus(tracklets: list[Tracklet], acfg) -> np.ndarray:
    n = len(tracklets)
    B = np.zeros((n, n))
    st = acfg.spatiotemporal
    if not st.enabled:
        return B
    by_cam: dict[int, list[int]] = {}
    for i, t in enumerate(tracklets):
        by_cam.setdefault(t.cam_idx, []).append(i)
    for ids in by_cam.values():
        for a in ids:
            for b in ids:
                if a < b:
                    m = motion_compat(tracklets[a], tracklets[b], st.max_gap_sec, st.max_dist_ratio)
                    B[a, b] = B[b, a] = st.bonus * m
    return B


def threshold_offsets(tracklets: list[Tracklet], acfg) -> np.ndarray:
    """Shift pair similarities so that a single threshold (= cross_cam_threshold) applies."""
    cams = np.array([t.cam_idx for t in tracklets])
    same = cams[:, None] == cams[None, :]
    return np.where(same, acfg.cross_cam_threshold - acfg.same_cam_threshold, 0.0)


# ---------------------------------------------------------------------------------------------
def constrained_average_linkage(sim: np.ndarray, forbid: np.ndarray, threshold: float,
                                floor: float = -np.inf) -> np.ndarray:
    """Greedy agglomerative clustering, average linkage, with cannot-link constraints.

    Merges the most similar pair of clusters while: avg similarity >= threshold, no cannot-link
    between any members, and the *worst* member pair is still >= floor.
    Returns a cluster label per item.
    """
    n = len(sim)
    avg = sim.astype(np.float64).copy()
    mn = avg.copy()
    forb = forbid.copy()
    np.fill_diagonal(forb, True)
    size = np.ones(n)
    labels = np.arange(n)
    while True:
        cand = np.where(forb | (mn < floor), -np.inf, avg)
        flat = int(np.argmax(cand))
        i, j = divmod(flat, n)
        if not np.isfinite(cand[i, j]) or cand[i, j] < threshold:
            break
        ni, nj = size[i], size[j]
        new = (ni * avg[i] + nj * avg[j]) / (ni + nj)
        avg[i, :], avg[:, i] = new, new
        m = np.minimum(mn[i], mn[j])
        mn[i, :], mn[:, i] = m, m
        f = forb[i] | forb[j]
        forb[i, :], forb[:, i] = f, f
        forb[i, i] = True
        forb[j, :], forb[:, j] = True, True
        size[i] = ni + nj
        labels[labels == j] = i
    return labels


def sequential_hungarian(sim: np.ndarray, forbid: np.ndarray, cam_idx: np.ndarray, threshold: float) -> np.ndarray:
    """Baseline: cameras processed one after another; each camera's tracklets are matched to the
    identities built so far with the Hungarian algorithm (no same-camera stitching)."""
    n = len(sim)
    labels = -np.ones(n, dtype=int)
    identities: list[list[int]] = []
    for c in sorted(set(cam_idx.tolist())):
        members = [i for i in range(n) if cam_idx[i] == c]
        if not identities:
            for i in members:
                identities.append([i])
                labels[i] = len(identities) - 1
            continue
        cost = np.full((len(members), len(identities)), 1e6)
        for a, i in enumerate(members):
            for g, mem in enumerate(identities):
                if any(forbid[i, m] for m in mem):
                    continue
                cost[a, g] = -float(np.mean([sim[i, m] for m in mem]))
        r, cc = linear_sum_assignment(cost)
        used = set()
        for a, g in zip(r, cc):
            if -cost[a, g] >= threshold:
                labels[members[a]] = g
                identities[g].append(members[a])
                used.add(a)
        for a, i in enumerate(members):
            if a not in used:
                identities.append([i])
                labels[i] = len(identities) - 1
    return labels


# ---------------------------------------------------------------------------------------------
def _attach_orphans(labels: np.ndarray, tracklets: list[Tracklet], orphans: list[int], acfg,
                    max_overlap: int) -> np.ndarray:
    """Attach tracklets that have (almost) no appearance evidence to a same-camera identity.

    Motion continuity alone is NOT enough in a crowd, so:
      * an orphan that has at least one embedding must also look similar (>= orphan_min_sim);
      * if the best candidate is not clearly better than a candidate of a *different* identity,
        the orphan is left alone (a new identity is safer than a wrong merge).
    """
    st = acfg.spatiotemporal
    next_label = int(labels.max()) + 1 if len(labels) and labels.max() >= 0 else 0
    for o in orphans:
        t = tracklets[o]
        cands = []
        for j, u in enumerate(tracklets):
            if j == o or labels[j] < 0 or u.camera != t.camera:
                continue
            m = motion_compat(u, t, st.max_gap_sec, st.max_dist_ratio)
            if m <= 0.25:
                continue
            conflict = any(
                tracklets[k].camera == t.camera and
                min(tracklets[k].end, t.end) - max(tracklets[k].start, t.start) + 1 > max_overlap
                for k in np.where(labels == labels[j])[0] if k != o)
            if conflict:
                continue
            app = float(t.descriptor @ u.descriptor) if (t.has_embedding and u.has_embedding) else None
            if app is not None and app < acfg.orphan_min_sim:
                continue
            cands.append((m + (app if app is not None else 0.0), j))
        chosen = -1
        if cands:
            cands.sort(reverse=True)
            best = cands[0]
            rivals = [c for c in cands[1:] if labels[c[1]] != labels[best[1]]]
            if not rivals or rivals[0][0] < 0.9 * best[0]:
                chosen = best[1]
        if chosen >= 0:
            labels[o] = labels[chosen]
        else:
            labels[o] = next_label
            next_label += 1
    return labels


def associate(cfg, tracklets: list[Tracklet]) -> tuple[np.ndarray, dict]:
    """Return (global_id per tracklet [1-based], info dict with the similarity matrices)."""
    a = cfg.association
    n = len(tracklets)
    if n == 0:
        return np.zeros(0, dtype=int), {"S": np.zeros((0, 0))}
    if a.center_embeddings:
        apply_camera_centering(tracklets)

    S = pairwise_similarity(tracklets, a.mean_weight)
    B = spatiotemporal_bonus(tracklets, a)
    off = threshold_offsets(tracklets, a)
    S_adj = np.where(S > NEG / 2, S + B + off, NEG)
    forbid = forbid_matrix(tracklets, a.max_overlap_frames)

    emb_idx = np.array([i for i, t in enumerate(tracklets)
                        if t.has_embedding and len(t.embs) >= cfg.tracklets.min_embeddings], dtype=int)
    emb_set = set(emb_idx.tolist())
    orphans = [i for i in range(n) if i not in emb_set]
    labels = -np.ones(n, dtype=int)

    if len(emb_idx):
        sub = S_adj[np.ix_(emb_idx, emb_idx)]
        fsub = forbid[np.ix_(emb_idx, emb_idx)]
        thr = a.cross_cam_threshold
        if a.method == "agglomerative":
            lab = constrained_average_linkage(sub, fsub, thr, floor=thr - a.pair_floor_margin)
        elif a.method == "hungarian":
            cams = np.array([tracklets[i].cam_idx for i in emb_idx])
            lab = sequential_hungarian(sub, fsub, cams, thr)
        else:
            raise ValueError(f"unknown association.method: {a.method}")
        labels[emb_idx] = lab

    if orphans:
        if a.attach_orphans:
            labels = _attach_orphans(labels, tracklets, orphans, a, a.max_overlap_frames)
        else:
            nxt = int(labels.max()) + 1 if labels.max() >= 0 else 0
            for o in orphans:
                labels[o] = nxt
                nxt += 1

    # renumber 1..K ordered by first appearance (camera order, start frame)
    uniq = sorted(set(labels.tolist()),
                  key=lambda L: min((tracklets[i].cam_idx, tracklets[i].start) for i in np.where(labels == L)[0]))
    remap = {L: k + 1 for k, L in enumerate(uniq)}
    gids = np.array([remap[L] for L in labels], dtype=int)
    return gids, {"S": S, "S_adj": S_adj, "forbid": forbid, "orphans": orphans}
