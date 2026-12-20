"""Stage 3: global identity assignment across cameras.

Why constrained agglomerative clustering (and not frame-by-frame gallery matching)?
  * the videos are offline, so we can use *all* evidence of a tracklet at once;
  * one decision per tracklet-pair instead of one per frame => far fewer chances to be wrong;
  * hard constraints are enforced: one person cannot be two overlapping tracklets in the same camera;
  * average linkage + a pair floor stops "chaining" (A~B, B~C, but A!~C) which creates false matches;
  * the same step repairs within-camera fragmentation and tracker ID switches.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

from .reid import l2norm
from .tracklets import Tracklet

log = logging.getLogger("cctrack.association")
NEG = -1e9


# ---------------------------------------------------------------------------------------------
def apply_camera_centering(tracklets: list[Tracklet]) -> None:
    """In-place per-camera centering (kept for backwards compatibility)."""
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


def _centered_views(tracklets: list[Tracklet], acfg) -> list[Tracklet]:
    """Return lightweight copies with non-destructive global/camera centering applied."""
    views = [copy.copy(t) for t in tracklets]
    legacy = bool(getattr(acfg, "center_embeddings", False))
    mode = "camera" if legacy else str(getattr(acfg, "center_mode", "global")).lower()
    if mode == "none":
        return views
    min_n = int(getattr(acfg, "min_center_tracklets", 8))

    def _center_group(ts: list[Tracklet], req: int) -> None:
        if len(ts) < req:
            return
        mu = np.mean([t.descriptor for t in ts], axis=0)
        for t in ts:
            t.descriptor = l2norm(t.descriptor - mu).astype(np.float32)
            t.protos = l2norm(t.protos - mu, axis=1).astype(np.float32)

    if mode == "camera":
        by_cam: dict[str, list[Tracklet]] = {}
        for t in views:
            if t.has_embedding:
                by_cam.setdefault(t.camera, []).append(t)
        req = 3 if legacy else max(3, min_n)
        for ts in by_cam.values():
            _center_group(ts, req)
    else:
        emb_ts = [t for t in views if t.has_embedding]
        _center_group(emb_ts, min_n)
    return views


def _color_veto_matrix(tracklets: list[Tracklet], veto_thr: float) -> np.ndarray:
    """Reject cross-camera pairs where BOTH torso and legs HSV similarities are below veto_thr."""
    n = len(tracklets)
    V = np.zeros((n, n), dtype=bool)
    if veto_thr <= 0.0 or n < 2:
        return V
    has_c = [i for i, t in enumerate(tracklets)
             if t.color_torso is not None and t.color_legs is not None]
    if len(has_c) < 2:
        return V
    T = np.stack([tracklets[i].color_torso for i in has_c]).astype(np.float64)
    L = np.stack([tracklets[i].color_legs for i in has_c]).astype(np.float64)
    sim_t = T @ T.T
    sim_l = L @ L.T
    cams = np.array([tracklets[i].cam_idx for i in has_c])
    cross = cams[:, None] != cams[None, :]
    sub_v = cross & (sim_t < veto_thr) & (sim_l < veto_thr)
    V[np.ix_(has_c, has_c)] = sub_v
    return V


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
                                floor: float = -np.inf, ambiguity_margin: float = 0.0,
                                confirmed_threshold: float = np.inf,
                                ambiguous_out: list[tuple[int, int, float]] | None = None,
                                weights: np.ndarray | None = None) -> np.ndarray:
    """Greedy agglomerative clustering, evidence-weighted average linkage, with cannot-link rules.

    Merges the most similar pair of clusters while: avg similarity >= threshold, no cannot-link
    between any members, and the *worst* member pair is still >= floor.
    If ambiguity_margin > 0 and avg[i,j] < confirmed_threshold, a borderline merge with a
    valid (>=threshold), mutually-exclusive, nearly tied rival is deferred instead of forced.
    """
    n = len(sim)
    avg = sim.astype(np.float64).copy()
    mn = avg.copy()
    forb = forbid.copy()
    np.fill_diagonal(forb, True)
    size = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-3).copy()
    labels = np.arange(n)
    alive = np.ones(n, dtype=bool)
    while True:
        cand = np.where(forb | (mn < floor), -np.inf, avg)
        flat = int(np.argmax(cand))
        i, j = divmod(flat, n)
        best = float(cand[i, j])
        if not np.isfinite(best) or best < threshold:
            break
        if ambiguity_margin > 0.0 and best < confirmed_threshold:
            ambig_i = [
                k for k in range(n)
                if k != i and k != j and alive[k] and float(cand[i, k]) >= threshold
                and (forb[j, k] or mn[j, k] < floor)
                and (best - float(cand[i, k]) < ambiguity_margin)
            ]
            ambig_j = [
                k for k in range(n)
                if k != i and k != j and alive[k] and float(cand[j, k]) >= threshold
                and (forb[i, k] or mn[i, k] < floor)
                and (best - float(cand[j, k]) < ambiguity_margin)
            ]
            if ambig_i or ambig_j:
                forb[i, j] = forb[j, i] = True
                for k in ambig_i:
                    forb[i, k] = forb[k, i] = True
                for k in ambig_j:
                    forb[j, k] = forb[k, j] = True
                if ambiguous_out is not None:
                    ambiguous_out.append((i, j, best))
                continue
        ni, nj = size[i], size[j]
        new = (ni * avg[i] + nj * avg[j]) / (ni + nj)
        avg[i, :], avg[:, i] = new, new
        m = np.minimum(mn[i], mn[j])
        mn[i, :], mn[:, i] = m, m
        f = forb[i] | forb[j]
        forb[i, :], forb[:, i] = f, f
        forb[i, i] = True
        forb[j, :], forb[:, j] = True, True
        alive[j] = False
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
                    max_overlap: int, views: list[Tracklet] | None = None) -> np.ndarray:
    """Attach tracklets that have (almost) no appearance evidence to a same-camera identity.

    Motion continuity alone is NOT enough in a crowd, so:
      * an orphan that has at least one embedding must also look similar (>= orphan_min_sim);
      * if the best candidate is not clearly better than a candidate of a *different* identity,
        the orphan is left alone (a new identity is safer than a wrong merge).
    """
    src = views if views is not None else tracklets
    st = acfg.spatiotemporal
    next_label = int(labels.max()) + 1 if len(labels) and labels.max() >= 0 else 0
    for o in orphans:
        t = src[o]
        cands = []
        for j, u in enumerate(src):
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


def _short_cross_forbid(tracklets: list[Tracklet], S: np.ndarray,
                        min_frames: int, min_embs: int, conf_thr: float) -> np.ndarray:
    """Block weak borderline cross-camera merges when either tracklet has insufficient evidence."""
    n = len(tracklets)
    F = np.zeros((n, n), dtype=bool)
    if n < 2 or (min_frames <= 0 and min_embs <= 0):
        return F
    cams = np.array([t.cam_idx for t in tracklets])
    weak = np.array([t.n < min_frames or len(t.embs) < min_embs for t in tracklets], dtype=bool)
    cross = cams[:, None] != cams[None, :]
    either_weak = weak[:, None] | weak[None, :]
    return cross & either_weak & (S < conf_thr)


def _assign_confidences(tracklets: list[Tracklet], gids: np.ndarray, S: np.ndarray,
                        forbid: np.ndarray, color_veto: np.ndarray, short_forbid: np.ndarray,
                        emb_set: set[int], ambig_nodes: set[int], thr: float,
                        conf_thr: float, ambig_margin: float) -> tuple[dict[str, int], list[dict]]:
    """Classify each tracklet confidence tier and summarize borderline/rejected cross-camera pairs."""
    by_gid: dict[int, list[int]] = {}
    for i, g in enumerate(gids):
        by_gid.setdefault(int(g), []).append(i)

    uncertain_pairs: list[dict] = []
    tiers = {"confirmed": 0, "probable": 0, "uncertain": 0, "rejected": 0, "single": 0, "orphan": 0}
    n = len(tracklets)

    for i, t in enumerate(tracklets):
        mems = by_gid[int(gids[i])]
        if i not in emb_set:
            t.confidence = "probable" if len(mems) > 1 else "orphan"
            tiers[t.confidence] += 1
            continue

        cross_mems = [j for j in mems if tracklets[j].cam_idx != t.cam_idx]
        if cross_mems:
            best_cross = max(float(S[i, j]) for j in cross_mems)
            t.confidence = "confirmed" if best_cross >= conf_thr else "probable"
        else:
            other_cands = [j for j in range(n)
                           if j in emb_set and gids[j] != gids[i] and tracklets[j].cam_idx != t.cam_idx]
            near_valid = [j for j in other_cands
                          if not color_veto[i, j] and not short_forbid[i, j]
                          and float(S[i, j]) >= thr - max(ambig_margin, 0.03)]
            blocked_short = [j for j in other_cands if short_forbid[i, j] and float(S[i, j]) >= thr]
            blocked_veto = [j for j in other_cands if color_veto[i, j] and float(S[i, j]) >= thr]

            if i in ambig_nodes or blocked_short or near_valid:
                t.confidence = "uncertain"
                if blocked_short:
                    best_j = max(blocked_short, key=lambda j: float(S[i, j]))
                    if i < best_j:
                        uncertain_pairs.append({
                            "tid_a": tracklets[i].tid, "tid_b": tracklets[best_j].tid,
                            "score": round(float(S[i, best_j]), 4), "reason": "low_evidence_short",
                        })
                elif near_valid and i in ambig_nodes:
                    best_j = max(near_valid, key=lambda j: float(S[i, j]))
                    if i < best_j:
                        uncertain_pairs.append({
                            "tid_a": tracklets[i].tid, "tid_b": tracklets[best_j].tid,
                            "score": round(float(S[i, best_j]), 4), "reason": "ambiguous_rival",
                        })
            elif blocked_veto:
                t.confidence = "rejected"
                best_j = max(blocked_veto, key=lambda j: float(S[i, j]))
                if i < best_j:
                    uncertain_pairs.append({
                        "tid_a": tracklets[i].tid, "tid_b": tracklets[best_j].tid,
                        "score": round(float(S[i, best_j]), 4), "reason": "color_veto",
                    })
            elif len(mems) > 1:
                t.confidence = "probable"
            else:
                t.confidence = "single"
        tiers[t.confidence] += 1

    return tiers, uncertain_pairs


def associate(cfg, tracklets: list[Tracklet]) -> tuple[np.ndarray, dict]:
    """Return (global_id per tracklet [1-based], info dict with the similarity matrices)."""
    a = cfg.association
    n = len(tracklets)
    if n == 0:
        return np.zeros(0, dtype=int), {"S": np.zeros((0, 0)), "tiers": {}, "uncertain_pairs": []}

    views = _centered_views(tracklets, a)
    S = pairwise_similarity(views, a.mean_weight)
    B = spatiotemporal_bonus(tracklets, a)
    off = threshold_offsets(tracklets, a)
    S_adj = np.where(S > NEG / 2, S + B + off, NEG)

    thr = float(a.cross_cam_threshold)
    conf_thr = max(float(getattr(a, "confirmed_threshold", 0.46)), thr)
    ambig_margin = float(getattr(a, "ambiguity_margin", 0.03))
    veto_thr = float(getattr(a, "color_veto_threshold", 0.45))
    min_cross_frames = int(getattr(a, "min_cross_frames", 15))
    min_cross_embs = int(getattr(a, "min_cross_embeddings", 3))

    forbid = forbid_matrix(tracklets, a.max_overlap_frames)
    color_veto = _color_veto_matrix(tracklets, veto_thr)
    short_forbid = _short_cross_forbid(tracklets, S, min_cross_frames, min_cross_embs, conf_thr)
    forbid_all = forbid | color_veto | short_forbid

    emb_idx = np.array([i for i, t in enumerate(tracklets)
                        if t.has_embedding and len(t.embs) >= cfg.tracklets.min_embeddings], dtype=int)
    emb_set = set(emb_idx.tolist())
    orphans = [i for i in range(n) if i not in emb_set]
    labels = -np.ones(n, dtype=int)
    ambiguous_raw: list[tuple[int, int, float]] = []

    if len(emb_idx):
        sub = S_adj[np.ix_(emb_idx, emb_idx)]
        fsub = forbid_all[np.ix_(emb_idx, emb_idx)]
        if a.method == "agglomerative":
            wts = np.array([np.sqrt(max(len(tracklets[i].embs), 1)) for i in emb_idx], dtype=np.float64)
            lab = constrained_average_linkage(
                sub, fsub, thr,
                floor=thr - a.pair_floor_margin,
                ambiguity_margin=ambig_margin,
                confirmed_threshold=conf_thr,
                ambiguous_out=ambiguous_raw,
                weights=wts,
            )
        elif a.method == "hungarian":
            cams = np.array([tracklets[i].cam_idx for i in emb_idx])
            lab = sequential_hungarian(sub, fsub, cams, thr)
        else:
            raise ValueError(f"unknown association.method: {a.method}")
        labels[emb_idx] = lab

    if orphans:
        if a.attach_orphans:
            labels = _attach_orphans(labels, tracklets, orphans, a, a.max_overlap_frames, views=views)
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

    ambig_nodes: set[int] = set()
    for si, sj, _ in ambiguous_raw:
        ambig_nodes.add(int(emb_idx[si]))
        ambig_nodes.add(int(emb_idx[sj]))

    tiers, uncertain_pairs = _assign_confidences(
        tracklets, gids, S, forbid, color_veto, short_forbid,
        emb_set, ambig_nodes, thr, conf_thr, ambig_margin,
    )
    return gids, {
        "S": S, "S_adj": S_adj, "forbid": forbid, "forbid_all": forbid_all,
        "orphans": orphans, "tiers": tiers, "uncertain_pairs": uncertain_pairs,
    }
