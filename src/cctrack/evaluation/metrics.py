"""Evaluation metrics (self-contained: numpy + scipy only).

Detection  : precision / recall / F1 @ IoU 0.5, AP@0.5
Tracking   : CLEAR-MOT (MOTA, MOTP, FP, FN, ID switches), per camera
Identity   : IDF1 / IDP / IDR pooled over ALL cameras (cross-camera IDF1),
             identity accuracy, ID switches, false matches, missed matches, purity, completeness,
             Re-ID retrieval (Rank-1, mAP)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .gt_io import CamBoxes

IOU_THR = 0.5


# ----------------------------------------------------------------------------------------- basics
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def group_by_frame(frames: np.ndarray) -> dict[int, np.ndarray]:
    if len(frames) == 0:
        return {}
    order = np.argsort(frames, kind="stable")
    f = frames[order]
    uniq, start = np.unique(f, return_index=True)
    ends = list(start[1:]) + [len(f)]
    return {int(u): order[s:e] for u, s, e in zip(uniq, start, ends)}


def hungarian_iou(iou: np.ndarray, thr: float = IOU_THR) -> list[tuple[int, int]]:
    if iou.size == 0:
        return []
    cost = np.where(iou >= thr, 1.0 - iou, 1e6)
    r, c = linear_sum_assignment(cost)
    return [(int(a), int(b)) for a, b in zip(r, c) if iou[a, b] >= thr]


def eval_frames(gt: CamBoxes, sparse: bool) -> list[int]:
    if len(gt) == 0:
        return []
    if sparse:
        return sorted(set(gt.frames.tolist()))
    return list(range(int(gt.frames.min()), int(gt.frames.max()) + 1))


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


# ----------------------------------------------------------------------------------------- GT matching
def obs_to_gt(pred_frames: np.ndarray, pred_boxes: np.ndarray, gt: CamBoxes, thr: float = IOU_THR) -> np.ndarray:
    """GT identity matched to every predicted box (per-frame Hungarian, IoU>=thr); -1 = unmatched."""
    out = -np.ones(len(pred_frames), dtype=int)
    gg, pg = group_by_frame(gt.frames), group_by_frame(pred_frames)
    for f, pi in pg.items():
        gi = gg.get(f)
        if gi is None:
            continue
        for a, b in hungarian_iou(iou_matrix(gt.boxes[gi], pred_boxes[pi]), thr):
            out[pi[b]] = gt.ids[gi[a]]
    return out


# ----------------------------------------------------------------------------------------- detection
def detection_metrics(pred_frames, pred_boxes, pred_conf, gt: CamBoxes, sparse: bool = False,
                      thr: float = IOU_THR) -> dict:
    frames = eval_frames(gt, sparse)
    fs = set(frames)
    gg, pg = group_by_frame(gt.frames), group_by_frame(pred_frames)
    tp = fp = fn = 0
    flags, confs = [], []
    for f in frames:
        gi, pi = gg.get(f, np.array([], int)), pg.get(f, np.array([], int))
        m = hungarian_iou(iou_matrix(gt.boxes[gi], pred_boxes[pi]), thr) if len(gi) and len(pi) else []
        matched_p = {b for _, b in m}
        tp += len(m)
        fp += len(pi) - len(m)
        fn += len(gi) - len(m)
        for k, p in enumerate(pi):
            flags.append(1 if k in matched_p else 0)
            confs.append(pred_conf[p])
    n_gt = tp + fn
    ap = 0.0
    if flags and n_gt:
        order = np.argsort(-np.array(confs), kind="stable")
        tpc = np.cumsum(np.array(flags)[order])
        fpc = np.cumsum(1 - np.array(flags)[order])
        rec = tpc / n_gt
        prec = tpc / np.maximum(tpc + fpc, 1)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=_safe_div(2 * p * r, p + r), ap50=ap)


# ----------------------------------------------------------------------------------------- CLEAR-MOT
def clear_mot(pred_frames, pred_boxes, pred_ids, gt: CamBoxes, sparse: bool = False, thr: float = IOU_THR) -> dict:
    frames = eval_frames(gt, sparse)
    gg, pg = group_by_frame(gt.frames), group_by_frame(pred_frames)
    last: dict[int, int] = {}
    fp = fn = idsw = n_gt = 0
    iou_sum, n_match = 0.0, 0
    for f in frames:
        gi, pi = gg.get(f, np.array([], int)), pg.get(f, np.array([], int))
        n_gt += len(gi)
        if len(gi) == 0 or len(pi) == 0:
            fp += len(pi)
            fn += len(gi)
            continue
        iou = iou_matrix(gt.boxes[gi], pred_boxes[pi])
        pairs, ug, up = [], set(), set()
        for a, g in enumerate(gi):                                   # 1) keep previous correspondences
            lp = last.get(int(gt.ids[g]))
            if lp is None:
                continue
            for b, p in enumerate(pi):
                if b not in up and int(pred_ids[p]) == lp and iou[a, b] >= thr:
                    pairs.append((a, b))
                    ug.add(a)
                    up.add(b)
                    break
        ra = [a for a in range(len(gi)) if a not in ug]
        rb = [b for b in range(len(pi)) if b not in up]
        if ra and rb:                                                # 2) Hungarian on the rest
            for a, b in hungarian_iou(iou[np.ix_(ra, rb)], thr):
                pairs.append((ra[a], rb[b]))
        for a, b in pairs:
            gid, pid = int(gt.ids[gi[a]]), int(pred_ids[pi[b]])
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = pid
            iou_sum += iou[a, b]
            n_match += 1
        fp += len(pi) - len(pairs)
        fn += len(gi) - len(pairs)
    return dict(gt=n_gt, fp=fp, fn=fn, idsw=idsw, mota=1.0 - _safe_div(fp + fn + idsw, n_gt),
                motp=_safe_div(iou_sum, n_match), matches=n_match)


def merge_counts(parts: list[dict]) -> dict:
    g = sum(p["gt"] for p in parts)
    fp, fn, idsw = (sum(p[k] for p in parts) for k in ("fp", "fn", "idsw"))
    nm = sum(p["matches"] for p in parts)
    return dict(gt=g, fp=fp, fn=fn, idsw=idsw, mota=1.0 - _safe_div(fp + fn + idsw, g),
                motp=_safe_div(sum(p["motp"] * p["matches"] for p in parts), nm), matches=nm)


# ----------------------------------------------------------------------------------------- IDF1 (pooled)
def idf1_pooled(per_cam: list[tuple[np.ndarray, np.ndarray, np.ndarray, CamBoxes]], sparse: bool = False,
                thr: float = IOU_THR) -> dict:
    """per_cam: list of (pred_frames, pred_boxes, pred_ids, gt). Identities are pooled over all cameras,
    so a prediction only scores if the SAME predicted id is used for the same person everywhere."""
    pair_counts: dict[tuple[int, int], int] = {}
    n_gt = n_pred = 0
    for pf, pb, pid, gt in per_cam:
        frames = eval_frames(gt, sparse)
        gg, pg = group_by_frame(gt.frames), group_by_frame(pf)
        for f in frames:
            gi, pi = gg.get(f, np.array([], int)), pg.get(f, np.array([], int))
            n_gt += len(gi)
            n_pred += len(pi)
            if len(gi) and len(pi):
                iou = iou_matrix(gt.boxes[gi], pb[pi])
                for a, b in zip(*np.where(iou >= thr)):
                    key = (int(gt.ids[gi[a]]), int(pid[pi[b]]))
                    pair_counts[key] = pair_counts.get(key, 0) + 1
    if not pair_counts:
        return dict(idf1=0.0, idp=0.0, idr=0.0, idtp=0, idfp=n_pred, idfn=n_gt)
    gids = sorted({k[0] for k in pair_counts})
    pids = sorted({k[1] for k in pair_counts})
    gi_map, pi_map = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
    M = np.zeros((len(gids), len(pids)))
    for (g, p), c in pair_counts.items():
        M[gi_map[g], pi_map[p]] = c
    r, c = linear_sum_assignment(-M)
    idtp = int(M[r, c].sum())
    return dict(idf1=_safe_div(2 * idtp, n_gt + n_pred), idp=_safe_div(idtp, n_pred), idr=_safe_div(idtp, n_gt),
                idtp=idtp, idfp=n_pred - idtp, idfn=n_gt - idtp)


def hota_pooled(per_cam: list[tuple[np.ndarray, np.ndarray, np.ndarray, CamBoxes]],
                sparse: bool = False) -> dict:
    """Pooled HOTA (Higher Order Tracking Accuracy, Luiten et al.) across all cameras.

    Computes DetA, AssA, LocA, and HOTA = sqrt(DetA * AssA) averaged over IoU alphas 0.05..0.95.
    """
    alphas = np.round(np.arange(0.05, 1.0, 0.05), 2)
    gt_ids_all, pred_ids_all = set(), set()
    frame_data = []
    for pf, pb, pid, gt in per_cam:
        frames = eval_frames(gt, sparse)
        gg, pg = group_by_frame(gt.frames), group_by_frame(pf)
        for f in frames:
            gi = gg.get(f, np.array([], int))
            pi = pg.get(f, np.array([], int))
            gids_f = gt.ids[gi].astype(int) if len(gi) else np.zeros(0, int)
            pids_f = pid[pi].astype(int) if len(pi) else np.zeros(0, int)
            gt_ids_all.update(gids_f.tolist())
            pred_ids_all.update(pids_f.tolist())
            iou = iou_matrix(gt.boxes[gi], pb[pi]) if (len(gi) and len(pi)) else np.zeros((len(gi), len(pi)))
            frame_data.append((gids_f, pids_f, iou))

    if not frame_data or not gt_ids_all:
        return dict(hota=0.0, deta=0.0, assa=0.0, loca=0.0)

    g_list = sorted(gt_ids_all)
    p_list = sorted(pred_ids_all)
    g_map = {g: i for i, g in enumerate(g_list)}
    p_map = {p: i for i, p in enumerate(p_list)}
    ng, np_ = len(g_list), len(p_list)

    gt_cnt = np.zeros(ng, dtype=np.float64)
    pred_cnt = np.zeros(np_, dtype=np.float64)
    mapped_frames = []
    for gids_f, pids_f, iou in frame_data:
        gi_idx = np.array([g_map[int(g)] for g in gids_f], dtype=int) if len(gids_f) else np.zeros(0, int)
        pi_idx = np.array([p_map[int(p)] for p in pids_f], dtype=int) if len(pids_f) else np.zeros(0, int)
        if len(gi_idx):
            np.add.at(gt_cnt, gi_idx, 1)
        if len(pi_idx):
            np.add.at(pred_cnt, pi_idx, 1)
        mapped_frames.append((gi_idx, pi_idx, iou))

    tot_gt = int(gt_cnt.sum())
    tot_pred = int(pred_cnt.sum())
    if tot_gt == 0:
        return dict(hota=0.0, deta=0.0, assa=0.0, loca=0.0)

    det_as, ass_as, loc_as, hotas = [], [], [], []
    for alpha in alphas:
        potential = np.zeros((ng, np_), dtype=np.float64)
        for gi_idx, pi_idx, iou in mapped_frames:
            if len(gi_idx) and len(pi_idx):
                aa, bb = np.where(iou >= alpha)
                if len(aa):
                    np.add.at(potential, (gi_idx[aa], pi_idx[bb]), 1)
        denom = gt_cnt[:, None] + pred_cnt[None, :] - potential
        align = np.where(denom > 0, potential / np.maximum(denom, 1.0), 0.0)

        tpa = np.zeros((ng, np_), dtype=np.float64)
        tp = 0
        iou_sum = 0.0
        for gi_idx, pi_idx, iou in mapped_frames:
            if not len(gi_idx) or not len(pi_idx):
                continue
            valid = iou >= alpha
            if not valid.any():
                continue
            score = np.where(
                valid,
                1.0 + 1e-3 * align[gi_idx[:, None], pi_idx[None, :]] + 1e-6 * iou,
                -1e6,
            )
            r, c = linear_sum_assignment(-score)
            for a, b in zip(r, c):
                if valid[a, b]:
                    tpa[gi_idx[a], pi_idx[b]] += 1
                    tp += 1
                    iou_sum += float(iou[a, b])

        fn = tot_gt - tp
        fp = tot_pred - tp
        deta = _safe_div(tp, tp + fn + fp)
        loca = _safe_div(iou_sum, tp)
        if tp > 0:
            aden = gt_cnt[:, None] + pred_cnt[None, :] - tpa
            pair_assa = np.where((tpa > 0) & (aden > 0), (tpa * tpa) / np.maximum(aden, 1.0), 0.0)
            assa = float(pair_assa.sum() / tp)
        else:
            assa = 0.0
        det_as.append(deta)
        ass_as.append(assa)
        if tp > 0:
            loc_as.append(loca)
        hotas.append(float(np.sqrt(max(deta * assa, 0.0))))

    return dict(
        hota=float(np.mean(hotas)),
        deta=float(np.mean(det_as)),
        assa=float(np.mean(ass_as)),
        loca=float(np.mean(loc_as)) if loc_as else 0.0,
    )


# ----------------------------------------------------------------------------------------- identity (label based)
def identity_accuracy(obs_gt: np.ndarray, pred_ids: np.ndarray) -> dict:
    """Detection-agnostic identity score from labelled observations (obs_gt >= 0 only).

    One-to-one mapping GT identity <-> predicted id maximising agreement (Hungarian);
    accuracy = fraction of observations whose predicted id equals the id mapped to its true identity.
    (= IDF1 when detections are taken as given.)
    """
    m = obs_gt >= 0
    n = int(m.sum())
    if n == 0:
        return dict(accuracy=0.0, n_obs=0, n_gt_ids=0, n_pred_ids=0)
    g, p = obs_gt[m], pred_ids[m]
    gu, gi = np.unique(g, return_inverse=True)
    pu, pi = np.unique(p, return_inverse=True)
    M = np.zeros((len(gu), len(pu)))
    np.add.at(M, (gi, pi), 1)
    r, c = linear_sum_assignment(-M)
    return dict(accuracy=float(M[r, c].sum() / n), n_obs=n, n_gt_ids=len(gu), n_pred_ids=len(pu))


def id_switches_from_labels(cam_ids: np.ndarray, frames: np.ndarray, obs_gt: np.ndarray, pred_ids: np.ndarray) -> int:
    """Count predicted-id changes along each (camera, true identity) sequence ordered by time."""
    m = obs_gt >= 0
    if not m.any():
        return 0
    c, f, g, p = cam_ids[m], frames[m], obs_gt[m], pred_ids[m]
    order = np.lexsort((f, g, c))
    c, g, p = c[order], g[order], p[order]
    same_seq = (c[1:] == c[:-1]) & (g[1:] == g[:-1])
    return int(np.sum(same_seq & (p[1:] != p[:-1])))


# ----------------------------------------------------------------------------------------- tracklet level
def tracklet_labels(tracklet_ids: np.ndarray, obs_gt: np.ndarray, min_purity: float = 0.0) -> dict[int, tuple[int, float, int]]:
    """{tracklet_id: (majority_true_id, purity, n_labelled_obs)} using labelled obs only."""
    out = {}
    for t in np.unique(tracklet_ids):
        g = obs_gt[(tracklet_ids == t) & (obs_gt >= 0)]
        if len(g) == 0:
            continue
        vals, cnt = np.unique(g, return_counts=True)
        k = int(np.argmax(cnt))
        out[int(t)] = (int(vals[k]), float(cnt[k] / len(g)), int(len(g)))
    return out


def pairwise_metrics(true: np.ndarray, pred: np.ndarray, cams: np.ndarray, weights: np.ndarray | None = None,
                     cross_camera_only: bool = False) -> dict:
    """Pairs of tracklets. false match = predicted same identity but truly different people;
    missed match = truly the same person but predicted different identities."""
    n = len(true)
    if n < 2:
        return dict(tp=0, false_matches=0, missed_matches=0, precision=0.0, recall=0.0, f1=0.0, pairs=0)
    iu = np.triu_indices(n, 1)
    st = (true[:, None] == true[None, :])[iu]
    sp = (pred[:, None] == pred[None, :])[iu]
    valid = np.ones(len(st), bool)
    if cross_camera_only:
        valid &= (cams[:, None] != cams[None, :])[iu]
    w = np.ones(len(st)) if weights is None else np.minimum(weights[:, None], weights[None, :])[iu].astype(float)
    tp = float(w[valid & st & sp].sum())
    fm = float(w[valid & ~st & sp].sum())
    mm = float(w[valid & st & ~sp].sum())
    p, r = _safe_div(tp, tp + fm), _safe_div(tp, tp + mm)
    return dict(tp=tp, false_matches=fm, missed_matches=mm, precision=p, recall=r,
                f1=_safe_div(2 * p * r, p + r), pairs=int(valid.sum()))


def purity_completeness(true: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> dict:
    def _score(a, b):
        tot = weights.sum()
        s = 0.0
        for x in np.unique(a):
            m = a == x
            vals = np.unique(b[m])
            s += max(weights[m & (b == v)].sum() for v in vals)
        return _safe_div(s, tot)
    return dict(purity=_score(pred, true), completeness=_score(true, pred))


def retrieval_metrics(desc: np.ndarray, true: np.ndarray, cams: np.ndarray) -> dict:
    """Cross-camera Re-ID retrieval over tracklet descriptors. Query = tracklet, gallery = other cameras."""
    n = len(true)
    aps, r1, r5, nq = [], 0, 0, 0
    S = desc @ desc.T
    for q in range(n):
        gal = np.where(cams != cams[q])[0]
        pos = true[gal] == true[q]
        if not pos.any():
            continue
        order = np.argsort(-S[q, gal], kind="stable")
        hit = pos[order]
        nq += 1
        r1 += int(hit[0])
        r5 += int(hit[:5].any())
        cum = np.cumsum(hit)
        aps.append(float(np.sum((cum / (np.arange(len(hit)) + 1)) * hit) / hit.sum()))
    return dict(queries=nq, rank1=_safe_div(r1, nq), rank5=_safe_div(r5, nq), mAP=float(np.mean(aps)) if aps else 0.0)
