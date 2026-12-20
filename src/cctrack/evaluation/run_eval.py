"""Evaluate a finished pipeline run against ground truth."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from . import metrics as M
from .gt_io import (CamBoxes, labels_to_obs_gt, load_gt_dir, read_pred_table, read_track_labels)


def _r(d: dict, nd: int = 4) -> dict:
    return {k: (round(v, nd) if isinstance(v, float) else v) for k, v in d.items()}


def collect_obs(run_dir: Path, gt_dir: Path | None, labels_csv: Path | None, frame_base: int = 1,
                iou_thr: float = 0.5):
    """Load a run's predictions and attach the ground-truth identity to every detection.

    Returns (table, gt, per_cam, A) where A holds concatenated arrays:
    cam, frame, gt (true id; <0 = unlabeled/false detection), gid, raw (per-camera tracker id), tid.
    """
    run_dir = Path(run_dir)
    table = read_pred_table(run_dir / "tracks.csv")
    cams = list(table.keys())
    gt: dict[str, CamBoxes] = {}
    labels = None
    if gt_dir and Path(gt_dir).exists():
        gt = load_gt_dir(Path(gt_dir), cams, frame_base)
    if not gt and labels_csv:
        labels = read_track_labels(Path(labels_csv))
    if not gt and labels is None:
        raise FileNotFoundError("No ground truth found: give gt_dir with <camera>.txt files or a labels csv.")

    A = {k: [] for k in ("cam", "frame", "gt", "gid", "raw", "tid")}
    per_cam = {}
    for ci, cam in enumerate(cams):
        t = table[cam]
        if gt:
            if cam not in gt:
                continue
            og = M.obs_to_gt(t["frame"], t["boxes"], gt[cam], iou_thr)
        else:
            og = labels_to_obs_gt(cam, t["frame"], t["local_id"], labels)
        per_cam[cam] = (ci, t, og)
        A["cam"].append(np.full(len(og), ci))
        A["frame"].append(t["frame"])
        A["gt"].append(og)
        A["gid"].append(t["global_id"])
        A["raw"].append(ci * 1_000_000 + t["local_id"])
        A["tid"].append(t["tracklet_id"])
    A = {k: np.concatenate(v) if v else np.zeros(0, int) for k, v in A.items()}
    return table, gt, per_cam, A


def evaluate_run(run_dir: Path, gt_dir: Path | None = None, labels_csv: Path | None = None,
                 frame_base: int = 1, sparse: bool = False, iou_thr: float = 0.5) -> dict:
    run_dir = Path(run_dir)
    table, gt, per_cam, A = collect_obs(run_dir, gt_dir, labels_csv, frame_base, iou_thr)
    cams = list(table.keys())

    out: dict = {"ground_truth": "frame_level" if gt else "track_labels", "cameras": list(per_cam)}

    # ---- identity (works for both GT types) ---------------------------------------------------
    ident = {}
    for name, ids in (("final", A["gid"]), ("raw_tracker", A["raw"])):
        d = M.identity_accuracy(A["gt"], ids)
        d["id_switches"] = M.id_switches_from_labels(A["cam"], A["frame"], A["gt"], ids)
        ident[name] = _r(d)
    out["identity"] = ident

    # ---- frame-level GT only: detection, tracking, pooled IDF1 ---------------------------------
    if gt:
        det, trk_final, trk_raw = {}, {}, {}
        for cam, (ci, t, og) in per_cam.items():
            det[cam] = _r(M.detection_metrics(t["frame"], t["boxes"], t["conf"], gt[cam], sparse, iou_thr))
            trk_final[cam] = M.clear_mot(t["frame"], t["boxes"], t["global_id"], gt[cam], sparse, iou_thr)
            trk_raw[cam] = M.clear_mot(t["frame"], t["boxes"], t["local_id"], gt[cam], sparse, iou_thr)
        tp, fp, fn = (sum(det[c][k] for c in det) for k in ("tp", "fp", "fn"))
        p, r = M._safe_div(tp, tp + fp), M._safe_div(tp, tp + fn)
        det["ALL"] = _r(dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=M._safe_div(2 * p * r, p + r),
                             ap50=float(np.mean([det[c]["ap50"] for c in det]))))
        out["detection"] = det
        out["tracking"] = {
            "final": {**{c: _r(v) for c, v in trk_final.items()}, "ALL": _r(M.merge_counts(list(trk_final.values())))},
            "raw_tracker": {**{c: _r(v) for c, v in trk_raw.items()}, "ALL": _r(M.merge_counts(list(trk_raw.values())))},
        }
        for name, key in (("final", "global_id"), ("raw_tracker", None)):
            lst = []
            for cam, (ci, t, og) in per_cam.items():
                ids = t["global_id"] if key else (ci * 1_000_000 + t["local_id"])
                lst.append((t["frame"], t["boxes"], ids, gt[cam]))
            out["identity"][name].update(_r(M.idf1_pooled(lst, sparse, iou_thr)))
            out["identity"][name].update(_r(M.hota_pooled(lst, sparse)))

    # ---- tracklet-level: false / missed matches, purity, retrieval ------------------------------
    tl = M.tracklet_labels(A["tid"], A["gt"])
    if tl:
        tids = np.array(sorted(tl))
        true = np.array([tl[t][0] for t in tids])
        wts = np.array([tl[t][2] for t in tids], float)
        pur = np.array([tl[t][1] for t in tids])
        gid_of, cam_of = {}, {}
        for tid, g, c in zip(A["tid"], A["gid"], A["cam"]):
            gid_of[int(tid)], cam_of[int(tid)] = int(g), int(c)
        pred = np.array([gid_of[t] for t in tids])
        tcams = np.array([cam_of[t] for t in tids])
        res = {
            "n_tracklets_labelled": int(len(tids)),
            "n_true_identities": int(len(np.unique(true))),
            "n_pred_identities": int(len(np.unique(pred))),
            "tracklet_purity_weighted": round(float((pur * wts).sum() / wts.sum()), 4),
            "tracklets_with_impurity": int((pur < 0.9).sum()),
            "pairs_all": _r(M.pairwise_metrics(true, pred, tcams)),
            "pairs_cross_camera": _r(M.pairwise_metrics(true, pred, tcams, cross_camera_only=True)),
            "pairs_cross_camera_weighted": _r(M.pairwise_metrics(true, pred, tcams, wts, cross_camera_only=True)),
            "cluster": _r(M.purity_completeness(true, pred, wts)),
        }
        out["tracklet_level"] = res
        pk = run_dir / "tracklets.pkl"
        if pk.exists():
            with open(pk, "rb") as f:
                tr = {t.tid: t for t in pickle.load(f)}
            keep = [i for i, t in enumerate(tids) if int(t) in tr and tr[int(t)].descriptor is not None]
            if len(keep) > 2:
                desc = np.stack([tr[int(tids[i])].descriptor for i in keep]).astype(np.float64)
                out["reid_retrieval"] = _r(M.retrieval_metrics(desc, true[keep], tcams[keep]))
    return out


def format_markdown(res: dict) -> str:
    L = ["# Evaluation", "", f"Ground truth type: **{res['ground_truth']}**  |  cameras: {', '.join(res['cameras'])}", ""]
    ident = res["identity"]
    if res["ground_truth"] == "track_labels":
        L += ["> **Note (track labels):** these metrics are only as good as the labels. A tracker track that contains "
              "two people must be labelled with one row per person (start_frame/end_frame), otherwise correct splits are "
              "counted as errors and 'ID switches' become meaningless. Detection and MOTA are not available without box GT.", ""]
    L += ["## Identity matching (headline)", "",
          "| system | identity accuracy | ID switches | IDF1 (pooled) | IDP | IDR | HOTA | DetA | AssA |", "|---|---|---|---|---|---|---|---|---|"]
    for k, label in (("final", "**ours (global IDs)**"), ("raw_tracker", "raw tracker (per-camera IDs)")):
        d = ident[k]
        L.append(
            f"| {label} | {d['accuracy']:.4f} | {d['id_switches']} | {d.get('idf1', '-')} | "
            f"{d.get('idp', '-')} | {d.get('idr', '-')} | {d.get('hota', '-')} | "
            f"{d.get('deta', '-')} | {d.get('assa', '-')} |"
        )
    L += ["", "_identity accuracy = share of labelled detections carrying the correct identity under the best 1-to-1 "
              "identity mapping (IDF1 with detections taken as given)._", ""]
    if "detection" in res:
        L += ["## Detection (IoU 0.5, on tracker output boxes)", "", "| camera | precision | recall | F1 | AP50 | TP | FP | FN |", "|---|---|---|---|---|---|---|---|"]
        for c, d in res["detection"].items():
            L.append(f"| {c} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | {d['ap50']:.3f} | {d['tp']} | {d['fp']} | {d['fn']} |")
        L += ["", "## Tracking (CLEAR-MOT, per camera)", "", "| system | camera | MOTA | MOTP | FP | FN | IDSW |", "|---|---|---|---|---|---|---|"]
        for k in ("raw_tracker", "final"):
            for c, d in res["tracking"][k].items():
                L.append(f"| {k} | {c} | {d['mota']:.3f} | {d['motp']:.3f} | {d['fp']} | {d['fn']} | {d['idsw']} |")
        L.append("")
    if "tracklet_level" in res:
        t = res["tracklet_level"]
        pc, pw = t["pairs_cross_camera"], t["pairs_cross_camera_weighted"]
        L += ["## Cross-camera tracklet matching", "",
              f"- labelled tracklets: {t['n_tracklets_labelled']}, true identities: {t['n_true_identities']}, predicted identities: {t['n_pred_identities']}",
              f"- tracklet purity (frame-weighted): {t['tracklet_purity_weighted']}  (tracklets with <90% purity: {t['tracklets_with_impurity']})",
              f"- cluster purity: {t['cluster']['purity']}  |  completeness: {t['cluster']['completeness']}",
              f"- cross-camera pairs: precision {pc['precision']}, recall {pc['recall']}, F1 {pc['f1']}",
              f"- **false matches: {int(pc['false_matches'])}**  |  **missed matches: {int(pc['missed_matches'])}**  (of {pc['pairs']} cross-camera pairs)",
              f"- frame-weighted cross-camera pair F1: {pw['f1']}", ""]
    if "reid_retrieval" in res:
        r = res["reid_retrieval"]
        L += ["## Re-ID embedding quality (retrieval across cameras)", "",
              f"Rank-1 **{r['rank1']}**, Rank-5 {r['rank5']}, mAP {r['mAP']}  ({r['queries']} queries)", ""]
    return "\n".join(L)


def save_results(res: dict, run_dir: Path) -> None:
    with open(Path(run_dir) / "metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(Path(run_dir) / "metrics.md", "w") as f:
        f.write(format_markdown(res))
