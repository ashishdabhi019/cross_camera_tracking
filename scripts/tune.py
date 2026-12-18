#!/usr/bin/env python
"""Grid-search association / splitting parameters against ground truth - without re-running the GPU.

It re-uses the detections and embeddings cached by run_pipeline.py (<run>/cache/*.pkl), so a
sweep of hundreds of settings takes seconds.

  python scripts/tune.py --run outputs/run1 --gt data/ground_truth \
      --grid association.cross_cam_threshold=0.5,0.55,0.6,0.65,0.7 \
      --grid association.pair_floor_margin=0.15,0.25,0.35 \
      --grid tracklets.split.threshold=0.4,0.5

!! Overfitting warning: tuned numbers on the data you tune on are optimistic. Tune on some cameras /
   time ranges and report on the rest (see docs/TUNING.md), or say clearly that the number is tuned.
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.association import associate
from cctrack.config import apply_overrides, deep_merge, load_config
from cctrack.evaluation import metrics as M
from cctrack.evaluation.gt_io import labels_to_obs_gt, load_gt_dir, read_track_labels
from cctrack.extract import F, TID, X1, Y2, load_camera
from cctrack.tracklets import build_tracklets


def parse_grid(items):
    keys, vals = [], []
    for it in items:
        k, v = it.split("=", 1)
        keys.append(k)
        vals.append([x.strip() for x in v.split(",")])
    return keys, vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--gt", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--gt-frame-base", type=int, default=1)
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=v1,v2,...")
    ap.add_argument("--objective", choices=["accuracy", "pair_f1"], default="accuracy")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    setup_logging()

    run = Path(a.run)
    base_cfg = load_config(a.config, a.overrides)
    cams = {p.stem: load_camera(p) for p in sorted((run / "cache").glob("*.pkl"))}
    if not cams:
        raise SystemExit(f"no cache in {run}/cache - run scripts/run_pipeline.py first")

    gt = load_gt_dir(Path(a.gt), list(cams), a.gt_frame_base) if a.gt else {}
    labels = read_track_labels(Path(a.labels)) if (a.labels and not gt) else None
    if not gt and labels is None:
        raise SystemExit("give --gt <dir with MOT files> or --labels <csv>")
    og_lookup = {}
    for ci, (cam, cd) in enumerate(cams.items()):
        if gt:
            og = M.obs_to_gt(cd.obs[:, F].astype(int), cd.obs[:, X1:Y2 + 1], gt[cam]) if cam in gt else -np.ones(len(cd.obs), int)
        else:
            og = labels_to_obs_gt(cam, cd.obs[:, F].astype(int), cd.obs[:, TID].astype(int), labels)
        og_lookup[cam] = {(int(f), int(t)): int(g) for f, t, g in zip(cd.obs[:, F], cd.obs[:, TID], og)}

    keys, vals = parse_grid(a.grid)
    combos = list(itertools.product(*vals)) if keys else [()]
    print(f"{len(combos)} settings, objective = {a.objective}\n")
    results = []
    for combo in combos:
        cfg = load_config(a.config, a.overrides + [f"{k}={v}" for k, v in zip(keys, combo)])
        tracklets = build_tracklets(cfg, cams)
        if not tracklets:
            continue
        gids, _ = associate(cfg, tracklets)
        gt_o, gid_o = [], []
        tl_true, tl_gid, tl_cam, tl_w = [], [], [], []
        for t, g in zip(tracklets, gids):
            lk = og_lookup[t.camera]
            og = np.array([lk.get((int(r[0]), int(r[1])), -1) for r in t.obs])
            gt_o.append(og)
            gid_o.append(np.full(len(og), g))
            m = og >= 0
            if m.any():
                v, c = np.unique(og[m], return_counts=True)
                tl_true.append(int(v[np.argmax(c)]))
                tl_gid.append(int(g))
                tl_cam.append(t.cam_idx)
                tl_w.append(int(m.sum()))
        gt_o, gid_o = np.concatenate(gt_o), np.concatenate(gid_o)
        acc = M.identity_accuracy(gt_o, gid_o)["accuracy"]
        pw = M.pairwise_metrics(np.array(tl_true), np.array(tl_gid), np.array(tl_cam), cross_camera_only=True)
        results.append(dict(zip(keys, combo)) | dict(
            accuracy=round(acc, 4), pair_f1=round(pw["f1"], 4), false_matches=int(pw["false_matches"]),
            missed_matches=int(pw["missed_matches"]), identities=len(set(gids.tolist()))))
    key = "accuracy" if a.objective == "accuracy" else "pair_f1"
    results.sort(key=lambda r: (-r[key], r["false_matches"]))
    cols = keys + ["accuracy", "pair_f1", "false_matches", "missed_matches", "identities"]
    print(" | ".join(f"{c.split('.')[-1][:22]:>22}" for c in cols))
    for r in results[:a.top]:
        print(" | ".join(f"{str(r[c]):>22}" for c in cols))
    out = run / "tune_results.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)
    print(f"\nall results: {out}")
    if results:
        best = results[0]
        print("best settings:", " ".join(f"--set {k}={best[k]}" for k in keys))


if __name__ == "__main__":
    main()
