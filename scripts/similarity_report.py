#!/usr/bin/env python
"""Pick the matching threshold from DATA instead of guessing.

Plots the distribution of tracklet-pair similarity for  same person  vs  different people,
separately for cross-camera and same-camera pairs, and prints the threshold that maximises pair-F1.
Needs ground truth (MOT-format --gt, or --labels csv) and a finished run.

  python scripts/similarity_report.py --run outputs/run1 --gt data/ground_truth
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.evaluation import metrics as M
from cctrack.evaluation.run_eval import collect_obs


def best_threshold(same: np.ndarray, diff: np.ndarray):
    if len(same) == 0 or len(diff) == 0:
        return None
    best = (0.0, 0.0, 0.0, 0.0)
    for thr in np.linspace(min(same.min(), diff.min()), max(same.max(), diff.max()), 200):
        tp, fn, fp = (same >= thr).sum(), (same < thr).sum(), (diff >= thr).sum()
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        if f1 > best[0]:
            best = (f1, thr, p, r)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--gt-frame-base", type=int, default=1)
    a = ap.parse_args()
    setup_logging()
    run = Path(a.run)
    _, _, _, A = collect_obs(run, a.gt, a.labels, a.gt_frame_base)
    tl = M.tracklet_labels(A["tid"], A["gt"])
    S = np.load(run / "similarity.npz")["S"]
    tr = {t.tid: t for t in pickle.load(open(run / "tracklets.pkl", "rb"))}
    keys = [t for t in sorted(tl) if tr[t].has_embedding]
    groups = {k: ([], []) for k in ("cross", "same")}
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            g = groups["cross" if tr[x].camera != tr[y].camera else "same"]
            (g[0] if tl[x][0] == tl[y][0] else g[1]).append(S[x, y])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (k, (same, diff)) in zip(axes, groups.items()):
        same, diff = np.array(same), np.array(diff)
        ax.hist(diff, bins=40, alpha=.6, label=f"different people (n={len(diff)})", color="tab:red")
        ax.hist(same, bins=40, alpha=.6, label=f"same person (n={len(same)})", color="tab:green")
        ax.set_title(f"{k}-camera tracklet pairs")
        ax.set_xlabel("similarity")
        ax.legend()
        b = best_threshold(same, diff)
        if len(same) and len(diff):
            print(f"[{k}-camera] same: median {np.median(same):.3f} (p10 {np.percentile(same, 10):.3f}) | "
                  f"different: median {np.median(diff):.3f} (p90 {np.percentile(diff, 90):.3f})")
        if b:
            print(f"[{k}-camera] best pair-F1 {b[0]:.3f} at threshold {b[1]:.3f}  (precision {b[2]:.3f}, recall {b[3]:.3f})")
            ax.axvline(b[1], color="k", ls="--")
    fig.tight_layout()
    out = run / "similarity_hist.png"
    fig.savefig(out, dpi=110)
    print(f"\nsaved {out}\nNote: this threshold is the best PAIR threshold; the clustering uses average linkage, so "
          "the best value in association.cross_cam_threshold is usually a bit lower. Confirm with scripts/tune.py.")


if __name__ == "__main__":
    main()
