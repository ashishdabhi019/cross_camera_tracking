#!/usr/bin/env python
"""Failure analysis: where exactly does the system go wrong?

Writes <run>/errors/errors.csv and side-by-side crop images for
  * FALSE MATCHES   different people merged into one global identity (worst similarity first = most "confident" mistakes)
  * MISSED MATCHES  one person split over several identities (lowest similarity first)
  * IMPURE TRACKLETS  a tracklet that still contains more than one person (an un-repaired ID switch)

  python scripts/analyze_errors.py --run outputs/run1 --gt data/ground_truth
  python scripts/analyze_errors.py --run outputs/run1 --labels labels.csv
"""
import argparse
import csv
import pickle
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.evaluation import metrics as M
from cctrack.evaluation.run_eval import collect_obs


def tile(t, label):
    th = sorted(t.thumbs, key=lambda x: -x[0])[:2]
    ims = [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for _, _, b in th if b]
    ims = [cv2.resize(i, (int(i.shape[1] * 128 / i.shape[0]), 128)) for i in ims if i is not None]
    strip = np.concatenate(ims, 1) if ims else np.full((128, 64, 3), 200, np.uint8)
    cap = np.full((18, strip.shape[1], 3), 255, np.uint8)
    cv2.putText(cap, label[:34], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([cap, strip], 0)


def pair_image(ta, tb, la, lb, s):
    A, B = tile(ta, la), tile(tb, lb)
    h = max(A.shape[0], B.shape[0])
    pad = lambda x: np.pad(x, ((0, h - x.shape[0]), (0, 12), (0, 0)), constant_values=255)
    img = np.concatenate([pad(A), pad(B)], 1)
    head = np.full((20, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"similarity {s:.3f}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)
    return np.concatenate([head, img], 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--gt-frame-base", type=int, default=1)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    setup_logging()
    run = Path(a.run)
    _, _, _, A = collect_obs(run, a.gt, a.labels, a.gt_frame_base)
    tl = M.tracklet_labels(A["tid"], A["gt"])
    S = np.load(run / "similarity.npz")["S"]
    tr = {t.tid: t for t in pickle.load(open(run / "tracklets.pkl", "rb"))}
    gid = {}
    for t, g in zip(A["tid"], A["gid"]):
        gid[int(t)] = int(g)
    keys = sorted(tl)
    out = run / "errors"
    out.mkdir(exist_ok=True)

    false_m, missed = [], []
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            same_true, same_pred = tl[x][0] == tl[y][0], gid[x] == gid[y]
            s = float(S[x, y]) if tr[x].has_embedding and tr[y].has_embedding else float("nan")
            if same_pred and not same_true:
                false_m.append((s, x, y))
            elif same_true and not same_pred and tr[x].camera != tr[y].camera:
                missed.append((s, x, y))
    false_m.sort(key=lambda r: -np.nan_to_num(r[0], nan=-9))
    missed.sort(key=lambda r: np.nan_to_num(r[0], nan=9))
    impure = sorted(((tl[t][1], t) for t in keys if tl[t][1] < 0.9))

    with open(out / "errors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "similarity", "tracklet_a", "cam_a", "true_a", "tracklet_b", "cam_b", "true_b", "global_id_a", "global_id_b"])
        for kind, lst in (("FALSE_MATCH", false_m), ("MISSED_MATCH", missed)):
            for s, x, y in lst:
                w.writerow([kind, f"{s:.3f}", x, tr[x].camera, tl[x][0], y, tr[y].camera, tl[y][0], gid[x], gid[y]])
        for pur, t in impure:
            w.writerow(["IMPURE_TRACKLET", f"purity={pur:.2f}", t, tr[t].camera, tl[t][0], "", "", "", gid[t], ""])
    for kind, lst in (("false_match", false_m), ("missed_match", missed)):
        for k, (s, x, y) in enumerate(lst[:a.top]):
            img = pair_image(tr[x], tr[y], f"t{x} {tr[x].camera} true={tl[x][0]}", f"t{y} {tr[y].camera} true={tl[y][0]}", s)
            cv2.imwrite(str(out / f"{kind}_{k + 1:02d}.jpg"), img)
    print(f"false matches: {len(false_m)} | missed matches (cross-camera): {len(missed)} | impure tracklets: {len(impure)}")
    print(f"details: {out / 'errors.csv'}  + images in {out}")
    print("\nHow to read it:\n"
          "  FALSE matches with HIGH similarity -> look-alikes / contaminated tracklets: raise thresholds, check impurity.\n"
          "  FALSE matches with LOW similarity  -> merged by motion/orphan attachment or via a bridge tracklet.\n"
          "  MISSED matches with similarity just under the threshold -> threshold too strict / domain gap (try white balance, fine-tuning).\n"
          "  IMPURE tracklets -> the single-camera tracker switched IDs and splitting did not catch it.")


if __name__ == "__main__":
    main()
