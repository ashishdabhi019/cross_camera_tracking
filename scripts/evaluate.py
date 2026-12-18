#!/usr/bin/env python
"""Evaluate a run against ground truth.

  python scripts/evaluate.py --run outputs/run1 --gt data/ground_truth            # MOT-format GT (full metrics)
  python scripts/evaluate.py --run outputs/run1 --labels data/labels.csv          # track labels (identity metrics)
"""
import argparse
import json

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.evaluation.run_eval import evaluate_run, format_markdown, save_results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory containing tracks.csv")
    ap.add_argument("--gt", default=None, help="directory with <camera>.txt (MOT format, id = global identity)")
    ap.add_argument("--labels", default=None, help="CSV: camera,local_id,start_frame,end_frame,true_id")
    ap.add_argument("--gt-frame-base", type=int, default=1, help="first frame number in the GT files (MOT = 1)")
    ap.add_argument("--sparse", action="store_true", help="evaluate only frames that appear in the GT files")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    setup_logging()
    res = evaluate_run(a.run, a.gt, a.labels, a.gt_frame_base, a.sparse, a.iou)
    save_results(res, a.run)
    print(format_markdown(res))
    print(f"\nsaved: {a.run}/metrics.json, metrics.md")


if __name__ == "__main__":
    main()
