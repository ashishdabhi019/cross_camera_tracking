#!/usr/bin/env python
"""Fill docs/REPORT.md with the numbers of one run  ->  <run>/REPORT.md

  python scripts/make_report.py --run outputs/run1
Run scripts/evaluate.py first so that metrics.md exists. Nothing is invented: if a section has no
measured data the report says so.
"""
import argparse
import json
from pathlib import Path

from _common import ROOT, setup_logging  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    tpl = (ROOT / "docs" / "REPORT.md").read_text()
    s = json.loads((run / "summary.json").read_text())
    summary = (f"- cameras: {', '.join(s['cameras'])}\n- tracklets: {s['n_tracklets']}\n"
               f"- global identities: {s['n_identities']} (seen in more than one camera: {s['n_identities_multi_camera']})\n")
    mpath = run / "metrics.md"
    metrics = mpath.read_text() if mpath.exists() else (
        "_No evaluation was run for this run. Create ground truth (see README, section 'Ground truth') and run "
        "`python scripts/evaluate.py`; then re-run this script._")
    out = tpl.replace("{{RUN_SUMMARY}}", summary).replace("{{METRICS}}", metrics)
    (run / "REPORT.md").write_text(out)
    print("written", run / "REPORT.md")


if __name__ == "__main__":
    main()
