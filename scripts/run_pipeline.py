#!/usr/bin/env python
"""Run the full cross-camera tracking pipeline on every video in project.videos_dir.

Examples
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --run-name exp2 --set association.cross_cam_threshold=0.38
  python scripts/run_pipeline.py --run-name exp2 --no-render          # association only (re-uses the cache)
"""
import argparse

from _common import ROOT, setup_logging  # noqa: F401

from cctrack.config import load_config
from cctrack.pipeline import run_pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="extra YAML merged over configs/default.yaml")
    ap.add_argument("--videos-dir", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config value, e.g. reid.backend=onnx (repeatable)")
    ap.add_argument("--force-extract", action="store_true", help="ignore cached detections/embeddings")
    ap.add_argument("--no-render", action="store_true", help="skip videos/gallery/report")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    setup_logging(a.verbose)
    ov = list(a.overrides)
    if a.videos_dir:
        ov.append(f"project.videos_dir={a.videos_dir}")
    if a.run_name:
        ov.append(f"project.run_name={a.run_name}")
    cfg = load_config(a.config, ov)
    s = run_pipeline(cfg, force_extract=a.force_extract, render=False if a.no_render else None)
    print(f"\n{s['n_identities']} global identities from {s['n_tracklets']} tracklets "
          f"({s['n_identities_multi_camera']} seen in >1 camera)")


if __name__ == "__main__":
    main()
