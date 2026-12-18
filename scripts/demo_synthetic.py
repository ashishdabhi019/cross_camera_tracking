#!/usr/bin/env python
"""30-second demo that needs no GPU, no weights and none of your videos.

Builds a synthetic 3-camera scene (people with different clothes, per-camera colour casts, a deliberately
bad single-camera tracker), runs the full pipeline and evaluates it against exact ground truth.
It checks that the SOFTWARE works. It says nothing about accuracy on your real footage.

  python scripts/demo_synthetic.py            -> outputs/synthetic_demo/report.html
"""
import sys

from _common import ROOT, setup_logging  # noqa: F401

sys.path.insert(0, str(ROOT / "tests"))
from synthetic import make_scene  # noqa: E402

from cctrack.config import load_config  # noqa: E402
from cctrack.evaluation.run_eval import evaluate_run, format_markdown, save_results  # noqa: E402
from cctrack.pipeline import run_pipeline  # noqa: E402


def main():
    setup_logging()
    root = ROOT / "data" / "synthetic"
    make_scene(root, seed=0)
    cfg = load_config(None, [
        f"project.videos_dir={root / 'videos'}", "project.run_name=synthetic_demo",
        "tracker.backend=precomputed", f"tracker.precomputed_dir={root / 'tracks'}",
        "reid.backend=color_hist", "reid.camera_white_balance=true", "quality.min_height=60",
        "association.cross_cam_threshold=0.5", "association.same_cam_threshold=0.43",
    ])
    run_pipeline(cfg)
    res = evaluate_run(ROOT / "outputs" / "synthetic_demo", root / "ground_truth")
    save_results(res, ROOT / "outputs" / "synthetic_demo")
    print(format_markdown(res))
    print("\nopen outputs/synthetic_demo/report.html")


if __name__ == "__main__":
    main()
