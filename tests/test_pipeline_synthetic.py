"""End-to-end smoke test on the synthetic 3-camera scene (no GPU / weights needed).

Asserts that the whole chain runs and that global association clearly beats the raw per-camera
tracker. It does NOT assert real-world accuracy - there is no real footage here."""
import json

import pytest

from synthetic import make_scene

from cctrack.config import load_config
from cctrack.evaluation.run_eval import evaluate_run, format_markdown, save_results
from cctrack.pipeline import run_pipeline


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("scene")
    make_scene(root, seed=0)
    cfg = load_config(None, [
        f"project.videos_dir={root / 'videos'}", f"project.output_dir={root / 'out'}", "project.run_name=t",
        "tracker.backend=precomputed", f"tracker.precomputed_dir={root / 'tracks'}",
        "reid.backend=color_hist", "reid.camera_white_balance=true", "quality.min_height=60",
        "association.cross_cam_threshold=0.5", "association.same_cam_threshold=0.43",
    ])
    summary = run_pipeline(cfg, render=True)
    return root, cfg, summary


def test_outputs_exist(run):
    root, cfg, summary = run
    out = root / "out" / "t"
    for f in ("tracks.csv", "tracklets.csv", "summary.json", "report.html", "mosaic.mp4", "timeline.png",
              "similarity.npz", "mot/cam0.txt", "annotated/cam1.mp4"):
        assert (out / f).exists(), f
    assert list((out / "gallery").glob("G*.jpg"))
    assert summary["n_identities_multi_camera"] >= 4


def test_association_beats_raw_tracker(run):
    root, cfg, _ = run
    res = evaluate_run(root / "out" / "t", root / "ground_truth")
    ours, raw = res["identity"]["final"], res["identity"]["raw_tracker"]
    assert ours["accuracy"] > raw["accuracy"] + 0.25
    assert ours["accuracy"] > 0.6
    assert ours["idf1"] > raw["idf1"] + 0.25
    assert res["detection"]["ALL"]["f1"] > 0.9
    assert res["reid_retrieval"]["rank1"] > 0.8
    save_results(res, root / "out" / "t")
    assert "Identity matching" in format_markdown(res)
    json.loads((root / "out" / "t" / "metrics.json").read_text())


def test_track_label_evaluation_matches_frame_gt_direction(run, tmp_path):
    """Labelling whole tracker tracks (cheap) must give a sensible identity score too."""
    import csv
    import numpy as np
    from cctrack.evaluation.run_eval import collect_obs
    root, cfg, _ = run
    table, gt, per_cam, A = collect_obs(root / "out" / "t", root / "ground_truth", None)
    rows = []
    for cam, (ci, t, og) in per_cam.items():
        for lid in np.unique(t["local_id"]):
            m = (t["local_id"] == lid) & (og >= 0)
            if m.any():
                vals, cnt = np.unique(og[m], return_counts=True)
                rows.append((cam, int(lid), "", "", int(vals[np.argmax(cnt)])))
    p = tmp_path / "labels.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "local_id", "start_frame", "end_frame", "true_id"])
        w.writerows(rows)
    res = evaluate_run(root / "out" / "t", None, p)
    assert res["ground_truth"] == "track_labels"
    assert res["identity"]["final"]["accuracy"] > res["identity"]["raw_tracker"]["accuracy"]
