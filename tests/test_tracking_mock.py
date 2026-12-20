"""Plumbing test for the ultralytics backend using a FAKE `ultralytics` module.

This verifies OUR code (frame indexing with vid_stride, empty/no-id frames, tracker yaml, per-video fresh model).
It cannot detect changes in the real library's API - the first real run on a GPU machine is the real test."""
import sys
import types

import numpy as np
import yaml

from cctrack.config import load_config
from cctrack.tracking import iter_ultralytics, write_tracker_yaml


class T:                                   # minimal torch-tensor stand-in
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class Boxes:
    def __init__(self, xyxy, ids, conf):
        self.xyxy, self.conf = T(xyxy), T(conf)
        self.id = None if ids is None else T(ids)

    def __len__(self):
        return len(self.xyxy)


class Result:
    def __init__(self, boxes):
        self.boxes = boxes
        self.orig_img = np.zeros((100, 100, 3), np.uint8)


def install_fake(calls):
    mod = types.ModuleType("ultralytics")

    class YOLO:
        def __init__(self, w):
            calls["weights"] = w

        def track(self, **kw):
            calls["kw"] = kw
            yield Result(Boxes([[1, 2, 30, 90]], [7], [0.9]))
            yield Result(Boxes(np.zeros((0, 4)), None, np.zeros(0)))
            yield Result(Boxes([[5, 5, 40, 95]], None, [0.8]))              # detections but tracker gave no ids yet
            yield Result(None)
            yield Result(Boxes([[1, 2, 30, 90], [50, 2, 80, 90]], [7, 8], [0.9, 0.7]))

    mod.YOLO = YOLO
    sys.modules["ultralytics"] = mod


def test_ultralytics_backend_plumbing(tmp_path):
    calls = {}
    install_fake(calls)
    try:
        cfg = load_config(None, ["detector.vid_stride=2", "detector.device=cpu", "tracker.type=botsort"])
        out = list(iter_ultralytics(cfg, tmp_path / "v.mp4", tmp_path))
    finally:
        del sys.modules["ultralytics"]
    assert [o[0] for o in out] == [0, 2, 4, 6, 8]                              # frame idx = k * stride
    assert out[0][2].shape == (1, 4) and out[0][3].tolist() == [7]
    assert len(out[1][3]) == 0 and len(out[2][3]) == 0 and len(out[3][3]) == 0
    assert out[4][3].tolist() == [7, 8]
    kw = calls["kw"]
    assert kw["classes"] == [0] and kw["persist"] and kw["stream"] and kw["vid_stride"] == 2
    assert calls["weights"] == "yolo11m.pt"
    assert yaml.safe_load(open(kw["tracker"]))["tracker_type"] == "botsort"


def test_tracker_yaml_variants(tmp_path):
    cfg = load_config(None, ["tracker.type=bytetrack"])
    d = yaml.safe_load(open(write_tracker_yaml(cfg.tracker, tmp_path)))
    assert d["tracker_type"] == "bytetrack" and "gmc_method" not in d and d["track_buffer"] == 90
    cfg = load_config(None, ["tracker.type=botsort", "tracker.params.gmc_method=none"])
    d = yaml.safe_load(open(write_tracker_yaml(cfg.tracker, tmp_path)))
    assert d["gmc_method"] is None or d["gmc_method"] == "none"


def test_write_tracker_yaml_fps_scaled(tmp_path):
    import yaml
    from cctrack.config import load_config
    from cctrack.tracking import write_tracker_yaml

    cfg = load_config(None, ["tracker.track_buffer_sec=2.0", "tracker.type=botsort"])
    yp = write_tracker_yaml(cfg.tracker, tmp_path, effective_fps=12.5)
    data = yaml.safe_load(yp.read_text())
    assert data["track_buffer"] == 25
