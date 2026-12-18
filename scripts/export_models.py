#!/usr/bin/env python
"""Export models for deployment (ONNX Runtime / TensorRT).

  python scripts/export_models.py reid                       # OSNet -> models/osnet_x1_0_msmt17.onnx (dynamic batch)
  python scripts/export_models.py yolo --format engine       # YOLO11 -> TensorRT engine (needs a GPU + TensorRT)
  python scripts/export_models.py yolo --format onnx

Then use:   detector.weights=yolo11m.engine     reid.backend=onnx  reid.onnx_path=models/osnet_x1_0_msmt17.onnx
Always re-run the evaluation after exporting: FP16 / INT8 can change similarity scores slightly.
"""
import argparse
from pathlib import Path

from _common import ROOT, setup_logging  # noqa: F401


def export_reid(a):
    import numpy as np
    import torch
    import torchreid
    from torchreid.utils import load_pretrained_weights

    model = torchreid.models.build_model(a.model_name, num_classes=a.num_classes, loss="softmax", pretrained=False)
    load_pretrained_weights(model, a.weights)
    model.eval()
    h, w = 256, 128
    dummy = torch.randn(2, 3, h, w)
    out = Path(a.out)
    torch.onnx.export(model, dummy, str(out), input_names=["images"], output_names=["features"],
                      dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}}, opset_version=17)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(dummy).numpy()
    got = sess.run(None, {"images": dummy.numpy()})[0]
    err = float(np.abs(ref - got).max())
    print(f"exported {out}  (max abs diff vs PyTorch: {err:.2e})")
    assert err < 1e-3, "ONNX output differs from PyTorch - do not use this export"


def export_yolo(a):
    from ultralytics import YOLO
    kw = dict(format=a.format, imgsz=a.imgsz, half=a.half)
    if a.format == "onnx":
        kw.update(simplify=True, dynamic=False)
    path = YOLO(a.yolo).export(**kw)
    print("exported:", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    r = sub.add_parser("reid")
    r.add_argument("--model-name", default="osnet_x1_0")
    r.add_argument("--weights", default=str(ROOT / "models/osnet_x1_0_msmt17.pt"))
    r.add_argument("--num-classes", type=int, default=1041)
    r.add_argument("--out", default=str(ROOT / "models/osnet_x1_0_msmt17.onnx"))
    y = sub.add_parser("yolo")
    y.add_argument("--yolo", default="yolo11m.pt")
    y.add_argument("--format", default="engine", choices=["engine", "onnx"])
    y.add_argument("--imgsz", type=int, default=960)
    y.add_argument("--half", action="store_true", default=True)
    a = ap.parse_args()
    setup_logging()
    export_reid(a) if a.what == "reid" else export_yolo(a)


if __name__ == "__main__":
    main()
