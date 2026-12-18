#!/usr/bin/env python
"""Download model weights.

  python scripts/download_models.py                  # YOLO11m + OSNet x1.0 (MSMT17)
  python scripts/download_models.py --yolo yolo11x.pt --reid osnet_ain_x1_0_msmt17
  python scripts/download_models.py --check          # also load the Re-ID weights and run a probe

The OSNet checkpoints are the torchreid model-zoo weights; the Google-Drive ids below are the ones
BoxMOT (v26) lists in boxmot/reid/core/catalog.py. If Google Drive refuses the download (quota),
download the file manually in a browser from the same link and save it to models/<name>.pt
"""
import argparse
from pathlib import Path

from _common import ROOT, setup_logging  # noqa: F401

REID_URLS = {
    "osnet_x1_0_msmt17": "https://drive.google.com/uc?id=112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M",
    "osnet_ain_x1_0_msmt17": "https://drive.google.com/uc?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal",
    "osnet_ibn_x1_0_msmt17": "https://drive.google.com/uc?id=1q3Sj2ii34NlfxA4LvmHdWO_75NDRmECJ",
    "osnet_x0_75_msmt17": "https://drive.google.com/uc?id=1QEGO6WnJ-BmUzVPd3q9NoaO_GsPNlmWc",
    "osnet_x0_5_msmt17": "https://drive.google.com/uc?id=1UT3AxIaDvS2PdxzZmbkLmjtiqq7AIKCv",
    "osnet_x0_25_msmt17": "https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF",
    "osnet_x1_0_market1501": "https://drive.google.com/uc?id=1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yolo", default="yolo11m.pt", help="yolo11n/s/m/l/x.pt (downloaded by ultralytics)")
    ap.add_argument("--reid", default="osnet_x1_0_msmt17", choices=sorted(REID_URLS))
    ap.add_argument("--skip-yolo", action="store_true")
    ap.add_argument("--check", action="store_true", help="load the Re-ID weights with torchreid as a sanity check")
    a = ap.parse_args()
    setup_logging()
    models = ROOT / "models"
    models.mkdir(exist_ok=True)

    if not a.skip_yolo:
        from ultralytics import YOLO
        m = YOLO(a.yolo)                         # downloads into the working dir if missing
        print("YOLO ready:", a.yolo, "| task:", m.task)

    dst = models / f"{a.reid}.pt"
    if dst.exists():
        print("Re-ID weights already present:", dst)
    else:
        import gdown
        print("Downloading", a.reid, "->", dst)
        out = gdown.download(REID_URLS[a.reid], str(dst), quiet=False)
        if out is None or not dst.exists():
            raise SystemExit(f"download failed. Open {REID_URLS[a.reid]} in a browser and save it as {dst}")
    print("size: %.1f MB" % (dst.stat().st_size / 1e6))

    if a.check:
        from cctrack.reid import TorchReIDEmbedder
        import numpy as np
        name = a.reid.replace("_msmt17", "").replace("_market1501", "")
        e = TorchReIDEmbedder(model_name=name, weights=dst, num_classes=1041, device="auto", half=False)
        v = e.embed([np.zeros((256, 128, 3), np.uint8) + 100])
        print(f"OK: {name} loaded, embedding dim {e.dim}, norm {float((v ** 2).sum() ** .5):.3f}")
        print("If torchreid printed 'discarded layers' for anything except classifier.*, the model name does not match the file.")
    print("\nnext: set reid.weights / reid.model_name in configs/default.yaml if you chose another model "
          "(model_name = the part before _msmt17, e.g. osnet_ain_x1_0)")


if __name__ == "__main__":
    main()
