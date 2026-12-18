#!/usr/bin/env python
"""Find the most ACTIVE stretch of footage and cut that same time window from every camera.

Why: the start of CCTV recordings is often an empty room. Re-ID needs people who MOVE and show up in
several cameras, so cut where the action is instead of "the first 15 minutes".

How it works (no AI, only OpenCV): every second one frame is compared with the previous sampled frame; the share of
pixels that changed is the "activity" of that second. Each camera is normalised by its own typical activity (so a busy
bullpen cannot drown out a quiet entrance), then the window with the highest average over all cameras wins.

Standalone: needs only  opencv-python, numpy  (matplotlib optional, for the activity picture).

Examples
  python scripts/cut_active_window.py --src data/videos --out data/clips_15min --minutes 15 --fps-out 10
  python scripts/cut_active_window.py --src data/videos --scan-only          # just look, do not cut
  python scripts/cut_active_window.py --src data/videos --start-min 0 --minutes 10   # YOU choose the start (no scan, fast)
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def activity(path, sample_fps=1.0):
    """Changed-pixel fraction for every sampled second. Returns (scores, fps, total_frames)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"CANNOT OPEN {path}\n  (CCTV files are often H.265; try:  brew install ffmpeg  and re-encode, or tell me)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(int(round(fps / sample_fps)), 1)
    scores, prev, i, t0 = [], None, 0, time.time()
    while True:
        if i % step == 0:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (5, 5), 0)
            scores.append(0.0 if prev is None else float((cv2.absdiff(g, prev) > 25).mean()))
            prev = g
        elif not cap.grab():
            break
        i += 1
        if i % (step * 120) == 0 and total:
            print(f"    {os.path.basename(path)}: {100 * i / total:4.0f}%  ({time.time() - t0:.0f}s)", end="\r", flush=True)
    cap.release()
    print(" " * 70, end="\r")
    return np.array(scores), fps, total


def window_means(x, w):
    c = np.concatenate([[0.0], np.cumsum(x)])
    return (c[w:] - c[:-w]) / w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/videos", help="folder with the full videos")
    ap.add_argument("--out", default="data/clips_15min", help="folder for the cut clips")
    ap.add_argument("--minutes", type=float, default=15.0, help="length of the window")
    ap.add_argument("--step-sec", type=int, default=10, help="how finely the start of the window is searched")
    ap.add_argument("--start-min", type=float, default=None, help="skip the search and start here (minutes)")
    ap.add_argument("--fps-out", type=float, default=10.0,
                    help="frame rate of the cut clips (default 10 = keeps every ~2nd/3rd frame: 2-3x less work, "
                         "walking people are still tracked fine). 0 = keep the original rate")
    ap.add_argument("--scan-only", action="store_true", help="only report / plot activity, do not cut")
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith(EXTS))
    if not files:
        raise SystemExit(f"no videos in {a.src}")
    skip_scan = a.start_min is not None and not a.scan_only
    if skip_scan:
        # you chose the start yourself: no need to read the whole videos
        data, w, best = {}, int(a.minutes * 60), int(a.start_min * 60)
        for f in files:
            cap = cv2.VideoCapture(os.path.join(a.src, f))
            if not cap.isOpened():
                raise SystemExit(f"CANNOT OPEN {f}\n  (CCTV files are often H.265; try:  brew install ffmpeg  and re-encode, or tell me)")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            data[f] = (None, fps, total)
            if total and best + w > total / fps:
                raise SystemExit(f"{f} is only {total / fps / 60:.1f} min long; start {a.start_min} + {a.minutes} min does not fit")
        print(f"cutting minute {a.start_min:g} -> {a.start_min + a.minutes:g} from {len(files)} videos (no movement scan)")
    else:
        print(f"scanning {len(files)} videos for movement (about 1-2 min per 30-min video) ...")
        data = {}
        for f in files:
            sc, fps, total = activity(os.path.join(a.src, f))
            data[f] = (sc, fps, total)
            print(f"  {f}: {len(sc) / 60:.1f} min, {fps:.1f} fps, mean activity {sc.mean() * 100:.2f}% of pixels changing")

        n = min(len(v[0]) for v in data.values())
        w = int(a.minutes * 60)
        if w >= n:
            raise SystemExit(f"window ({a.minutes} min) is not shorter than the shortest video ({n / 60:.1f} min)")
        norm = {}
        for f, (sc, _, _) in data.items():
            sc = sc[:n]
            norm[f] = np.clip(sc / (np.percentile(sc, 95) + 1e-9), 0, 1)
        per_cam = {f: window_means(v, w) for f, v in norm.items()}
        combined = np.mean(list(per_cam.values()), axis=0)

        if a.start_min is not None:
            best = int(a.start_min * 60)
        else:
            cand = np.arange(0, len(combined), max(a.step_sec, 1))
            best = int(cand[int(np.argmax(combined[cand]))])
        best = min(best, len(combined) - 1)

        print(f"\nchosen window: minute {best / 60:.1f}  ->  {(best + w) / 60:.1f}   (same time in every camera)")
        print("activity inside the window (1.00 = as busy as that camera's busy times):")
        for f in files:
            print(f"  {f:30s} {per_cam[f][best]:.2f}")
        others = []
        for s in np.argsort(-combined[::max(a.step_sec, 1)])[:40]:
            st = int(s * max(a.step_sec, 1))
            if all(abs(st - o) > w for o in others):
                others.append(st)
            if len(others) >= 3:
                break
        print("best non-overlapping windows (start minute: score):", ", ".join(f"{o / 60:.1f}: {combined[o]:.2f}" for o in others))

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(len(files), 1, figsize=(11, 1.6 * len(files) + 0.8), sharex=True, squeeze=False)
            for ax, f in zip(axes[:, 0], files):
                ax.plot(np.arange(n) / 60, norm[f], lw=0.5)
                ax.axvspan(best / 60, (best + w) / 60, color="tab:green", alpha=0.25)
                ax.set_ylabel(f[:18], fontsize=7)
            axes[-1, 0].set_xlabel("minutes from the start of the video  (green = chosen window)")
            fig.tight_layout()
            os.makedirs(a.out, exist_ok=True)
            p = os.path.join(os.path.dirname(a.out.rstrip("/")) or ".", "activity.png")
            fig.savefig(p, dpi=100)
            print(f"activity picture: {p}")
        except Exception as e:  # noqa: BLE001
            print("(no activity picture:", e, ")")

    if a.scan_only:
        return
    os.makedirs(a.out, exist_ok=True)
    print("\ncutting ...")
    for f in files:
        _, fps, _ = data[f]
        keep = 1 if a.fps_out <= 0 else max(int(round(fps / a.fps_out)), 1)
        cap = cv2.VideoCapture(os.path.join(a.src, f))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(best * fps))
        wd, ht = int(cap.get(3)), int(cap.get(4))
        out = cv2.VideoWriter(os.path.join(a.out, f), cv2.VideoWriter_fourcc(*"mp4v"), fps / keep, (wd, ht))
        n_in, n_out, total_in = 0, 0, int(w * fps)
        t0 = time.time()
        while n_in < total_in:
            ok, fr = cap.read()
            if not ok:
                break
            if n_in % keep == 0:
                out.write(fr)
                n_out += 1
            n_in += 1
            if n_in % 1500 == 0:
                print(f"    {f}: {100 * n_in / total_in:3.0f}%  ({time.time() - t0:.0f}s)", end="\r", flush=True)
        out.release()
        cap.release()
        size = os.path.getsize(os.path.join(a.out, f)) / 1e6
        print(f"  {f}: {n_out} frames at {fps / keep:.1f} fps  ({n_out / (fps / keep) / 60:.1f} min, {size:.0f} MB)" + " " * 20)
        if n_out == 0:
            print("  !! nothing was written - the file may use a codec OpenCV cannot decode")
    print(f"\ndone. Run the system on them:\n  python scripts/run_pipeline.py --videos-dir {a.out} --run-name long1")


if __name__ == "__main__":
    sys.exit(main())
