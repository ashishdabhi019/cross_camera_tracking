"""Synthetic 3-camera scene with exact ground truth, for smoke-testing the whole pipeline.

People are coloured figures (distinct shirt/trousers) walking through 3 cameras whose colour response
differs. The simulated *single-camera tracker* is deliberately bad: it fragments tracks, swaps IDs
when two people cross, drops detections and emits false positives - exactly the failure modes the
real pipeline must repair.

NOTE: this validates the code path and the logic. It says NOTHING about accuracy on real footage.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

W, H, FPS, NF = 480, 270, 10, 300

# BGR colours: (shirt, trousers)
CLOTHES = {
    1: ((30, 30, 210), (130, 50, 20)),      # red / dark-blue
    2: ((40, 180, 40), (35, 35, 35)),       # green / black
    3: ((30, 210, 230), (120, 150, 170)),   # yellow / khaki
    4: ((210, 80, 20), (235, 235, 235)),    # blue / white
    5: ((190, 30, 190), (50, 80, 130)),     # magenta / brown
    6: ((210, 210, 30), (70, 110, 60)),     # cyan / olive
}

# camera -> list of (person, first_frame, last_frame, x_start, x_end, y)
SCHEDULE = {
    "cam0": [(1, 0, 200, 40, 420, 170), (2, 40, 240, 430, 40, 175), (3, 100, 299, 40, 430, 140), (6, 230, 299, 400, 250, 185)],
    "cam1": [(2, 20, 180, 50, 430, 165), (4, 60, 260, 430, 50, 150), (5, 150, 299, 60, 400, 185), (3, 0, 120, 420, 80, 130)],
    "cam2": [(1, 30, 220, 60, 420, 160), (4, 100, 290, 420, 60, 170), (5, 0, 140, 400, 100, 145), (6, 40, 200, 100, 380, 190)],
}
CAM_GAIN = {"cam0": (1.00, 1.00, 1.00, 0), "cam1": (1.10, 0.95, 0.80, 8), "cam2": (0.85, 1.00, 1.15, -8)}  # B,G,R gain, offset
CAM_BG = {"cam0": (115, 115, 115), "cam1": (110, 110, 110), "cam2": (120, 120, 120)}   # neutral grey scenes


def person_box(p, f0, f1, x0, x1, y, f):
    t = (f - f0) / max(f1 - f0, 1)
    cx = x0 + (x1 - x0) * t
    h = 70 + 0.3 * (y - 100)
    w = 0.38 * h
    return np.array([cx - w / 2, y - h, cx + w / 2, y], dtype=float)


def _draw_person(img, box, pid):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h = y2 - y1
    shirt, pants = CLOTHES[pid]
    cv2.rectangle(img, (x1, y1 + int(0.15 * h)), (x2, y1 + int(0.55 * h)), shirt, -1)
    cv2.rectangle(img, (x1 + 2, y1 + int(0.55 * h)), (x2 - 2, y2), pants, -1)
    cv2.circle(img, ((x1 + x2) // 2, y1 + int(0.075 * h)), max(int(0.075 * h), 3), (150, 170, 220), -1)


def make_scene(out_dir: Path, seed: int = 0) -> dict:
    """Writes videos/, tracks/ (simulated tracker, MOT format) and ground_truth/ under out_dir."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    for d in ("videos", "tracks", "ground_truth"):
        (out_dir / d).mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for cam, sched in SCHEDULE.items():
        bg = np.zeros((H, W, 3), np.float32)
        yy = np.linspace(0, 1, H)[:, None, None]
        bg[:] = np.array(CAM_BG[cam], np.float32)[None, None, :] * (0.8 + 0.4 * yy)
        gain = np.array(CAM_GAIN[cam][:3], np.float32)
        off = CAM_GAIN[cam][3]
        vw = cv2.VideoWriter(str(out_dir / "videos" / f"{cam}.mp4"), fourcc, FPS, (W, H))
        gt_rows, trk_rows = [], []

        # --- ground truth boxes per frame ---
        per_frame = {f: [] for f in range(NF)}
        for (p, f0, f1, x0, x1, y) in sched:
            for f in range(f0, f1 + 1):
                per_frame[f].append((p, person_box(p, f0, f1, x0, x1, y, f)))

        # --- simulated tracker ids ---
        local = {}          # (person, segment) -> local id
        next_id = [1]

        def lid(key):
            if key not in local:
                local[key] = next_id[0]
                next_id[0] += 1
            return local[key]

        # crossing detection: ids of two people swap after their boxes first overlap strongly
        swapped_after: dict[tuple, int] = {}
        persons = [s[0] for s in sched]
        for i in range(len(sched)):
            for j in range(i + 1, len(sched)):
                a, b = sched[i], sched[j]
                lo, hi = max(a[1], b[1]), min(a[2], b[2])
                for f in range(lo, hi + 1):
                    ba = person_box(a[0], *a[1:], f)
                    bb = person_box(b[0], *b[1:], f)
                    ix = min(ba[2], bb[2]) - max(ba[0], bb[0])
                    iy = min(ba[3], bb[3]) - max(ba[1], bb[1])
                    if ix > 0.3 * (ba[2] - ba[0]) and iy > 0.3 * (ba[3] - ba[1]):
                        swapped_after[(a[0], b[0])] = f + 3
                        break
        swaps = sorted((fs, a, b) for (a, b), fs in swapped_after.items())

        def perm_for_frame(f, present):
            """Identity the tracker reports for each person: a true permutation (never duplicates an id)."""
            perm = {q: q for q in present}
            for fs, a, b in swaps:
                if f >= fs and a in perm and b in perm:
                    perm[a], perm[b] = perm[b], perm[a]
            return perm

        frag_at = {p: int(rng.integers(f0 + 40, max(f0 + 41, f1 - 30))) for (p, f0, f1, *_r) in sched if f1 - f0 > 100 and rng.random() < 0.7}

        for f in range(NF):
            img = bg.copy()
            img += rng.normal(0, 3, img.shape).astype(np.float32)
            frame_people = per_frame[f]
            for p, box in sorted(frame_people, key=lambda pb: pb[1][3]):
                _draw_person(img, box, p)
            img = np.clip(img * gain[None, None, :] + off, 0, 255).astype(np.uint8)
            vw.write(img)

            for p, box in frame_people:
                gt_rows.append((f + 1, p, *box))
                if rng.random() < 0.04:                                   # missed detection
                    continue
                seg = 0
                if p in frag_at and f >= frag_at[p]:
                    seg = 1
                ident = perm_for_frame(f, [q for q, _ in frame_people])[p]
                if p in frag_at and frag_at[p] <= f < frag_at[p] + 4:      # short gap at the fragmentation point
                    continue
                tb = box + rng.normal(0, 1.2, 4)
                trk_rows.append((f + 1, lid((ident, seg)), *tb, 0.9))
        vw.release()

        # false positives: 2 tiny-lived ghosts + 1 longer ghost on background
        for k in range(3):
            n = 8 if k < 2 else 25
            f0 = int(rng.integers(0, NF - n))
            x, y = rng.integers(40, W - 80), rng.integers(150, 230)
            gid_ = lid(("fp", k))
            for f in range(f0, f0 + n):
                trk_rows.append((f + 1, gid_, x, y - 80, x + 30, y, 0.5))

        with open(out_dir / "ground_truth" / f"{cam}.txt", "w") as fh:
            for fr, pid, x1, y1, x2, y2 in sorted(gt_rows):
                fh.write(f"{fr},{pid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},1,1,1\n")
        with open(out_dir / "tracks" / f"{cam}.txt", "w") as fh:
            for fr, tid, x1, y1, x2, y2, c in sorted(trk_rows):
                fh.write(f"{fr},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{c},-1,-1\n")
    return dict(root=out_dir, cameras=list(SCHEDULE), n_people=len(CLOTHES))


if __name__ == "__main__":
    import sys
    dst = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
    print(make_scene(dst))
