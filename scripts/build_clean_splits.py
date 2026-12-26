#!/usr/bin/env python
"""Create audited 25-fps validation/test splits and a zero-leakage Re-ID training split.

Preserves original tune_boxes/ and test_boxes/ untouched while generating:
  * data/ground_truth/val_clean_25fps/   (from tune_boxes: 02:05-04:26, 25fps frames)
  * data/ground_truth/test_clean_25fps/  (from test_boxes: 05:48-09:12, 25fps frames)
  * data/datasets/reid_train/            (visually verified >=10:30 IDs, disjoint from val/test)
"""
from __future__ import annotations

import json
import pickle
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from _common import ROOT  # noqa: F401
from cctrack.extract import F, Q, TID, X1, Y1, X2, Y2, load_camera


# Visual-audit verified ID unifications (unlinked desk/cross-cam IDs in original GT)
VAL_ID_REMAP = {3: 2, 509: 500, 510: 502, 518: 516, 506: 504, 511: 505, 601: 20}
TEST_ID_REMAP = {
    728: 106,
    733: 115,
    730: 101,
    739: 105,
    725: 108,
    713: 103,
    718: 706,
    717: 705,
    722: 712,
    729: 723,
}

# Verified box replacements: (cam, orig_f12_1based, new_gt_id) -> (x, y, w, h)
VAL_BOX_OVERRIDES = {
    ("bullpen_camera_2", 2981, 517): (1111.8, 376.9, 115.1, 135.9),
    ("bullpen_camera_2", 3181, 517): (1109.4, 376.5, 117.0, 140.0),
    ("entrance_camera_2", 1651, 30): (446.3, 465.3, 121.0, 195.5),
}
TEST_BOX_OVERRIDES = {
    ("bullpen_camera_1", 5831, 103): (1157.2, 182.7, 105.9, 123.9),  # split from seated 701
    ("bullpen_camera_2", 4351, 724): (1107.9, 380.3, 120.7, 128.9),  # visible above desk partition
}
TEST_DROP_BOXES = {
    ("bullpen_camera_1", 6561, 721),  # corrupt duplicate covering 710 + 712
}

# Real people visibly present on those exact keyframes that original GT omitted
VAL_ADDITIONS = [
    ("bullpen_camera_1", 1571, 508, 946.7, 141.4, 59.1, 62.2),
    ("bullpen_camera_1", 1651, 508, 946.3, 139.0, 60.5, 66.8),
    ("bullpen_camera_1", 1651, 602, 370.7, 160.8, 68.9, 80.8),
    ("bullpen_camera_1", 2981, 504, 1348.6, 214.5, 46.6, 97.1),
    ("bullpen_camera_1", 3321, 504, 1342.2, 209.6, 53.7, 104.3),
    ("bullpen_camera_1", 2981, 507, 1270.8, 228.9, 90.7, 130.9),
    ("bullpen_camera_1", 3321, 20, 755.0, 294.4, 125.8, 250.8),
    ("bullpen_camera_2", 1851, 516, 1005.1, 440.9, 131.3, 95.9),
    ("bullpen_camera_2", 1651, 603, 1659.4, 409.0, 49.1, 79.3),
    ("bullpen_camera_2", 2981, 603, 1659.1, 409.4, 45.2, 78.9),
    ("bullpen_camera_2", 3181, 604, 1222.7, 155.7, 38.3, 48.0),
    ("entrance_camera_1", 1851, 605, 703.4, 252.3, 66.2, 71.0),
]
TEST_ADDITIONS = [
    ("bullpen_camera_1", 5651, 753, 853.0, 78.3, 43.6, 57.9),
    ("bullpen_camera_1", 5831, 105, 1723.7, 140.8, 55.1, 130.0),
    ("bullpen_camera_1", 6251, 705, 1321.2, 208.6, 68.6, 100.7),
    ("bullpen_camera_1", 6251, 702, 1254.5, 242.5, 89.4, 87.1),
    ("bullpen_camera_1", 6251, 754, 1736.5, 172.4, 49.0, 160.4),
    ("bullpen_camera_2", 4351, 751, 1626.4, 257.4, 66.4, 146.6),
    ("bullpen_camera_2", 5651, 108, 1714.4, 691.4, 204.6, 386.2),
    ("bullpen_camera_2", 5651, 752, 1695.2, 341.8, 76.9, 70.3),
    ("bullpen_camera_2", 6561, 724, 1107.1, 376.0, 114.5, 151.7),
    ("entrance_camera_1", 5651, 750, 695.2, 253.9, 66.3, 79.8),
    ("entrance_camera_1", 6251, 750, 693.1, 255.6, 68.2, 78.8),
]


def _rewrite_split(src_dir: Path, dst_dir: Path, remap: dict[int, int],
                   overrides: dict, drops: set, additions: list) -> dict:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    adds_by_cam = defaultdict(list)
    for row in additions:
        adds_by_cam[row[0]].append(row[1:])

    stats = {"boxes": 0, "ids": set(), "cameras": 0}
    for p in sorted(src_dir.glob("*.txt")):
        cam = p.stem
        rows = []
        seen = set()
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(" ", "").split(",")
            fr12 = int(float(parts[0]))
            gid = remap.get(int(float(parts[1])), int(float(parts[1])))
            if (cam, fr12, gid) in drops or (cam, fr12, int(float(parts[1]))) in drops:
                continue
            x, y, w, h = (float(v) for v in parts[2:6])
            if (cam, fr12, gid) in overrides:
                x, y, w, h = overrides[(cam, fr12, gid)]
            fr25_1based = (fr12 - 1) * 2 + 1
            rows.append((fr25_1based, gid, x, y, w, h))
            seen.add((fr25_1based, gid))
        for fr12, gid, x, y, w, h in adds_by_cam.get(cam, []):
            fr25_1based = (fr12 - 1) * 2 + 1
            if (fr25_1based, gid) not in seen:
                rows.append((fr25_1based, gid, x, y, w, h))
                seen.add((fr25_1based, gid))
        rows.sort()
        with open(dst_dir / f"{cam}.txt", "w") as fh:
            for fr, gid, x, y, w, h in rows:
                fh.write(f"{fr},{gid},{x:.1f},{y:.1f},{w:.1f},{h:.1f},1,1,1\n")
                stats["boxes"] += 1
                stats["ids"].add(gid)
        stats["cameras"] += 1
    return {"cameras": stats["cameras"], "boxes": stats["boxes"], "unique_ids": len(stats["ids"])}


def build_reid_train_set() -> dict:
    """Export full-resolution raw-video person crops for visually verified >=10:30 GIDs."""
    run = ROOT / "outputs/full_2hr"
    out_dir = ROOT / "data/datasets/reid_train"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Visually verified pure multi-camera GIDs strictly >= 10:30, excluding G175 (0.711 early match) & impure G272
    train_gids = [118, 137, 138, 141, 173, 193, 202]
    tr_list = pickle.load(open(run / "tracklets.pkl", "rb"))
    gids = np.load(run / "similarity.npz")["gids"]
    cams_cache = {p.stem: load_camera(p) for p in sorted((run / "cache").glob("*.pkl"))}

    by_g = defaultdict(list)
    for t, g in zip(tr_list, gids):
        by_g[int(g)].append(t)

    # Compute val/test descriptors to reject any >=10:30 ID overlapping early people (>= 0.55 cosine)
    from cctrack.reid import TorchReIDEmbedder, l2norm
    from cctrack.evaluation.gt_io import load_gt_dir, read_pred_table, CamBoxes
    from cctrack.evaluation import metrics as M
    table = read_pred_table(run / "tracks.csv")
    cams_list = list(table)
    early_tids = set()
    for sp in ("val_clean_25fps", "test_clean_25fps"):
        gt = load_gt_dir(ROOT / "data/ground_truth" / sp, cams_list, 1)
        for cam in cams_list:
            t = table[cam]
            og = M.obs_to_gt(t["frame"], t["boxes"], gt[cam], 0.5)
            early_tids.update(M.tracklet_labels(t["tracklet_id"], og).keys())

    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    emb = TorchReIDEmbedder("osnet_ain_x1_0", ROOT / "models/osnet_ain_x1_0_msmt17.pt", device=dev, half=False, flip_tta=True, feature_mode="default")
    def desc_for_tids(tids_sub):
        vecs = []
        for tid in tids_sub:
            t = tr_list[tid]
            ims = [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for _, _, b in t.thumbs if b]
            ims = [i for i in ims if i is not None]
            if ims:
                vecs.append(l2norm(emb.embed(ims).mean(0)))
        return vecs

    early_vecs = desc_for_tids(sorted(early_tids))
    E = np.stack(early_vecs)
    mu = E.mean(0, keepdims=True)
    Ec = l2norm(E - mu)

    # Pick single-cam GIDs strictly >= 15750 with >=12 embeddings, min purity >= 0.72, and max sim < 0.55 to val/test
    single_extras = []
    for g, ts in sorted(by_g.items()):
        if g in train_gids or g in (175, 272):
            continue
        if any(t.start < 15750 for t in ts):
            continue
        if len({t.camera for t in ts}) != 1:
            continue
        if sum(len(t.embs) for t in ts) < 12 or min(t.purity for t in ts) < 0.72:
            continue
        vecs = desc_for_tids([t.tid for t in ts])
        if not vecs:
            continue
        M_g = l2norm(np.stack(vecs) - mu)
        mx = float((M_g @ Ec.T).max())
        if mx < 0.55:
            single_extras.append(g)
        if len(single_extras) >= 18:
            break

    all_train_gids = train_gids + single_extras
    needed_frames = defaultdict(list)
    cam_to_idx = {c: i for i, c in enumerate(sorted(cams_cache))}
    for g in all_train_gids:
        for t in by_g[g]:
            if g == 314 and t.tid == 1055:
                continue
            emb_mask = t.obs[:, 8] >= 0
            cand = t.obs[emb_mask] if emb_mask.any() else t.obs[::4]
            if len(cand) > 20:
                idx = np.linspace(0, len(cand) - 1, 20, dtype=int)
                cand = cand[idx]
            for r in cand:
                fr = int(r[0])
                box = [float(r[2]), float(r[3]), float(r[4]), float(r[5])]
                if box[3] - box[1] >= 72:
                    needed_frames[t.camera].append((fr, box, g, cam_to_idx[t.camera]))

    manifest = {"identities": {}, "total_images": 0, "multi_cam_ids": len(train_gids), "single_cam_ids": len(single_extras)}
    for cam, items in sorted(needed_frames.items()):
        vp = ROOT / "data/videos" / f"{cam}.mp4"
        cap = cv2.VideoCapture(str(vp))
        by_fr = defaultdict(list)
        for it in items:
            by_fr[it[0]].append(it)
        sorted_frs = sorted(by_fr)
        cur = -1
        for fr in sorted_frs:
            if cur < 0 or fr - cur > 90:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            elif fr > cur:
                for _ in range(fr - cur):
                    cap.grab()
            ok, img = cap.read()
            cur = fr + 1
            if not ok:
                break
            H, W = img.shape[:2]
            for _, box, g, cidx in by_fr[fr]:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                if x2 - x1 < 24 or y2 - y1 < 72:
                    continue
                crop = img[y1:y2, x1:x2]
                gdir = out_dir / f"id_{g:04d}"
                gdir.mkdir(exist_ok=True)
                fname = f"id_{g:04d}_c{cidx}_f{fr:06d}.jpg"
                cv2.imwrite(str(gdir / fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                manifest["identities"].setdefault(str(g), 0)
                manifest["identities"][str(g)] += 1
                manifest["total_images"] += 1
        cap.release()
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    s_val = _rewrite_split(
        ROOT / "data/ground_truth/tune_boxes",
        ROOT / "data/ground_truth/val_clean_25fps",
        VAL_ID_REMAP,
        VAL_BOX_OVERRIDES,
        set(),
        VAL_ADDITIONS,
    )
    s_test = _rewrite_split(
        ROOT / "data/ground_truth/test_boxes",
        ROOT / "data/ground_truth/test_clean_25fps",
        TEST_ID_REMAP,
        TEST_BOX_OVERRIDES,
        TEST_DROP_BOXES,
        TEST_ADDITIONS,
    )
    print("val_clean_25fps :", s_val)
    print("test_clean_25fps:", s_test)
    m = build_reid_train_set()
    print(f"reid_train: {len(m['identities'])} IDs ({m['multi_cam_ids']} multi-cam + {m['single_cam_ids']} single-cam), {m['total_images']} full-res crops")


if __name__ == "__main__":
    main()
