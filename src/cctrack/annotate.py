"""Phase 2 Annotation Workspace, Pre-labeling, Export, and Safe Retrain Benchmarking."""
from __future__ import annotations

import base64
import io
import json
import pickle
import re
import shutil
import threading
import time
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from .config import ROOT, load_config
from .evaluation.gt_io import load_gt_dir
from .trainer import TrainConfig, build_transforms, evaluate_crop_retrieval, resolve_train_device, train_reid

_LOCK = threading.Lock()
_PRELABEL_LOCK = threading.Lock()
_PRELABEL_CACHE: dict[str, Any] = {}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_IMG_EXTS = {".jpg", ".jpeg", ".png"}

_TRAIN_JOB_LOCK = threading.Lock()
_TRAIN_JOB: dict[str, Any] = {
    "state": "idle",        # idle | running | completed | failed
    "stage": "idle",        # idle | exporting | preparing_eval | evaluating_baseline | training | evaluating_test | completed | failed
    "stage_message": "",
    "started_at": None,
    "finished_at": None,
    "epochs": 0,
    "current_epoch": 0,
    "history": [],
    "comparison": None,
    "error": None,
}


def ann_root() -> Path:
    return ROOT / "data" / "annotations"


def _ensure_dirs() -> tuple[Path, Path, Path]:
    base = ann_root()
    imgs = base / "images"
    cache = base / ".cache"
    imgs.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    return base, imgs, cache


def _db_path() -> Path:
    return ann_root() / "annotations.json"


def _versions_path() -> Path:
    return ROOT / "models" / "versions.json"


def _load_db() -> dict[str, Any]:
    _ensure_dirs()
    p = _db_path()
    if p.is_file():
        try:
            data = json.loads(p.read_text())
            if isinstance(data, dict) and "images" in data:
                return data
        except Exception:
            pass
    return {"images": {}}


def _save_db(db: dict[str, Any]) -> None:
    _ensure_dirs()
    tmp = _db_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=2))
    tmp.replace(_db_path())


def _load_versions() -> list[dict[str, Any]]:
    vp = _versions_path()
    if vp.is_file():
        try:
            d = json.loads(vp.read_text())
            if isinstance(d, list):
                return d
        except Exception:
            pass
    # Seed baseline record if finetuned weights already exist
    ft = ROOT / "models" / "osnet_ain_finetuned.pt"
    hist_p = ROOT / "outputs" / "reid_train_history.json"
    if ft.is_file():
        rec: dict[str, Any] = {
            "version": "v1-phase1",
            "created_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(ft.stat().st_mtime)),
            "weights": "models/osnet_ain_finetuned.pt",
            "promoted": True,
            "note": "Phase 1 pure Batch-Hard Triplet checkpoint (R7)",
        }
        if hist_p.is_file():
            try:
                hj = json.loads(hist_p.read_text())
                rec["best_epoch"] = hj.get("best_epoch")
                rec["val_metrics"] = hj.get("best_val")
                rec["dataset"] = hj.get("dataset")
            except Exception:
                pass
        return [rec]
    return []


def _save_versions(items: list[dict[str, Any]]) -> None:
    vp = _versions_path()
    vp.parent.mkdir(parents=True, exist_ok=True)
    vp.write_text(json.dumps(items, indent=2))


def _recompute_item_stats(item: dict[str, Any]) -> dict[str, Any]:
    boxes = item.get("boxes") or []
    confs = [float(b.get("conf", 1.0)) for b in boxes if b.get("conf") is not None]
    item["min_conf"] = round(min(confs), 4) if confs else None
    item["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if item.get("status") not in {"unlabeled", "labeled", "reviewed"}:
        item["status"] = "labeled" if boxes else "unlabeled"
    return item


def _dataset_stats(db: dict[str, Any]) -> dict[str, Any]:
    """Summarize fixed dataset counts, class balance, annotation progress, history & versions."""
    splits: dict[str, Any] = {}
    for sp in ("val_clean_25fps", "test_clean_25fps", "tune_boxes", "test_boxes"):
        d = ROOT / "data" / "ground_truth" / sp
        if d.is_dir():
            cams = [p.stem for p in sorted(d.glob("*.txt"))]
            gt = load_gt_dir(d, cams, 1)
            ids = {int(pid) for cb in gt.values() for pid in cb.ids}
            boxes = sum(len(cb) for cb in gt.values())
            splits[sp] = {"cameras": len(cams), "boxes": boxes, "identities": len(ids)}

    class_counts: list[dict[str, Any]] = []
    train_dir = ROOT / "data" / "datasets" / "reid_train"
    train_imgs = 0
    if train_dir.is_dir():
        for p in sorted(train_dir.iterdir()):
            if p.is_dir():
                n = sum(1 for f in p.iterdir() if f.suffix.lower() in _IMG_EXTS)
                if n > 0:
                    class_counts.append({"label": p.name, "count": n, "source": "reid_train"})
                    train_imgs += n

    ann_imgs = list(db.get("images", {}).values())
    progress = {"total": len(ann_imgs), "unlabeled": 0, "labeled": 0, "reviewed": 0, "boxes": 0}
    ann_id_counts: dict[str, int] = defaultdict(int)
    for im in ann_imgs:
        st = im.get("status", "unlabeled")
        progress[st if st in progress else "unlabeled"] += 1
        for b in im.get("boxes") or []:
            progress["boxes"] += 1
            pid = str(b.get("person_id") or b.get("label") or "person").strip()
            if pid:
                ann_id_counts[pid] += 1

    merged_counts = {c["label"]: c["count"] for c in class_counts}
    for k, v in ann_id_counts.items():
        if k != "person":
            merged_counts[k] = merged_counts.get(k, 0) + v
    balance = [{"label": k, "count": v} for k, v in sorted(merged_counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    hist = {}
    hp = ROOT / "outputs" / "reid_train_history.json"
    if hp.is_file():
        try:
            hist = json.loads(hp.read_text())
        except Exception:
            hist = {}

    return {
        "splits": splits,
        "reid_train": {"identities": len(class_counts), "images": train_imgs},
        "annotation_progress": progress,
        "class_balance": balance[:40],
        "training_history": hist.get("history", []),
        "training_summary": {k: hist.get(k) for k in ("best_epoch", "baseline_val", "best_val", "elapsed_sec", "device") if k in hist},
        "model_versions": _load_versions(),
    }


def _collect_known_ids(db: dict[str, Any]) -> list[str]:
    known_ids: set[str] = set()
    reid_dir = ROOT / "data" / "datasets" / "reid_train"
    if reid_dir.is_dir():
        known_ids.update(p.name for p in reid_dir.iterdir() if p.is_dir())
    for it in db.get("images", {}).values():
        for b in it.get("boxes") or []:
            pid = str(b.get("person_id") or "").strip()
            if pid:
                known_ids.add(pid)
    return sorted(known_ids)


def get_dataset_summary() -> dict[str, Any]:
    with _LOCK:
        db = _load_db()
        return {"known_ids": _collect_known_ids(db), "dataset": _dataset_stats(db)}


def get_workspace_state() -> dict[str, Any]:
    with _LOCK:
        db = _load_db()
        items = list(db["images"].values())
        return {
            "images": items,
            "known_ids": _collect_known_ids(db),
            "dataset": _dataset_stats(db),
            "train_job": get_train_status(),
        }


def upload_images(files: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Decode uploaded data-URL or base64 images, strip EXIF orientation mismatch, and register them."""
    _, imgs_dir, _ = _ensure_dirs()
    added: list[dict[str, Any]] = []
    with _LOCK:
        db = _load_db()
        for entry in files:
            raw_name = Path(str(entry.get("filename", "image.jpg"))).name
            stem = _SAFE_NAME_RE.sub("_", Path(raw_name).stem).strip("._") or "frame"
            ext = Path(raw_name).suffix.lower()
            if ext not in _IMG_EXTS:
                ext = ".jpg"
            payload = str(entry.get("data_url") or entry.get("base64") or "")
            if "," in payload:
                payload = payload.split(",", 1)[1]
            try:
                raw = base64.b64decode(payload)
                with Image.open(io.BytesIO(raw)) as pil_im:
                    pil_im = ImageOps.exif_transpose(pil_im).convert("RGB")
                    w, h = pil_im.size
                    img_id = f"{stem}_{uuid.uuid4().hex[:8]}"
                    fname = f"{img_id}{ext}"
                    out_path = imgs_dir / fname
                    if ext == ".png":
                        pil_im.save(out_path, format="PNG")
                    else:
                        pil_im.save(out_path, format="JPEG", quality=94)
            except Exception:
                continue
            rec = _recompute_item_stats({
                "id": img_id,
                "filename": fname,
                "orig_name": raw_name,
                "width": int(w),
                "height": int(h),
                "status": "unlabeled",
                "boxes": [],
                "source": "upload",
            })
            db["images"][img_id] = rec
            added.append(rec)
        _save_db(db)
    return added


def import_run_frames(store, camera: str | None = None, limit: int = 8, low_conf_first: bool = True) -> list[dict[str, Any]]:
    """Extract unseen low-confidence or uncertain frames across cameras cleanly."""
    _, imgs_dir, _ = _ensure_dirs()
    limit = max(1, min(int(limit), 30))
    with _LOCK:
        db = _load_db()
        existing_tags = {it.get("source_tag") for it in db["images"].values() if it.get("source_tag")}

    by_cam: dict[str, list[tuple[float, str, int, list[tuple]]]] = {}
    for cam, frames_dict in store.frames_by_cam.items():
        if camera and cam != camera:
            continue
        if cam not in store.sources:
            continue
        cam_cands: list[tuple[float, str, int, list[tuple]]] = []
        for fr, rows in frames_dict.items():
            if not rows:
                continue
            tag = f"{store.name}:{cam}:{int(fr)}"
            if tag in existing_tags:
                continue
            confs = [float(b[4]) for b in rows]
            cam_cands.append((min(confs), cam, int(fr), rows))
        cam_cands.sort(key=lambda x: (x[0] if low_conf_first else -x[2], x[2]))
        by_cam[cam] = cam_cands

    # Pick spaced unseen frames round-robin across selected cameras
    picked: list[tuple[float, str, int, list[tuple]]] = []
    seen_cam_fr: dict[str, list[int]] = defaultdict(list)
    for it in existing_tags:
        parts = str(it).split(":")
        if len(parts) == 3 and parts[0] == store.name:
            try:
                seen_cam_fr[parts[1]].append(int(parts[2]))
            except ValueError:
                pass

    cam_names = sorted(by_cam)
    cam_pos = {c: 0 for c in cam_names}
    while len(picked) < limit and cam_names:
        progressed = False
        for cam in list(cam_names):
            lst = by_cam[cam]
            pos = cam_pos[cam]
            chosen = None
            while pos < len(lst):
                cand = lst[pos]
                pos += 1
                fr = cand[2]
                if any(abs(sf - fr) < 20 for sf in seen_cam_fr[cam]):
                    continue
                chosen = cand
                break
            cam_pos[cam] = pos
            if chosen is not None:
                picked.append(chosen)
                seen_cam_fr[cam].append(chosen[2])
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break

    # Decode in ascending frame order per camera for fast, accurate seeking
    picked.sort(key=lambda x: (x[1], x[2]))
    added: list[dict[str, Any]] = []
    caps: dict[str, cv2.VideoCapture] = {}
    decoded: list[tuple[str, int, list[tuple], np.ndarray]] = []
    try:
        for _, cam, fr, rows in picked:
            if cam not in caps:
                caps[cam] = cv2.VideoCapture(str(store.sources[cam]))
            cap = caps[cam]
            if not cap.isOpened():
                continue
            total_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_fr = min(max(0, fr), total_fr - 1) if total_fr > 0 else max(0, fr)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_fr)
            ok, frame = cap.read()
            if ok and frame is not None:
                decoded.append((cam, fr, rows, frame))
    finally:
        for cap in caps.values():
            cap.release()

    with _LOCK:
        db = _load_db()
        existing_tags = {it.get("source_tag") for it in db["images"].values() if it.get("source_tag")}
        for cam, fr, rows, frame in decoded:
            tag = f"{store.name}:{cam}:{fr}"
            if tag in existing_tags:
                continue
            h, w = frame.shape[:2]
            img_id = f"{cam}_f{fr:06d}_{uuid.uuid4().hex[:6]}"
            fname = f"{img_id}.jpg"
            cv2.imwrite(str(imgs_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            boxes = [{
                "id": uuid.uuid4().hex[:8],
                "x1": round(float(b[0]), 1),
                "y1": round(float(b[1]), 1),
                "x2": round(float(b[2]), 1),
                "y2": round(float(b[3]), 1),
                "label": "person",
                "person_id": f"id_G{int(b[5]):04d}",
                "conf": round(float(b[4]), 4),
                "source": "model",
            } for b in rows]
            rec = _recompute_item_stats({
                "id": img_id,
                "filename": fname,
                "orig_name": f"{cam}_f{fr:06d}.jpg",
                "camera": cam,
                "frame": int(fr),
                "width": int(w),
                "height": int(h),
                "status": "unlabeled",
                "boxes": boxes,
                "source": "run_import",
                "source_tag": tag,
            })
            db["images"][img_id] = rec
            added.append(rec)
        if added:
            _save_db(db)
    return added


def get_image_file(image_id: str) -> Path:
    _, imgs_dir, _ = _ensure_dirs()
    with _LOCK:
        db = _load_db()
        rec = db["images"].get(image_id)
        if not rec:
            raise FileNotFoundError(f"Unknown annotation image: {image_id}")
        target = (imgs_dir / Path(rec["filename"]).name).resolve()
        if target.parent != imgs_dir.resolve() or not target.is_file():
            raise FileNotFoundError(f"Image file missing on disk: {rec['filename']}")
        return target


def save_image_annotations(image_id: str, boxes: list[dict[str, Any]], status: str) -> dict[str, Any]:
    with _LOCK:
        db = _load_db()
        rec = db["images"].get(image_id)
        if not rec:
            raise FileNotFoundError(f"Unknown annotation image: {image_id}")
        clean_boxes = []
        W, H = float(rec["width"]), float(rec["height"])
        for b in boxes:
            x1 = max(0.0, min(W, float(b["x1"])))
            y1 = max(0.0, min(H, float(b["y1"])))
            x2 = max(0.0, min(W, float(b["x2"])))
            y2 = max(0.0, min(H, float(b["y2"])))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            clean_boxes.append({
                "id": str(b.get("id") or uuid.uuid4().hex[:8]),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "label": str(b.get("label") or "person").strip()[:40],
                "person_id": str(b.get("person_id") or "").strip()[:40],
                "conf": round(float(b.get("conf", 1.0)), 4),
                "source": str(b.get("source") or "human"),
            })
        rec["boxes"] = clean_boxes
        rec["status"] = status if status in {"unlabeled", "labeled", "reviewed"} else "labeled"
        _recompute_item_stats(rec)
        _save_db(db)
        return rec


def batch_update_status(image_ids: list[str], status: str) -> list[dict[str, Any]]:
    """Update workflow status (unlabeled | labeled | reviewed) for multiple workspace images."""
    target_status = status if status in {"unlabeled", "labeled", "reviewed"} else "labeled"
    updated: list[dict[str, Any]] = []
    with _LOCK:
        db = _load_db()
        for iid in image_ids:
            rec = db["images"].get(str(iid))
            if not rec:
                continue
            rec["status"] = target_status
            _recompute_item_stats(rec)
            updated.append(rec)
        if updated:
            _save_db(db)
    return updated


def delete_annotation_image(image_id: str) -> None:
    _, imgs_dir, _ = _ensure_dirs()
    with _LOCK:
        db = _load_db()
        rec = db["images"].pop(image_id, None)
        if not rec:
            raise FileNotFoundError(f"Unknown annotation image: {image_id}")
        p = (imgs_dir / Path(rec["filename"]).name).resolve()
        if p.parent == imgs_dir.resolve() and p.is_file():
            p.unlink()
        _save_db(db)


def _box_iou_xyxy(a: dict[str, Any], b: dict[str, Any]) -> float:
    ix1 = max(float(a["x1"]), float(b["x1"]))
    iy1 = max(float(a["y1"]), float(b["y1"]))
    ix2 = min(float(a["x2"]), float(b["x2"]))
    iy2 = min(float(a["y2"]), float(b["y2"]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (float(a["x2"]) - float(a["x1"])) * (float(a["y2"]) - float(a["y1"])))
    ab = max(1e-6, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
    return float(inter / max(aa + ab - inter, 1e-6))


def _clear_prelabel_cache() -> None:
    with _PRELABEL_LOCK:
        _PRELABEL_CACHE.clear()


def _get_prelabel_models(cfg, match_reid: bool):
    from ultralytics import YOLO
    from .reid import TorchReIDEmbedder, l2norm, resolve_device

    det_w = ROOT / str(cfg.detector.weights)
    det_path = str(det_w if det_w.is_file() else cfg.detector.weights)
    det_mtime = int(det_w.stat().st_mtime) if det_w.is_file() else 0
    det_dev = resolve_device(cfg.detector.device)
    det_key = (det_path, det_mtime, det_dev)

    if _PRELABEL_CACHE.get("det_key") != det_key:
        _PRELABEL_CACHE["yolo"] = YOLO(det_path)
        _PRELABEL_CACHE["det_key"] = det_key
        _PRELABEL_CACHE["det_dev"] = det_dev
    yolo = _PRELABEL_CACHE["yolo"]

    embedder = None
    ref_vecs, ref_mu, ref_names = None, None, []
    if match_reid:
        reid_w = ROOT / str(cfg.reid.weights)
        if reid_w.is_file():
            reid_key = (str(reid_w), int(reid_w.stat().st_mtime), int(reid_w.stat().st_size), str(cfg.reid.get("feature_mode", "default")))
            if _PRELABEL_CACHE.get("reid_key") != reid_key:
                _PRELABEL_CACHE["embedder"] = TorchReIDEmbedder(
                    cfg.reid.model_name, reid_w,
                    device=resolve_device(cfg.reid.device), half=False, flip_tta=True,
                    feature_mode=str(cfg.reid.get("feature_mode", "default")),
                )
                _PRELABEL_CACHE["reid_key"] = reid_key
                _PRELABEL_CACHE.pop("gal_key", None)
            embedder = _PRELABEL_CACHE["embedder"]

            train_dir = ROOT / "data" / "datasets" / "reid_train"
            gal_count = sum(1 for _ in train_dir.rglob("*.jpg")) if train_dir.is_dir() else 0
            gal_key = (_PRELABEL_CACHE.get("reid_key"), str(train_dir), gal_count)
            if _PRELABEL_CACHE.get("gal_key") != gal_key:
                protos = []
                names = []
                if train_dir.is_dir():
                    for id_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
                        sample_paths = sorted(p for p in id_dir.iterdir() if p.suffix.lower() in _IMG_EXTS)[:6]
                        ims = [cv2.imread(str(p)) for p in sample_paths]
                        ims = [im for im in ims if im is not None]
                        if ims:
                            protos.append(l2norm(embedder.embed(ims).mean(axis=0)))
                            names.append(id_dir.name)
                if protos:
                    raw = np.stack(protos, axis=0).astype(np.float64)
                    mu = raw.mean(axis=0)
                    centered = l2norm(raw - mu) if len(raw) >= 4 else raw
                    _PRELABEL_CACHE["ref_vecs"] = centered
                    _PRELABEL_CACHE["ref_mu"] = mu if len(raw) >= 4 else None
                    _PRELABEL_CACHE["ref_names"] = names
                else:
                    _PRELABEL_CACHE["ref_vecs"] = None
                    _PRELABEL_CACHE["ref_mu"] = None
                    _PRELABEL_CACHE["ref_names"] = []
                _PRELABEL_CACHE["gal_key"] = gal_key
            ref_vecs = _PRELABEL_CACHE.get("ref_vecs")
            ref_mu = _PRELABEL_CACHE.get("ref_mu")
            ref_names = _PRELABEL_CACHE.get("ref_names", [])
    return yolo, _PRELABEL_CACHE["det_dev"], embedder, ref_vecs, ref_mu, ref_names


def prelabel_images(image_ids: list[str] | None = None, match_reid: bool = True,
                    conf_thresh: float | None = None, replace_human: bool = False) -> list[dict[str, Any]]:
    """Run local YOLO11 detector (+ optional 1-to-1 Re-ID prototype matching) preserving human edits."""
    from .reid import l2norm

    _, imgs_dir, _ = _ensure_dirs()
    with _LOCK:
        db = _load_db()
        if image_ids:
            targets = [dict(db["images"][iid]) for iid in image_ids if iid in db["images"]]
        else:
            targets = [dict(it) for it in db["images"].values() if it.get("status") == "unlabeled"]
    if not targets:
        return []

    cfg = load_config(None)
    det_conf = min(0.20, float(cfg.detector.conf)) if conf_thresh is None else max(0.10, min(0.80, float(conf_thresh)))
    updated: list[dict[str, Any]] = []

    with _PRELABEL_LOCK:
        yolo, det_dev, embedder, ref_vecs, ref_mu, ref_names = _get_prelabel_models(cfg, match_reid)
        for rec in targets:
            img_path = imgs_dir / Path(rec["filename"]).name
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            res = yolo.predict(
                frame, imgsz=int(cfg.detector.imgsz), conf=det_conf,
                iou=float(cfg.detector.iou), classes=[0], device=det_dev, verbose=False,
            )[0]
            det_boxes = []
            if len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                crops, crop_idx = [], []
                H, W = frame.shape[:2]
                for idx, (box, cf) in enumerate(zip(xyxy, confs)):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    det_boxes.append({
                        "id": uuid.uuid4().hex[:8],
                        "x1": round(x1, 1), "y1": round(y1, 1),
                        "x2": round(x2, 1), "y2": round(y2, 1),
                        "label": "person", "person_id": "", "conf": round(float(cf), 4), "source": "model",
                    })
                    if embedder is not None and ref_vecs is not None and (y2 - y1) >= 40 and (x2 - x1) >= 16:
                        crop = frame[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
                        if crop.size > 0:
                            crops.append(crop)
                            crop_idx.append(idx)
                if crops and embedder is not None and ref_vecs is not None:
                    q_raw = embedder.embed(crops).astype(np.float64)
                    q_vecs = l2norm(q_raw - ref_mu) if ref_mu is not None else q_raw
                    sims = q_vecs @ ref_vecs.T
                    # 1-to-1 optimal assignment inside this frame + strict margin threshold
                    cost = -sims
                    ri, ci = linear_sum_assignment(cost)
                    min_sim = 0.48 if ref_mu is not None else 0.62
                    for r_pos, ref_i in zip(ri, ci):
                        score = float(sims[r_pos, ref_i])
                        row_sorted = np.sort(sims[r_pos])
                        margin = score - float(row_sorted[-2]) if len(row_sorted) >= 2 else 1.0
                        if score >= min_sim and margin >= 0.03:
                            det_boxes[crop_idx[r_pos]]["person_id"] = ref_names[ref_i]

            with _LOCK:
                db = _load_db()
                live = db["images"].get(rec["id"])
                if live is not None:
                    kept_human = [] if replace_human else [b for b in (live.get("boxes") or []) if b.get("source") == "human"]
                    if kept_human:
                        merged = list(kept_human)
                        for dbx in det_boxes:
                            if all(_box_iou_xyxy(dbx, hb) < 0.45 for hb in kept_human):
                                merged.append(dbx)
                        live["boxes"] = merged
                        if live.get("status") not in {"labeled", "reviewed"}:
                            live["status"] = "labeled"
                    else:
                        live["boxes"] = det_boxes
                        if live.get("status") not in {"labeled", "reviewed"}:
                            live["status"] = "unlabeled"
                    _recompute_item_stats(live)
                    _save_db(db)
                    updated.append(live)
    return updated


def _cam_index_for_item(item: dict[str, Any], known_cams: list[str]) -> int:
    cam = str(item.get("camera") or "").strip()
    if not cam:
        stem = str(item.get("id") or "")
        m = re.match(r"^(.*?)_f\d+_", stem)
        if m:
            cam = m.group(1)
    if cam:
        if cam not in known_cams:
            known_cams.append(cam)
        return known_cams.index(cam)
    return 0


def export_dataset(fmt: str = "reid") -> dict[str, Any]:
    """Export labeled/reviewed workspace annotations to training-ready Re-ID or YOLO format."""
    _, imgs_dir, _ = _ensure_dirs()
    with _LOCK:
        db = _load_db()
        items = [it for it in db["images"].values() if it.get("status") in {"labeled", "reviewed"} and it.get("boxes")]

    if fmt == "reid":
        out_dir = ROOT / "data" / "datasets" / "reid_annotated"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        known_cams: list[str] = ["bullpen_camera_1", "bullpen_camera_2", "entrance_camera_1", "entrance_camera_2"]
        n_crops = 0
        ids = set()
        for it in items:
            frame = cv2.imread(str(imgs_dir / Path(it["filename"]).name))
            if frame is None:
                continue
            cam_idx = _cam_index_for_item(it, known_cams)
            H, W = frame.shape[:2]
            for bidx, b in enumerate(it["boxes"]):
                pid = str(b.get("person_id") or "").strip()
                if not pid or pid == "person":
                    continue
                safe_pid = _SAFE_NAME_RE.sub("_", pid)
                x1, y1 = max(0, int(round(b["x1"]))), max(0, int(round(b["y1"])))
                x2, y2 = min(W, int(round(b["x2"]))), min(H, int(round(b["y2"])))
                if x2 - x1 < 16 or y2 - y1 < 32:
                    continue
                d = out_dir / safe_pid
                d.mkdir(exist_ok=True)
                # Include _c<cam_idx>_ so trainer PKBatchSampler detects distinct cameras
                cv2.imwrite(
                    str(d / f"{safe_pid}_c{cam_idx}_{it['id']}_{bidx:02d}.jpg"),
                    frame[y1:y2, x1:x2],
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                n_crops += 1
                ids.add(safe_pid)
        return {"format": "reid", "path": str(out_dir.relative_to(ROOT)), "identities": len(ids), "crops": n_crops}

    if fmt == "yolo":
        out_dir = ROOT / "data" / "datasets" / "yolo_annotated"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / "labels").mkdir(parents=True, exist_ok=True)
        # Keep class 0 = person; append any extra custom class tags cleanly
        labels_found = {
            str(b.get("label") or "person").strip() or "person"
            for it in items for b in it.get("boxes", [])
        }
        class_list = ["person"] + sorted(labels_found - {"person"})
        cls_to_id = {c: i for i, c in enumerate(class_list)}
        n_imgs, n_boxes = 0, 0
        for it in items:
            src = imgs_dir / Path(it["filename"]).name
            if not src.is_file():
                continue
            shutil.copy2(src, out_dir / "images" / src.name)
            W, H = max(float(it["width"]), 1.0), max(float(it["height"]), 1.0)
            lines = []
            for b in it["boxes"]:
                lbl = str(b.get("label") or "person").strip() or "person"
                cid = cls_to_id.get(lbl, 0)
                bw = max(0.0, (b["x2"] - b["x1"]) / W)
                bh = max(0.0, (b["y2"] - b["y1"]) / H)
                cx = max(0.0, min(1.0, (b["x1"] + b["x2"]) / (2.0 * W)))
                cy = max(0.0, min(1.0, (b["y1"] + b["y2"]) / (2.0 * H)))
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                n_boxes += 1
            (out_dir / "labels" / f"{src.stem}.txt").write_text("".join(lines))
            n_imgs += 1
        names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(class_list))
        (out_dir / "data.yaml").write_text(f"path: .\ntrain: images\nval: images\nnames:\n{names_yaml}\n")
        return {"format": "yolo", "path": str(out_dir.relative_to(ROOT)), "images": n_imgs, "boxes": n_boxes, "classes": class_list}

    raise ValueError(f"Unsupported export format: {fmt}")


def build_export_zip(fmt: str = "yolo") -> bytes:
    """Export annotations cleanly and return an in-memory ZIP archive."""
    meta = export_dataset(fmt)
    if (fmt == "reid" and meta.get("crops", 0) == 0) or (fmt == "yolo" and meta.get("images", 0) == 0):
        raise ValueError(f"No labeled or reviewed boxes ready for {fmt.upper()} export.")
    out_dir = ROOT / meta["path"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(out_dir)))
    return buf.getvalue()


def _gt_crops_for_split(split_name: str, cache_file: Path) -> list[tuple[np.ndarray, int, int, int]]:
    if cache_file.is_file():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    gt_dir = ROOT / "data" / "ground_truth" / split_name
    vdir = ROOT / "data" / "videos"
    if not gt_dir.is_dir() or not vdir.is_dir():
        return []
    cams = [p.stem for p in sorted(gt_dir.glob("*.txt"))]
    gt = load_gt_dir(gt_dir, cams, 1)
    items: list[tuple[np.ndarray, int, int, int]] = []
    for ci, cam in enumerate(cams):
        vp = vdir / f"{cam}.mp4"
        if not vp.is_file():
            continue
        cap = cv2.VideoCapture(str(vp))
        by_fr: dict[int, list[tuple[np.ndarray, int]]] = defaultdict(list)
        for fr, bx, pid in zip(gt[cam].frames, gt[cam].boxes, gt[cam].ids):
            by_fr[int(fr)].append((bx, int(pid)))
        for fr in sorted(by_fr):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
            ok, img = cap.read()
            if not ok or img is None:
                continue
            H, W = img.shape[:2]
            for bx, pid in by_fr[fr]:
                x1, y1, x2, y2 = [int(round(v)) for v in bx]
                crop = img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)].copy()
                if crop.size > 0:
                    items.append((crop, pid, ci, fr))
        cap.release()
    if items:
        with open(cache_file, "wb") as f:
            pickle.dump(items, f, protocol=pickle.HIGHEST_PROTOCOL)
    return items


def _eval_weights_on_split(weights_path: Path, model_name: str, val_items: list) -> dict[str, Any]:
    import torchreid

    if not val_items or not weights_path.is_file():
        return {}
    dev = resolve_train_device("auto")
    model = torchreid.models.build_model(name=model_name, num_classes=1041, loss="softmax", pretrained=False)
    torchreid.utils.load_pretrained_weights(model, str(weights_path))
    model.to(dev)
    _, eval_tf = build_transforms((256, 128), "strong")
    return evaluate_crop_retrieval(model, val_items, eval_tf, dev)


def _prepare_combined_train_dir(dst: Path) -> int:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for src_name in ("reid_train", "reid_annotated"):
        src = ROOT / "data" / "datasets" / src_name
        if not src.is_dir():
            continue
        for id_dir in sorted(p for p in src.iterdir() if p.is_dir()):
            imgs = sorted(f for f in id_dir.iterdir() if f.suffix.lower() in _IMG_EXTS)
            if not imgs:
                continue
            td = dst / id_dir.name
            td.mkdir(exist_ok=True)
            for f in imgs:
                shutil.copy2(f, td / f.name)
    return sum(1 for d in dst.iterdir() if d.is_dir())


def _composite_score(m: dict[str, Any]) -> float:
    return 0.5 * float(m.get("proto_mAP", 0.0)) + 0.5 * float(m.get("crop_mAP", 0.0))


def start_retraining(epochs: int = 12, lr: float = 1.5e-5) -> dict[str, Any]:
    """Launch background Re-ID retraining and compare new checkpoint vs active model on held-out test."""
    with _TRAIN_JOB_LOCK:
        if _TRAIN_JOB["state"] == "running":
            return dict(_TRAIN_JOB)
        _TRAIN_JOB.update({
            "state": "running",
            "stage": "exporting",
            "stage_message": "Exporting reviewed Re-ID crops...",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
            "epochs": int(epochs),
            "current_epoch": 0,
            "history": [],
            "comparison": None,
            "error": None,
        })

    def _set_stage(stage: str, msg: str) -> None:
        with _TRAIN_JOB_LOCK:
            _TRAIN_JOB["stage"] = stage
            _TRAIN_JOB["stage_message"] = msg

    def _worker() -> None:
        try:
            _, _, cache = _ensure_dirs()
            export_dataset("reid")
            combined = cache / "reid_combined"
            n_ids = _prepare_combined_train_dir(combined)
            if n_ids < 2:
                raise RuntimeError("Need at least 2 labeled person identities before retraining.")

            _set_stage("preparing_eval", "Loading validation and held-out test crops...")
            val_items = _gt_crops_for_split("val_clean_25fps", cache / "val_gt_crops.pkl")
            test_items = _gt_crops_for_split("test_clean_25fps", cache / "test_gt_crops.pkl")

            prod_w = ROOT / "models" / "osnet_ain_finetuned.pt"
            base_w = prod_w if prod_w.is_file() else (ROOT / "models" / "osnet_ain_x1_0_msmt17.pt")
            ver_tag = f"v{time.strftime('%Y%m%d_%H%M%S')}"
            cand_w = ROOT / "models" / "versions" / f"osnet_ain_{ver_tag}.pt"
            cand_w.parent.mkdir(parents=True, exist_ok=True)

            n_imgs = sum(1 for _ in combined.rglob("*.jpg")) + sum(1 for _ in combined.rglob("*.png"))
            steps_ep = max(12, min(40, max(1, n_imgs // 16)))

            tcfg = TrainConfig(
                train_dir=str(combined),
                init_weights=str(base_w),
                output_weights=str(cand_w),
                log_path=str(ROOT / "outputs" / f"reid_train_{ver_tag}.json"),
                epochs=max(1, min(int(epochs), 40)),
                patience=5,
                steps_per_epoch=steps_ep,
                lr=float(lr),
                head_lr_mult=2.0,
                freeze_stages=3,
                aug_mode="strong",
                class_weight_power=0.5,
                ce_weight=0.0,
                triplet_weight=1.0,
            )

            _set_stage("evaluating_baseline", "Benchmarking baseline model & starting Epoch 1...")

            def _on_ep(row: dict) -> None:
                with _TRAIN_JOB_LOCK:
                    _TRAIN_JOB["stage"] = "training"
                    _TRAIN_JOB["stage_message"] = f"Training epoch {row['epoch']}/{tcfg.epochs} (loss {row['loss']})"
                    _TRAIN_JOB["current_epoch"] = int(row["epoch"])
                    _TRAIN_JOB["history"].append(row)

            try:
                res = train_reid(tcfg, val_items=val_items or None, progress_cb=_on_ep)
            except RuntimeError as rt_err:
                if "mps" in str(rt_err).lower():
                    tcfg.device = "cpu"
                    res = train_reid(tcfg, val_items=val_items or None, progress_cb=_on_ep)
                else:
                    raise

            _set_stage("evaluating_test", "Comparing new checkpoint against baseline on held-out Test...")
            old_test = _eval_weights_on_split(base_w, "osnet_ain_x1_0", test_items) if test_items else res.get("baseline_val", {})
            new_test = _eval_weights_on_split(cand_w, "osnet_ain_x1_0", test_items) if test_items else res.get("best_val", {})
            old_sc = _composite_score(old_test)
            new_sc = _composite_score(new_test)
            promoted = bool(new_sc > old_sc)

            if promoted:
                shutil.copy2(cand_w, prod_w)
                shutil.copy2(tcfg.log_path, ROOT / "outputs" / "reid_train_history.json")
                _clear_prelabel_cache()

            comp = {
                "split": "test_clean_25fps" if test_items else "val",
                "old_score": round(old_sc, 4),
                "new_score": round(new_sc, 4),
                "old_metrics": old_test,
                "new_metrics": new_test,
                "promoted": promoted,
                "candidate_weights": str(cand_w.relative_to(ROOT)),
            }
            versions = _load_versions()
            versions.append({
                "version": ver_tag,
                "created_at": time.strftime("%Y-%m-%d %H:%M"),
                "weights": str(cand_w.relative_to(ROOT)),
                "promoted": promoted,
                "best_epoch": res.get("best_epoch"),
                "val_metrics": res.get("best_val"),
                "test_metrics": new_test,
                "dataset": res.get("dataset"),
                "note": "Promoted automatically (beat held-out baseline)" if promoted else "Kept existing production weights (did not beat held-out baseline)",
            })
            _save_versions(versions)

            with _TRAIN_JOB_LOCK:
                _TRAIN_JOB.update({
                    "state": "completed",
                    "stage": "completed",
                    "stage_message": "Benchmark complete.",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "comparison": comp,
                })
        except Exception as e:
            with _TRAIN_JOB_LOCK:
                _TRAIN_JOB.update({
                    "state": "failed",
                    "stage": "failed",
                    "stage_message": str(e),
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "error": str(e),
                })

    threading.Thread(target=_worker, daemon=True).start()
    return dict(_TRAIN_JOB)


def get_train_status() -> dict[str, Any]:
    with _TRAIN_JOB_LOCK:
        return json.loads(json.dumps(_TRAIN_JOB))
