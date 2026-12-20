"""End-to-end orchestration: videos -> tracklets -> global identities -> outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np

from .association import associate
from .config import resolve_path, run_dir
from .extract import CACHE_VERSION, CameraData, extract_camera, load_camera, save_camera
from .tracklets import Tracklet, build_tracklets

log = logging.getLogger("cctrack.pipeline")


def discover_videos(cfg) -> dict[str, Path]:
    d = resolve_path(cfg.project.videos_dir)
    exts = {e.lower() for e in cfg.project.video_extensions}
    vids = sorted(p for p in d.iterdir() if p.suffix.lower() in exts) if d.exists() else []
    if not vids:
        raise FileNotFoundError(
            f"No videos found in {d}. Put your footage there (extensions: {sorted(exts)}) or set project.videos_dir.")
    names = {}
    for p in vids:
        names[p.stem] = p
    return names


def _file_sig(path_str: str | None) -> dict | None:
    if not path_str:
        return None
    p = resolve_path(path_str)
    if p.is_file():
        st = p.stat()
        return {"path": p.name, "size": st.st_size, "mtime": int(st.st_mtime)}
    return {"path": str(path_str)}


def _signature(cfg, video_path: Path | None = None) -> str:
    keys = {k: cfg[k] for k in ("detector", "tracker", "reid", "quality")} | {
        "cache_version": CACHE_VERSION,
        "weight_sigs": {
            "detector": _file_sig(cfg.detector.get("weights")),
            "reid_pt": _file_sig(cfg.reid.get("weights")),
            "reid_onnx": _file_sig(cfg.reid.get("onnx_path")),
        },
    }
    if video_path is not None and video_path.exists():
        st = video_path.stat()
        keys["video_sig"] = {"size": st.st_size, "mtime": int(st.st_mtime)}
    return hashlib.md5(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:12]


def get_camera_data(cfg, videos: dict[str, Path], rdir: Path, force: bool = False) -> dict[str, CameraData]:
    cache = rdir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, CameraData] = {}
    embedder = None
    for cam, vp in videos.items():
        sig = _signature(cfg, vp)
        pkl, sigf = cache / f"{cam}.pkl", cache / f"{cam}.sig"
        fresh = pkl.exists() and sigf.exists() and sigf.read_text() == sig and not force
        if fresh:
            log.info("[%s] using cached extraction (%s)", cam, pkl)
            out[cam] = load_camera(pkl)
            continue
        if pkl.exists() and not force:
            log.warning("[%s] cache was made with a different detector/tracker/reid/quality config -> re-extracting", cam)
        if embedder is None:
            from .reid import build_embedder
            embedder = build_embedder(cfg.reid)
        t0 = time.time()
        cd = extract_camera(cfg, vp, cam, embedder, rdir / "work")
        save_camera(cd, pkl)
        sigf.write_text(sig)
        log.info("[%s] extraction took %.1fs", cam, time.time() - t0)
        out[cam] = cd
    return out


def write_outputs(cfg, cams: dict[str, CameraData], tracklets: list[Tracklet], gids: np.ndarray,
                  info: dict, rdir: Path) -> dict:
    # ---- tracks.csv : one row per detection --------------------------------------------------
    with open(rdir / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "frame", "time_sec", "local_id", "tracklet_id", "global_id",
                    "x1", "y1", "x2", "y2", "conf"])
        for t, g in zip(tracklets, gids):
            fps = cams[t.camera].meta["fps"]
            for r in t.obs:
                w.writerow([t.camera, int(r[0]), f"{r[0] / fps:.3f}", t.local_id, t.tid, int(g),
                            f"{r[2]:.1f}", f"{r[3]:.1f}", f"{r[4]:.1f}", f"{r[5]:.1f}", f"{r[6]:.3f}"])
    # ---- MOT-format per camera (1-based frames, id = global id) ------------------------------
    (rdir / "mot").mkdir(exist_ok=True)
    for cam in cams:
        rows = []
        for t, g in zip(tracklets, gids):
            if t.camera == cam:
                for r in t.obs:
                    rows.append((int(r[0]) + 1, int(g), r[2], r[3], r[4] - r[2], r[5] - r[3], r[6]))
        rows.sort()
        with open(rdir / "mot" / f"{cam}.txt", "w") as f:
            for fr, g, x, y, w_, h, c in rows:
                f.write(f"{fr},{g},{x:.1f},{y:.1f},{w_:.1f},{h:.1f},{c:.3f},1,1\n")
    # ---- tracklets.csv -----------------------------------------------------------------------
    with open(rdir / "tracklets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tracklet_id", "camera", "local_id", "segment", "start_frame", "end_frame", "n_obs",
                    "n_embeddings", "mean_quality", "global_id", "purity", "confidence"])
        for t, g in zip(tracklets, gids):
            w.writerow([t.tid, t.camera, t.local_id, t.seg, t.start, t.end, t.n, len(t.embs),
                        f"{t.mean_quality:.3f}", int(g), f"{t.purity:.3f}", t.confidence])
    with open(rdir / "tracklets.pkl", "wb") as f:
        pickle.dump(tracklets, f, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez_compressed(rdir / "similarity.npz", S=info["S"], gids=gids,
                        tracklet_ids=np.array([t.tid for t in tracklets]))
    # ---- summary -----------------------------------------------------------------------------
    ids = sorted(set(gids.tolist()))
    per_id = {}
    for g in ids:
        ts = [t for t, gg in zip(tracklets, gids) if gg == g]
        per_id[g] = dict(cameras=sorted({t.camera for t in ts}), tracklets=len(ts),
                         detections=int(sum(t.n for t in ts)))
    summary = dict(
        run=cfg.project.run_name, cameras=list(cams), n_tracklets=len(tracklets), n_identities=len(ids),
        n_identities_multi_camera=sum(1 for v in per_id.values() if len(v["cameras"]) > 1),
        n_orphan_tracklets=len(info.get("orphans", [])),
        confidence_tiers=info.get("tiers", {}),
        n_uncertain_pairs=len(info.get("uncertain_pairs", [])),
        uncertain_pairs=info.get("uncertain_pairs", [])[:200],
        identities=per_id,
        config=dict(association=cfg.association, reid=dict(cfg.reid), tracklets=cfg.tracklets),
    )
    with open(rdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return summary


def run_pipeline(cfg, force_extract: bool = False, render: bool | None = None) -> dict:
    rdir = run_dir(cfg)
    videos = discover_videos(cfg)
    log.info("Cameras: %s", ", ".join(videos))
    cams = get_camera_data(cfg, videos, rdir, force_extract)
    tracklets = build_tracklets(cfg, cams)
    if not tracklets:
        raise RuntimeError("No tracklets were produced (no people detected, or all tracks shorter than tracklets.min_frames).")
    log.info("%d tracklets (%d with embeddings)", len(tracklets), sum(t.has_embedding for t in tracklets))
    gids, info = associate(cfg, tracklets)
    summary = write_outputs(cfg, cams, tracklets, gids, info, rdir)
    log.info("=> %d global identities (%d seen in more than one camera)",
             summary["n_identities"], summary["n_identities_multi_camera"])
    if render is None:
        render = bool(cfg.output.render_videos)
    if render:
        from .render import render_all
        render_all(cfg, cams, tracklets, gids, rdir)
    return summary
