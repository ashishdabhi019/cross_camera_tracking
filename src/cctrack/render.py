"""Demo outputs: annotated videos, multi-camera mosaic, identity galleries, timeline, HTML report."""
from __future__ import annotations

import colorsys
import html
import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .extract import CameraData  # noqa: E402
from .tracklets import Tracklet  # noqa: E402

log = logging.getLogger("cctrack.render")


def color_for(gid: int) -> tuple[int, int, int]:
    """Deterministic, well separated BGR colour per identity."""
    h = (gid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def _draw(frame: np.ndarray, rows: list, cam: str, fidx: int) -> None:
    for gid, x1, y1, x2, y2, local in rows:
        col = color_for(gid)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, col, 2)
        label = f"G{gid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 8), (p1[0] + tw + 6, p1[1]), col, -1)
        cv2.putText(frame, label, (p1[0] + 3, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    text = f"{cam}  f{fidx}  ids:{len(rows)}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (0, 0), (tw + 16, th + 14), (30, 30, 30), -1)
    cv2.putText(frame, text, (8, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def _rows_by_frame(tracklets: list[Tracklet], gids: np.ndarray) -> dict[str, dict[int, list]]:
    out: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for t, g in zip(tracklets, gids):
        for r in t.obs:
            out[t.camera][int(r[0])].append((int(g), r[2], r[3], r[4], r[5], t.local_id))
    return out


def render_videos(cfg, cams: dict[str, CameraData], tracklets, gids, rdir: Path) -> None:
    rows = _rows_by_frame(tracklets, gids)
    out_dir = rdir / "annotated"
    out_dir.mkdir(exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*cfg.output.video_codec)
    caps, writers, strides = {}, {}, {}
    for cam, cd in cams.items():
        caps[cam] = cv2.VideoCapture(cd.video_path)
        m = cd.meta
        writers[cam] = cv2.VideoWriter(str(out_dir / f"{cam}.mp4"), fourcc, m["fps"], (m["width"], m["height"]))
        strides[cam] = max(cd.stride, 1)

    mh = int(cfg.output.mosaic_height)
    do_mosaic = bool(cfg.output.render_mosaic) and len(cams) > 1
    mosaic_w = None
    mosaic_writer = None
    last = {c: (-10**9, []) for c in cams}
    alive = set(cams)
    f = 0
    while alive:
        tiles = []
        for cam in cams:
            ok, frame = (False, None)
            if cam in alive:
                ok, frame = caps[cam].read()
                if not ok:
                    alive.discard(cam)
            if ok:
                r = rows[cam].get(f)
                if r is not None:
                    last[cam] = (f, r)
                elif f - last[cam][0] < strides[cam]:
                    r = last[cam][1]
                else:
                    r = []
                _draw(frame, r, cam, f)
                writers[cam].write(frame)
                tiles.append(cv2.resize(frame, (int(frame.shape[1] * mh / frame.shape[0]), mh)))
            else:
                tiles.append(None)
        if not alive:
            break
        if do_mosaic:
            ref_w = next(t.shape[1] for t in tiles if t is not None)
            tiles = [t if t is not None else np.zeros((mh, ref_w, 3), np.uint8) for t in tiles]
            cols = min(len(tiles), 3)
            grid_rows = []
            for i in range(0, len(tiles), cols):
                rr = tiles[i:i + cols]
                while len(rr) < cols:
                    rr.append(np.zeros_like(tiles[0]))
                widths = [x.shape[1] for x in rr]
                grid_rows.append(np.concatenate([cv2.resize(x, (max(widths), mh)) for x in rr], axis=1))
            mosaic = np.concatenate(grid_rows, axis=0)
            if mosaic_writer is None:
                mosaic_w = mosaic.shape[1]
                fps0 = next(iter(cams.values())).meta["fps"]
                mosaic_writer = cv2.VideoWriter(str(rdir / "mosaic.mp4"), fourcc, fps0, (mosaic_w, mosaic.shape[0]))
            mosaic_writer.write(mosaic)
        f += 1
    for cam in cams:
        caps[cam].release()
        writers[cam].release()
    if mosaic_writer is not None:
        mosaic_writer.release()


def _decode(b: bytes) -> np.ndarray | None:
    if not b:
        return None
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def render_gallery(cfg, tracklets, gids, rdir: Path) -> None:
    out_dir = rdir / "gallery"
    out_dir.mkdir(exist_ok=True)
    n_max = int(cfg.output.gallery_per_identity)
    for g in sorted(set(gids.tolist())):
        ts = [t for t, gg in zip(tracklets, gids) if gg == g]
        by_cam: dict[str, list] = defaultdict(list)
        for t in ts:
            for q, fr, b in sorted(t.thumbs, key=lambda x: -x[0]):
                by_cam[t.camera].append((q, fr, b, t.camera, t.tid))
        picks, i = [], 0
        cams_ = list(by_cam)
        for c in cams_:
            by_cam[c].sort(key=lambda x: -x[0])
        while len(picks) < n_max and any(by_cam.values()):
            c = cams_[i % len(cams_)]
            if by_cam[c]:
                picks.append(by_cam[c].pop(0))
            i += 1
        if not picks:
            continue
        tiles = []
        for q, fr, b, cam, tid in picks:
            im = _decode(b)
            if im is None:
                continue
            im = cv2.resize(im, (int(im.shape[1] * 128 / im.shape[0]), 128))
            canvas = np.full((128 + 22, im.shape[1] + 4, 3), 255, np.uint8)
            canvas[:128, 2:2 + im.shape[1]] = im
            cv2.putText(canvas, f"{cam[:10]} t{tid}", (3, 128 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(canvas)
        if not tiles:
            continue
        strip = np.concatenate(tiles, axis=1)
        header = np.full((26, strip.shape[1], 3), 255, np.uint8)
        cv2.rectangle(header, (0, 0), (8, 26), color_for(g), -1)
        cv2.putText(header, f"Global ID {g}  |  {len(ts)} tracklets  |  cameras: {', '.join(sorted({t.camera for t in ts}))}",
                    (14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"G{g:03d}.jpg"), np.concatenate([header, strip], axis=0))


def render_timeline(cams, tracklets, gids, rdir: Path) -> None:
    names = list(cams)
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.2 * len(names) + 0.8), sharex=False, squeeze=False)
    max_g = int(gids.max()) if len(gids) else 1
    for ax, cam in zip(axes[:, 0], names):
        fps = cams[cam].meta["fps"]
        for t, g in zip(tracklets, gids):
            if t.camera != cam:
                continue
            b, gg, rr = color_for(int(g)), int(g), None
            ax.barh(gg, (t.end - t.start + 1) / fps, left=t.start / fps, height=0.7,
                    color=(b[2] / 255, b[1] / 255, b[0] / 255))
        ax.set_ylabel("global ID")
        ax.set_ylim(0.3, max_g + 0.7)
        ax.set_title(cam, loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    axes[-1, 0].set_xlabel("time in each video (s)")
    fig.tight_layout()
    fig.savefig(rdir / "timeline.png", dpi=110)
    plt.close(fig)


def render_html(cfg, summary_path: Path, rdir: Path) -> None:
    s = json.loads(summary_path.read_text())
    metrics_md = (rdir / "metrics.md").read_text() if (rdir / "metrics.md").exists() else None
    gal = sorted((rdir / "gallery").glob("G*.jpg"))
    parts = [
        "<!doctype html><meta charset='utf-8'><title>Cross-camera tracking report</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#222}"
        "img,video{max-width:100%;border:1px solid #ddd;border-radius:6px}pre{background:#f6f8fa;padding:12px;overflow:auto}"
        "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px}</style>",
        f"<h1>Cross-camera tracking - run <code>{html.escape(str(s['run']))}</code></h1>",
        f"<p>{len(s['cameras'])} cameras: {html.escape(', '.join(s['cameras']))}<br>"
        f"{s['n_tracklets']} tracklets &rarr; <b>{s['n_identities']} global identities</b> "
        f"({s['n_identities_multi_camera']} seen in more than one camera)</p>",
    ]
    if (rdir / "mosaic.mp4").exists():
        parts.append("<h2>Multi-camera view</h2><video src='mosaic.mp4' controls></video>")
    for cam in s["cameras"]:
        if (rdir / "annotated" / f"{cam}.mp4").exists():
            parts.append(f"<h3>{html.escape(cam)}</h3><video src='annotated/{html.escape(cam)}.mp4' controls width='560'></video>")
    if (rdir / "timeline.png").exists():
        parts.append("<h2>Identity timeline</h2><img src='timeline.png'>")
    if metrics_md:
        parts.append(f"<h2>Evaluation</h2><pre>{html.escape(metrics_md)}</pre>")
    parts.append("<h2>Identity gallery</h2>")
    parts += [f"<div><img src='gallery/{p.name}'></div><br>" for p in gal]
    (rdir / "report.html").write_text("\n".join(parts), encoding="utf-8")


def render_all(cfg, cams, tracklets, gids, rdir: Path) -> None:
    log.info("Rendering outputs ...")
    render_gallery(cfg, tracklets, gids, rdir)
    render_timeline(cams, tracklets, gids, rdir)
    render_videos(cfg, cams, tracklets, gids, rdir)
    render_html(cfg, rdir / "summary.json", rdir)
    log.info("Done. Open %s", rdir / "report.html")
