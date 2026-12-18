"""Crop-quality scoring.

Bad crops (blurry, truncated, occluded, tiny) produce unreliable embeddings, and
unreliable embeddings are the main source of false cross-camera matches. We therefore
(1) refuse to embed crops that fail hard gates and (2) weight the rest by a quality score.
"""
from __future__ import annotations

import cv2
import numpy as np


def crop_box(frame: np.ndarray, box, pad: float = 0.0) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    if pad:
        bw, bh = x2 - x1, y2 - y1
        x1, x2 = x1 - pad * bw, x2 + pad * bw
        y1, y2 = y1 - pad * bh, y2 + pad * bh
    x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
    x2, y2 = int(min(w, np.ceil(x2))), int(min(h, np.ceil(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


def occlusion_ratio(boxes: np.ndarray) -> np.ndarray:
    """For each box: max over other boxes of (intersection area / own area). Shape (n,)."""
    n = len(boxes)
    occ = np.zeros(n, dtype=np.float32)
    if n < 2:
        return occ
    b = boxes.astype(np.float32)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
    ix1 = np.maximum(b[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(b[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(b[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
    np.fill_diagonal(inter, 0)
    occ = (inter / area[:, None]).max(axis=1)
    return occ.astype(np.float32)


def blur_score(crop: np.ndarray, ref: float) -> float:
    """0..1, 1 = sharp. Variance of the Laplacian on a size-normalised grey crop."""
    if crop is None or crop.size == 0:
        return 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (48, 96), interpolation=cv2.INTER_AREA)
    v = float(cv2.Laplacian(g, cv2.CV_32F).var())
    return float(np.clip(v / max(ref, 1e-6), 0.0, 1.0))


def cheap_quality(frame_shape, boxes: np.ndarray, confs: np.ndarray, qcfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quality without the (relatively costly) blur term.

    Returns (quality in 0..1, eligible mask, occlusion ratio). quality is 0 where a hard gate fails.
    """
    H, W = frame_shape[:2]
    n = len(boxes)
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, bool), np.zeros(0, np.float32)
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    aspect = bh / np.maximum(bw, 1e-6)
    occ = occlusion_ratio(boxes)
    m = qcfg.border_margin
    touches = (boxes[:, 0] <= m) | (boxes[:, 1] <= m) | (boxes[:, 2] >= W - m) | (boxes[:, 3] >= H - m)

    ok = (
        (bh >= qcfg.min_height)
        & (bw >= qcfg.min_width)
        & (aspect >= qcfg.aspect_range[0])
        & (aspect <= qcfg.aspect_range[1])
        & (confs >= qcfg.min_conf)
        & (occ <= qcfg.max_occlusion)
    )
    s_size = np.sqrt(np.clip(bh / 192.0, 0, 1))
    s_conf = np.clip((confs - 0.3) / 0.5, 0, 1)
    s_occ = 1.0 - np.clip(occ / max(qcfg.max_occlusion, 1e-6), 0, 1)
    q = 0.40 * s_size + 0.25 * s_conf + 0.35 * s_occ
    q = q * np.where(touches, 0.6, 1.0)
    q = np.where(ok, q, 0.0)
    return q.astype(np.float32), ok, occ


def full_quality(cheap_q: float, blur: float) -> float:
    """Blend the cheap quality with sharpness (blur only ever lowers the score)."""
    return float(cheap_q * (0.5 + 0.5 * blur))
