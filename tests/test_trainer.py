"""Unit tests for cctrack.trainer helpers (sampler, class weighting, triplet loss, dataset)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from cctrack.trainer import (
    PKBatchSampler,
    RandomLowerOcclusion,
    ReIDFolderDataset,
    batch_hard_triplet_loss,
    build_transforms,
    class_weights_from_counts,
)


def test_strong_transforms_and_lower_occlusion():
    from PIL import Image

    tf, eval_tf = build_transforms((128, 64), "strong")
    img = Image.fromarray(np.full((128, 64, 3), 180, dtype=np.uint8))
    out = tf(img)
    out_eval = eval_tf(img)
    assert out.shape == (3, 128, 64)
    assert out_eval.shape == (3, 128, 64)

    occ = RandomLowerOcclusion(p=1.0, min_keep_frac=0.5, max_keep_frac=0.5)
    t = torch.ones((3, 128, 64))
    masked = occ(t)
    assert torch.all(masked[:, :64, :] == 1.0)
    assert torch.all(masked[:, 64:, :] == 0.0)


def test_class_weights_inverse_sqrt_balanced():
    w = class_weights_from_counts(np.array([10, 40, 90]), power=0.5)
    assert w.shape == (3,)
    assert abs(float(w.mean()) - 1.0) < 1e-5
    assert float(w[0]) > float(w[1]) > float(w[2])

    w0 = class_weights_from_counts(np.array([10, 40, 90]), power=0.0)
    assert torch.allclose(w0, torch.ones(3))


def test_batch_hard_triplet_loss_orders_margins():
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0], [0.14, 0.99]])
    bad = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.99, 0.14], [0.14, 0.99]])
    loss_good = batch_hard_triplet_loss(good, labels, margin=0.3)
    loss_bad = batch_hard_triplet_loss(bad, labels, margin=0.3)
    assert float(loss_good) < float(loss_bad)
    assert float(loss_good) >= 0.0


def test_pk_sampler_prioritizes_cross_camera(tmp_path: Path):
    for pid in range(4):
        d = tmp_path / f"id_{pid:04d}"
        d.mkdir()
        img = np.full((64, 32, 3), 50 * (pid + 1), dtype=np.uint8)
        for cam in (0, 1):
            for k in range(3):
                cv2.imwrite(str(d / f"id_{pid:04d}_c{cam}_f{k:06d}.jpg"), img)

    _, eval_tf = build_transforms((128, 64), "basic")
    ds = ReIDFolderDataset(tmp_path, eval_tf)
    assert len(ds) == 24
    assert len(ds.class_names) == 4
    sampler = PKBatchSampler(ds.samples, p=2, k=2, steps_per_epoch=5, seed=7)
    batches = list(sampler)
    assert len(batches) == 5
    for b in batches:
        assert len(b) == 4
        # Every P-group has K=2 samples from the same class and, when available, two distinct cameras
        for s in (0, 2):
            cls_pair = {ds.samples[b[s]][1], ds.samples[b[s + 1]][1]}
            cam_pair = {ds.samples[b[s]][2], ds.samples[b[s + 1]][2]}
            assert len(cls_pair) == 1
            assert len(cam_pair) == 2
