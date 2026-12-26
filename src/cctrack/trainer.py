"""Re-ID metric learning trainer for domain adaptation on local camera crops."""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T

from .evaluation.metrics import retrieval_metrics

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_CAM_RE = re.compile(r"_c(\d+)_")


@dataclass
class TrainConfig:
    """Configuration for domain fine-tuning of a TorchReID backbone."""

    train_dir: str = "data/datasets/reid_train"
    init_weights: str = "models/osnet_ain_x1_0_msmt17.pt"
    output_weights: str = "models/osnet_ain_finetuned.pt"
    log_path: str = "outputs/reid_train_history.json"
    model_name: str = "osnet_ain_x1_0"
    input_size: tuple[int, int] = (256, 128)
    epochs: int = 30
    patience: int = 8
    p_identities: int = 8
    k_instances: int = 4
    steps_per_epoch: int = 40
    lr: float = 5e-5
    head_lr_mult: float = 5.0
    min_lr_ratio: float = 0.05
    warmup_epochs: int = 3
    weight_decay: float = 5e-4
    freeze_stages: int = 2
    aug_mode: str = "strong"            # basic | strong
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5     # 0.0 disables class weighting
    ce_weight: float = 1.0
    triplet_weight: float = 1.0
    triplet_margin: float = 0.3
    device: str = "auto"
    seed: int = 42


def resolve_train_device(spec: str = "auto") -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_cam(path: Path) -> int:
    m = _CAM_RE.search(path.name)
    return int(m.group(1)) if m else 0


class RandomLowerOcclusion:
    """Mask lower 25-48% of a person tensor crop to simulate desks, turnstiles, and seated poses."""

    def __init__(self, p: float = 0.20, min_keep_frac: float = 0.52, max_keep_frac: float = 0.75) -> None:
        self.p = float(p)
        self.min_keep = float(min_keep_frac)
        self.max_keep = float(max_keep_frac)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p or tensor.ndim != 3:
            return tensor
        out = tensor.clone()
        h = out.shape[1]
        cut = max(4, min(h - 1, int(round(h * random.uniform(self.min_keep, self.max_keep)))))
        out[:, cut:, :] = 0.0
        return out


def build_transforms(input_size: tuple[int, int], aug_mode: str = "strong") -> tuple[T.Compose, T.Compose]:
    h, w = int(input_size[0]), int(input_size[1])
    norm = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    eval_tf = T.Compose([T.Resize((h, w)), T.ToTensor(), norm])
    if aug_mode == "basic":
        train_tf = T.Compose([
            T.Resize((h, w)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            norm,
        ])
    elif aug_mode == "strong":
        train_tf = T.Compose([
            T.Resize((h + 16, w + 8)),
            T.RandomCrop((h, w)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAutocontrast(p=0.15),
            T.RandomApply([T.ColorJitter(brightness=0.30, contrast=0.25, saturation=0.22, hue=0.06)], p=0.75),
            T.RandomGrayscale(p=0.05),
            T.ToTensor(),
            norm,
            RandomLowerOcclusion(p=0.10),
            T.RandomErasing(p=0.45, scale=(0.02, 0.28), ratio=(0.3, 3.3), value="random"),
        ])
    else:
        raise ValueError(f"Unknown aug_mode: {aug_mode!r}")
    return train_tf, eval_tf


class ReIDFolderDataset(Dataset):
    """Directory dataset structured as `<root>/<person_id>/*.jpg`."""

    def __init__(self, root: Path, transform: T.Compose, preload_limit: int = 5000) -> None:
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[Path, int, int]] = []
        self.class_names: list[str] = []
        dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
        for label, d in enumerate(dirs):
            imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not imgs:
                continue
            cid = len(self.class_names)
            self.class_names.append(d.name)
            for p in imgs:
                self.samples.append((p, cid, _parse_cam(p)))
        if not self.samples:
            raise ValueError(f"No labeled person crops found in {self.root}")
        self.counts = np.bincount([s[1] for s in self.samples], minlength=len(self.class_names))
        self._cache: list[Image.Image] | None = None
        if len(self.samples) <= preload_limit:
            self._cache = []
            for p, _, _ in self.samples:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    raise RuntimeError(f"Failed to read training crop: {p}")
                self._cache.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, cam = self.samples[index]
        if self._cache is not None:
            rgb = self._cache[index]
        else:
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise RuntimeError(f"Failed to read training crop: {path}")
            rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return self.transform(rgb), label, cam


class PKBatchSampler(Sampler[list[int]]):
    """Balanced identity sampler drawing P classes x K instances per step, prioritizing diverse cameras."""

    def __init__(self, samples: list[tuple[Path, int, int]], p: int, k: int,
                 steps_per_epoch: int, seed: int = 42) -> None:
        self.p = p
        self.k = k
        self.steps = steps_per_epoch
        self.rng = random.Random(seed)
        self.by_cls_cam: dict[int, dict[int, list[int]]] = {}
        self.by_cls: dict[int, list[int]] = {}
        for idx, (_, cls_id, cam_id) in enumerate(samples):
            self.by_cls.setdefault(cls_id, []).append(idx)
            self.by_cls_cam.setdefault(cls_id, {}).setdefault(cam_id, []).append(idx)
        self.classes = sorted(self.by_cls)
        if len(self.classes) < self.p:
            self.p = len(self.classes)

    def __len__(self) -> int:
        return self.steps

    def _pick_for_class(self, cls_id: int) -> list[int]:
        cam_map = self.by_cls_cam[cls_id]
        cams = list(cam_map)
        self.rng.shuffle(cams)
        picked: list[int] = []
        # Round-robin across cameras first to expose every batch to cross-camera pairs
        cam_pools = {c: list(cam_map[c]) for c in cams}
        for c in cams:
            self.rng.shuffle(cam_pools[c])
        while len(picked) < self.k:
            added = False
            for c in cams:
                if cam_pools[c]:
                    picked.append(cam_pools[c].pop())
                    added = True
                    if len(picked) == self.k:
                        break
            if not added:
                pool = self.by_cls[cls_id]
                picked.extend(self.rng.choices(pool, k=self.k - len(picked)))
                break
        return picked

    def __iter__(self):
        cls_queue: list[int] = []
        for _ in range(self.steps):
            if len(cls_queue) < self.p:
                fresh = list(self.classes)
                self.rng.shuffle(fresh)
                cls_queue.extend(fresh)
            batch_cls = cls_queue[:self.p]
            cls_queue = cls_queue[self.p:]
            batch: list[int] = []
            for c in batch_cls:
                batch.extend(self._pick_for_class(c))
            yield batch


def class_weights_from_counts(counts: np.ndarray, power: float = 0.5) -> torch.Tensor:
    if power <= 0.0:
        return torch.ones(len(counts), dtype=torch.float32)
    w = 1.0 / np.power(np.maximum(counts.astype(np.float64), 1.0), power)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Batch-hard triplet loss over L2-normalized embeddings using pure matmul distance."""
    z = F.normalize(emb, p=2, dim=1)
    sim = z @ z.t()
    dist = (2.0 - 2.0 * sim).clamp(min=1e-12).sqrt()

    same = labels.unsqueeze(1) == labels.unsqueeze(0)
    eye = torch.eye(labels.size(0), dtype=torch.bool, device=labels.device)
    pos_mask = same & (~eye)
    neg_mask = ~same

    # Mask invalid entries cleanly via extreme values before max/min reduction
    pos_dist = dist.masked_fill(~pos_mask, -1.0)
    hard_pos, _ = pos_dist.max(dim=1)
    neg_dist = dist.masked_fill(~neg_mask, 1e6)
    hard_neg, _ = neg_dist.min(dim=1)

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not valid.any():
        return emb.new_zeros(())
    diff = hard_pos[valid] - hard_neg[valid]
    if margin > 0.0:
        return F.relu(diff + margin).mean()
    return F.softplus(diff).mean()


def freeze_osnet_stages(model: torch.nn.Module, stages: int) -> None:
    """Optionally freeze early convolutional blocks for small-dataset stability."""
    if stages <= 0:
        return
    names = ["conv1", "maxpool"]
    if stages >= 2:
        names.extend(["conv2", "pool2"])
    if stages >= 3:
        names.extend(["conv3", "pool3"])
    for name in names:
        mod = getattr(model, name, None)
        if mod is not None:
            for p in mod.parameters():
                p.requires_grad = False


@torch.no_grad()
def evaluate_crop_retrieval(
    model: torch.nn.Module,
    val_items: list[tuple[np.ndarray, int, int, int]],
    eval_tf: T.Compose,
    device: torch.device,
    batch_size: int = 64,
    flip_tta: bool = True,
) -> dict:
    """Evaluate cross-camera crop & prototype Rank-1, mAP, and pos/neg cosine gap."""
    was_training = model.training
    model.eval()
    tensors = [eval_tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))) for crop, _, _, _ in val_items]
    feats = []
    for i in range(0, len(tensors), batch_size):
        x = torch.stack(tensors[i:i + batch_size]).to(device)
        v = model(x)
        if flip_tta:
            v = v + model(torch.flip(x, dims=[3]))
        v = F.normalize(v, p=2, dim=1)
        feats.append(v.cpu().numpy())
    F_mat = np.concatenate(feats, axis=0).astype(np.float64)
    if was_training:
        model.train()

    pids = np.array([it[1] for it in val_items], dtype=int)
    cams = np.array([it[2] for it in val_items], dtype=int)
    crop_rm = retrieval_metrics(F_mat, pids, cams)

    # Tracklet-style (pid, cam) prototype retrieval and cosine separation
    groups: dict[tuple[int, int], list[int]] = {}
    for idx, (pid, cam) in enumerate(zip(pids, cams)):
        groups.setdefault((int(pid), int(cam)), []).append(idx)
    p_feats, p_ids, p_cams = [], [], []
    for (pid, cam), idxs in sorted(groups.items()):
        vec = F_mat[idxs].mean(axis=0)
        nrm = np.linalg.norm(vec)
        p_feats.append(vec / max(nrm, 1e-12))
        p_ids.append(pid)
        p_cams.append(cam)
    P = np.stack(p_feats, axis=0)
    p_ids_arr = np.array(p_ids, dtype=int)
    p_cams_arr = np.array(p_cams, dtype=int)
    proto_rm = retrieval_metrics(P, p_ids_arr, p_cams_arr)

    S = P @ P.T
    cc = p_cams_arr[:, None] != p_cams_arr[None, :]
    tri = np.triu(np.ones_like(S, dtype=bool), k=1) & cc
    same = tri & (p_ids_arr[:, None] == p_ids_arr[None, :])
    diff = tri & (p_ids_arr[:, None] != p_ids_arr[None, :])
    pos_mean = float(S[same].mean()) if same.any() else 0.0
    neg_mean = float(S[diff].mean()) if diff.any() else 0.0
    neg_p95 = float(np.percentile(S[diff], 95)) if diff.any() else 0.0
    pos_min = float(S[same].min()) if same.any() else 0.0
    return {
        "crop_rank1": round(crop_rm["rank1"], 4),
        "crop_mAP": round(crop_rm["mAP"], 4),
        "proto_rank1": round(proto_rm["rank1"], 4),
        "proto_rank5": round(proto_rm["rank5"], 4),
        "proto_mAP": round(proto_rm["mAP"], 4),
        "pos_mean": round(pos_mean, 4),
        "pos_min": round(pos_min, 4),
        "neg_mean": round(neg_mean, 4),
        "neg_p95": round(neg_p95, 4),
        "margin_mean": round(pos_mean - neg_mean, 4),
        "margin_p95": round(pos_mean - neg_p95, 4),
        "queries_crop": crop_rm["queries"],
        "queries_proto": proto_rm["queries"],
    }


def train_reid(
    cfg: TrainConfig,
    val_items: list[tuple[np.ndarray, int, int, int]] | None = None,
    progress_cb: Callable[[dict], None] | None = None,
) -> dict:
    """Fine-tune a TorchReID model with class-weighted CE + Batch-Hard Triplet and early stopping."""
    import torchreid

    _seed_all(cfg.seed)
    device = resolve_train_device(cfg.device)
    train_tf, eval_tf = build_transforms(cfg.input_size, cfg.aug_mode)
    ds = ReIDFolderDataset(Path(cfg.train_dir), train_tf)
    n_classes = len(ds.class_names)

    model = torchreid.models.build_model(
        name=cfg.model_name, num_classes=n_classes, loss="triplet", pretrained=False,
    )
    if cfg.init_weights and Path(cfg.init_weights).exists():
        torchreid.utils.load_pretrained_weights(model, str(cfg.init_weights))
    freeze_osnet_stages(model, cfg.freeze_stages)
    model.to(device)

    head_params, body_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("fc.", "classifier.")):
            head_params.append(param)
        else:
            body_params.append(param)

    param_groups = []
    if body_params:
        param_groups.append({"params": body_params, "lr": cfg.lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr * cfg.head_lr_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if cfg.warmup_epochs > 0 and epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(cfg.warmup_epochs)
        span = max(1, cfg.epochs - cfg.warmup_epochs)
        prog = min(1.0, float(epoch_idx - cfg.warmup_epochs) / float(span))
        return cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
    cls_weights = class_weights_from_counts(ds.counts, cfg.class_weight_power).to(device)

    sampler = PKBatchSampler(ds.samples, cfg.p_identities, cfg.k_instances, cfg.steps_per_epoch, cfg.seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=0)

    baseline_val = evaluate_crop_retrieval(model, val_items, eval_tf, device) if val_items else {}
    def _val_key(vm: dict) -> tuple[float, float]:
        return (0.5 * vm.get("proto_mAP", 0.0) + 0.5 * vm.get("crop_mAP", 0.0), vm.get("margin_mean", 0.0))
    best_score = _val_key(baseline_val) if val_items else (-1.0, -1.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val = dict(baseline_val)
    best_epoch = 0
    no_improve = 0
    history: list[dict] = []

    t_start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot_loss, tot_ce, tot_tri, steps = 0.0, 0.0, 0.0, 0
        for imgs, labels, _ in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits, feats = model(imgs)
            ce = F.cross_entropy(logits, labels, weight=cls_weights, label_smoothing=cfg.label_smoothing)
            tri = batch_hard_triplet_loss(feats, labels, margin=cfg.triplet_margin)
            loss = cfg.ce_weight * ce + cfg.triplet_weight * tri

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            tot_loss += float(loss.item())
            tot_ce += float(ce.item())
            tot_tri += float(tri.item())
            steps += 1
        sched.step()

        row = {
            "epoch": epoch,
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "loss": round(tot_loss / max(steps, 1), 4),
            "ce": round(tot_ce / max(steps, 1), 4),
            "tri": round(tot_tri / max(steps, 1), 4),
        }
        if val_items:
            vm = evaluate_crop_retrieval(model, val_items, eval_tf, device)
            row["val"] = vm
            score = _val_key(vm)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_val = dict(vm)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
        else:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(row)
        if progress_cb is not None:
            progress_cb(row)
        if val_items and no_improve >= cfg.patience:
            break

    out_w = Path(cfg.output_weights)
    out_w.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "config": asdict(cfg),
        "device": str(device),
        "dataset": {
            "identities": n_classes,
            "images": len(ds),
            "min_class_count": int(ds.counts.min()),
            "max_class_count": int(ds.counts.max()),
        },
        "elapsed_sec": round(time.time() - t_start, 2),
        "baseline_val": baseline_val,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "history": history,
    }
    torch.save({"state_dict": best_state, "meta": result}, out_w)
    if cfg.log_path:
        lp = Path(cfg.log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(result, indent=2))
    return result
