"""Train a domain-adapted Re-ID model on clean cross-camera crops and score on validation."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cctrack.trainer import TrainConfig, train_reid


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune OSNet Re-ID model with CE + Batch-Hard Triplet loss")
    p.add_argument("--train-dir", default="data/datasets/reid_train")
    p.add_argument("--init-weights", default="models/osnet_ain_x1_0_msmt17.pt")
    p.add_argument("--output-weights", default="models/osnet_ain_finetuned.pt")
    p.add_argument("--log-path", default="outputs/reid_train_history.json")
    p.add_argument("--model-name", default="osnet_ain_x1_0")
    p.add_argument("--val-cache", default="/tmp/val_gt_crops_clean.pkl")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr-mult", type=float, default=5.0)
    p.add_argument("--freeze-stages", type=int, default=2)
    p.add_argument("--aug-mode", choices=("basic", "strong"), default="strong")
    p.add_argument("--class-weight-power", type=float, default=0.5)
    p.add_argument("--ce-weight", type=float, default=1.0)
    p.add_argument("--triplet-weight", type=float, default=1.0)
    p.add_argument("--triplet-margin", type=float, default=0.3)
    p.add_argument("--steps-per-epoch", type=int, default=40)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    val_items = None
    vc = Path(a.val_cache)
    if vc.exists():
        with open(vc, "rb") as f:
            val_items = pickle.load(f)

    cfg = TrainConfig(
        train_dir=a.train_dir,
        init_weights=a.init_weights,
        output_weights=a.output_weights,
        log_path=a.log_path,
        model_name=a.model_name,
        input_size=(a.height, a.width),
        epochs=a.epochs,
        patience=a.patience,
        lr=a.lr,
        head_lr_mult=a.head_lr_mult,
        freeze_stages=a.freeze_stages,
        aug_mode=a.aug_mode,
        class_weight_power=a.class_weight_power,
        ce_weight=a.ce_weight,
        triplet_weight=a.triplet_weight,
        triplet_margin=a.triplet_margin,
        steps_per_epoch=a.steps_per_epoch,
        device=a.device,
        seed=a.seed,
    )

    def log_epoch(row: dict) -> None:
        vm = row.get("val", {})
        v_str = (
            f" | val proto_mAP={vm.get('proto_mAP')} R1={vm.get('proto_rank1')} "
            f"crop_mAP={vm.get('crop_mAP')} margin={vm.get('margin_mean')}"
            if vm else ""
        )
        print(
            f"ep {row['epoch']:02d} lr={row['lr']:.1e} loss={row['loss']:.4f} "
            f"(ce={row['ce']:.4f}, tri={row['tri']:.4f}){v_str}",
            flush=True,
        )

    res = train_reid(cfg, val_items=val_items, progress_cb=log_epoch)
    print(f"\nDone in {res['elapsed_sec']}s on {res['device']}. Best epoch={res['best_epoch']}")
    print("Baseline val:", res["baseline_val"])
    print("Best val    :", res["best_val"])


if __name__ == "__main__":
    main()
