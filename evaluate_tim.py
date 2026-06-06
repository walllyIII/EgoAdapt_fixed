"""
evaluate_tim.py
Standalone evaluation script for the TIM teacher model.

Runs the TIM teacher directly on EPIC-KITCHENS data (or stub) and reports
Top-1 / Top-5 accuracy to verify the data pipeline and teacher are working.

Usage:
    # Stub data (no real data required):
    python evaluate_tim.py --cfg configs/debug.yaml

    # Real data + real TIM features:
    python evaluate_tim.py --cfg configs/default.yaml --ckpt_tim path/to/tim.pth.tar

    # Real data, zero-padded features (tests data loading without TIM feats):
    python evaluate_tim.py --cfg configs/default.yaml --split val
"""

import argparse
import torch
from torch.utils.data import DataLoader

from models.teachers.tim_teacher import TIMTeacher
from utils.config import load_config
from data.datasets import build_epic_loader


# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_tim(teacher: TIMTeacher, loader: DataLoader, device: str, n_batches: int = 0):
    """
    Run TIM teacher forward pass over the loader and compute accuracy.

    Args:
        n_batches: if > 0, stop after this many batches (for quick spot-checks).
    """
    teacher.eval()

    top1_correct = top5_correct = total = 0
    logit_min = logit_max = None
    n_classes = teacher.num_classes

    for i, batch in enumerate(loader):
        if n_batches > 0 and i >= n_batches:
            break

        y = batch["y"].to(device)                       # (B,)
        teacher_inputs = {
            k: v.to(device) for k, v in batch["teacher_inputs"].items()
            if isinstance(v, torch.Tensor)
        }

        out    = teacher(teacher_inputs)
        logits = out["logits"].to(device)                # (B, C)

        # Accuracy
        top1_correct += (logits.argmax(-1) == y).sum().item()
        k = min(5, n_classes)
        top5 = logits.topk(k, dim=-1).indices
        top5_correct += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.size(0)

        # Track logit range to detect degenerate outputs
        lmin = logits.min().item()
        lmax = logits.max().item()
        logit_min = lmin if logit_min is None else min(logit_min, lmin)
        logit_max = lmax if logit_max is None else max(logit_max, lmax)

        if (i + 1) % 10 == 0:
            print(f"  [{i+1:>4}/{len(loader)}]  "
                  f"top1={100*top1_correct/max(total,1):.1f}%  "
                  f"top5={100*top5_correct/max(total,1):.1f}%  "
                  f"logits=[{logit_min:.3f}, {logit_max:.3f}]")

    return {
        "top1":          100 * top1_correct / max(total, 1),
        "top5":          100 * top5_correct / max(total, 1),
        "total_samples": total,
        "logit_min":     logit_min,
        "logit_max":     logit_max,
        "n_classes":     n_classes,
    }


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TIM Teacher Evaluation")
    parser.add_argument("--cfg",        default="configs/default.yaml")
    parser.add_argument("--ckpt_tim",   default=None,
                        help="Path to TIM checkpoint (.pth.tar). "
                             "If omitted, uses random-logit fallback.")
    parser.add_argument("--split",      default="val", choices=["train", "val"],
                        help="Dataset split to evaluate on")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_batches",  type=int, default=0,
                        help="Evaluate only this many batches (0 = full dataset)")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="DataLoader workers (default: from config)")
    args = parser.parse_args()

    cfg    = load_config(args.cfg)
    device = cfg.train.device

    print(f"\n{'═'*60}")
    print(f"  TIM Teacher Evaluation")
    print(f"{'═'*60}")
    print(f"  config      : {args.cfg}")
    print(f"  ckpt_tim    : {args.ckpt_tim or 'none (random-logit fallback)'}")
    print(f"  split       : {args.split}")
    print(f"  batch_size  : {args.batch_size}")
    print(f"  n_batches   : {args.n_batches or 'all'}")
    print(f"  device      : {device}")

    # ── Build TIM teacher ────────────────────────────────────────────────────
    tim_cfg = {"num_classes": int(cfg.model.n_classes_ar)}
    teacher = TIMTeacher(cfg=tim_cfg, ckpt_path=args.ckpt_tim, device=device)

    # ── Build data loader ────────────────────────────────────────────────────
    num_workers = args.num_workers if args.num_workers is not None \
                  else int(getattr(cfg.data, "num_workers", 2))

    loader = build_epic_loader(
        epic_root=getattr(cfg.data, "epic_root", None),
        annot_dir=getattr(cfg.data, "epic_annot_dir", None),
        batch_size=args.batch_size,
        split=args.split,
        img_size=int(cfg.data.img_size),
        audio_T=int(cfg.data.audio_T),
        behavior_T=int(cfg.model.behavior_T),
        n_classes=int(cfg.model.n_classes_ar),
        visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
        audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 60)),
        num_workers=num_workers,
    )

    print(f"\n  Dataset batches : {len(loader)}")
    print(f"  Evaluating{'' if not args.n_batches else f' first {args.n_batches} batches'}...\n")

    # ── Inspect one batch to confirm shapes ─────────────────────────────────
    sample = next(iter(loader))
    v_feat = sample["teacher_inputs"]["video_features"]
    a_feat = sample["teacher_inputs"]["audio_features"]
    print(f"  [data check] video_features shape : {tuple(v_feat.shape)}")
    print(f"  [data check] audio_features shape : {tuple(a_feat.shape)}")
    print(f"  [data check] label range          : "
          f"{sample['y'].min().item()} – {sample['y'].max().item()}")
    print()

    # ── Run evaluation ───────────────────────────────────────────────────────
    results = evaluate_tim(teacher, loader, device, n_batches=args.n_batches)

    # ── Print results ────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  TIM Teacher — Action Recognition ({args.split})")
    print(f"{'─'*50}")
    print(f"  Top-1 accuracy   : {results['top1']:.2f}%")
    print(f"  Top-5 accuracy   : {results['top5']:.2f}%")
    print(f"  Total samples    : {results['total_samples']}")
    print(f"  Logit range      : [{results['logit_min']:.3f}, {results['logit_max']:.3f}]")
    print(f"  Num classes      : {results['n_classes']}")

    # Sanity notes
    using_fallback = teacher._model is None
    if using_fallback:
        print(f"\n  NOTE: TIM model not loaded — logits are random. "
              f"Expected top-1 ≈ {100/results['n_classes']:.1f}% (chance).")
        chance = 100 / results["n_classes"]
        top1_ok = abs(results["top1"] - chance) < 10
        print(f"  Sanity check: {'PASS' if top1_ok else 'FAIL (unexpected accuracy)'}")
    else:
        print(f"\n  NOTE: Real TIM model loaded. "
              f"Expect top-1 > {100/results['n_classes']:.1f}% (chance) if features are correct.")

    print(f"\n{'═'*60}\n")


if __name__ == "__main__":
    main()
