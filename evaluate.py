"""
evaluate.py
Evaluation script for EgoAdapt.
Computes Top-1 / Top-5 accuracy and modality utilisation for all tasks.

Usage:
    python evaluate.py --cfg configs/debug.yaml --ckpt checkpoints/stage3_best.pt
    python evaluate.py --cfg configs/default.yaml --ckpt path/to/ckpt.pt --task ar
"""

import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from egoadapt.models.fusion import CrossModalStudentPhi
from egoadapt.models.policy_pi_ar import PolicyNetAR
from egoadapt.models.policy_pi_avloc_ba import PolicyNetASL_BA
from egoadapt.utils.config import load_config
from egoadapt.utils.ckpt import load_checkpoint
from egoadapt.data.datasets import (
    EPICKitchensStub,
    SequenceDatasetWrapper,
    EasyComStub,
)


# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_ar(phi, pi_ar, loader, device, tau=0.1):
    """Top-1 / Top-5 accuracy + mean modality utilisation for AR."""
    phi.eval()
    pi_ar.eval()

    top1_correct = top5_correct = total = 0
    utilisation = torch.zeros(pi_ar.n_modalities)

    for batch in loader:
        B, T = batch["I_seq"].shape[:2]
        y = batch["y"].to(device)

        z_seq = []
        logits_seq = []
        for t in range(T):
            out = phi(
                batch["I_seq"][:, t].to(device),
                batch["A_seq"][:, t].to(device),
                batch["B_seq"][:, t].to(device),
            )
            z_seq.append(out["z_phi"])
            logits_seq.append(out["logits"])

        z_tensor      = torch.stack(z_seq,      dim=1)   # (B, T, d)
        logits_tensor = torch.stack(logits_seq, dim=1)   # (B, T, C)

        pi_out = pi_ar(z_tensor, tau=tau, hard=True)
        masks  = pi_out["masks"]                          # (B, T, K)

        # Aggregate
        step_w      = masks.mean(dim=-1, keepdim=True)
        task_logits = (logits_tensor * step_w).sum(1) / (step_w.sum(1) + 1e-6)

        # Accuracy
        top1_correct += (task_logits.argmax(-1) == y).sum().item()
        top5          = task_logits.topk(min(5, task_logits.size(-1)), dim=-1).indices
        top5_correct += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
        total        += B

        # Modality utilisation (fraction of steps kept)
        utilisation += masks.mean(dim=[0, 1]).cpu()

    n_batches = max(len(loader), 1)
    utilisation /= n_batches

    return {
        "top1":          100 * top1_correct / max(total, 1),
        "top5":          100 * top5_correct / max(total, 1),
        "total_samples": total,
        "util_vision":   utilisation[0].item(),
        "util_audio":    utilisation[1].item(),
        "util_behavior": utilisation[2].item(),
    }


@torch.no_grad()
def evaluate_task(phi, pi_ab, loader, device, task="asl", tau=0.1):
    """Top-1 accuracy + utilisation for ASL or BA."""
    phi.eval()
    pi_ab.eval()

    label_key = "y_asl" if task == "asl" else "y_ba"
    correct = total = 0
    utilisation = torch.zeros(pi_ab.n_modalities)

    for batch in loader:
        B, T = batch["I_seq"].shape[:2]
        y = batch[label_key].to(device)

        z_seq = []
        for t in range(T):
            out = phi(
                batch["I_seq"][:, t].to(device),
                batch["A_seq"][:, t].to(device),
                batch["B_seq"][:, t].to(device),
            )
            z_seq.append(out["z_phi"])

        z_tensor = torch.stack(z_seq, dim=1)
        pi_out   = pi_ab(z_tensor, tau=tau, hard=True, task=task)
        masks    = pi_out["masks"]
        logits   = pi_out["task_logits"]

        correct += (logits.argmax(-1) == y).sum().item()
        total   += B
        utilisation += masks.mean(dim=[0, 1]).cpu()

    utilisation /= max(len(loader), 1)
    return {
        "top1":          100 * correct / max(total, 1),
        "total_samples": total,
        "util_vision":   utilisation[0].item(),
        "util_audio":    utilisation[1].item(),
        "util_behavior": utilisation[2].item(),
    }


# ─────────────────────────────────────────────────────────────────────────────
def print_results(task: str, results: dict):
    print(f"\n{'─'*50}")
    print(f"  Task: {task.upper()}")
    print(f"{'─'*50}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<22}: {v:.2f}{'%' if 'top' in k else ''}")
        else:
            print(f"  {k:<22}: {v}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="EgoAdapt Evaluation")
    parser.add_argument("--cfg",  default="configs/debug.yaml")
    parser.add_argument("--ckpt", default=None, help="Checkpoint path")
    parser.add_argument(
        "--task",
        default="all",
        choices=["ar", "asl", "ba", "all"],
        help="Which task(s) to evaluate",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--tau",        type=float, default=0.1,
                        help="Gumbel temperature at inference (lower = harder masks)")
    args = parser.parse_args()

    cfg    = load_config(args.cfg)
    device = cfg.train.device
    d      = cfg.model.d
    T      = cfg.data.sequence_T

    print(f"\nEgoAdapt Evaluation")
    print(f"  config : {args.cfg}")
    print(f"  ckpt   : {args.ckpt or 'none (random weights)'}")
    print(f"  task   : {args.task}")
    print(f"  device : {device}")

    # ── Build models ─────────────────────────────────────────────────────────
    phi = CrossModalStudentPhi(
        n_classes=cfg.model.n_classes_ar,
        d=d,
        audio_channels=cfg.model.audio_channels,
        behavior_dim=cfg.model.behavior_dim,
        behavior_T=cfg.model.behavior_T,
    ).to(device)

    pi_ar = PolicyNetAR(d_feat=d, n_modalities=3).to(device)

    pi_ab = PolicyNetASL_BA(
        d_feat=d,
        n_modalities=3,
        n_classes_asl=cfg.model.n_classes_asl,
        n_classes_ba=cfg.model.n_classes_ba,
    ).to(device)

    # ── Load checkpoint ───────────────────────────────────────────────────────
    if args.ckpt:
        load_checkpoint(args.ckpt, phi,   device=device, strict=False)
        load_checkpoint(args.ckpt, pi_ar, device=device, strict=False)
        load_checkpoint(args.ckpt, pi_ab, device=device, strict=False)

    # ── Build eval data loaders ───────────────────────────────────────────────
    n_eval  = 32
    img_sz  = cfg.data.img_size
    audio_T = cfg.data.audio_T

    epic_seq_ds = SequenceDatasetWrapper(
        EPICKitchensStub(
            n_samples=n_eval * T,
            n_classes=cfg.model.n_classes_ar,
            img_size=img_sz,
            audio_T=audio_T,
        ),
        T=T,
    )
    epic_loader = DataLoader(epic_seq_ds, batch_size=args.batch_size)

    easycom_ds     = EasyComStub(
        n_samples=n_eval,
        n_classes_asl=cfg.model.n_classes_asl,
        T=T,
        img_size=img_sz,
    )
    easycom_loader = DataLoader(easycom_ds, batch_size=args.batch_size)

    # ── Run evaluation ────────────────────────────────────────────────────────
    run_ar  = args.task in ("ar",  "all")
    run_asl = args.task in ("asl", "all")
    run_ba  = args.task in ("ba",  "all")

    if run_ar:
        res = evaluate_ar(phi, pi_ar, epic_loader, device, tau=args.tau)
        print_results("action recognition (AR)", res)

    if run_asl:
        res = evaluate_task(phi, pi_ab, easycom_loader, device, task="asl", tau=args.tau)
        print_results("active speaker localization (ASL)", res)

    if run_ba:
        res = evaluate_task(phi, pi_ab, easycom_loader, device, task="ba", tau=args.tau)
        print_results("behavior anticipation (BA)", res)

    print(f"\n{'═'*50}")
    print("  Evaluation complete.")
    print(f"{'═'*50}\n")


if __name__ == "__main__":
    main()
