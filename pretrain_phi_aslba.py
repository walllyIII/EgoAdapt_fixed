"""
pretrain_phi_aslba.py
Pre-trains phi (CrossModalStudentPhi) directly on EasyCom (ASL) and AEA (BA)
ground-truth labels using CE loss.

No EPIC-KITCHENS, OmniVore, VideoMAE, or TIM required.
Temporary task heads are attached to z_phi for supervision and discarded after
training — only phi weights are saved to checkpoints/phi_pretrained_aslba.pt,
ready to use as --ckpt_phi in train_asl_ba.py.

Forward pass per batch:
    phi processes each frame in the sequence independently → z_phi (B, d)
    z_phi is mean-pooled across T frames → task head → CE loss

Usage:
    python pretrain_phi_aslba.py --cfg configs/default.yaml

    # resume an interrupted run
    python pretrain_phi_aslba.py --cfg configs/default.yaml \\
        --resume checkpoints/pretrain_aslba_e010.pt

    # single task
    python pretrain_phi_aslba.py --cfg configs/default.yaml --tasks asl
    python pretrain_phi_aslba.py --cfg configs/default.yaml --tasks ba

    # debug
    python pretrain_phi_aslba.py --cfg configs/debug.yaml
"""

import argparse
import os
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import CrossModalStudentPhi
from data.datasets import build_easycom_loader, build_aea_loader
from utils.config import parse_args_and_config
from utils.logger import TrainLogger
from utils.ckpt import save_checkpoint, resume_or_init
from utils.optim import build_adamw


# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pool_phi(phi, batch, device):
    """
    Run phi on every frame in the sequence, mean-pool z_phi across T.
    Returns (B, d).
    """
    T = batch["I_seq"].shape[1]
    z_list = []
    for t in range(T):
        out = phi(
            batch["I_seq"][:, t].to(device),
            batch["A_seq"][:, t].to(device),
            batch["B_seq"][:, t].to(device),
        )
        z_list.append(out["z_phi"])
    return torch.stack(z_list, dim=1).mean(dim=1)   # (B, d)


def train_step(phi, asl_head, ba_head, batch, task, optimizer, device):
    """One gradient step for a single task batch. Returns scalar loss."""
    optimizer.zero_grad()

    z = _pool_phi(phi, batch, device)          # (B, d)

    if task == "asl":
        logits = asl_head(z)
        y      = batch["y_asl"].to(device)
    else:
        logits = ba_head(z)
        y      = batch["y_ba"].to(device)

    loss = F.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def _save(path, phi, asl_head, ba_head, optimizer, step, epoch):
    """Save full training state (phi + heads + optimizer) for resume."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "phi_state":     phi.state_dict(),
        "asl_head":      asl_head.state_dict(),
        "ba_head":       ba_head.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "step":          step,
        "epoch":         epoch,
    }, path)
    print(f"[ckpt] saved → {path}  (epoch={epoch}, step={step})")


def _load_resume(path, phi, asl_head, ba_head, optimizer, device):
    if not (path and os.path.isfile(path)):
        print(f"[ckpt] no checkpoint at '{path}' — starting from scratch")
        return 0, 0
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    phi.load_state_dict(ckpt["phi_state"], strict=False)
    asl_head.load_state_dict(ckpt["asl_head"])
    ba_head.load_state_dict(ckpt["ba_head"])
    optimizer.load_state_dict(ckpt["optimizer"])
    step  = ckpt.get("step",  0)
    epoch = ckpt.get("epoch", 0)
    print(f"[ckpt] resumed ← {path}  (epoch={epoch}, step={step})")
    return step, epoch


# ─────────────────────────────────────────────────────────────────────────────

def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--resume", default=None,
                       help="Resume from a previous pretrain checkpoint")
    extra.add_argument("--tasks",  default="asl,ba",
                       help="Comma-separated: asl, ba, or asl,ba")
    known, remaining = extra.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    cfg, _ = parse_args_and_config()

    tasks = [t.strip() for t in known.tasks.split(",")]
    assert all(t in ("asl", "ba") for t in tasks), \
        f"--tasks must be subset of 'asl,ba', got: {known.tasks}"

    set_seed(int(cfg.train.seed))
    device = str(cfg.train.device)
    d      = int(cfg.model.d)
    s1     = cfg.train.stage1          # reuse stage1 LR / epochs / batch_size
    os.makedirs(str(cfg.ckpt.dir), exist_ok=True)

    log_path = os.path.join(str(cfg.ckpt.dir), "pretrain_aslba_log.csv")
    logger   = TrainLogger(csv_path=log_path, print_every=int(cfg.log.print_every))

    print("\n" + "═" * 60)
    print("  EgoAdapt — phi Pre-training on ASL + BA")
    print("═" * 60)
    print(f"  tasks       : {tasks}")
    print(f"  device      : {device}")
    print(f"  feature dim : {d}")
    print(f"  epochs      : {s1.epochs}")
    print(f"  lr          : {s1.lr}")
    print(f"  batch_size  : {s1.batch_size}")
    print(f"  ckpt dir    : {cfg.ckpt.dir}")
    print(f"  resume      : {known.resume or 'none'}")

    # ── Models ───────────────────────────────────────────────────────────────
    phi = CrossModalStudentPhi(
        n_classes=int(cfg.model.n_classes_ar),
        d=d,
        audio_channels=int(cfg.model.audio_channels),
        behavior_dim=int(cfg.model.behavior_dim),
        behavior_T=int(cfg.model.behavior_T),
        dropout=float(cfg.model.dropout),
    ).to(device)

    # Temporary supervised heads — NOT saved to the final phi checkpoint
    asl_head = nn.Linear(d, int(cfg.model.n_classes_asl)).to(device)
    ba_head  = nn.Linear(d, int(cfg.model.n_classes_ba)).to(device)

    # Single optimizer covering phi + both heads
    opt = torch.optim.AdamW(
        list(phi.parameters()) +
        list(asl_head.parameters()) +
        list(ba_head.parameters()),
        lr=float(s1.lr),
        weight_decay=float(s1.weight_decay),
    )

    global_step, start_epoch = _load_resume(
        known.resume, phi, asl_head, ba_head, opt, device
    )

    # ── Data loaders ──────────────────────────────────────────────────────────
    loader_asl = None
    loader_ba  = None

    if "asl" in tasks:
        loader_asl = build_easycom_loader(
            easycom_root=getattr(cfg.data, "easycom_root", None),
            batch_size=int(s1.batch_size),
            T=int(cfg.data.sequence_T),
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_asl=int(cfg.model.n_classes_asl),
            split="train",
        )
        print(f"  ASL loader  : {len(loader_asl)} batches/epoch")

    if "ba" in tasks:
        loader_ba = build_aea_loader(
            aea_root=getattr(cfg.data, "aea_root", None),
            batch_size=int(s1.batch_size),
            T=int(cfg.data.sequence_T),
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_ba=int(cfg.model.n_classes_ba),
            split="train",
        )
        print(f"  BA  loader  : {len(loader_ba)} batches/epoch")

    print(f"\n{'─'*60}")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, int(s1.epochs)):
        phi.train()
        asl_head.train()
        ba_head.train()

        if loader_asl is not None:
            for batch in loader_asl:
                loss = train_step(phi, asl_head, ba_head, batch, "asl", opt, device)
                logger.log(0, epoch, global_step, {"asl_ce": loss})
                global_step += 1

        if loader_ba is not None:
            for batch in loader_ba:
                loss = train_step(phi, asl_head, ba_head, batch, "ba",  opt, device)
                logger.log(0, epoch, global_step, {"ba_ce":  loss})
                global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0:
            path = os.path.join(str(cfg.ckpt.dir), f"pretrain_aslba_e{epoch+1:03d}.pt")
            _save(path, phi, asl_head, ba_head, opt, global_step, epoch + 1)

    # ── Save phi-only checkpoint ──────────────────────────────────────────────
    # Task heads are intentionally excluded — only phi weights go forward.
    phi_only_path = os.path.join(str(cfg.ckpt.dir), "phi_pretrained_aslba.pt")
    torch.save({"model_state_dict": phi.state_dict()}, phi_only_path)

    logger.close()

    print(f"\n{'═'*60}")
    print("  Pre-training COMPLETE ✓")
    print(f"  phi checkpoint : {phi_only_path}")
    print(f"  Use with       : python train_asl_ba.py --ckpt_phi {phi_only_path}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
