"""
train_asl_ba.py
Standalone Stage-2 policy training for ASL (EasyCom) and BA (AEA).

Does NOT require EPIC-KITCHENS, OmniVore/VideoMAE features, or the TIM package.
phi is kept frozen; only pi_ab is trained.

Usage:
    # Both tasks with a pre-trained phi (recommended)
    python train_asl_ba.py --cfg configs/default.yaml \\
        --ckpt_phi checkpoints/stage1_final.pt

    # Resume an interrupted run
    python train_asl_ba.py --cfg configs/default.yaml \\
        --ckpt_phi checkpoints/stage1_final.pt \\
        --resume   checkpoints/aslba_e010.pt

    # ASL only
    python train_asl_ba.py --cfg configs/default.yaml --tasks asl \\
        --ckpt_phi checkpoints/stage1_final.pt

    # BA only
    python train_asl_ba.py --cfg configs/default.yaml --tasks ba \\
        --ckpt_phi checkpoints/stage1_final.pt

    # Debug run (no real data needed, random phi)
    python train_asl_ba.py --cfg configs/debug.yaml
"""

import argparse
import os
import random
import sys

import torch

from models.fusion import CrossModalStudentPhi
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from models.adafuse import build_adafuse, adafuse_lambda
from train.stage2_policy_avloc_ba import train_step_policy_avloc_ba
from losses.distillation import pi_loss
from data.datasets import build_easycom_loader, build_aea_loader
from utils.config import parse_args_and_config
from utils.logger import TrainLogger
from utils.schedulers import anneal_tau
from utils.optim import build_adamw
from utils.ckpt import save_checkpoint, load_checkpoint, resume_or_init


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--ckpt_phi", default=None,
                       help="Path to Stage-1 phi checkpoint (strongly recommended)")
    extra.add_argument("--resume",   default=None,
                       help="Path to a previous train_asl_ba checkpoint to resume from")
    extra.add_argument("--ckpt_adafuse", default=None,
                       help="Pre-load AdaFuse channel-policy weights "
                            "(model.ab_temporal=adafuse)")
    extra.add_argument("--tasks",    default="asl,ba",
                       help="Comma-separated tasks to train: asl, ba, or asl,ba")
    known, remaining = extra.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    cfg, _ = parse_args_and_config()

    tasks = [t.strip() for t in known.tasks.split(",")]
    assert all(t in ("asl", "ba") for t in tasks), \
        f"--tasks must be a subset of 'asl,ba', got: {known.tasks}"

    set_seed(int(cfg.train.seed))
    device = str(cfg.train.device)
    d      = int(cfg.model.d)
    s2     = cfg.train.stage2
    os.makedirs(str(cfg.ckpt.dir), exist_ok=True)

    log_path = os.path.join(str(cfg.ckpt.dir), "train_aslba_log.csv")
    logger   = TrainLogger(csv_path=log_path, print_every=int(cfg.log.print_every))

    print("\n" + "═" * 60)
    print("  EgoAdapt — ASL/BA Policy Training (Stage 2)")
    print("═" * 60)
    print(f"  tasks       : {tasks}")
    print(f"  device      : {device}")
    print(f"  feature dim : {d}")
    print(f"  epochs      : {s2.epochs}")
    print(f"  ckpt dir    : {cfg.ckpt.dir}")
    print(f"  phi ckpt    : {known.ckpt_phi or 'none — random weights (not recommended)'}")
    print(f"  resume      : {known.resume or 'none'}")

    # ── Models ───────────────────────────────────────────────────────────────
    phi = CrossModalStudentPhi(
        n_classes=int(cfg.model.n_classes_ar),
        d=d,
        audio_channels=int(cfg.model.audio_channels),
        behavior_dim=int(cfg.model.behavior_dim),
        behavior_T=int(cfg.model.behavior_T),
        dropout=float(cfg.model.dropout),
        # Mirror train_all.py: without these the vision encoder here would be built
        # WITHOUT the TemporalShift modules, so a checkpoint trained with model.tsm
        # true would load into a structurally different encoder and model.ab_temporal
        # could not leave "none".
        tsm=bool(getattr(cfg.model, "tsm", False)),
        tsm_fold_div=int(getattr(cfg.model, "tsm_fold_div", 8)),
        vision_backbone=str(getattr(cfg.model, "vision_backbone", "custom")),
    ).to(device)

    if known.ckpt_phi:
        load_checkpoint(known.ckpt_phi, phi, device=device, strict=False)
    phi.eval()
    for p in phi.parameters():
        p.requires_grad_(False)

    pi_ab = PolicyNetASL_BA(
        d_feat=d,
        n_modalities=3,
        n_classes_asl=int(cfg.model.n_classes_asl),
        n_classes_ba=int(cfg.model.n_classes_ba),
    ).to(device)

    # ASL/BA visual-path rung. The controller trains alongside pi_ab (phi stays frozen);
    # its parameters live outside phi's state_dict, hence the separate checkpoint below.
    ab_temporal, adafuse_ctrl = build_adafuse(cfg, phi)
    lam_chan_max = float(getattr(cfg.loss, "lambda_channel", 0.1))
    opt_groups = [{"params": [p for p in pi_ab.parameters() if p.requires_grad]}]
    if adafuse_ctrl is not None:
        adafuse_ctrl = adafuse_ctrl.to(device)
        if known.ckpt_adafuse:
            load_checkpoint(known.ckpt_adafuse, adafuse_ctrl, device=device, strict=False)
        opt_groups.append({"params": list(adafuse_ctrl.parameters())})
    print(f"  ab_temporal : {ab_temporal}"
          + (f"  (blocks={len(adafuse_ctrl.policies)}, point={adafuse_ctrl.point})"
             if adafuse_ctrl is not None else ""))

    opt = torch.optim.AdamW(opt_groups, lr=float(s2.lr),
                            weight_decay=float(s2.weight_decay))

    # ── Resume pi_ab ─────────────────────────────────────────────────────────
    meta        = resume_or_init(known.resume, pi_ab, opt, device)
    start_epoch = meta.get("epoch", 0)
    global_step = meta.get("step",  0)

    # ── Data loaders ──────────────────────────────────────────────────────────
    loader_asl = None
    loader_ba  = None

    if "asl" in tasks:
        loader_asl = build_easycom_loader(
            easycom_root=getattr(cfg.data, "easycom_root", None),
            batch_size=int(s2.batch_size),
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
            batch_size=int(s2.batch_size),
            T=int(cfg.data.sequence_T),
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_ba=int(cfg.model.n_classes_ba),
            split="train",
        )
        print(f"  BA  loader  : {len(loader_ba)} batches/epoch")

    lambdas  = list(cfg.loss.lambdas)
    # Use the larger loader length as the tau-annealing denominator so the
    # schedule covers the full training regardless of which tasks are active.
    ref_len  = max(
        len(loader_asl) if loader_asl else 0,
        len(loader_ba)  if loader_ba  else 0,
        1,
    )
    n_total  = ref_len * int(s2.epochs)

    print(f"\n{'─'*60}")

    for epoch in range(start_epoch, int(s2.epochs)):

        # ── ASL ───────────────────────────────────────────────────────────────
        if loader_asl is not None:
            for batch_seq in loader_asl:
                tau = anneal_tau(
                    global_step, n_total,
                    tau_start=float(cfg.tau.start),
                    tau_end=float(cfg.tau.end),
                    schedule=str(cfg.tau.schedule),
                )
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab, batch_seq, lambdas, task="asl",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt, device=device,
                    ab_temporal=ab_temporal, adafuse_ctrl=adafuse_ctrl,
                    lam_channel=adafuse_lambda(global_step, n_total, lam_chan_max),
                )
                logger.log(2, epoch, global_step,
                           {f"asl_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── BA ────────────────────────────────────────────────────────────────
        if loader_ba is not None:
            for batch_seq in loader_ba:
                tau = anneal_tau(
                    global_step, n_total,
                    tau_start=float(cfg.tau.start),
                    tau_end=float(cfg.tau.end),
                    schedule=str(cfg.tau.schedule),
                )
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab, batch_seq, lambdas, task="ba",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt, device=device,
                    ab_temporal=ab_temporal, adafuse_ctrl=adafuse_ctrl,
                    lam_channel=adafuse_lambda(global_step, n_total, lam_chan_max),
                )
                logger.log(2, epoch, global_step,
                           {f"ba_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── Checkpoint ────────────────────────────────────────────────────────
        if (epoch + 1) % int(cfg.ckpt.save_every) == 0:
            path = os.path.join(str(cfg.ckpt.dir), f"aslba_e{epoch+1:03d}.pt")
            save_checkpoint(path, pi_ab, opt, global_step, epoch + 1)

    save_checkpoint(
        os.path.join(str(cfg.ckpt.dir), "aslba_final.pt"),
        pi_ab, opt, global_step, int(s2.epochs),
    )
    if adafuse_ctrl is not None:
        # Separate file — the controller is deliberately not part of phi's state_dict.
        save_checkpoint(
            os.path.join(str(cfg.ckpt.dir), "aslba_adafuse_final.pt"),
            adafuse_ctrl, opt, global_step, int(s2.epochs),
        )
    logger.close()

    print(f"\n{'═'*60}")
    print("  ASL/BA Stage-2 Training COMPLETE ✓")
    print(f"  Checkpoint : {cfg.ckpt.dir}/aslba_final.pt")
    print(f"  Log        : {log_path}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
