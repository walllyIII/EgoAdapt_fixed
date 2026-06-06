"""
train_all.py
Unified training launcher for EgoAdapt — runs Stage 1 → 2 → 3 sequentially.

Usage:
    # Full run with default config
    python train_all.py

    # Debug run (fast, CPU, small model)
    python train_all.py --cfg configs/debug.yaml

    # Custom overrides
    python train_all.py --cfg configs/default.yaml train.stage1.lr=1e-3 model.d=128

    # Resume from a checkpoint
    python train_all.py --cfg configs/default.yaml ckpt.resume=checkpoints/stage1_e05.pt

    # Skip to a specific stage
    python train_all.py --cfg configs/debug.yaml --start_stage 2 --ckpt_phi checkpoints/stage1_best.pt
"""

import argparse
import os
import random
import sys

# Make console output robust on non-UTF-8 terminals (e.g. Windows GBK locale),
# where unicode glyphs like ✓/✅/═ would otherwise raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch
from torch.utils.data import DataLoader

# ── Models ────────────────────────────────────────────────────────────────────
from models.fusion import CrossModalStudentPhi
from models.policy_pi_ar import PolicyNetAR
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from models.teachers.tim_teacher import TIMTeacher
from models.teachers.swl_teacher_lite import SWLTeacherLite

# ── Train steps ───────────────────────────────────────────────────────────────
from train.stage1_cfd import train_step as s1_step
from train.stage2_policy_ar import train_step_policy_ar
from train.stage2_policy_avloc_ba import train_step_policy_avloc_ba
from train.stage3_joint import train_step_joint

# ── Losses ────────────────────────────────────────────────────────────────────
from losses.distillation import CFDLossWeights

# ── Data ──────────────────────────────────────────────────────────────────────
from data.datasets import (
    build_epic_loader,
    build_epic_seq_loader,
    build_easycom_loader,
    build_aea_loader,
)

# ── Utils ─────────────────────────────────────────────────────────────────────
from utils.config import parse_args_and_config
from utils.logger import TrainLogger
from utils.schedulers import anneal_tau
from utils.optim import build_adamw, build_joint_optimizer
from utils.ckpt import save_checkpoint, resume_or_init


# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def total_steps(loader, epochs):
    return len(loader) * epochs


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 1 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage1(cfg, phi, teacher, device, logger):
    s1 = cfg.train.stage1
    cfd_w = CFDLossWeights(
        alpha=cfg.loss.alpha,
        beta=cfg.loss.beta,
        T=cfg.loss.T,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    loader = build_epic_loader(
        epic_root=getattr(cfg.data, "epic_root", None),
        annot_dir=getattr(cfg.data, "epic_annot_dir", None),
        batch_size=s1.batch_size,
        split="train",
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        n_classes=cfg.model.n_classes_ar,
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_samples=s1.batch_size * 200,
        visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
        audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 60)),
        num_workers=int(getattr(cfg.data, "num_workers", 2)),
    )
    opt = build_adamw(phi, lr=float(s1.lr), weight_decay=float(s1.weight_decay))

    meta   = resume_or_init(cfg.ckpt.resume, phi, opt, device)
    start_epoch = meta.get("epoch", 0)
    global_step = meta.get("step",  0)
    n_total = total_steps(loader, int(s1.epochs))

    print(f"\n{'═'*60}")
    print(f"  STAGE 1 — Cross-Modal Feature Distillation")
    print(f"  epochs={s1.epochs}  batch={s1.batch_size}  lr={s1.lr}")
    print(f"{'═'*60}")

    for epoch in range(start_epoch, int(s1.epochs)):
        for batch in loader:
            losses = s1_step(phi, teacher, batch, cfd_w, opt, device)
            logger.log(stage=1, epoch=epoch, step=global_step, losses=losses)
            global_step += 1

        # Checkpoint
        if (epoch + 1) % int(cfg.ckpt.save_every) == 0:
            path = os.path.join(cfg.ckpt.dir, f"stage1_e{epoch+1:03d}.pt")
            save_checkpoint(path, phi, opt, global_step, epoch + 1)

    # Save final
    save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_final.pt"), phi, opt, global_step, int(s1.epochs))
    print("  Stage 1 complete ✓")


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 2 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage2(cfg, phi, pi_ar, pi_ab, device, logger, train_tasks=("ar", "asl", "ba")):
    s2 = cfg.train.stage2
    lambdas = list(cfg.loss.lambdas)

    print(f"  Training tasks: {list(train_tasks)}")

    # ── AR loader ─────────────────────────────────────────────────────────────
    loader_ar = build_epic_seq_loader(
        epic_root=getattr(cfg.data, "epic_root", None),
        annot_dir=getattr(cfg.data, "epic_annot_dir", None),
        batch_size=s2.batch_size,
        T=int(cfg.data.sequence_T),
        split="train",
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        n_classes=cfg.model.n_classes_ar,
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_samples=s2.batch_size * int(cfg.data.sequence_T) * 100,
        visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
        audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 60)),
        num_workers=int(getattr(cfg.data, "num_workers", 2)),
    )

    # ── ASL loader (EasyCom) ──────────────────────────────────────────────────
    loader_asl = build_easycom_loader(
        easycom_root=getattr(cfg.data, "easycom_root", None),
        batch_size=s2.batch_size,
        T=int(cfg.data.sequence_T),
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        behavior_T=cfg.model.behavior_T,
        n_classes_asl=cfg.model.n_classes_asl,
        split="train",
    )

    # ── BA loader (AEA) ───────────────────────────────────────────────────────
    loader_ba = build_aea_loader(
        aea_root=getattr(cfg.data, "aea_root", None),
        batch_size=s2.batch_size,
        T=int(cfg.data.sequence_T),
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        behavior_T=cfg.model.behavior_T,
        n_classes_ba=cfg.model.n_classes_ba,
        split="train",
    )

    opt_ar = build_adamw(pi_ar, lr=float(s2.lr), weight_decay=float(s2.weight_decay))
    opt_ab = build_adamw(pi_ab, lr=float(s2.lr), weight_decay=float(s2.weight_decay))

    n_total_ar = total_steps(loader_ar, int(s2.epochs))
    global_step = 0

    print(f"\n{'═'*60}")
    print(f"  STAGE 2 — Policy Learning (AR + ASL + BA)")
    print(f"  epochs={s2.epochs}  batch={s2.batch_size}  lr={s2.lr}")
    print(f"{'═'*60}")

    for epoch in range(int(s2.epochs)):
        # ── AR ────────────────────────────────────────────────────────────────
        if "ar" in train_tasks:
            for batch_seq in loader_ar:
                tau = anneal_tau(
                    global_step, n_total_ar,
                    tau_start=float(cfg.tau.start),
                    tau_end=float(cfg.tau.end),
                    schedule=str(cfg.tau.schedule),
                )
                losses = train_step_policy_ar(
                    phi, pi_ar, batch_seq, lambdas,
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ar, device=device,
                )
                logger.log(2, epoch, global_step, {f"ar_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── ASL ───────────────────────────────────────────────────────────────
        if "asl" in train_tasks:
            for batch_seq in loader_asl:
                tau = anneal_tau(global_step, n_total_ar, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab, batch_seq, lambdas, task="asl",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ab, device=device,
                )
                logger.log(2, epoch, global_step, {f"asl_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── BA ────────────────────────────────────────────────────────────────
        if "ba" in train_tasks:
            for batch_seq in loader_ba:
                tau = anneal_tau(global_step, n_total_ar, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab, batch_seq, lambdas, task="ba",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ab, device=device,
                )
                logger.log(2, epoch, global_step, {f"ba_{k}": v for k, v in losses.items()})
                global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0:
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_e{epoch+1:03d}.pt"), pi_ar, opt_ar, global_step, epoch + 1)
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_pi_ab_e{epoch+1:03d}.pt"), pi_ab, opt_ab, global_step, epoch + 1)

    save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_final.pt"),       pi_ar, opt_ar, global_step, int(s2.epochs))
    save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_pi_ab_final.pt"), pi_ab, opt_ab, global_step, int(s2.epochs))
    print("  Stage 2 complete ✓")


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 3 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage3(cfg, phi, pi_ar, teacher, device, logger):
    """Stage-3 joint finetuning of phi + policy (Eq. 11).

    Scope note: genuine joint training — where *both* phi and the policy receive
    gradients — is well-defined only for AR, the task with a real (TIM) teacher.
    The ASL/BA joint paths in train_step_joint either need an ASL teacher (not
    wired here) or detach phi features (BA), so ASL/BA keep their Stage-2
    policies (pi_ab). We persist the jointly-finetuned pi_ar below so evaluation
    pairs the Stage-3 phi with its matching Stage-3 AR policy.
    """
    s3 = cfg.train.stage3
    lambdas = list(cfg.loss.lambdas)
    cfd_w   = CFDLossWeights(alpha=float(cfg.loss.alpha), beta=float(cfg.loss.beta), T=float(cfg.loss.T))

    loader = build_epic_seq_loader(
        epic_root=getattr(cfg.data, "epic_root", None),
        annot_dir=getattr(cfg.data, "epic_annot_dir", None),
        batch_size=s3.batch_size,
        T=int(cfg.data.sequence_T),
        split="train",
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        n_classes=cfg.model.n_classes_ar,
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_samples=s3.batch_size * int(cfg.data.sequence_T) * 100,
        visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
        audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 60)),
        num_workers=int(getattr(cfg.data, "num_workers", 0)),
    )
    opt     = build_joint_optimizer(
        phi, pi_ar,
        lr_phi=float(s3.lr_phi), lr_pi=float(s3.lr_pi),
        weight_decay=float(s3.weight_decay),
    )

    n_total     = total_steps(loader, int(s3.epochs))
    global_step = 0
    T_seq       = int(cfg.data.sequence_T)
    n_classes   = int(cfg.model.n_classes_ar)

    print(f"\n{'═'*60}")
    print(f"  STAGE 3 — Joint Finetuning (phi + pi_ar)")
    print(f"  epochs={s3.epochs}  batch={s3.batch_size}  lr_phi={s3.lr_phi}  lr_pi={s3.lr_pi}")
    print(f"{'═'*60}")

    for epoch in range(int(s3.epochs)):
        for batch_seq in loader:
            B_actual = batch_seq["I_seq"].shape[0]
            T_actual = batch_seq["I_seq"].shape[1]

            # Call TIM teacher once per batch using the averaged features from the
            # sequence (already averaged across T frames by SequenceDatasetWrapper).
            with torch.no_grad():
                t_out = teacher(batch_seq.get("teacher_inputs"))
                # Expand (B, C) → (B, T, C) so train_step_joint receives per-frame logits
                t_logits = t_out["logits"].to(device)               # (B, C)
                teacher_logits_seq = t_logits.unsqueeze(1).expand(
                    B_actual, T_actual, n_classes
                ).contiguous()

            tau = anneal_tau(global_step, n_total, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
            losses = train_step_joint(
                phi, pi_ar, batch_seq, teacher_logits_seq,
                cfd_w=cfd_w,
                lambdas=lambdas,
                gamma_miscls=float(cfg.loss.gamma_miscls),
                tau=tau,
                eta1=float(cfg.loss.eta1),
                eta2=float(cfg.loss.eta2),
                optimizer=opt,
                device=device,
            )
            logger.log(3, epoch, global_step, losses)
            global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0:
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_e{epoch+1:03d}.pt"),
                            phi, opt, global_step, epoch + 1)
            # Also persist the jointly-finetuned AR policy (was previously lost).
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_pi_ar_e{epoch+1:03d}.pt"),
                            pi_ar, opt, global_step, epoch + 1)

    save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_final.pt"), phi, opt, global_step, int(s3.epochs))
    # Persist the jointly-finetuned AR policy so evaluate.py can load the Stage-3
    # pi_ar (matching the Stage-3 phi); otherwise eval mixes Stage-3 phi with a
    # stale Stage-2 policy.
    save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_pi_ar_final.pt"), pi_ar, opt, global_step, int(s3.epochs))
    print("  Stage 3 complete ✓")


# ─────────────────────────────────────────────────────────────────────────────
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def main():
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--start_stage",  type=int, default=1, choices=[1, 2, 3])
    extra_parser.add_argument("--ckpt_phi",     default=None, help="Pre-load phi weights")
    extra_parser.add_argument("--ckpt_pi_ar",   default=None, help="Pre-load pi_ar weights for stage 3")
    extra_parser.add_argument("--ckpt_pi_ab",   default=None, help="Pre-load pi_ab weights for stage 2")
    extra_parser.add_argument("--train_tasks",  default="ar,asl,ba",
                              help="Comma-separated tasks to train in stage 2: ar,asl,ba (default: all)")
    known, remaining = extra_parser.parse_known_args()

    # parse_args_and_config handles --cfg and key=value overrides
    import sys
    sys.argv = [sys.argv[0]] + remaining
    cfg, _ = parse_args_and_config()

    set_seed(int(cfg.train.seed))
    device = str(cfg.train.device)
    d      = int(cfg.model.d)
    os.makedirs(str(cfg.ckpt.dir), exist_ok=True)

    log_path = os.path.join(str(cfg.ckpt.dir), "train_log.csv")
    logger   = TrainLogger(csv_path=log_path, print_every=int(cfg.log.print_every))

    print("\n" + "═" * 60)
    print("  EgoAdapt — Training Launcher")
    print("═" * 60)
    print(f"  device      : {device}")
    print(f"  feature dim : {d}")
    print(f"  start stage : {known.start_stage}")
    print(f"  ckpt dir    : {cfg.ckpt.dir}")

    # ── Build shared models ───────────────────────────────────────────────────
    phi = CrossModalStudentPhi(
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        d=d,
        audio_channels=int(cfg.model.audio_channels),
        behavior_dim=int(cfg.model.behavior_dim),
        behavior_T=int(cfg.model.behavior_T),
        dropout=float(cfg.model.dropout),
    ).to(device)

    pi_ar = PolicyNetAR(d_feat=d, n_modalities=3).to(device)
    pi_ab = PolicyNetASL_BA(
        d_feat=d, n_modalities=3,
        n_classes_asl=int(cfg.model.n_classes_asl),
        n_classes_ba=int(cfg.model.n_classes_ba),
    ).to(device)

    if known.ckpt_phi:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_phi, phi, device=device, strict=False)
    if known.ckpt_pi_ar:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ar, pi_ar, device=device, strict=False)
    if known.ckpt_pi_ab:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ab, pi_ab, device=device, strict=False)

    # ── Teachers ─────────────────────────────────────────────────────────────
    teacher = TIMTeacher(
        cfg={"num_classes": int(cfg.model.n_classes_ar)},
        ckpt_path="external/TIM/checkpoints/epic_100_epic_sounds.pth.tar",
        device=device,
    )

    # ── Run stages ───────────────────────────────────────────────────────────
    if known.start_stage <= 1:
        run_stage1(cfg, phi, teacher, device, logger)

    if known.start_stage <= 2:
        train_tasks = [t.strip() for t in known.train_tasks.split(",")]
        run_stage2(cfg, phi, pi_ar, pi_ab, device, logger, train_tasks=train_tasks)

    if known.start_stage <= 3:
        run_stage3(cfg, phi, pi_ar, teacher, device, logger)

    logger.close()

    print(f"\n{'═'*60}")
    print("  ALL STAGES COMPLETE ✅")
    print(f"  Logs saved to: {log_path}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
