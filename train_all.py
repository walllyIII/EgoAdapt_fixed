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
from models.fusion import CrossModalStudentPhi, TemporalKeyframeHead
from models.policy_pi_ar import PolicyNetAR
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from models.teachers.tim_teacher import TIMTeacher
from models.teachers.swl_teacher_lite import SWLTeacherLite

# ── Train steps ───────────────────────────────────────────────────────────────
from train.stage1_cfd import train_step as s1_step
from train.stage1_cfd import train_step_seq as s1_step_seq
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
from utils.logger import TrainLogger, NullLogger
from utils.schedulers import anneal_tau
from utils.optim import build_adamw, build_joint_optimizer
from utils.ckpt import save_checkpoint, resume_or_init
from utils.distributed import (
    init_distributed, is_main_process, get_world_size,
    barrier, cleanup, unwrap, wrap_ddp, set_epoch,
)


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
def run_stage1(cfg, phi, recognizer, teacher, device, logger, ctx):
    s1 = cfg.train.stage1
    cfd_w = CFDLossWeights(
        alpha=cfg.loss.alpha,
        beta=cfg.loss.beta,
        T=cfg.loss.T,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    # Stage 1 trains on SEQUENCES (T per-frame inputs aggregated) so φ is distilled
    # exactly the way AR is evaluated (per-frame logits → mean), removing the
    # pooled-vs-per-frame train/eval mismatch. See train_step_seq.
    loader = build_epic_seq_loader(
        epic_root=getattr(cfg.data, "epic_root", None),
        annot_dir=getattr(cfg.data, "epic_annot_dir", None),
        batch_size=s1.batch_size,
        T=int(cfg.data.sequence_T),
        split="train",
        img_size=cfg.data.img_size,
        audio_T=cfg.data.audio_T,
        n_classes=cfg.model.n_classes_ar,
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_samples=s1.batch_size * 200,
        visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
        audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 12)),
        epic_audio_root=getattr(cfg.data, "epic_audio_root", None),
        student_visual_feats=int(getattr(cfg.model, "visual_feat_dim", 0)) > 0,
        visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or 2048,
        num_workers=int(getattr(cfg.data, "num_workers", 2)),
        distributed=ctx["distributed"],
    )

    # Wrap phi AND the temporal recognizer in DDP (both trained in Stage 1). Each is
    # its own DDP module so both get their gradients all-reduced when called via
    # forward inside the step. The single optimizer covers both.
    phi_ddp   = wrap_ddp(phi, ctx["local_rank"])
    recog_ddp = wrap_ddp(recognizer, ctx["local_rank"])
    opt = build_adamw(torch.nn.ModuleList([phi, recognizer]),
                      lr=float(s1.lr), weight_decay=float(s1.weight_decay))

    meta   = resume_or_init(cfg.ckpt.resume, unwrap(phi_ddp), opt, device)
    start_epoch = meta.get("epoch", 0)
    global_step = meta.get("step",  0)
    n_total = total_steps(loader, int(s1.epochs))

    if is_main_process():
        print(f"\n{'═'*60}")
        print(f"  STAGE 1 — Cross-Modal Feature Distillation")
        print(f"  epochs={s1.epochs}  batch/gpu={s1.batch_size}  gpus={get_world_size()}  lr={s1.lr}")
        print(f"{'═'*60}")

    for epoch in range(start_epoch, int(s1.epochs)):
        set_epoch(loader, epoch)
        for batch in loader:
            losses = s1_step_seq(phi_ddp, teacher, batch, cfd_w, opt, device,
                                 recognizer=recog_ddp)
            logger.log(stage=1, epoch=epoch, step=global_step, losses=losses)
            global_step += 1

        # Checkpoint (rank 0 only; save the unwrapped module's weights)
        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage1_e{epoch+1:03d}.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1)
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage1_recog_e{epoch+1:03d}.pt"),
                            unwrap(recog_ddp), opt, global_step, epoch + 1)

    # Save final
    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_final.pt"), unwrap(phi_ddp), opt, global_step, int(s1.epochs))
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_recog_final.pt"), unwrap(recog_ddp), opt, global_step, int(s1.epochs))
        print("  Stage 1 complete ✓")
    barrier()


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 2 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage2(cfg, phi, pi_ar, pi_ab, recognizer, device, logger, ctx, train_tasks=("ar", "asl", "ba")):
    s2 = cfg.train.stage2
    lambdas   = list(cfg.loss.lambdas)
    lam_frame = float(getattr(cfg.loss, "lambda_frame", 1.0))   # AR keyframe budget

    if is_main_process():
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
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 12)),
        epic_audio_root=getattr(cfg.data, "epic_audio_root", None),
        student_visual_feats=int(getattr(cfg.model, "visual_feat_dim", 0)) > 0,
        visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or 2048,
        num_workers=int(getattr(cfg.data, "num_workers", 2)),
        distributed=ctx["distributed"],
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
        distributed=ctx["distributed"],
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
        distributed=ctx["distributed"],
    )

    # phi is frozen here (eval + no_grad inside the steps) → not DDP-wrapped.
    # Only the policy nets receive gradients, so only they need DDP all-reduce.
    pi_ar_ddp = wrap_ddp(pi_ar, ctx["local_rank"])
    pi_ab_ddp = wrap_ddp(pi_ab, ctx["local_rank"])
    opt_ar = build_adamw(pi_ar_ddp, lr=float(s2.lr), weight_decay=float(s2.weight_decay))
    opt_ab = build_adamw(pi_ab_ddp, lr=float(s2.lr), weight_decay=float(s2.weight_decay))

    # Tau anneals over the WHOLE stage: global_step counts every AR+ASL+BA batch,
    # so the denominator must too. Previously it only counted AR steps, which made
    # tau collapse to tau_end almost immediately once ASL/BA steps were added.
    steps_per_epoch = (
        (len(loader_ar)  if "ar"  in train_tasks else 0)
        + (len(loader_asl) if "asl" in train_tasks else 0)
        + (len(loader_ba)  if "ba"  in train_tasks else 0)
    )
    n_total = max(steps_per_epoch * int(s2.epochs), 1)
    global_step = 0

    if is_main_process():
        print(f"\n{'═'*60}")
        print(f"  STAGE 2 — Policy Learning (AR + ASL + BA)")
        print(f"  epochs={s2.epochs}  batch/gpu={s2.batch_size}  gpus={get_world_size()}  lr={s2.lr}")
        print(f"{'═'*60}")

    for epoch in range(int(s2.epochs)):
        set_epoch(loader_ar, epoch)
        set_epoch(loader_asl, epoch)
        set_epoch(loader_ba, epoch)
        # ── AR ────────────────────────────────────────────────────────────────
        if "ar" in train_tasks:
            for batch_seq in loader_ar:
                tau = anneal_tau(
                    global_step, n_total,
                    tau_start=float(cfg.tau.start),
                    tau_end=float(cfg.tau.end),
                    schedule=str(cfg.tau.schedule),
                )
                losses = train_step_policy_ar(
                    phi, pi_ar_ddp, batch_seq, lam_frame,
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ar, device=device,
                    recognizer=recognizer,
                )
                logger.log(2, epoch, global_step, {f"ar_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── ASL ───────────────────────────────────────────────────────────────
        if "asl" in train_tasks:
            for batch_seq in loader_asl:
                tau = anneal_tau(global_step, n_total, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab_ddp, batch_seq, lambdas, task="asl",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ab, device=device,
                )
                logger.log(2, epoch, global_step, {f"asl_{k}": v for k, v in losses.items()})
                global_step += 1

        # ── BA ────────────────────────────────────────────────────────────────
        if "ba" in train_tasks:
            for batch_seq in loader_ba:
                tau = anneal_tau(global_step, n_total, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
                losses = train_step_policy_avloc_ba(
                    phi, pi_ab_ddp, batch_seq, lambdas, task="ba",
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau, optimizer=opt_ab, device=device,
                )
                logger.log(2, epoch, global_step, {f"ba_{k}": v for k, v in losses.items()})
                global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_e{epoch+1:03d}.pt"), unwrap(pi_ar_ddp), opt_ar, global_step, epoch + 1)
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_pi_ab_e{epoch+1:03d}.pt"), unwrap(pi_ab_ddp), opt_ab, global_step, epoch + 1)

    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_final.pt"),       unwrap(pi_ar_ddp), opt_ar, global_step, int(s2.epochs))
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_pi_ab_final.pt"), unwrap(pi_ab_ddp), opt_ab, global_step, int(s2.epochs))
        print("  Stage 2 complete ✓")
    barrier()


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 3 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage3(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx):
    """Stage-3 joint finetuning of phi + policy (Eq. 11).

    Scope note: genuine joint training — where *both* phi and the policy receive
    gradients — is well-defined only for AR, the task with a real (TIM) teacher.
    The ASL/BA joint paths in train_step_joint either need an ASL teacher (not
    wired here) or detach phi features (BA), so ASL/BA keep their Stage-2
    policies (pi_ab). We persist the jointly-finetuned pi_ar below so evaluation
    pairs the Stage-3 phi with its matching Stage-3 AR policy.
    """
    s3 = cfg.train.stage3
    lambdas   = list(cfg.loss.lambdas)
    lam_frame = float(getattr(cfg.loss, "lambda_frame", 1.0))   # AR keyframe budget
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
        feat_stride=int(getattr(cfg.data, "epic_feat_stride", 12)),
        epic_audio_root=getattr(cfg.data, "epic_audio_root", None),
        student_visual_feats=int(getattr(cfg.model, "visual_feat_dim", 0)) > 0,
        visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or 2048,
        num_workers=int(getattr(cfg.data, "num_workers", 0)),
        distributed=ctx["distributed"],
    )

    # Joint finetuning: phi, the temporal recognizer AND pi_ar receive gradients →
    # wrap all three in DDP (each called via forward inside the step, so each syncs).
    phi_ddp   = wrap_ddp(phi,        ctx["local_rank"])
    recog_ddp = wrap_ddp(recognizer, ctx["local_rank"])
    pi_ar_ddp = wrap_ddp(pi_ar,      ctx["local_rank"])
    # Single optimizer: phi + recognizer at lr_phi (recognition model), pi at lr_pi.
    opt = torch.optim.AdamW([
        {"params": unwrap(phi_ddp).parameters(),   "lr": float(s3.lr_phi),
         "weight_decay": float(s3.weight_decay)},
        {"params": unwrap(recog_ddp).parameters(), "lr": float(s3.lr_phi),
         "weight_decay": float(s3.weight_decay)},
        {"params": unwrap(pi_ar_ddp).parameters(), "lr": float(s3.lr_pi),
         "weight_decay": float(s3.weight_decay)},
    ])

    n_total     = total_steps(loader, int(s3.epochs))
    global_step = 0
    T_seq       = int(cfg.data.sequence_T)
    n_classes   = int(cfg.model.n_classes_ar)

    if is_main_process():
        print(f"\n{'═'*60}")
        print(f"  STAGE 3 — Joint Finetuning (phi + pi_ar)")
        print(f"  epochs={s3.epochs}  batch/gpu={s3.batch_size}  gpus={get_world_size()}  lr_phi={s3.lr_phi}  lr_pi={s3.lr_pi}")
        print(f"{'═'*60}")

    for epoch in range(int(s3.epochs)):
        set_epoch(loader, epoch)
        for batch_seq in loader:
            B_actual = batch_seq["I_seq"].shape[0]
            T_actual = batch_seq["I_seq"].shape[1]

            # Call TIM teacher once per batch. teacher_inputs carries the action
            # segment's own feature window (all T frames are draws from one segment,
            # so there is no longer an average over unrelated clips).
            with torch.no_grad():
                t_out = teacher(batch_seq.get("teacher_inputs"))
                # Expand (B, C) → (B, T, C) so train_step_joint receives per-frame logits
                t_logits = t_out["logits"].to(device)               # (B, C)
                teacher_logits_seq = t_logits.unsqueeze(1).expand(
                    B_actual, T_actual, n_classes
                ).contiguous()
                teacher_z = t_out.get("z")                          # (B, D_teacher) or None
                # TIM also predicts noun logits — distil them too (None if the
                # teacher checkpoint has no noun head).
                t_logits_noun = t_out.get("logits_noun")
                teacher_logits_noun_seq = (
                    t_logits_noun.to(device).unsqueeze(1)
                    .expand(B_actual, T_actual, t_logits_noun.shape[-1]).contiguous()
                    if t_logits_noun is not None else None
                )

            tau = anneal_tau(global_step, n_total, float(cfg.tau.start), float(cfg.tau.end), str(cfg.tau.schedule))
            losses = train_step_joint(
                phi_ddp, pi_ar_ddp, batch_seq, teacher_logits_seq,
                cfd_w=cfd_w,
                teacher_z=teacher_z,
                teacher_logits_noun=teacher_logits_noun_seq,
                lambdas=lambdas,
                lam_frame=lam_frame,
                gamma_miscls=float(cfg.loss.gamma_miscls),
                tau=tau,
                eta1=float(cfg.loss.eta1),
                eta2=float(cfg.loss.eta2),
                optimizer=opt,
                device=device,
                recognizer=recog_ddp,
            )
            logger.log(3, epoch, global_step, losses)
            global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_e{epoch+1:03d}.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1)
            # Also persist the jointly-finetuned AR policy (was previously lost).
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_pi_ar_e{epoch+1:03d}.pt"),
                            unwrap(pi_ar_ddp), opt, global_step, epoch + 1)
            # …and the jointly-finetuned temporal recognizer (needed by evaluate.py).
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_recog_e{epoch+1:03d}.pt"),
                            unwrap(recog_ddp), opt, global_step, epoch + 1)

    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_final.pt"), unwrap(phi_ddp), opt, global_step, int(s3.epochs))
        # Persist the jointly-finetuned AR policy so evaluate.py can load the Stage-3
        # pi_ar (matching the Stage-3 phi); otherwise eval mixes Stage-3 phi with a
        # stale Stage-2 policy.
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_pi_ar_final.pt"), unwrap(pi_ar_ddp), opt, global_step, int(s3.epochs))
        # The recognizer is what produces the AR prediction at eval — persist it too.
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_recog_final.pt"), unwrap(recog_ddp), opt, global_step, int(s3.epochs))
        print("  Stage 3 complete ✓")
    barrier()


# ─────────────────────────────────────────────────────────────────────────────
# ── MAIN ──────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def main():
    extra_parser = argparse.ArgumentParser(add_help=False)
    extra_parser.add_argument("--start_stage",  type=int, default=1, choices=[1, 2, 3])
    extra_parser.add_argument("--ckpt_phi",     default=None, help="Pre-load phi weights")
    extra_parser.add_argument("--ckpt_pi_ar",   default=None, help="Pre-load pi_ar weights for stage 3")
    extra_parser.add_argument("--ckpt_pi_ab",   default=None, help="Pre-load pi_ab weights for stage 2")
    extra_parser.add_argument("--ckpt_recog",   default=None,
                              help="Pre-load temporal recognizer weights (required when "
                                   "starting at stage 2/3 with an existing phi)")
    extra_parser.add_argument("--train_tasks",  default="ar,asl,ba",
                              help="Comma-separated tasks to train in stage 2: ar,asl,ba (default: all)")
    known, remaining = extra_parser.parse_known_args()

    # parse_args_and_config handles --cfg and key=value overrides
    import sys
    sys.argv = [sys.argv[0]] + remaining
    cfg, _ = parse_args_and_config()

    # ── Distributed setup (no-op unless launched via torchrun) ────────────────
    ctx = init_distributed()
    # Under torchrun each rank pins its own GPU (cuda:LOCAL_RANK); otherwise the
    # device comes from the config (cpu | cuda | cuda:0).
    device = ctx["device"] if ctx["distributed"] else str(cfg.train.device)

    set_seed(int(cfg.train.seed))
    d      = int(cfg.model.d)
    os.makedirs(str(cfg.ckpt.dir), exist_ok=True)

    # Only rank 0 writes the CSV/stdout log; other ranks get a no-op logger.
    log_path = os.path.join(str(cfg.ckpt.dir), "train_log.csv")
    logger   = (TrainLogger(csv_path=log_path, print_every=int(cfg.log.print_every))
                if is_main_process() else NullLogger())

    if is_main_process():
        print("\n" + "═" * 60)
        print("  EgoAdapt — Training Launcher")
        print("═" * 60)
        print(f"  device      : {device}")
        print(f"  world size  : {get_world_size()} gpu(s)  (distributed={ctx['distributed']})")
        print(f"  feature dim : {d}")
        print(f"  start stage : {known.start_stage}")
        print(f"  ckpt dir    : {cfg.ckpt.dir}")

    # ── Teacher (built first so its feature dim can size phi.align_proj) ───────
    teacher = TIMTeacher(
        cfg={"num_classes": int(cfg.model.n_classes_ar)},
        ckpt_path="external/TIM/checkpoints/epic_100_epic_sounds.pth.tar",
        device=device,
    )
    if is_main_process():
        if teacher.feature_dim:
            print(f"  teacher     : TIM (feature_dim={teacher.feature_dim}) — "
                  "feature distillation ENABLED")
        else:
            print("  teacher     : TIM unavailable — feature distillation DISABLED "
                  "(KD+CE only)")

    # ── Build shared models ───────────────────────────────────────────────────
    phi = CrossModalStudentPhi(
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        d=d,
        audio_channels=int(cfg.model.audio_channels),
        behavior_dim=int(cfg.model.behavior_dim),
        behavior_T=int(cfg.model.behavior_T),
        dropout=float(cfg.model.dropout),
        teacher_feat_dim=teacher.feature_dim,
        visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or None,
    ).to(device)

    pi_ar = PolicyNetAR(d_feat=d).to(device)
    # Temporal AR recognizer (TeMPLe head): reasons jointly over the KEPT keyframes so
    # policy selection actually drives the prediction. Shared across all 3 stages.
    recognizer = TemporalKeyframeHead(
        d=d,
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_layers=int(getattr(cfg.model, "recog_layers", 2)),
        dropout=float(cfg.model.dropout),
    ).to(device)
    pi_ab = PolicyNetASL_BA(
        d_feat=d, n_modalities=3,
        n_classes_asl=int(cfg.model.n_classes_asl),
        n_classes_ba=int(cfg.model.n_classes_ba),
    ).to(device)

    if known.ckpt_phi:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_phi, phi, device=device, strict=False)
    if known.ckpt_recog:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_recog, recognizer, device=device, strict=False)
    if known.ckpt_pi_ar:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ar, pi_ar, device=device, strict=False)
    if known.ckpt_pi_ab:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ab, pi_ab, device=device, strict=False)

    if known.start_stage > 1 and not known.ckpt_recog and is_main_process():
        print("\n[WARNING] Starting at stage >= 2 without --ckpt_recog: the temporal "
              "recognizer is RANDOM. AR results will be meaningless until you pass the "
              "stage-1 recognizer (checkpoints/stage1_recog_final.pt).\n")

    # ── Run stages ───────────────────────────────────────────────────────────
    if known.start_stage <= 1:
        run_stage1(cfg, phi, recognizer, teacher, device, logger, ctx)

    if known.start_stage <= 2:
        train_tasks = [t.strip() for t in known.train_tasks.split(",")]
        run_stage2(cfg, phi, pi_ar, pi_ab, recognizer, device, logger, ctx, train_tasks=train_tasks)

    if known.start_stage <= 3:
        run_stage3(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx)

    logger.close()

    if is_main_process():
        print(f"\n{'═'*60}")
        print("  ALL STAGES COMPLETE ✅")
        print(f"  Logs saved to: {log_path}")
        print(f"{'═'*60}\n")

    cleanup()


if __name__ == "__main__":
    main()
