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
from contextlib import nullcontext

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
from models.adafuse import build_adafuse, adafuse_lambda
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
from utils.schedulers import anneal_tau, cosine_warmup_multiplier
from utils.ema import ModelEma
from utils.optim import build_adamw, build_joint_optimizer
from utils.ckpt import save_checkpoint, resume_or_init
from utils.distributed import (
    init_distributed, is_main_process, get_world_size,
    barrier, cleanup, unwrap, wrap_ddp, set_epoch,
)
from utils.inline_eval import build_val_loaders, run_inline_eval


# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def total_steps(loader, epochs):
    return len(loader) * epochs


def eval_settings(cfg):
    """Read the (optional) ``eval:`` config block, with backward-compatible defaults
    so configs that predate it still run. tau defaults to ``tau.end`` — the same
    sharp inference temperature evaluate.py uses — so the val curve is comparable
    across epochs (a moving tau would confound model change with temperature change)."""
    ev = getattr(cfg, "eval", None)

    def _get(name, default):
        return getattr(ev, name, default) if ev is not None else default

    max_b = _get("max_batches", 50)
    tau   = _get("tau", None)
    return {
        "enabled":      bool(_get("enabled", True)),
        "every_epochs": int(_get("every_epochs", 5)),
        "max_batches":  int(max_b) if max_b is not None else None,
        "batch_size":   int(_get("batch_size", 4)),
        "tau":          float(tau) if tau is not None else float(cfg.tau.end),
    }


def _eval_logger(ctx, stage):
    """Get-or-create a per-STAGE eval CSV logger. Separate files (eval_log_stageN.csv)
    because each stage logs a different metric set (S1: AR only; S2: AR+ASL+BA; S3: AR)
    — one shared CSV can't hold a stable column schema, but per-stage files can. Huge
    print_every → the logger never double-prints (the tables come from print_*_results)."""
    loggers = ctx["eval_loggers"]
    if stage not in loggers:
        if is_main_process():
            path = os.path.join(ctx["eval_log_dir"], f"eval_log_stage{stage}.csv")
            loggers[stage] = TrainLogger(csv_path=path, print_every=10**9)
        else:
            loggers[stage] = NullLogger()
    return loggers[stage]


def _maybe_eval(*, stage, epoch, n_epochs, step, ctx, tasks, models,
                val_loaders, device, no_policy_ar):
    """Run periodic eval on rank 0 when this epoch hits the interval OR is the stage's
    last epoch. Returns the AR primary score (or None). No-op on non-main ranks / when
    eval is disabled."""
    ev = ctx["eval"]
    if not (ev["enabled"] and is_main_process()):
        return None
    is_last = (epoch + 1) == int(n_epochs)
    if not ((epoch + 1) % ev["every_epochs"] == 0 or is_last):
        return None
    return run_inline_eval(
        stage=stage, epoch=epoch + 1, step=step, tasks=tasks,
        models=models, loaders=val_loaders, device=device,
        tau=ev["tau"], max_batches=ev["max_batches"],
        logger=_eval_logger(ctx, stage), no_policy_ar=no_policy_ar,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 1 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def build_lr_scheduler(cfg, opt, n_total):
    """LambdaLR with linear warmup + cosine decay, or None when disabled.

    ``train.warmup_frac`` (default 0.05) of the stage's steps are warmup. Set
    ``train.lr_schedule: none`` to restore the previous constant-LR behaviour.
    """
    if str(getattr(cfg.train, "lr_schedule", "cosine")).lower() in ("none", "off", ""):
        return None
    warmup = int(float(getattr(cfg.train, "warmup_frac", 0.05)) * max(n_total, 1))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: cosine_warmup_multiplier(step, warmup, max(n_total, 1))
    )


def run_stage1(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx):
    s1 = cfg.train.stage1
    cfd_w = CFDLossWeights(
        alpha=cfg.loss.alpha,
        beta=cfg.loss.beta,
        T=cfg.loss.T,
        label_smoothing=float(getattr(cfg.loss, "label_smoothing", 0.0)),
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

    # Wrap phi AND the temporal recognizer in DDP (both trained in Stage 1, when the
    # recognizer exists — "fixed" mode). Each is its own DDP module so both get their
    # gradients all-reduced when called via forward inside the step. The single
    # optimizer covers both. In "paper" mode (recognizer=None) only phi is wrapped.
    phi_ddp   = wrap_ddp(phi, ctx["local_rank"])
    recog_ddp = wrap_ddp(recognizer, ctx["local_rank"]) if recognizer is not None else None
    trainable = [phi] + ([recognizer] if recognizer is not None else [])
    opt = build_adamw(torch.nn.ModuleList(trainable),
                      lr=float(s1.lr), weight_decay=float(s1.weight_decay),
                      backbone_lr_mult=float(getattr(cfg.train, "backbone_lr_mult", 1.0)))

    meta   = resume_or_init(cfg.ckpt.resume, unwrap(phi_ddp), opt, device)
    start_epoch = meta.get("epoch", 0)
    global_step = meta.get("step",  0)
    n_total = total_steps(loader, int(s1.epochs))
    sched   = build_lr_scheduler(cfg, opt, n_total)
    # AR has no behavior modality; drop its constant z_b from the fusion (model.ar_use_behavior).
    ar_use_beh = bool(getattr(cfg.model, "ar_use_behavior", True))
    _ema_decay = float(getattr(cfg.train, "ema_decay", 0.0))
    ema = ModelEma(unwrap(phi_ddp), decay=_ema_decay) if _ema_decay > 0 else None

    # In-training eval: AR only (no policy trained yet → keep all frames). Build the
    # val loader once (rank 0) and track the best AR score for stage1_best.pt.
    do_eval     = ctx["eval"]["enabled"] and is_main_process()
    val_loaders = build_val_loaders(cfg, ("ar",), ctx["eval"]["batch_size"]) if do_eval else {}
    best_score  = -float("inf")

    if is_main_process():
        print(f"\n{'═'*60}")
        print(f"  STAGE 1 — Cross-Modal Feature Distillation")
        print(f"  epochs={s1.epochs}  batch/gpu={s1.batch_size}  gpus={get_world_size()}  lr={s1.lr}")
        print(f"{'═'*60}")

    for epoch in range(start_epoch, int(s1.epochs)):
        set_epoch(loader, epoch)
        for batch in loader:
            losses = s1_step_seq(phi_ddp, teacher, batch, cfd_w, opt, device,
                                 recognizer=recog_ddp, use_behavior=ar_use_beh)
            logger.log(stage=1, epoch=epoch, step=global_step, losses=losses)
            if sched is not None:
                sched.step()
            if ema is not None:
                ema.update(phi_ddp)
            global_step += 1

        # Checkpoint (rank 0 only; save the unwrapped module's weights)
        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage1_e{epoch+1:03d}.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1)
            if recog_ddp is not None:
                save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage1_recog_e{epoch+1:03d}.pt"),
                                unwrap(recog_ddp), opt, global_step, epoch + 1)

        # ── Periodic eval (rank 0) — pass UNWRAPPED modules (no DDP forward) ──────
        # Evaluate (and checkpoint-select on) the EMA weights when EMA is enabled —
        # they are what should ship, so model selection must see them.
        _eval_ctx = ema.swapped_in(phi_ddp) if ema is not None else nullcontext()
        with _eval_ctx:
            score = _maybe_eval(
                stage=1, epoch=epoch, n_epochs=s1.epochs, step=global_step, ctx=ctx,
                tasks=("ar",),
                models={"phi": unwrap(phi_ddp), "pi_ar": pi_ar,
                        "recognizer": unwrap(recog_ddp), "pi_ab": None},
                val_loaders=val_loaders, device=device, no_policy_ar=True,
            )
            if ema is not None and is_main_process():
                save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_ema.pt"),
                                unwrap(phi_ddp), opt, global_step, epoch + 1)
        if score is not None and score > best_score:
            best_score = score
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_best.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1,
                            extra={"eval_ar_score": score})
            if recog_ddp is not None:
                save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_recog_best.pt"),
                                unwrap(recog_ddp), opt, global_step, epoch + 1,
                                extra={"eval_ar_score": score})
        if ctx["eval"]["enabled"]:
            barrier()   # all ranks resync before the next epoch

    # Save final
    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_final.pt"), unwrap(phi_ddp), opt, global_step, int(s1.epochs))
        if recog_ddp is not None:
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage1_recog_final.pt"), unwrap(recog_ddp), opt, global_step, int(s1.epochs))
        print("  Stage 1 complete ✓")
    barrier()


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 2 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage2(cfg, phi, pi_ar, pi_ab, recognizer, device, logger, ctx,
               train_tasks=("ar", "asl", "ba"), adafuse_ctrl=None):
    s2 = cfg.train.stage2
    lambdas   = list(cfg.loss.lambdas)
    lam_frame = float(getattr(cfg.loss, "lambda_frame", 1.0))   # AR keyframe budget
    ab_temporal = ctx["ab_temporal"]
    lam_chan_max = float(getattr(cfg.loss, "lambda_channel", 0.1))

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
    # Freeze phi EXPLICITLY, not just by wrapping the forward in no_grad. Under
    # ab_temporal="adafuse" the ASL/BA step must build a graph through phi so gradient
    # can reach the channel policy, and phi's parameters would otherwise accumulate
    # grads that no optimizer here ever clears or applies. Restored at the end of the
    # stage so Stage 3 can finetune phi.
    _phi_rg = [p.requires_grad for p in phi.parameters()]
    for p in phi.parameters():
        p.requires_grad_(False)

    pi_ar_ddp = wrap_ddp(pi_ar, ctx["local_rank"])
    pi_ab_ddp = wrap_ddp(pi_ab, ctx["local_rank"])
    opt_ar = build_adamw(pi_ar_ddp, lr=float(s2.lr), weight_decay=float(s2.weight_decay))
    # The AdaFuse controller trains alongside pi_ab on the ASL/BA path. It is NOT
    # DDP-wrapped — its policies are called from inside phi's blocks, so DDP's forward
    # hook never fires; the training step all-reduces its grads explicitly instead
    # (utils/distributed.allreduce_grads). phi itself stays frozen and unwrapped.
    opt_ab_params = [{"params": [p for p in unwrap(pi_ab_ddp).parameters()
                                 if p.requires_grad]}]
    if adafuse_ctrl is not None:
        opt_ab_params.append({"params": list(adafuse_ctrl.parameters())})
    opt_ab = torch.optim.AdamW(opt_ab_params, lr=float(s2.lr),
                               weight_decay=float(s2.weight_decay))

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

    # In-training eval mirrors the tasks actually being trained. AR uses the (now
    # training) policy path. Best is driven by AR action top-1 → stage2_best.pt (pi_ar);
    # ASL/BA are still printed + logged, they just don't gate the checkpoint.
    do_eval     = ctx["eval"]["enabled"] and is_main_process()
    eval_tasks  = tuple(t for t in ("ar", "asl", "ba") if t in train_tasks)
    val_loaders = build_val_loaders(cfg, eval_tasks, ctx["eval"]["batch_size"]) if do_eval else {}
    best_score  = -float("inf")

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
                    recognizer=recognizer, paper_gate=ctx["paper_gate"],
                    use_behavior=bool(getattr(cfg.model, "ar_use_behavior", True)),
                    frame_gating=str(getattr(cfg.train, "frame_gating", "compact")),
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
                    paper_gate=ctx["paper_gate"],
                    ab_temporal=ab_temporal, adafuse_ctrl=adafuse_ctrl,
                    lam_channel=adafuse_lambda(global_step, n_total, lam_chan_max),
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
                    paper_gate=ctx["paper_gate"],
                    ab_temporal=ab_temporal, adafuse_ctrl=adafuse_ctrl,
                    lam_channel=adafuse_lambda(global_step, n_total, lam_chan_max),
                )
                logger.log(2, epoch, global_step, {f"ba_{k}": v for k, v in losses.items()})
                global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_e{epoch+1:03d}.pt"), unwrap(pi_ar_ddp), opt_ar, global_step, epoch + 1)
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage2_pi_ab_e{epoch+1:03d}.pt"), unwrap(pi_ab_ddp), opt_ab, global_step, epoch + 1)

        # ── Periodic eval (rank 0). phi & recognizer are frozen/plain here; pass the
        # unwrapped policy nets. Best (AR) → stage2_best.pt (pi_ar). ──────────────
        score = _maybe_eval(
            stage=2, epoch=epoch, n_epochs=s2.epochs, step=global_step, ctx=ctx,
            tasks=eval_tasks,
            models={"phi": phi, "pi_ar": unwrap(pi_ar_ddp),
                    "recognizer": recognizer, "pi_ab": unwrap(pi_ab_ddp),
                    "adafuse_ctrl": adafuse_ctrl, "ab_temporal": ab_temporal},
            val_loaders=val_loaders, device=device, no_policy_ar=False,
        )
        if score is not None and score > best_score:
            best_score = score
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_best.pt"),
                            unwrap(pi_ar_ddp), opt_ar, global_step, epoch + 1,
                            extra={"eval_ar_score": score})
        if ctx["eval"]["enabled"]:
            barrier()

    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_final.pt"),       unwrap(pi_ar_ddp), opt_ar, global_step, int(s2.epochs))
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_pi_ab_final.pt"), unwrap(pi_ab_ddp), opt_ab, global_step, int(s2.epochs))
        if adafuse_ctrl is not None:
            # Separate file: the controller's parameters deliberately live outside phi's
            # state_dict, so phi's checkpoint cannot carry them.
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage2_adafuse_final.pt"),
                            adafuse_ctrl, opt_ab, global_step, int(s2.epochs))
        print("  Stage 2 complete ✓")

    # Un-freeze phi for Stage 3 (see the freeze above). Outside the rank guard: every
    # rank must restore it, or Stage 3's DDP wrap and optimizer disagree across ranks.
    for p, rg in zip(phi.parameters(), _phi_rg):
        p.requires_grad_(rg)
    barrier()


# ─────────────────────────────────────────────────────────────────────────────
# ── STAGE 3 ───────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def run_stage3(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx,
               pi_ab=None, adafuse_ctrl=None, train_tasks=("ar",)):
    """Stage-3 joint finetuning of phi + policy (Eq. 11).

    Scope note: AR is the only task with a real (TIM) teacher, so it is the only one
    whose L_phi carries a distillation term. ASL/BA are finetuned by their policy loss
    alone — ``train_step_joint`` skips the CFD term when no teacher is supplied rather
    than distilling against a placeholder.

    ASL/BA participate here (rather than stopping at their Stage-2 policies) when
    ``train_tasks`` asks for them, because that is the only point in the pipeline where
    phi is trainable AND EasyCom/AEA data is in play — which is what
    ``model.ab_temporal='adafuse'`` needs in order to co-adapt the visual trunk with
    the channel policy it learned in Stage 2.
    """
    s3 = cfg.train.stage3
    lambdas   = list(cfg.loss.lambdas)
    lam_frame = float(getattr(cfg.loss, "lambda_frame", 1.0))   # AR keyframe budget
    ab_temporal  = ctx["ab_temporal"]
    lam_chan_max = float(getattr(cfg.loss, "lambda_channel", 0.1))
    run_ab       = pi_ab is not None and any(t in train_tasks for t in ("asl", "ba"))
    cfd_w   = CFDLossWeights(alpha=float(cfg.loss.alpha), beta=float(cfg.loss.beta), T=float(cfg.loss.T),
                             label_smoothing=float(getattr(cfg.loss, "label_smoothing", 0.0)))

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

    # Joint finetuning: phi, pi_ar, AND (in "fixed" mode) the temporal recognizer
    # receive gradients → wrap each in DDP (called via forward inside the step, so
    # each syncs). In "paper" mode recognizer is None and gets no DDP wrap / param
    # group — there is nothing to jointly finetune besides phi + pi_ar.
    phi_ddp   = wrap_ddp(phi,        ctx["local_rank"])
    recog_ddp = wrap_ddp(recognizer, ctx["local_rank"]) if recognizer is not None else None
    pi_ar_ddp = wrap_ddp(pi_ar,      ctx["local_rank"])
    # Single optimizer: phi (+ recognizer, if present) at lr_phi, pi at lr_pi.
    # Split φ so an ImageNet-pretrained vision backbone can finetune at a lower LR
    # than the randomly-initialised fusion/heads around it (train.backbone_lr_mult;
    # 1.0 = no split, the from-scratch default). See utils/optim.build_adamw.
    _bb_mult = float(getattr(cfg.train, "backbone_lr_mult", 1.0))
    _phi     = unwrap(phi_ddp)
    _bb_ids  = {id(p) for p in _phi.vision_enc.parameters()} if _bb_mult != 1.0 else set()
    param_groups = [
        {"params": [p for p in _phi.parameters() if id(p) not in _bb_ids],
         "lr": float(s3.lr_phi), "weight_decay": float(s3.weight_decay)},
        {"params": unwrap(pi_ar_ddp).parameters(), "lr": float(s3.lr_pi),
         "weight_decay": float(s3.weight_decay)},
    ]
    # ASL/BA joint finetuning: pi_ab shares lr_pi with pi_ar; the AdaFuse controller
    # rides along at the same lr. The controller is deliberately NOT DDP-wrapped (its
    # policies are invoked from inside phi's blocks, where DDP's forward hook never
    # fires) — train_step_joint all-reduces its grads explicitly.
    pi_ab_ddp = wrap_ddp(pi_ab, ctx["local_rank"]) if run_ab else None
    if pi_ab_ddp is not None:
        param_groups.append(
            {"params": unwrap(pi_ab_ddp).parameters(), "lr": float(s3.lr_pi),
             "weight_decay": float(s3.weight_decay)})
    if adafuse_ctrl is not None:
        param_groups.append(
            {"params": adafuse_ctrl.parameters(), "lr": float(s3.lr_pi),
             "weight_decay": float(s3.weight_decay)})
    if _bb_ids:
        param_groups.append(
            {"params": list(_phi.vision_enc.parameters()),
             "lr": float(s3.lr_phi) * _bb_mult, "weight_decay": float(s3.weight_decay)})
    if recog_ddp is not None:
        param_groups.append(
            {"params": unwrap(recog_ddp).parameters(), "lr": float(s3.lr_phi),
             "weight_decay": float(s3.weight_decay)})
    opt = torch.optim.AdamW(param_groups)

    # ASL/BA train loaders — built only when those tasks are in scope so an AR-only
    # Stage 3 does not pay for EasyCom/AEA dataset construction.
    loader_asl3 = loader_ba3 = None
    if run_ab and "asl" in train_tasks:
        loader_asl3 = build_easycom_loader(
            easycom_root=getattr(cfg.data, "easycom_root", None),
            batch_size=s3.batch_size, T=int(cfg.data.sequence_T),
            img_size=cfg.data.img_size, audio_T=cfg.data.audio_T,
            behavior_T=cfg.model.behavior_T, n_classes_asl=cfg.model.n_classes_asl,
            split="train", distributed=ctx["distributed"],
        )
    if run_ab and "ba" in train_tasks:
        loader_ba3 = build_aea_loader(
            aea_root=getattr(cfg.data, "aea_root", None),
            batch_size=s3.batch_size, T=int(cfg.data.sequence_T),
            img_size=cfg.data.img_size, audio_T=cfg.data.audio_T,
            behavior_T=cfg.model.behavior_T, n_classes_ba=cfg.model.n_classes_ba,
            split="train", distributed=ctx["distributed"],
        )

    # tau anneal + LR schedule must span EVERY step of the stage, AR and ASL/BA alike.
    # Counting AR only is the same bug that made tau collapse to tau_end almost
    # immediately in Stage 2 once ASL/BA steps were added.
    steps_per_epoch3 = (
        (len(loader)      if "ar" in train_tasks else 0)
        + (len(loader_asl3) if loader_asl3 is not None else 0)
        + (len(loader_ba3)  if loader_ba3  is not None else 0)
    )
    n_total     = max(steps_per_epoch3 * int(s3.epochs), 1)
    sched       = build_lr_scheduler(cfg, opt, n_total)
    _drop_ar_beh = not bool(getattr(cfg.model, "ar_use_behavior", True))
    _ema_decay3  = float(getattr(cfg.train, "ema_decay", 0.0))
    ema3 = ModelEma(unwrap(phi_ddp), decay=_ema_decay3) if _ema_decay3 > 0 else None
    global_step = 0
    T_seq       = int(cfg.data.sequence_T)
    n_classes   = int(cfg.model.n_classes_ar)

    # In-training eval: AR through the jointly-trained policy. Best (AR action top-1)
    # snapshots all three jointly-trained modules (phi + pi_ar + recognizer).
    do_eval     = ctx["eval"]["enabled"] and is_main_process()
    eval_tasks3 = tuple(t for t in ("ar", "asl", "ba") if t in train_tasks)
    val_loaders = build_val_loaders(cfg, eval_tasks3, ctx["eval"]["batch_size"]) if do_eval else {}
    best_score  = -float("inf")

    if is_main_process():
        print(f"\n{'═'*60}")
        print(f"  STAGE 3 — Joint Finetuning (phi + pi_ar"
              + (" + pi_ab" if run_ab else "")
              + (f" + adafuse[{ab_temporal}]" if adafuse_ctrl is not None else "") + ")")
        print(f"  epochs={s3.epochs}  batch/gpu={s3.batch_size}  gpus={get_world_size()}  lr_phi={s3.lr_phi}  lr_pi={s3.lr_pi}")
        print(f"{'═'*60}")

    for epoch in range(int(s3.epochs)):
        set_epoch(loader, epoch)
        set_epoch(loader_asl3, epoch)
        set_epoch(loader_ba3, epoch)
        for batch_seq in (loader if "ar" in train_tasks else ()):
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
                paper_gate=ctx["paper_gate"],
                drop_ar_behavior=_drop_ar_beh,
                frame_gating=str(getattr(cfg.train, "frame_gating", "compact")),
            )
            logger.log(3, epoch, global_step, losses)
            if sched is not None:
                sched.step()
            if ema3 is not None:
                ema3.update(phi_ddp)
            global_step += 1

        # ── ASL / BA joint finetuning ────────────────────────────────────────
        # Same optimizer as AR: params that receive no gradient on this batch keep
        # grad=None after zero_grad(set_to_none=True), so AdamW skips them entirely
        # (no spurious weight-decay-only updates to pi_ar on an ASL batch).
        for ab_task, ab_loader in (("asl", loader_asl3), ("ba", loader_ba3)):
            if ab_loader is None:
                continue
            for batch_seq in ab_loader:
                tau = anneal_tau(global_step, n_total, float(cfg.tau.start),
                                 float(cfg.tau.end), str(cfg.tau.schedule))
                losses = train_step_joint(
                    phi_ddp, pi_ab_ddp, batch_seq,
                    teacher_logits_seq=None,          # no ASL/AEA teacher — see docstring
                    cfd_w=cfd_w,
                    lambdas=lambdas,
                    lam_frame=lam_frame,
                    gamma_miscls=float(cfg.loss.gamma_miscls),
                    tau=tau,
                    eta1=float(cfg.loss.eta1),
                    eta2=float(cfg.loss.eta2),
                    optimizer=opt,
                    device=device,
                    task=ab_task,
                    paper_gate=ctx["paper_gate"],
                    ab_temporal=ab_temporal,
                    adafuse_ctrl=adafuse_ctrl,
                    lam_channel=adafuse_lambda(global_step, n_total, lam_chan_max),
                )
                logger.log(3, epoch, global_step,
                           {f"{ab_task}_{k}": v for k, v in losses.items()})
                if sched is not None:
                    sched.step()
                if ema3 is not None:
                    ema3.update(phi_ddp)
                global_step += 1

        if (epoch + 1) % int(cfg.ckpt.save_every) == 0 and is_main_process():
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_e{epoch+1:03d}.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1)
            # Also persist the jointly-finetuned AR policy (was previously lost).
            save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_pi_ar_e{epoch+1:03d}.pt"),
                            unwrap(pi_ar_ddp), opt, global_step, epoch + 1)
            # …and the jointly-finetuned temporal recognizer (needed by evaluate.py),
            # when this run has one ("fixed" mode).
            if recog_ddp is not None:
                save_checkpoint(os.path.join(cfg.ckpt.dir, f"stage3_recog_e{epoch+1:03d}.pt"),
                                unwrap(recog_ddp), opt, global_step, epoch + 1)

        # ── Periodic eval (rank 0) — unwrap all three DDP modules. Best → the full
        # stage3_*_best.pt trio so evaluate.py can load a matched best set. ────────
        score = _maybe_eval(
            stage=3, epoch=epoch, n_epochs=s3.epochs, step=global_step, ctx=ctx,
            tasks=eval_tasks3,
            models={"phi": unwrap(phi_ddp), "pi_ar": unwrap(pi_ar_ddp),
                    "recognizer": unwrap(recog_ddp),
                    "pi_ab": unwrap(pi_ab_ddp) if pi_ab_ddp is not None else None,
                    "adafuse_ctrl": adafuse_ctrl, "ab_temporal": ab_temporal},
            val_loaders=val_loaders, device=device, no_policy_ar=False,
        )
        if score is not None and score > best_score:
            best_score = score
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_best.pt"),
                            unwrap(phi_ddp), opt, global_step, epoch + 1,
                            extra={"eval_ar_score": score})
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_pi_ar_best.pt"),
                            unwrap(pi_ar_ddp), opt, global_step, epoch + 1,
                            extra={"eval_ar_score": score})
            if recog_ddp is not None:
                save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_recog_best.pt"),
                                unwrap(recog_ddp), opt, global_step, epoch + 1,
                                extra={"eval_ar_score": score})
        if ctx["eval"]["enabled"]:
            barrier()

    if is_main_process():
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_final.pt"), unwrap(phi_ddp), opt, global_step, int(s3.epochs))
        # Persist the jointly-finetuned AR policy so evaluate.py can load the Stage-3
        # pi_ar (matching the Stage-3 phi); otherwise eval mixes Stage-3 phi with a
        # stale Stage-2 policy.
        save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_pi_ar_final.pt"), unwrap(pi_ar_ddp), opt, global_step, int(s3.epochs))
        # The recognizer is what produces the AR prediction at eval — persist it too
        # (only exists in "fixed" mode).
        if recog_ddp is not None:
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_recog_final.pt"), unwrap(recog_ddp), opt, global_step, int(s3.epochs))
        if pi_ab_ddp is not None:
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_pi_ab_final.pt"),
                            unwrap(pi_ab_ddp), opt, global_step, int(s3.epochs))
        if adafuse_ctrl is not None:
            # evaluate.py --ckpt_adafuse loads this; it is NOT inside stage3_final.pt.
            save_checkpoint(os.path.join(cfg.ckpt.dir, "stage3_adafuse_final.pt"),
                            adafuse_ctrl, opt, global_step, int(s3.epochs))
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
    extra_parser.add_argument("--ckpt_adafuse", default=None,
                              help="Pre-load AdaFuse channel-policy weights (required "
                                   "when starting at stage 3 with ab_temporal=adafuse)")
    extra_parser.add_argument("--train_tasks",  default="ar,asl,ba",
                              help="Comma-separated tasks to train in stages 2 and 3: "
                                   "ar,asl,ba (default: all)")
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

    # In-training eval settings. Val metrics go to per-stage eval_log_stageN.csv files
    # (kept apart from train losses, and one-file-per-stage so each has a stable schema
    # — see _eval_logger). Loggers are created lazily on first eval.
    ctx["eval"]         = eval_settings(cfg)
    ctx["eval_log_dir"] = str(cfg.ckpt.dir)
    ctx["eval_loggers"] = {}

    if is_main_process():
        print("\n" + "═" * 60)
        print("  EgoAdapt — Training Launcher")
        print("═" * 60)
        print(f"  device      : {device}")
        print(f"  world size  : {get_world_size()} gpu(s)  (distributed={ctx['distributed']})")
        print(f"  feature dim : {d}")
        print(f"  start stage : {known.start_stage}")
        print(f"  ckpt dir    : {cfg.ckpt.dir}")
        _ev = ctx["eval"]
        if _ev["enabled"]:
            print(f"  eval        : every {_ev['every_epochs']} ep + stage-end  "
                  f"(max_batches={_ev['max_batches']}, tau={_ev['tau']}) → eval_log.csv")
        else:
            print(f"  eval        : disabled")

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
        audio_feat_dim=int(getattr(cfg.model, "audio_feat_dim", 0)) or None,
        tsm=bool(getattr(cfg.model, "tsm", False)),
        tsm_fold_div=int(getattr(cfg.model, "tsm_fold_div", 8)),
        vision_backbone=str(getattr(cfg.model, "vision_backbone", "custom")),
    ).to(device)

    # Optional ImageNet-pretrained initialisation for the raw-pixel FasterNet vision
    # student. Training a ~1M-param CNN from scratch on EPIC's ~67k segments is the
    # single largest remaining gap in "paper" mode (visual_feat_dim=0); the paper's
    # FasterNet backbone is an ImageNet-pretrained one. Point model.pretrained_vision
    # at a FasterNet ImageNet state_dict (https://github.com/JierunChen/FasterNet).
    # Loaded with strict=False and reported, so a partial/mismatched load is visible
    # rather than silently leaving the encoder random.
    _pv = getattr(cfg.model, "pretrained_vision", None)
    if _pv:
        if hasattr(phi.vision_enc, "load_pretrained"):
            # Official FasterNet backbone — its loader normalises Lightning/DDP key
            # prefixes, remaps TSM-wrapped names, and RAISES if nothing matched.
            phi.vision_enc.load_pretrained(_pv, device=device)
        elif os.path.isfile(_pv):
            _sd = torch.load(_pv, map_location=device)
            _sd = _sd.get("state_dict", _sd.get("model", _sd))
            _sd = {k.replace("backbone.", "").replace("module.", ""): v for k, v in _sd.items()}
            _inc = phi.vision_enc.load_state_dict(_sd, strict=False)
            _n_loaded = len(phi.vision_enc.state_dict()) - len(_inc.missing_keys)
            print(f"[phi] vision_enc pretrained init from {_pv}: "
                  f"{_n_loaded}/{len(phi.vision_enc.state_dict())} tensors loaded, "
                  f"{len(_inc.missing_keys)} missing, {len(_inc.unexpected_keys)} unexpected")
            if _n_loaded == 0:
                print("[phi][WARNING] NO vision weights matched — key names differ from "
                      "this repo's VisionEncoder. The encoder is still RANDOM.")
        else:
            print(f"[phi][WARNING] model.pretrained_vision={_pv!r} not found — "
                  "vision_enc stays randomly initialised.")

    phi.ar_use_behavior = bool(getattr(cfg.model, "ar_use_behavior", True))

    pi_ar = PolicyNetAR(d_feat=d).to(device)
    # use_recognizer_head=True ("fixed" mode, default — preserves existing behavior
    # and checkpoints): AR is classified by the separate TemporalKeyframeHead, which
    # reasons jointly over the KEPT keyframes so policy selection actually drives the
    # prediction. False ("paper" mode, e.g. configs/paper.yaml): no recognizer — every
    # AR train/eval step falls back to mask-pooling INDEPENDENT per-frame phi logits,
    # the paper's literal §3.2 design (see evaluate_ar / train_step_policy_ar docs).
    use_recognizer_head = bool(getattr(cfg.model, "use_recognizer_head", True))
    ctx["paper_gate"]    = bool(getattr(cfg.loss, "paper_efficiency_gate", False))
    recognizer = TemporalKeyframeHead(
        d=d,
        d_in=2 * d,   # AR token = concat(z_v, z_a): live modalities only, full width
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=int(getattr(cfg.model, "n_classes_noun", 300)),
        n_layers=int(getattr(cfg.model, "recog_layers", 2)),
        dropout=float(cfg.model.dropout),
    ).to(device) if use_recognizer_head else None
    pi_ab = PolicyNetASL_BA(
        d_feat=d, n_modalities=3,
        n_classes_asl=int(cfg.model.n_classes_asl),
        n_classes_ba=int(cfg.model.n_classes_ba),
    ).to(device)

    if is_main_process():
        mode = "fixed (TemporalKeyframeHead + smooth policy loss)" \
            if (use_recognizer_head and not ctx["paper_gate"]) else \
            "paper-faithful (no recognizer, mask-pooled per-frame logits)" \
            if (not use_recognizer_head and ctx["paper_gate"]) else \
            f"mixed (use_recognizer_head={use_recognizer_head}, paper_efficiency_gate={ctx['paper_gate']})"
        print(f"  AR mode     : {mode}")

    if known.ckpt_phi:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_phi, phi, device=device, strict=False)
    if known.ckpt_recog:
        if recognizer is not None:
            from utils.ckpt import load_checkpoint
            load_checkpoint(known.ckpt_recog, recognizer, device=device, strict=False)
        elif is_main_process():
            print("[WARNING] --ckpt_recog given but model.use_recognizer_head is "
                  "false (paper mode has no recognizer) — ignoring.")
    if known.ckpt_pi_ar:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ar, pi_ar, device=device, strict=False)
    if known.ckpt_pi_ab:
        from utils.ckpt import load_checkpoint
        load_checkpoint(known.ckpt_pi_ab, pi_ab, device=device, strict=False)

    # ── ASL/BA visual-path rung (models/adafuse.py) ───────────────────────────
    # Built AFTER phi's checkpoint load: the controller's parameters live outside phi's
    # state_dict by design (so phi stays checkpoint-compatible and DDP-clean), which
    # also means they need their own --ckpt_adafuse.
    ab_temporal, adafuse_ctrl = build_adafuse(cfg, phi)
    ctx["ab_temporal"] = ab_temporal
    if adafuse_ctrl is not None:
        adafuse_ctrl = adafuse_ctrl.to(device)
        if known.ckpt_adafuse:
            from utils.ckpt import load_checkpoint
            load_checkpoint(known.ckpt_adafuse, adafuse_ctrl, device=device, strict=False)
        elif known.start_stage > 2 and is_main_process():
            print("\n[WARNING] Starting at stage 3 with ab_temporal='adafuse' but no "
                  "--ckpt_adafuse: the channel policy is RANDOM. Pass "
                  "checkpoints/stage2_adafuse_final.pt.\n")
    if is_main_process():
        _n = (sum(p.numel() for p in adafuse_ctrl.parameters()) / 1e6
              if adafuse_ctrl is not None else 0.0)
        print(f"  ab_temporal : {ab_temporal}"
              + (f"  (blocks={len(adafuse_ctrl.policies)}, "
                 f"point={adafuse_ctrl.point}, +{_n:.4f}M params)"
                 if adafuse_ctrl is not None else ""))

    if (use_recognizer_head and known.start_stage > 1 and not known.ckpt_recog
            and is_main_process()):
        print("\n[WARNING] Starting at stage >= 2 without --ckpt_recog: the temporal "
              "recognizer is RANDOM. AR results will be meaningless until you pass the "
              "stage-1 recognizer (checkpoints/stage1_recog_final.pt).\n")

    # ── Run stages ───────────────────────────────────────────────────────────
    train_tasks = [t.strip() for t in known.train_tasks.split(",")]

    if known.start_stage <= 1:
        run_stage1(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx)

    if known.start_stage <= 2:
        run_stage2(cfg, phi, pi_ar, pi_ab, recognizer, device, logger, ctx,
                   train_tasks=train_tasks, adafuse_ctrl=adafuse_ctrl)

    if known.start_stage <= 3:
        run_stage3(cfg, phi, pi_ar, recognizer, teacher, device, logger, ctx,
                   pi_ab=pi_ab, adafuse_ctrl=adafuse_ctrl, train_tasks=train_tasks)

    logger.close()
    for _lg in ctx["eval_loggers"].values():
        _lg.close()

    if is_main_process():
        print(f"\n{'═'*60}")
        print("  ALL STAGES COMPLETE ✅")
        print(f"  Logs saved to: {log_path}")
        if ctx["eval"]["enabled"]:
            print(f"  Eval metrics : {os.path.join(str(cfg.ckpt.dir), 'eval_log_stage*.csv')}")
        print(f"{'═'*60}\n")

    cleanup()


if __name__ == "__main__":
    main()
