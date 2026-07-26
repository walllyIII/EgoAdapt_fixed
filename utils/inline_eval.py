"""
utils/inline_eval.py
In-training (periodic) evaluation for train_all.py.

Design principle (single eval code path): this module does NOT re-implement any
metric — it imports and calls evaluate.py's evaluate_ar / evaluate_asl / evaluate_ba
verbatim, so the numbers printed mid-training use the EXACT same computation as the
standalone `evaluate.py`. That removes train/eval metric drift.

DDP safety: everything here runs on rank 0 ONLY. Callers must (a) guard with
is_main_process(), (b) pass the *unwrapped* modules (never a DDP wrapper — a
single-rank forward through DDP all-reduces and deadlocks), and (c) barrier() after
so the other ranks resync before the next epoch.
"""

import math

from evaluate import (
    evaluate_ar, evaluate_asl, evaluate_ba,
    print_ar_results, print_asl_results, print_ba_results,
)
from data.datasets import (
    build_epic_seq_loader, build_easycom_loader, build_aea_loader,
)


# ── val loaders ────────────────────────────────────────────────────────────────

def build_val_loaders(cfg, tasks, batch_size):
    """Build ``split='val'`` loaders for the requested tasks.

    Non-distributed on purpose: in-training eval runs on rank 0 only, so rank 0
    must see the whole val split (the ``max_batches`` cap, not a DistributedSampler,
    is what bounds the work). Returns ``{task: DataLoader}``.
    """
    T      = int(cfg.data.sequence_T)
    n_noun = int(getattr(cfg.model, "n_classes_noun", 300))
    loaders = {}

    if "ar" in tasks:
        loaders["ar"] = build_epic_seq_loader(
            epic_root=getattr(cfg.data, "epic_root", None),
            annot_dir=getattr(cfg.data, "epic_annot_dir", None),
            batch_size=batch_size,
            T=T,
            split="val",
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes=int(cfg.model.n_classes_ar),
            n_classes_noun=n_noun,
            # Forward the TIM feature dirs so eval uses REAL teacher/student features
            # (identical to evaluate.py's AR val loader).
            visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
            audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
            feat_stride=int(getattr(cfg.data, "epic_feat_stride", 12)),
            epic_audio_root=getattr(cfg.data, "epic_audio_root", None),
            student_visual_feats=int(getattr(cfg.model, "visual_feat_dim", 0)) > 0,
            visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or 2048,
            num_workers=int(getattr(cfg.data, "num_workers", 2)),
            distributed=False,
        )
    if "asl" in tasks:
        loaders["asl"] = build_easycom_loader(
            easycom_root=getattr(cfg.data, "easycom_root", None),
            batch_size=batch_size,
            T=T,
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_asl=int(cfg.model.n_classes_asl),
            split="val",
        )
    if "ba" in tasks:
        loaders["ba"] = build_aea_loader(
            aea_root=getattr(cfg.data, "aea_root", None),
            batch_size=batch_size,
            T=T,
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_ba=int(cfg.model.n_classes_ba),
            split="val",
        )
    return loaders


# ── driving metric ──────────────────────────────────────────────────────────────

def ar_primary_score(res):
    """AR 'best' driver = action_top1, falling back to verb_top1 when the loader
    has no noun labels (action_top1 is NaN)."""
    a = res.get("action_top1", float("nan"))
    if isinstance(a, float) and math.isnan(a):
        return res.get("verb_top1", 0.0)
    return a


# ── run one eval pass ────────────────────────────────────────────────────────────

def run_inline_eval(*, stage, epoch, step, tasks, models, loaders, device,
                    tau, max_batches, logger, no_policy_ar):
    """Evaluate ``tasks`` on rank 0, print each table, append metrics to the eval CSV.

    ``models`` is a dict of UNWRAPPED modules:
    {phi, pi_ar, pi_ab, recognizer, adafuse_ctrl}. ``ab_temporal`` selects the ASL/BA
    visual-path rung so mid-training numbers match what ``evaluate.py`` reports for the
    same config.
    Returns the AR primary score (action/verb top-1) or None if AR was not evaluated
    — the caller uses it to decide whether to snapshot ``stageN_best.pt``.
    """
    phi        = models["phi"]
    pi_ar      = models["pi_ar"]
    pi_ab      = models.get("pi_ab")
    recognizer = models["recognizer"]
    ctrl       = models.get("adafuse_ctrl")
    ab_temporal = models.get("ab_temporal", "none")

    print(f"\n{'┈'*60}")
    print(f"  ⏱  In-training eval — Stage {stage}  epoch {epoch}  "
          f"(tau={tau}, max_batches={max_batches})")
    print(f"{'┈'*60}")

    ar_score = None
    flat = {}   # flattened {task_metric: value} for the CSV row

    if "ar" in tasks and "ar" in loaders:
        r = evaluate_ar(phi, pi_ar, recognizer, loaders["ar"], device,
                        tau=tau, no_policy=no_policy_ar, max_batches=max_batches)
        print_ar_results(r)
        ar_score = ar_primary_score(r)
        flat.update({f"ar_{k}": v for k, v in r.items()})

    if "asl" in tasks and "asl" in loaders and pi_ab is not None:
        r = evaluate_asl(phi, pi_ab, loaders["asl"], device,
                         tau=tau, max_batches=max_batches,
                         ab_temporal=ab_temporal, adafuse_ctrl=ctrl)
        print_asl_results(r)
        flat.update({f"asl_{k}": v for k, v in r.items()})

    if "ba" in tasks and "ba" in loaders and pi_ab is not None:
        r = evaluate_ba(phi, pi_ab, loaders["ba"], device,
                        tau=tau, max_batches=max_batches,
                        ab_temporal=ab_temporal, adafuse_ctrl=ctrl)
        print_ba_results(r)
        flat.update({f"ba_{k}": v for k, v in r.items()})

    # Append to eval_log.csv (separate from train_log.csv so val curves plot cleanly).
    logger.log(stage=stage, epoch=epoch, step=step, losses=flat)
    return ar_score
