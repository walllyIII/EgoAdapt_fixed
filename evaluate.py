"""
evaluate.py
Evaluation script for EgoAdapt — metrics match the paper exactly.

  AR  (Table 1): Verb top-1 / Noun top-1 / Action top-1 (%)
  ASL (Table 2): mAP (%)
  BA  (Table 3): Mean Angular Error in degrees ↓ for Gaze / Orientation / Trajectory
                 at T=300ms / 500ms / 700ms

Efficiency columns (GMACs / Params(M) / Energy(J), as in the paper's main tables)
are reported per task using the policy's measured modality utilisation. See
utils/efficiency.py for the three-factor energy model. Disable with --no-efficiency.

Usage:
    python evaluate.py --cfg configs/evaluate.yaml --task all
    python evaluate.py --cfg configs/evaluate.yaml --task ar
    python evaluate.py --cfg configs/evaluate.yaml --task asl --no-efficiency
"""

import argparse
import sys

# Robust console output on non-UTF-8 terminals (e.g. Windows GBK locale).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch
import torch.nn.functional as F

from models.fusion import CrossModalStudentPhi, TemporalKeyframeHead
from models.policy_pi_ar import PolicyNetAR
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from utils.config import load_config
from utils.ckpt import load_checkpoint
from utils.efficiency import measure_efficiency, print_efficiency, EnergyConfig
from data.datasets import (
    build_epic_seq_loader,
    build_easycom_loader,
    build_aea_loader,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Standard AP for binary classification (positive class = 1)."""
    order          = np.argsort(-scores)
    labels_sorted  = labels[order]
    n_pos          = labels_sorted.sum()
    if n_pos == 0:
        return 0.0
    tp_cumsum      = np.cumsum(labels_sorted)
    precision      = tp_cumsum / np.arange(1, len(labels_sorted) + 1)
    recall_change  = labels_sorted / n_pos
    return float((precision * recall_change).sum())


def _angular_error_deg(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Angular error in degrees between unit direction vectors. (B,3) → (B,)"""
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    return torch.acos((p * t).sum(-1).clamp(-1.0, 1.0)) * (180.0 / torch.pi)


# ── AR ────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_ar(phi, pi_ar, recognizer, loader, device, tau=0.1, no_policy=False):
    """
    Verb / Noun / Action top-1 accuracy — matches paper Table 1.
    Action is correct when BOTH verb and noun are correct.

    The prediction is produced by the temporal recognizer (``TemporalKeyframeHead``):
    per-frame joint embeddings z_phi are stacked into a (B, T, d) sequence and the
    recognizer reasons jointly over the KEPT keyframes (masked self-attention +
    mask-pool). The AR policy pi_ar picks the keyframes, so selecting the informative
    frames genuinely changes the prediction (paper: TeMPLe temporal policy).

    no_policy=True bypasses pi_ar and keeps ALL T frames (frame_mask=1) → the
    recognizer's "w/o TeMPLe" number (fair comparison against the paper's non-policy
    row). The default path (no_policy=False) routes frames through pi_ar.
    """
    phi.eval()
    pi_ar.eval()
    recognizer.eval()

    verb_ok = noun_ok = action_ok = total = 0
    frame_util = 0.0          # mean fraction of frames the policy keeps
    n_batches  = 0
    has_noun   = False

    for batch in loader:
        B, T   = batch["I_seq"].shape[:2]
        y_verb = batch.get("y_verb", batch["y"]).to(device)
        y_noun = batch.get("y_noun")
        if y_noun is not None:
            y_noun = y_noun.to(device)

        z_audio_seq = []
        z_phi_seq   = []
        for t in range(T):
            out = phi(
                batch["I_seq"][:, t].to(device),
                batch["A_seq"][:, t].to(device),
                batch["B_seq"][:, t].to(device),
            )
            z_audio_seq.append(out["z_a"])           # audio feature → audio-driven policy
            z_phi_seq.append(out["z_phi"])           # joint token → temporal recognizer

        z_audio_tensor = torch.stack(z_audio_seq, dim=1)   # (B, T, d)
        z_phi_tensor   = torch.stack(z_phi_seq,   dim=1)   # (B, T, d)

        if no_policy:
            # "w/o TeMPLe": keep every frame, bypass pi_ar entirely.
            frame_mask = torch.ones(B, T, device=device)
        else:
            pi_out     = pi_ar(z_audio_tensor, tau=tau, hard=True)
            frame_mask = pi_out["frame_mask"]        # (B, T) keyframe selection

        verb_logits, noun_logits = recognizer(z_phi_tensor, frame_mask=frame_mask)

        v_correct = (verb_logits.argmax(-1) == y_verb)
        verb_ok  += v_correct.sum().item()

        if y_noun is not None:
            has_noun = True
            n_correct = (noun_logits.argmax(-1) == y_noun)
            noun_ok   += n_correct.sum().item()
            action_ok += (v_correct & n_correct).sum().item()

        total      += B
        frame_util += frame_mask.mean().item()
        n_batches  += 1

    frame_util /= max(n_batches, 1)
    return {
        "verb_top1":     100 * verb_ok   / max(total, 1),
        "noun_top1":     100 * noun_ok   / max(total, 1) if has_noun else float("nan"),
        "action_top1":   100 * action_ok / max(total, 1) if has_noun else float("nan"),
        "total_samples": total,
        "util_frames":   frame_util,
    }


# ── ASL ───────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_asl(phi, pi_ab, loader, device, tau=0.1):
    """
    mAP for Active Speaker Localization — matches paper Table 2.
    """
    phi.eval()
    pi_ab.eval()

    all_scores  = []
    all_labels  = []
    utilisation = torch.zeros(pi_ab.n_modalities)
    n_batches   = 0

    for batch in loader:
        B, T = batch["I_seq"].shape[:2]
        y    = batch["y_asl"].to(device)

        z_v_seq, z_a_seq, z_b_seq = [], [], []
        for t in range(T):
            out = phi(
                batch["I_seq"][:, t].to(device),
                batch["A_seq"][:, t].to(device),
                batch["B_seq"][:, t].to(device),
            )
            z_v_seq.append(out["z_v"])
            z_a_seq.append(out["z_a"])
            z_b_seq.append(out["z_b"])

        z_v    = torch.stack(z_v_seq, dim=1)
        z_a    = torch.stack(z_a_seq, dim=1)
        z_b    = torch.stack(z_b_seq, dim=1)
        pi_out = pi_ab(z_v, z_a, z_b, tau=tau, hard=True, task="asl")
        masks  = pi_out["masks"]
        logits = pi_out["task_logits"]   # (B, 2)

        scores = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(y.cpu().numpy().tolist())

        utilisation += masks.mean(dim=[0, 1]).cpu()
        n_batches   += 1

    utilisation /= max(n_batches, 1)
    ap = _average_precision(np.array(all_scores), np.array(all_labels))
    return {
        "mAP":           100 * ap,
        "total_samples": len(all_labels),
        "util_vision":   utilisation[0].item(),
        "util_audio":    utilisation[1].item(),
        "util_behavior": utilisation[2].item(),
    }


# ── BA ────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_ba(phi, pi_ab, loader, device, tau=0.1):
    """
    Mean Angular Error (degrees ↓) for Behavior Anticipation — matches paper Table 3.
    Reports Gaze / Orientation / Trajectory at T=300ms / 500ms / 700ms.
    """
    phi.eval()
    pi_ab.eval()

    horizons  = [300, 500, 700]
    behaviors = ["gaze", "orient", "traj"]
    gt_keys   = ["y_ba_gaze", "y_ba_orient", "y_ba_traj"]
    errs      = {b: {h: [] for h in horizons} for b in behaviors}
    utilisation = torch.zeros(pi_ab.n_modalities)
    n_batches   = 0

    for batch in loader:
        B, T = batch["I_seq"].shape[:2]

        z_v_seq, z_a_seq, z_b_seq = [], [], []
        for t in range(T):
            out = phi(
                batch["I_seq"][:, t].to(device),
                batch["A_seq"][:, t].to(device),
                batch["B_seq"][:, t].to(device),
            )
            z_v_seq.append(out["z_v"])
            z_a_seq.append(out["z_a"])
            z_b_seq.append(out["z_b"])

        z_v    = torch.stack(z_v_seq, dim=1)
        z_a    = torch.stack(z_a_seq, dim=1)
        z_b    = torch.stack(z_b_seq, dim=1)
        pi_out = pi_ab(z_v, z_a, z_b, tau=tau, hard=True, task="ba")
        masks  = pi_out["masks"]
        pred   = pi_out["ba_pred"]   # (B, 3, 3, 3): (B, n_horizons, n_behaviors, 3)

        for bi, (beh, gt_key) in enumerate(zip(behaviors, gt_keys)):
            if gt_key not in batch:
                continue
            gt = batch[gt_key].to(device)   # (B, 3, 3)
            for hi, h in enumerate(horizons):
                ae = _angular_error_deg(pred[:, hi, bi], gt[:, hi])
                errs[beh][h].extend(ae.cpu().tolist())

        utilisation += masks.mean(dim=[0, 1]).cpu()
        n_batches   += 1

    utilisation /= max(n_batches, 1)
    results = {}
    for beh in behaviors:
        for h in horizons:
            e = errs[beh][h]
            results[f"{beh}_T{h}ms"] = float(np.mean(e)) if e else float("nan")
    results["util_vision"]   = utilisation[0].item()
    results["util_audio"]    = utilisation[1].item()
    results["util_behavior"] = utilisation[2].item()
    results["total_samples"] = len(errs["gaze"][300])
    return results


# ── print ─────────────────────────────────────────────────────────────────────

def print_ar_results(results: dict):
    """Table 1 format: Verb / Noun / Action top-1 (%)."""
    print(f"\n{'─'*50}")
    print(f"  Task: ACTION RECOGNITION (AR)")
    print(f"{'─'*50}")
    print(f"  {'Metric':<20}  {'top-1 (%)':>10}")
    print(f"  {'─'*32}")
    for key, label in [("verb_top1", "Verb"), ("noun_top1", "Noun"), ("action_top1", "Action")]:
        v = results[key]
        s = f"{v:>10.2f}" if not (isinstance(v, float) and np.isnan(v)) else "       N/A"
        print(f"  {label:<20}  {s}")
    print(f"  {'─'*32}")
    print(f"  {'total_samples':<20}  {results['total_samples']:>10}")
    print(f"  {'util_frames':<20}  {results['util_frames']:>10.2f}")


def print_asl_results(results: dict):
    """Table 2 format: mAP (%)."""
    print(f"\n{'─'*50}")
    print(f"  Task: ACTIVE SPEAKER LOCALIZATION (ASL)")
    print(f"{'─'*50}")
    print(f"  {'mAP':<20}  {results['mAP']:>10.2f} %")
    print(f"  {'─'*32}")
    print(f"  {'total_samples':<20}  {results['total_samples']:>10}")
    print(f"  {'util_vision':<20}  {results['util_vision']:>10.2f}")
    print(f"  {'util_audio':<20}  {results['util_audio']:>10.2f}")
    print(f"  {'util_behavior':<20}  {results['util_behavior']:>10.2f}")


def print_ba_results(results: dict):
    """Table 3 format: MAE (degrees ↓) for Gaze / Orientation / Trajectory × 3 horizons."""
    horizons  = [300, 500, 700]
    behaviors = [("gaze",   "Gaze"),
                 ("orient", "Orientation"),
                 ("traj",   "Trajectory")]
    print(f"\n{'─'*58}")
    print(f"  Task: BEHAVIOR ANTICIPATION (BA)  — MAE in degrees ↓")
    print(f"{'─'*58}")
    print(f"  {'':16s}  {'T300ms':>8}  {'T500ms':>8}  {'T700ms':>8}")
    print(f"  {'─'*46}")
    for key, label in behaviors:
        vals = [results.get(f"{key}_T{h}ms", float("nan")) for h in horizons]
        print(f"  {label:<16s}  {vals[0]:>8.2f}  {vals[1]:>8.2f}  {vals[2]:>8.2f}")
    print(f"  {'─'*46}")
    print(f"  {'total_samples':<16}  {results.get('total_samples', '?'):>26}")
    print(f"  {'util_vision':<16}  {results.get('util_vision', float('nan')):>26.2f}")
    print(f"  {'util_audio':<16}  {results.get('util_audio', float('nan')):>26.2f}")
    print(f"  {'util_behavior':<16}  {results.get('util_behavior', float('nan')):>26.2f}")


# ── efficiency ──────────────────────────────────────────────────────────────

def report_efficiency(phi, pi, task, loader, results, device, fps, recognizer=None):
    """Measure & print GMACs / Params / Energy for a task (paper Tables 1–3
    efficiency columns).

    AR gates *frames* (keyframe selection), so its savings come from the measured
    frame keep-fraction (``util_frames``) with all modalities on. ASL/BA gate
    *modalities*, so their savings come from per-modality utilisation. For AR the
    temporal ``recognizer`` head's compute/params are included when supplied.
    """
    try:
        sample = next(iter(loader))
    except StopIteration:
        print(f"  [efficiency] loader for '{task}' is empty — skipped")
        return
    if task == "ar":
        eff = measure_efficiency(
            phi, pi, task, sample, device=device, utilisation=None,
            frame_util=results.get("util_frames", 1.0), fps=float(fps),
            recognizer=recognizer,
        )
    else:
        util = [results.get("util_vision", 1.0),
                results.get("util_audio", 1.0),
                results.get("util_behavior", 1.0)]
        eff = measure_efficiency(
            phi, pi, task, sample, device=device, utilisation=util, fps=float(fps),
        )
    print_efficiency(eff, f"{task.upper()} EFFICIENCY")
    results.update({
        "gmacs":    eff["gmacs"],
        "params_M": eff["params_M"],
        "energy_j": eff["energy_j"],
    })


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EgoAdapt Evaluation")
    parser.add_argument("--cfg",  default="configs/default.yaml")
    parser.add_argument("--task", default="ar",
                        choices=["ar", "asl", "ba", "all"])
    parser.add_argument("--batch_size", type=int,   default=4)
    parser.add_argument("--tau",        type=float, default=0.1)
    parser.add_argument("--ckpt_phi",   default=None)
    parser.add_argument("--ckpt_pi_ar", default=None)
    parser.add_argument("--ckpt_pi_ab", default=None)
    parser.add_argument("--ckpt_recog", default=None,
                        help="AR temporal recognizer (TemporalKeyframeHead) checkpoint")
    parser.add_argument("--efficiency", dest="efficiency", action="store_true", default=True,
                        help="Report GMACs / Params / Energy per task (default: on)")
    parser.add_argument("--no-efficiency", dest="efficiency", action="store_false",
                        help="Skip efficiency measurement")
    parser.add_argument("--no_policy", action="store_true", default=False,
                        help="AR only: bypass the keyframe policy and keep ALL frames, "
                             "measuring the pure-distillation ceiling of phi (the fair "
                             "comparison vs. the paper's 'distillation only' number).")
    parser.add_argument("--fps", type=float, default=20.0,
                        help="Sensor sample rate (Hz) used for sensor-energy duration")
    args = parser.parse_args()

    cfg    = load_config(args.cfg)
    device = cfg.train.device
    d      = int(cfg.model.d)
    T      = int(cfg.data.sequence_T)
    n_noun = int(getattr(cfg.model, "n_classes_noun", 300))

    print(f"\n{'═'*60}")
    print(f"  EgoAdapt Evaluation")
    print(f"{'═'*60}")
    print(f"  config     : {args.cfg}")
    print(f"  ckpt_phi   : {args.ckpt_phi   or 'none (random weights)'}")
    print(f"  ckpt_pi_ar : {args.ckpt_pi_ar or 'none (random weights)'}")
    print(f"  ckpt_pi_ab : {args.ckpt_pi_ab or 'none (random weights)'}")
    print(f"  ckpt_recog : {args.ckpt_recog or 'none (random weights)'}")
    print(f"  task       : {args.task}")
    print(f"  device     : {device}")
    if args.no_policy:
        print(f"  mode       : NO-POLICY (pure distillation — AR keeps all frames)")

    phi = CrossModalStudentPhi(
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=n_noun,
        d=d,
        audio_channels=int(cfg.model.audio_channels),
        behavior_dim=int(cfg.model.behavior_dim),
        behavior_T=int(cfg.model.behavior_T),
        visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or None,
    ).to(device)

    pi_ar = PolicyNetAR(d_feat=d).to(device)

    recognizer = TemporalKeyframeHead(
        d=d,
        n_classes=int(cfg.model.n_classes_ar),
        n_classes_noun=n_noun,
        n_layers=int(getattr(cfg.model, "recog_layers", 2)),
        dropout=float(getattr(cfg.model, "dropout", 0.1)),
    ).to(device)

    pi_ab = PolicyNetASL_BA(
        d_feat=d,
        n_modalities=3,
        n_classes_asl=int(cfg.model.n_classes_asl),
        n_classes_ba=int(cfg.model.n_classes_ba),
    ).to(device)

    if args.ckpt_phi:
        load_checkpoint(args.ckpt_phi,   phi,   device=device, strict=False)
    if args.ckpt_pi_ar:
        load_checkpoint(args.ckpt_pi_ar, pi_ar, device=device, strict=False)
    if args.ckpt_recog:
        load_checkpoint(args.ckpt_recog, recognizer, device=device, strict=False)
    if args.ckpt_pi_ab:
        load_checkpoint(args.ckpt_pi_ab, pi_ab, device=device, strict=False)

    run_ar  = args.task in ("ar",  "all")
    run_asl = args.task in ("asl", "all")
    run_ba  = args.task in ("ba",  "all")

    if run_ar:
        epic_loader = build_epic_seq_loader(
            epic_root=getattr(cfg.data, "epic_root", None),
            annot_dir=getattr(cfg.data, "epic_annot_dir", None),
            batch_size=args.batch_size,
            T=T,
            split="val",
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes=int(cfg.model.n_classes_ar),
            n_classes_noun=n_noun,
            # Forward the TIM feature dirs so eval uses REAL teacher/student features
            # (the student's z_a is pooled/sampled from the SAME audio .npy as the
            # teacher). Without these, both teacher and student run on zeros.
            visual_feat_dir=getattr(cfg.data, "epic_visual_feat_dir", None),
            audio_feat_dir=getattr(cfg.data, "epic_audio_feat_dir", None),
            feat_stride=int(getattr(cfg.data, "epic_feat_stride", 12)),
            epic_audio_root=getattr(cfg.data, "epic_audio_root", None),
            student_visual_feats=int(getattr(cfg.model, "visual_feat_dim", 0)) > 0,
            visual_feat_dim=int(getattr(cfg.model, "visual_feat_dim", 0)) or 2048,
        )
        res = evaluate_ar(phi, pi_ar, recognizer, epic_loader, device, tau=args.tau,
                          no_policy=args.no_policy)
        print_ar_results(res)
        if args.efficiency:
            report_efficiency(phi, pi_ar, "ar", epic_loader, res, device, args.fps,
                              recognizer=recognizer)

    if run_asl:
        easycom_loader = build_easycom_loader(
            easycom_root=getattr(cfg.data, "easycom_root", None),
            batch_size=args.batch_size,
            T=T,
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_asl=int(cfg.model.n_classes_asl),
            split="val",
        )
        res = evaluate_asl(phi, pi_ab, easycom_loader, device, tau=args.tau)
        print_asl_results(res)
        if args.efficiency:
            report_efficiency(phi, pi_ab, "asl", easycom_loader, res, device, args.fps)

    if run_ba:
        aea_loader = build_aea_loader(
            aea_root=getattr(cfg.data, "aea_root", None),
            batch_size=args.batch_size,
            T=T,
            img_size=int(cfg.data.img_size),
            audio_T=int(cfg.data.audio_T),
            behavior_T=int(cfg.model.behavior_T),
            n_classes_ba=int(cfg.model.n_classes_ba),
            split="val",
        )
        res = evaluate_ba(phi, pi_ab, aea_loader, device, tau=args.tau)
        print_ba_results(res)
        if args.efficiency:
            report_efficiency(phi, pi_ab, "ba", aea_loader, res, device, args.fps)

    print(f"\n{'═'*60}")
    print("  Evaluation complete.")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
