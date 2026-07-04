"""
train/stage3_joint.py
Stage-3: Joint finetuning of phi + pi.
Fixed: teacher_logits_seq shape handled correctly (B,T,C) → mean over T,
       both phi and pi set to train mode.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List

from models.fusion import CrossModalStudentPhi
from losses.distillation import cfd_loss, kd_loss, pi_loss, pi_ar_loss, ba_pi_loss, CFDLossWeights

# One-time warning when Stage-3 feature alignment is disabled (mirrors stage1_cfd).
_WARNED_NO_ALIGN = False


def _warn_no_alignment(reason: str) -> None:
    global _WARNED_NO_ALIGN
    if not _WARNED_NO_ALIGN:
        print(f"\n[stage3][WARNING] Feature-alignment term DISABLED ({reason}). "
              "Joint finetuning runs on KD + CE only for L_phi.\n")
        _WARNED_NO_ALIGN = True


def train_step_joint(
    model_phi: CrossModalStudentPhi,
    model_pi,                                    # PolicyNetAR or PolicyNetASL_BA
    batch_seq: Dict[str, torch.Tensor],
    teacher_logits_seq: torch.Tensor,            # (B, T, C)
    cfd_w: CFDLossWeights,
    lambdas: List[float],
    lam_frame: float = 1.0,
    gamma_miscls: float = 1.0,
    tau: float = 0.8,
    eta1: float = 1.0,
    eta2: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
    task: str = "ar",
    teacher_z: torch.Tensor = None,              # (B, D_teacher) real teacher features
    teacher_logits_noun: torch.Tensor = None,    # (B, T, n_noun) teacher noun logits
    recognizer=None,                             # TemporalKeyframeHead (AR only)
) -> Dict[str, float]:
    """
    Joint training step.

    L_joint = eta1 * L_pi  +  eta2 * L_phi

    For AR, L_pi is the keyframe-gated prediction of the temporal ``recognizer``
    (jointly finetuned with φ and the policy): the recognizer classifies from the
    frames the policy keeps, so L_pi's gradient trains the policy to select good
    frames, the recognizer to read them, and φ to make them recognisable. L_phi
    keeps φ aligned to the TIM teacher via the per-frame distillation (unchanged).
    """
    model_phi.train()
    model_pi.train()
    if recognizer is not None:
        recognizer.train()

    B, T = batch_seq["I_seq"].shape[:2]
    teacher_logits_seq = teacher_logits_seq.to(device)   # (B, T, C)

    optimizer.zero_grad()

    # ── Forward phi over the whole sequence in ONE batched pass ──
    # Collapse the time axis into the batch dim (B, T, ...) → (B*T, ...). This is
    # mathematically identical to the per-frame loop for every conv/linear/attention
    # layer, but it makes phi's BatchNorm layers update their in-place running stats
    # exactly once per step instead of T times. Calling phi T times in train() mode
    # and back-propagating once corrupts those buffers' version counters
    # ("variable ... modified by an inplace operation ... version N"). One batched
    # forward also runs far faster than a T-step Python loop.
    I  = batch_seq["I_seq"].reshape(B * T, *batch_seq["I_seq"].shape[2:]).to(device)
    A  = batch_seq["A_seq"].reshape(B * T, *batch_seq["A_seq"].shape[2:]).to(device)
    Bx = batch_seq["B_seq"].reshape(B * T, *batch_seq["B_seq"].shape[2:]).to(device)
    out = model_phi(I, A, Bx)

    logits_tensor = out["logits"].reshape(B, T, -1)  # (B, T, C)
    logits_noun_tensor = (
        out["logits_noun"].reshape(B, T, -1) if "logits_noun" in out else None
    )
    # detach — these per-modality features are only inputs to pi (not L_phi)
    z_v_t = out["z_v"].reshape(B, T, -1).detach()
    z_a_t = out["z_a"].reshape(B, T, -1).detach()
    z_b_t = out["z_b"].reshape(B, T, -1).detach()
    # Joint token sequence for the AR recognizer — NOT detached: L_pi finetunes φ
    # through the recognizer's keyframe-gated prediction (true joint training).
    z_phi_t = out["z_phi"].reshape(B, T, -1)

    # ── L_phi: average over time steps ──
    # Use mean teacher logits and mean student logits for simplicity
    student_logits_mean = logits_tensor.mean(dim=1)       # (B, C)
    teacher_logits_mean = teacher_logits_seq.mean(dim=1)  # (B, C)
    # Feature alignment: student projection (phi.align_proj) averaged over time,
    # aligned to the REAL teacher embedding. No silent self-alignment — if either
    # side is unavailable the alignment term is zeroed inside cfd_loss.
    z_align_mean = (
        out["z_align"].reshape(B, T, -1).mean(dim=1) if "z_align" in out else None
    )
    z_teacher_mean = teacher_z.to(device).detach() if teacher_z is not None else None
    if z_teacher_mean is not None and z_align_mean is None:
        _warn_no_alignment("phi has no align_proj (teacher_feat_dim was not set)")
    elif z_teacher_mean is None:
        _warn_no_alignment("teacher returned no feature embedding")

    _zero = torch.zeros(1, device=device).squeeze()

    # ── L_pi + L_phi per task ──────────────────────────────────────────────
    if task == "ba":
        # AEA has no AR labels → skip phi CFD loss, use only BA regression loss.
        pi_out = model_pi(z_v_t, z_a_t, z_b_t, tau=tau, task="ba")
        masks  = pi_out["masks"]
        y_gaze   = batch_seq.get("y_ba_gaze",  torch.zeros(B, 3, 3)).to(device)
        y_orient = batch_seq.get("y_ba_orient", torch.zeros(B, 3, 3)).to(device)
        y_traj   = batch_seq.get("y_ba_traj",   torch.zeros(B, 3, 3)).to(device)
        losses_pi  = ba_pi_loss(pi_out["ba_pred"], y_gaze, y_orient, y_traj,
                                masks, lambdas, gamma=gamma_miscls)
        losses_phi = {"loss": _zero, "kd": _zero, "ce": _zero}
    else:
        y = batch_seq["y"].to(device)
        losses_phi = cfd_loss(
            student_logits=student_logits_mean,
            teacher_logits=teacher_logits_mean,
            labels=y,
            z_student=z_align_mean,
            z_teacher=z_teacher_mean,
            weights=cfd_w,
        )
        if task == "asl":
            pi_out = model_pi(z_v_t, z_a_t, z_b_t, tau=tau, task="asl")
            masks  = pi_out["masks"]
            y_asl  = batch_seq.get("y_asl", y).to(device)
            losses_pi = pi_loss(pi_out["task_logits"], y_asl, masks, lambdas, gamma=gamma_miscls)
        else:  # ar — audio-driven keyframe selection
            if recognizer is None:
                raise ValueError(
                    "Stage-3 AR joint step requires a `recognizer` "
                    "(TemporalKeyframeHead). Pass the recognizer built in train_all."
                )
            # AR frame selection is audio-driven (audio previewing): feed the
            # per-frame audio feature z_a (detached) to the policy.
            pi_out     = model_pi(z_a_t, tau=tau)
            frame_mask = pi_out["frame_mask"]                   # (B, T)
            # Keyframe-gated prediction: the recognizer reasons jointly over the KEPT
            # frames. Backprop trains policy (frame selection) + recognizer + φ.
            task_logits, _ = recognizer(z_phi_t, frame_mask=frame_mask)
            losses_pi = pi_ar_loss(task_logits, y, frame_mask, lam_frame, gamma=gamma_miscls)
            # Add noun CE to phi loss when noun head and labels are available
            if logits_noun_tensor is not None and "y_noun" in batch_seq:
                logits_noun_mean = logits_noun_tensor.mean(dim=1)
                y_noun = batch_seq["y_noun"].to(device)
                noun_ce = F.cross_entropy(logits_noun_mean, y_noun)
                # Distil noun from TIM when available (KD + CE), else CE only.
                if teacher_logits_noun is not None:
                    teacher_noun_mean = teacher_logits_noun.to(device).mean(dim=1)
                    noun_kd = kd_loss(logits_noun_mean, teacher_noun_mean, T=cfd_w.T)
                    losses_phi["loss"] = losses_phi["loss"] \
                        + cfd_w.alpha * noun_kd + (1 - cfd_w.alpha) * noun_ce
                else:
                    losses_phi["loss"] = losses_phi["loss"] + noun_ce

    total = eta1 * losses_pi["loss"] + eta2 * losses_phi["loss"]
    total.backward()
    optimizer.step()

    return {
        "loss":          total.item(),
        "loss_pi":       losses_pi["loss"].item(),
        "loss_phi":      losses_phi["loss"].item(),
        "pi_ce":         losses_pi["ce"].item(),
        "pi_efficiency": losses_pi["efficiency"].item(),
        "phi_kd":        losses_phi["kd"].item(),
        "phi_ce":        losses_phi["ce"].item(),
    }
