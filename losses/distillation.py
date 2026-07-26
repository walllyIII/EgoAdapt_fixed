"""
losses/distillation.py
KD, CE, feature-alignment and policy efficiency losses.
Fixed: KLDivLoss now uses reduction='batchmean' (correct PyTorch default for KD),
       removed size_average kwarg (deprecated since PyTorch 1.9),
       policy efficiency loss renamed to avoid collision with builtin 'sum'.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional


# ──────────────────────────────────────────────
# Loss weight config (dataclass for convenience)
# ──────────────────────────────────────────────
@dataclass
class CFDLossWeights:
    alpha: float = 0.5   # weight for KD loss
    beta:  float = 0.1   # weight for L1 feature alignment
    T:     float = 4.0   # KD temperature
    # Label smoothing for the HARD-label CE term only (Szegedy et al., CVPR 2016).
    # EPIC-KITCHENS verb/noun labels are heavily long-tailed and noisy at the segment
    # boundaries, where a one-hot target pushes the from-scratch student to overconfident
    # logits and hurts generalisation. Note this smooths the STUDENT's CE; the KD term
    # keeps the teacher's un-smoothed soft targets, which is what Müller et al.
    # (NeurIPS 2019) show matters — smoothing the *teacher* is what erases the class
    # similarity structure distillation depends on, and that is not done here.
    label_smoothing: float = 0.0


# ──────────────────────────────────────────────
# Cross-Modal Feature Distillation loss  L_phi
# ──────────────────────────────────────────────
def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    T: float = 4.0,
) -> torch.Tensor:
    """
    Soft-target Knowledge Distillation loss (Hinton et al.).
    Uses KLDivLoss with reduction='batchmean' – the only correct setting.
    """
    if student_logits.shape[-1] != teacher_logits.shape[-1]:
        return torch.zeros(1, device=student_logits.device, dtype=student_logits.dtype).squeeze()
    p_s = F.log_softmax(student_logits / T, dim=-1)
    p_t = F.softmax(teacher_logits     / T, dim=-1)
    # FIX: reduction='batchmean', removed deprecated size_average=False
    return F.kl_div(p_s, p_t, reduction="batchmean") * (T ** 2)


def ce_loss(student_logits: torch.Tensor, labels: torch.Tensor,
            label_smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(student_logits, labels, label_smoothing=label_smoothing)


def feature_alignment_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
) -> torch.Tensor:
    """L1 alignment between student and teacher feature vectors."""
    return F.l1_loss(z_student, z_teacher)


def cfd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    z_student: Optional[torch.Tensor],
    z_teacher: Optional[torch.Tensor],
    weights: CFDLossWeights,
) -> dict:
    """
    Combined Stage-1 loss:
        L_phi = alpha * L_KD  +  (1 - alpha) * CE  +  beta * L1

    Feature alignment (the L1 term) requires a real teacher feature vector
    ``z_teacher`` and a student projection ``z_student`` into the same space.
    When either is None (no teacher embedding available, e.g. TIM not installed)
    the alignment term is exactly zero and contributes no gradient — NOT a
    silent self-alignment. A genuine shape mismatch is a wiring bug and raises.
    """
    l_kd  = kd_loss(student_logits, teacher_logits, T=weights.T)
    l_ce  = ce_loss(student_logits, labels, label_smoothing=weights.label_smoothing)

    if z_student is None or z_teacher is None:
        l_ali = torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
    elif z_student.shape != z_teacher.shape:
        raise ValueError(
            f"Feature-alignment shape mismatch: z_student {tuple(z_student.shape)} "
            f"vs z_teacher {tuple(z_teacher.shape)}. The student's align_proj must "
            f"map into the teacher feature dim. Refusing to silently skip alignment."
        )
    else:
        l_ali = feature_alignment_loss(z_student, z_teacher)

    total = weights.alpha * l_kd + (1 - weights.alpha) * l_ce + weights.beta * l_ali
    return {"loss": total, "kd": l_kd, "ce": l_ce, "align": l_ali}


# ──────────────────────────────────────────────
# Policy efficiency loss  L_pi
# ──────────────────────────────────────────────
def policy_efficiency_loss(
    masks: torch.Tensor,          # (B, T, K)  soft keep-masks
    lambdas: List[float],         # per-modality efficiency weights  [λ_0, …, λ_{K-1}]
) -> torch.Tensor:
    """
    Penalises fraction of kept samples per modality.
    L_eff = Σ_k  λ_k * (mean fraction kept for modality k)^2
    FIX: renamed from 'sum' to 'policy_efficiency_loss' to avoid shadowing builtin.
    """
    assert masks.shape[-1] == len(lambdas), \
        f"masks has {masks.shape[-1]} modalities but {len(lambdas)} lambdas given"
    loss = torch.tensor(0.0, device=masks.device)
    for k, lam in enumerate(lambdas):
        frac_kept = masks[..., k].mean()    # scalar in [0, 1]
        loss = loss + lam * frac_kept ** 2
    return loss


def channel_efficiency_loss(
    keep_ratio: torch.Tensor,     # 0-d tensor: mean fraction of channels recomputed
    lam_channel: float,
) -> torch.Tensor:
    """Reuse incentive for AdaFuse's channel policy (models/adafuse.py).

        L_chan = lambda_channel * keep_ratio^2

    Same squared-fraction form as ``policy_efficiency_loss`` so the two efficiency
    terms stay on one scale.

    This term is **not optional** for the c-only (keep / reuse) policy this repo uses.
    AdaFuse's published policy has a third ``skip`` branch and a lambda*FLOPs regulariser;
    dropping ``skip`` removes the only branch that is strictly worse than ``keep`` for
    the task loss, so under a pure task objective ``keep`` weakly dominates ``reuse``
    and the policy collapses to recomputing every channel (keep_ratio -> 1.0, i.e. the
    plain per-frame encoder). This penalty is what makes reuse worth choosing. Ramp
    ``lam_channel`` from 0: AdaFuse's lambda=0.1 was tuned on a converged
    Something-Something model, and applying full efficiency pressure to an
    unconverged task loss collapses the policy the other way.
    """
    return lam_channel * keep_ratio ** 2


def _paper_gated_efficiency_loss(
    masks: torch.Tensor,          # (B, T, K)  soft keep-masks
    lambdas: List[float],
    correct: torch.Tensor,        # (B,) bool, detached
    gamma: float,
) -> torch.Tensor:
    """
    Literal paper Eq. 9 efficiency cost, per sample:
        C_k = (frac_kept_k)^2   if the sample's prediction is correct
              gamma             otherwise
    then  Σ_k λ_k * C_k , averaged over the batch.

    ``correct`` is a detached indicator (matches the paper's "when a correct
    prediction is produced" gate) — gradient reaches the mask only through the
    squared-fraction term on correctly-classified samples; misclassified
    samples get a constant cost (no efficiency gradient, all pressure is on
    the CE term instead). This differs from ``policy_efficiency_loss``, which
    applies the squared-fraction cost unconditionally — a smoother relaxation
    used by the (non-paper) "fixed" training mode.
    """
    assert masks.shape[-1] == len(lambdas), \
        f"masks has {masks.shape[-1]} modalities but {len(lambdas)} lambdas given"
    frac_kept = masks.mean(dim=1)                              # (B, K) per-sample, T-averaged
    lam = frac_kept.new_tensor(lambdas)                        # (K,)
    cost_correct = (frac_kept ** 2) * lam                       # (B, K)
    cost_wrong   = torch.full_like(cost_correct, gamma) * lam   # (B, K)
    per_sample = torch.where(correct.unsqueeze(-1), cost_correct, cost_wrong).sum(dim=-1)
    return per_sample.mean()


def pi_loss(
    task_logits: torch.Tensor,    # (B, C)
    labels: torch.Tensor,         # (B,)
    masks: torch.Tensor,          # (B, T, K)
    lambdas: List[float],
    gamma: float = 1.0,
    paper_gate: bool = False,
) -> dict:
    """
    Stage-2 policy loss (modality gating — ASL / BA).

    paper_gate=False (default, "fixed" mode) — differentiable relaxation:
        L_pi = gamma * CE  +  Σ_k λ_k * frac_kept_k^2

    paper_gate=True ("paper" mode) — literal paper Eq. 9:
        L_pi = CE  +  Σ_k λ_k * C_k(correct)   (see _paper_gated_efficiency_loss)
    """
    l_ce = ce_loss(task_logits, labels)
    if paper_gate:
        correct = (task_logits.argmax(dim=-1) == labels).detach()
        l_eff   = _paper_gated_efficiency_loss(masks, lambdas, correct, gamma)
        total   = l_ce + l_eff
    else:
        l_eff = policy_efficiency_loss(masks, lambdas)
        total = gamma * l_ce + l_eff
    return {"loss": total, "ce": l_ce, "efficiency": l_eff}


# ──────────────────────────────────────────────
# Keyframe-selection losses  (AR policy)
# ──────────────────────────────────────────────
def frame_efficiency_loss(
    frame_mask: torch.Tensor,   # (B, T) soft keep-mask over frames
    lam_frame: float,           # single frame-budget weight
) -> torch.Tensor:
    """
    Penalise the fraction of frames the AR policy keeps (temporal sparsity):
        L_eff = λ_frame * (mean fraction of frames kept)^2

    Unlike policy_efficiency_loss (per-modality), the AR policy makes one keep/drop
    decision per frame, so there is a single cost term, not one per modality.
    """
    frac_kept = frame_mask.mean()    # scalar in [0, 1]
    return lam_frame * frac_kept ** 2


def _paper_gated_frame_efficiency_loss(
    frame_mask: torch.Tensor,   # (B, T) soft keep-mask over frames
    lam_frame: float,
    correct: torch.Tensor,      # (B,) bool, detached
    gamma: float,
) -> torch.Tensor:
    """AR (single-modality / per-frame) counterpart of _paper_gated_efficiency_loss."""
    frac_kept   = frame_mask.mean(dim=1)                              # (B,) per-sample
    cost_correct = lam_frame * frac_kept ** 2
    cost_wrong   = torch.full_like(cost_correct, lam_frame * gamma)
    return torch.where(correct, cost_correct, cost_wrong).mean()


def pi_ar_loss(
    task_logits: torch.Tensor,    # (B, C)
    labels: torch.Tensor,         # (B,)
    frame_mask: torch.Tensor,     # (B, T) keyframe keep-mask
    lam_frame: float,
    gamma: float = 1.0,
    paper_gate: bool = False,
) -> dict:
    """
    Stage-2/3 AR policy loss (keyframe selection).

    paper_gate=False (default, "fixed" mode):
        L_pi = gamma * CE  +  λ_frame * frac_frames_kept^2

    paper_gate=True ("paper" mode) — literal paper Eq. 9, single "modality" (frames):
        L_pi = CE  +  λ_frame * C(correct)   (see _paper_gated_frame_efficiency_loss)
    """
    l_ce = ce_loss(task_logits, labels)
    if paper_gate:
        correct = (task_logits.argmax(dim=-1) == labels).detach()
        l_eff   = _paper_gated_frame_efficiency_loss(frame_mask, lam_frame, correct, gamma)
        total   = l_ce + l_eff
    else:
        l_eff = frame_efficiency_loss(frame_mask, lam_frame)
        total = gamma * l_ce + l_eff
    return {"loss": total, "ce": l_ce, "efficiency": l_eff}


def ba_regression_loss(
    pred: torch.Tensor,     # (B, 3, 3, 3): (batch, n_horizons, n_behaviors, 3-D)
    y_gaze: torch.Tensor,   # (B, 3, 3): (batch, n_horizons, 3-D)
    y_orient: torch.Tensor, # (B, 3, 3)
    y_traj: torch.Tensor,   # (B, 3, 3)
) -> torch.Tensor:
    """Angular regression loss: mean(1 - cosine_similarity) over all horizons/behaviors."""
    # Stack ground-truth behaviors: (B, 3, 3, 3) = (B, n_horizons, n_behaviors, 3)
    gt = torch.stack([y_gaze, y_orient, y_traj], dim=2)
    pred_n = F.normalize(pred, dim=-1)
    gt_n   = F.normalize(gt,   dim=-1)
    return (1.0 - (pred_n * gt_n).sum(-1)).mean()


def ba_pi_loss(
    ba_pred: torch.Tensor,  # (B, 3, 3, 3)
    y_gaze: torch.Tensor,
    y_orient: torch.Tensor,
    y_traj: torch.Tensor,
    masks: torch.Tensor,    # (B, T, K)
    lambdas: List[float],
    gamma: float = 1.0,
    paper_gate: bool = False,
) -> dict:
    """
    Stage-2/3 BA policy loss: angular regression + efficiency.

    paper_gate is accepted for call-site symmetry with pi_loss / pi_ar_loss but
    has no effect here: paper Eq. 9's "correct prediction" gate is defined for
    classification (argmax == label) and has no literal reading for BA's
    continuous angular-error output, so BA always uses the smooth relaxation.
    """
    l_reg = ba_regression_loss(ba_pred, y_gaze, y_orient, y_traj)
    l_eff = policy_efficiency_loss(masks, lambdas)
    total = gamma * l_reg + l_eff
    return {"loss": total, "ce": l_reg, "efficiency": l_eff}
