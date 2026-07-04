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


def ce_loss(student_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(student_logits, labels)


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
    l_ce  = ce_loss(student_logits, labels)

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


def pi_loss(
    task_logits: torch.Tensor,    # (B, C)
    labels: torch.Tensor,         # (B,)
    masks: torch.Tensor,          # (B, T, K)
    lambdas: List[float],
    gamma: float = 1.0,
) -> dict:
    """
    Stage-2 policy loss (modality gating — ASL / BA):
        L_pi = gamma * CE  +  Σ_k λ_k * frac_kept_k^2
    """
    l_ce  = ce_loss(task_logits, labels)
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


def pi_ar_loss(
    task_logits: torch.Tensor,    # (B, C)
    labels: torch.Tensor,         # (B,)
    frame_mask: torch.Tensor,     # (B, T) keyframe keep-mask
    lam_frame: float,
    gamma: float = 1.0,
) -> dict:
    """
    Stage-2/3 AR policy loss (keyframe selection):
        L_pi = gamma * CE  +  λ_frame * frac_frames_kept^2
    """
    l_ce  = ce_loss(task_logits, labels)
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
) -> dict:
    """Stage-2/3 BA policy loss: angular regression + efficiency."""
    l_reg = ba_regression_loss(ba_pred, y_gaze, y_orient, y_traj)
    l_eff = policy_efficiency_loss(masks, lambdas)
    total = gamma * l_reg + l_eff
    return {"loss": total, "ce": l_reg, "efficiency": l_eff}
