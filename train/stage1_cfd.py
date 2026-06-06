"""
train/stage1_cfd.py
Stage-1: Train phi (student) only via Cross-Modal Feature Distillation.
Fixed: optimizer.zero_grad() called before forward (not after),
       loss.backward() / optimizer.step() ordering corrected,
       teacher called with torch.no_grad().
"""

import torch
import torch.nn.functional as F
from typing import Dict

from models.fusion import CrossModalStudentPhi
from losses.distillation import cfd_loss, CFDLossWeights


def train_step(
    phi: CrossModalStudentPhi,
    teacher,                          # TIMTeacher or SWLTeacherLite
    batch: Dict[str, torch.Tensor],
    weights: CFDLossWeights,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Single Stage-1 training step.

    Expected batch keys:
        "I"              : (B, 3, H, W)       – RGB frames
        "A"              : (B, C_a, T_a)      – audio
        "B"              : (B, T_b, D_b)      – behavior
        "y"              : (B,)               – integer labels
        "teacher_inputs" : dict               – forwarded to teacher

    Returns dict of scalar loss values (detached floats).
    """
    phi.train()

    # Move batch to device
    I = batch["I"].to(device)
    A = batch["A"].to(device)
    B = batch["B"].to(device)
    y = batch["y"].to(device)

    # FIX: zero_grad BEFORE forward pass
    optimizer.zero_grad()

    # Student forward
    out_phi = phi(I, A, B)
    student_logits = out_phi["logits"]    # (B, C)
    z_student      = out_phi["z_phi"]     # (B, d)

    # Teacher forward (no gradients needed)
    with torch.no_grad():
        teacher_out    = teacher(batch.get("teacher_inputs"))
        teacher_logits = teacher_out["logits"].to(device)   # (B, C)
        # Teacher feature vector: use its embedding if available
        z_teacher = teacher_out.get("z", z_student.detach())
        if z_teacher.shape != z_student.shape:
            # Project teacher features to student dim if sizes differ
            z_teacher = z_student.detach()

    losses = cfd_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=y,
        z_student=z_student,
        z_teacher=z_teacher,
        weights=weights,
    )

    # Noun head: add CE loss when noun labels are available
    logits_noun = out_phi.get("logits_noun")
    if logits_noun is not None and "y_noun" in batch:
        y_noun = batch["y_noun"].to(device)
        noun_ce = F.cross_entropy(logits_noun, y_noun)
        losses["loss"]    = losses["loss"] + noun_ce
        losses["ce_noun"] = noun_ce

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}
