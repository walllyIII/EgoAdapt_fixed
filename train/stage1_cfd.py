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
from losses.distillation import cfd_loss, kd_loss, CFDLossWeights

# Emit the "feature distillation disabled" warning only once per process, not per step.
_WARNED_NO_ALIGN = False


def _warn_no_alignment(reason: str) -> None:
    global _WARNED_NO_ALIGN
    if not _WARNED_NO_ALIGN:
        print(
            "\n[stage1][WARNING] Feature-alignment term is DISABLED "
            f"({reason}). The student is training on KD + CE only — this is NOT "
            "the full Cross-Modal Feature Distillation. Install TIM with a real "
            "checkpoint and provide epic_visual_feat_dir / epic_audio_feat_dir to "
            "enable feature distillation.\n"
        )
        _WARNED_NO_ALIGN = True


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
        # Real teacher feature embedding for alignment, if the teacher exposes one.
        z_teacher = teacher_out.get("z")
        if z_teacher is not None:
            z_teacher = z_teacher.to(device).detach()        # (B, D_teacher)

    # Student-side projection into the teacher feature space (phi.align_proj).
    # Present iff phi was built with teacher_feat_dim. If the teacher gives a
    # feature but the student has no projection (or vice-versa), alignment is
    # disabled loudly instead of silently aligning the student to itself.
    z_align = out_phi.get("z_align")
    if z_teacher is not None and z_align is None:
        _warn_no_alignment("phi has no align_proj (teacher_feat_dim was not set)")
    elif z_teacher is None:
        _warn_no_alignment("teacher returned no feature embedding")

    losses = cfd_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=y,
        z_student=z_align,
        z_teacher=z_teacher,
        weights=weights,
    )

    # Noun head: distil from TIM's noun logits (KD) + hard-label CE, mirroring the
    # verb term. When the teacher exposes no noun logits (random fallback, or a
    # checkpoint without a noun head) this falls back to CE only.
    logits_noun = out_phi.get("logits_noun")
    if logits_noun is not None and "y_noun" in batch:
        y_noun = batch["y_noun"].to(device)
        noun_ce = F.cross_entropy(logits_noun, y_noun,
                                  label_smoothing=weights.label_smoothing)
        teacher_noun = teacher_out.get("logits_noun")
        if teacher_noun is not None:
            teacher_noun = teacher_noun.to(device)
            noun_kd = kd_loss(logits_noun, teacher_noun, T=weights.T)
            losses["loss"]    = losses["loss"] + weights.alpha * noun_kd \
                                + (1 - weights.alpha) * noun_ce
            losses["kd_noun"] = noun_kd
        else:
            losses["loss"] = losses["loss"] + noun_ce
        losses["ce_noun"] = noun_ce

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}


def train_step_seq(
    phi: CrossModalStudentPhi,
    teacher,                          # TIMTeacher or SWLTeacherLite
    batch_seq: Dict[str, torch.Tensor],
    weights: CFDLossWeights,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    recognizer=None,                  # TemporalKeyframeHead (AR sequence recognizer)
    use_behavior: bool = True,        # False → drop AR's dead constant behavior token
) -> Dict[str, float]:
    """
    Multi-frame Stage-1 step — trains φ (and the temporal recognizer) exactly the
    way AR is EVALUATED.

    AR is now recognized by ``TemporalKeyframeHead``: the T per-frame joint tokens
    z_phi are fed as a (B, T, d) sequence and the head reasons jointly over them.
    So Stage 1 distils that SEQUENCE prediction (all frames kept, i.e. the "w/o
    TeMPLe" recognizer) against the segment-level teacher — matching how eval runs
    the recognizer. The per-frame pooled-logit distillation is retained as an
    auxiliary term so φ's encoders/fusion keep a strong per-frame teacher signal
    (deep supervision) and the per-frame head stays meaningful.

    Implementation: flatten (B, T, …) → (B*T, …) for ONE batched φ forward (DDP-safe;
    no repeated forward per backward), then reshape and either mean over T (per-frame
    aux) or feed the (B, T, d) sequence to the recognizer.

    Expected batch_seq keys: "I_seq" (B,T,…), "A_seq" (B,T,…), "B_seq" (B,T,…),
    "y" (B,), optional "y_noun" (B,), "teacher_inputs" (segment-level).
    """
    phi.train()
    if recognizer is not None:
        recognizer.train()

    I_seq = batch_seq["I_seq"].to(device)
    A_seq = batch_seq["A_seq"].to(device)
    B_seq = batch_seq["B_seq"].to(device)
    y     = batch_seq["y"].to(device)
    B, T  = I_seq.shape[:2]

    optimizer.zero_grad()

    # One batched forward over all B*T frames. n_segment=T tells φ's TSM how the time
    # axis is folded into the batch dim; without it the shift would silently be a
    # no-op and the per-frame features would stay permutation-invariant.
    out_phi = phi(
        I_seq.reshape(B * T, *I_seq.shape[2:]),
        A_seq.reshape(B * T, *A_seq.shape[2:]),
        B_seq.reshape(B * T, *B_seq.shape[2:]),
        n_segment=T,
        use_behavior=use_behavior,
    )

    def _pool(x):  # (B*T, D) → (B, D) mean over the T frames (matches eval logit-mean)
        return x.reshape(B, T, *x.shape[1:]).mean(dim=1)

    student_logits = _pool(out_phi["logits"])     # (B, C) pooled per-frame verb logits (aux)
    z_align        = out_phi.get("z_align")
    z_align        = _pool(z_align) if z_align is not None else None

    with torch.no_grad():
        teacher_out    = teacher(batch_seq.get("teacher_inputs"))
        teacher_logits = teacher_out["logits"].to(device)
        z_teacher      = teacher_out.get("z")
        if z_teacher is not None:
            z_teacher = z_teacher.to(device).detach()

    if z_teacher is not None and z_align is None:
        _warn_no_alignment("phi has no align_proj (teacher_feat_dim was not set)")
    elif z_teacher is None:
        _warn_no_alignment("teacher returned no feature embedding")

    losses = cfd_loss(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=y,
        z_student=z_align,
        z_teacher=z_teacher,
        weights=weights,
    )

    # Noun head (per-frame aux): distil pooled noun logits, mirroring the verb term.
    logits_noun = out_phi.get("logits_noun")
    teacher_noun = teacher_out.get("logits_noun")
    if logits_noun is not None and "y_noun" in batch_seq:
        y_noun  = batch_seq["y_noun"].to(device)
        nl      = _pool(logits_noun)               # (B, C_noun) pooled
        noun_ce = F.cross_entropy(nl, y_noun, label_smoothing=weights.label_smoothing)
        if teacher_noun is not None:
            tn = teacher_noun.to(device)
            noun_kd = kd_loss(nl, tn, T=weights.T)
            losses["loss"]    = losses["loss"] + weights.alpha * noun_kd \
                                + (1 - weights.alpha) * noun_ce
            losses["kd_noun"] = noun_kd
        else:
            losses["loss"] = losses["loss"] + noun_ce
        losses["ce_noun"] = noun_ce

    # ── Temporal recognizer (PRIMARY AR signal): distil the SEQUENCE prediction ──
    # over ALL frames (frame_mask=None) against the segment teacher, verb + noun.
    if recognizer is not None:
        z_ar_seq = out_phi["z_ar"].reshape(B, T, -1)            # (B, T, 2d) live modalities
        seq_verb, seq_noun = recognizer(z_ar_seq, frame_mask=None)
        recog_kd = kd_loss(seq_verb, teacher_logits, T=weights.T)
        recog_ce = F.cross_entropy(seq_verb, y, label_smoothing=weights.label_smoothing)
        losses["loss"]     = losses["loss"] + weights.alpha * recog_kd \
                             + (1 - weights.alpha) * recog_ce
        losses["recog_kd"] = recog_kd
        losses["recog_ce"] = recog_ce
        if "y_noun" in batch_seq:
            y_noun = batch_seq["y_noun"].to(device)
            recog_noun_ce = F.cross_entropy(seq_noun, y_noun,
                                            label_smoothing=weights.label_smoothing)
            if teacher_noun is not None:
                recog_noun_kd = kd_loss(seq_noun, teacher_noun.to(device), T=weights.T)
                losses["loss"] = losses["loss"] + weights.alpha * recog_noun_kd \
                                 + (1 - weights.alpha) * recog_noun_ce
            else:
                losses["loss"] = losses["loss"] + recog_noun_ce
            losses["recog_ce_noun"] = recog_noun_ce

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}
