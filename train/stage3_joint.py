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
from losses.distillation import (cfd_loss, kd_loss, pi_loss, pi_ar_loss, ba_pi_loss,
                                 channel_efficiency_loss, CFDLossWeights)
from utils.frame_gating import gated_phi_forward, mask_pool
from utils.distributed import allreduce_grads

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
    recognizer=None,                             # TemporalKeyframeHead (AR only); None → paper mode
    paper_gate: bool = False,
    drop_ar_behavior: bool = False,              # True → AR fusion uses [z_v, z_a] only
    frame_gating: str = "compact",               # "compact" → encode ONLY kept frames (matches eval)
    ab_temporal: str = "none",                   # ASL/BA visual path: "none"|"tsm"|"adafuse"
    adafuse_ctrl=None,                           # AdaFuseController, or None
    lam_channel: float = 0.0,                    # AdaFuse reuse incentive weight
) -> Dict[str, float]:
    """
    Joint training step.

    L_joint = eta1 * L_pi  +  eta2 * L_phi

    For AR, ``recognizer`` selects the recognition mode (see train_step_policy_ar
    for the full explanation):

    * given ("fixed" mode) — L_pi is the keyframe-gated prediction of the temporal
      ``recognizer`` (jointly finetuned with φ and the policy): the recognizer
      classifies from the frames the policy keeps, so L_pi's gradient trains the
      policy to select good frames, the recognizer to read them, and φ to make them
      recognisable.
    * ``None`` (paper mode) — literal paper design: no separate recognizer: the T
      per-frame φ logits (already computed below for the CFD loss) are mask-pooled
      by the policy's frame_mask to get the segment prediction.

    L_phi keeps φ aligned to the TIM teacher via the per-frame distillation
    (unchanged in both modes).
    """
    model_phi.train()
    model_pi.train()
    if recognizer is not None:
        recognizer.train()

    # AdaFuse gates the ASL/BA visual path only (see models/adafuse.py and the
    # model.ab_temporal switch): AR keeps its own encoder behaviour so this branch
    # stays independent of the AR keyframe work. Disabled explicitly on the AR path
    # so a controller left enabled by a previous ASL/BA step cannot bleed across.
    use_adafuse = (task in ("asl", "ba") and ab_temporal == "adafuse"
                   and adafuse_ctrl is not None)
    if adafuse_ctrl is not None:
        if use_adafuse:
            adafuse_ctrl.train()
            adafuse_ctrl.set_state(tau=tau, hard=True, enabled=True)
        else:
            adafuse_ctrl.set_state(enabled=False)

    B, T = batch_seq["I_seq"].shape[:2]
    # ``None`` = no teacher for this task (ASL/BA: EasyCom and AEA have no TIM-style
    # teacher wired up). The CFD term is then omitted entirely rather than distilled
    # against a placeholder — feeding zeros would pull the student towards a uniform
    # distribution, which is worse than no distillation at all.
    if teacher_logits_seq is not None:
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
    I_seq = batch_seq["I_seq"].to(device)
    A_seq = batch_seq["A_seq"].to(device)
    B_seq = batch_seq["B_seq"].to(device)
    # AR has no behavior modality, so its dead constant z_b is kept out of the fusion
    # (ASL/BA genuinely use behavior and keep all three tokens).
    use_beh    = (task != "ar" or not drop_ar_behavior)
    ar_compact = (task == "ar" and frame_gating == "compact")
    pi_out = frame_mask = pool_w = None

    if ar_compact:
        # ── Gated AR path: select keyframes FIRST, then encode only those ──────
        # Audio previews every frame (that is what drives selection and what
        # utils/efficiency.py bills at full T); the visual encoder and fusion run
        # only on the kept frames, so Stage 3 finetunes φ on exactly the feature
        # distribution inference produces. Encoding all T here and down-weighting
        # afterwards would let dropped frames leak into kept ones via TSM's shift.
        z_a_all = model_phi.encode_audio(
            A_seq.reshape(B * T, *A_seq.shape[2:])
        ).reshape(B, T, -1)
        # hard=True → straight-through Gumbel, so the discrete selection still passes
        # gradient to the policy through pool_w. z_a is detached into pi (as before):
        # the policy is trained by L_pi, not by shaping φ's audio features.
        pi_out     = model_pi(z_a_all.detach(), tau=tau, hard=True)
        frame_mask = pi_out["frame_mask"]
        g = gated_phi_forward(model_phi, I_seq, B_seq, z_a_all, frame_mask,
                              use_behavior=use_beh, phi_no_grad=False)
        logits_tensor      = g["logits"]              # (B, K, C)
        logits_noun_tensor = g["logits_noun"]
        z_ar_t             = g["z_ar"]
        pool_w             = g["pool_w"]
        frame_mask         = g["eff_mask"]
        z_v_t = z_b_t = None                          # unused on the AR path
        z_a_t = z_a_all.detach()
        z_align_seq = g.get("z_align")
    else:
        I  = I_seq.reshape(B * T, *I_seq.shape[2:])
        A  = A_seq.reshape(B * T, *A_seq.shape[2:])
        Bx = B_seq.reshape(B * T, *B_seq.shape[2:])
        # n_segment=T tells φ's TSM how the time axis is folded into the batch dim.
        # AR always folds it (its paper-literal head needs TSM to break permutation
        # invariance). ASL/BA fold it only when model.ab_temporal asks for temporal
        # modelling — at "none" the shift stays a no-op and the encoder is the plain
        # per-frame CNN, which is the baseline rung of the ASL/BA ladder.
        n_seg = T if (task == "ar" or ab_temporal in ("tsm", "adafuse")) else None
        out = model_phi(I, A, Bx, n_segment=n_seg, use_behavior=use_beh)

        logits_tensor = out["logits"].reshape(B, T, -1)  # (B, T, C)
        logits_noun_tensor = (
            out["logits_noun"].reshape(B, T, -1) if "logits_noun" in out else None
        )
        # AR: detach — these per-modality features are only inputs to pi, and AR's
        # L_phi already trains φ through logits_tensor.
        # ASL/BA: keep the graph. L_pi is the ONLY task loss on those paths (BA has no
        # CFD term at all), so detaching here would mean Stage 3 "joint" finetuning
        # never actually updates φ for them — and, under ab_temporal="adafuse", would
        # also cut the only signal reaching the channel policy.
        _keep_graph = task in ("asl", "ba")
        z_v_t = out["z_v"].reshape(B, T, -1)
        z_a_t = out["z_a"].reshape(B, T, -1)
        z_b_t = out["z_b"].reshape(B, T, -1)
        if not _keep_graph:
            z_v_t, z_a_t, z_b_t = z_v_t.detach(), z_a_t.detach(), z_b_t.detach()
        # Live-modality token sequence (z_v ⊕ z_a) for the AR recognizer — NOT detached:
        # L_pi finetunes φ through the recognizer's keyframe-gated prediction (true joint
        # training). Drops the dead behavior token that z_phi averaged in.
        z_ar_t = out["z_ar"].reshape(B, T, -1)
        z_align_seq = out["z_align"].reshape(B, T, -1) if "z_align" in out else None

    # ── L_phi: pool over the frames the model actually used ──
    # Gated AR pools over the KEPT frames (weighted by the straight-through mask) so
    # the distillation target matches the shipped prediction; every other path means
    # over all T as before.
    def _pool(x):
        if x is None:
            return None
        return mask_pool(x, pool_w) if ar_compact else x.mean(dim=1)

    student_logits_mean = _pool(logits_tensor)            # (B, C)
    teacher_logits_mean = (teacher_logits_seq.mean(dim=1)
                           if teacher_logits_seq is not None else None)
    # Feature alignment: student projection (phi.align_proj) pooled over time, aligned
    # to the REAL teacher embedding. No silent self-alignment — if either side is
    # unavailable the alignment term is zeroed inside cfd_loss.
    z_align_mean = _pool(z_align_seq)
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
                                masks, lambdas, gamma=gamma_miscls, paper_gate=paper_gate)
        losses_phi = {"loss": _zero, "kd": _zero, "ce": _zero}
    elif teacher_logits_mean is None:
        # ASL with no teacher wired up: L_pi is the whole objective (see the
        # teacher_logits_seq note at the top of this function).
        pi_out = model_pi(z_v_t, z_a_t, z_b_t, tau=tau, task="asl")
        masks  = pi_out["masks"]
        y_asl  = batch_seq.get("y_asl", batch_seq["y"]).to(device)
        losses_pi  = pi_loss(pi_out["task_logits"], y_asl, masks, lambdas,
                             gamma=gamma_miscls, paper_gate=paper_gate)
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
            losses_pi = pi_loss(pi_out["task_logits"], y_asl, masks, lambdas,
                                gamma=gamma_miscls, paper_gate=paper_gate)
        else:  # ar — audio-driven keyframe selection
            if not ar_compact:
                # AR frame selection is audio-driven (audio previewing): feed the
                # per-frame audio feature z_a (detached) to the policy.
                pi_out     = model_pi(z_a_t, tau=tau)
                frame_mask = pi_out["frame_mask"]               # (B, T)
                pool_w     = frame_mask.unsqueeze(-1)
            # (ar_compact selected keyframes before encoding — see above.)
            if recognizer is not None:
                # Keyframe-gated prediction: the recognizer reasons jointly over the
                # KEPT frames. Backprop trains policy (frame selection) + recognizer + φ.
                task_logits, _ = recognizer(z_ar_t, frame_mask=pool_w.squeeze(-1))
            else:
                # Paper-literal recognition: mask-pool the per-frame φ logits
                # (logits_tensor was already computed above for the CFD loss).
                task_logits = mask_pool(logits_tensor, pool_w)
            losses_pi = pi_ar_loss(task_logits, y, frame_mask, lam_frame,
                                   gamma=gamma_miscls, paper_gate=paper_gate)
            # Add noun CE to phi loss when noun head and labels are available
            if logits_noun_tensor is not None and "y_noun" in batch_seq:
                logits_noun_mean = _pool(logits_noun_tensor)
                y_noun = batch_seq["y_noun"].to(device)
                noun_ce = F.cross_entropy(logits_noun_mean, y_noun,
                                          label_smoothing=cfd_w.label_smoothing)
                # Distil noun from TIM when available (KD + CE), else CE only.
                if teacher_logits_noun is not None:
                    teacher_noun_mean = teacher_logits_noun.to(device).mean(dim=1)
                    noun_kd = kd_loss(logits_noun_mean, teacher_noun_mean, T=cfd_w.T)
                    losses_phi["loss"] = losses_phi["loss"] \
                        + cfd_w.alpha * noun_kd + (1 - cfd_w.alpha) * noun_ce
                else:
                    losses_phi["loss"] = losses_phi["loss"] + noun_ce

    total = eta1 * losses_pi["loss"] + eta2 * losses_phi["loss"]
    keep_ratio = adafuse_ctrl.keep_ratio() if use_adafuse else None
    if keep_ratio is not None:
        total = total + channel_efficiency_loss(keep_ratio, lam_channel)
    total.backward()
    if use_adafuse:
        allreduce_grads(adafuse_ctrl)   # see utils/distributed.allreduce_grads
    optimizer.step()

    if keep_ratio is not None:
        return {
            "loss":          total.item(),
            "loss_pi":       losses_pi["loss"].item(),
            "loss_phi":      losses_phi["loss"].item(),
            "pi_ce":         losses_pi["ce"].item(),
            "pi_efficiency": losses_pi["efficiency"].item(),
            "phi_kd":        losses_phi["kd"].item(),
            "phi_ce":        losses_phi["ce"].item(),
            "keep_ratio":    keep_ratio.item(),
        }
    return {
        "loss":          total.item(),
        "loss_pi":       losses_pi["loss"].item(),
        "loss_phi":      losses_phi["loss"].item(),
        "pi_ce":         losses_pi["ce"].item(),
        "pi_efficiency": losses_pi["efficiency"].item(),
        "phi_kd":        losses_phi["kd"].item(),
        "phi_ce":        losses_phi["ce"].item(),
    }
