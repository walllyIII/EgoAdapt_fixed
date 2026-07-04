"""
train/stage2_policy_ar.py
Stage-2: Train policy network pi for Action Recognition.
Fixed: phi run in eval/no_grad mode (frozen); tau properly passed to pi.forward().
"""

import torch
from typing import Dict

from models.fusion import CrossModalStudentPhi
from models.policy_pi_ar import PolicyNetAR
from losses.distillation import pi_ar_loss


def train_step_policy_ar(
    phi: CrossModalStudentPhi,
    pi_ar: PolicyNetAR,
    batch_seq: Dict[str, torch.Tensor],
    lam_frame: float,
    gamma_miscls: float = 1.0,
    tau: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
    recognizer=None,                  # TemporalKeyframeHead (frozen here)
) -> Dict[str, float]:
    """
    Stage-2 AR policy training step (keyframe selection).

    The AR policy emits one keep/drop decision per frame. The kept keyframes are fed
    (as a mask) to the FROZEN temporal recognizer, which reasons jointly over them
    and classifies — so the loss depends on *which* frames the policy selects, and
    its gradient (through the recognizer's mask-pool) trains the policy to keep the
    frames that maximise recognition accuracy. ``lam_frame`` penalises the fraction
    of frames kept (temporal budget).

    φ and the recognizer are frozen (only pi_ar is optimised); the recognizer is
    still run WITH autograd so gradients reach the policy, then its stray grads are
    cleared after the step.

    Expected batch_seq keys:
        "I_seq" : (B, T, 3, H, W)
        "A_seq" : (B, T, C_a, T_a)
        "B_seq" : (B, T, T_b, D_b)
        "y"     : (B,)  labels

    Returns dict of scalar losses.
    """
    if recognizer is None:
        raise ValueError(
            "train_step_policy_ar requires a TemporalKeyframeHead `recognizer`: the "
            "AR policy is trained by backprop through the recognizer's keyframe-gated "
            "prediction. Pass the recognizer built in train_all."
        )

    pi_ar.train()
    phi.eval()
    recognizer.eval()

    B, T = batch_seq["I_seq"].shape[:2]

    # ── Collect frozen phi features over time (audio feature → policy; joint token
    #    z_phi → recognizer). AR frame selection is audio-driven ("audio previewing").
    z_audio_seq, z_phi_seq = [], []
    with torch.no_grad():
        for t in range(T):
            I_t = batch_seq["I_seq"][:, t].to(device)
            A_t = batch_seq["A_seq"][:, t].to(device)
            B_t = batch_seq["B_seq"][:, t].to(device)
            out = phi(I_t, A_t, B_t)
            z_audio_seq.append(out["z_a"])           # (B, d) audio feature → policy
            z_phi_seq.append(out["z_phi"])           # (B, d) joint token → recognizer

    z_audio_tensor = torch.stack(z_audio_seq, dim=1)  # (B, T, d)  frozen policy input
    z_phi_tensor   = torch.stack(z_phi_seq,   dim=1)  # (B, T, d)  frozen recognizer input

    # ── Policy forward (audio-driven keyframe selection) ──
    optimizer.zero_grad()
    pi_out     = pi_ar(z_audio_tensor, tau=tau)
    frame_mask = pi_out["frame_mask"]                 # (B, T) keyframe keep-mask

    # Keyframe-gated prediction: the frozen recognizer classifies from the KEPT
    # frames; grad flows back through its mask-pool into the policy.
    task_logits, _ = recognizer(z_phi_tensor, frame_mask=frame_mask)

    y = batch_seq["y"].to(device)
    losses = pi_ar_loss(task_logits, y, frame_mask, lam_frame, gamma=gamma_miscls)

    losses["loss"].backward()
    optimizer.step()

    # Discard stray grads that landed on the frozen recognizer (not in the optimizer).
    recognizer.zero_grad(set_to_none=True)

    return {k: v.item() for k, v in losses.items()}
