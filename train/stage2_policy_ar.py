"""
train/stage2_policy_ar.py
Stage-2: Train policy network pi for Action Recognition.
Fixed: phi run in eval/no_grad mode (frozen); tau properly passed to pi.forward().
"""

import torch
from typing import Dict

from models.fusion import CrossModalStudentPhi
from models.policy_pi_ar import PolicyNetAR
from losses.distillation import pi_ar_loss, exit_head_distillation_loss
from utils.frame_gating import gated_phi_forward, mask_pool


def train_step_exit_heads_ar(
    phi: CrossModalStudentPhi,
    pi_ar: PolicyNetAR,
    batch_seq: Dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
    kd_temperature: float = 2.0,
) -> Dict[str, float]:
    """Train only the three shallow Exit Heads against a frozen final policy.

    This is the clean second phase discussed in the implementation plan:
    load a trained AR policy, freeze its original backbone/final head, and fit
    each shallow projection to the final keep/drop logits.  Vision/fusion and
    task recognition are deliberately skipped because the KD target is entirely
    inside the audio policy network.
    """
    pi_ar.eval()
    base_pi = getattr(pi_ar, "module", pi_ar)
    base_pi.exit_heads.train()
    phi.eval()

    B, T = batch_seq["A_seq"].shape[:2]
    A_seq = batch_seq["A_seq"].to(device)
    optimizer.zero_grad()

    with torch.no_grad():
        z_audio_tensor = phi.encode_audio(
            A_seq.reshape(B * T, *A_seq.shape[2:])
        ).reshape(B, T, -1)

    pi_out = pi_ar(
        z_audio_tensor,
        hard=False,
        return_all_exits=True,
        deterministic=True,
    )
    exit_kd = exit_head_distillation_loss(
        pi_out["exit_logits"],
        pi_out["logits_frame"],
        T=kd_temperature,
    )
    exit_kd["loss"].backward()
    optimizer.step()

    result = {"loss": exit_kd["loss"].item(), "exit_kd": exit_kd["loss"].item()}
    for i, (head_loss, agreement) in enumerate(
        zip(exit_kd["per_head"], exit_kd["agreement"]), start=1
    ):
        result[f"exit{i}_kd"] = head_loss.item()
        result[f"exit{i}_agreement"] = agreement.item()
    return result


def train_step_policy_ar(
    phi: CrossModalStudentPhi,
    pi_ar: PolicyNetAR,
    batch_seq: Dict[str, torch.Tensor],
    lam_frame: float,
    gamma_miscls: float = 1.0,
    tau: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
    recognizer=None,                  # TemporalKeyframeHead (frozen here); None → paper mode
    paper_gate: bool = False,
    use_behavior: bool = True,        # False → drop AR's dead constant behavior token
    frame_gating: str = "compact",    # "compact" → encode ONLY kept frames (matches eval)
    exit_kd_weight: float = 0.0,      # >0 trains the three layer-wise Exit Heads
    exit_kd_temperature: float = 2.0,
) -> Dict[str, float]:
    """
    Stage-2 AR policy training step (keyframe selection).

    Two recognition modes, selected by ``recognizer``:

    * ``recognizer`` given ("fixed" mode) — the AR policy's keep/drop mask is fed to
      the FROZEN temporal recognizer (TemporalKeyframeHead), which reasons jointly
      over the kept keyframes and classifies. Gradient flows through the recognizer's
      mask-pool into the policy, so selection genuinely drives accuracy.

    * ``recognizer=None`` (paper mode) — literal paper §3.2 "Action Recognition":
      there is no separate recognizer module. Each frame is classified independently
      by φ's own fusion head, and the T per-frame logits are mask-pooled (weighted
      mean over the kept frames) to get the segment prediction. Because per-frame φ
      logits within one action segment are nearly identical, this masked mean is
      close to argmax-invariant to *which* frames are kept — i.e. this reproduces the
      paper's literal design, INCLUDING the property that keyframe selection has
      little effect on the predicted class. This is intentional when this mode is
      selected (baseline for reproducing the paper before any independent fix).

    φ (and the recognizer, in fixed mode) are frozen — only pi_ar is optimised.

    Expected batch_seq keys:
        "I_seq" : (B, T, 3, H, W)
        "A_seq" : (B, T, C_a, T_a)
        "B_seq" : (B, T, T_b, D_b)
        "y"     : (B,)  labels

    Returns dict of scalar losses.
    """
    pi_ar.train()
    phi.eval()
    if recognizer is not None:
        recognizer.eval()

    B, T = batch_seq["I_seq"].shape[:2]
    I_seq = batch_seq["I_seq"].to(device)
    A_seq = batch_seq["A_seq"].to(device)
    B_seq = batch_seq["B_seq"].to(device)

    optimizer.zero_grad()

    # ── 1. Audio preview over EVERY frame (drives the selection) ──────────────
    with torch.no_grad():
        z_audio_tensor = phi.encode_audio(
            A_seq.reshape(B * T, *A_seq.shape[2:])
        ).reshape(B, T, -1)                                    # (B, T, d)

    # ── 2. Policy forward (audio-driven keyframe selection) ───────────────────
    # hard=True under compact gating: the selection is discrete, so we need PyTorch's
    # straight-through Gumbel (one-hot forward, soft gradient backward) for ∂L/∂mask
    # to still reach the policy. The soft mask (hard=False) is kept for the "mask"
    # path, where every frame is encoded and dropped frames can still carry gradient.
    pi_out     = pi_ar(
        z_audio_tensor,
        tau=tau,
        hard=(frame_gating == "compact"),
        return_all_exits=(exit_kd_weight > 0.0),
    )
    frame_mask = pi_out["frame_mask"]                 # (B, T) keyframe keep-mask

    # ── 3. Vision + fusion on the KEPT frames only ────────────────────────────
    # Same code path as evaluate.py (utils/frame_gating), so Stage 2 trains the policy
    # against exactly the feature distribution it will meet at inference. Encoding all
    # T here would let dropped frames leak into kept frames through TSM's shift.
    if frame_gating == "compact":
        g = gated_phi_forward(phi, I_seq, B_seq, z_audio_tensor, frame_mask,
                              use_behavior=use_behavior, phi_no_grad=True)
        z_ar_tensor, logits_tensor = g["z_ar"], g["logits"]
        pool_w, frame_mask = g["pool_w"], g["eff_mask"]
    else:
        with torch.no_grad():
            out = phi(
                I_seq.reshape(B * T, *I_seq.shape[2:]),
                A_seq.reshape(B * T, *A_seq.shape[2:]),
                B_seq.reshape(B * T, *B_seq.shape[2:]),
                n_segment=T, use_behavior=use_behavior,
            )
        z_ar_tensor   = out["z_ar"].reshape(B, T, -1)
        logits_tensor = out["logits"].reshape(B, T, -1)
        pool_w        = frame_mask.unsqueeze(-1)

    if recognizer is not None:
        # Keyframe-gated prediction: the frozen recognizer classifies from the KEPT
        # frames; grad flows back through its mask-pool into the policy.
        task_logits, _ = recognizer(z_ar_tensor, frame_mask=pool_w.squeeze(-1))
    else:
        # Paper-literal recognition: mask-pool per-frame phi logits. With TSM enabled
        # these are no longer independent across t — each frame's logits already carry
        # its neighbours' features — so which frames the policy keeps now changes the
        # pooled argmax.
        task_logits = mask_pool(logits_tensor, pool_w)

    y = batch_seq["y"].to(device)
    losses = pi_ar_loss(task_logits, y, frame_mask, lam_frame, gamma=gamma_miscls,
                        paper_gate=paper_gate)

    # Optional layer-wise exit training.  Each shallow projection learns the
    # original full-depth policy's per-frame keep/drop distribution.  The final
    # logits are detached inside the loss, so they remain the teacher rather than
    # being pulled toward randomly initialised exits.
    if exit_kd_weight > 0.0:
        exit_kd = exit_head_distillation_loss(
            pi_out["exit_logits"],
            pi_out["logits_frame"],
            T=exit_kd_temperature,
        )
        losses["exit_kd"] = exit_kd["loss"]
        losses["loss"] = losses["loss"] + exit_kd_weight * exit_kd["loss"]
        for i, (head_loss, agreement) in enumerate(
            zip(exit_kd["per_head"], exit_kd["agreement"]), start=1
        ):
            losses[f"exit{i}_kd"] = head_loss
            losses[f"exit{i}_agreement"] = agreement

    losses["loss"].backward()
    optimizer.step()

    # Discard stray grads that landed on the frozen recognizer (not in the optimizer).
    if recognizer is not None:
        recognizer.zero_grad(set_to_none=True)

    return {k: v.item() for k, v in losses.items()}
