"""
train/stage2_policy_avloc_ba.py
Stage-2: Train policy network pi for ASL / BA.
"""

import contextlib

import torch
from typing import Dict, List, Optional

from models.fusion import CrossModalStudentPhi
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from losses.distillation import pi_loss, ba_pi_loss, channel_efficiency_loss
from utils.distributed import allreduce_grads

# One-shot warning flags (mirrors stage3_joint's _WARNED_NO_ALIGN).
_WARNED = {"phi_frozen": False}


def train_step_policy_avloc_ba(
    phi: CrossModalStudentPhi,
    pi_ab: PolicyNetASL_BA,
    batch_seq: Dict[str, torch.Tensor],
    lambdas: List[float],
    task: str = "asl",           # "asl" or "ba"
    gamma_miscls: float = 1.0,
    tau: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
    paper_gate: bool = False,
    ab_temporal: str = "none",   # "none" | "tsm" | "adafuse" (model.ab_temporal)
    adafuse_ctrl=None,           # AdaFuseController, or None
    lam_channel: float = 0.0,    # reuse incentive weight (ramped by the caller)
) -> Dict[str, float]:
    """
    Stage-2 ASL/BA policy training step.

    batch_seq keys:
        "I_seq"  : (B, T, 3, H, W)
        "A_seq"  : (B, T, C_a, T_a)
        "B_seq"  : (B, T, T_b, D_b)
        "y_asl"  : (B,)  ASL labels
        "y_ba"   : (B,)  BA labels

    ``ab_temporal`` selects how much temporal modelling the shared visual encoder does
    on this path (see models/adafuse.py and models/temporal_shift.py):

    * ``"none"``     — phi is called WITHOUT ``n_segment``, so TSM is a no-op and the
      encoder is the plain per-frame CNN. Reproduces the pre-AdaFuse behaviour.
    * ``"tsm"``      — ``n_segment=T``: the zero-parameter Temporal Shift Module inside
      each FasterNet block becomes active. No new parameters, nothing extra to train.
    * ``"adafuse"``  — ``n_segment=T`` plus the channel-wise keep/reuse policy. This is
      the only setting where ``adafuse_ctrl`` receives gradient.

    phi's PARAMETERS stay frozen in all three cases (Stage 2 trains policies only), but
    under ``"adafuse"`` the forward must NOT run under ``torch.no_grad()``: the channel
    policy's Gumbel weights multiply phi's activations, so the controller is only
    reachable if that part of the graph is built. Autograd still allocates nothing for
    phi's own weights because they have ``requires_grad=False``.
    """
    pi_ab.train()
    phi.eval()

    use_adafuse = (ab_temporal == "adafuse" and adafuse_ctrl is not None)
    if use_adafuse and not _WARNED["phi_frozen"] and any(
            p.requires_grad for p in phi.parameters()):
        _WARNED["phi_frozen"] = True
        print("\n[stage2][WARNING] ab_temporal='adafuse' but phi's parameters still "
              "have requires_grad=True. The forward below is NOT under no_grad (the "
              "channel policy needs the graph), so phi will accumulate gradients that "
              "no optimizer in this stage clears or applies — a silent memory leak. "
              "Call phi.requires_grad_(False) before Stage 2.\n")

    if use_adafuse:
        adafuse_ctrl.train()
        # hard=True → straight-through: the keep/reuse choice is discrete in the forward
        # (so the features match what a sparse implementation would produce) while the
        # soft weights still carry gradient back to the policy.
        adafuse_ctrl.set_state(tau=tau, hard=True, enabled=True)
    elif adafuse_ctrl is not None:
        adafuse_ctrl.set_state(enabled=False)

    B, T = batch_seq["I_seq"].shape[:2]
    n_segment = T if ab_temporal in ("tsm", "adafuse") else None

    # One batched pass over (B*T) instead of a T-step Python loop. The layout must be
    # time-major within each clip — (B, T, ...) -> (B*T, ...) — because that is what
    # models/temporal_shift.py folds back apart, and AdaFuse folds it the same way.
    I = batch_seq["I_seq"].reshape(B * T, *batch_seq["I_seq"].shape[2:]).to(device)
    A = batch_seq["A_seq"].reshape(B * T, *batch_seq["A_seq"].shape[2:]).to(device)
    Bx = batch_seq["B_seq"].reshape(B * T, *batch_seq["B_seq"].shape[2:]).to(device)

    optimizer.zero_grad()

    # no_grad only when nothing inside phi needs a graph (see docstring).
    grad_ctx = contextlib.nullcontext() if use_adafuse else torch.no_grad()
    with grad_ctx:
        out = phi(I, A, Bx, n_segment=n_segment)

    z_v = out["z_v"].reshape(B, T, -1)
    z_a = out["z_a"].reshape(B, T, -1)
    z_b = out["z_b"].reshape(B, T, -1)
    keep_ratio = adafuse_ctrl.keep_ratio() if use_adafuse else None
    if not use_adafuse:
        # Historical behaviour: phi is a frozen feature extractor, so its outputs carry
        # no graph. Detaching is redundant under no_grad but makes that explicit.
        z_v, z_a, z_b = z_v.detach(), z_a.detach(), z_b.detach()
    # Under "adafuse" the tokens are deliberately NOT detached: the task loss is the
    # ONLY signal that tells the channel policy which channels may be reused without
    # hurting the task. Cutting it here would leave the policy driven purely by the
    # reuse incentive, which drives keep_ratio to 0 and destroys the features. The
    # gradient passes THROUGH phi to reach the controller; phi's own weights have
    # requires_grad=False, so nothing in phi is updated.

    pi_out = pi_ab(z_v, z_a, z_b, tau=tau, task=task)
    masks  = pi_out["masks"]

    if task == "ba":
        y_gaze   = batch_seq["y_ba_gaze"].to(device)    # (B, 3, 3)
        y_orient = batch_seq["y_ba_orient"].to(device)
        y_traj   = batch_seq["y_ba_traj"].to(device)
        losses = ba_pi_loss(pi_out["ba_pred"], y_gaze, y_orient, y_traj,
                            masks, lambdas, gamma=gamma_miscls, paper_gate=paper_gate)
    else:  # asl
        y      = batch_seq["y_asl"].to(device)
        losses = pi_loss(pi_out["task_logits"], y, masks, lambdas,
                         gamma=gamma_miscls, paper_gate=paper_gate)

    total = losses["loss"]
    if keep_ratio is not None:
        l_chan = channel_efficiency_loss(keep_ratio, lam_channel)
        total  = total + l_chan

    total.backward()
    if use_adafuse:
        # The channel policies are reached from inside FasterNetBlock.forward, not
        # through their own module's forward, so DDP's hook never fires for them.
        allreduce_grads(adafuse_ctrl)
    optimizer.step()

    stats = {k: v.item() for k, v in losses.items()}
    if keep_ratio is not None:
        stats["loss"]       = total.item()
        stats["chan_eff"]   = l_chan.item()
        stats["keep_ratio"] = keep_ratio.item()
    return stats
