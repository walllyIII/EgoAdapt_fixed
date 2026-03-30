"""
train/stage2_policy_ar.py
Stage-2: Train policy network pi for Action Recognition.
Fixed: phi run in eval/no_grad mode (frozen); tau properly passed to pi.forward().
"""

import torch
from typing import Dict, List

from egoadapt.models.fusion import CrossModalStudentPhi
from egoadapt.models.policy_pi_ar import PolicyNetAR
from egoadapt.losses.distillation import pi_loss


def train_step_policy_ar(
    phi: CrossModalStudentPhi,
    pi_ar: PolicyNetAR,
    batch_seq: Dict[str, torch.Tensor],
    lambdas: List[float],
    gamma_miscls: float = 1.0,
    tau: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Stage-2 AR policy training step.

    Expected batch_seq keys:
        "I_seq" : (B, T, 3, H, W)
        "A_seq" : (B, T, C_a, T_a)
        "B_seq" : (B, T, T_b, D_b)
        "y"     : (B,)  labels (for last step)

    Returns dict of scalar losses.
    """
    pi_ar.train()
    phi.eval()

    B, T = batch_seq["I_seq"].shape[:2]

    # ── Collect phi features over time (phi frozen) ──
    z_seq = []
    with torch.no_grad():
        for t in range(T):
            I_t = batch_seq["I_seq"][:, t].to(device)
            A_t = batch_seq["A_seq"][:, t].to(device)
            B_t = batch_seq["B_seq"][:, t].to(device)
            out  = phi(I_t, A_t, B_t)
            z_seq.append(out["z_phi"])            # (B, d)

    z_seq_tensor = torch.stack(z_seq, dim=1)      # (B, T, d)

    # ── Policy forward ──
    optimizer.zero_grad()
    pi_out = pi_ar(z_seq_tensor, tau=tau)
    masks  = pi_out["masks"]                       # (B, T, K)

    # Aggregate logits using masks as soft weights
    # Each step contributes its logit weighted by the mean keep-mask
    agg_logits_list = []
    with torch.no_grad():
        for t in range(T):
            I_t = batch_seq["I_seq"][:, t].to(device)
            A_t = batch_seq["A_seq"][:, t].to(device)
            B_t = batch_seq["B_seq"][:, t].to(device)
            out_t = phi(I_t, A_t, B_t)
            agg_logits_list.append(out_t["logits"])  # (B, C)

    # Weighted aggregation: mean mask weight across modalities per step
    step_weights = masks.mean(dim=-1, keepdim=True)  # (B, T, 1)
    stacked = torch.stack(agg_logits_list, dim=1)     # (B, T, C)
    task_logits = (stacked * step_weights).sum(dim=1) / (step_weights.sum(dim=1) + 1e-6)

    y = batch_seq["y"].to(device)
    losses = pi_loss(task_logits, y, masks, lambdas, gamma=gamma_miscls)

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}
