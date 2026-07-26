"""
train/stage2_policy_avloc_ba.py
Stage-2: Train policy network pi for ASL / BA.
"""

import torch
from typing import Dict, List

from models.fusion import CrossModalStudentPhi
from models.policy_pi_avloc_ba import PolicyNetASL_BA
from losses.distillation import pi_loss, ba_pi_loss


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
) -> Dict[str, float]:
    """
    Stage-2 ASL/BA policy training step.

    batch_seq keys:
        "I_seq"  : (B, T, 3, H, W)
        "A_seq"  : (B, T, C_a, T_a)
        "B_seq"  : (B, T, T_b, D_b)
        "y_asl"  : (B,)  ASL labels
        "y_ba"   : (B,)  BA labels
    """
    pi_ab.train()
    phi.eval()

    B, T = batch_seq["I_seq"].shape[:2]

    z_v_list, z_a_list, z_b_list = [], [], []
    with torch.no_grad():
        for t in range(T):
            I_t = batch_seq["I_seq"][:, t].to(device)
            A_t = batch_seq["A_seq"][:, t].to(device)
            B_t = batch_seq["B_seq"][:, t].to(device)
            out = phi(I_t, A_t, B_t)
            z_v_list.append(out["z_v"])
            z_a_list.append(out["z_a"])
            z_b_list.append(out["z_b"])

    z_v = torch.stack(z_v_list, dim=1)   # (B, T, d)
    z_a = torch.stack(z_a_list, dim=1)
    z_b = torch.stack(z_b_list, dim=1)

    optimizer.zero_grad()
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

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}
