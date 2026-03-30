"""
train/stage2_policy_avloc_ba.py
Stage-2: Train policy network pi for ASL / BA.
"""

import torch
from typing import Dict, List

from egoadapt.models.fusion import CrossModalStudentPhi
from egoadapt.models.policy_pi_avloc_ba import PolicyNetASL_BA
from egoadapt.losses.distillation import pi_loss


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
) -> Dict[str, float]:
    """
    Stage-2 ASL/BA policy training step.

    batch_seq keys same as stage2_policy_ar, plus:
        "y_asl" / "y_ba" : (B,)  task-specific labels
    """
    pi_ab.train()
    phi.eval()

    B, T = batch_seq["I_seq"].shape[:2]
    label_key = "y_asl" if task == "asl" else "y_ba"

    # Collect phi features
    z_seq = []
    with torch.no_grad():
        for t in range(T):
            I_t = batch_seq["I_seq"][:, t].to(device)
            A_t = batch_seq["A_seq"][:, t].to(device)
            B_t = batch_seq["B_seq"][:, t].to(device)
            out  = phi(I_t, A_t, B_t)
            z_seq.append(out["z_phi"])

    z_seq_tensor = torch.stack(z_seq, dim=1)   # (B, T, d)

    optimizer.zero_grad()
    pi_out      = pi_ab(z_seq_tensor, tau=tau, task=task)
    masks       = pi_out["masks"]
    task_logits = pi_out["task_logits"]

    y      = batch_seq[label_key].to(device)
    losses = pi_loss(task_logits, y, masks, lambdas, gamma=gamma_miscls)

    losses["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in losses.items()}
