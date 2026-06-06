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
from losses.distillation import cfd_loss, pi_loss, ba_pi_loss, CFDLossWeights


def train_step_joint(
    model_phi: CrossModalStudentPhi,
    model_pi,                                    # PolicyNetAR or PolicyNetASL_BA
    batch_seq: Dict[str, torch.Tensor],
    teacher_logits_seq: torch.Tensor,            # (B, T, C)
    cfd_w: CFDLossWeights,
    lambdas: List[float],
    gamma_miscls: float = 1.0,
    tau: float = 0.8,
    eta1: float = 1.0,
    eta2: float = 1.0,
    optimizer: torch.optim.Optimizer = None,
    device: str = "cpu",
    task: str = "ar",
) -> Dict[str, float]:
    """
    Joint training step.

    L_joint = eta1 * L_pi  +  eta2 * L_phi
    """
    model_phi.train()
    model_pi.train()

    B, T = batch_seq["I_seq"].shape[:2]
    teacher_logits_seq = teacher_logits_seq.to(device)   # (B, T, C)

    optimizer.zero_grad()

    # ── Forward phi over sequence ──
    z_seq_list  = []
    logits_list = []
    logits_noun_list = []
    z_v_list, z_a_list, z_b_list = [], [], []

    for t in range(T):
        I_t = batch_seq["I_seq"][:, t].to(device)
        A_t = batch_seq["A_seq"][:, t].to(device)
        B_t = batch_seq["B_seq"][:, t].to(device)
        out_t = model_phi(I_t, A_t, B_t)
        z_seq_list.append(out_t["z_phi"])
        logits_list.append(out_t["logits"])
        if "logits_noun" in out_t:
            logits_noun_list.append(out_t["logits_noun"])
        # detach immediately — these are only inputs to pi (not L_phi)
        z_v_list.append(out_t["z_v"].detach())
        z_a_list.append(out_t["z_a"].detach())
        z_b_list.append(out_t["z_b"].detach())

    z_seq_tensor  = torch.stack(z_seq_list,  dim=1)  # (B, T, d)
    logits_tensor = torch.stack(logits_list, dim=1)  # (B, T, C)

    # ── L_phi: average over time steps ──
    # Use mean teacher logits and mean student logits for simplicity
    student_logits_mean = logits_tensor.mean(dim=1)       # (B, C)
    teacher_logits_mean = teacher_logits_seq.mean(dim=1)  # (B, C)
    z_student_mean      = z_seq_tensor.mean(dim=1)        # (B, d)
    # Teacher feature proxy: detach student mean as alignment target
    z_teacher_mean      = z_student_mean.detach()

    _zero = torch.zeros(1, device=device).squeeze()

    # ── L_pi + L_phi per task ──────────────────────────────────────────────
    if task == "ba":
        # AEA has no AR labels → skip phi CFD loss, use only BA regression loss.
        z_v_t = torch.stack(z_v_list, dim=1).detach()
        z_a_t = torch.stack(z_a_list, dim=1).detach()
        z_b_t = torch.stack(z_b_list, dim=1).detach()
        pi_out = model_pi(z_v_t, z_a_t, z_b_t, tau=tau, task="ba")
        masks  = pi_out["masks"]
        y_gaze   = batch_seq.get("y_ba_gaze",  torch.zeros(B, 3, 3)).to(device)
        y_orient = batch_seq.get("y_ba_orient", torch.zeros(B, 3, 3)).to(device)
        y_traj   = batch_seq.get("y_ba_traj",   torch.zeros(B, 3, 3)).to(device)
        losses_pi  = ba_pi_loss(pi_out["ba_pred"], y_gaze, y_orient, y_traj,
                                masks, lambdas, gamma=gamma_miscls)
        losses_phi = {"loss": _zero, "kd": _zero, "ce": _zero}
    else:
        y = batch_seq["y"].to(device)
        losses_phi = cfd_loss(
            student_logits=student_logits_mean,
            teacher_logits=teacher_logits_mean,
            labels=y,
            z_student=z_student_mean,
            z_teacher=z_teacher_mean,
            weights=cfd_w,
        )
        if task == "asl":
            z_v_t = torch.stack(z_v_list, dim=1).detach()
            z_a_t = torch.stack(z_a_list, dim=1).detach()
            z_b_t = torch.stack(z_b_list, dim=1).detach()
            pi_out = model_pi(z_v_t, z_a_t, z_b_t, tau=tau, task="asl")
            masks  = pi_out["masks"]
            y_asl  = batch_seq.get("y_asl", y).to(device)
            losses_pi = pi_loss(pi_out["task_logits"], y_asl, masks, lambdas, gamma=gamma_miscls)
        else:  # ar
            pi_out = model_pi(z_seq_tensor.detach(), tau=tau)
            masks  = pi_out["masks"]
            step_w = masks.mean(dim=-1, keepdim=True)            # (B, T, 1)
            task_logits = (logits_tensor.detach() * step_w).sum(1) / (step_w.sum(1) + 1e-6)
            losses_pi = pi_loss(task_logits, y, masks, lambdas, gamma=gamma_miscls)
            # Add noun CE to phi loss when noun head and labels are available
            if logits_noun_list and "y_noun" in batch_seq:
                logits_noun_mean = torch.stack(logits_noun_list, dim=1).mean(dim=1)
                y_noun = batch_seq["y_noun"].to(device)
                noun_ce = F.cross_entropy(logits_noun_mean, y_noun)
                losses_phi["loss"] = losses_phi["loss"] + noun_ce

    total = eta1 * losses_pi["loss"] + eta2 * losses_phi["loss"]
    total.backward()
    optimizer.step()

    return {
        "loss":          total.item(),
        "loss_pi":       losses_pi["loss"].item(),
        "loss_phi":      losses_phi["loss"].item(),
        "pi_ce":         losses_pi["ce"].item(),
        "pi_efficiency": losses_pi["efficiency"].item(),
        "phi_kd":        losses_phi["kd"].item(),
        "phi_ce":        losses_phi["ce"].item(),
    }
