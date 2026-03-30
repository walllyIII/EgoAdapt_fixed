"""
utils/optim.py
Optimizer helpers.
"""

import torch
import torch.nn as nn
from typing import Optional


def build_adamw(
    model: nn.Module,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    betas=(0.9, 0.999),
) -> torch.optim.AdamW:
    # Separate weight-decay and no-decay params
    decay_params    = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "bn" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=betas,
    )


def build_joint_optimizer(
    phi: nn.Module,
    pi: nn.Module,
    lr_phi: float = 1e-4,
    lr_pi: float = 2e-4,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Single optimizer covering both phi and pi with different LRs."""
    return torch.optim.AdamW(
        [
            {"params": phi.parameters(), "lr": lr_phi, "weight_decay": weight_decay},
            {"params": pi.parameters(),  "lr": lr_pi,  "weight_decay": weight_decay},
        ]
    )
