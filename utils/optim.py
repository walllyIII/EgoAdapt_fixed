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
    backbone_lr_mult: float = 1.0,
    backbone_key: str = "vision_enc",
) -> torch.optim.AdamW:
    """AdamW with decay/no-decay split, and an optional lower LR for the backbone.

    ``backbone_lr_mult`` < 1 is the standard recipe when the vision backbone is
    ImageNet-pretrained but every head around it is random: the heads' large early
    gradients otherwise flow straight into the backbone and erase the pretrained
    features before they can be used (discriminative fine-tuning — Yosinski et al.
    NeurIPS 2014; Howard & Ruder, ACL 2018). Leave at 1.0 when training from scratch,
    where there is nothing to preserve.

    Parameters are matched by ``backbone_key`` appearing in their qualified name,
    which covers both ``phi.vision_enc.*`` and the ModuleList-wrapped
    ``0.vision_enc.*`` form the stage runners build.
    """
    groups = {  # (is_backbone, is_no_decay) → param list
        (False, False): [], (False, True): [], (True, False): [], (True, True): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = ("bias" in name or "norm" in name or "bn" in name)
        backbone = backbone_lr_mult != 1.0 and backbone_key in name
        groups[(backbone, no_decay)].append(param)

    param_groups = []
    for (backbone, no_decay), params in groups.items():
        if not params:
            continue
        param_groups.append({
            "params":       params,
            "weight_decay": 0.0 if no_decay else weight_decay,
            "lr":           lr * (backbone_lr_mult if backbone else 1.0),
        })

    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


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
