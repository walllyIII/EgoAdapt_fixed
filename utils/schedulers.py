"""
utils/schedulers.py
Temperature annealing and misc helpers.
Fixed: anneal_tau now clamps to min_tau to prevent division by zero in Gumbel.
"""

import math


def anneal_tau(
    step: int,
    total_steps: int,
    tau_start: float = 1.0,
    tau_end: float = 0.1,
    schedule: str = "cosine",
) -> float:
    """
    Anneal Gumbel-Softmax temperature from tau_start → tau_end.

    Schedules: "linear", "cosine", "exponential"
    FIX: result is clamped to [tau_end, tau_start] to prevent tau ≤ 0.
    """
    if total_steps <= 1:
        return tau_end

    progress = min(step / (total_steps - 1), 1.0)

    if schedule == "linear":
        tau = tau_start + (tau_end - tau_start) * progress
    elif schedule == "cosine":
        tau = tau_end + 0.5 * (tau_start - tau_end) * (1 + math.cos(math.pi * progress))
    elif schedule == "exponential":
        tau = tau_start * (tau_end / tau_start) ** progress
    else:
        raise ValueError(f"Unknown schedule '{schedule}'")

    # FIX: always clamp so tau stays in valid range
    return max(tau_end, min(tau_start, tau))


def cosine_warmup_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_scale: float = 0.01,
) -> float:
    """LR *multiplier* for torch.optim.lr_scheduler.LambdaLR: linear warmup → cosine decay.

    Returns a value in [min_scale, 1.0] to be multiplied with each param group's
    configured lr, so per-group learning rates (e.g. Stage-3's lr_phi vs lr_pi) keep
    their relative scale.

    Both pieces are standard practice rather than tuning choices: linear warmup avoids
    the large early updates that destabilise AdamW on a freshly-initialised network
    (Goyal et al. 2017), and cosine decay is the default schedule for the video
    recognition recipes this pipeline follows (Loshchilov & Hutter, ICLR 2017).
    Previously the LR was constant for the whole run, which leaves the student
    oscillating around a minimum it never settles into.
    """
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(min_scale, (step + 1) / warmup_steps)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_scale + (1.0 - min_scale) * cosine


def warmup_cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> float:
    """
    Linear warmup then cosine decay.
    Returns the learning rate multiplier (multiply with base_lr externally
    or use as lambda in LambdaLR).
    """
    if step < warmup_steps:
        return base_lr * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    cosine   = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine
