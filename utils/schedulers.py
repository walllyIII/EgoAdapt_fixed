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
