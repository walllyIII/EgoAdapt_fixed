"""
utils/ema.py
Exponential moving average of model weights (Polyak & Juditsky, 1992).

Keeping a slowly-updated copy of the weights and evaluating THAT instead of the raw
SGD iterate is a standard, essentially free accuracy gain: the raw iterate bounces
around the minimum with the mini-batch noise, while the EMA sits closer to its centre.
It is part of the default recipe in essentially every modern vision training pipeline
(and in FasterNet's own ImageNet recipe).

It matters more here than usual because the paper-mode student is small and trained on
a long-tailed label distribution, so per-batch gradients are noisy.

Usage:
    ema = ModelEma(phi, decay=0.9998)
    ...
    optimizer.step()
    ema.update(phi)          # after EVERY optimizer step
    ...
    with ema.swapped_in(phi):
        evaluate(phi, ...)   # phi temporarily holds the EMA weights
"""

from contextlib import contextmanager
from copy import deepcopy

import torch
import torch.nn as nn


class ModelEma:
    """Maintains an EMA shadow copy of a module's parameters and buffers.

    Args:
        model:  the module to track (pass the UNWRAPPED module under DDP).
        decay:  EMA momentum. 0.9998 over ~100k steps gives an effective averaging
                window of a few thousand steps.
        warmup: ramp the decay in from 0 over the first steps, so the shadow tracks
                the fast early progress instead of lagging at the initialisation
                (the standard `min(decay, (1+step)/(10+step))` ramp).
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998, warmup: bool = True):
        self.decay  = decay
        self.warmup = warmup
        self.steps  = 0
        self.shadow = deepcopy(self._unwrap(model)).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _unwrap(model: nn.Module) -> nn.Module:
        return model.module if hasattr(model, "module") else model

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1.0 + self.steps) / (10.0 + self.steps))
        msd = self._unwrap(model).state_dict()
        for k, v in self.shadow.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.detach(), alpha=1.0 - d)
            else:
                # Integer buffers (BatchNorm num_batches_tracked) cannot be averaged.
                v.copy_(src)

    def state_dict(self):
        return self.shadow.state_dict()

    @contextmanager
    def swapped_in(self, model: nn.Module):
        """Temporarily load the EMA weights into ``model``, then restore.

        Evaluating through the live module (rather than the shadow) keeps every
        downstream call site — DDP unwrapping, device placement, the recognizer
        pairing — exactly as it is.
        """
        target = self._unwrap(model)
        backup = deepcopy(target.state_dict())
        try:
            target.load_state_dict(self.shadow.state_dict())
            yield model
        finally:
            target.load_state_dict(backup)
