"""
models/temporal_shift.py
Temporal Shift Module (TSM) — Lin, Gan & Han, "TSM: Temporal Shift Module for
Efficient Video Understanding", ICCV 2019.

Why this is here
────────────────
The paper-literal AR path classifies each frame INDEPENDENTLY with phi's per-frame
head and then mask-pools the T per-frame logits (paper §3.2):

    verb = argmax_c  Σ_t m_t · f(I_t, A_t)_c / Σ_t m_t

That function is *permutation-invariant* in t — shuffling the frames leaves the
output bit-identical. EPIC-KITCHENS verbs contain many reversal pairs whose frame
SETS are near-identical and differ only in ORDER (open/close, put/take,
insert/remove, turn-on/turn-off). No permutation-invariant function of the frames
can separate them from vision, regardless of backbone capacity or pretraining.

TSM fixes exactly this without changing the paper's architecture: it shifts a small
fraction of feature channels forward and backward along the time axis inside the 2D
backbone's residual blocks, so each frame's features already contain a window of its
neighbours' information. The per-frame classifier + temporal average consensus
structure is preserved verbatim — TSM's own design IS "2D CNN per frame + average
consensus", which is what this repo already does.

Cost: ZERO parameters and (in the 'residual' placement used here) no extra
multiply-accumulates — only a memory movement. The paper's GMACs / Params / Energy
columns are therefore unaffected, which matters because efficiency is the whole
point of EgoAdapt.

Design choices follow the TSM paper:
  * ``fold_div=8`` — shift 1/8 of channels forward, 1/8 backward, keep 3/4 in place
    (TSM §4.2: shifting too many channels destroys spatial modelling).
  * residual placement — the shift is applied inside the residual branch, not to the
    block's identity path (TSM §4.1: residual shift > in-place shift, because the
    identity path keeps the un-shifted spatial features intact).
  * zero padding at the sequence boundaries (TSM's uni/bi-directional offline shift).
"""

from typing import Optional

import torch
import torch.nn as nn


def temporal_shift(
    x: torch.Tensor,
    n_segment: Optional[int],
    fold_div: int = 8,
) -> torch.Tensor:
    """Shift channels along the time axis of a folded (B*T, C, H, W) batch.

    Args:
        x:          (B*T, C, H, W) — frames of B clips flattened into the batch dim,
                    time-major within each clip (the layout produced by
                    ``I_seq.reshape(B*T, ...)``).
        n_segment:  T. ``None``/``1`` (or a T that does not divide the batch) makes
                    this a no-op, so single-frame paths (ASL / BA / Stage-1 single
                    frame) run completely unchanged.
        fold_div:   1/fold_div of the channels shift forward and another 1/fold_div
                    backward.

    Returns:
        Tensor of the same shape as ``x``.
    """
    if n_segment is None or n_segment <= 1:
        return x
    nt, c, h, w = x.shape
    if nt % n_segment != 0:
        return x
    fold = c // fold_div
    if fold < 1:
        return x

    n_batch = nt // n_segment
    x = x.view(n_batch, n_segment, c, h, w)
    pad = x.new_zeros(n_batch, 1, fold, h, w)

    # [0:fold]        ← next frame   (look-ahead; last frame zero-padded)
    # [fold:2*fold]   ← previous frame (look-behind; first frame zero-padded)
    # [2*fold:]       ← unchanged
    shift_fwd = torch.cat((x[:, 1:, :fold], pad), dim=1)
    shift_bwd = torch.cat((pad, x[:, :-1, fold:2 * fold]), dim=1)
    unchanged = x[:, :, 2 * fold:]

    out = torch.cat((shift_fwd, shift_bwd, unchanged), dim=2)
    return out.view(nt, c, h, w)


class TemporalShift(nn.Module):
    """Stateless TSM op whose ``n_segment`` is set by the owning encoder each forward.

    ``n_segment`` is a plain Python int (not a buffer/parameter), so it neither
    participates in DDP gradient sync nor lands in checkpoints — a module built with
    TSM stays state-dict-compatible with one built without it.
    """

    def __init__(self, fold_div: int = 8):
        super().__init__()
        self.fold_div  = fold_div
        self.n_segment = 1        # overwritten per-forward via set_n_segment()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return temporal_shift(x, self.n_segment, self.fold_div)

    def extra_repr(self) -> str:
        return f"fold_div={self.fold_div}"


def set_n_segment(module: nn.Module, n_segment: Optional[int]) -> None:
    """Set ``n_segment`` on every TemporalShift inside ``module`` (recursively)."""
    n = int(n_segment) if n_segment else 1
    for m in module.modules():
        if isinstance(m, TemporalShift):
            m.n_segment = n
