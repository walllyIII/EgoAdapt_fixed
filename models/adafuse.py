"""
models/adafuse.py
Channel-wise adaptive temporal fusion for the shared visual student, after

    AdaFuse: Adaptive Temporal Fusion Network for Efficient Action Recognition
    Meng, Lin, Panda, Sattigeri, Karlinsky, Oliva, Saenko, Feris — ICLR 2021
    https://arxiv.org/abs/2102.05775

WHAT THIS IS FOR (and what it is NOT)
─────────────────────────────────────
``VisionEncoder`` is a *per-frame* CNN: the T frames of an ASL/BA clip are encoded
independently, so the only temporal modelling on the ASL/BA path lives downstream in
``PolicyNetASL_BA``'s LSTM. AdaFuse gives the encoder itself a temporal mechanism: for
every output channel of every block it decides, per frame, whether that channel carries
new information (**keep** — run the convolution) or is redundant with the previous frame
(**reuse** — take the previous frame's value). The accuracy gain AdaFuse reports on
Something-Something (41.9 vs TSN's 18.7 with ResNet50) comes mostly from this fusion,
not from the compute it saves.

Two deliberate deviations from the paper, both documented here because they change what
the numbers mean:

1. **c-only (keep / reuse), no ``skip``.** The paper's third branch zeroes a channel.
   It exists purely to save more FLOPs and is destructive by construction, so it is
   dropped here. Consequence: ``keep`` weakly dominates ``reuse`` under a pure task
   loss, and the policy would collapse to "always keep" with no counter-pressure —
   hence ``channel_efficiency_loss`` in losses/distillation.py is **required**, not
   optional (λ ramped from 0; see AdaFuseController.reuse_incentive).

2. **Fusion point = the residual branch output (width C), not the paper's 4C mid-block
   tensor.** The paper inserts between a ResNet block's first and second convolution.
   ``FasterNetBlock`` is ``PConv → pw_exp(C→4C) → BN → ReLU → pw_prj(4C→C) → +x``, so
   the structurally matching place is ``pw_prj``'s output — the residual *update* this
   frame contributes. Reasons: the cache is C-wide instead of 4C (4× less memory —
   the 4C tensor at the embed stage is 128×56×56 per frame per sample), the semantics
   read directly as "this channel has no new information this frame", and the
   theoretical MAC saving is the same either way (``pw_exp`` and ``pw_prj`` each carry
   ~50% of a block's MACs). ``point="expanded"`` reproduces the paper's position for
   ablation.

COMPUTE ACCOUNTING
──────────────────
The forward below is **dense**: ``pw_prj`` is evaluated for every channel and the reused
ones are then overwritten. A sparse kernel would skip them, and the saving is reported
analytically by ``utils/efficiency.py`` from the measured keep-ratio. This is the same
convention AdaFuse itself uses (the paper notes sparse kernels are inefficient on
current hardware and leaves the CUDA work to future work) and the same convention this
repo already applies to modality gating, where ``utilisation`` scales ``mac_v`` while
the dense forward still runs.

CAUSALITY
─────────
``h_fused[t] = w_keep[t]·h[t] + w_reuse[t]·h_fused[t-1]`` is a genuine causal recursion:
the reused value is one the previous timestep already produced, which is exactly why
reuse costs nothing. ``h`` and the policy logits are computed for all B·T frames in one
parallel pass; only the elementwise blend is scanned over T, so the loop is cheap.
Frame 0 is forced to keep (no history), matching the paper's treatment of the first
frame.

DDP
───
The per-block policies live in this **separate top-level module**, not inside φ, for the
same reason ``TemporalKeyframeHead`` does: in Stage 2 φ is frozen and deliberately not
DDP-wrapped, so a policy buried inside φ would force ``find_unused_parameters=True`` on
a module whose parameters are almost all frozen. Keeping them here means every parameter
of the wrapped module receives a gradient and DDP stays on its fast path.

The link from a block back to this controller is stored as a one-element **list**
(``block._adafuse_ctrl = [ctrl]``). Assigning an ``nn.Module`` to a plain attribute would
register it as a submodule of φ, which would drag these parameters into φ's state_dict
and undo the isolation above. The list hides it from ``nn.Module.__setattr__``.
"""

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelPolicy(nn.Module):
    """Per-block channel policy: 2 FC + ReLU on pooled current/history features.

    Mirrors AdaFuse's policy module ("two fully-connected layers and a ReLU function"
    fed by global-average-pooled features of the current and history frames), with a
    2-way head (keep / reuse) instead of the paper's 3-way (keep / reuse / skip).
    """

    def __init__(self, channels: int, hidden_div: int = 8, min_hidden: int = 8):
        super().__init__()
        hidden = max(channels // hidden_div, min_hidden)
        self.fc1 = nn.Linear(2 * channels, hidden)
        self.fc2 = nn.Linear(hidden, 2 * channels)
        self.channels = channels
        # Bias the head towards KEEP at init so the encoder starts out equivalent to the
        # plain per-frame path and the policy has to *earn* every reuse. Without this the
        # first epochs reuse ~50% of channels at random and the frozen-φ features the
        # Stage-2 policy sees are garbage.
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            bias = self.fc2.bias.view(channels, 2)
            bias[:, 0].fill_(2.0)   # keep
            bias[:, 1].fill_(-2.0)  # reuse

    def forward(self, x_gap: torch.Tensor, h_gap: torch.Tensor) -> torch.Tensor:
        """(N, C) current + (N, C) history pooled features → (N, C, 2) logits."""
        z = torch.cat([x_gap, h_gap], dim=-1)          # (N, 2C)
        z = self.fc2(F.relu(self.fc1(z), inplace=True))  # (N, 2C)
        return z.view(-1, self.channels, 2)


class AdaFuseController(nn.Module):
    """Owns one ChannelPolicy per gated block and performs the keep/reuse fusion.

    Usage::

        ctrl = AdaFuseController.attach(phi.vision_enc, blocks="all")
        ctrl.set_state(n_segment=T, tau=0.67, hard=True, enabled=True)
        out = phi(I_flat, A_flat, B_flat, n_segment=T)     # blocks call ctrl.fuse()
        keep = ctrl.keep_ratio()                          # differentiable scalar

    ``enabled=False`` (the default) makes ``fuse`` a no-op, so the exact same φ runs the
    unmodified per-frame path — this is what backs ``model.ab_temporal: none|tsm``.
    """

    def __init__(self, channels: List[int], hidden_div: int = 8,
                 point: str = "residual"):
        super().__init__()
        if point not in ("residual", "expanded"):
            raise ValueError(f"adafuse_point must be 'residual' or 'expanded', got {point!r}")
        self.point    = point
        self.policies = nn.ModuleList([ChannelPolicy(c, hidden_div) for c in channels])
        self.channels = list(channels)

        # Per-forward state (set by set_state(); not parameters, not persisted).
        self.enabled    = False
        self.n_segment: Optional[int] = None
        self.tau        = 0.67          # AdaFuse §4 "Implementation details"
        self.hard       = False
        self._keep_sums: List[torch.Tensor] = []

    # ── construction ────────────────────────────────────────────────────────────
    @classmethod
    def attach(cls, vision_enc: nn.Module, blocks: str = "all",
               hidden_div: int = 8, point: str = "residual") -> "AdaFuseController":
        """Build a controller sized to ``vision_enc``'s blocks and wire it in.

        ``blocks="last3"`` gates only the final three blocks, reproducing AdaFuse's
        "+Last" variant (the paper gates all 16 ResNet blocks, or only the last 3 for
        the TSM+Last configuration).
        """
        from .encoders import FasterNetBlock   # local import avoids a cycle

        found = [m for m in vision_enc.modules() if isinstance(m, FasterNetBlock)]
        if not found:
            raise NotImplementedError(
                "AdaFuse is implemented for this repo's FasterNetBlock-based "
                "VisionEncoder only. models/fasternet_backbone.py builds the OFFICIAL "
                "FasterNet, whose block layout differs — set model.vision_backbone="
                "'custom' (the default) or leave model.ab_temporal at 'none'/'tsm'."
            )
        if blocks == "last3":
            gated = found[-3:]
        elif blocks == "all":
            gated = found
        else:
            raise ValueError(f"adafuse_blocks must be 'all' or 'last3', got {blocks!r}")

        widths = [b.channels if point == "residual" else b.expanded for b in gated]
        ctrl   = cls(widths, hidden_div=hidden_div, point=point)

        for i, blk in enumerate(gated):
            # One-element list: keeps nn.Module.__setattr__ from registering the
            # controller as a submodule of φ. See the module docstring.
            blk._adafuse_ctrl = [ctrl]
            blk._adafuse_id   = i
        vision_enc._adafuse_ctrl = [ctrl]
        ctrl._gated_blocks = gated          # plain list attr; not a submodule registry
        return ctrl

    @staticmethod
    def detach_from(vision_enc: nn.Module) -> None:
        """Remove every controller link (used by the consistency test)."""
        from .encoders import FasterNetBlock
        for m in vision_enc.modules():
            if isinstance(m, FasterNetBlock):
                m._adafuse_ctrl = None
                m._adafuse_id   = None
        vision_enc._adafuse_ctrl = None

    # ── per-forward state ───────────────────────────────────────────────────────
    def set_state(self, tau: Optional[float] = None, hard: Optional[bool] = None,
                  enabled: Optional[bool] = None) -> None:
        """Configuration, set by the training/eval step. Does not touch the counters."""
        if tau is not None:
            self.tau = float(tau)
        if hard is not None:
            self.hard = bool(hard)
        if enabled is not None:
            self.enabled = bool(enabled)

    def begin_forward(self, n_segment: Optional[int]) -> None:
        """Called by VisionEncoder.forward. ``n_segment`` is assigned unconditionally —
        a stale T from an earlier multi-frame call would silently mis-fold a later
        single-frame batch, which corrupts features without raising."""
        self.n_segment = int(n_segment) if n_segment is not None else None
        self._keep_sums = []

    # ── fusion ──────────────────────────────────────────────────────────────────
    def fuse(self, block_id: int, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Blend this frame's residual ``h`` with the previous frame's fused residual.

        Args:
            block_id: index into ``self.policies``.
            x:        (N, C_in, H, W) block input — the policy's "current frame" view.
            h:        (N, C, H, W)    residual-branch output for every frame.

        Returns ``h`` unchanged when the controller is disabled or the batch does not
        carry a usable time axis (single-frame paths, or a batch size that ``n_segment``
        does not divide) — the same no-op contract ``temporal_shift`` uses.
        """
        T = self.n_segment
        if not self.enabled or T is None or T <= 1:
            return h
        N, C, H, W = h.shape
        if N % T != 0:
            return h

        n_clip = N // T
        h_seq  = h.view(n_clip, T, C, H, W)

        # Policy inputs: GAP of this frame's block input, and GAP of the PREVIOUS
        # frame's (pre-fusion) residual. Both are available without recursion, so the
        # T·(policy) evaluations run as one batched pass.
        x_gap = x.mean(dim=(2, 3))                                   # (N, C_in)
        h_gap = h_seq.mean(dim=(3, 4))                               # (n_clip, T, C)
        h_gap_prev = torch.cat([h_gap[:, :1], h_gap[:, :-1]], dim=1)  # shift by one frame
        if x_gap.shape[-1] != C:
            # PConv/pw_exp change the width at the "expanded" fusion point; project by
            # pooling groups so the policy still sees a C-wide summary of the input.
            x_gap = F.adaptive_avg_pool1d(x_gap.unsqueeze(1), C).squeeze(1)

        logits = self.policies[block_id](x_gap, h_gap_prev.reshape(N, C))   # (N, C, 2)
        w      = F.gumbel_softmax(logits, tau=self.tau, hard=self.hard, dim=-1)
        w      = w.view(n_clip, T, C, 2)
        w_keep, w_reuse = w[..., 0], w[..., 1]

        # Frame 0 has no history → force keep. Done by overwriting the weights rather
        # than by branching, so the graph stays static.
        w_keep  = torch.cat([torch.ones_like(w_keep[:, :1]),  w_keep[:, 1:]],  dim=1)
        w_reuse = torch.cat([torch.zeros_like(w_reuse[:, :1]), w_reuse[:, 1:]], dim=1)

        self._keep_sums.append(w_keep.mean())

        # Causal scan. Only an elementwise blend, so T iterations are cheap; the
        # convolutions that produced h were already computed in one parallel pass.
        outs = [h_seq[:, 0]]
        for t in range(1, T):
            kt = w_keep[:, t].unsqueeze(-1).unsqueeze(-1)     # (n_clip, C, 1, 1)
            rt = w_reuse[:, t].unsqueeze(-1).unsqueeze(-1)
            outs.append(kt * h_seq[:, t] + rt * outs[-1])
        return torch.stack(outs, dim=1).view(N, C, H, W)

    # ── statistics / loss hooks ─────────────────────────────────────────────────
    def keep_ratio(self) -> torch.Tensor:
        """Mean fraction of channels computed in the last forward (differentiable).

        1.0 = every channel recomputed every frame (== the plain per-frame encoder).
        Returns a 0-d tensor; ``utils/efficiency.py`` consumes ``.item()`` of it as
        ``channel_util`` and ``losses.channel_efficiency_loss`` consumes it directly.
        """
        if not self._keep_sums:
            return torch.ones((), device=next(self.parameters()).device)
        return torch.stack(self._keep_sums).mean()

    def extra_repr(self) -> str:
        return (f"point={self.point}, blocks={len(self.policies)}, "
                f"channels={self.channels}")


# ─────────────────────────────────────────────────────────────────────────────
# Config plumbing — shared by train_all.py and evaluate.py so the two cannot
# disagree about what a given config means.
# ─────────────────────────────────────────────────────────────────────────────
def build_adafuse(cfg, phi):
    """Read ``model.ab_temporal`` & friends → ``(mode, controller_or_None)``.

    ``model.ab_temporal`` is the ASL/BA visual-path rung:
      ``"none"``     plain per-frame encoder (default; pre-AdaFuse behaviour)
      ``"tsm"``      zero-parameter Temporal Shift Module (Lin et al., ICCV 2019)
      ``"adafuse"``  TSM + the channel-wise keep/reuse policy in this module

    ``"tsm"``/``"adafuse"`` require ``model.tsm: true`` — that flag is what puts the
    ``TemporalShift`` modules inside the blocks in the first place. The mismatch raises
    instead of degrading quietly: silently running rung 2 as rung 1 would produce a
    plausible-looking number for the wrong configuration.
    """
    mode = str(getattr(cfg.model, "ab_temporal", "none")).lower()
    if mode not in ("none", "tsm", "adafuse"):
        raise ValueError(
            f"model.ab_temporal must be 'none', 'tsm' or 'adafuse', got {mode!r}")

    if mode in ("tsm", "adafuse") and not bool(getattr(cfg.model, "tsm", False)):
        raise ValueError(
            f"model.ab_temporal='{mode}' needs model.tsm: true — without it the "
            "FasterNet blocks contain no TemporalShift and the ASL/BA path would "
            "silently run as 'none'. configs/paper.yaml already sets tsm: true."
        )
    if mode != "adafuse":
        return mode, None

    ctrl = AdaFuseController.attach(
        phi.vision_enc,
        blocks=str(getattr(cfg.model, "adafuse_blocks", "all")),
        hidden_div=int(getattr(cfg.model, "adafuse_hidden_div", 8)),
        point=str(getattr(cfg.model, "adafuse_point", "residual")),
    )
    return mode, ctrl


def adafuse_lambda(step: int, total_steps: int, lam_max: float,
                   warmup_frac: float = 0.3) -> float:
    """Linear ramp for the reuse incentive, 0 → ``lam_max`` over the first
    ``warmup_frac`` of training, constant afterwards.

    AdaFuse's lambda=0.1 was tuned on a converged Something-Something model. Applying
    full efficiency pressure from step 0 — while the task loss is still far from
    convergence — lets the cheap solution win before the policy has any signal about
    which channels are actually redundant.
    """
    if lam_max <= 0:
        return 0.0
    warm = max(int(total_steps * warmup_frac), 1)
    return lam_max * min(float(step) / warm, 1.0)
