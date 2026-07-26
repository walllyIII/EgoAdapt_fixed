"""
models/encoders.py
Vision / audio / behavior encoders for EgoAdapt student (phi).

VisionEncoder follows the FasterNet architecture (Chen et al., FasterNet, CVPR 2023):
  - 4 hierarchical stages with embedding / merging layers
  - Each stage uses FasterNetBlock: PConv(3×3) → PWConv(expand) → BN → ReLU → PWConv(contract) + shortcut
  - PConv (Partial Convolution) applies depthwise conv to 1/4 of channels; rest bypasses
  - Optional TSM (Lin et al., ICCV 2019) inside each block's residual branch, which
    makes the per-frame features temporally aware at zero parameter / zero FLOP cost.
    See models/temporal_shift.py for why the AR path needs it.
AudioEncoder and BehaviorEncoder are lightweight 1-D encoders unchanged from baseline.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal_shift import TemporalShift, set_n_segment


# ─────────────────────────────────────────────
# FasterNet building blocks
# ─────────────────────────────────────────────

class PartialConv2d(nn.Module):
    """
    PConv: depthwise 3×3 conv applied to the first (channels // n_div) channels;
    remaining channels pass through unchanged (zero-copy slice).
    """

    def __init__(self, channels: int, kernel_size: int = 3, stride: int = 1,
                 padding: int = 1, n_div: int = 4):
        super().__init__()
        self.n_partial = channels // n_div
        self.conv = nn.Conv2d(
            self.n_partial, self.n_partial,
            kernel_size, stride, padding,
            groups=self.n_partial, bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[:, :self.n_partial], x[:, self.n_partial:]
        return torch.cat([self.conv(x1), x2], dim=1)


class FasterNetBlock(nn.Module):
    """
    FasterNet block:  [TSM] → PConv(3×3) → PWConv(1×1, expand) → BN → ReLU
                      → PWConv(1×1, contract) + shortcut connection.

    When ``tsm=True`` a TemporalShift is placed at the head of the RESIDUAL branch
    (TSM paper §4.1 "residual shift"): the identity path still carries the intact
    per-frame spatial features, while the residual branch mixes a 1/fold_div slice of
    channels with the neighbouring frames. Adds no parameters and no MACs.
    """

    def __init__(self, channels: int, expand: int = 4,
                 tsm: bool = False, tsm_fold_div: int = 8):
        super().__init__()
        expanded = channels * expand
        self.channels = channels
        self.expanded = expanded
        self.shift  = TemporalShift(fold_div=tsm_fold_div) if tsm else nn.Identity()
        self.pconv  = PartialConv2d(channels, kernel_size=3, padding=1)
        self.pw_exp = nn.Conv2d(channels, expanded, 1, bias=False)
        self.bn     = nn.BatchNorm2d(expanded)
        self.pw_prj = nn.Conv2d(expanded, channels, 1, bias=False)
        # Optional AdaFuse hook (models/adafuse.py). Stored as a one-element LIST so
        # nn.Module.__setattr__ does not register the controller as a submodule — its
        # parameters must stay outside phi's state_dict and outside phi's DDP wrap.
        # None here means "no controller attached", which is the shipped default and
        # leaves this block byte-identical to the pre-AdaFuse implementation.
        self._adafuse_ctrl = None
        self._adafuse_id   = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mid = F.relu(self.bn(self.pw_exp(self.pconv(self.shift(x)))), inplace=True)
        ctrl = self._adafuse_ctrl[0] if self._adafuse_ctrl else None
        if ctrl is not None and ctrl.enabled and ctrl.point == "expanded":
            mid = ctrl.fuse(self._adafuse_id, x, mid)
        h = self.pw_prj(mid)
        if ctrl is not None and ctrl.enabled and ctrl.point == "residual":
            h = ctrl.fuse(self._adafuse_id, x, h)
        return x + h


# ─────────────────────────────────────────────
# Vision Encoder  (FasterNet hierarchy)
# ─────────────────────────────────────────────

class VisionEncoder(nn.Module):
    """
    FasterNet-inspired 4-stage hierarchical encoder.
    Input : (B, C, H, W)  – default C=3, H=W=224
    Output: (B, d)

    Stage layout (for 224×224 input):
      Embed  : Conv2d(4×4, s=4) → 56×56, C=32
      Stage1 : merge(2×2, s=2) → 28×28, C=64  ; 2 FasterNet blocks
      Stage2 : merge(2×2, s=2) → 14×14, C=128 ; 2 FasterNet blocks
      Stage3 : merge(2×2, s=2) → 7×7,   C=256 ; 1 FasterNet block
      Pool + project → d

    ``tsm=True`` inserts a zero-cost TemporalShift into every FasterNetBlock. The
    encoder is then no longer a pure per-frame function: ``forward`` must be given
    ``n_segment=T`` and a batch laid out as (B*T, C, H, W), time-major within each
    clip. ``n_segment=None`` (the default) disables the shift, so the SAME module
    still works for the genuinely single-frame ASL / BA paths.
    """

    def __init__(self, in_channels: int = 3, d: int = 256,
                 tsm: bool = False, tsm_fold_div: int = 8):
        super().__init__()
        self.tsm = tsm
        # AdaFuse controller link — see FasterNetBlock for why this is a list.
        self._adafuse_ctrl = None
        blk = lambda c: FasterNetBlock(c, tsm=tsm, tsm_fold_div=tsm_fold_div)  # noqa: E731
        self.embed = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            blk(32),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            blk(64),
            blk(64),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(128),
            blk(128),
            blk(128),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(256),
            blk(256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(256, d)

    def forward(self, x: torch.Tensor, n_segment: Optional[int] = None) -> torch.Tensor:
        if self.tsm:
            set_n_segment(self, n_segment)
        # AdaFuse folds the time axis the same way TSM does, so it needs the same T.
        # Pushed here (rather than left to the caller) so every existing call site —
        # training steps, evaluate.py, efficiency measurement — stays correct without
        # each one having to remember a second setter.
        if self._adafuse_ctrl:
            self._adafuse_ctrl[0].begin_forward(n_segment)
        x = self.embed(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.proj(self.pool(x).flatten(1))   # (B, d)


# ─────────────────────────────────────────────
# Vision Feature Encoder  (pre-extracted OmniVore/VideoMAE features)
# ─────────────────────────────────────────────

class VisionFeatEncoder(nn.Module):
    """
    Encodes a PRE-EXTRACTED visual feature vector (e.g. TIM's OmniVore/VideoMAE
    clip feature, D_feat=2048) into the student's d-dim modality token.

    This is the visual counterpart of the audio student already reading pooled
    AuditorySlowFast features: instead of re-encoding raw pixels with a tiny CNN
    (which cannot match a 70%-level visual teacher), the student consumes the same
    strong feature the teacher does, so cross-modal distillation can actually
    transfer the teacher's visual knowledge. A light MLP is sufficient because the
    input is already a high-level representation.

    Input : (B, 1, D_feat) or (B, D_feat)
    Output: (B, d)
    """

    def __init__(self, feat_dim: int = 2048, d: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 2 * d),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:          # (B, 1, D_feat) → (B, D_feat)
            x = x.squeeze(1)
        return self.net(x)        # (B, d)


# ─────────────────────────────────────────────
# Audio Encoder  (1-D conv on log-mel or raw)
# ─────────────────────────────────────────────

class AudioEncoder(nn.Module):
    """
    Encodes an audio waveform / spectrogram strip.
    Input : (B, C, T)  – C=1 for mono log-mel, T=time frames
    Output: (B, d)
    """

    def __init__(self, in_channels: int = 1, d: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, 7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(8),
        )
        self.proj = nn.Linear(128 * 8, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)        # (B, 128, 8)
        feat = feat.flatten(1)   # (B, 1024)
        return self.proj(feat)   # (B, d)


# ─────────────────────────────────────────────
# Audio Feature Encoder  (pre-extracted AuditorySlowFast features)
# ─────────────────────────────────────────────

class AudioFeatEncoder(nn.Module):
    """
    Encodes a PRE-EXTRACTED audio embedding (AuditorySlowFast, D_feat=2304) into the
    student's d-dim modality token. Audio counterpart of ``VisionFeatEncoder``.

    Why this is not AudioEncoder. ``AudioEncoder`` is a stack of Conv1d layers, which
    is the right inductive bias for a genuinely temporal signal (EasyCom / AEA feed it
    a length-128 waveform strip). But on EPIC the AR student is handed a *pooled*
    AuditorySlowFast embedding: a (1, 2304) vector whose axis indexes FEATURE
    CHANNELS, not time. Convolving along it imposes a locality prior that does not
    exist — dimension 100 and 101 of a pooled embedding are unrelated — and the
    following AdaptiveAvgPool1d(8) then averages arbitrary channel groups together.
    An MLP is the correct (and standard) encoder for a pooled embedding, exactly as
    VisionFeatEncoder already does on the visual side.

    This matters most in "paper" mode: there the visual branch is a from-scratch
    FasterNet on raw pixels, so audio carries a disproportionate share of the AR
    signal and must not be crippled by the wrong encoder.

    A LayerNorm on the input keeps the widely-varying feature scales of a frozen
    backbone's activations from dominating the first linear layer.

    Input : (B, 1, D_feat) or (B, D_feat)
    Output: (B, d)
    """

    def __init__(self, feat_dim: int = 2304, d: int = 256, dropout: float = 0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.norm = nn.LayerNorm(feat_dim)
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 2 * d),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:          # (B, 1, D_feat) → (B, D_feat)
            x = x.reshape(x.shape[0], -1)
        return self.net(self.norm(x))   # (B, d)


# ─────────────────────────────────────────────
# Behavior / Gaze Encoder  (MLP on direction vectors)
# ─────────────────────────────────────────────

class BehaviorEncoder(nn.Module):
    """
    Encodes head-pose / gaze unit-vectors (EasyCom / AEA style).
    Input : (B, T, in_dim)  – T timesteps, each a unit-vector or pose descriptor
    Output: (B, d)
    """

    def __init__(self, in_dim: int = 3, T: int = 16, d: int = 256):
        super().__init__()
        self.temporal_proj = nn.Linear(in_dim, d)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.Linear(d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim)
        h = self.temporal_proj(x)           # (B, T, d)
        h = h.permute(0, 2, 1)             # (B, d, T)
        h = self.pool(h).squeeze(-1)        # (B, d)
        return self.mlp(h)                  # (B, d)
