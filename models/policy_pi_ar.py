"""
models/policy_pi_ar.py
TeMPLe policy network for Action Recognition (AR).

Architecture (paper Supp. B):
  - Input projection: d_feat → d_model
  - 3 HandshakingBlocks: each block = MHA(8 heads) + RCNN(Conv1d-64 + BiLSTM-128)
    with learnable scalar ρ_i blending MHA and RCNN outputs
  - Final LSTM (256 hidden)
  - ONE FC head → Gumbel-Softmax binary keep/drop **per frame** (keyframe selection)

Note on the AR policy semantics (paper §3.2 + Supp. "Activity Recognition"):
the AR policy is a TeMPLe-style *audio-driven temporal keyframe selector*. It is
fed per-frame AUDIO features ("audio previewing" — the paper drives AR frame
selection by audio, "we only need an audio encoder"), runs the MHA+RCNN
handshaking + LSTM temporal stack to find regions of interest, and decides, for
each of the T frames, whether to keep (process) the visual frame. This is NOT
modality gating; modality on/off selection is the job of PolicyNetASL_BA
(ASL / BA tasks). The efficiency gain for AR is temporal sparsity — only the
selected (key)frames are visually encoded — penalised by the fraction of frames
kept (see frame_efficiency_loss; its weight equals the visual cost λ_visual).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RCNNLayer(nn.Module):
    """Conv1d(64, k=3, same) + BN + ReLU + BiLSTM(128) → output dim = d_out."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.conv = nn.Conv1d(d_in, 64, kernel_size=3, padding=1, bias=False)
        self.bn   = nn.BatchNorm1d(64)
        self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(256, d_out)   # 128*2 → d_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_in)
        h = self.bn(self.conv(x.transpose(1, 2)))   # (B, 64, T)
        h = F.relu(h, inplace=True).transpose(1, 2) # (B, T, 64)
        h, _ = self.lstm(h)                          # (B, T, 256)
        return self.proj(h)                          # (B, T, d_out)


class HandshakingBlock(nn.Module):
    """One MHA + RCNN block with learnable scalar handshaking weight ρ."""

    def __init__(self, d_model: int, n_heads: int = 8):
        super().__init__()
        self.mha  = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.rcnn = RCNNLayer(d_model, d_model)
        self.rho  = nn.Parameter(torch.zeros(1))   # learnable blend scalar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # MHA branch
        z_mha, _ = self.mha(x, x, x)
        z_mha = self.norm(x + z_mha)           # residual + LN
        # RCNN branch
        z_rcnn = self.rcnn(z_mha)
        # Handshaking: blend RCNN back into MHA output
        return z_mha + self.rho * z_rcnn        # (B, T, d_model)


class PolicyNetAR(nn.Module):
    """
    TeMPLe policy network for Action Recognition (audio-driven keyframe selection).

    Args:
        d_feat       : dimension of the per-step AUDIO feature (z_a) fed to the policy
        n_blocks     : number of HandshakingBlocks (paper uses 3)
        d_model      : internal feature dim
        lstm_hidden  : final LSTM hidden size (paper uses 256)
        n_heads      : MHA heads per block (paper uses 8)

    Input is the per-frame audio-feature sequence (audio previewing). The forward
    pass emits one Gumbel-Softmax keep/drop decision per frame, so the policy
    selects a sparse subset of keyframes rather than gating modalities.
    """

    def __init__(
        self,
        d_feat: int = 256,
        n_blocks: int = 3,
        d_model: int = 256,
        lstm_hidden: int = 256,
        n_heads: int = 8,
    ):
        super().__init__()

        self.input_proj = nn.Linear(d_feat, d_model) if d_feat != d_model else nn.Identity()

        self.blocks = nn.ModuleList([
            HandshakingBlock(d_model, n_heads) for _ in range(n_blocks)
        ])

        self.lstm = nn.LSTM(d_model, lstm_hidden, batch_first=True)

        # Single keep/drop head shared across time → one decision per frame.
        self.frame_head = nn.Linear(lstm_hidden, 2)

    def forward(
        self,
        z_audio_seq: torch.Tensor,   # (B, T, d_feat) per-frame AUDIO features (audio previewing)
        tau: float = 1.0,
        hard: bool = False,
    ) -> dict:
        x = self.input_proj(z_audio_seq)        # (B, T, d_model)

        for block in self.blocks:
            x = block(x)                        # (B, T, d_model)

        x, _ = self.lstm(x)                     # (B, T, lstm_hidden)

        logits_frame = self.frame_head(x)                                   # (B, T, 2)
        gumbel       = F.gumbel_softmax(logits_frame, tau=tau, hard=hard, dim=-1)
        frame_mask   = gumbel[..., 1]                                        # (B, T) keep prob/decision
        return {"frame_mask": frame_mask, "logits_frame": logits_frame}
