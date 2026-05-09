"""
models/policy_pi_ar.py
TeMPLe policy network for Action Recognition (AR).

Architecture (paper Supp. B):
  - Input projection: d_feat → d_model
  - 3 HandshakingBlocks: each block = MHA(8 heads) + RCNN(Conv1d-64 + BiLSTM-128)
    with learnable scalar ρ_i blending MHA and RCNN outputs
  - Final LSTM (256 hidden)
  - K parallel FC heads → Gumbel-Softmax binary keep/drop per modality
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
    TeMPLe policy network for Action Recognition.

    Args:
        d_feat       : dimension of per-step z_phi features
        n_modalities : modalities to gate (default 3: vision, audio, behavior)
        n_blocks     : number of HandshakingBlocks (paper uses 3)
        d_model      : internal feature dim
        lstm_hidden  : final LSTM hidden size (paper uses 256)
        n_heads      : MHA heads per block (paper uses 8)
    """

    def __init__(
        self,
        d_feat: int = 256,
        n_modalities: int = 3,
        audio_channels: int = 1,   # kept for interface symmetry
        n_blocks: int = 3,
        d_model: int = 256,
        lstm_hidden: int = 256,
        n_heads: int = 8,
    ):
        super().__init__()
        self.n_modalities = n_modalities

        self.input_proj = nn.Linear(d_feat, d_model) if d_feat != d_model else nn.Identity()

        self.blocks = nn.ModuleList([
            HandshakingBlock(d_model, n_heads) for _ in range(n_blocks)
        ])

        self.lstm = nn.LSTM(d_model, lstm_hidden, batch_first=True)

        self.policy_heads = nn.ModuleList([
            nn.Linear(lstm_hidden, 2) for _ in range(n_modalities)
        ])

    def forward(
        self,
        z_seq: torch.Tensor,   # (B, T, d_feat)
        tau: float = 1.0,
        hard: bool = False,
    ) -> dict:
        x = self.input_proj(z_seq)              # (B, T, d_model)

        for block in self.blocks:
            x = block(x)                        # (B, T, d_model)

        x, _ = self.lstm(x)                     # (B, T, lstm_hidden)

        all_logits = []
        all_masks  = []
        for head in self.policy_heads:
            logits_k = head(x)                                        # (B, T, 2)
            mask_k   = F.gumbel_softmax(logits_k, tau=tau, hard=hard, dim=-1)
            all_masks.append(mask_k[..., 1:2])                        # (B, T, 1)
            all_logits.append(logits_k.unsqueeze(2))                  # (B, T, 1, 2)

        masks  = torch.cat(all_masks,  dim=-1)   # (B, T, n_modalities)
        logits = torch.cat(all_logits, dim=2)    # (B, T, n_modalities, 2)
        return {"masks": masks, "logits_policy": logits}
