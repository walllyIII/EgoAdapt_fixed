"""
models/fusion.py
Attentive fusion head + CrossModalStudentPhi container (phi).

Student module (paper §3.2): 2 MHA layers (8 heads) followed by FC(512).
Three modality embeddings z_v, z_a, z_b are stacked as a 3-token sequence,
processed by 2 rounds of self-attention, then mean-pooled and projected
through a 2-layer FC (d → 512 → n_classes).
"""

import torch
import torch.nn as nn

from .encoders import VisionEncoder, AudioEncoder, BehaviorEncoder


class AttentiveFusionHead(nn.Module):
    """
    2-layer MHA (8 heads) + FC(512) fusion.

    z_v, z_a, z_b are used as 3 tokens for self-attention;
    the mean-pooled attended representation feeds a 2-layer FC head.
    """

    def __init__(
        self,
        d: int = 256,
        n_classes: int = 97,
        n_classes_noun: int = 300,
        n_heads: int = 8,
        n_mha: int = 2,
        fc_hidden: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mha_layers = nn.ModuleList([
            nn.MultiheadAttention(d, n_heads, batch_first=True, dropout=dropout)
            for _ in range(n_mha)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_mha)])
        self.fc = nn.Sequential(
            nn.Linear(d, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes),
        )
        self.noun_fc = nn.Sequential(
            nn.Linear(d, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, n_classes_noun),
        )

    def forward(
        self,
        z_v: torch.Tensor,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
    ):
        """
        Args:
            z_v, z_a, z_b : (B, d) per-modality embeddings
        Returns:
            z_phi  : (B, d)  joint embedding (mean of attended tokens)
            logits : (B, C)
        """
        x = torch.stack([z_v, z_a, z_b], dim=1)   # (B, 3, d)
        for mha, norm in zip(self.mha_layers, self.norms):
            attn_out, _ = mha(x, x, x)
            x = norm(x + attn_out)                 # residual + LN
        z_phi       = x.mean(dim=1)           # (B, d)
        logits      = self.fc(z_phi)          # (B, n_classes_verb)
        logits_noun = self.noun_fc(z_phi)     # (B, n_classes_noun)
        return z_phi, logits, logits_noun


class CrossModalStudentPhi(nn.Module):
    """
    Full student model phi = encoders + attentive fusion.

    Forward call:
        out = phi(I, A, B)
        out["z_phi"]          – (B, d)   joint feature
        out["logits"]         – (B, C)   class predictions
        out["z_v"], ["z_a"], ["z_b"]  – individual modality features
    """

    def __init__(
        self,
        n_classes: int = 97,
        n_classes_noun: int = 300,
        d: int = 256,
        audio_channels: int = 1,
        behavior_dim: int = 3,
        behavior_T: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vision_enc   = VisionEncoder(in_channels=3, d=d)
        self.audio_enc    = AudioEncoder(in_channels=audio_channels, d=d)
        self.behavior_enc = BehaviorEncoder(in_dim=behavior_dim, T=behavior_T, d=d)
        self.fusion       = AttentiveFusionHead(
            d=d, n_classes=n_classes, n_classes_noun=n_classes_noun,
            n_heads=8, n_mha=2, fc_hidden=512, dropout=dropout,
        )

    def forward(
        self,
        I: torch.Tensor,   # (B, 3, H, W)
        A: torch.Tensor,   # (B, C_a, T_a)
        B: torch.Tensor,   # (B, T_b, D_b)
    ) -> dict:
        z_v = self.vision_enc(I)
        z_a = self.audio_enc(A)
        z_b = self.behavior_enc(B)
        z_phi, logits, logits_noun = self.fusion(z_v, z_a, z_b)
        return {
            "z_phi":       z_phi,
            "logits":      logits,       # verb logits
            "logits_noun": logits_noun,  # noun logits
            "z_v":         z_v,
            "z_a":         z_a,
            "z_b":         z_b,
        }
