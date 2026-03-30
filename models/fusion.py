"""
models/fusion.py
Late-fusion head + CrossModalStudentPhi container (phi).
Fixed: consistent forward() return dict keys, removed stale import aliases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import VisionEncoder, AudioEncoder, BehaviorEncoder


class LateFusionHead(nn.Module):
    """
    Concatenate three modality embeddings → shared representation → logits.
    """

    def __init__(self, d: int = 256, n_classes: int = 97, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d * 3)
        self.fc1 = nn.Linear(d * 3, d)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d, n_classes)

    def forward(self, z_v: torch.Tensor, z_a: torch.Tensor, z_b: torch.Tensor):
        """
        Args:
            z_v, z_a, z_b : (B, d) per-modality embeddings
        Returns:
            z_phi : (B, d)   – joint embedding
            logits: (B, C)
        """
        cat = torch.cat([z_v, z_a, z_b], dim=-1)  # (B, 3d)
        cat = self.norm(cat)
        z_phi = self.act(self.fc1(cat))            # (B, d)
        logits = self.fc2(self.drop(z_phi))        # (B, C)
        return z_phi, logits


class CrossModalStudentPhi(nn.Module):
    """
    Full student model phi = encoders + late fusion.

    Forward call:
        out = phi(I, A, B)
        out["z_phi"]   – (B, d)   joint feature
        out["logits"]  – (B, C)   class predictions
        out["z_v"], out["z_a"], out["z_b"]  – individual modality features
    """

    def __init__(
        self,
        n_classes: int = 97,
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
        self.fusion       = LateFusionHead(d=d, n_classes=n_classes, dropout=dropout)

    def forward(
        self,
        I: torch.Tensor,   # (B, 3, H, W)
        A: torch.Tensor,   # (B, C_a, T_a)
        B: torch.Tensor,   # (B, T_b, D_b)
    ) -> dict:
        z_v = self.vision_enc(I)
        z_a = self.audio_enc(A)
        z_b = self.behavior_enc(B)
        z_phi, logits = self.fusion(z_v, z_a, z_b)
        return {
            "z_phi":  z_phi,
            "logits": logits,
            "z_v":    z_v,
            "z_a":    z_a,
            "z_b":    z_b,
        }
