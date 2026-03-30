"""
models/encoders.py
Tiny vision / audio / behavior encoders for EgoAdapt student (phi).
Fixed: removed deprecated torch.fft usage, corrected nn.Module forward signatures,
       unified output key naming across all encoders.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Vision Encoder  (lightweight 2-D conv stack)
# ─────────────────────────────────────────────
class VisionEncoder(nn.Module):
    """
    Encodes a single RGB frame (or short clip mean-pooled externally).
    Input : (B, C, H, W)  – default C=3, H=W=224
    Output: (B, d)
    """

    def __init__(self, in_channels: int = 3, d: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),   # 112
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),            # 56
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),           # 28
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),                               # → 4×4
        )
        self.proj = nn.Linear(128 * 4 * 4, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)                    # (B, 128, 4, 4)
        feat = feat.flatten(1)               # (B, 2048)
        return self.proj(feat)               # (B, d)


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
        self.pool = nn.AdaptiveAvgPool1d(1)   # collapse T → 1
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
