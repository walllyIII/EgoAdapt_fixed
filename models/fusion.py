"""
models/fusion.py
Attentive fusion head + CrossModalStudentPhi container (phi).

Student module (paper §3.2): 2 MHA layers (8 heads) followed by FC(512).
Three modality embeddings z_v, z_a, z_b are stacked as a 3-token sequence,
processed by 2 rounds of self-attention, then mean-pooled and projected
through a 2-layer FC (d → 512 → n_classes).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .encoders import VisionEncoder, VisionFeatEncoder, AudioEncoder, BehaviorEncoder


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


class TemporalKeyframeHead(nn.Module):
    """Sequence-level AR recognizer over per-frame joint tokens, with keyframe gating.

    Consumes the T per-frame fused embeddings ``z_phi`` (B, T, d) produced by φ and
    an optional per-frame keep mask (B, T) from the audio-driven AR policy
    (``PolicyNetAR``). The KEPT keyframes reason **jointly** through masked multi-head
    self-attention — dropped frames are excluded from the attention context via a
    key-padding mask — then the kept tokens are mask-pooled and classified into
    verb + noun.

    Why this exists (paper: TeMPLe temporal policy). The previous AR path averaged
    INDEPENDENT per-frame logits: ``Σ_t mask_t · logits_t / Σ_t mask_t``. Because the
    T frames of one action segment give near-identical per-frame logits, that masked
    mean is argmax-invariant to *which* subset is kept, so keyframe selection could
    not move the prediction and the policy gave **no accuracy gain**. Here the mask
    instead selects which frames the recognizer attends to and pools, so picking the
    informative keyframes (and dropping blurred / transition frames) genuinely
    changes — and can improve — the prediction. This is the mechanism behind the
    paper's "w/o TeMPLe → +TeMPLe" accuracy jump.

    Gradient path to the policy: the soft keep weights are reused as the pooling
    weights, so the AR task loss backpropagates through the pool into ``frame_mask``
    (straight-through Gumbel), training the policy to select frames that maximise
    recognition accuracy under the frame budget.
    """

    def __init__(
        self,
        d: int = 256,
        n_classes: int = 97,
        n_classes_noun: int = 300,
        n_heads: int = 8,
        n_layers: int = 2,
        fc_hidden: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=fc_hidden,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.verb_fc = nn.Sequential(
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

    @staticmethod
    def _positional_encoding(T: int, d: int, device, dtype) -> torch.Tensor:
        """Sinusoidal positional encoding (1, T, d) — parameter-free, any T."""
        pos = torch.arange(T, device=device, dtype=dtype).unsqueeze(1)          # (T, 1)
        div = torch.exp(
            torch.arange(0, d, 2, device=device, dtype=dtype) * (-math.log(10000.0) / d)
        )                                                                        # (⌈d/2⌉,)
        pe = torch.zeros(T, d, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        return pe.unsqueeze(0)                                                   # (1, T, d)

    def forward(
        self,
        z_phi_seq: torch.Tensor,                 # (B, T, d) per-frame joint embeddings
        frame_mask: Optional[torch.Tensor] = None,  # (B, T) keep weights ∈ [0, 1], or None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (verb_logits (B, C_verb), noun_logits (B, C_noun))."""
        B, T, d = z_phi_seq.shape
        x = z_phi_seq + self._positional_encoding(T, d, z_phi_seq.device, z_phi_seq.dtype)

        if frame_mask is None:
            # No policy → attend over and pool all T frames ("w/o TeMPLe" recognizer).
            x = self.encoder(x)
            pooled = x.mean(dim=1)
        else:
            keep = frame_mask
            # Edge case (hard eval mask): a row that keeps ZERO frames would make the
            # key-padding mask all-True (NaN softmax) and the pooling divide by ~0.
            # Fall back to keeping every frame for such rows.
            row_kept    = keep.sum(dim=1, keepdim=True)          # (B, 1)
            all_dropped = row_kept < 0.5
            if all_dropped.any():
                keep = torch.where(all_dropped, torch.ones_like(keep), keep)
            key_padding_mask = keep < 0.5                        # (B, T) True = ignore
            x = self.encoder(x, src_key_padding_mask=key_padding_mask)
            w      = keep.unsqueeze(-1)                           # (B, T, 1) soft weights
            pooled = (x * w).sum(dim=1) / (w.sum(dim=1) + 1e-6)   # mask-pool kept frames

        return self.verb_fc(pooled), self.noun_fc(pooled)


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
        teacher_feat_dim: Optional[int] = None,
        visual_feat_dim: Optional[int] = None,
    ):
        super().__init__()
        # Raw-pixel vision encoder (used for tasks whose visual input is RGB frames,
        # e.g. BA/ASL on AEA/EasyCom). Always present so the shared student φ can
        # still encode raw frames.
        self.vision_enc   = VisionEncoder(in_channels=3, d=d)
        # Optional feature-based vision encoder. When ``visual_feat_dim`` is set, AR
        # (EPIC) feeds the student the SAME pre-extracted OmniVore/VideoMAE feature
        # the teacher uses (instead of raw pixels), so distillation can transfer the
        # strong visual teacher. forward() dispatches by input rank: 4-D (B,3,H,W)
        # → raw encoder, 3-D/2-D feature → this one.
        self.vision_feat_enc = (
            VisionFeatEncoder(feat_dim=visual_feat_dim, d=d, dropout=dropout)
            if visual_feat_dim else None
        )
        self.audio_enc    = AudioEncoder(in_channels=audio_channels, d=d)
        self.behavior_enc = BehaviorEncoder(in_dim=behavior_dim, T=behavior_T, d=d)
        self.fusion       = AttentiveFusionHead(
            d=d, n_classes=n_classes, n_classes_noun=n_classes_noun,
            n_heads=8, n_mha=2, fc_hidden=512, dropout=dropout,
        )
        # Projection from the joint feature z_phi (d) into the teacher's feature
        # space, used ONLY for the Stage-1/3 feature-alignment loss. Created only
        # when a teacher feature dim is known; otherwise feature distillation is
        # off and forward() emits no "z_align". Lives inside phi so it is gradient-
        # synced under DDP and trained by the same optimizer as the encoders.
        self.align_proj = (
            nn.Linear(d, teacher_feat_dim) if teacher_feat_dim else None
        )

    def forward(
        self,
        I: torch.Tensor,   # (B, 3, H, W)
        A: torch.Tensor,   # (B, C_a, T_a)
        B: torch.Tensor,   # (B, T_b, D_b)
    ) -> dict:
        # Dispatch vision by input rank: 4-D (B,3,H,W) raw frames → pixel encoder;
        # 3-D (B,1,D) or 2-D (B,D) pre-extracted features → feature encoder.
        if I.dim() == 4 or self.vision_feat_enc is None:
            z_v = self.vision_enc(I)
        else:
            z_v = self.vision_feat_enc(I)
        z_a = self.audio_enc(A)
        z_b = self.behavior_enc(B)
        z_phi, logits, logits_noun = self.fusion(z_v, z_a, z_b)
        out = {
            "z_phi":       z_phi,
            "logits":      logits,       # verb logits
            "logits_noun": logits_noun,  # noun logits
            "z_v":         z_v,
            "z_a":         z_a,
            "z_b":         z_b,
        }
        if self.align_proj is not None:
            out["z_align"] = self.align_proj(z_phi)   # (B, teacher_feat_dim)
        return out
