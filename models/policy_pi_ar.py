"""
models/policy_pi_ar.py
Policy network pi for Action Recognition (AR).
Fixed: Gumbel-Softmax call uses F.gumbel_softmax (correct PyTorch API),
       removed use of deprecated Variable wrapper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetAR(nn.Module):
    """
    Learns per-modality keep/drop decisions over a sequence of steps.

    For each step t and each modality k, outputs a soft binary mask (keep=1 / drop=0)
    via Gumbel-Softmax so the decision is differentiable during training.

    Args:
        d_feat       : dimension of per-step phi features (z_phi)
        n_modalities : number of modalities (default 3: vision, audio, behavior)
        audio_channels: kept for interface symmetry (not used here directly)
        hidden      : hidden size of the policy MLP
    """

    def __init__(
        self,
        d_feat: int = 256,
        n_modalities: int = 3,
        audio_channels: int = 1,
        hidden: int = 128,
    ):
        super().__init__()
        self.n_modalities = n_modalities

        # Per-modality lightweight policy heads
        self.policy_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_feat, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 2),   # logits for [drop, keep]
            )
            for _ in range(n_modalities)
        ])

    def forward(
        self,
        z_seq: torch.Tensor,   # (B, T, d_feat) – sequence of joint features
        tau: float = 1.0,
        hard: bool = False,
    ) -> dict:
        """
        Args:
            z_seq : (B, T, d_feat)
            tau   : Gumbel-Softmax temperature (anneal toward 0)
            hard  : if True, straight-through hard samples
        Returns:
            masks : (B, T, n_modalities)  – soft keep-masks in [0,1]
            logits_policy : (B, T, n_modalities, 2)
        """
        B, T, _ = z_seq.shape
        all_logits = []
        all_masks  = []

        for k, head in enumerate(self.policy_heads):
            logits_k = head(z_seq)                   # (B, T, 2)
            # F.gumbel_softmax is the correct API; no deprecated Variable needed
            mask_k = F.gumbel_softmax(logits_k, tau=tau, hard=hard, dim=-1)
            # take the "keep" probability (index 1)
            all_masks.append(mask_k[..., 1:2])       # (B, T, 1)
            all_logits.append(logits_k.unsqueeze(2))  # (B, T, 1, 2)

        masks  = torch.cat(all_masks,  dim=-1)        # (B, T, n_modalities)
        logits = torch.cat(all_logits, dim=2)         # (B, T, n_modalities, 2)
        return {"masks": masks, "logits_policy": logits}
