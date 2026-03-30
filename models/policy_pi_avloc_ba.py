"""
models/policy_pi_avloc_ba.py
Policy network pi for Active Speaker Localization (ASL) + Behavior Anticipation (BA).
Fixed: same Gumbel-Softmax fix as policy_pi_ar; added missing task-head routing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNetASL_BA(nn.Module):
    """
    Shared policy backbone with separate task heads for ASL and BA.

    Args:
        d_feat       : phi feature dimension
        n_modalities : number of input modalities
        audio_channels: interface parity parameter
        n_classes_asl: number of ASL output classes (default 2: active / not)
        n_classes_ba : number of BA classes
        hidden       : MLP hidden size
    """

    def __init__(
        self,
        d_feat: int = 256,
        n_modalities: int = 3,
        audio_channels: int = 1,
        n_classes_asl: int = 2,
        n_classes_ba: int = 20,
        hidden: int = 128,
    ):
        super().__init__()
        self.n_modalities = n_modalities

        # Shared policy heads (keep/drop per modality)
        self.policy_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_feat, hidden),
                nn.ReLU(inplace=True),
                nn.Linear(hidden, 2),
            )
            for _ in range(n_modalities)
        ])

        # Task-specific classification heads applied on aggregated z_phi
        self.asl_head = nn.Linear(d_feat, n_classes_asl)
        self.ba_head  = nn.Linear(d_feat, n_classes_ba)

    def forward(
        self,
        z_seq: torch.Tensor,   # (B, T, d_feat)
        tau: float = 1.0,
        hard: bool = False,
        task: str = "asl",     # "asl" or "ba"
    ) -> dict:
        """
        Returns:
            masks       : (B, T, n_modalities)
            task_logits : (B, C)  – logits for the chosen task, using last step
        """
        B, T, _ = z_seq.shape
        all_masks  = []

        for head in self.policy_heads:
            logits_k = head(z_seq)                                      # (B, T, 2)
            mask_k   = F.gumbel_softmax(logits_k, tau=tau, hard=hard, dim=-1)
            all_masks.append(mask_k[..., 1:2])                          # keep prob

        masks = torch.cat(all_masks, dim=-1)   # (B, T, n_modalities)

        # Aggregate by mean-pooling masked features over time
        # Use masks to weight time steps, then classify from last step representation
        z_last = z_seq[:, -1, :]               # (B, d) – last step

        if task == "asl":
            task_logits = self.asl_head(z_last)
        elif task == "ba":
            task_logits = self.ba_head(z_last)
        else:
            raise ValueError(f"Unknown task '{task}'. Choose 'asl' or 'ba'.")

        return {"masks": masks, "task_logits": task_logits}
