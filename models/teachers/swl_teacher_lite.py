"""
models/teachers/swl_teacher_lite.py
Lightweight SWL-inspired teacher for BA / ASL.
Fixed: forward() signature uses *args consistently; removed stale torch.einsum
       shape mismatch; added proper return dict.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SphericalAttention(nn.Module):
    """Simplified spherical cross-attention inspired by SWL (ECCV'24)."""

    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.scale    = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out    = nn.Linear(d, d, bias=False)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        query  : (B, Tq, d)
        context: (B, Tk, d)
        """
        B, Tq, _ = query.shape
        Tk = context.shape[1]

        def split_heads(x, T):
            return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        Q = split_heads(self.q_proj(query),   Tq)   # (B, H, Tq, dh)
        K = split_heads(self.k_proj(context), Tk)   # (B, H, Tk, dh)
        V = split_heads(self.v_proj(context), Tk)

        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, Tq, Tk)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, V)                               # (B, H, Tq, dh)
        out = out.transpose(1, 2).contiguous().view(B, Tq, -1)   # (B, Tq, d)
        return self.out(out)


class SWLTeacherLite(nn.Module):
    """
    Lightweight re-implementation of the world-locking idea from SWL (ECCV'24).
    Used as the teacher for BA and ASL tasks.

    Args:
        d           : feature dimension
        n_classes_asl: ASL output classes
        n_classes_ba : BA output classes
        n_heads     : attention heads
        n_layers    : number of cross-attention layers
    """

    def __init__(
        self,
        d: int = 256,
        n_classes_asl: int = 2,
        n_classes_ba: int = 20,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.v_proj = nn.Linear(d, d)
        self.a_proj = nn.Linear(d, d)
        self.b_proj = nn.Linear(d, d)

        self.layers = nn.ModuleList([
            SphericalAttention(d, n_heads) for _ in range(n_layers)
        ])
        self.norms  = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.asl_head = nn.Linear(d, n_classes_asl)
        self.ba_head  = nn.Linear(d, n_classes_ba)

    def forward(
        self,
        v_tokens: torch.Tensor,   # (B, Tv, d)
        a_tokens: torch.Tensor,   # (B, Ta, d)
        b_dirs:   torch.Tensor,   # (B, Tb, d)  – projected behavior directions
    ) -> dict:
        v = self.v_proj(v_tokens)
        a = self.a_proj(a_tokens)
        b = self.b_proj(b_dirs)

        # Cross-attend vision with audio+behavior context
        ctx = torch.cat([a, b], dim=1)   # (B, Ta+Tb, d)
        h = v
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + layer(h, ctx))  # residual cross-attention

        # Pool over time
        pooled = self.pool(h.permute(0, 2, 1)).squeeze(-1)  # (B, d)

        return {
            "z":          pooled,
            "asl_logits": self.asl_head(pooled),
            "ba_logits":  self.ba_head(pooled),
        }
