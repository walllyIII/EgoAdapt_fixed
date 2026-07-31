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
from typing import Optional, Sequence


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

        # Layer-wise early exits.  Each HandshakingBlock already returns a
        # contextualised (B,T,d_model) sequence, so an exit only needs the same
        # lightweight per-frame binary projection used by the final policy head.
        # These heads are dormant unless return_all_exits / force_exit /
        # exit_thresholds is explicitly requested, preserving the legacy path.
        self.exit_heads = nn.ModuleList([
            nn.Linear(d_model, 2) for _ in range(n_blocks)
        ])

    @staticmethod
    def _confidence(
        logits: torch.Tensor,
        aggregation: str = "mean",
    ) -> torch.Tensor:
        """Return one confidence value per sample from (B,T,2) logits."""
        per_frame = F.softmax(logits, dim=-1).amax(dim=-1)  # (B,T)
        if aggregation == "mean":
            return per_frame.mean(dim=-1)
        if aggregation == "min":
            return per_frame.amin(dim=-1)
        if aggregation == "max":
            return per_frame.amax(dim=-1)
        raise ValueError(
            f"Unknown confidence aggregation {aggregation!r}; "
            "choose 'mean', 'min', or 'max'."
        )

    @staticmethod
    def _frame_decision(
        logits: torch.Tensor,
        tau: float,
        hard: bool,
        deterministic: bool,
    ) -> torch.Tensor:
        """Convert binary logits to the keep channel, preserving legacy Gumbel by default."""
        if deterministic:
            probs = F.softmax(logits / tau, dim=-1)
            if hard:
                index = probs.argmax(dim=-1)
                probs = F.one_hot(index, num_classes=2).to(logits.dtype)
        else:
            probs = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
        return probs[..., 1]

    def _pack_output(
        self,
        logits: torch.Tensor,
        tau: float,
        hard: bool,
        deterministic: bool,
        **extra,
    ) -> dict:
        return {
            "frame_mask": self._frame_decision(
                logits, tau=tau, hard=hard, deterministic=deterministic
            ),
            "logits_frame": logits,
            **extra,
        }

    def _forward_dynamic_exit(
        self,
        z_audio_seq: torch.Tensor,
        thresholds: Sequence[float],
        tau: float,
        hard: bool,
        confidence_aggregation: str,
        deterministic: bool,
    ) -> dict:
        """Inference-only, sample-wise layer early exit with real downstream skipping."""
        if self.training:
            raise RuntimeError(
                "Dynamic early exit is inference-only. Call model.eval(), or use "
                "return_all_exits=True while training the exit heads."
            )
        if len(thresholds) != len(self.blocks):
            raise ValueError(
                f"Expected {len(self.blocks)} exit thresholds, got {len(thresholds)}."
            )
        if any(not 0.0 <= float(t) <= 1.0 for t in thresholds):
            raise ValueError("Every exit threshold must lie in [0, 1].")

        batch, steps = z_audio_seq.shape[:2]
        device = z_audio_seq.device
        selected_logits = z_audio_seq.new_empty(batch, steps, 2)
        selected_confidence = z_audio_seq.new_empty(batch)
        # 1..n_blocks are shallow exits; n_blocks+1 is the original final path.
        exit_layer = torch.full(
            (batch,), len(self.blocks) + 1, dtype=torch.long, device=device
        )

        active_index = torch.arange(batch, device=device)
        active_x = self.input_proj(z_audio_seq)

        for layer_index, (block, head, threshold) in enumerate(
            zip(self.blocks, self.exit_heads, thresholds), start=1
        ):
            if active_index.numel() == 0:
                break
            active_x = block(active_x)
            logits = head(active_x)
            confidence = self._confidence(logits, confidence_aggregation)
            should_exit = confidence >= float(threshold)

            if should_exit.any():
                exited_index = active_index[should_exit]
                selected_logits[exited_index] = logits[should_exit]
                selected_confidence[exited_index] = confidence[should_exit]
                exit_layer[exited_index] = layer_index

            keep_running = ~should_exit
            active_index = active_index[keep_running]
            active_x = active_x[keep_running]

        if active_index.numel() > 0:
            active_x, _ = self.lstm(active_x)
            logits = self.frame_head(active_x)
            selected_logits[active_index] = logits
            selected_confidence[active_index] = self._confidence(
                logits, confidence_aggregation
            )

        return self._pack_output(
            selected_logits,
            tau=tau,
            hard=hard,
            deterministic=deterministic,
            exit_layer=exit_layer,
            exit_confidence=selected_confidence,
        )

    def forward(
        self,
        z_audio_seq: torch.Tensor,   # (B, T, d_feat) per-frame AUDIO features (audio previewing)
        tau: float = 1.0,
        hard: bool = False,
        return_all_exits: bool = False,
        force_exit: Optional[int] = None,
        exit_thresholds: Optional[Sequence[float]] = None,
        confidence_aggregation: str = "mean",
        deterministic: bool = False,
    ) -> dict:
        """
        Run the original final policy or one of the optional layer-wise exits.

        Args:
            return_all_exits:
                Also return ``exit_logits`` and ``exit_confidences`` for all
                three shallow heads. Used to train/distil the heads.
            force_exit:
                Force a shallow exit in ``[1, n_blocks]``. Useful for measuring
                the accuracy of each exit independently.
            exit_thresholds:
                One confidence threshold per shallow exit. In eval mode, samples
                that cross a threshold stop executing subsequent blocks/LSTM.
            confidence_aggregation:
                How frame-wise max-softmax confidence becomes one sample value:
                ``mean`` (default), ``min`` (conservative), or ``max``.
            deterministic:
                Use softmax/argmax rather than Gumbel sampling for the returned
                frame mask. The default stays False for checkpoint compatibility.
        """
        if force_exit is not None and exit_thresholds is not None:
            raise ValueError("force_exit and exit_thresholds are mutually exclusive.")
        if exit_thresholds is not None:
            return self._forward_dynamic_exit(
                z_audio_seq,
                thresholds=exit_thresholds,
                tau=tau,
                hard=hard,
                confidence_aggregation=confidence_aggregation,
                deterministic=deterministic,
            )
        if force_exit is not None and not 1 <= force_exit <= len(self.blocks):
            raise ValueError(
                f"force_exit must be in [1, {len(self.blocks)}], got {force_exit}."
            )

        x = self.input_proj(z_audio_seq)        # (B, T, d_model)
        exit_logits = []
        exit_confidences = []

        for layer_index, (block, head) in enumerate(
            zip(self.blocks, self.exit_heads), start=1
        ):
            x = block(x)                        # (B, T, d_model)
            if return_all_exits or force_exit == layer_index:
                shallow_logits = head(x)
                exit_logits.append(shallow_logits)
                exit_confidences.append(
                    self._confidence(shallow_logits, confidence_aggregation)
                )
                if force_exit == layer_index:
                    return self._pack_output(
                        shallow_logits,
                        tau=tau,
                        hard=hard,
                        deterministic=deterministic,
                        exit_layer=torch.full(
                            (x.shape[0],),
                            layer_index,
                            dtype=torch.long,
                            device=x.device,
                        ),
                        exit_confidence=exit_confidences[-1],
                    )

        x, _ = self.lstm(x)                     # (B, T, lstm_hidden)

        logits_frame = self.frame_head(x)                                   # (B, T, 2)
        extra = {}
        if return_all_exits:
            extra = {
                "exit_logits": exit_logits,
                "exit_confidences": exit_confidences,
                "exit_layer": torch.full(
                    (x.shape[0],),
                    len(self.blocks) + 1,
                    dtype=torch.long,
                    device=x.device,
                ),
            }
        return self._pack_output(
            logits_frame,
            tau=tau,
            hard=hard,
            deterministic=deterministic,
            **extra,
        )
