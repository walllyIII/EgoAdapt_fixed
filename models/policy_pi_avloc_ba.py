"""
models/policy_pi_avloc_ba.py
Policy network π for Active Speaker Localization (ASL) + Behaviour Anticipation (BA).

Architecture (paper §3.2 / Supp. B):
  - 3 lightweight modality encoders:
      VideoAudioEncoder : 2 × (Conv2d + MaxPool2d + ReLU)   [video & audio]
      SensorEncoder     : 2 × (Conv1d + MaxPool1d + ReLU)   [IMU / behaviour]
    Each processes per-timestep phi modality embeddings.
  - LSTM backbone over encoded sequence
  - K parallel FC heads → Gumbel-Softmax binary keep/drop masks
  - Shared ASL / BA task-classification heads on last LSTM hidden state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VideoAudioEncoder(nn.Module):
    """
    2-layer 2D conv encoder for video or audio feature sequences.

    Treats each timestep embedding as a 1×d feature map and applies
    Conv2d(k=(1,3)) + MaxPool2d(1,2) + ReLU twice, then projects to d_out.

    Input : (B, T, d_in)
    Output: (B, T, d_out)
    """

    def __init__(self, d_in: int = 256, d_out: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(1, 3), padding=(0, 1))
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(1, 3), padding=(0, 1))
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))
        self.proj  = nn.Linear(64 * (d_in // 4), d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        x = x.reshape(B * T, 1, 1, d)                        # (B*T, 1, 1, d)
        x = F.relu(self.pool1(self.conv1(x)), inplace=True)   # (B*T, 32, 1, d//2)
        x = F.relu(self.pool2(self.conv2(x)), inplace=True)   # (B*T, 64, 1, d//4)
        x = self.proj(x.flatten(1))                           # (B*T, d_out)
        return x.reshape(B, T, -1)                            # (B, T, d_out)


class SensorEncoder(nn.Module):
    """
    2-layer 1D conv encoder for sensor / behaviour feature sequences.

    Treats each timestep embedding as a length-d signal and applies
    Conv1d(k=3) + MaxPool1d(2) + ReLU twice, then projects to d_out.

    Input : (B, T, d_in)
    Output: (B, T, d_out)
    """

    def __init__(self, d_in: int = 256, d_out: int = 128):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.proj  = nn.Linear(64 * (d_in // 4), d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        x = x.reshape(B * T, 1, d)                           # (B*T, 1, d)
        x = F.relu(self.pool1(self.conv1(x)), inplace=True)   # (B*T, 32, d//2)
        x = F.relu(self.pool2(self.conv2(x)), inplace=True)   # (B*T, 64, d//4)
        x = self.proj(x.flatten(1))                           # (B*T, d_out)
        return x.reshape(B, T, -1)                            # (B, T, d_out)


class PolicyNetASL_BA(nn.Module):
    """
    TeMPLe policy network for Active Speaker Localisation and Behaviour Anticipation.

    Takes per-modality phi embeddings (z_v_seq, z_a_seq, z_b_seq), encodes each
    through a lightweight conv stack, passes the concatenation through an LSTM,
    then applies K parallel FC heads to produce Gumbel-Softmax binary gates plus
    task-specific classification logits.

    Args:
        d_feat        : phi per-modality embedding dimension
        n_modalities  : modalities to gate (default 3: vision, audio, behaviour)
        audio_channels: unused; kept for interface parity with PolicyNetAR
        n_classes_asl : ASL output classes
        n_classes_ba  : BA output classes
        enc_out       : per-encoder output dimension fed into LSTM
        lstm_hidden   : LSTM hidden size
    """

    def __init__(
        self,
        d_feat: int = 256,
        n_modalities: int = 3,
        audio_channels: int = 1,
        n_classes_asl: int = 2,
        n_classes_ba: int = 20,
        enc_out: int = 128,
        lstm_hidden: int = 256,
    ):
        super().__init__()
        self.n_modalities = n_modalities

        self.video_enc  = VideoAudioEncoder(d_feat, enc_out)
        self.audio_enc  = VideoAudioEncoder(d_feat, enc_out)
        self.sensor_enc = SensorEncoder(d_feat, enc_out)

        self.lstm = nn.LSTM(enc_out * 3, lstm_hidden, batch_first=True)

        self.policy_heads = nn.ModuleList([
            nn.Linear(lstm_hidden, 2) for _ in range(n_modalities)
        ])

        self.asl_head = nn.Linear(lstm_hidden, n_classes_asl)
        # BA head: 3 horizons × 3 behaviors (gaze/orient/traj) × 3-D direction = 27
        self.ba_head  = nn.Linear(lstm_hidden, 27)

    def forward(
        self,
        z_v_seq: torch.Tensor,   # (B, T, d_feat) – vision embeddings from phi
        z_a_seq: torch.Tensor,   # (B, T, d_feat) – audio embeddings from phi
        z_b_seq: torch.Tensor,   # (B, T, d_feat) – behaviour embeddings from phi
        tau: float = 1.0,
        hard: bool = False,
        task: str = "asl",
    ) -> dict:
        fv = self.video_enc(z_v_seq)    # (B, T, enc_out)
        fa = self.audio_enc(z_a_seq)    # (B, T, enc_out)
        fb = self.sensor_enc(z_b_seq)   # (B, T, enc_out)

        # Policy-observation pass: the policy sees every modality, then emits a
        # per-timestep keep/drop gate for each one.
        x_obs = torch.cat([fv, fa, fb], dim=-1)   # (B, T, 3*enc_out)
        x_obs, _ = self.lstm(x_obs)               # (B, T, lstm_hidden)

        all_masks = []
        for head in self.policy_heads:
            logits_k = head(x_obs)                                      # (B, T, 2)
            mask_k   = F.gumbel_softmax(logits_k, tau=tau, hard=hard, dim=-1)
            all_masks.append(mask_k[..., 1:2])                          # (B, T, 1)
        masks = torch.cat(all_masks, dim=-1)                            # (B, T, K)

        # Gate each modality's features by its mask and re-fuse through the shared
        # LSTM, so the task head only sees the *kept* modalities. This is what
        # couples the efficiency loss to task accuracy: dropping a useful modality
        # now degrades the prediction, creating gradient pressure to keep it.
        # Without this the masks appear only in the efficiency penalty and the
        # policy collapses to drop-everything (util -> 0).
        gated = torch.cat([
            fv * masks[..., 0:1],
            fa * masks[..., 1:2],
            fb * masks[..., 2:3],
        ], dim=-1)                                # (B, T, 3*enc_out)
        x_task, _ = self.lstm(gated)              # (B, T, lstm_hidden)

        z_last = x_task[:, -1, :]
        if task == "asl":
            task_logits = self.asl_head(z_last)
            return {"masks": masks, "task_logits": task_logits}
        elif task == "ba":
            # (B, 27) → (B, 3, 3, 3): (batch, n_horizons, n_behaviors, 3-D)
            # horizons: 300ms / 500ms / 700ms
            # behaviors: gaze / orientation / trajectory
            ba_pred = self.ba_head(z_last).reshape(z_last.shape[0], 3, 3, 3)
            return {"masks": masks, "ba_pred": ba_pred}
        else:
            raise ValueError(f"Unknown task '{task}'. Choose 'asl' or 'ba'.")
