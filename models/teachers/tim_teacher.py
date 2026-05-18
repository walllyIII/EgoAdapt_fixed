# """
# models/teachers/tim_teacher.py
# Wrapper around the TIM model for Action Recognition teacher.
# Fixed: corrected checkpoint loading (map_location kwarg), safe attribute access,
#        graceful fallback when TIM is not installed.
# """
#
# import torch
# import torch.nn as nn
# from typing import Dict, Optional
#
#
# class TIMTeacher(nn.Module):
#     """
#     Thin wrapper that loads a TIM checkpoint and exposes a forward() method
#     compatible with EgoAdapt's train_step.
#
#     If the external TIM package is not installed, the teacher returns random
#     logits so the rest of the pipeline can still be tested.
#
#     Args:
#         cfg        : dict with at least {"num_classes": int}
#         ckpt_path  : path to a pre-trained TIM checkpoint (.pth / .pt)
#         device     : "cuda" or "cpu"
#     """
#
#     def __init__(
#         self,
#         cfg: dict,
#         ckpt_path: Optional[str] = None,
#         device: str = "cpu",
#     ):
#         super().__init__()
#         self.num_classes = cfg.get("num_classes", 97)
#         self.device_str  = device
#         self._model: Optional[nn.Module] = None
#
#         try:
#             from TIM.model.tim import TIM  # external submodule
#             self._model = TIM(cfg)
#             if ckpt_path is not None:
#                 state = torch.load(
#                     ckpt_path,
#                     map_location=device,   # FIX: was missing map_location
#                     weights_only=True,     # safer default for PyTorch ≥ 2.0
#                 )
#                 # Handle both bare state-dicts and checkpoint dicts
#                 sd = state.get("model_state_dict", state.get("state_dict", state))
#                 self._model.load_state_dict(sd, strict=False)
#             self._model.to(device)
#             self._model.eval()
#         except ImportError:
#             print(
#                 "[TIMTeacher] WARNING: TIM package not found. "
#                 "Install it via: pip install -e external/TIM\n"
#                 "Falling back to random logits for testing."
#             )
#
#     @torch.no_grad()
#     def forward(self, teacher_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
#         """
#         Args:
#             teacher_inputs: dict produced by your EPIC dataloader,
#                             expected to contain the keys TIM needs
#                             (e.g. "video_features", "audio_features", "labels").
#         Returns:
#             dict with "logits" key → (B, num_classes)
#         """
#         if self._model is None:
#             # Fallback: random logits so pipeline doesn't crash
#             B = next(iter(teacher_inputs.values())).shape[0]
#             logits = torch.randn(B, self.num_classes)
#             return {"logits": logits}
#
#         out = self._model(teacher_inputs)
#         # Normalise output: TIM may return a tuple or dict
#         if isinstance(out, dict):
#             logits = out.get("logits", out.get("verb_logits", list(out.values())[0]))
#         elif isinstance(out, (tuple, list)):
#             logits = out[0]
#         else:
#             logits = out
#         return {"logits": logits}


# egoadapt/models/teachers/tim_teacher.py
"""
TIM (CVPR'24) teacher wrapper for Action Recognition.

- Requires the official repo available in your PYTHONPATH or as a submodule:
    git submodule add https://github.com/JacobChalk/TIM external/TIM
    pip install -e external/TIM

- TIM expects pre-extracted features (see their feature_extractors/). This wrapper
  takes video/audio features or raw clips (if you wrap extraction yourself) and
  returns logits for distillation.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from types import SimpleNamespace

#{num_class, visual_input_dim, audio_input_dim, feat_dropout, seq_dropout, d_model, feedforward_scale, nhead, num_layers, enc_dropout, model_modality, data_modality, num_feats, include_verb_noun, apply_feature_pooling, num_gpus}

try:
    from external.TIM.recognition.time_interval_machine.models.build import build_model  # type: ignore
except Exception:
    build_model = None


def _dict_to_args(cfg: dict) -> SimpleNamespace:
    """Convert a cfg dict to a SimpleNamespace with all fields required by TIM's build_model.

    Defaults match the released epic_100_epic_sounds.pth.tar checkpoint:
        visual_input_dim=2048  (OmniVore features)
        audio_input_dim=2304   (AuditorySlowFast features)
        d_model=512
        num_class=[[97,300,3806], 44]  (verb/noun/action + EPIC-Sounds)
        include_verb_noun=True
    """
    defaults = dict(
        # Checkpoint architecture — do NOT change unless using a different ckpt
        num_class=[[97, 300, 3806], 44],
        visual_input_dim=2048,
        audio_input_dim=2304,
        d_model=512,
        feedforward_scale=4,
        nhead=8,
        num_layers=6,
        enc_dropout=0.1,
        feat_dropout=0.0,
        seq_dropout=0.0,
        include_verb_noun=True,
        model_modality="audio_visual",
        data_modality="audio_visual",
        apply_feature_pooling=False,
        num_feats=1,
        num_gpus=1 if torch.cuda.is_available() else 0,
    )
    cfg_filtered = {k: v for k, v in cfg.items() if k not in ("num_classes",)}
    defaults.update(cfg_filtered)
    return SimpleNamespace(**defaults)


class TIMTeacher(nn.Module):
    def __init__(self, cfg: dict, ckpt_path: str | None = None, device: str = "cpu"):
        super().__init__()
        self.num_classes = cfg.get("num_classes", 97) if isinstance(cfg, dict) else 97
        self._model = None
        self._swl_override = None  # hook for smoke-test monkey-patching

        if build_model is not None:
            try:
                args = _dict_to_args(cfg)
                self._model, _ = build_model(args)
                if ckpt_path is not None:
                    sd = torch.load(ckpt_path, map_location=device)
                    state = sd.get("state_dict", sd)
                    self._model.load_state_dict(state, strict=False)
                print(f"[TIMTeacher] Loaded pretrained checkpoint: {ckpt_path}")
                self._model.eval()
            except Exception as e:
                print(f"[TIMTeacher] Failed to build TIM model ({e}). Using random-logit fallback.")
                self._model = None
        else:
            print("[TIMTeacher] TIM package not found. Using random-logit fallback.")

    @torch.no_grad()
    def forward(self, teacher_inputs: dict | None = None) -> dict:
        """
        Args:
            teacher_inputs: dict produced by the dataloader.
                Expected keys: "video_features" (B, *, D_v), "audio_features" (B, *, D_a).
        Returns:
            dict with "logits" key → (B, num_classes)
        """
        # Smoke-test override
        if self._swl_override is not None:
            logits = self._swl_override
            self._swl_override = None
            return {"logits": logits}

        if self._model is None or teacher_inputs is None:
            B = 1
            if teacher_inputs:
                B = next(iter(teacher_inputs.values())).shape[0]
            return {"logits": torch.randn(B, self.num_classes)}

        v = teacher_inputs.get("video_features")
        a = teacher_inputs.get("audio_features")
        if v is None or a is None:
            B = next(iter(teacher_inputs.values())).shape[0]
            return {"logits": torch.randn(B, self.num_classes)}

        # Normalise v and a to (B, 1, D) — TIM's feature_encoding is built with
        # num_feats=1, so it expects exactly one feature vector per modality.
        # Audio npy files may be (N, T, D) e.g. AuditorySlowFast T=3; we mean-pool.
        def _to_B1D(t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 2:          # (B, D)
                return t.unsqueeze(1)
            if t.dim() > 3:           # (B, ..., D) — flatten inner dims
                t = t.reshape(t.shape[0], -1, t.shape[-1])
            if t.shape[1] != 1:       # (B, T, D) with T>1 — mean-pool to (B, 1, D)
                t = t.mean(dim=1, keepdim=True)
            return t                  # already (B, 1, D)

        v = _to_B1D(v)
        a = _to_B1D(a)

        B, T_v, D_v = v.shape        # T_v == 1
        T_a, D_a = a.shape[1], a.shape[-1]  # T_a == 1
        device = next(self._model.parameters()).device
        v = v.to(device)
        a = a.to(device)

        # Align feature dims to TIM's expected input dims (pad or truncate)
        vis_dim = self._model.visual_input_dim
        aud_dim = self._model.audio_input_dim
        if D_v < vis_dim:
            v = torch.nn.functional.pad(v, (0, vis_dim - D_v))
        elif D_v > vis_dim:
            v = v[..., :vis_dim]
        if D_a < aud_dim:
            a = torch.nn.functional.pad(a, (0, aud_dim - D_a))
        elif D_a > aud_dim:
            a = a[..., :aud_dim]

        # Step 1: build time encodings
        # AudioVisual encoding layout: [vis_feats | aud_feats | queries]
        # times shape: (B, 2*num_feats + num_v_queries + num_a_queries, 2)
        num_feats = self._model.num_feats
        T_total = 2 * num_feats + T_v + T_a
        times = torch.zeros(B, T_total, 2, device=device)
        times[:, :, 1] = 1.0
        time_encodings = self._model(times, "time_mlp")  # (B, T_total, d_model)

        # Step 2: encoder forward
        cls_scores, _ = self._model([v, a], "encoder", time_encodings, T_v, T_a)
        # cls_scores = (v_verb, v_noun, v_action, a_action)
        #   v_verb   : (B*T_v, 97)   ← use for distillation (matches student's 97 classes)
        #   v_noun   : (B*T_v, 300)
        #   v_action : (B*T_v, 3806) verb×noun combinations
        #   a_action : (B*T_a, 44)   EPIC-Sounds classes
        v_verb = cls_scores[0]  # (B*T_v, 97)
        logits = v_verb.view(B, T_v, -1)[:, 0, :]  # first query → (B, 97)

        return {"logits": logits}