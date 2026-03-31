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

#{num_class, visual_input_dim, audio_input_dim, feat_dropout, seq_dropout, d_model, feedforward_scale, nhead, num_layers, enc_dropout, model_modality, data_modality, num_feats, include_verb_noun, apply_feature_pooling, num_gpus}

try:
    from external.TIM.recognition.time_interval_machine.models.build import build_model  # type: ignore
except Exception:
    build_model = None


class TIMTeacher(nn.Module):
    def __init__(self, cfg: dict, ckpt_path: str | None = None, device: str = "cpu"):
        super().__init__()
        self.num_classes = cfg.get("num_classes", 97) if isinstance(cfg, dict) else 97
        self._model = None
        self._swl_override = None  # hook for smoke-test monkey-patching

        if build_model is not None:
            try:
                self._model, _ = build_model(cfg)
                if ckpt_path is not None:
                    sd = torch.load(ckpt_path, map_location=device)
                    state = sd.get("state_dict", sd)
                    self._model.load_state_dict(state, strict=False)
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
            teacher_inputs: dict produced by the dataloader (e.g. video_features, audio_features).
        Returns:
            dict with "logits" key → (B, num_classes)
        """
        # Smoke-test override: return pre-computed logits from another teacher
        if self._swl_override is not None:
            logits = self._swl_override
            self._swl_override = None
            return {"logits": logits}

        if self._model is None or teacher_inputs is None:
            B = 1
            if teacher_inputs:
                B = next(iter(teacher_inputs.values())).shape[0]
            return {"logits": torch.randn(B, self.num_classes)}

        out = self._model(teacher_inputs)
        if isinstance(out, dict):
            logits = out.get("logits", out.get("verb_logits", next(iter(out.values()))))
        elif isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out
        return {"logits": logits}