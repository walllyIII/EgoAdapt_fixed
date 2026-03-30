"""
models/teachers/tim_teacher.py
Wrapper around the TIM model for Action Recognition teacher.
Fixed: corrected checkpoint loading (map_location kwarg), safe attribute access,
       graceful fallback when TIM is not installed.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class TIMTeacher(nn.Module):
    """
    Thin wrapper that loads a TIM checkpoint and exposes a forward() method
    compatible with EgoAdapt's train_step.

    If the external TIM package is not installed, the teacher returns random
    logits so the rest of the pipeline can still be tested.

    Args:
        cfg        : dict with at least {"num_classes": int}
        ckpt_path  : path to a pre-trained TIM checkpoint (.pth / .pt)
        device     : "cuda" or "cpu"
    """

    def __init__(
        self,
        cfg: dict,
        ckpt_path: Optional[str] = None,
        device: str = "cpu",
    ):
        super().__init__()
        self.num_classes = cfg.get("num_classes", 97)
        self.device_str  = device
        self._model: Optional[nn.Module] = None

        try:
            from TIM.model.tim import TIM  # external submodule
            self._model = TIM(cfg)
            if ckpt_path is not None:
                state = torch.load(
                    ckpt_path,
                    map_location=device,   # FIX: was missing map_location
                    weights_only=True,     # safer default for PyTorch ≥ 2.0
                )
                # Handle both bare state-dicts and checkpoint dicts
                sd = state.get("model_state_dict", state.get("state_dict", state))
                self._model.load_state_dict(sd, strict=False)
            self._model.to(device)
            self._model.eval()
        except ImportError:
            print(
                "[TIMTeacher] WARNING: TIM package not found. "
                "Install it via: pip install -e external/TIM\n"
                "Falling back to random logits for testing."
            )

    @torch.no_grad()
    def forward(self, teacher_inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Args:
            teacher_inputs: dict produced by your EPIC dataloader,
                            expected to contain the keys TIM needs
                            (e.g. "video_features", "audio_features", "labels").
        Returns:
            dict with "logits" key → (B, num_classes)
        """
        if self._model is None:
            # Fallback: random logits so pipeline doesn't crash
            B = next(iter(teacher_inputs.values())).shape[0]
            logits = torch.randn(B, self.num_classes)
            return {"logits": logits}

        out = self._model(teacher_inputs)
        # Normalise output: TIM may return a tuple or dict
        if isinstance(out, dict):
            logits = out.get("logits", out.get("verb_logits", list(out.values())[0]))
        elif isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out
        return {"logits": logits}
