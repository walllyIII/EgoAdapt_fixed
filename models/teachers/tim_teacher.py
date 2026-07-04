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
        # Must match EPICKitchensDataset._MAX_TIM_FEATS — no weights depend on this
        # value (all weight shapes are num_feats-independent), so the checkpoint
        # loads correctly regardless of what it was originally trained with.
        num_feats=50,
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
        # Dim of the feature embedding returned under "z" (for feature distillation).
        # None when no real TIM model is available → caller must disable the
        # feature-alignment term rather than silently fake it.
        self.feature_dim = None

        if build_model is not None:
            try:
                args = _dict_to_args(cfg)
                self._model, _ = build_model(args)
                if ckpt_path is not None:
                    sd = torch.load(ckpt_path, map_location=device)
                    state = sd.get("state_dict", sd)
                    incompat = self._model.load_state_dict(state, strict=False)
                    missing    = list(getattr(incompat, "missing_keys", []) or [])
                    unexpected = list(getattr(incompat, "unexpected_keys", []) or [])
                    print(f"[TIMTeacher] Loaded checkpoint {ckpt_path} "
                          f"(missing={len(missing)}, unexpected={len(unexpected)})")
                    # If the feature embedder weights failed to load (e.g. a
                    # visual_input_dim / audio_input_dim mismatch with the checkpoint),
                    # the teacher is partly randomly initialised and distillation
                    # silently degrades to KD-on-noise. Surface this loudly.
                    emb_missing = [k for k in missing
                                   if "embedder" in k or "feature_encoding" in k]
                    if emb_missing:
                        print("[TIMTeacher][WARNING] feature-encoding weights did NOT "
                              f"load ({len(emb_missing)}, e.g. {emb_missing[:3]}). The "
                              "teacher is partially random — verify visual_input_dim="
                              f"{args.visual_input_dim} / audio_input_dim="
                              f"{args.audio_input_dim} match the checkpoint. KD quality "
                              "will be severely degraded.")
                    # The classification head ('cls_head') produces the DISTILLATION
                    # TARGET logits. If its weights are missing (a num_class mismatch
                    # with the checkpoint → strict=False silently drops them), the
                    # teacher emits RANDOM logits while the encoder/features still load
                    # — so feature-alignment (z) looks healthy but KD trains the student
                    # onto noise with no other warning, silently capping student
                    # accuracy. This is the #1 thing to rule out when the distilled
                    # student plateaus near the class prior. Confirm with evaluate_tim.py.
                    head_missing = [k for k in missing if "cls_head" in k]
                    if head_missing:
                        print("[TIMTeacher][WARNING] classification-head weights did NOT "
                              f"load ({len(head_missing)}, e.g. {head_missing[:3]}). The "
                              "teacher's LOGITS ARE RANDOM — KD is distilling the student "
                              "onto noise. Verify num_class="
                              f"{getattr(args, 'num_class', '?')} matches the checkpoint, "
                              "then run evaluate_tim.py (teacher top-1 should be >> chance).")
                self._model.eval()
                # Encoder works at width 2*d_model (audio+visual streams concatenated),
                # which is the dim of the features returned by forward_encoder.
                self.feature_dim = 2 * int(getattr(self._model, "d_model", 512))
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

        # Normalise to (B, N, D) — N is the feature window size (e.g. 32 clips).
        # (B, D) inputs from older code paths get an N=1 dim added for compatibility.
        def _to_BND(t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 2:   # (B, D) — legacy single-feature path
                return t.unsqueeze(1)
            if t.dim() == 4:   # (B, 1, 1, D) — stale audio shape
                return t.reshape(t.shape[0], -1, t.shape[-1])
            return t           # already (B, N, D)

        device = next(self._model.parameters()).device
        v = _to_BND(v).to(device)   # (B, N, D_v)
        a = _to_BND(a).to(device)   # (B, N, D_a)
        B, N_v, D_v = v.shape
        N_a, D_a    = a.shape[1], a.shape[-1]

        # Align feature dims to TIM's expected input dims (pad or truncate)
        vis_dim = self._model.visual_input_dim
        aud_dim = self._model.audio_input_dim
        if D_v != vis_dim:
            v = torch.nn.functional.pad(v, (0, vis_dim - D_v)) if D_v < vis_dim else v[..., :vis_dim]
        if D_a != aud_dim:
            a = torch.nn.functional.pad(a, (0, aud_dim - D_a)) if D_a < aud_dim else a[..., :aud_dim]

        # Step 1: build time encodings.
        # Layout: [N_v vis-context | N_a aud-context | 1 vis-query | 1 aud-query]
        # T_query=1 always — we classify exactly one action interval per sample.
        T_query = 1
        T_total = N_v + N_a + 2 * T_query
        times   = torch.zeros(B, T_total, 2, device=device)

        # Per-clip context time intervals (real timestamps from the feature window)
        feat_times = teacher_inputs.get("feat_times")   # (B, N, 2) or None
        if feat_times is not None:
            ft = feat_times.to(device)                  # (B, N, 2)
            times[:, :N_v, :]      = ft                 # visual context clips
            times[:, N_v:N_v+N_a, :] = ft              # audio context clips (same clips)
        else:
            times[:, :N_v+N_a, 1] = 1.0                # fallback: full-video interval

        # Action query interval — tells TIM which event to classify
        t_start = teacher_inputs.get("t_start")
        t_end   = teacher_inputs.get("t_end")
        if t_start is not None and t_end is not None:
            t0 = t_start.to(device).float().view(B, 1)
            t1 = t_end.to(device).float().view(B, 1)
            times[:, N_v+N_a,   0] = t0[:, 0]          # vis query start
            times[:, N_v+N_a,   1] = t1[:, 0]          # vis query end
            times[:, N_v+N_a+1, 0] = t0[:, 0]          # aud query start
            times[:, N_v+N_a+1, 1] = t1[:, 0]          # aud query end
        else:
            times[:, N_v+N_a:, 1] = 1.0

        time_encodings = self._model(times, "time_mlp")     # (B, T_total, d_model)

        # Step 2: encoder forward.
        # Pass T_query=1 explicitly so TIM outputs exactly one classification per sample.
        # v/a shape (B, N, D) provides N context clips; T_query=1 requests one output.
        # forward_encoder returns (cls_scores, encoded_context_features); the second
        # element is the teacher's representation we distill the student onto.
        cls_scores, feats = self._model([v, a], "encoder", time_encodings, T_query, T_query)
        # cls_scores = (v_verb, v_noun, v_action, a_action)
        #   v_verb : (B*T_query, 97)  ← verb logits for distillation
        v_verb = cls_scores[0]                              # (B*1, 97)
        logits = v_verb.view(B, T_query, -1)[:, 0, :]      # (B, 97)

        out = {"logits": logits}

        # TIM also predicts noun logits (cls_scores[1]) when the checkpoint includes
        # the noun head (include_verb_noun=True). Expose them so the student's noun
        # head can be distilled too — otherwise it trains on hard-label CE only.
        v_noun = cls_scores[1] if len(cls_scores) > 1 else None
        if v_noun is not None:
            out["logits_noun"] = v_noun.view(B, T_query, -1)[:, 0, :]   # (B, n_noun)

        # Pool the per-clip context tokens into a single (B, 2*d_model) embedding —
        # the teacher feature target for Cross-Modal Feature Distillation.
        out["z"] = feats.mean(dim=1)                       # (B, 2*d_model)

        return out