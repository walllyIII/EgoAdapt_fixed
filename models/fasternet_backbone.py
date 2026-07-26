"""
models/fasternet_backbone.py
Adapter around the OFFICIAL FasterNet (Chen et al., CVPR 2023) so the AR vision
student can be initialised from ImageNet-1k pretrained weights.

Why an adapter instead of loading weights into models/encoders.py:VisionEncoder
──────────────────────────────────────────────────────────────────────────────
``VisionEncoder`` is FasterNet-*inspired*, not FasterNet. It differs from every
official variant in both geometry and key naming, so NO official tensor can load
into it:

    ours (VisionEncoder)          official FasterNet-T0
    ────────────────────          ─────────────────────
    embed width      32           embed_dim        40
    depths  (1,2,2,1)             depths   (1,2,8,2)
    expand           4            mlp_ratio         2
    act           ReLU            act_layer      GELU
    key  embed.0.weight           key  patch_embed.proj.weight
    key  stage1.2.pconv.conv.…    key  stages.0.blocks.0.spatial_mixing.partial_conv3.…

Pointing ``model.pretrained_vision`` at an official checkpoint therefore matches
0 tensors and leaves the encoder random (train_all.py prints a warning saying so).
Using the real architecture is also strictly MORE paper-faithful: the paper's AR
backbone IS FasterNet.

Cost: FasterNet-T0 is reported at 3.9M params / 0.34G FLOPs @224, against this
repo's VisionEncoder at 1.1M params / 0.179 GMACs. Whether that is a compute
increase or roughly neutral depends on the FLOPs-vs-MACs convention in the FasterNet
paper — do NOT assume. Measure both under this repo's own counter:
    python verify_fasternet.py --ckpt <path>
and compare against the AR GMACs budget the efficiency table reports.

Setup
─────
    git clone https://github.com/JierunChen/FasterNet external/FasterNet
    # then download an ImageNet checkpoint from the repo's Releases page, e.g.
    #   fasternet_t0-epoch.281-val_acc1.71.9180.pth   (71.9% top-1, 3.9M, 0.34G)
    python verify_fasternet.py --ckpt model_ckpt/fasternet_t0-....pth

Then in the config:
    model:
      vision_backbone:   fasternet_t0
      pretrained_vision: /abs/path/to/fasternet_t0-....pth

TSM is injected into every block's residual branch exactly as in this repo's own
FasterNetBlock, so the temporal fix and the pretrained init compose.
"""

from typing import Optional

import torch
import torch.nn as nn

from .temporal_shift import TemporalShift, set_n_segment

# Official implementation, expected as a sibling clone (mirrors how
# models/teachers/tim_teacher.py imports TIM from external/TIM).
#
# The underlying exception is KEPT, not discarded: a missing clone and a missing
# dependency (upstream needs `timm` for DropPath/to_2tuple/trunc_normal_) both surface
# here, and reporting "not found" for either sends you looking in the wrong place.
_OfficialFasterNet = None
_IMPORT_ERROR: Optional[BaseException] = None
try:
    from external.FasterNet.models.fasternet import FasterNet as _OfficialFasterNet
except Exception as _e:  # pragma: no cover - depends on an external clone
    _IMPORT_ERROR = _e


# Official ImageNet configs, transcribed from the upstream cfg/*.yaml. Only the
# architecture-defining fields matter here; training-only fields are irrelevant for
# loading weights. feature_dim=1280 is the width of avgpool_pre_head's output, which
# is what this adapter taps.
FASTERNET_CFGS = {
    "fasternet_t0": dict(embed_dim=40,  depths=(1, 2, 8, 2), mlp_ratio=2.0,
                         act_layer="GELU", drop_path_rate=0.0),
    "fasternet_t1": dict(embed_dim=64,  depths=(1, 2, 8, 2), mlp_ratio=2.0,
                         act_layer="GELU", drop_path_rate=0.02),
    "fasternet_t2": dict(embed_dim=96,  depths=(1, 2, 8, 2), mlp_ratio=2.0,
                         act_layer="RELU", drop_path_rate=0.05),
    "fasternet_s":  dict(embed_dim=128, depths=(1, 2, 13, 2), mlp_ratio=2.0,
                         act_layer="RELU", drop_path_rate=0.03),
}

_FEATURE_DIM = 1280   # FasterNet's avgpool_pre_head output width (all variants)


def _strip_prefixes(sd: dict) -> dict:
    """Normalise checkpoint keys.

    The released checkpoints are PyTorch-Lightning artefacts, so tensors are stored
    under a ``model.`` prefix; DDP training adds ``module.``. Strip both so the keys
    line up with a bare FasterNet state_dict.
    """
    for pfx in ("module.", "model."):
        if all(k.startswith(pfx) for k in sd):
            sd = {k[len(pfx):]: v for k, v in sd.items()}
    return sd


def inject_tsm(model: nn.Module, fold_div: int = 8) -> int:
    """Put a TemporalShift at the head of every FasterNet block's residual branch.

    FasterNet's MLPBlock computes ``x + drop_path(mlp(spatial_mixing(x)))``. Wrapping
    ``spatial_mixing`` puts the shift inside the residual branch and leaves the
    identity path's spatial features intact — the 'residual shift' placement the TSM
    paper (§4.1) found superior to shifting the block input in place. Identical to
    where TSM sits in this repo's own FasterNetBlock.

    Returns the number of blocks modified (0 means the injection silently did nothing
    — treat that as a hard failure, not a warning).
    """
    n = 0
    for module in model.modules():
        inner = getattr(module, "spatial_mixing", None)
        if inner is not None and not isinstance(inner, nn.Sequential):
            module.spatial_mixing = nn.Sequential(TemporalShift(fold_div=fold_div), inner)
            n += 1
    return n


class FasterNetBackbone(nn.Module):
    """Official FasterNet trunk exposed with VisionEncoder's interface.

    ``forward(x, n_segment=None) -> (B, d)`` — a drop-in replacement for
    ``VisionEncoder``, so nothing downstream in phi / the training stages / evaluate.py
    needs to change.

    Args:
        variant:    key into FASTERNET_CFGS.
        d:          output token width (phi's model.d).
        tsm:        inject TemporalShift into every block's residual branch.
        keep_head:  keep the 1000-class ImageNet head. Off for training (it would add
                    ~1.3M unused parameters to the optimizer); on for verification, so
                    the ImageNet accuracy of the loaded weights can be checked.
    """

    def __init__(
        self,
        variant: str = "fasternet_t0",
        d: int = 256,
        tsm: bool = False,
        tsm_fold_div: int = 8,
        keep_head: bool = False,
    ):
        super().__init__()
        if _OfficialFasterNet is None:
            hint = (
                "    git clone https://github.com/JierunChen/FasterNet external/FasterNet"
                if isinstance(_IMPORT_ERROR, (ImportError, ModuleNotFoundError))
                and "external" in str(_IMPORT_ERROR)
                else "    pip install timm    # upstream needs it for DropPath/to_2tuple/trunc_normal_"
            )
            raise ImportError(
                f"Could not import external.FasterNet.models.fasternet.FasterNet.\n"
                f"  underlying error: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}\n"
                f"  likely fix:\n{hint}"
            ) from _IMPORT_ERROR
        if variant not in FASTERNET_CFGS:
            raise ValueError(f"Unknown FasterNet variant {variant!r}; "
                             f"choose from {sorted(FASTERNET_CFGS)}")

        self.variant = variant
        self.tsm     = tsm
        self.net = _OfficialFasterNet(
            in_chans=3, num_classes=1000, feature_dim=_FEATURE_DIM,
            **FASTERNET_CFGS[variant],
        )
        self.keep_head = keep_head
        if not keep_head:
            # forward() taps avgpool_pre_head and never reaches the 1000-class head,
            # so leaving it allocated would put 1280x1000 = 1.28M dead parameters
            # (a third of T0's 3.9M) into phi, the optimizer state and every
            # checkpoint. Drop it.
            self.net.head = nn.Identity()
        # Project FasterNet's 1280-d pooled feature to phi's token width. Randomly
        # initialised — it is the only new tensor in the visual path.
        self.proj = nn.Linear(_FEATURE_DIM, d)

        if tsm:
            n = inject_tsm(self.net, fold_div=tsm_fold_div)
            if n == 0:
                raise RuntimeError(
                    "TSM injection matched 0 blocks — upstream FasterNet no longer "
                    "exposes 'spatial_mixing'. Fix inject_tsm() before training; "
                    "silently running without TSM would reintroduce the "
                    "permutation-invariance bug."
                )
            self._n_tsm = n

    def load_pretrained(self, ckpt_path: str, device: str = "cpu", verbose: bool = True) -> dict:
        """Load an official ImageNet checkpoint into the trunk.

        Returns a report dict. Raises if nothing matched — a silent 0-key load is the
        exact failure mode this whole module exists to prevent.
        """
        raw = torch.load(ckpt_path, map_location=device)
        sd  = raw.get("state_dict", raw.get("model", raw))
        sd  = _strip_prefixes(sd)
        if not self.keep_head:
            sd = {k: v for k, v in sd.items() if not k.startswith("head.")}

        # TSM wrapping renames spatial_mixing.partial_conv3 → spatial_mixing.1.partial_conv3.
        # Remap so pretrained weights still land on the wrapped conv.
        if self.tsm:
            sd = {k.replace("spatial_mixing.partial_conv3",
                            "spatial_mixing.1.partial_conv3"): v for k, v in sd.items()}

        target  = self.net.state_dict()
        matched = {k: v for k, v in sd.items()
                   if k in target and target[k].shape == v.shape}
        mismatched = {k: (tuple(v.shape), tuple(target[k].shape))
                      for k, v in sd.items() if k in target and target[k].shape != v.shape}
        incompat = self.net.load_state_dict(matched, strict=False)

        report = {
            "ckpt": ckpt_path,
            "n_ckpt": len(sd), "n_target": len(target), "n_matched": len(matched),
            "n_missing": len(incompat.missing_keys),
            "mismatched_shapes": mismatched,
            "unmatched_ckpt_keys": sorted(set(sd) - set(matched))[:10],
        }
        if verbose:
            print(f"[FasterNet] {self.variant} ← {ckpt_path}")
            print(f"[FasterNet]   matched {report['n_matched']}/{report['n_target']} "
                  f"target tensors ({report['n_missing']} still random)")
            if mismatched:
                print(f"[FasterNet]   SHAPE MISMATCH on {len(mismatched)}: "
                      f"{list(mismatched.items())[:3]}")
            if report["unmatched_ckpt_keys"]:
                print(f"[FasterNet]   unused ckpt keys (first 10): "
                      f"{report['unmatched_ckpt_keys']}")
        if report["n_matched"] == 0:
            raise RuntimeError(
                f"0 tensors matched from {ckpt_path}. The checkpoint does not "
                f"correspond to variant={self.variant!r}, or upstream key names "
                f"changed. Refusing to train on a silently-random backbone."
            )
        return report

    def forward(self, x: torch.Tensor, n_segment: Optional[int] = None) -> torch.Tensor:
        if self.tsm:
            set_n_segment(self, n_segment)
        h = self.net.patch_embed(x)
        h = self.net.stages(h)
        h = self.net.avgpool_pre_head(h)     # (B, 1280, 1, 1)
        return self.proj(torch.flatten(h, 1))  # (B, d)

    @torch.no_grad()
    def imagenet_logits(self, x: torch.Tensor) -> torch.Tensor:
        """1000-class ImageNet logits — only for verifying a loaded checkpoint."""
        if not self.keep_head:
            raise RuntimeError("build with keep_head=True to use the ImageNet head")
        h = self.net.avgpool_pre_head(self.net.stages(self.net.patch_embed(x)))
        return self.net.head(torch.flatten(h, 1))
