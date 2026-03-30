"""
utils/ckpt.py
Checkpoint save / load helpers.
Fixed: torch.load uses map_location and weights_only=True (PyTorch >= 2.0 safe),
       save includes optimizer state and step metadata.
"""

import os
import torch
import torch.nn as nn
from typing import Optional, Dict, Any


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    epoch: int,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save a full training checkpoint.

    Args:
        path      : file path (e.g. "checkpoints/stage1_step100.pt")
        model     : nn.Module to save
        optimizer : optimizer whose state to save
        step      : current global step
        epoch     : current epoch
        extra     : any additional metadata dict (losses, configs, …)
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step":  step,
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[ckpt] Saved → {path}  (step={step}, epoch={epoch})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load a checkpoint into model (and optionally optimizer).

    Returns the full checkpoint dict so callers can read step/epoch/extras.
    FIX: uses map_location=device and weights_only=True to avoid pickle exploits.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        # weights_only not supported on older PyTorch (< 1.13)
        ckpt = torch.load(path, map_location=device)

    # Handle both bare state-dicts and wrapped checkpoints
    sd = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    if missing:
        print(f"[ckpt] Missing keys  ({len(missing)}): {missing[:5]}{'…' if len(missing)>5 else ''}")
    if unexpected:
        print(f"[ckpt] Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'…' if len(unexpected)>5 else ''}")

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    step  = ckpt.get("step",  0)
    epoch = ckpt.get("epoch", 0)
    print(f"[ckpt] Loaded ← {path}  (step={step}, epoch={epoch})")
    return ckpt


def resume_or_init(
    path: Optional[str],
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    If path exists, load it; otherwise return empty metadata dict.
    Useful for resumable training loops.
    """
    if path and os.path.isfile(path):
        return load_checkpoint(path, model, optimizer, device=device, strict=False)
    print(f"[ckpt] No checkpoint found at '{path}' — starting from scratch.")
    return {"step": 0, "epoch": 0}
