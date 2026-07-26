"""
utils/frame_gating.py
Keyframe gating shared by AR training (Stage 2 / Stage 3) and evaluation.

Both must run the visual encoder on EXACTLY the frames the policy keeps. Two reasons:

  * Honesty — utils/efficiency.py bills AR as if only the kept frames are encoded
    (``frames_v = frames_fuse = T · frame_util``; audio is billed at full T because
    "audio previewing" genuinely reads every frame). Encoding all T and merely
    down-weighting the dropped ones measures accuracy the reported GMACs never paid for.

  * Accuracy — with TSM, encoding all T lets a DROPPED frame leak into a kept frame's
    features through the temporal shift, so a model trained that way sees a different
    feature distribution than it meets at inference (measured: ~7% relative difference
    in feature magnitude; exactly 0 when model.tsm is false).

Living in one module is deliberate: train and eval computing the gate even slightly
differently is a silent accuracy bug, not a crash.

Gradient note. Compaction is a discrete selection, so training must call the policy with
``hard=True`` to get PyTorch's straight-through Gumbel (one-hot forward, soft gradient
backward). ``pool_w`` below reuses those mask values as the pooling weights, so ∂L/∂mask
still reaches the policy for every KEPT frame. Dropped frames contribute no term to the
loss and therefore receive no gradient — the policy learns to re-weight and drop frames
directly, and discovers frames worth adding back through the Gumbel sampling noise across
steps (tau anneals from 1.0, so early training explores subsets broadly). This is the
standard trade for gating that actually skips computation.
"""

from typing import Optional, Tuple

import torch


def compact_kept_frames(
    frame_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pack each sample's KEPT frame indices.

    Args:
        frame_mask: (B, T) keep mask. Values >0.5 count as kept, so this works for
                    hard 0/1 masks and for straight-through masks alike.
    Returns:
        idx   : (B, K) frame indices in temporal order, right-padded with the sample's
                last kept index (K = max kept count in the batch).
        valid : (B, K) bool, True where idx refers to a genuinely kept frame.
        eff   : (B, T) the EFFECTIVE mask after the all-dropped fallback — what the
                efficiency accounting must be charged for.

    A row that keeps zero frames falls back to keeping all T (matching
    TemporalKeyframeHead's guard). ``eff`` reflects that fallback, so it is billed
    rather than hidden.
    """
    B, T = frame_mask.shape
    eff = frame_mask
    all_dropped = eff.sum(dim=1) < 0.5
    if bool(all_dropped.any()):
        eff = torch.where(all_dropped.unsqueeze(1), torch.ones_like(eff), eff)

    keep   = eff > 0.5
    counts = keep.sum(dim=1)                        # (B,)
    K      = int(counts.max().item())

    # Stable descending sort of the boolean keeps the kept positions in temporal
    # order and packs them into columns 0..count-1.
    order = torch.argsort(keep.float(), dim=1, descending=True, stable=True)
    idx   = order[:, :K]
    valid = torch.arange(K, device=frame_mask.device).unsqueeze(0) < counts.unsqueeze(1)
    # Padded columns must still index in range; point them at the last kept frame
    # (their outputs are discarded by `valid`).
    last  = idx.gather(1, (counts - 1).clamp(min=0).unsqueeze(1)).expand(-1, K)
    idx   = torch.where(valid, idx, last)
    return idx, valid, eff


def gated_phi_forward(
    phi,
    I_seq: torch.Tensor,            # (B, T, ...) visual input
    B_seq: torch.Tensor,            # (B, T, T_b, D_b) behavior input
    z_audio: torch.Tensor,          # (B, T, d) already-encoded per-frame audio
    frame_mask: torch.Tensor,       # (B, T) keep mask (straight-through in training)
    use_behavior: bool = True,
    phi_no_grad: bool = False,      # True in Stage 2, where phi is frozen
) -> dict:
    """Encode + fuse ONLY the frames the policy keeps.

    ``z_audio`` is passed in rather than recomputed because the AR policy has already
    consumed it (audio previewing reads every frame); re-encoding would double-count
    the one modality that is legitimately billed at full T.

    Returns:
        logits      : (B, K, C)     per-kept-frame verb logits
        logits_noun : (B, K, C_n)   or None
        z_ar        : (B, K, 2d)    live-modality tokens for the temporal recognizer
        pool_w      : (B, K, 1)     pooling weights carrying the policy's gradient
        eff_mask    : (B, T)        effective keep mask, for utilisation reporting
    """
    B, T = frame_mask.shape
    with torch.no_grad():
        idx, valid, eff_mask = compact_kept_frames(frame_mask.detach())
    K = idx.shape[1]

    gidx  = idx.unsqueeze(-1)
    I_k   = I_seq.gather(1, gidx.view(B, K, *([1] * (I_seq.dim() - 2)))
                         .expand(-1, -1, *I_seq.shape[2:]))
    z_a_k = z_audio.gather(1, gidx.expand(-1, -1, z_audio.shape[-1]))

    ctx = torch.no_grad() if phi_no_grad else torch.enable_grad()
    with ctx:
        # n_segment=K → TSM shifts across the COMPACTED subsequence, i.e. each kept
        # frame sees its kept neighbours, which is what an implementation that skips
        # the dropped frames would actually compute.
        z_v_k = phi.encode_vision(I_k.reshape(B * K, *I_k.shape[2:]), n_segment=K)
        z_b_k = None
        if use_behavior:
            B_k   = B_seq.gather(1, gidx.view(B, K, 1, 1).expand(-1, -1, *B_seq.shape[2:]))
            z_b_k = phi.encode_behavior(B_k.reshape(B * K, *B_k.shape[2:]))
        fo = phi.fuse(z_v_k, z_a_k.reshape(B * K, -1), z_b_k)

    # Straight-through pooling weights: 1.0 forward on kept frames, but differentiable
    # w.r.t. the policy's mask. Padding columns are zeroed by `valid`.
    pool_w = frame_mask.gather(1, idx) * valid.to(frame_mask.dtype)
    out = {
        "logits":      fo["logits"].reshape(B, K, -1),
        "logits_noun": (fo["logits_noun"].reshape(B, K, -1)
                        if fo.get("logits_noun") is not None else None),
        "z_ar":        fo["z_ar"].reshape(B, K, -1),
        "pool_w":      pool_w.unsqueeze(-1),
        "eff_mask":    eff_mask,
    }
    # Stage-3 feature distillation projects z_phi into the teacher's space; carry it
    # through so L_phi can align the GATED representation (the one that ships) rather
    # than a full-sequence one the model never uses at inference.
    if "z_align" in fo:
        out["z_align"] = fo["z_align"].reshape(B, K, -1)
    return out


def mask_pool(x: torch.Tensor, pool_w: torch.Tensor) -> torch.Tensor:
    """Weighted mean over the frame axis: (B, K, C) x (B, K, 1) → (B, C)."""
    return (x * pool_w).sum(dim=1) / (pool_w.sum(dim=1) + 1e-6)
