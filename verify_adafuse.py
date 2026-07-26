"""
verify_adafuse.py
Correctness checks for the ASL/BA visual-path ladder (model.ab_temporal).

Run this before any training run that touches models/adafuse.py or the ASL/BA
sequence path::

    python verify_adafuse.py
    python verify_adafuse.py --device cuda --T 8 --B 2

Every check here guards a failure mode that is SILENT — none of them crash a training
run, they just produce wrong numbers:

  1. ``none`` must reproduce the old per-frame path.  The Stage-2/eval refactor
     replaced a ``for t in range(T)`` loop with one batched (B*T) call. If the fold
     layout were wrong (batch-major instead of time-major) the features would still
     have the right shape and training would still converge — to the wrong thing.
  2. An attached-but-disabled controller must change nothing.  Otherwise the "none"
     and "tsm" rungs of the ladder are contaminated by the presence of the module.
  3. The controller must stay OUT of phi's state_dict.  If it leaked in, phi's
     checkpoints would silently gain/lose tensors across configs, and Stage-2's DDP
     assumptions (phi frozen and unwrapped) would break.
  4. Gradient must reach the channel policy while phi stays frozen.  This is the whole
     mechanism; if the graph were cut the policy would train on the reuse incentive
     alone and drive keep_ratio to 0.
  5. ``hard=True`` must produce discrete decisions, and frame 0 must always keep.
     A soft blend at eval would report accuracy no sparse implementation can deliver.
  6. The reported MAC share must be in a physically sensible range.
"""

import argparse
import sys

import torch

from models.encoders import VisionEncoder, FasterNetBlock
from models.adafuse import AdaFuseController
from utils.efficiency import adafuse_gated_mac_share

_FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))
    if not ok:
        _FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--img", type=int, default=64, help="input resolution (64 keeps it fast)")
    ap.add_argument("--d", type=int, default=32)
    args = ap.parse_args()

    dev = args.device
    torch.manual_seed(0)
    B, T = args.B, args.T
    x_seq = torch.randn(B, T, 3, args.img, args.img, device=dev)
    x_flat = x_seq.reshape(B * T, 3, args.img, args.img)

    print(f"\nverify_adafuse — device={dev}  B={B} T={T} img={args.img} d={args.d}")

    # ── 1. batched (B*T) == per-frame loop, with the shift disabled ────────────
    print("\n1. sequence refactor (ab_temporal='none')")
    enc = VisionEncoder(in_channels=3, d=args.d, tsm=True).to(dev).eval()
    with torch.no_grad():
        z_loop = torch.stack([enc(x_seq[:, t]) for t in range(T)], dim=1)   # (B, T, d)
        z_flat = enc(x_flat, n_segment=None).reshape(B, T, -1)
    diff = (z_loop - z_flat).abs().max().item()
    check("batched == per-frame loop", diff < 1e-5, f"max|diff| = {diff:.3e}")

    # Layout guard: with TSM ON the batched call must differ from the loop, and it must
    # differ because of TIME order — shuffling frames within a clip has to change it.
    with torch.no_grad():
        z_tsm = enc(x_flat, n_segment=T).reshape(B, T, -1)
        perm = torch.randperm(T)
        z_tsm_perm = enc(x_seq[:, perm].reshape(B * T, 3, args.img, args.img),
                         n_segment=T).reshape(B, T, -1)
    check("TSM actually engages at n_segment=T",
          (z_tsm - z_flat).abs().max().item() > 1e-5)
    check("TSM is order-sensitive (fold is time-major)",
          (z_tsm[:, perm] - z_tsm_perm).abs().max().item() > 1e-5)

    # ── 2/3. attach the controller ────────────────────────────────────────────
    print("\n2. controller attachment")
    n_blocks = len([m for m in enc.modules() if isinstance(m, FasterNetBlock)])
    ctrl = AdaFuseController.attach(enc, blocks="all").to(dev)
    check("one policy per block", len(ctrl.policies) == n_blocks,
          f"{len(ctrl.policies)} policies / {n_blocks} blocks")

    sd_keys = set(enc.state_dict().keys())
    leaked = [k for k in sd_keys if "adafuse" in k or "policies" in k]
    check("controller stays out of the encoder state_dict", not leaked,
          f"leaked: {leaked[:3]}" if leaked else "")

    with torch.no_grad():
        ctrl.set_state(enabled=False)
        z_off = enc(x_flat, n_segment=T).reshape(B, T, -1)
    check("disabled controller is a no-op",
          (z_off - z_tsm).abs().max().item() == 0.0)

    # ── 4. gradient reaches the policy, phi stays frozen ──────────────────────
    print("\n3. gradient path (ab_temporal='adafuse')")
    for p in enc.parameters():
        p.requires_grad_(False)
    ctrl.set_state(tau=0.67, hard=True, enabled=True)
    enc.eval()
    z = enc(x_flat, n_segment=T)
    z.sum().backward()
    n_with_grad = sum(1 for p in ctrl.parameters() if p.grad is not None
                      and p.grad.abs().sum() > 0)
    check("gradient reaches the channel policies", n_with_grad > 0,
          f"{n_with_grad}/{len(list(ctrl.parameters()))} tensors with non-zero grad")
    check("phi receives no gradient",
          all(p.grad is None for p in enc.parameters()))

    # ── 5. discreteness + frame-0 keep ────────────────────────────────────────
    print("\n4. decision semantics")
    ctrl.zero_grad(set_to_none=True)
    with torch.no_grad():
        enc(x_flat, n_segment=T)
    keep = ctrl.keep_ratio().item()
    check("keep_ratio in [0, 1]", 0.0 <= keep <= 1.0, f"keep_ratio = {keep:.3f}")
    check("keep-biased init (starts near the plain encoder)", keep > 0.9,
          f"keep_ratio = {keep:.3f}")

    # Probe one block directly for discreteness and the frame-0 rule.
    blk = ctrl._gated_blocks[0]
    C = blk.channels
    h = torch.randn(B * T, C, 8, 8, device=dev)
    xin = torch.randn(B * T, C, 8, 8, device=dev)
    with torch.no_grad():
        ctrl.begin_forward(T)
        ctrl.set_state(hard=True, enabled=True)
        fused = ctrl.fuse(0, xin, h)
    f0 = fused.view(B, T, C, 8, 8)[:, 0]
    check("frame 0 is always kept (no history to reuse)",
          (f0 - h.view(B, T, C, 8, 8)[:, 0]).abs().max().item() < 1e-6)
    # With hard=True every fused voxel is either this frame's value or the previous
    # fused one — never a blend.
    hv = h.view(B, T, C, 8, 8)
    fv = fused.view(B, T, C, 8, 8)
    is_keep  = (fv[:, 1] - hv[:, 1]).abs() < 1e-6
    is_reuse = (fv[:, 1] - fv[:, 0]).abs() < 1e-6
    check("hard=True gives discrete keep/reuse (no blending)",
          bool((is_keep | is_reuse).all()))

    # ── 6. MAC accounting ─────────────────────────────────────────────────────
    print("\n5. efficiency accounting")
    ctrl.set_state(enabled=False)
    share = adafuse_gated_mac_share(enc, x_flat[:1], ctrl)
    # pw_prj is one of the two 1x1 convolutions that dominate a FasterNetBlock, and the
    # blocks dominate the encoder — so the gated share should land near 0.4-0.5. Well
    # outside that means the wrong convolutions were hooked.
    check("gated MAC share is physically plausible", 0.25 < share < 0.60,
          f"share = {share:.3f}  (saving at keep=0.6 would be {share*0.4*100:.1f}%)")

    # ── 7. config validation must be loud ─────────────────────────────────────
    print("\n6. config validation")
    from models.adafuse import build_adafuse

    class _M:  # minimal stand-in for cfg.model
        pass

    class _C:
        pass

    cfg = _C(); cfg.model = _M()
    cfg.model.ab_temporal = "tsm"; cfg.model.tsm = False
    try:
        build_adafuse(cfg, None)
        check("ab_temporal='tsm' with model.tsm=false raises", False,
              "it returned instead of raising — the rung would silently be 'none'")
    except ValueError:
        check("ab_temporal='tsm' with model.tsm=false raises", True)

    cfg.model.ab_temporal = "bogus"
    try:
        build_adafuse(cfg, None)
        check("unknown ab_temporal raises", False)
    except ValueError:
        check("unknown ab_temporal raises", True)

    print()
    if _FAILS:
        print(f"{len(_FAILS)} CHECK(S) FAILED: {', '.join(_FAILS)}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
