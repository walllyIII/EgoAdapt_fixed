"""
verify_fasternet.py
Pre-flight check for the ImageNet-pretrained FasterNet vision backbone.

Run this BEFORE launching a training run. It answers the four questions that decide
whether the pretrained init is actually doing anything, each of which has a silent
failure mode that would otherwise only show up as a disappointing final number:

  1. Do the checkpoint's tensors actually land on the model?   (silent failure: 0 keys
     match and the backbone trains from scratch anyway)
  2. Do the loaded weights compute real ImageNet features?     (silent failure: keys
     match by name but the checkpoint is for a different variant / is corrupt)
  3. What does the swap cost in MACs?                          (the paper's whole claim
     is efficiency — measure, don't assume the FLOPs-vs-MACs convention)
  4. Is TSM still live after the swap?                         (silent failure: the
     injection matched 0 blocks and AR is permutation-invariant again)

Usage:
    python verify_fasternet.py --ckpt model_ckpt/fasternet_t0-epoch.281-val_acc1.71.9180.pth
    python verify_fasternet.py --ckpt <path> --variant fasternet_t0 --d 256 --imagenet_dir <dir>

--imagenet_dir is optional: point it at a folder of JPEGs whose ImageNet class is known
to check top-1 by eye. Without it, check 2 falls back to a feature-statistics sanity
test (pretrained features have markedly higher activation variance across distinct
images than randomly-initialised ones).
"""

import argparse
import os
import sys

import torch
import torch.nn as nn


def count_macs(model: nn.Module, x: torch.Tensor) -> int:
    """Multiply-accumulates for one forward pass, counting Conv2d and Linear.

    Deliberately the same convention as utils/efficiency.py so the number is directly
    comparable with the GMACs column the evaluation prints — that sidesteps the
    FLOPs-vs-MACs ambiguity in published tables entirely.
    """
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            total[0] += (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] * out.numel()
        elif isinstance(m, nn.Linear):
            total[0] += m.in_features * m.out_features * (out.numel() // out.shape[-1])
    handles = [m.register_forward_hook(hook) for m in model.modules()]
    with torch.no_grad():
        model(x)
    for h in handles:
        h.remove()
    return total[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="official FasterNet ImageNet .pth")
    ap.add_argument("--variant", default="fasternet_t0")
    ap.add_argument("--d", type=int, default=256, help="phi's model.d")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--T", type=int, default=8, help="frames per clip (data.sequence_T)")
    ap.add_argument("--imagenet_dir", default=None)
    args = ap.parse_args()

    from models.fasternet_backbone import FasterNetBackbone
    from models.encoders import VisionEncoder

    ok = True
    print("=" * 72)
    print(f"  FasterNet pretrained verification — {args.variant}")
    print("=" * 72)

    # ── 1. key match ────────────────────────────────────────────────────────────
    print("\n[1/4] checkpoint → model key match")
    net = FasterNetBackbone(variant=args.variant, d=args.d, tsm=True, keep_head=True)
    rep = net.load_pretrained(args.ckpt, device="cpu")     # raises if 0 matched
    frac = rep["n_matched"] / max(rep["n_target"], 1)
    print(f"      matched {rep['n_matched']}/{rep['n_target']} ({frac:.1%})")
    if frac < 0.9:
        print("      FAIL: <90% of the trunk loaded — wrong variant or renamed keys.")
        ok = False
    elif rep["mismatched_shapes"]:
        print(f"      FAIL: shape mismatches: {list(rep['mismatched_shapes'])[:5]}")
        ok = False
    else:
        print("      PASS")
    net.eval()

    # ── 2. weights compute real features ────────────────────────────────────────
    print("\n[2/4] loaded weights produce ImageNet-like features")
    if args.imagenet_dir and os.path.isdir(args.imagenet_dir):
        import cv2, numpy as np
        MEAN = np.array([0.485, 0.456, 0.406], np.float32)
        STD  = np.array([0.229, 0.224, 0.225], np.float32)
        files = [f for f in sorted(os.listdir(args.imagenet_dir))
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))][:8]
        for f in files:
            im = cv2.cvtColor(cv2.imread(os.path.join(args.imagenet_dir, f)), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (args.img_size, args.img_size)).astype(np.float32) / 255.0
            t  = torch.from_numpy((im - MEAN) / STD).permute(2, 0, 1)[None]
            p  = net.imagenet_logits(t).softmax(-1)
            top = p.topk(3, -1)
            print(f"      {f:30s} top3 cls={top.indices[0].tolist()} p={[round(v,3) for v in top.values[0].tolist()]}")
        print("      → check these class ids against the ImageNet-1k label list by eye.")
    else:
        rnd = FasterNetBackbone(variant=args.variant, d=args.d, tsm=True, keep_head=True).eval()
        x = torch.randn(8, 3, args.img_size, args.img_size)
        with torch.no_grad():
            v_pre = net.net.avgpool_pre_head(net.net.stages(net.net.patch_embed(x))).flatten(1)
            v_rnd = rnd.net.avgpool_pre_head(rnd.net.stages(rnd.net.patch_embed(x))).flatten(1)
        # Between-image feature spread: pretrained features discriminate inputs, a
        # random net collapses them toward a common response.
        s_pre = v_pre.std(0).mean().item()
        s_rnd = v_rnd.std(0).mean().item()
        print(f"      between-image feature std: pretrained {s_pre:.4f} vs random {s_rnd:.4f}")
        if s_pre <= s_rnd:
            print("      FAIL: loaded weights are no more discriminative than random.")
            ok = False
        else:
            print("      PASS (weak test — pass --imagenet_dir for a real check)")

    # ── 3. compute cost vs the custom encoder ───────────────────────────────────
    print("\n[3/4] MACs per frame (this repo's counter, directly comparable to GMACs column)")
    x1 = torch.zeros(1, 3, args.img_size, args.img_size)
    # Measure the TRAINING build (keep_head=False): the 1000-class ImageNet head is
    # dropped there, and the paper's "Params (M)" column must reflect what actually
    # ships, not the extra 1.28M this script keeps around for the accuracy check.
    train_net = FasterNetBackbone(variant=args.variant, d=args.d, tsm=True, keep_head=False)
    old_net   = VisionEncoder(in_channels=3, d=args.d)
    m_new = count_macs(train_net, x1)
    m_old = count_macs(old_net, x1)
    p_new = sum(p.numel() for p in train_net.parameters())
    p_old = sum(p.numel() for p in old_net.parameters())
    print(f"      VisionEncoder (custom) : {m_old/1e9:.4f} GMACs   {p_old/1e6:.2f} M params")
    print(f"      {args.variant:22s} : {m_new/1e9:.4f} GMACs   {p_new/1e6:.2f} M params")
    print(f"      delta over T={args.T} frames : {(m_new-m_old)*args.T/1e9:+.4f} GMACs per clip")
    print("      → add this to the AR GMACs your evaluation reports and compare with")
    print("        the paper's 7.14 before deciding the variant is affordable.")

    # ── 4. TSM still live ───────────────────────────────────────────────────────
    print("\n[4/4] TSM still breaks permutation invariance after the swap")
    print(f"      TemporalShift modules injected: {getattr(net, '_n_tsm', 0)}")
    T = args.T
    xs = torch.randn(T, 3, args.img_size, args.img_size)
    perm = torch.randperm(T)
    with torch.no_grad():
        a = net(xs, n_segment=T).mean(0)
        b = net(xs[perm], n_segment=T).mean(0)
    delta = (a - b).abs().max().item()
    print(f"      max |pooled(feat) - pooled(feat[shuffled])| = {delta:.5f}")
    if delta < 1e-5:
        print("      FAIL: order-invariant — TSM is not active.")
        ok = False
    else:
        print("      PASS")

    print("\n" + "=" * 72)
    print("  ALL CHECKS PASSED" if ok else "  FAILURES ABOVE — do not start training yet")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
