"""
inspect_tim_features.py
Diagnostic script to verify TIM pre-extracted features are correct.

Checks:
  1. npy file shapes and dtype
  2. Value statistics (mean, std, min, max, % zeros)
  3. Feature count vs expected video length (frames / stride)
  4. Per-sample TIM forward pass to confirm logit sanity
  5. Top-1 accuracy on a tiny hand-checked subset

Usage:
    python inspect_tim_features.py --cfg configs/evaluate.yaml --n 10
"""

import argparse
import os
import numpy as np
import torch
import pickle

from utils.config import load_config


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def inspect_npy(path, label):
    if not os.path.isfile(path):
        print(f"  [{label}] MISSING: {path}")
        return None
    arr = np.load(path)
    pct_zero = 100 * (arr == 0).mean()
    print(f"  [{label}]")
    print(f"    shape  : {arr.shape}  dtype={arr.dtype}")
    print(f"    range  : [{arr.min():.4f}, {arr.max():.4f}]")
    print(f"    mean   : {arr.mean():.4f}   std={arr.std():.4f}")
    print(f"    %zeros : {pct_zero:.1f}%")
    if pct_zero > 90:
        print(f"    WARNING: >90% zeros — features may be uninitialised or wrong file")
    if arr.std() < 1e-4:
        print(f"    WARNING: near-zero std — all features are identical (collapsed/broken)")
    return arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", default="configs/evaluate.yaml")
    parser.add_argument("--n",   type=int, default=10,
                        help="Number of videos to inspect")
    parser.add_argument("--run_tim", action="store_true",
                        help="Also run TIM forward pass on inspected samples")
    parser.add_argument("--ckpt_tim", default="external/TIM/checkpoints/epic_100_epic_sounds.pth.tar")
    args = parser.parse_args()

    cfg        = load_config(args.cfg)
    vis_dir    = getattr(cfg.data, "epic_visual_feat_dir", None)
    aud_dir    = getattr(cfg.data, "epic_audio_feat_dir",  None)
    annot_dir  = getattr(cfg.data, "epic_annot_dir", None)
    stride     = int(getattr(cfg.data, "epic_feat_stride", 12))
    device     = cfg.train.device

    print(f"\n{'═'*60}")
    print(f"  TIM Feature Inspection")
    print(f"{'═'*60}")
    print(f"  visual dir : {vis_dir}")
    print(f"  audio  dir : {aud_dir}")
    print(f"  feat stride: {stride} frames/feature")

    # ── Check audio subdir convention ────────────────────────────────────────
    aud_dir_val = os.path.join(aud_dir, "val") if aud_dir and os.path.isdir(
        os.path.join(aud_dir, "val")) else aud_dir
    vis_dir_val = os.path.join(vis_dir, "val") if vis_dir and os.path.isdir(
        os.path.join(vis_dir, "val")) else vis_dir
    print(f"  visual dir (resolved): {vis_dir_val}")
    print(f"  audio  dir (resolved): {aud_dir_val}\n")

    # ── Load annotation PKL for video IDs ────────────────────────────────────
    pkl_path = os.path.join(annot_dir, "EPIC", "EPIC_100_validation.pkl")
    if not os.path.isfile(pkl_path):
        print(f"ERROR: annotation PKL not found at {pkl_path}")
        return

    import pandas as pd
    df = pd.read_pickle(pkl_path)
    video_ids = df["video_id"].unique().tolist()
    print(f"  Validation set: {len(video_ids)} unique videos, {len(df)} actions\n")

    # ── Inspect N videos ─────────────────────────────────────────────────────
    print(f"{'─'*60}")
    print(f"  Per-video feature inspection (first {args.n} videos)")
    print(f"{'─'*60}")

    checked = 0
    all_v_shapes, all_a_shapes = [], []
    any_mismatch = False

    for vid in video_ids:
        if checked >= args.n:
            break

        v_path = os.path.join(vis_dir_val, vid + ".npy") if vis_dir_val else None
        a_path = os.path.join(aud_dir_val, vid + ".npy") if aud_dir_val else None

        print(f"\n  Video: {vid}")

        v_arr = inspect_npy(v_path, "visual") if v_path else None
        a_arr = inspect_npy(a_path, "audio")  if a_path else None

        # Check expected feature count from annotation
        rows = df[df["video_id"] == vid]
        max_frame = int(rows["stop_frame"].max())
        expected_feats = max_frame // stride
        print(f"  [expected] max_frame={max_frame}  stride={stride}  "
              f"→ expect ~{expected_feats} features")

        if v_arr is not None:
            n_v = v_arr.shape[0]
            all_v_shapes.append(v_arr.shape)
            actual_stride = max_frame / n_v if n_v > 0 else 0
            diff = abs(n_v - expected_feats)
            status = "OK" if diff < expected_feats * 0.5 else "MISMATCH"
            if status == "MISMATCH":
                any_mismatch = True
            print(f"  [visual]   actual={n_v} features  → {status} "
                  f"(diff={diff}, inferred stride≈{actual_stride:.1f})")

        if a_arr is not None:
            n_a = a_arr.shape[0]
            all_a_shapes.append(a_arr.shape)

        checked += 1

    # ── Global stats across inspected videos ─────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Summary")
    print(f"{'─'*60}")
    if all_v_shapes:
        n_feats = [s[0] for s in all_v_shapes]
        print(f"  Visual npy ndim  : {all_v_shapes[0]}")
        print(f"  Feat count range : {min(n_feats)} – {max(n_feats)}  (mean={sum(n_feats)/len(n_feats):.0f})")
    if all_a_shapes:
        print(f"  Audio  npy ndim  : {all_a_shapes[0]}")
    if any_mismatch:
        print(f"\n  WARNING: Feature count doesn't match expected (frames/stride).")
        print(f"  Possible causes:")
        print(f"    - Wrong feat_stride in config (set to {stride}, check extraction fps)")
        print(f"    - Features extracted from a different split or clip set")
        print(f"    - Partial extraction (some videos incomplete)")

    # ── Optional: TIM forward pass on one sample ─────────────────────────────
    if args.run_tim:
        print(f"\n{'─'*60}")
        print(f"  TIM Forward Pass Sanity Check")
        print(f"{'─'*60}")
        from models.teachers.tim_teacher import TIMTeacher

        teacher = TIMTeacher(
            cfg={"num_classes": 97},
            ckpt_path=args.ckpt_tim,
            device=device,
        )
        teacher.eval()

        # Pick one action with known ground truth
        row = df[df["video_id"] == video_ids[0]].iloc[0]
        vid      = str(row["video_id"])
        sf       = int(row["start_frame"])
        ef       = int(row["stop_frame"])
        label    = int(row["verb_class"])
        # Use inferred stride from actual feature count vs max_frame
        rows_vid    = df[df["video_id"] == vid]
        mf          = int(rows_vid["stop_frame"].max())
        v_arr_full  = np.load(v_path).astype(np.float32)
        inferred_stride = max(1, round(mf / len(v_arr_full)))
        feat_idx    = sf // inferred_stride
        print(f"  Using inferred stride={inferred_stride} (config stride={stride})")

        v_path = os.path.join(vis_dir_val, vid + ".npy")
        a_path = os.path.join(aud_dir_val, vid + ".npy")
        v_arr  = np.load(v_path).astype(np.float32) if os.path.isfile(v_path) else None
        a_arr  = np.load(a_path).astype(np.float32) if os.path.isfile(a_path) else None

        if a_arr is not None and a_arr.ndim == 3:
            a_arr = a_arr[:, 0, :]

        N   = 32
        half = N // 2

        def _window(arr, D):
            out = np.zeros((N, D), dtype=np.float32)
            if arr is None:
                return out, np.zeros((N, 2), dtype=np.float32), np.zeros(N, dtype=bool)
            arr = arr.astype(np.float32)
            if arr.ndim == 3:  # (N, T, D) → (N, D) via mean-pool
                arr = arr.mean(axis=1)
            n_total   = len(arr)
            ws = max(0, feat_idx - half)
            we = min(n_total, feat_idx + half)
            w  = arr[ws:we]
            out[:len(w)] = w
            idxs   = np.arange(ws, we, dtype=np.float32)
            times  = np.zeros((N, 2), dtype=np.float32)
            times[:len(w)] = np.stack([idxs / n_total, (idxs+1) / n_total], axis=1)
            mask   = np.zeros(N, dtype=bool)
            mask[:len(w)] = True
            return out, times, mask

        v_feats, ft, fm = _window(v_arr, 2048)
        a_feats, _,  _  = _window(a_arr, 2304)
        max_frame = int(df[df["video_id"] == vid]["stop_frame"].max())

        teacher_inputs = {
            "video_features": torch.from_numpy(v_feats).unsqueeze(0),  # (1, N, 2048)
            "audio_features": torch.from_numpy(a_feats).unsqueeze(0),  # (1, N, 2304)
            "feat_times":     torch.from_numpy(ft).unsqueeze(0).float(),
            "feat_mask":      torch.from_numpy(fm).unsqueeze(0),
            "t_start":        torch.tensor([sf / max(max_frame, 1)]),
            "t_end":          torch.tensor([ef / max(max_frame, 1)]),
        }

        with torch.no_grad():
            out    = teacher(teacher_inputs)
            logits = out["logits"]  # (1, 97)

        probs   = torch.softmax(logits, dim=-1)[0]
        top5    = probs.topk(5)
        pred    = logits.argmax(-1).item()

        print(f"  Video  : {vid}  action @ frames [{sf}, {ef}]")
        print(f"  Label  : verb_class={label}")
        print(f"  Pred   : {pred}  ({'CORRECT' if pred == label else 'WRONG'})")
        print(f"  Top-5  : {top5.indices.tolist()}  (label in top5: {label in top5.indices.tolist()})")
        print(f"  Logit  : label logit={logits[0, label]:.3f}  "
              f"max logit={logits.max():.3f}  "
              f"prob of label={probs[label]:.4f}")
        print(f"  Entropy: {-(probs * (probs + 1e-9).log()).sum():.3f}  "
              f"(max={np.log(97):.3f} = random, 0 = certain)")

    print(f"\n{'═'*60}\n")


if __name__ == "__main__":
    main()
