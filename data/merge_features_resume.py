"""
data/merge_features_resume.py
Merge OmniVore (D=1024) + VideoMAE (D=1024) per-video features → D=2048.
Drop-in replacement for external/TIM/feature_extractors/merge_features.py
with --skip_existing for resumable runs.

Usage:
    python data/merge_features_resume.py \\
        /path/to/omnivore /path/to/videomae \\
        --output_path /path/to/merged \\
        --skip_existing
"""
import argparse
import os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("omnivore_feature_path", type=str)
parser.add_argument("videomae_feature_path", type=str)
parser.add_argument("--output_path",   type=str, default="./videovore")
parser.add_argument("--skip_existing", action="store_true",
                    help="Skip per-video files already present in output_path")


def main(args):
    omni_splits = set(os.listdir(args.omnivore_feature_path))
    vmae_splits = set(os.listdir(args.videomae_feature_path))
    matched = sorted(omni_splits & vmae_splits)
    assert matched, (
        "No matching splits found. Expected structure: <backbone>/{train,val}/<video>.npy"
    )

    total = skipped = merged = 0
    for split in matched:
        out_split = os.path.join(args.output_path, split)
        os.makedirs(out_split, exist_ok=True)

        omni_files = sorted(
            f for f in os.listdir(os.path.join(args.omnivore_feature_path, split))
            if f.endswith(".npy")
        )
        vmae_files = set(
            f for f in os.listdir(os.path.join(args.videomae_feature_path, split))
            if f.endswith(".npy")
        )
        assert len(omni_files) == len(vmae_files), (
            f"Split '{split}': OmniVore has {len(omni_files)} files, "
            f"VideoMAE has {len(vmae_files)}"
        )

        for fname in omni_files:
            total += 1
            out_file = os.path.join(out_split, fname)
            if args.skip_existing and os.path.isfile(out_file):
                skipped += 1
                continue

            if fname not in vmae_files:
                print(f"  [WARN] VideoMAE missing: {split}/{fname} — skipping")
                continue

            omni = np.load(os.path.join(args.omnivore_feature_path, split, fname))
            vmae = np.load(os.path.join(args.videomae_feature_path, split, fname))

            if omni.ndim == 2:
                omni = omni[:, np.newaxis, :]
            if vmae.ndim == 2:
                vmae = vmae[:, np.newaxis, :]

            assert omni.shape[-1] == 1024, (
                f"{fname}: OmniVore last dim {omni.shape[-1]} != 1024"
            )
            assert vmae.shape[-1] == 1024, (
                f"{fname}: VideoMAE last dim {vmae.shape[-1]} != 1024"
            )
            assert omni.shape[1] == vmae.shape[1], (
                f"{fname}: augmentation axis mismatch "
                f"omni={omni.shape[1]} vmae={vmae.shape[1]}"
            )

            merged_feat = np.concatenate([omni, vmae], axis=-1)  # (N, aug, 2048)
            np.save(out_file, merged_feat)
            merged += 1

        print(f"  [{split}] merged={merged}  skipped={skipped}  total={total}")

    print(f"\nDone. merged={merged}  skipped={skipped}  total={total}")
    print(f"Output: {args.output_path}/{{train,val}}/<video>.npy  D=2048")


if __name__ == "__main__":
    main(parser.parse_args())
