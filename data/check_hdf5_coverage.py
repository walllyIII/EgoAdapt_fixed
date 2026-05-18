"""
Check which video_ids from a PKL annotation file are missing from the HDF5.

Usage:
    python data/check_hdf5_coverage.py \
        --pkl  /root/autodl-tmp/Data/EPIC/annotations/EPIC/EPIC_1_second_test_feature_times.pkl \
        --hdf5 /root/autodl-tmp/Data/EPIC/epic_audio.hdf5 \
        [--out  missing_video_ids.txt]
"""
import argparse
import sys

import h5py
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",  required=True, help="Path to annotation pickle (test/train)")
    parser.add_argument("--hdf5", required=True, help="Path to epic_audio.hdf5")
    parser.add_argument("--out",  default="", help="Write missing IDs to this file (optional)")
    args = parser.parse_args()

    df = pd.read_pickle(args.pkl)
    needed = sorted(df["video_id"].unique())
    print(f"PKL has {len(df)} rows covering {len(needed)} unique video IDs")

    with h5py.File(args.hdf5, "r") as hf:
        present = set(hf.keys())
    print(f"HDF5 has {len(present)} entries")

    missing = [v for v in needed if v not in present]
    covered = len(needed) - len(missing)
    print(f"Coverage: {covered}/{len(needed)} video IDs present in HDF5")

    if not missing:
        print("All video IDs are present — no action needed.")
        return

    print(f"\nMissing {len(missing)} video IDs:")
    for v in missing:
        print(f"  {v}")

    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(missing) + "\n")
        print(f"\nMissing IDs written to {args.out}")
        print(f"To add them run:")
        print(f"  python data/add_videos_to_hdf5.py \\")
        print(f"    --video_ids $(tr '\\n' ',' < {args.out} | sed 's/,$//') \\")
        print(f"    --hdf5 {args.hdf5} \\")
        print(f"    --video_root <path-to-EPIC-KITCHENS-videos>")

    sys.exit(1)


if __name__ == "__main__":
    main()
