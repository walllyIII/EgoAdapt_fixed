"""
data/extract_epic_frames.py
Extract EPIC-KITCHENS rgb_frames tar files in-place.

Usage:
    python data/extract_epic_frames.py
    python data/extract_epic_frames.py --root /run/media/Wallyxc/T7/EPIC-KITCHENS_Dataset/EPIC-KITCHENS

Layout after extraction:
    {root}/{participant}/rgb_frames/{video_id}/frame_{N:010d}.jpg
"""
import os
import tarfile
import argparse


def extract_all(root: str, delete_after: bool = False) -> None:
    participants = sorted(
        p for p in os.listdir(root)
        if os.path.isdir(os.path.join(root, p)) and p.startswith("P")
    )
    if not participants:
        print(f"No participant directories found in {root}")
        return

    for pid in participants:
        frames_dir = os.path.join(root, pid, "rgb_frames")
        if not os.path.isdir(frames_dir):
            continue
        tars = sorted(f for f in os.listdir(frames_dir) if f.endswith(".tar"))
        for tar_name in tars:
            video_id = tar_name[:-4]
            tar_path = os.path.join(frames_dir, tar_name)
            out_dir  = os.path.join(frames_dir, video_id)
            if os.path.isdir(out_dir) and os.listdir(out_dir):
                print(f"  skip {pid}/{video_id} (already extracted)")
                continue
            os.makedirs(out_dir, exist_ok=True)
            print(f"  extracting {pid}/{video_id} ...", end=" ", flush=True)
            with tarfile.open(tar_path) as tf:
                tf.extractall(out_dir)
            print("done")
            if delete_after:
                os.remove(tar_path)
                print(f"    deleted {tar_name}")


def main():
    parser = argparse.ArgumentParser(description="Extract EPIC-KITCHENS rgb_frames tars")
    parser.add_argument(
        "--root",
        default="/run/media/Wallyxc/T7/EPIC-KITCHENS_Dataset/EPIC-KITCHENS",
        help="Path to EPIC-KITCHENS root (contains P01/, P02/, ...)",
    )
    parser.add_argument(
        "--delete-tars",
        action="store_true",
        help="Delete tar files after successful extraction to save space",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.root):
        print(f"ERROR: root not found: {args.root}")
        return

    print(f"Extracting from: {args.root}")
    extract_all(args.root, delete_after=args.delete_tars)
    print("Done.")


if __name__ == "__main__":
    main()
