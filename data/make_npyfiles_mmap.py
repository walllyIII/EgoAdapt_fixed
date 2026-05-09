"""
Memory-efficient replacement for make_npyfiles.py using np.mmap.
Usage:
    python data/make_npyfiles_mmap.py \
        --feature_file /mnt/t7/.../train/features.npy \
        --pickle_file  /mnt/t7/.../EPIC_1_second_train_feature_times.pkl \
        --out_dir      /mnt/t7/.../epic_audio_features/train
"""
import argparse
import os
import numpy as np
import pandas as pd
import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--feature_file",  required=True)
parser.add_argument("--pickle_file",   required=True)
parser.add_argument("--out_dir",       required=True)
parser.add_argument("--skip_existing", action="store_true",
                    help="Skip videos whose .npy already exists in out_dir")


def main(args):
    print("Loading pickle...")
    df = pd.read_pickle(args.pickle_file)

    print("Loading features (mmap)...")
    feature = np.load(args.feature_file, mmap_mode="r")
    assert len(feature) == len(df), f"length mismatch: {len(feature)} vs {len(df)}"
    print(f"  features shape: {feature.shape}, rows: {len(df)}")

    # Build index: video_id → list of (annotation_id, row_index)
    print("Building index...")
    vid_to_rows = {}
    for i, (idx, row) in enumerate(tqdm.tqdm(df.iterrows(), total=len(df))):
        vid = row["video_id"]
        ann_idx = int(str(idx).split("_")[-1])
        ann_id = f"{vid}_{ann_idx:06d}"
        if vid not in vid_to_rows:
            vid_to_rows[vid] = {}
        if ann_id not in vid_to_rows[vid]:
            vid_to_rows[vid][ann_id] = []
        vid_to_rows[vid][ann_id].append(i)

    # Save per-video npy files
    skipped = 0
    print(f"Saving {len(vid_to_rows)} per-video npy files to {args.out_dir}...")
    os.makedirs(args.out_dir, exist_ok=True)
    for vid_id, ann_dict in tqdm.tqdm(vid_to_rows.items()):
        out_path = os.path.join(args.out_dir, f"{vid_id}.npy")
        if args.skip_existing and os.path.isfile(out_path):
            skipped += 1
            continue
        feature_list = []
        for ann_id in sorted(ann_dict.keys()):
            clips = np.stack([feature[i] for i in ann_dict[ann_id]], axis=0)
            feature_list.append(clips)
        aud_feature = np.stack(feature_list, axis=0)
        if aud_feature.ndim == 4:
            aud_feature = np.squeeze(aud_feature, axis=1)
        np.save(out_path, aud_feature)
    if skipped:
        print(f"  Skipped {skipped} already-existing files.")

    print("Done.")


if __name__ == "__main__":
    main(parser.parse_args())
