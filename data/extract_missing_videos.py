"""
Extract audio features for videos that were missing from HDF5 during main extraction,
then merge their features into the existing features.npy.

Usage:
    python data/extract_missing_videos.py --video_ids P23_102,P24_05
"""
import argparse
import os
import pickle
import numpy as np
import pandas as pd
import subprocess
import sys


def make_mini_pkl(video_ids, src_pkl, out_pkl):
    df = pd.read_pickle(src_pkl)
    mini = df[df["video_id"].isin(video_ids)]
    print(f"  Found {len(mini)} entries for {video_ids} in {os.path.basename(src_pkl)}")
    with open(out_pkl, "wb") as f:
        pickle.dump(mini, f)
    return len(mini)


def merge_features(main_feat, mini_feat, main_pkl, mini_pkl, num_features):
    """Append mini features into the main features.npy (extend rows)."""
    print("  Loading main features...")
    main = np.load(main_feat, mmap_mode="r")
    print(f"  Main shape: {main.shape}")
    mini = np.load(mini_feat, mmap_mode="r")
    print(f"  Mini shape: {mini.shape}")
    merged = np.concatenate([main, mini], axis=0)
    print(f"  Merged shape: {merged.shape}")
    np.save(main_feat, merged)
    print(f"  Saved merged features to {main_feat}")

    # Also merge metadata
    main_meta = np.load(main_feat.replace("features", "metadata"), allow_pickle=True)
    mini_meta = np.load(mini_feat.replace("features", "metadata"), allow_pickle=True)
    merged_meta = np.concatenate([main_meta, mini_meta], axis=0)
    np.save(main_feat.replace("features", "metadata"), merged_meta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_ids", default="P23_102,P24_05")
    parser.add_argument("--src_pkl", default="/mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC/EPIC_1_second_train_feature_times.pkl")
    parser.add_argument("--hdf5", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5")
    parser.add_argument("--ckpt", default="/mnt/t7/EPIC-KITCHENS_Dataset/asf_epicsounds.pyth")
    parser.add_argument("--main_out", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio_features/train")
    parser.add_argument("--tmp_out", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio_features/train_missing")
    args = parser.parse_args()

    video_ids = [v.strip() for v in args.video_ids.split(",")]
    mini_pkl = args.src_pkl.replace(".pkl", "_missing_tmp.pkl")

    print(f"Step 1: Building mini pkl for {video_ids}...")
    n = make_mini_pkl(video_ids, args.src_pkl, mini_pkl)
    if n == 0:
        print("No entries found — check src_pkl path.")
        return

    print(f"Step 2: Running feature extraction for {n} entries...")
    ASF = "/run/media/Wallyxc/Elements/egoadapt/external/TIM/feature_extractors/auditory_slowfast"
    env = os.environ.copy()
    env["PYTHONPATH"] = ASF + ":" + env.get("PYTHONPATH", "")
    venv_python = "/mnt/t7/EPIC-KITCHENS_Dataset/asf_env/bin/python"
    os.makedirs(args.tmp_out, exist_ok=True)
    cmd = [
        venv_python, f"{ASF}/tools/run_net.py",
        "--cfg", f"{ASF}/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml",
        "NUM_GPUS", "1",
        "DATA_LOADER.NUM_WORKERS", "0",
        "TEST.BATCH_SIZE", "32",
        "OUTPUT_DIR", args.tmp_out,
        "EPICSOUNDS.AUDIO_DATA_FILE", args.hdf5,
        "EPICSOUNDS.TEST_LIST", mini_pkl,
        "TEST.CHECKPOINT_FILE_PATH", args.ckpt,
        "TEST.NUM_FEATURES", "3",
    ]
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print("Feature extraction failed.")
        return

    print("Step 3: Merging into main features.npy...")
    merge_features(
        os.path.join(args.main_out, "features.npy"),
        os.path.join(args.tmp_out, "features.npy"),
        mini_pkl, mini_pkl, 3,
    )

    os.remove(mini_pkl)
    print("Done. P23_102 and P24_05 features merged into train features.npy.")


if __name__ == "__main__":
    main()
