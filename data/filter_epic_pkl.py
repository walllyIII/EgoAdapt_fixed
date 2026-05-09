"""
Remove annotation entries for videos missing from the HDF5.
Usage:
    python data/filter_epic_pkl.py \
        --hdf5 /mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5 \
        --anns /mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC
"""
import argparse
import pickle
import h5py
import os

def filter_pkl(pkl_path, valid_videos, out_path):
    # Backup before modifying
    backup = pkl_path + ".bak"
    if not os.path.exists(backup):
        import shutil
        shutil.copy2(pkl_path, backup)

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    if hasattr(data, "iterrows"):  # pandas DataFrame
        before = len(data)
        filtered = data[data["video_id"].isin(valid_videos)]
        after = len(filtered)
    else:  # list of dicts/namedtuples
        before = len(data)
        filtered = [r for r in data if r["video_id"] in valid_videos]
        after = len(filtered)

    dropped = before - after
    if after == 0:
        print(f"  {os.path.basename(pkl_path)}: SKIPPED — all {before} entries would be dropped (videos not downloaded)")
        return
    print(f"  {os.path.basename(pkl_path)}: {before} → {after} entries (dropped {dropped})")
    with open(out_path, "wb") as f:
        pickle.dump(filtered, f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5")
    parser.add_argument("--anns", default="/mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC")
    args = parser.parse_args()

    print("Reading HDF5 keys...")
    with h5py.File(args.hdf5, "r") as f:
        valid_videos = set(f.keys())
    print(f"  {len(valid_videos)} videos in HDF5")

    pkls = [
        "EPIC_1_second_train_feature_times.pkl",
        "EPIC_1_second_validation_feature_times.pkl",
        "EPIC_1_second_test_feature_times.pkl",
    ]
    for pkl_name in pkls:
        pkl_path = os.path.join(args.anns, pkl_name)
        if not os.path.exists(pkl_path):
            print(f"  skipping {pkl_name} (not found)")
            continue
        filter_pkl(pkl_path, valid_videos, pkl_path)

    print("Done.")

if __name__ == "__main__":
    main()
