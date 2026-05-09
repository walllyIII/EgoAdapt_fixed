"""
Add specific videos to an existing HDF5 file without modifying existing entries.
Usage:
    python data/add_videos_to_hdf5.py --video_ids P23_102,P24_05
"""
import argparse
import os
import subprocess
import tempfile
import h5py
import soundfile as sf


def extract_audio(video_path, sample_rate=24000):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_wav = f.name
    cmd = ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", str(sample_rate), "-vn", tmp_wav]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()[:300]}")
    audio, _ = sf.read(tmp_wav, dtype="float32")
    os.unlink(tmp_wav)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def find_video(video_root, video_id):
    pid = video_id.split("_")[0]
    for ext in (".MP4", ".mp4", ".mkv", ".MKV"):
        for subdir in ["videos", ""]:
            path = os.path.join(video_root, pid, subdir, video_id + ext)
            if os.path.exists(path):
                return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_ids", required=True, help="Comma-separated video IDs e.g. P23_102,P24_05")
    parser.add_argument("--video_root", default="/mnt/t7/EPIC-KITCHENS_Dataset/EPIC-KITCHENS")
    parser.add_argument("--hdf5", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5")
    args = parser.parse_args()

    video_ids = [v.strip() for v in args.video_ids.split(",")]

    with h5py.File(args.hdf5, "a") as hf:
        for vid in video_ids:
            if vid in hf:
                print(f"  {vid}: already in HDF5, skipping")
                continue
            video_path = find_video(args.video_root, vid)
            if video_path is None:
                print(f"  {vid}: video not found under {args.video_root}")
                continue
            print(f"  {vid}: extracting from {video_path} ...", end=" ", flush=True)
            audio = extract_audio(video_path)
            hf.create_dataset(vid, data=audio, dtype="float32")
            print(f"done ({len(audio)/24000:.1f}s)")

    print("HDF5 updated.")


if __name__ == "__main__":
    main()
