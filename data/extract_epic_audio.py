"""
data/extract_epic_audio.py
Extract audio tracks from EPIC-KITCHENS videos to WAV files.

This is step 1 of the TIM audio feature pipeline:
    1. extract_epic_audio.py  ← you are here
    2. Build HDF5 (see auditory_slowfast repo instructions)
    3. Run AuditorySlowFast extractor → per-video .npy files
    4. Set epic_audio_feat_dir in configs/default.yaml

Usage:
    python data/extract_epic_audio.py --video_root /path/to/EPIC-KITCHENS
    python data/extract_epic_audio.py --video_root /path/to/EPIC-KITCHENS --output_root /path/to/epic_audio

Searches these layouts for videos (in order):
    {video_root}/{participant}/videos/{video_id}.MP4
    {video_root}/{participant}/{video_id}.MP4
    {video_root}/{participant}/**/{video_id}.MP4  (recursive)

Output:
    {output_root}/{participant}/{video_id}.wav  (24 kHz mono, as required by AuditorySlowFast)
"""
import os
import subprocess
import argparse


def find_videos(video_root: str):
    """Yield (participant_id, video_id, video_path) for every video found."""
    ext = (".mp4", ".MP4", ".mkv", ".MKV", ".avi", ".AVI")
    for pid in sorted(os.listdir(video_root)):
        pid_dir = os.path.join(video_root, pid)
        if not os.path.isdir(pid_dir) or not pid.startswith("P"):
            continue
        for dirpath, _, filenames in os.walk(pid_dir):
            # Skip rgb_frames directories — those are extracted frames, not videos
            if "rgb_frames" in dirpath:
                continue
            for fname in sorted(filenames):
                if fname.endswith(ext):
                    video_id = os.path.splitext(fname)[0]
                    yield pid, video_id, os.path.join(dirpath, fname)


def extract_audio(video_path: str, out_path: str, sample_rate: int = 24000) -> bool:
    if os.path.exists(out_path):
        print(f"    skip (exists)")
        return True
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1",                  # mono
        "-ar", str(sample_rate),     # 24 kHz (required by AuditorySlowFast for EPIC-SOUNDS)
        "-vn",                       # no video
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"    ERROR: {result.stderr.decode()[:300]}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Extract audio from EPIC-KITCHENS videos")
    parser.add_argument(
        "--video_root",
        default="/mnt/t7/EPIC-KITCHENS_Dataset/EPIC-KITCHENS",
        help="Root containing P01/, P02/, ... participant directories with videos",
    )
    parser.add_argument(
        "--output_root",
        default=None,
        help="Where to save WAV files. Defaults to {video_root}/../epic_audio",
    )
    parser.add_argument(
        "--sample_rate", type=int, default=24000,
        help="Output sample rate in Hz (default 24000, required by AuditorySlowFast for EPIC-SOUNDS)",
    )
    args = parser.parse_args()

    output_root = args.output_root or os.path.join(
        os.path.dirname(args.video_root.rstrip("/")), "epic_audio"
    )

    print(f"Video root  : {args.video_root}")
    print(f"Output root : {output_root}")
    print(f"Sample rate : {args.sample_rate} Hz")
    print()

    found = 0
    for pid, video_id, video_path in find_videos(args.video_root):
        out_path = os.path.join(output_root, pid, f"{video_id}.wav")
        print(f"  {pid}/{video_id} ...", end=" ", flush=True)
        ok = extract_audio(video_path, out_path, args.sample_rate)
        if ok:
            print("done")
            found += 1

    if found == 0:
        print("No videos found. Check --video_root path and that videos are not inside rgb_frames/.")
    else:
        print(f"\nExtracted {found} audio files to {output_root}")
        print("\nNext steps:")
        print("  1. Build HDF5 from WAV files:")
        print("     See https://github.com/ekazakos/auditory-slow-fast for hdf5_converter.py")
        print("  2. Run AuditorySlowFast feature extractor:")
        print("     See external/TIM/feature_extractors/auditory_slowfast/README.md")
        print("  3. Set epic_audio_feat_dir in configs/default.yaml")


if __name__ == "__main__":
    main()
