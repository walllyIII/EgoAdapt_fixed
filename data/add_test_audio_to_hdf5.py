"""
Add test-split video audio to an existing epic_audio.hdf5.

Reads the test PKL to find required video_ids, checks which are already in the
HDF5, then extracts audio from the raw video files for any that are missing.

Usage:
    python data/add_test_audio_to_hdf5.py \
        --pkl       /root/autodl-tmp/Data/EPIC/annotations/EPIC/EPIC_1_second_test_feature_times.pkl \
        --hdf5      /root/autodl-tmp/Data/EPIC/epic_audio.hdf5 \
        --video_root /root/autodl-tmp/Data/EPIC/EPIC-KITCHENS \
        [--sample_rate 24000] \
        [--dry_run]
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import sys

import numpy as np
import h5py
import pandas as pd


VIDEO_EXTENSIONS = (".MP4", ".mp4", ".mkv", ".MKV", ".avi", ".AVI")

# True when the ffmpeg binary is available on PATH
_FFMPEG_BIN = shutil.which("ffmpeg") is not None


def find_video(video_root: str, video_id: str) -> str | None:
    pid = video_id.split("_")[0]
    for subdir in ("videos", ""):
        for ext in VIDEO_EXTENSIONS:
            path = os.path.join(video_root, pid, subdir, video_id + ext)
            if os.path.exists(path):
                return path
    # Fallback: recursive search under pid dir
    pid_dir = os.path.join(video_root, pid)
    if os.path.isdir(pid_dir):
        for dirpath, _, files in os.walk(pid_dir):
            if "rgb_frames" in dirpath:
                continue
            for fname in files:
                if fname.lower() == (video_id + ".mp4").lower() or fname.startswith(video_id + "."):
                    if fname.endswith(VIDEO_EXTENSIONS):
                        return os.path.join(dirpath, fname)
    return None


def _extract_via_ffmpeg(video_path: str, sample_rate: int) -> np.ndarray:
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_wav = f.name
    try:
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-ac", "1", "-ar", str(sample_rate), "-vn",
            tmp_wav,
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode()[:400])
        audio, _ = sf.read(tmp_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio
    finally:
        if os.path.exists(tmp_wav):
            os.unlink(tmp_wav)


def _extract_via_av(video_path: str, sample_rate: int) -> np.ndarray:
    """Use PyAV (bundles its own FFmpeg libs — no system binary needed)."""
    import av
    from fractions import Fraction

    chunks = []
    with av.open(video_path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError(f"No audio stream found in {video_path}")

        resampler = av.AudioResampler(
            format="fltp",
            layout="mono",
            rate=sample_rate,
        )
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()   # shape: (1, N) for mono fltp
                chunks.append(arr[0])
        # flush
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr[0])

    if not chunks:
        raise RuntimeError(f"No audio decoded from {video_path}")
    return np.concatenate(chunks).astype(np.float32)


def extract_audio(video_path: str, sample_rate: int) -> np.ndarray:
    if _FFMPEG_BIN:
        return _extract_via_ffmpeg(video_path, sample_rate)
    # Fall back to PyAV (pip install av)
    try:
        return _extract_via_av(video_path, sample_rate)
    except ImportError:
        raise RuntimeError(
            "Neither the ffmpeg binary nor the 'av' Python package is available.\n"
            "Fix with one of:\n"
            "  apt-get install -y ffmpeg\n"
            "  conda install -c conda-forge ffmpeg -y\n"
            "  pip install av"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl",         required=True)
    parser.add_argument("--hdf5",        required=True)
    parser.add_argument("--video_root",  required=True)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--dry_run",     action="store_true",
                        help="Report what would be added without writing")
    args = parser.parse_args()

    df = pd.read_pickle(args.pkl)
    needed = sorted(df["video_id"].unique())
    print(f"Test PKL requires {len(needed)} unique video IDs")

    with h5py.File(args.hdf5, "r") as hf:
        present = set(hf.keys())
    print(f"HDF5 already has {len(present)} entries")

    missing = [v for v in needed if v not in present]
    if not missing:
        print("All test video IDs are already in the HDF5 — nothing to do.")
        return

    print(f"Need to add {len(missing)} video IDs: {missing[:5]}{'...' if len(missing) > 5 else ''}\n")

    not_found = []
    added = 0

    for vid in missing:
        video_path = find_video(args.video_root, vid)
        if video_path is None:
            print(f"  [MISSING VIDEO] {vid} — not found under {args.video_root}")
            not_found.append(vid)
            continue

        if args.dry_run:
            print(f"  [DRY RUN] would add {vid} from {video_path}")
            added += 1
            continue

        print(f"  {vid}: extracting from {video_path} ...", end=" ", flush=True)
        try:
            audio = extract_audio(video_path, args.sample_rate)
        except RuntimeError as e:
            print(f"ERROR: {e}")
            not_found.append(vid)
            continue

        with h5py.File(args.hdf5, "a") as hf:
            if vid in hf:
                print("already present (race?), skipping")
            else:
                hf.create_dataset(vid, data=audio, dtype="float32")
                print(f"done ({len(audio)/args.sample_rate:.1f}s)")
        added += 1

    print(f"\nSummary: added {added}, missing video files {len(not_found)}")
    if not_found:
        print("Video files not found for:")
        for v in not_found:
            print(f"  {v}")
        print("\nCheck that --video_root is correct and test videos are downloaded.")
        sys.exit(1)


if __name__ == "__main__":
    main()
