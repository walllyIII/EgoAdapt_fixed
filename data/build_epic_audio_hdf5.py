"""
data/build_epic_audio_hdf5.py
Build a single HDF5 file from extracted EPIC-KITCHENS WAV files.

HDF5 layout expected by AuditorySlowFast:
    hdf5[video_id]  → float32 waveform array, shape (N,), 24 kHz mono

Usage:
    python data/build_epic_audio_hdf5.py
    python data/build_epic_audio_hdf5.py \
        --wav_root /mnt/t7/EPIC-KITCHENS_Dataset/epic_audio \
        --output   /mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5
"""
import argparse
import os

import h5py
import numpy as np
import soundfile as sf
from tqdm import tqdm


def collect_wavs(wav_root: str):
    wavs = []
    for pid in sorted(os.listdir(wav_root)):
        pid_dir = os.path.join(wav_root, pid)
        if not os.path.isdir(pid_dir) or not pid.startswith("P"):
            continue
        for fname in sorted(os.listdir(pid_dir)):
            if fname.endswith(".wav"):
                video_id = fname[:-4]
                wavs.append((video_id, os.path.join(pid_dir, fname)))
    return wavs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav_root", default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio")
    parser.add_argument("--output",   default="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5")
    args = parser.parse_args()

    wavs = collect_wavs(args.wav_root)
    if not wavs:
        print(f"No WAV files found in {args.wav_root}")
        return

    print(f"Found {len(wavs)} WAV files → {args.output}")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with h5py.File(args.output, "w") as hf:
        for video_id, wav_path in tqdm(wavs):
            audio, sr = sf.read(wav_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            hf.create_dataset(video_id, data=audio, dtype="float32")

    print(f"Done. HDF5 written to {args.output}")
    print(f"Next: run AuditorySlowFast feature extractor (see external/TIM/feature_extractors/auditory_slowfast/README.md)")


if __name__ == "__main__":
    main()
