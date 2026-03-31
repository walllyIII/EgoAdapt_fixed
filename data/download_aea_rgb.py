#!/usr/bin/env python3
"""
data/download_aea_rgb.py
Download AEA preview RGB MP4 files and extract per-sequence audio WAV files.

The preview RGB MP4 is a compressed H.264 version of the RGB stream from the
Aria glasses — much smaller than the VRS (≈160 MB vs 2.8 GB per sequence) and
readable with OpenCV.  Audio is extracted from the MP4 to a 16 kHz mono WAV so
that AEADataset can load it without any additional dependencies.

Usage:
    python data/download_aea_rgb.py
    python data/download_aea_rgb.py --urls /path/to/AriaEverydayActivities_download_urls.json
    python data/download_aea_rgb.py --aea_root /path/to/AEA_Data --skip_audio
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from urllib.error import URLError

DEFAULT_URLS  = "/run/media/Wallyxc/Elements/AriaEverydayActivities_download_urls.json"
DEFAULT_ROOT  = "/run/media/Wallyxc/Elements/EgoAdapt_Data/AEA_Data"


def _check_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def _download_with_progress(url: str, dest: str) -> bool:
    """Download url → dest, showing a simple progress indicator."""
    def _hook(count, block_size, total):
        if total > 0:
            pct = min(100, count * block_size * 100 // total)
            print(f"\r  {pct:3d}%", end="", flush=True)
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_hook)
        print()   # newline after progress
        return True
    except (URLError, Exception) as e:
        print(f"\n  FAILED: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


def _extract_audio(mp4_path: str, wav_path: str, sample_rate: int = 16000) -> bool:
    """Use ffmpeg to extract mono 16-kHz WAV from an MP4."""
    cmd = [
        "ffmpeg", "-y", "-i", mp4_path,
        "-vn", "-ar", str(sample_rate), "-ac", "1",
        "-acodec", "pcm_s16le", wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        # MP4 may have no audio stream — not an error
        if os.path.exists(wav_path):
            os.remove(wav_path)
        return False
    return os.path.exists(wav_path) and os.path.getsize(wav_path) > 1024


def main():
    parser = argparse.ArgumentParser(description="Download AEA preview RGB MP4 + extract audio")
    parser.add_argument("--urls",       default=DEFAULT_URLS,  help="Path to AriaEverydayActivities_download_urls.json")
    parser.add_argument("--aea_root",   default=DEFAULT_ROOT,  help="AEA data root directory")
    parser.add_argument("--skip_audio", action="store_true",   help="Do not extract audio WAV")
    parser.add_argument("--seq",        default=None,          help="Download only this sequence (e.g. loc1_script1_seq1_rec1)")
    args = parser.parse_args()

    if not os.path.exists(args.urls):
        print(f"ERROR: URL file not found: {args.urls}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isdir(args.aea_root):
        print(f"ERROR: AEA root not found: {args.aea_root}", file=sys.stderr)
        sys.exit(1)

    have_ffmpeg = _check_ffmpeg()
    if not args.skip_audio and not have_ffmpeg:
        print("WARNING: ffmpeg not found — audio extraction will be skipped.")
        args.skip_audio = True

    with open(args.urls) as fh:
        data = json.load(fh)
    seqs = data["sequences"]

    if args.seq:
        if args.seq not in seqs:
            print(f"ERROR: Sequence '{args.seq}' not found in URL file.", file=sys.stderr)
            sys.exit(1)
        seqs = {args.seq: seqs[args.seq]}

    downloaded = skipped = failed = audio_ok = audio_skipped = 0

    for seq_name, seq_data in sorted(seqs.items()):
        seq_dir = os.path.join(args.aea_root, seq_name)
        if not os.path.isdir(seq_dir):
            continue

        mp4_dest = os.path.join(seq_dir, "preview_rgb.mp4")
        wav_dest = os.path.join(seq_dir, "preview_audio.wav")

        # ── Download MP4 ──────────────────────────────────────────────────────
        if os.path.exists(mp4_dest) and os.path.getsize(mp4_dest) > 1024 * 1024:
            skipped += 1
        else:
            url = seq_data["video_main_rgb"]["download_url"]
            size_mb = seq_data["video_main_rgb"]["file_size_bytes"] / 1024**2
            print(f"[{downloaded+skipped+failed+1}/{len(seqs)}] {seq_name}  ({size_mb:.0f} MB)")
            if _download_with_progress(url, mp4_dest):
                downloaded += 1
            else:
                failed += 1
                continue

        # ── Extract audio ─────────────────────────────────────────────────────
        if not args.skip_audio:
            if os.path.exists(wav_dest) and os.path.getsize(wav_dest) > 1024:
                audio_skipped += 1
            else:
                ok = _extract_audio(mp4_dest, wav_dest)
                if ok:
                    sz = os.path.getsize(wav_dest) / 1024**2
                    print(f"  audio → {sz:.1f} MB WAV")
                    audio_ok += 1
                else:
                    print(f"  (no audio stream in MP4)")

    print(f"\n{'─'*60}")
    print(f"  Video: {downloaded} downloaded, {skipped} already present, {failed} failed")
    if not args.skip_audio:
        print(f"  Audio: {audio_ok} extracted, {audio_skipped} already present")
    print(f"{'─'*60}")
    if failed:
        print(f"  NOTE: {failed} download(s) failed — URLs may have expired.")
        print(f"        Re-download a fresh AriaEverydayActivities_download_urls.json")
        print(f"        from https://www.projectaria.com/datasets/aea/")
    print()


if __name__ == "__main__":
    main()
