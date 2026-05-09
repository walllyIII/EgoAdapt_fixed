#!/usr/bin/env python3
"""
data/extract_aea_previews.py
Extract preview_rgb.mp4 and preview_audio.wav from AEA .vrs files using projectaria_tools.

Usage:
    python3.12 data/extract_aea_previews.py
    python3.12 data/extract_aea_previews.py --aea_root /path/to/AEA_Data --workers 4
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

AEA_ROOT = "/run/media/Wallyxc/Elements/EgoAdapt_Data/AEA_Data"
SEQ_RE   = re.compile(r"loc\d+_script\d+_seq\d+_rec\d+")

def extract_sequence(seq_dir: str, force: bool = False) -> str:
    vrs_path  = os.path.join(seq_dir, "recording.vrs")
    mp4_path  = os.path.join(seq_dir, "preview_rgb.mp4")
    wav_path  = os.path.join(seq_dir, "preview_audio.wav")
    seq_name  = os.path.basename(seq_dir)

    if not os.path.exists(vrs_path):
        return f"SKIP {seq_name}: no recording.vrs"

    need_mp4 = force or not os.path.exists(mp4_path) or os.path.getsize(mp4_path) < 1024 * 1024
    need_wav = force or not os.path.exists(wav_path) or os.path.getsize(wav_path) < 1024

    if not need_mp4 and not need_wav:
        return f"SKIP {seq_name}: already done"

    try:
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.stream_id import StreamId
    except ImportError:
        return f"FAIL {seq_name}: projectaria_tools not installed"

    try:
        provider = data_provider.create_vrs_data_provider(vrs_path)
    except Exception as e:
        return f"FAIL {seq_name}: cannot open vrs — {e}"

    rgb_id  = StreamId("214-1")   # camera-rgb
    mic_id  = StreamId("231-1")   # mic

    # ── Extract RGB frames → MP4 ────────────────────────────────────────────
    if need_mp4:
        try:
            import cv2
        except ImportError:
            return f"FAIL {seq_name}: opencv not installed"

        n_rgb = provider.get_num_data(rgb_id)
        if n_rgb == 0:
            return f"FAIL {seq_name}: no RGB frames"

        # Get dimensions from first frame
        first = provider.get_image_data_by_index(rgb_id, 0)
        img   = first[0].to_numpy_array()
        if img.ndim == 2:
            img = np.stack([img]*3, axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        h, w  = img.shape[:2]

        # Estimate FPS from timestamps
        if n_rgb >= 2:
            t0 = provider.get_image_data_by_index(rgb_id, 0)[1].capture_timestamp_ns
            t1 = provider.get_image_data_by_index(rgb_id, min(30, n_rgb-1))[1].capture_timestamp_ns
            fps = (min(30, n_rgb-1)) / max((t1 - t0) / 1e9, 0.001)
            fps = round(fps)
        else:
            fps = 30

        tmp_mp4 = mp4_path + ".tmp.mp4"
        writer  = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for i in range(n_rgb):
            frame_data = provider.get_image_data_by_index(rgb_id, i)
            arr = frame_data[0].to_numpy_array()
            if arr.ndim == 2:
                arr = np.stack([arr]*3, axis=-1)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        writer.release()

        # Re-encode to H.264 for smaller file and compatibility
        ret = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_mp4,
             "-vcodec", "libx264", "-crf", "23", "-preset", "fast",
             "-pix_fmt", "yuv420p", mp4_path],
            capture_output=True
        )
        os.remove(tmp_mp4)
        if ret.returncode != 0:
            # Fall back: just rename uncompressed
            os.rename(tmp_mp4 if os.path.exists(tmp_mp4) else mp4_path, mp4_path)

    # ── Extract audio → WAV directly from VRS mic stream ───────────────────
    # Aria mic: 7-channel interleaved int32 at 48kHz, 4096 samples/ch/block
    if need_wav:
        ARIA_SR       = 48000
        ARIA_CHANNELS = 7
        n_audio = provider.get_num_data(mic_id)
        if n_audio == 0:
            return f"FAIL {seq_name}: no audio data in VRS"
        chunks = []
        for i in range(n_audio):
            raw = np.array(provider.get_audio_data_by_index(mic_id, i)[0].data, dtype=np.int32)
            mono = raw.reshape(-1, ARIA_CHANNELS)[:, 0].astype(np.float32) / 2**31
            chunks.append(mono)
        waveform = np.concatenate(chunks)
        waveform_i16 = np.clip(waveform * 32767, -32768, 32767).astype(np.int16)

        tmp_wav = wav_path + ".tmp.wav"
        import wave
        with wave.open(tmp_wav, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(ARIA_SR)
            wf.writeframes(waveform_i16.tobytes())
        # Resample to 16kHz
        ret = subprocess.run(
            ["ffmpeg", "-y", "-i", tmp_wav, "-ar", "16000", "-ac", "1", wav_path],
            capture_output=True
        )
        os.remove(tmp_wav)
        if ret.returncode != 0:
            return f"FAIL {seq_name}: ffmpeg resample failed — {ret.stderr.decode()[-200:]}"

    return f"OK   {seq_name}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aea_root", default=AEA_ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--force",   action="store_true")
    parser.add_argument("--seq",     default=None, help="Process only this sequence")
    args = parser.parse_args()

    seqs = sorted(
        os.path.join(args.aea_root, d)
        for d in os.listdir(args.aea_root)
        if SEQ_RE.match(d) and os.path.isdir(os.path.join(args.aea_root, d))
    )

    if args.seq:
        seqs = [s for s in seqs if os.path.basename(s) == args.seq]

    print(f"Processing {len(seqs)} sequences with {args.workers} worker(s)...")

    done = skipped = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_sequence, s, args.force): s for s in seqs}
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            print(f"[{i:3d}/{len(seqs)}] {result}")
            if result.startswith("OK"):   done    += 1
            elif result.startswith("SKIP"): skipped += 1
            else:                           failed  += 1

    print(f"\nDone: {done}  Skipped: {skipped}  Failed: {failed}")


if __name__ == "__main__":
    main()
