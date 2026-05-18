"""
data/datasets.py
Dataset implementations for EgoAdapt.

  EPICKitchensStub    : Random tensors (EPIC-KITCHENS not yet implemented).
  EasyComDataset      : Real EasyCom loader for ASL (Active Speaker Localization).
  EasyComStub         : Random fallback when easycom_root is None.
  AEADataset          : Real AEA loader for BA (Body Activity).
                        - Behavior (B): loaded from mps/eye_gaze CSV.
                        - Vision (I): loaded from preview_rgb.mp4 if present,
                          aligned via gaze timestamps.
                        - Audio (A): loaded from preview_audio.wav if present.
                        Run data/download_aea_rgb.py to download MP4s and
                        extract WAV files before training.
  AEAStub             : Random fallback when aea_root is None.
  SequenceDatasetWrapper : Wraps single-frame datasets into sequence datasets.

Dependencies for real datasets:
    pip install opencv-python-headless soundfile
"""

import os
import json
import random
import re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple

try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False

try:
    import soundfile as sf
    _HAVE_SF = True
except ImportError:
    _HAVE_SF = False


# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# EPIC-KITCHENS real dataset (Action Recognition)
# ─────────────────────────────────────────────────────────────────────────────
try:
    import pandas as _pd
    _HAVE_PD = True
except ImportError:
    _HAVE_PD = False


class EPICKitchensDataset(Dataset):
    """
    EPIC-KITCHENS-100 dataset for Action Recognition (Stage 1 / AR task).

    Prerequisites:
        1. Extract tar files:   python data/extract_epic_frames.py --root <epic_root>
        2. Extract annotations: unzip annotations.zip -d <annot_dir>
        3. Install deps:        pip install pandas opencv-python-headless
        4. (Optional) Extract TIM features — see data/extract_epic_audio.py and
           external/TIM/feature_extractors/README.md. Pass the resulting .npy
           directories as visual_feat_dir / audio_feat_dir to get real TIM
           distillation instead of zero-padded fallbacks.

    Expected layout after tar extraction:
        {root}/{participant_id}/rgb_frames/{video_id}/frame_{N:010d}.jpg

    TIM feature layout (one .npy per video, shape (N_clips, D)):
        {visual_feat_dir}/{video_id}.npy   D=2048  (OmniVore+VideoMAE merged)
        {audio_feat_dir}/{video_id}.npy    D=2304  (AuditorySlowFast)

    Annotation pkl (pandas DataFrame) required columns:
        participant_id, video_id, start_frame, stop_frame, verb_class
    """

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        root: str,
        annot_dir: str,
        split: str = "train",
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
        n_classes: int = 97,
        visual_feat_dir: Optional[str] = None,
        audio_feat_dir: Optional[str] = None,
        feat_stride: int = 60,
    ):
        if not _HAVE_PD:
            raise ImportError("pandas is required: pip install pandas")
        if not _HAVE_CV2:
            raise ImportError("opencv is required: pip install opencv-python-headless")

        self.root            = root
        self.img_size        = img_size
        self.audio_T         = audio_T
        self.behavior_T      = behavior_T
        self.n_classes       = n_classes
        self.visual_feat_dir = visual_feat_dir
        self.audio_feat_dir  = audio_feat_dir
        self.feat_stride     = feat_stride  # EPIC-KITCHENS is 60fps; 1 feature per second → stride=60

        # Cache for .npy feature arrays (video_id → np.ndarray) to avoid re-loading
        self._feat_cache_v: dict = {}
        self._feat_cache_a: dict = {}

        pkl_name = "EPIC_100_train.pkl" if split == "train" else "EPIC_100_validation.pkl"
        pkl_path = os.path.join(annot_dir, "EPIC", pkl_name)
        if not os.path.isfile(pkl_path):
            raise FileNotFoundError(
                f"Annotation file not found: {pkl_path}\n"
                f"Run: unzip annotations.zip -d {annot_dir}"
            )

        import pandas as pd
        df = pd.read_pickle(pkl_path)

        self.samples: List[Tuple[str, str, int, int, int]] = []
        for _, row in df.iterrows():
            pid   = str(row["participant_id"])
            vid   = str(row["video_id"])
            sf    = int(row["start_frame"])
            ef    = int(row["stop_frame"])
            label = int(row["verb_class"])
            if label >= n_classes or ef <= sf:
                continue
            frames_dir = os.path.join(root, pid, "rgb_frames", vid)
            if not os.path.isdir(frames_dir):
                continue
            self.samples.append((frames_dir, vid, sf, ef, label))

        if not self.samples:
            raise ValueError(
                "No valid samples found. Extract tar files first:\n"
                "  python data/extract_epic_frames.py --root <epic_root>"
            )

        has_v = visual_feat_dir and os.path.isdir(visual_feat_dir)
        has_a = audio_feat_dir  and os.path.isdir(audio_feat_dir)
        print(f"[EPIC] visual features: {'YES (' + visual_feat_dir + ')' if has_v else 'NO — zeros'}")
        print(f"[EPIC] audio  features: {'YES (' + audio_feat_dir  + ')' if has_a else 'NO — zeros'}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        frames_dir, video_id, start_frame, end_frame, label = self.samples[idx]
        frame_num  = random.randint(start_frame, end_frame)
        frame_path = os.path.join(frames_dir, f"frame_{frame_num:010d}.jpg")

        I = self._load_frame(frame_path)
        A = torch.zeros(1, self.audio_T)
        B = torch.zeros(self.behavior_T, 3)
        y = torch.tensor(label, dtype=torch.long)

        v_feat, a_feat = self._load_teacher_feats(video_id, frame_num)
        teacher_inputs = {
            "video_features": v_feat,
            "audio_features": a_feat,
            "labels":         y.unsqueeze(0),
        }
        return {"I": I, "A": A, "B": B, "y": y, "teacher_inputs": teacher_inputs}

    def _load_teacher_feats(self, video_id: str, frame_num: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load pre-extracted TIM features for a given video and frame position."""
        feat_idx = max(0, frame_num // self.feat_stride)

        # Visual (OmniVore+VideoMAE merged, D=2048)
        v_feat = torch.zeros(1, 2048)
        if self.visual_feat_dir:
            if video_id not in self._feat_cache_v:
                npy = os.path.join(self.visual_feat_dir, video_id + ".npy")
                self._feat_cache_v[video_id] = np.load(npy) if os.path.isfile(npy) else None
            arr = self._feat_cache_v.get(video_id)
            if arr is not None:
                idx = min(feat_idx, len(arr) - 1)
                v_feat = torch.from_numpy(arr[idx : idx + 1].astype(np.float32))

        # Audio (AuditorySlowFast, D=2304)
        a_feat = torch.zeros(1, 2304)
        if self.audio_feat_dir:
            if video_id not in self._feat_cache_a:
                npy = os.path.join(self.audio_feat_dir, video_id + ".npy")
                self._feat_cache_a[video_id] = np.load(npy) if os.path.isfile(npy) else None
            arr = self._feat_cache_a.get(video_id)
            if arr is not None:
                idx = min(feat_idx, len(arr) - 1)
                a_feat = torch.from_numpy(arr[idx : idx + 1].astype(np.float32))

        return v_feat, a_feat

    def _load_frame(self, path: str) -> torch.Tensor:
        if os.path.isfile(path):
            frame = cv2.imread(path)
            if frame is not None:
                frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    (self.img_size, self.img_size),
                )
                arr = frame.astype(np.float32) / 255.0
                arr = (arr - self._MEAN) / self._STD
                return torch.from_numpy(arr).permute(2, 0, 1)
        return torch.zeros(3, self.img_size, self.img_size)


# ─────────────────────────────────────────────────────────────────────────────
# EPIC-KITCHENS stub (fallback when real data is unavailable)
# ─────────────────────────────────────────────────────────────────────────────
class EPICKitchensStub(Dataset):
    """Random-tensor fallback for EPIC-KITCHENS. Used when epic_root is not set."""

    def __init__(
        self,
        n_samples: int = 128,
        n_classes: int = 97,
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
    ):
        self.n = n_samples
        self.C = n_classes
        self.img_size   = img_size
        self.audio_T    = audio_T
        self.behavior_T = behavior_T

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        I = torch.randn(3, self.img_size, self.img_size)
        A = torch.randn(1, self.audio_T)
        B = torch.randn(self.behavior_T, 3)
        y = torch.randint(0, self.C, ()).long()
        teacher_inputs = {
            "video_features": torch.zeros(1, 2048),
            "audio_features": torch.zeros(1, 2304),
            "labels":         y.unsqueeze(0),
        }
        return {"I": I, "A": A, "B": B, "y": y, "teacher_inputs": teacher_inputs}


# ─────────────────────────────────────────────────────────────────────────────
# SequenceDatasetWrapper (for single-frame datasets → sequence datasets)
# ─────────────────────────────────────────────────────────────────────────────
class SequenceDatasetWrapper(Dataset):
    """
    Wraps a single-frame dataset into a sequence dataset for Stage-2/3.
    Stacks T consecutive frames into I_seq, A_seq, B_seq.
    """

    def __init__(self, base_dataset: Dataset, T: int = 8):
        self.base = base_dataset
        self.T    = T

    def __len__(self):
        return len(self.base) // self.T

    def __getitem__(self, idx):
        frames = [self.base[idx * self.T + t] for t in range(self.T)]
        I_seq = torch.stack([f["I"] for f in frames])   # (T, 3, H, W)
        A_seq = torch.stack([f["A"] for f in frames])   # (T, 1, Ta)
        B_seq = torch.stack([f["B"] for f in frames])   # (T, Tb, 3)
        y     = frames[-1]["y"]

        # Average TIM features across T frames so stage-3 teacher calls work
        v_feat = torch.stack([f["teacher_inputs"]["video_features"] for f in frames]).mean(0)
        a_feat = torch.stack([f["teacher_inputs"]["audio_features"] for f in frames]).mean(0)
        teacher_inputs = {
            "video_features": v_feat,
            "audio_features": a_feat,
            "labels":         y.unsqueeze(0),
        }

        return {
            "I_seq":          I_seq,
            "A_seq":          A_seq,
            "B_seq":          B_seq,
            "y":              y,
            "y_asl":          y,
            "y_ba":           y,
            "teacher_inputs": teacher_inputs,
        }


# ─────────────────────────────────────────────────────────────────────────────
# EasyCom — real dataset
# ─────────────────────────────────────────────────────────────────────────────
class EasyComDataset(Dataset):
    """
    Real EasyCom dataset for Active Speaker Localization (ASL).

    Root layout:
        {root}/Main/Video_Compressed/Session_X/{clip}.mp4
        {root}/Main/Glasses_Microphone_Array_Audio/Session_X/{clip}.wav
        {root}/Main/Tracked_Poses/Session_X/{clip}.json
        {root}/Main/Speech_Transcriptions/Session_X/{clip}.json

    Each item is a sequence of T consecutive video frames:
        I_seq  : (T, 3, img_size, img_size)   normalized RGB [0, 1]
        A_seq  : (T, 1, audio_T)              log-magnitude FFT features
        B_seq  : (T, behavior_T, 3)           head-position (xyz) vectors
        y_asl  : int  0 = no speech active, 1 = speech active in window
        y_ba   : 0    (placeholder — AEA is used for BA)
        y      : same as y_asl

    Args:
        root:        Path to EasyCom root (contains Main/ subdirectory).
        T:           Sequence length (video frames).
        img_size:    Spatial resolution for video frames.
        audio_T:     Length of per-frame audio feature vector.
        behavior_T:  Length of per-frame pose sequence.
        split:       "train" (Sessions 1–9) or "val" (Sessions 10–12).
        stride:      Frame stride between consecutive samples.
    """

    TRAIN_SESSIONS = [f"Session_{i}" for i in range(1, 10)]
    VAL_SESSIONS   = [f"Session_{i}" for i in range(10, 13)]
    FPS            = 20
    AUDIO_SR       = 48000

    def __init__(
        self,
        root: str,
        T: int = 8,
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
        n_classes_asl: int = 2,
        split: str = "train",
        stride: int = 8,
    ):
        if not _HAVE_CV2:
            raise ImportError(
                "EasyComDataset requires opencv: pip install opencv-python-headless"
            )
        if not _HAVE_SF:
            raise ImportError(
                "EasyComDataset requires soundfile: pip install soundfile"
            )

        self.root        = root
        self.T           = T
        self.img_size    = img_size
        self.audio_T     = audio_T
        self.behavior_T  = behavior_T
        self.C           = n_classes_asl
        self.stride      = stride

        self.video_dir = os.path.join(root, "Main", "Video_Compressed")
        self.audio_dir = os.path.join(root, "Main", "Glasses_Microphone_Array_Audio")
        self.pose_dir  = os.path.join(root, "Main", "Tracked_Poses")
        self.trans_dir = os.path.join(root, "Main", "Speech_Transcriptions")

        sessions = self.TRAIN_SESSIONS if split == "train" else self.VAL_SESSIONS

        # Pre-load small JSON data; video/audio loaded lazily in __getitem__
        # _poses[(session, clip)] → {frame_num: [{Participant_ID, Position_X/Y/Z, ...}]}
        # _trans[(session, clip)] → [{Start_Frame, End_Frame, Participant_ID, ...}]
        self._poses: Dict[Tuple[str, str], Dict[int, list]] = {}
        self._trans: Dict[Tuple[str, str], list]            = {}
        self.samples: List[Tuple[str, str, int]]            = []  # (session, clip, start_frame)

        # Assume all clips are at most max_frames long (1 min @ 20fps = 1200)
        max_frames = 1200

        for session in sessions:
            vid_sess_dir = os.path.join(self.video_dir, session)
            if not os.path.isdir(vid_sess_dir):
                continue

            clips = sorted(
                f[:-4] for f in os.listdir(vid_sess_dir) if f.endswith(".mp4")
            )
            for clip in clips:
                pose_path  = os.path.join(self.pose_dir,  session, clip + ".json")
                trans_path = os.path.join(self.trans_dir, session, clip + ".json")

                if not os.path.exists(pose_path):
                    continue

                with open(pose_path) as fh:
                    raw = json.load(fh)
                # frame numbers in the JSON start at 1
                self._poses[(session, clip)] = {
                    entry["Frame_Number"]: entry["Participants"]
                    for entry in raw
                }

                if os.path.exists(trans_path):
                    with open(trans_path, encoding="latin-1") as fh:
                        self._trans[(session, clip)] = json.load(fh)
                else:
                    self._trans[(session, clip)] = []

                for start in range(0, max_frames - T + 1, stride):
                    self.samples.append((session, clip, start))

    def __len__(self) -> int:
        return len(self.samples)

    # ── label ────────────────────────────────────────────────────────────────
    def _asl_label(self, session: str, clip: str, start: int) -> int:
        """1 if any utterance overlaps with frames [start, start+T)."""
        end = start + self.T
        for utt in self._trans.get((session, clip), []):
            if utt["Start_Frame"] < end and utt["End_Frame"] >= start:
                return 1
        return 0

    # ── vision ───────────────────────────────────────────────────────────────
    def _load_frames(self, session: str, clip: str, start: int) -> torch.Tensor:
        """Returns (T, 3, img_size, img_size) float32 in [0, 1]."""
        path = os.path.join(self.video_dir, session, clip + ".mp4")
        cap  = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start))

        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        frames = []
        for _ in range(self.T):
            ret, frame = cap.read()
            if not ret:
                frames.append(blank.copy())
            else:
                frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    (self.img_size, self.img_size),
                )
                frames.append(frame)
        cap.release()

        arr = np.stack(frames, 0).astype(np.float32) / 255.0  # (T, H, W, 3)
        return torch.from_numpy(arr).permute(0, 3, 1, 2)       # (T, 3, H, W)

    # ── audio ────────────────────────────────────────────────────────────────
    def _load_audio(self, session: str, clip: str, start: int) -> torch.Tensor:
        """Returns (T, 1, audio_T) log-magnitude FFT features (one per frame)."""
        path = os.path.join(self.audio_dir, session, clip + ".wav")
        samples_per_frame = self.AUDIO_SR // self.FPS  # 2400

        start_sample = start * samples_per_frame
        n_samples    = self.T * samples_per_frame

        try:
            data, _ = sf.read(
                path, start=start_sample, frames=n_samples,
                dtype="float32", always_2d=True,
            )
        except Exception:
            data = np.zeros((n_samples, 1), dtype=np.float32)

        mono = data.mean(axis=1)  # (n_samples,)

        features = []
        for t in range(self.T):
            chunk = mono[t * samples_per_frame: (t + 1) * samples_per_frame]
            if len(chunk) < samples_per_frame:
                chunk = np.pad(chunk, (0, samples_per_frame - len(chunk)))
            spec = np.abs(np.fft.rfft(chunk))[: self.audio_T]
            if len(spec) < self.audio_T:
                spec = np.pad(spec, (0, self.audio_T - len(spec)))
            features.append(np.log1p(spec).astype(np.float32))

        return torch.from_numpy(np.stack(features, 0)).unsqueeze(1)  # (T, 1, audio_T)

    # ── behavior ─────────────────────────────────────────────────────────────
    def _load_behavior(self, session: str, clip: str, start: int) -> torch.Tensor:
        """Returns (T, behavior_T, 3) head-position (xyz) vectors."""
        pose_dict = self._poses.get((session, clip), {})

        result = []
        for t in range(self.T):
            center = start + t + 1  # frame numbers in JSON start at 1
            # Collect behavior_T frames of context ending at 'center'
            ctx = []
            for f in range(center - self.behavior_T + 1, center + 1):
                participants = pose_dict.get(f, [])
                if participants:
                    p = participants[0]
                    ctx.append([p["Position_X"], p["Position_Y"], p["Position_Z"]])
                else:
                    ctx.append(ctx[-1] if ctx else [0.0, 0.0, 0.0])
            # Pad at the front if needed
            while len(ctx) < self.behavior_T:
                ctx.insert(0, ctx[0] if ctx else [0.0, 0.0, 0.0])
            result.append(ctx[-self.behavior_T:])

        return torch.tensor(result, dtype=torch.float32)  # (T, behavior_T, 3)

    # ── item ─────────────────────────────────────────────────────────────────
    def __getitem__(self, idx: int) -> dict:
        session, clip, start = self.samples[idx]

        I_seq = self._load_frames(session, clip, start)
        A_seq = self._load_audio(session, clip, start)
        B_seq = self._load_behavior(session, clip, start)
        label = torch.tensor(self._asl_label(session, clip, start), dtype=torch.long)

        return {
            "I_seq": I_seq,
            "A_seq": A_seq,
            "B_seq": B_seq,
            "y":     label,
            "y_asl": label,
            "y_ba":  torch.zeros((), dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# EasyCom stub fallback
# ─────────────────────────────────────────────────────────────────────────────
class EasyComStub(Dataset):
    """Random fallback for EasyCom used when easycom_root is not set."""

    def __init__(self, n_samples=64, n_classes_asl=2, T=8, img_size=224,
                 audio_T=128, behavior_T=16):
        self.n          = n_samples
        self.C          = n_classes_asl
        self.T          = T
        self.img_size   = img_size
        self.audio_T    = audio_T
        self.behavior_T = behavior_T

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "I_seq":  torch.randn(self.T, 3, self.img_size, self.img_size),
            "A_seq":  torch.randn(self.T, 1, self.audio_T),
            "B_seq":  torch.randn(self.T, self.behavior_T, 3),
            "y":      torch.randint(0, self.C, ()).long(),
            "y_asl":  torch.randint(0, self.C, ()).long(),
            "y_ba":   torch.zeros((), dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# AEA — real dataset
# ─────────────────────────────────────────────────────────────────────────────
def _aea_ba_label(loc: int, script: int) -> int:
    """
    Derive a body-activity class label from AEA (location, script) metadata.
    Maps (script 1-5) × (location 1-4) → class 0–19.
    Location 5 is clipped to location 4 (rare corner case).
    """
    return (script - 1) * 4 + min(loc - 1, 3)


class AEADataset(Dataset):
    """
    AEA (Aria Everyday Activities) dataset for Body Activity (BA) prediction.

    Root layout:
        {root}/loc{L}_script{S}_seq{Q}_rec{R}/
            recording.vrs               ← requires projectaria_tools (Python ≤3.12)
            preview_rgb.mp4             ← download via data/download_aea_rgb.py
            preview_audio.wav           ← extracted by download_aea_rgb.py
            mps/eye_gaze/general_eye_gaze.csv
            mps/slam/closed_loop_trajectory.csv

    - Behavior (B): loaded from eye-gaze CSV; (yaw, pitch) converted to 3D unit
      gaze-direction vector; depth_m normalized to [-1, 1].
    - Vision (I): loaded from preview_rgb.mp4 if present, otherwise zeros.
      Frames are aligned via gaze timestamps. Run data/download_aea_rgb.py first.
    - Audio (A): loaded from preview_audio.wav (16 kHz mono), log-FFT features.
      Falls back to zeros if WAV absent.

    Body-activity label: class = (script-1)*4 + min(location-1, 3) → [0, 19].

    Args:
        root:        Path to AEA root (contains loc*_script*_seq*_rec* dirs).
        T:           Sequence length (number of behavior windows).
        img_size:    Spatial resolution for vision.
        audio_T:     Audio FFT feature length per time step.
        behavior_T:  Number of gaze readings per time step.
        split:       "train" (first 85% of sequences) or "val" (last 15%).
        stride:      Gaze-sample stride between consecutive items.
        frames_dir:  Optional path to pre-extracted frames directory (overrides
                     MP4 loading). Layout: {frames_dir}/{seq}/frame_{N:06d}.jpg
    """

    _SEQ_RE = re.compile(r"loc(\d+)_script(\d+)_seq(\d+)_rec(\d+)")
    # Eye-gaze CSV column indices (0-based, after header):
    #   0: tracking_timestamp_us, 1: yaw_rads, 2: pitch_rads, 7: depth_m
    _GAZE_TS_COL   = 0
    _GAZE_VAL_COLS = (1, 2, 7)

    # Preview MP4 is ~30fps; WAV is 16kHz mono (extracted by download_aea_rgb.py)
    _PREVIEW_FPS     = 30.0
    _PREVIEW_AUDIO_SR = 16000

    def __init__(
        self,
        root: str,
        T: int = 8,
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
        n_classes_ba: int = 20,
        split: str = "train",
        stride: Optional[int] = None,
        frames_dir: Optional[str] = None,
    ):
        self.root        = root
        self.T           = T
        self.img_size    = img_size
        self.audio_T     = audio_T
        self.behavior_T  = behavior_T
        self.C           = n_classes_ba
        self.frames_dir  = frames_dir

        # Default stride: non-overlapping windows
        self.stride = stride if stride is not None else behavior_T * T

        all_seqs = sorted(
            d for d in os.listdir(root)
            if self._SEQ_RE.match(d) and
               os.path.isdir(os.path.join(root, d))
        )
        n = len(all_seqs)
        split_idx = int(0.85 * n)
        seqs = all_seqs[:split_idx] if split == "train" else all_seqs[split_idx:]

        # Pre-load gaze arrays (small CSVs, ~few MB each).
        # _gaze_ts[seq]  : (N,) float64  gaze timestamps in microseconds
        # _gaze_vals[seq]: (N, 3) float32 unit-vector from (yaw, pitch) + depth_m
        # _has_mp4[seq]  : bool — preview_rgb.mp4 present
        # _has_wav[seq]  : bool — preview_audio.wav present
        # _vid_fps[seq]  : float — actual video FPS read from cap (default 30.0)
        self._gaze_ts:   Dict[str, np.ndarray] = {}
        self._gaze_vals: Dict[str, np.ndarray] = {}
        self._has_mp4:   Dict[str, bool]       = {}
        self._has_wav:   Dict[str, bool]       = {}
        self._vid_fps:   Dict[str, float]      = {}
        self.samples: List[Tuple[str, int, int, int]] = []  # (seq, loc, script, gaze_start)

        window = behavior_T * T

        for seq in seqs:
            m = self._SEQ_RE.match(seq)
            if not m:
                continue
            loc, script = int(m.group(1)), int(m.group(2))

            gaze_path = os.path.join(
                root, seq, "mps", "eye_gaze", "general_eye_gaze.csv"
            )
            if not os.path.exists(gaze_path):
                continue

            try:
                raw = np.genfromtxt(
                    gaze_path, delimiter=",", skip_header=1,
                    usecols=(self._GAZE_TS_COL,) + self._GAZE_VAL_COLS,
                    dtype=np.float64,
                )
            except Exception:
                continue

            if raw.ndim < 2 or len(raw) < window:
                continue
            raw = np.nan_to_num(raw, nan=0.0)

            ts   = raw[:, 0]                          # (N,)  microseconds
            yaw  = raw[:, 1].astype(np.float32)
            pit  = raw[:, 2].astype(np.float32)
            dep  = raw[:, 3].astype(np.float32)

            # Convert (yaw, pitch) → 3D unit gaze direction vector
            # third component: normalized depth (clip to [0, 5] m, scale to [-1, 1])
            gaze_uvec = np.stack([
                np.cos(pit) * np.cos(yaw),
                np.cos(pit) * np.sin(yaw),
                np.clip(dep, 0.0, 5.0) / 2.5 - 1.0,
            ], axis=1).astype(np.float32)            # (N, 3)

            self._gaze_ts[seq]   = ts
            self._gaze_vals[seq] = gaze_uvec

            # Detect preview files
            seq_dir  = os.path.join(root, seq)
            mp4_path = os.path.join(seq_dir, "preview_rgb.mp4")
            wav_path = os.path.join(seq_dir, "preview_audio.wav")
            has_mp4  = os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 1024 * 1024
            has_wav  = os.path.exists(wav_path) and os.path.getsize(wav_path) > 1024

            self._has_mp4[seq] = has_mp4
            self._has_wav[seq] = has_wav

            # Read actual FPS from the MP4 header (cheap: opens and closes cap)
            if has_mp4 and _HAVE_CV2:
                cap = cv2.VideoCapture(mp4_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                self._vid_fps[seq] = fps if fps > 0 else self._PREVIEW_FPS
            else:
                self._vid_fps[seq] = self._PREVIEW_FPS

            n_windows = max(0, (len(ts) - window) // self.stride + 1)
            for w in range(n_windows):
                self.samples.append((seq, loc, script, w * self.stride))

    def __len__(self) -> int:
        return len(self.samples)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _gaze_to_video_frame(self, seq: str, gaze_idx: int) -> int:
        """
        Convert a gaze-array index to the nearest preview-RGB video frame index.
        Uses the difference in timestamps: frame = Δt_s × fps.
        """
        ts      = self._gaze_ts[seq]
        start   = ts[0]
        t_sec   = (ts[gaze_idx] - start) / 1_000_000.0
        fps     = self._vid_fps[seq]
        return max(0, int(round(t_sec * fps)))

    def _gaze_to_audio_sample(self, seq: str, gaze_idx: int) -> int:
        """Convert a gaze-array index to the nearest WAV sample offset."""
        ts    = self._gaze_ts[seq]
        start = ts[0]
        t_sec = (ts[gaze_idx] - start) / 1_000_000.0
        return max(0, int(round(t_sec * self._PREVIEW_AUDIO_SR)))

    # ── vision ───────────────────────────────────────────────────────────────

    def _load_frames_from_mp4(self, seq: str, gaze_start: int) -> torch.Tensor:
        """
        Load T RGB frames from preview_rgb.mp4 aligned to gaze_start timestamp.
        Returns (T, 3, img_size, img_size) float32 in [0, 1].
        Falls back to zeros if OpenCV is unavailable or seek fails.
        """
        if not _HAVE_CV2 or not self._has_mp4.get(seq, False):
            return torch.zeros(self.T, 3, self.img_size, self.img_size)

        mp4_path    = os.path.join(self.root, seq, "preview_rgb.mp4")
        frame_start = self._gaze_to_video_frame(seq, gaze_start)
        fps         = self._vid_fps[seq]

        # Stride between sampled frames so T frames span the same time as T gaze steps
        gaze_hz       = 1_000_000.0 / (
            float(np.diff(self._gaze_ts[seq][:min(20, len(self._gaze_ts[seq]))]).mean())
            if len(self._gaze_ts[seq]) > 1 else 1e5
        )
        frame_stride = max(1, int(round(fps / gaze_hz)))

        cap   = cv2.VideoCapture(mp4_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_start))
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        frames = []

        for t in range(self.T):
            target = frame_start + t * frame_stride
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
            ret, frame = cap.read()
            if not ret:
                frames.append(blank.copy())
            else:
                frame = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    (self.img_size, self.img_size),
                )
                frames.append(frame)
        cap.release()

        arr = np.stack(frames, 0).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(0, 3, 1, 2)  # (T, 3, H, W)

    def _load_extracted_frames(self, seq: str, gaze_start: int) -> torch.Tensor:
        """
        Load pre-extracted RGB frames from frames_dir/{seq}/frame_{N:06d}.jpg.
        Used when frames_dir is provided (alternative to preview_rgb.mp4).
        """
        frame_start = self._gaze_to_video_frame(seq, gaze_start)
        seq_dir = os.path.join(self.frames_dir, seq)  # type: ignore[arg-type]
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        frames = []

        for t in range(self.T):
            frame_path = os.path.join(seq_dir, f"frame_{frame_start + t:06d}.jpg")
            if _HAVE_CV2 and os.path.exists(frame_path):
                frame = cv2.resize(
                    cv2.cvtColor(cv2.imread(frame_path), cv2.COLOR_BGR2RGB),
                    (self.img_size, self.img_size),
                )
            else:
                frame = blank.copy()
            frames.append(frame)

        arr = np.stack(frames, 0).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(0, 3, 1, 2)  # (T, 3, H, W)

    # ── audio ────────────────────────────────────────────────────────────────

    def _load_audio_from_wav(self, seq: str, gaze_start: int) -> torch.Tensor:
        """
        Load audio from preview_audio.wav, aligned to gaze_start timestamp.
        Returns (T, 1, audio_T) log-magnitude FFT features.
        Falls back to zeros if soundfile unavailable or file missing.
        """
        if not _HAVE_SF or not self._has_wav.get(seq, False):
            return torch.zeros(self.T, 1, self.audio_T)

        wav_path = os.path.join(self.root, seq, "preview_audio.wav")
        sr       = self._PREVIEW_AUDIO_SR
        samples_per_frame = sr // 10  # ~10 Hz gaze → 1600 samples per step

        sample_start = self._gaze_to_audio_sample(seq, gaze_start)
        n_samples    = self.T * samples_per_frame

        try:
            data, _ = sf.read(
                wav_path, start=sample_start, frames=n_samples,
                dtype="float32", always_2d=True,
            )
            mono = data[:, 0] if data.ndim > 1 else data[:, None][:, 0]
        except Exception:
            mono = np.zeros(n_samples, dtype=np.float32)

        features = []
        for t in range(self.T):
            chunk = mono[t * samples_per_frame: (t + 1) * samples_per_frame]
            if len(chunk) < samples_per_frame:
                chunk = np.pad(chunk, (0, samples_per_frame - len(chunk)))
            spec = np.abs(np.fft.rfft(chunk))[: self.audio_T]
            if len(spec) < self.audio_T:
                spec = np.pad(spec, (0, self.audio_T - len(spec)))
            features.append(np.log1p(spec).astype(np.float32))

        return torch.from_numpy(np.stack(features, 0)).unsqueeze(1)  # (T, 1, audio_T)

    # ── behavior ─────────────────────────────────────────────────────────────

    def _load_behavior(self, seq: str, gaze_start: int) -> torch.Tensor:
        """Returns (T, behavior_T, 3) gaze unit vectors from pre-loaded array."""
        gaze = self._gaze_vals[seq]
        chunks = []
        for t in range(self.T):
            s = gaze_start + t * self.behavior_T
            chunk = gaze[s: s + self.behavior_T]
            if len(chunk) < self.behavior_T:
                chunk = np.pad(
                    chunk, ((0, self.behavior_T - len(chunk)), (0, 0))
                )
            chunks.append(chunk)
        return torch.from_numpy(np.stack(chunks, 0))  # (T, behavior_T, 3)

    def __getitem__(self, idx: int) -> dict:
        seq, loc, script, gaze_start = self.samples[idx]

        B_seq = self._load_behavior(seq, gaze_start)

        if self.frames_dir is not None:
            I_seq = self._load_extracted_frames(seq, gaze_start)
        elif self._has_mp4.get(seq, False):
            I_seq = self._load_frames_from_mp4(seq, gaze_start)
        else:
            I_seq = torch.zeros(self.T, 3, self.img_size, self.img_size)

        A_seq = self._load_audio_from_wav(seq, gaze_start)

        label = torch.tensor(_aea_ba_label(loc, script), dtype=torch.long)
        return {
            "I_seq": I_seq,
            "A_seq": A_seq,
            "B_seq": B_seq,
            "y":     label,
            "y_asl": torch.zeros((), dtype=torch.long),
            "y_ba":  label,
        }


# ─────────────────────────────────────────────────────────────────────────────
# AEA stub fallback
# ─────────────────────────────────────────────────────────────────────────────
class AEAStub(Dataset):
    """Random fallback for AEA used when aea_root is not set."""

    def __init__(self, n_samples=64, n_classes_ba=20, T=8, img_size=224,
                 audio_T=128, behavior_T=16):
        self.n          = n_samples
        self.C          = n_classes_ba
        self.T          = T
        self.img_size   = img_size
        self.audio_T    = audio_T
        self.behavior_T = behavior_T

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "I_seq":  torch.randn(self.T, 3, self.img_size, self.img_size),
            "A_seq":  torch.randn(self.T, 1, self.audio_T),
            "B_seq":  torch.randn(self.T, self.behavior_T, 3),
            "y":      torch.randint(0, self.C, ()).long(),
            "y_asl":  torch.zeros((), dtype=torch.long),
            "y_ba":   torch.randint(0, self.C, ()).long(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader builders
# ─────────────────────────────────────────────────────────────────────────────
def build_epic_loader(
    epic_root: Optional[str] = None,
    annot_dir: Optional[str] = None,
    batch_size: int = 8,
    split: str = "train",
    img_size: int = 224,
    audio_T: int = 128,
    behavior_T: int = 16,
    n_classes: int = 97,
    n_samples: int = 1024,
    visual_feat_dir: Optional[str] = None,
    audio_feat_dir: Optional[str] = None,
    feat_stride: int = 60,
    **kwargs,
) -> DataLoader:
    """Build a single-frame EPIC-KITCHENS DataLoader; falls back to stub if root is unset."""
    ds: Dataset
    if epic_root and os.path.isdir(epic_root):
        _annot = annot_dir or os.path.dirname(epic_root)
        _audio_feat = os.path.join(audio_feat_dir, split) if audio_feat_dir and os.path.isdir(os.path.join(audio_feat_dir, split)) else audio_feat_dir
        try:
            ds = EPICKitchensDataset(
                root=epic_root, annot_dir=_annot, split=split,
                img_size=img_size, audio_T=audio_T,
                behavior_T=behavior_T, n_classes=n_classes,
                visual_feat_dir=visual_feat_dir,
                audio_feat_dir=_audio_feat,
                feat_stride=feat_stride,
            )
            print(f"[EPIC] {split}: {len(ds)} samples")
        except Exception as e:
            print(f"[WARN] EPICKitchensDataset failed ({e}), falling back to stub")
            ds = EPICKitchensStub(
                n_samples=n_samples, n_classes=n_classes,
                img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            )
    else:
        ds = EPICKitchensStub(
            n_samples=n_samples, n_classes=n_classes,
            img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
        )
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=2, pin_memory=True)


def build_epic_seq_loader(
    epic_root: Optional[str] = None,
    annot_dir: Optional[str] = None,
    batch_size: int = 4,
    T: int = 8,
    split: str = "train",
    img_size: int = 224,
    audio_T: int = 128,
    behavior_T: int = 16,
    n_classes: int = 97,
    n_samples: int = 1024,
    visual_feat_dir: Optional[str] = None,
    audio_feat_dir: Optional[str] = None,
    feat_stride: int = 60,
    num_workers: int = 2,
    **kwargs,
) -> DataLoader:
    """Build a sequence EPIC-KITCHENS DataLoader; falls back to stub if root is unset."""
    base: Dataset
    if epic_root and os.path.isdir(epic_root):
        _annot = annot_dir or os.path.dirname(epic_root)
        _audio_feat = os.path.join(audio_feat_dir, split) if audio_feat_dir and os.path.isdir(os.path.join(audio_feat_dir, split)) else audio_feat_dir
        try:
            base = EPICKitchensDataset(
                root=epic_root, annot_dir=_annot, split=split,
                img_size=img_size, audio_T=audio_T,
                behavior_T=behavior_T, n_classes=n_classes,
                visual_feat_dir=visual_feat_dir,
                audio_feat_dir=_audio_feat,
                feat_stride=feat_stride,
            )
            print(f"[EPIC seq] {split}: {len(base)} segments")
        except Exception as e:
            print(f"[WARN] EPICKitchensDataset failed ({e}), falling back to stub")
            base = EPICKitchensStub(
                n_samples=n_samples * T, n_classes=n_classes,
                img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            )
    else:
        base = EPICKitchensStub(
            n_samples=n_samples * T, n_classes=n_classes,
            img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
        )
    ds = SequenceDatasetWrapper(base, T=T)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=num_workers, pin_memory=False)


def build_easycom_loader(
    easycom_root: Optional[str] = None,
    batch_size: int = 8,
    T: int = 8,
    img_size: int = 224,
    audio_T: int = 128,
    behavior_T: int = 16,
    n_classes_asl: int = 2,
    split: str = "train",
    **kwargs,
) -> DataLoader:
    """Build an EasyCom DataLoader; falls back to stub if root is None or missing."""
    if easycom_root and os.path.isdir(easycom_root):
        try:
            ds: Dataset = EasyComDataset(
                root=easycom_root, T=T, img_size=img_size,
                audio_T=audio_T, behavior_T=behavior_T,
                n_classes_asl=n_classes_asl, split=split,
            )
            if len(ds) == 0:
                raise ValueError("EasyComDataset is empty — check path and sessions")
            print(f"[EasyCom] {split}: {len(ds)} samples")
        except Exception as e:
            print(f"[WARN] EasyComDataset failed ({e}), falling back to stub")
            ds = EasyComStub(
                n_samples=batch_size * 100, n_classes_asl=n_classes_asl,
                T=T, img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            )
    else:
        ds = EasyComStub(
            n_samples=batch_size * 100, n_classes_asl=n_classes_asl,
            T=T, img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
        )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=0,
    )


def build_aea_loader(
    aea_root: Optional[str] = None,
    batch_size: int = 8,
    T: int = 8,
    img_size: int = 224,
    audio_T: int = 128,
    behavior_T: int = 16,
    n_classes_ba: int = 20,
    split: str = "train",
    frames_dir: Optional[str] = None,
    **kwargs,
) -> DataLoader:
    """Build an AEA DataLoader; falls back to stub if root is None or missing."""
    if aea_root and os.path.isdir(aea_root):
        try:
            ds: Dataset = AEADataset(
                root=aea_root, T=T, img_size=img_size,
                audio_T=audio_T, behavior_T=behavior_T,
                n_classes_ba=n_classes_ba, split=split,
                frames_dir=frames_dir,
            )
            if len(ds) == 0:
                raise ValueError("AEADataset is empty — check path and CSV files")
            print(f"[AEA] {split}: {len(ds)} samples")
        except Exception as e:
            print(f"[WARN] AEADataset failed ({e}), falling back to stub")
            ds = AEAStub(
                n_samples=batch_size * 100, n_classes_ba=n_classes_ba,
                T=T, img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            )
    else:
        ds = AEAStub(
            n_samples=batch_size * 100, n_classes_ba=n_classes_ba,
            T=T, img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
        )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=0,
    )
