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
import math
import random
import re
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from typing import Dict, List, Optional, Tuple


def _dist_sampler(ds: "Dataset", split: str, distributed: bool):
    """Return a DistributedSampler when running under torchrun, else None.

    When a sampler is returned the caller must pass shuffle=False to DataLoader
    (the sampler owns shuffling). Reshuffling per epoch requires the training
    loop to call sampler.set_epoch(epoch) — see utils.distributed.set_epoch.
    """
    if not distributed:
        return None
    import torch.distributed as _d
    if _d.is_available() and _d.is_initialized():
        return DistributedSampler(ds, shuffle=(split == "train"))
    return None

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

    # Raw-audio constants. The paper's AR student consumes audio (modalities =
    # vision + audio, no behavior), so the student must be fed a real audio
    # signal — not zeros. WAVs come from data/extract_epic_audio.py (24 kHz mono).
    _VIDEO_FPS = 60.0     # EPIC frame rate assumed by feat_stride (60fps → 5fps feats @ stride 12)
    _AUDIO_SR  = 24000    # extract_epic_audio.py output sample rate (mono)
    _AUDIO_CHUNK = 1200   # ~0.05 s window @ 24 kHz → ~0–2.5 kHz coverage in audio_T bins

    def __init__(
        self,
        root: str,
        annot_dir: str,
        split: str = "train",
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
        n_classes: int = 97,
        n_classes_noun: int = 300,
        visual_feat_dir: Optional[str] = None,
        audio_feat_dir: Optional[str] = None,
        feat_stride: int = 12,
        audio_root: Optional[str] = None,
        student_visual_feats: bool = False,
        train: bool = False,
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
        self.n_classes_noun  = n_classes_noun
        self.visual_feat_dir = visual_feat_dir
        self.audio_feat_dir  = audio_feat_dir
        self.audio_root      = audio_root   # raw WAV dir for the STUDENT's audio (≠ audio_feat_dir, which feeds the TEACHER)
        self.feat_stride     = feat_stride  # EPIC 60fps; TIM feats at 5fps (feat_gap=0.2s) → 1 feature / 12 frames
        # When True the STUDENT's visual input I is the pre-extracted OmniVore/VideoMAE
        # feature (same source as the teacher), not a raw RGB frame — the visual
        # counterpart of the pooled-AuditorySlowFast audio path. Lets distillation
        # transfer the strong visual teacher instead of capping the student at the
        # tiny-CNN-on-one-frame ceiling. Requires visual_feat_dir.
        self.student_visual_feats = student_visual_feats
        # Training split → stochastic spatial augmentation in _load_frame and
        # stochastic TSN segment sampling in SequenceDatasetWrapper. Val/test →
        # deterministic resize + centre crop and chunk-centre frame positions.
        self.train = train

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

        self.samples: List[Tuple[str, str, str, int, int, int, int]] = []  # (frames_dir, pid, vid, sf, ef, verb, noun)
        self._video_max_frame: dict = {}   # video_id → max stop_frame seen
        n_bad_label = n_bad_frames = 0
        for _, row in df.iterrows():
            pid   = str(row["participant_id"])
            vid   = str(row["video_id"])
            sf    = int(row["start_frame"])
            ef    = int(row["stop_frame"])
            label = int(row["verb_class"])
            noun  = int(row["noun_class"])
            if label >= n_classes or noun >= n_classes_noun or ef <= sf:
                n_bad_label += 1
                continue
            frames_dir = os.path.join(root, pid, "rgb_frames", vid)
            if not os.path.isdir(frames_dir):
                n_bad_frames += 1
                continue
            self.samples.append((frames_dir, pid, vid, sf, ef, label, noun))
            if ef > self._video_max_frame.get(vid, 0):
                self._video_max_frame[vid] = ef

        if not self.samples:
            # Show a sample of video IDs from PKL vs what exists on disk to help diagnose
            sample_vids = df["video_id"].unique()[:5].tolist()
            disk_vids: list = []
            for pid in sorted(os.listdir(root)):
                p = os.path.join(root, pid, "rgb_frames")
                if os.path.isdir(p):
                    disk_vids += sorted(os.listdir(p))[:3]
                if len(disk_vids) >= 6:
                    break
            raise ValueError(
                f"No valid samples found (skipped {n_bad_label} bad-label, "
                f"{n_bad_frames} missing-frames rows).\n"
                f"  PKL video IDs (sample): {sample_vids}\n"
                f"  Disk video IDs (sample): {disk_vids[:6]}\n"
                f"  If these don't overlap, your frames are from a different split "
                f"than the PKL (e.g. test frames vs validation annotations)."
            )

        has_v = visual_feat_dir and os.path.isdir(visual_feat_dir)
        has_a = audio_feat_dir  and os.path.isdir(audio_feat_dir)
        if student_visual_feats:
            if has_v:
                print("[EPIC] visual (student): pooled/sampled OmniVore .npy features "
                      "(z_v is ALIVE — distilling the strong visual teacher)")
            else:
                print("[EPIC][WARNING] student_visual_feats=True but no visual_feat_dir — "
                      "the STUDENT's vision token z_v will be ZEROS. Set "
                      "epic_visual_feat_dir or disable model.visual_feat_dim.")
        print(f"[EPIC] visual features (teacher): {'YES (' + visual_feat_dir + ')' if has_v else 'NO — zeros'}")
        print(f"[EPIC] audio  features (teacher): {'YES (' + audio_feat_dir  + ')' if has_a else 'NO — zeros'}")

        # Student audio modality. Paper: AR student uses audio. By default the
        # student reuses the AuditorySlowFast .npy window (audio_feat_dir) — no raw
        # WAV needed. audio_root is an optional raw-audio override.
        has_raw_a = bool(audio_root) and os.path.isdir(audio_root)
        if has_raw_a:
            print(f"[EPIC] audio  (student): raw WAV ({audio_root})")
        elif has_a:
            print(f"[EPIC] audio  (student): pooled AuditorySlowFast .npy features (z_a is ALIVE)")
        else:
            print(f"[EPIC] audio  (student): NONE — z_a is a DEAD token (zeros)")
            print(
                "[EPIC][WARNING] No audio source for the STUDENT — z_a is fed zeros. "
                "The paper's AR student uses audio. Set epic_audio_feat_dir (.npy you "
                "already have) so the student's audio token carries real signal."
            )
        if not (has_v and has_a):
            print(
                "[EPIC][WARNING] Missing TIM feature dir(s) — the teacher will be fed "
                "ZERO features, so knowledge distillation (KD) trains against an "
                "uninformative target. Set epic_visual_feat_dir / epic_audio_feat_dir "
                f"to real extracted features.\n"
                f"          visual_feat_dir={visual_feat_dir!r} (exists={bool(has_v)})\n"
                f"          audio_feat_dir ={audio_feat_dir!r} (exists={bool(has_a)})"
            )

    def __len__(self) -> int:
        return len(self.samples)

    # Number of feature clips loaded per action (centered window around the action frame).
    # TIM paper uses 50 features per 30-second window; must match TIMTeacher._MAX_TIM_FEATS.
    _MAX_TIM_FEATS: int = 50

    def __getitem__(self, idx: int, frame_frac: Optional[float] = None,
                    aug: Optional[dict] = None) -> dict:
        frames_dir, pid, video_id, start_frame, end_frame, label, noun = self.samples[idx]
        if frame_frac is None:
            # Stage-1 single-frame use: one random frame from the segment.
            frame_num = random.randint(start_frame, end_frame)
        else:
            # Ordered sequence use (AR keyframe selection): a deterministic,
            # evenly-spaced position across the segment so the T frames form a
            # temporally-ordered sequence for the audio-driven policy.
            frac = min(max(float(frame_frac), 0.0), 1.0)
            frame_num = int(round(start_frame + frac * (end_frame - start_frame)))
        frame_path = os.path.join(frames_dir, f"frame_{frame_num:010d}.jpg")

        # Raw RGB frame for the student, unless the student consumes pre-extracted
        # visual features (set below from the teacher's OmniVore window).
        I      = None if self.student_visual_feats else self._load_frame(frame_path, aug)
        B      = torch.zeros(self.behavior_T, 3)              # paper: AR has no behavior modality → z_b absent by design
        y_verb = torch.tensor(label, dtype=torch.long)
        y_noun = torch.tensor(noun,  dtype=torch.long)
        y      = y_verb   # kept for backward compatibility

        v_feats, a_feats, feat_times, feat_mask, win_start, a_mask, a_win_start = \
            self._load_teacher_feats(video_id, start_frame, end_frame)

        # ── Student vision (feature mode): same OmniVore/VideoMAE source as teacher ─
        if self.student_visual_feats:
            if frame_frac is not None:
                # Ordered sequence frame → per-frame .npy visual row (distinct per frame).
                I = self._student_visual_at_frame(v_feats, feat_mask, win_start, frame_num)
            else:
                # Stage-1 single frame → pooled whole-window visual vector.
                I = self._student_visual_from_feats(v_feats, feat_mask)

        # ── Student audio (paper: AR student uses audio) ─────────────────────────
        # Reuse the AuditorySlowFast .npy window (a_feats) already loaded for the
        # teacher to feed the student's own lightweight AudioEncoder — no WAV /
        # raw audio needed. Use the AUDIO window's own mask/start (a_mask,
        # a_win_start), not the visual one. If a raw-audio dir is configured
        # (audio_root) use that instead. Falls back to zeros when no audio source.
        if self.audio_root:
            A = self._load_audio_wav(pid, video_id, frame_num)   # (1, audio_T) raw-audio override
        elif frame_frac is not None:
            # Ordered sequence frame → per-frame .npy audio row (audio previewing),
            # so the T frames carry distinct audio for the AR keyframe policy.
            A = self._student_audio_at_frame(a_feats, a_mask, a_win_start, frame_num)
        else:
            # Stage-1 single frame → pooled whole-window audio vector.
            A = self._student_audio_from_feats(a_feats, a_mask)  # (1, D_a)
        # Action query times normalized relative to the window — matching TIM's:
        #   times = (t_sec - win_start_sec) / window_size_sec
        # In feature-index units: window_span = N * S (full padded window extent).
        N = self._MAX_TIM_FEATS
        S = self._TIM_INDEX_STRIDE
        window_span = N * S   # in feature-index units
        start_feat  = start_frame // self.feat_stride
        end_feat    = end_frame   // self.feat_stride
        t_start = torch.tensor(
            float(np.clip((start_feat - win_start) / window_span, 0.0, 1.0)),
            dtype=torch.float32,
        )
        t_end = torch.tensor(
            float(np.clip((end_feat - win_start) / window_span, 0.0, 1.0)),
            dtype=torch.float32,
        )
        teacher_inputs = {
            "video_features": v_feats,
            "audio_features": a_feats,
            "feat_times":     feat_times,
            "feat_mask":      feat_mask,
            "labels":         y_verb.unsqueeze(0),
            "t_start":        t_start,
            "t_end":          t_end,
        }
        return {"I": I, "A": A, "B": B,
                "y": y, "y_verb": y_verb, "y_noun": y_noun,
                "teacher_inputs": teacher_inputs}

    # TIM subsamples every 2nd feature within its window (feat_stride=2 in TIM code),
    # giving 50 features over 20 seconds at 0.4s spacing. We match this by stepping
    # by 2 in feature-index space when building the window.
    _TIM_INDEX_STRIDE: int = 2

    def _load_teacher_feats(
        self, video_id: str, start_frame: int, end_frame: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Load a subsampled window of TIM features centered on the action midpoint.

        Feature selection mirrors TIM's SlidingWindowDataset:
          - Window centered on action midpoint
          - Every _TIM_INDEX_STRIDE-th feature selected → N features over 2×N×feat_gap seconds
          - Times normalized relative to the window (not the full video), matching
            TIM's: times = (t - win_start_sec) / window_size_sec  in [0, 1]

        Returns:
            v_feats    : (N, 2048)
            a_feats    : (N, 2304)
            feat_times : (N, 2)   window-relative [t_start, t_end] ∈ [0, 1]
            feat_mask  : (N,)     bool — VISUAL window validity
            win_start  : int      first VISUAL feature index used
            a_mask     : (N,)     bool — AUDIO window validity
            a_win_start: int      first AUDIO feature index used
        where N = _MAX_TIM_FEATS.
        """
        N      = self._MAX_TIM_FEATS
        S      = self._TIM_INDEX_STRIDE   # index stride within window
        half   = (N * S) // 2            # half-window in feature-index units
        mid_frame = (start_frame + end_frame) // 2
        feat_idx  = max(0, mid_frame // self.feat_stride)

        def _load_window(cache: dict, vid: str, feat_dir: Optional[str], default_D: int):
            if feat_dir and vid not in cache:
                npy = os.path.join(feat_dir, vid + ".npy")
                cache[vid] = np.load(npy) if os.path.isfile(npy) else None

            arr = cache.get(vid) if feat_dir else None
            out_feats = torch.zeros(N, default_D)
            out_times = torch.zeros(N, 2)
            out_mask  = torch.zeros(N, dtype=torch.bool)

            if arr is None:
                return out_feats, out_times, out_mask, 0

            arr = arr.astype(np.float32)
            if arr.ndim == 3:  # (N_total, T, D) → (N_total, D)
                arr = arr.mean(axis=1)

            N_total   = len(arr)
            win_start = max(0, feat_idx - half)
            win_end   = min(N_total, feat_idx + half)

            # Subsample every S-th index (matches TIM's feat_stride=2)
            indices   = np.arange(win_start, win_end, S)[:N]
            W         = len(indices)

            # Window-relative time normalization: [0,1] within the window.
            # window_span = N * S features = the full padded window extent.
            window_span = N * S
            t_starts = (indices - win_start) / window_span
            t_ends   = (indices - win_start + S) / window_span

            out_feats[:W] = torch.from_numpy(arr[indices])
            out_times[:W] = torch.from_numpy(
                np.stack([t_starts, t_ends], axis=1).astype(np.float32)
            )
            out_mask[:W]  = True
            return out_feats, out_times, out_mask, int(win_start)

        v_feats, feat_times, feat_mask, win_start = _load_window(
            self._feat_cache_v, video_id, self.visual_feat_dir, 2048
        )
        # The audio .npy can differ in length from the visual one, so keep the
        # audio window's OWN mask / start for per-frame audio indexing (the visual
        # mask/start would mis-index a_feats near the end of short videos).
        a_feats, _, a_mask, a_win_start = _load_window(
            self._feat_cache_a, video_id, self.audio_feat_dir, 2304
        )
        return v_feats, a_feats, feat_times, feat_mask, win_start, a_mask, a_win_start

    # Ratio of resize-short-side to crop size for the deterministic eval transform
    # (256/224 — the standard ImageNet / TSN evaluation geometry).
    _EVAL_RESIZE_RATIO = 256.0 / 224.0

    @staticmethod
    def sample_aug() -> dict:
        """Draw ONE set of spatial-augmentation parameters, in normalised units.

        The parameters are resolution-independent so the SAME draw can be applied to
        every frame of a clip regardless of source size. Clip-consistent augmentation
        is essential here: an independent random crop per frame would inject spurious
        camera motion that TSM's temporal shift would then try to model (TSN/TSM both
        apply one spatial transform per clip, not per frame).

        Geometry follows Inception-style RandomResizedCrop (Szegedy et al., CVPR 2015)
        with the scale range used by TSN/TSM on trimmed action segments.
        """
        return {
            "area":  random.uniform(0.5, 1.0),          # fraction of source area kept
            "ratio": math.exp(random.uniform(math.log(3 / 4), math.log(4 / 3))),
            "u":     random.random(),                    # crop x offset ∈ [0, 1]
            "v":     random.random(),                    # crop y offset ∈ [0, 1]
            "flip":  random.random() < 0.5,
        }

    def _transform(self, rgb: np.ndarray, aug: Optional[dict]) -> np.ndarray:
        """Crop/resize/flip an HxWx3 uint8 RGB array to (img_size, img_size, 3).

        ``aug`` given  → random-resized-crop + optional horizontal flip (training).
        ``aug`` None   → resize short side to 256/224·img_size, then centre crop
                         (deterministic evaluation transform).

        Both paths preserve aspect ratio. The previous implementation squashed the
        native 456×256 EPIC frame into a square, distorting every object.
        """
        H, W = rgb.shape[:2]
        S = self.img_size

        if aug is not None:
            target_area = aug["area"] * H * W
            cw = int(round(math.sqrt(target_area * aug["ratio"])))
            ch = int(round(math.sqrt(target_area / aug["ratio"])))
            cw, ch = max(1, min(cw, W)), max(1, min(ch, H))
            x0 = int(aug["u"] * (W - cw))
            y0 = int(aug["v"] * (H - ch))
            out = cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (S, S),
                             interpolation=cv2.INTER_LINEAR)
            if aug["flip"]:
                out = out[:, ::-1]
            return np.ascontiguousarray(out)

        short = int(round(S * self._EVAL_RESIZE_RATIO))
        scale = short / min(H, W)
        rw, rh = max(S, int(round(W * scale))), max(S, int(round(H * scale)))
        resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        y0, x0 = (rh - S) // 2, (rw - S) // 2
        return np.ascontiguousarray(resized[y0:y0 + S, x0:x0 + S])

    def _load_frame(self, path: str, aug: Optional[dict] = None) -> torch.Tensor:
        """Load one RGB frame. ``aug`` carries clip-consistent augmentation params.

        On the training split a missing ``aug`` is drawn per-frame (the Stage-1
        single-frame path, where there is no clip to stay consistent with).
        """
        if os.path.isfile(path):
            frame = cv2.imread(path)
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.train and aug is None:
                    aug = self.sample_aug()
                arr = self._transform(rgb, aug if self.train else None)
                arr = arr.astype(np.float32) / 255.0
                arr = (arr - self._MEAN) / self._STD
                return torch.from_numpy(arr).permute(2, 0, 1)
        return torch.zeros(3, self.img_size, self.img_size)

    def _student_audio_from_feats(
        self, a_feats: torch.Tensor, feat_mask: torch.Tensor
    ) -> torch.Tensor:
        """Student audio input pooled from the AuditorySlowFast feature window.

        a_feats is the (N, D_a) window already loaded for the teacher. We mean-pool
        the *valid* (masked) clips into a single (1, D_a) vector and hand it to the
        student's own lightweight AudioEncoder (a Conv1d that is length-agnostic, so
        D_a=2304 here vs. audio_T=128 for EasyCom/AEA both work). This makes the
        audio token z_a carry real signal instead of zeros, using only the .npy
        features you already have — no raw WAV / waveform required.

        Returns all-zeros (the previous dead-token behaviour) only when no audio
        features are available (audio_feat_dir unset or the .npy missing → a_feats
        is zeros and feat_mask is all-False).
        """
        if bool(feat_mask.any()):
            vec = a_feats[feat_mask].mean(dim=0)   # (D_a,) over valid clips only
        else:
            vec = a_feats.mean(dim=0)              # all-zero fallback
        return vec.unsqueeze(0)                     # (1, D_a)

    def _student_audio_at_frame(
        self,
        a_feats: torch.Tensor,   # (N, D_a) AuditorySlowFast .npy window
        feat_mask: torch.Tensor, # (N,) bool — valid rows are 0..W-1
        win_start: int,          # first feature index of the window
        frame_num: int,          # absolute video frame index of this sample
    ) -> torch.Tensor:
        """Per-frame student audio for AUDIO PREVIEWING (AR keyframe policy).

        Instead of pooling the whole window into one vector (which makes every
        frame in a segment identical), return the single AuditorySlowFast .npy row
        closest to THIS frame's time position. Different frames → different audio
        rows, so the audio-driven policy gets a real temporal signal to detect
        events. Falls back to the pooled vector when no valid features exist.

        Mapping: window row j holds absolute feature index ``win_start + j*S``
        (S = _TIM_INDEX_STRIDE), and the frame maps to feature index
        ``frame_num // feat_stride``; pick the nearest valid j.
        """
        W = int(feat_mask.sum().item())
        if W == 0:
            return a_feats.mean(dim=0, keepdim=True)          # (1, D_a) zeros fallback
        f_idx = frame_num // self.feat_stride
        j = int(round((f_idx - win_start) / self._TIM_INDEX_STRIDE))
        j = min(max(j, 0), W - 1)
        return a_feats[j:j + 1]                                # (1, D_a)

    def _student_visual_from_feats(
        self, v_feats: torch.Tensor, feat_mask: torch.Tensor
    ) -> torch.Tensor:
        """Student VISUAL input pooled from the OmniVore/VideoMAE feature window.

        Visual counterpart of ``_student_audio_from_feats``: mean-pool the valid
        (masked) clip features into a single (1, D_v) vector for the student's
        VisionFeatEncoder. Used for Stage-1 single-frame items (whole-window pool).
        Returns zeros only when no visual features are available.
        """
        if bool(feat_mask.any()):
            vec = v_feats[feat_mask].mean(dim=0)   # (D_v,) over valid clips only
        else:
            vec = v_feats.mean(dim=0)              # all-zero fallback
        return vec.unsqueeze(0)                     # (1, D_v)

    def _student_visual_at_frame(
        self,
        v_feats: torch.Tensor,    # (N, D_v) OmniVore/VideoMAE .npy window
        feat_mask: torch.Tensor,  # (N,) bool — valid rows are 0..W-1
        win_start: int,           # first feature index of the VISUAL window
        frame_num: int,           # absolute video frame index of this sample
    ) -> torch.Tensor:
        """Per-frame student VISUAL feature for ordered AR sequences.

        Visual counterpart of ``_student_audio_at_frame``: return the single
        OmniVore/VideoMAE row closest to THIS frame's time position so the T frames
        of a sequence carry distinct visual features. Falls back to the pooled
        vector when no valid features exist.
        """
        W = int(feat_mask.sum().item())
        if W == 0:
            return v_feats.mean(dim=0, keepdim=True)           # (1, D_v) zeros fallback
        f_idx = frame_num // self.feat_stride
        j = int(round((f_idx - win_start) / self._TIM_INDEX_STRIDE))
        j = min(max(j, 0), W - 1)
        return v_feats[j:j + 1]                                # (1, D_v)

    def _load_audio_wav(self, pid: str, video_id: str, frame_num: int) -> torch.Tensor:
        """OPTIONAL raw-audio path: short window around the sampled frame → (1, audio_T).

        Only used when audio_root (a dir of {pid}/{vid}.wav from
        data/extract_epic_audio.py) is configured. Mirrors the crude log-magnitude
        FFT featurisation of the EasyCom/AEA loaders. Returns zeros when the WAV is
        missing.
        """
        if not (self.audio_root and _HAVE_SF):
            return torch.zeros(1, self.audio_T)
        wav_path = os.path.join(self.audio_root, pid, video_id + ".wav")
        if not os.path.isfile(wav_path):
            return torch.zeros(1, self.audio_T)

        t_sec        = frame_num / self._VIDEO_FPS
        start_sample = max(0, int(t_sec * self._AUDIO_SR) - self._AUDIO_CHUNK // 2)
        try:
            data, _ = sf.read(
                wav_path, start=start_sample, frames=self._AUDIO_CHUNK,
                dtype="float32", always_2d=True,
            )
        except Exception:
            return torch.zeros(1, self.audio_T)

        mono = data.mean(axis=1)
        if len(mono) < self._AUDIO_CHUNK:
            mono = np.pad(mono, (0, self._AUDIO_CHUNK - len(mono)))
        spec = np.abs(np.fft.rfft(mono))[: self.audio_T]
        if len(spec) < self.audio_T:
            spec = np.pad(spec, (0, self.audio_T - len(spec)))
        return torch.from_numpy(np.log1p(spec).astype(np.float32)).unsqueeze(0)  # (1, audio_T)


# ─────────────────────────────────────────────────────────────────────────────
# EPIC-KITCHENS stub (fallback when real data is unavailable)
# ─────────────────────────────────────────────────────────────────────────────
class EPICKitchensStub(Dataset):
    """Random-tensor fallback for EPIC-KITCHENS. Used when epic_root is not set."""

    def __init__(
        self,
        n_samples: int = 128,
        n_classes: int = 97,
        n_classes_noun: int = 300,
        img_size: int = 224,
        audio_T: int = 128,
        behavior_T: int = 16,
        student_visual_feats: bool = False,
        visual_feat_dim: int = 2048,
    ):
        self.n      = n_samples
        self.C      = n_classes
        self.C_noun = n_classes_noun
        self.img_size   = img_size
        self.audio_T    = audio_T
        self.behavior_T = behavior_T
        self.student_visual_feats = student_visual_feats
        self.visual_feat_dim = visual_feat_dim

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        I      = (torch.randn(1, self.visual_feat_dim) if self.student_visual_feats
                  else torch.randn(3, self.img_size, self.img_size))
        A      = torch.randn(1, self.audio_T)
        B      = torch.randn(self.behavior_T, 3)
        y_verb = torch.randint(0, self.C,      ()).long()
        y_noun = torch.randint(0, self.C_noun, ()).long()
        N = 50  # must match EPICKitchensDataset._MAX_TIM_FEATS
        teacher_inputs = {
            "video_features": torch.zeros(N, 2048),
            "audio_features": torch.zeros(N, 2304),
            "feat_times":     torch.zeros(N, 2),
            "feat_mask":      torch.zeros(N, dtype=torch.bool),
            "labels":         y_verb.unsqueeze(0),
            "t_start":        torch.tensor(0.0),
            "t_end":          torch.tensor(1.0),
        }
        return {"I": I, "A": A, "B": B,
                "y": y_verb, "y_verb": y_verb, "y_noun": y_noun,
                "teacher_inputs": teacher_inputs}


# ─────────────────────────────────────────────────────────────────────────────
# SequenceDatasetWrapper (for single-frame datasets → sequence datasets)
# ─────────────────────────────────────────────────────────────────────────────
class SequenceDatasetWrapper(Dataset):
    """
    Wraps a single-frame dataset into a sequence dataset for Stage-2/3.

    A sequence is T frames drawn from ONE action segment — the same base item
    sampled T times — so every frame shares that segment's label and teacher
    feature window. For the real EPICKitchensDataset the T frames are taken at
    ordered, evenly-spaced positions across [start_frame, end_frame], yielding a
    temporally-ordered sequence (required by the audio-driven AR keyframe policy,
    whose MHA/RCNN/LSTM stack reasons over frame order). Stubs without positional
    sampling fall back to T random draws (order is irrelevant for random tensors).

    Previously this glued T *consecutive, unrelated* segments into one "sequence"
    (`base[idx*T + t]`) and kept only the LAST segment's label, while averaging the
    teacher features across all T. The time-averaged Stage-3 objective then asked
    phi to match one label from a mixture of T different actions — an unsatisfiable
    target that distilled phi toward noise and collapsed it during joint finetuning.
    Stage-1 (single-frame loader) was unaffected, which is why stage1_final >> stage3.
    """

    def __init__(self, base_dataset: Dataset, T: int = 8, train: bool = False):
        self.base  = base_dataset
        self.T     = T
        # Training → TSN stochastic segment sampling + one shared augmentation draw
        # per clip. Eval → chunk centres, deterministic transform.
        self.train = train

    def __len__(self):
        # One sequence per action segment (each segment is sampled T times below).
        # NOTE: this is T× more sequences/epoch than the old `len(base)//T`; lower
        # train.stage2/stage3.epochs proportionally if you want the same wall-clock.
        return len(self.base)

    def __getitem__(self, idx):
        # T frame draws from the SAME segment → shared label + teacher window.
        # For the real EPIC dataset we draw them at ordered, evenly-spaced
        # positions so the sequence is temporally ordered — the audio-driven AR
        # policy (MHA/RCNN/LSTM) needs a real temporal order to detect events and
        # select keyframes; T unordered i.i.d. draws would defeat it. Stubs (no
        # positional sampling) keep the plain random draws — order is irrelevant
        # for random tensors.
        if isinstance(self.base, EPICKitchensDataset):
            # TSN sparse segment sampling (Wang et al., ECCV 2016): split the segment
            # into T equal chunks and take ONE frame from each. Training draws a random
            # position inside its chunk — this is the standard temporal augmentation for
            # trimmed action segments and it gives φ a different view of the same
            # segment every epoch, which the previous fixed grid (t/(T-1), identical
            # every epoch) did not. Evaluation takes the chunk centre, so the val score
            # is deterministic.
            if self.T > 1:
                offs  = ([random.random() for _ in range(self.T)] if self.train
                         else [0.5] * self.T)
                fracs = [(t + o) / self.T for t, o in enumerate(offs)]
            else:
                fracs = [0.5]
            # ONE augmentation draw shared by all T frames — see EPICKitchensDataset
            # .sample_aug for why per-frame draws would corrupt the temporal signal.
            aug    = EPICKitchensDataset.sample_aug() if self.train else None
            frames = [self.base.__getitem__(idx, frame_frac=f, aug=aug) for f in fracs]
        else:
            frames = [self.base[idx] for _ in range(self.T)]
        I_seq  = torch.stack([f["I"] for f in frames])   # (T, 3, H, W)
        A_seq  = torch.stack([f["A"] for f in frames])   # (T, 1, Ta)
        B_seq  = torch.stack([f["B"] for f in frames])   # (T, Tb, 3)

        # All T frames belong to one segment, so frame 0's label and teacher target
        # are valid for the whole sequence — no averaging across unrelated actions.
        f0     = frames[0]
        y      = f0["y"]
        y_verb = f0.get("y_verb", y)
        y_noun = f0.get("y_noun", torch.zeros((), dtype=torch.long))

        ti = f0["teacher_inputs"]
        teacher_inputs = {
            "video_features": ti["video_features"],
            "audio_features": ti["audio_features"],
            "feat_times":     ti["feat_times"],
            "feat_mask":      ti["feat_mask"],
            "labels":         y_verb.unsqueeze(0),
            "t_start":        ti["t_start"],
            "t_end":          ti["t_end"],
        }

        return {
            "I_seq":          I_seq,
            "A_seq":          A_seq,
            "B_seq":          B_seq,
            "y":              y,
            "y_verb":         y_verb,
            "y_noun":         y_noun,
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

    # SLAM CSV column indices: ts, tx, ty, tz, qw, qx, qy, qz
    _SLAM_TS_COL    = 0
    _SLAM_POS_COLS  = (1, 2, 3)
    _SLAM_QUAT_COLS = (4, 5, 6, 7)

    # Future-behavior anticipation horizons (microseconds)
    _BA_HORIZONS_US = [300_000, 500_000, 700_000]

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

        # Stratified split by (loc, script) so every class appears in both
        # train and val.  A sequential alphabetical slice would put all
        # high-(loc,script) sequences in val → trivially uniform labels → 100%.
        from collections import defaultdict
        import random as _rng
        groups: dict = defaultdict(list)
        for s in all_seqs:
            m = self._SEQ_RE.match(s)
            key = (int(m.group(1)), int(m.group(2)))  # (loc, script)
            groups[key].append(s)

        train_seqs, val_seqs = [], []
        for key in sorted(groups):
            grp = groups[key]
            _rng.seed(42)
            _rng.shuffle(grp)
            n_val = max(1, round(0.15 * len(grp)))
            val_seqs.extend(grp[:n_val])
            train_seqs.extend(grp[n_val:])

        seqs = train_seqs if split == "train" else val_seqs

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
        # SLAM trajectory arrays (loaded when closed_loop_trajectory.csv exists)
        self._slam_ts:   Dict[str, np.ndarray] = {}  # (N_slam,) timestamps µs
        self._slam_pos:  Dict[str, np.ndarray] = {}  # (N_slam, 3) world position
        self._slam_fwd:  Dict[str, np.ndarray] = {}  # (N_slam, 3) forward direction unit vecs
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

            # Load SLAM trajectory for orientation + trajectory anticipation targets
            slam_path = os.path.join(root, seq, "mps", "slam", "closed_loop_trajectory.csv")
            if os.path.exists(slam_path):
                try:
                    slam_raw = np.genfromtxt(
                        slam_path, delimiter=",", skip_header=1,
                        usecols=(0, 1, 2, 3, 4, 5, 6, 7),  # ts, tx, ty, tz, qw, qx, qy, qz
                        dtype=np.float64,
                    )
                    if slam_raw.ndim == 2 and len(slam_raw) > 1:
                        slam_raw = np.nan_to_num(slam_raw, nan=0.0)
                        self._slam_ts[seq]  = slam_raw[:, 0]
                        self._slam_pos[seq] = slam_raw[:, 1:4].astype(np.float32)
                        qw, qx = slam_raw[:, 4], slam_raw[:, 5]
                        qy, qz = slam_raw[:, 6], slam_raw[:, 7]
                        self._slam_fwd[seq] = self._quats_to_forward(qw, qx, qy, qz)
                except Exception:
                    pass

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

    @staticmethod
    def _quats_to_forward(qw, qx, qy, qz) -> np.ndarray:
        """Rotate device-forward [1,0,0] by each quaternion → world-frame unit vectors (N, 3)."""
        fx = 1.0 - 2.0 * (qy ** 2 + qz ** 2)
        fy = 2.0 * (qx * qy + qw * qz)
        fz = 2.0 * (qx * qz - qw * qy)
        fwd = np.stack([fx, fy, fz], axis=1).astype(np.float32)
        norms = np.linalg.norm(fwd, axis=1, keepdims=True)
        return fwd / np.where(norms < 1e-6, 1.0, norms)

    def _load_future_behaviors(self, seq: str, gaze_start: int) -> torch.Tensor:
        """
        Returns (3, 3, 3): (n_horizons, n_behaviors, 3-D unit vector).
        Horizons: 300ms / 500ms / 700ms from the end of the current window.
        Behaviors: gaze / head-orientation / motion-trajectory.
        Falls back to the last observed value when future data is unavailable.
        """
        gaze_ts  = self._gaze_ts[seq]
        gaze_end = min(gaze_start + self.T * self.behavior_T - 1, len(gaze_ts) - 1)
        t_end_us = gaze_ts[gaze_end]

        rows = []
        for h_us in self._BA_HORIZONS_US:
            target_us = t_end_us + h_us

            # — gaze —
            gi = int(np.searchsorted(gaze_ts, target_us))
            gi = min(gi, len(gaze_ts) - 1)
            gaze_vec = self._gaze_vals[seq][gi]  # already unit vector

            # — head orientation from SLAM quaternion —
            if seq in self._slam_ts:
                slam_ts = self._slam_ts[seq]
                si = min(int(np.searchsorted(slam_ts, target_us)), len(slam_ts) - 1)
                orient_vec = self._slam_fwd[seq][si]
            else:
                orient_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

            # — trajectory direction: displacement from window-end to horizon —
            if seq in self._slam_ts:
                slam_ts  = self._slam_ts[seq]
                si_now   = min(int(np.searchsorted(slam_ts, t_end_us)),   len(slam_ts) - 1)
                si_fut   = min(int(np.searchsorted(slam_ts, target_us)),  len(slam_ts) - 1)
                disp     = self._slam_pos[seq][si_fut] - self._slam_pos[seq][si_now]
                norm     = float(np.linalg.norm(disp))
                traj_vec = (disp / norm).astype(np.float32) if norm > 1e-6 \
                           else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            else:
                traj_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

            rows.append(np.stack([gaze_vec, orient_vec, traj_vec]))  # (3, 3)

        return torch.from_numpy(np.stack(rows)).float()  # (3, 3, 3)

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

        # Future behavior targets for anticipation evaluation (MAE metric)
        # Shape: (3, 3, 3) = (n_horizons, n_behaviors, 3-D unit vector)
        future_beh = self._load_future_behaviors(seq, gaze_start)
        y_ba_gaze   = future_beh[:, 0, :]  # (3, 3)
        y_ba_orient = future_beh[:, 1, :]
        y_ba_traj   = future_beh[:, 2, :]

        label = torch.tensor(_aea_ba_label(loc, script), dtype=torch.long)
        return {
            "I_seq":      I_seq,
            "A_seq":      A_seq,
            "B_seq":      B_seq,
            "y":          label,
            "y_asl":      torch.zeros((), dtype=torch.long),
            "y_ba":       label,
            "y_ba_gaze":  y_ba_gaze,
            "y_ba_orient": y_ba_orient,
            "y_ba_traj":  y_ba_traj,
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
        def _rand_unit(shape):
            v = torch.randn(*shape)
            return torch.nn.functional.normalize(v, dim=-1)

        return {
            "I_seq":       torch.randn(self.T, 3, self.img_size, self.img_size),
            "A_seq":       torch.randn(self.T, 1, self.audio_T),
            "B_seq":       torch.randn(self.T, self.behavior_T, 3),
            "y":           torch.randint(0, self.C, ()).long(),
            "y_asl":       torch.zeros((), dtype=torch.long),
            "y_ba":        torch.randint(0, self.C, ()).long(),
            "y_ba_gaze":   _rand_unit((3, 3)),   # (n_horizons, 3)
            "y_ba_orient": _rand_unit((3, 3)),
            "y_ba_traj":   _rand_unit((3, 3)),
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
    n_classes_noun: int = 300,
    n_samples: int = 1024,
    visual_feat_dir: Optional[str] = None,
    audio_feat_dir: Optional[str] = None,
    feat_stride: int = 12,
    num_workers: int = 2,
    distributed: bool = False,
    epic_audio_root: Optional[str] = None,
    student_visual_feats: bool = False,
    visual_feat_dim: int = 2048,
    **kwargs,
) -> DataLoader:
    """Build a single-frame EPIC-KITCHENS DataLoader; falls back to stub if root is unset."""
    ds: Dataset
    if epic_root and os.path.isdir(epic_root):
        _annot = annot_dir or os.path.dirname(epic_root)
        _audio_feat  = os.path.join(audio_feat_dir,  split) if audio_feat_dir  and os.path.isdir(os.path.join(audio_feat_dir,  split)) else audio_feat_dir
        _visual_feat = os.path.join(visual_feat_dir, split) if visual_feat_dir and os.path.isdir(os.path.join(visual_feat_dir, split)) else visual_feat_dir
        try:
            ds = EPICKitchensDataset(
                root=epic_root, annot_dir=_annot, split=split,
                img_size=img_size, audio_T=audio_T,
                behavior_T=behavior_T, n_classes=n_classes,
                n_classes_noun=n_classes_noun,
                visual_feat_dir=_visual_feat,
                audio_feat_dir=_audio_feat,
                feat_stride=feat_stride,
                audio_root=epic_audio_root,
                student_visual_feats=student_visual_feats,
                train=(split == "train"),
            )
            print(f"[EPIC] {split}: {len(ds)} samples")
        except Exception as e:
            print(f"[WARN] EPICKitchensDataset failed ({e}), falling back to stub")
            ds = EPICKitchensStub(
                n_samples=n_samples, n_classes=n_classes, n_classes_noun=n_classes_noun,
                img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
                student_visual_feats=student_visual_feats, visual_feat_dim=visual_feat_dim,
            )
    else:
        ds = EPICKitchensStub(
            n_samples=n_samples, n_classes=n_classes, n_classes_noun=n_classes_noun,
            img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            student_visual_feats=student_visual_feats, visual_feat_dim=visual_feat_dim,
        )
    sampler = _dist_sampler(ds, split, distributed)
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=(sampler is None and split == "train"), sampler=sampler,
                      num_workers=num_workers, pin_memory=(num_workers > 0),
                      persistent_workers=(num_workers > 0))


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
    n_classes_noun: int = 300,
    n_samples: int = 1024,
    visual_feat_dir: Optional[str] = None,
    audio_feat_dir: Optional[str] = None,
    feat_stride: int = 12,
    num_workers: int = 2,
    distributed: bool = False,
    epic_audio_root: Optional[str] = None,
    student_visual_feats: bool = False,
    visual_feat_dim: int = 2048,
    **kwargs,
) -> DataLoader:
    """Build a sequence EPIC-KITCHENS DataLoader; falls back to stub if root is unset."""
    base: Dataset
    if epic_root and os.path.isdir(epic_root):
        _annot = annot_dir or os.path.dirname(epic_root)
        _audio_feat  = os.path.join(audio_feat_dir,  split) if audio_feat_dir  and os.path.isdir(os.path.join(audio_feat_dir,  split)) else audio_feat_dir
        _visual_feat = os.path.join(visual_feat_dir, split) if visual_feat_dir and os.path.isdir(os.path.join(visual_feat_dir, split)) else visual_feat_dir
        try:
            base = EPICKitchensDataset(
                root=epic_root, annot_dir=_annot, split=split,
                img_size=img_size, audio_T=audio_T,
                behavior_T=behavior_T, n_classes=n_classes,
                n_classes_noun=n_classes_noun,
                visual_feat_dir=_visual_feat,
                audio_feat_dir=_audio_feat,
                feat_stride=feat_stride,
                audio_root=epic_audio_root,
                student_visual_feats=student_visual_feats,
                train=(split == "train"),
            )
            print(f"[EPIC seq] {split}: {len(base)} segments")
        except Exception as e:
            print(f"[WARN] EPICKitchensDataset failed ({e}), falling back to stub")
            base = EPICKitchensStub(
                n_samples=n_samples * T, n_classes=n_classes, n_classes_noun=n_classes_noun,
                img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
                student_visual_feats=student_visual_feats, visual_feat_dim=visual_feat_dim,
            )
    else:
        base = EPICKitchensStub(
            n_samples=n_samples * T, n_classes=n_classes, n_classes_noun=n_classes_noun,
            img_size=img_size, audio_T=audio_T, behavior_T=behavior_T,
            student_visual_feats=student_visual_feats, visual_feat_dim=visual_feat_dim,
        )
    ds = SequenceDatasetWrapper(base, T=T, train=(split == "train"))
    sampler = _dist_sampler(ds, split, distributed)
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=(sampler is None and split == "train"), sampler=sampler,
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
    distributed: bool = False,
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
    sampler = _dist_sampler(ds, split, distributed)
    return DataLoader(
        ds, batch_size=batch_size,
        shuffle=(sampler is None and split == "train"), sampler=sampler, num_workers=0,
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
    distributed: bool = False,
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
    sampler = _dist_sampler(ds, split, distributed)
    return DataLoader(
        ds, batch_size=batch_size,
        shuffle=(sampler is None and split == "train"), sampler=sampler, num_workers=0,
    )
