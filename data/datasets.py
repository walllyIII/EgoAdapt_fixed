"""
data/datasets.py
Minimal dataset stubs for EPIC-KITCHENS (AR), EasyCom (ASL), AEA (BA).
Fixed: __getitem__ returns correctly sized tensors; DataLoader collation works
       without custom collate_fn for the stub case.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional


class EPICKitchensStub(Dataset):
    """
    Stub for EPIC-KITCHENS features used in Stage-1 AR training.
    Replace with real feature loading once you have TIM-extracted features.

    Yields a single-frame sample:
        I  : (3, 224, 224)
        A  : (1, 128)         – 1-channel log-mel strip
        B  : (16, 3)          – 16 head-pose unit vectors
        y  : int label
        teacher_inputs: dict with dummy tensors (TIMTeacher will ignore if fallback)
    """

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
        self.img_size  = img_size
        self.audio_T   = audio_T
        self.behavior_T = behavior_T

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        I = torch.randn(3, self.img_size, self.img_size)
        A = torch.randn(1, self.audio_T)
        B = torch.randn(self.behavior_T, 3)
        y = torch.randint(0, self.C, ()).long()
        teacher_inputs = {
            "video_features": torch.randn(1, 512),
            "audio_features": torch.randn(1, 512),
            "labels":         y.unsqueeze(0),
        }
        return {"I": I, "A": A, "B": B, "y": y, "teacher_inputs": teacher_inputs}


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
        y     = frames[-1]["y"]                         # label of last frame
        return {
            "I_seq":  I_seq,
            "A_seq":  A_seq,
            "B_seq":  B_seq,
            "y":      y,
            "y_asl":  y,   # reuse for stub
            "y_ba":   y,
        }


class EasyComStub(Dataset):
    """Stub for EasyCom ASL dataset."""

    def __init__(self, n_samples=64, n_classes_asl=2, T=8, img_size=224):
        self.n = n_samples
        self.C = n_classes_asl
        self.T = T
        self.img_size = img_size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "I_seq":  torch.randn(self.T, 3, self.img_size, self.img_size),
            "A_seq":  torch.randn(self.T, 1, 128),
            "B_seq":  torch.randn(self.T, 16, 3),
            "y":      torch.randint(0, self.C, ()).long(),
            "y_asl":  torch.randint(0, self.C, ()).long(),
            "y_ba":   torch.randint(0, 20,     ()).long(),
        }


def build_epic_loader(batch_size=8, T=1, **kwargs) -> DataLoader:
    ds = EPICKitchensStub(**kwargs)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def build_epic_seq_loader(batch_size=4, T=8, **kwargs) -> DataLoader:
    base = EPICKitchensStub(**kwargs)
    ds   = SequenceDatasetWrapper(base, T=T)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)
