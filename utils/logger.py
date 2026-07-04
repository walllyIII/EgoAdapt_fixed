"""
utils/logger.py
Lightweight training logger: prints to stdout and optionally writes a CSV.
No tensorboard dependency required (opt-in).
"""

import os
import csv
import time
from typing import Dict, Optional


class TrainLogger:
    """
    Logs loss dicts to stdout and a CSV file.

    Usage:
        logger = TrainLogger("checkpoints/run1/log.csv")
        logger.log(stage=1, epoch=0, step=10, losses={"loss": 0.5, "ce": 0.3})
    """

    def __init__(self, csv_path: Optional[str] = None, print_every: int = 10):
        self.csv_path    = csv_path
        self.print_every = print_every
        self._writer     = None
        self._file       = None
        self._fieldnames = None
        self._step_0     = time.time()

        if csv_path:
            os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    def _init_csv(self, fieldnames):
        self._fieldnames = fieldnames
        self._file       = open(self.csv_path, "w", newline="")
        self._writer     = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()

    def log(
        self,
        stage: int,
        epoch: int,
        step: int,
        losses: Dict[str, float],
        extra: Optional[Dict] = None,
    ) -> None:
        row = {"stage": stage, "epoch": epoch, "step": step, **losses}
        if extra:
            row.update(extra)

        # CSV
        if self.csv_path:
            if self._writer is None:
                self._init_csv(list(row.keys()))
            # Add any new keys that didn't exist at init
            new_keys = [k for k in row if k not in self._fieldnames]
            if new_keys:
                self._fieldnames.extend(new_keys)
            self._writer.writerow({k: row.get(k, "") for k in self._fieldnames})
            self._file.flush()

        # Stdout
        if step % self.print_every == 0:
            elapsed = time.time() - self._step_0
            loss_str = "  ".join(f"{k}={v:.4f}" for k, v in losses.items())
            print(f"  [S{stage} e{epoch:02d} s{step:05d}  {elapsed:6.1f}s]  {loss_str}")

    def close(self):
        if self._file:
            self._file.close()

    def __del__(self):
        self.close()


class NullLogger:
    """No-op logger used by non-main DDP ranks so only rank 0 writes the CSV/stdout."""

    def log(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass
