"""Common recording container used by every dataset loader.

A Recording is one continuous EEG file: data (C x N, float32, already
preprocessed to the model sampling rate), the sampling rate, and the
annotated seizure intervals in seconds. Everything downstream (windowing,
alarm rule, event metrics) only sees Recordings, so CHB-MIT, synthetic data
and any future dataset are scored identically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class Recording:
    patient: str
    name: str
    data: np.ndarray            # (C, N) float32/float16, may be a memmap
    fs: float
    seizures: List[Tuple[float, float]] = field(default_factory=list)  # (onset_s, offset_s)
    channels: List[str] = field(default_factory=list)

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def duration(self) -> float:
        return self.data.shape[1] / self.fs

    @property
    def has_seizure(self) -> bool:
        return len(self.seizures) > 0

    def seizure_seconds(self) -> float:
        return float(sum(off - on for on, off in self.seizures))

    def __repr__(self) -> str:  # keep logs readable
        return (f"Recording({self.patient}/{self.name}, C={self.n_channels}, "
                f"{self.duration/60:.1f} min, seizures={len(self.seizures)})")
