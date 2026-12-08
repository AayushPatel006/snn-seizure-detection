"""Step 2b: short overlapping causal windows.

A window ending at time t covers [t - W, t]. Its label is 1 if t lies inside
an annotated seizure, i.e. the window answers "is a seizure happening *now*?".
Each model emits one probability per window end, every `stride` seconds, and
the alarm rule consumes that stream. All models share the same windows.
"""
from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from .data.recording import Recording


def window_ends(rec: Recording, win_s: float, stride_s: float) -> np.ndarray:
    """Window end times in seconds."""
    return np.arange(win_s, rec.duration + 1e-9, stride_s)


def labels_at(times: np.ndarray, seizures) -> np.ndarray:
    y = np.zeros(len(times), dtype=np.int64)
    for on, off in seizures:
        y[(times >= on) & (times <= off)] = 1
    return y


class WindowIndex:
    """Index of (recording, end_sample, label) across many recordings."""

    def __init__(self, recordings: List[Recording], win_s: float, stride_s: float,
                 exclude_postictal_s: float = 0.0, onset_s: float = 10.0):
        self.recs = recordings
        self.win_s, self.stride_s = win_s, stride_s
        rows = []
        for ri, r in enumerate(recordings):
            t = window_ends(r, win_s, stride_s)
            y = labels_at(t, r.seizures)
            onset = np.zeros_like(y)   # window ends in the first `onset_s` seconds of a seizure
            for on, off in r.seizures:
                onset[(t >= on) & (t <= min(on + onset_s, off))] = 1
            keep = np.ones_like(y, dtype=bool)
            if exclude_postictal_s > 0:  # post-ictal EEG is abnormal; keep it out of training negatives
                for on, off in r.seizures:
                    keep &= ~((t > off) & (t <= off + exclude_postictal_s))
            ends = np.round(t * r.fs).astype(np.int64)
            rows.append(np.stack([np.full(keep.sum(), ri), ends[keep], y[keep], onset[keep]], 1))
        self.rows = np.concatenate(rows) if rows else np.zeros((0, 4), np.int64)

    @property
    def labels(self):
        return self.rows[:, 2]

    def balanced_sample(self, n: int, pos_fraction: float, rng: np.random.Generator,
                        onset_fraction: float = 0.0) -> np.ndarray:
        """Class-balanced sample. onset_fraction (v2): share of the *positive* draws taken
        from the first seconds of each seizure, where detection latency is decided."""
        pos = np.where(self.labels == 1)[0]
        neg = np.where(self.labels == 0)[0]
        ons = np.where(self.rows[:, 3] == 1)[0]
        n_pos = min(int(n * pos_fraction), max(len(pos), 1) * 50)
        n_on = int(n_pos * onset_fraction) if len(ons) else 0
        oi = rng.choice(ons, n_on, replace=len(ons) < n_on) if n_on else np.array([], int)
        pi = rng.choice(pos, n_pos - n_on, replace=len(pos) < n_pos - n_on) if len(pos) else np.array([], int)
        ni = rng.choice(neg, n - len(pi) - len(oi), replace=len(neg) < n - len(pi) - len(oi))
        idx = np.concatenate([oi, pi, ni]).astype(np.int64)
        rng.shuffle(idx)
        return idx


class WindowDataset(Dataset):
    """Returns (window, label). label = label at the window end, or (seq_labels=True)
    a per-sample label vector of the same length as the window."""

    def __init__(self, index: WindowIndex, rows: np.ndarray, scaler, augment: bool = False, seed=0,
                 seq_labels: bool = False):
        self.index, self.rows, self.scaler, self.augment = index, rows, scaler, augment
        self.seq_labels = seq_labels
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ri, end, y, _ = self.index.rows[self.rows[i]]
        r = self.index.recs[ri]
        n = int(round(self.index.win_s * r.fs))
        w = self.scaler(r.data[:, end - n:end])
        if self.augment:  # light amplitude jitter + noise
            w = w * self.rng.uniform(0.8, 1.2, (w.shape[0], 1)).astype(np.float32)
            w = w + 0.05 * self.rng.standard_normal(w.shape).astype(np.float32)
        x = torch.from_numpy(np.ascontiguousarray(w))
        if self.seq_labels:
            ts = np.arange(end - n + 1, end + 1) / r.fs
            return x, torch.from_numpy(labels_at(ts, r.seizures).astype(np.float32))
        return x, torch.tensor(float(y))


def iter_recording_windows(rec: Recording, scaler, win_s, stride_s, batch_size=512):
    """Yield (end_times, batch tensor) over a full recording for streaming-style inference."""
    t = window_ends(rec, win_s, stride_s)
    n = int(round(win_s * rec.fs))
    ends = np.round(t * rec.fs).astype(np.int64)
    for s in range(0, len(t), batch_size):
        e = ends[s:s + batch_size]
        lo = e[0] - n
        block = scaler(rec.data[:, lo:e[-1]])
        # strided view: every window is a slice of the same contiguous block
        offs = e - lo - n
        xb = np.stack([block[:, o:o + n] for o in offs])
        yield t[s:s + batch_size], torch.from_numpy(xb)
