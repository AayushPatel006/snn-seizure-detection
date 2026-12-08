"""v3: train and test on a subset of electrodes (e.g. a 4-channel wearable).

ChannelSubset wraps a (C, N) array or memmap and exposes only some rows,
without loading the recording into memory.
"""
from __future__ import annotations

import numpy as np

from .synthetic import CHANNELS_18

# Named channel sets. Bipolar pairs from the standard 18-channel montage.
CHANNEL_SETS = {
    "all18": CHANNELS_18,
    # temporal chains: where most CHB-MIT seizures are visible; fits behind-the-ear devices
    "temporal8": ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2"],
    # 4-channel wearable headband: one front-temporal and one back-temporal pair per side
    "wearable4": ["F7-T7", "T7-P7", "F8-T8", "T8-P8"],
    # left hemisphere only (8 channels) and right hemisphere only (8 channels)
    "left8": ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1"],
    "right8": ["FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2"],
    # midline only: 2 channels, a deliberately extreme case
    "midline2": ["FZ-CZ", "CZ-PZ"],
}


class ChannelSubset:
    def __init__(self, data, idx):
        self._d = data
        self._idx = np.asarray(idx, dtype=np.int64)

    @property
    def shape(self):
        return (len(self._idx), self._d.shape[1])

    @property
    def dtype(self):
        return self._d.dtype

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            rows, cols = key
            out = np.asarray(self._d[:, cols])[self._idx]
            return out[rows]
        return np.asarray(self._d)[self._idx][key]

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self._d)[self._idx]
        return a.astype(dtype) if dtype is not None else a


def select_channels(data_by_patient: dict, channels) -> dict:
    """channels: a CHANNEL_SETS key or an explicit list of channel names."""
    names = CHANNEL_SETS[channels] if isinstance(channels, str) else list(channels)
    for recs in data_by_patient.values():
        for r in recs:
            idx = [r.channels.index(n) for n in names]
            r.data = ChannelSubset(r.data, idx)
            r.channels = list(names)
    return data_by_patient
