"""Step 2 of the pipeline: filtering and resampling.

All filters are *causal* (sosfilt / lfilter, not filtfilt) so that a decision
made at time t never uses samples after t. Zero-phase filtering would leak
future samples into a window and make the measured detection latency look
better than it could ever be in a real-time monitor.
"""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy import signal


def bandpass_notch(x: np.ndarray, fs: float, band=(0.5, 40.0), notch: float | None = 60.0,
                   order: int = 4) -> np.ndarray:
    """Causal band-pass + optional notch. x: (C, N)."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = band
    hi = min(hi, 0.45 * fs)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, x, axis=-1)
    if notch is not None and notch < fs / 2:
        b, a = signal.iirnotch(notch, Q=30.0, fs=fs)
        y = signal.lfilter(b, a, y, axis=-1)
    return y


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Downsample. Integer ratios use plain decimation (causal; the band-pass
    above already removed content above fs_out/2). Other ratios fall back to
    polyphase resampling."""
    if fs_in == fs_out:
        return x
    ratio = fs_in / fs_out
    if abs(ratio - round(ratio)) < 1e-9:
        return x[..., :: int(round(ratio))]
    a, b = int(round(fs_out * 1000)), int(round(fs_in * 1000))
    g = gcd(a, b)
    return signal.resample_poly(x, a // g, b // g, axis=-1)


def preprocess(x: np.ndarray, fs_in: float, fs_out: float = 128.0, band=(0.5, 40.0),
               notch: float | None = 60.0) -> np.ndarray:
    y = bandpass_notch(x, fs_in, band=band, notch=notch)
    y = resample(y, fs_in, fs_out)
    return y.astype(np.float32)


class ChannelScaler:
    """Per-channel robust scaling fitted on *training* recordings only."""

    def __init__(self, clip: float = 10.0):
        self.center = None
        self.scale = None
        self.clip = clip

    def fit(self, recordings, max_samples_per_rec: int = 200_000, seed: int = 0):
        rng = np.random.default_rng(seed)
        chunks = []
        for r in recordings:
            n = r.data.shape[1]
            idx = np.sort(rng.choice(n, size=min(n, max_samples_per_rec), replace=False))
            chunks.append(np.asarray(r.data[:, idx], dtype=np.float32))
        allx = np.concatenate(chunks, axis=1)
        self.center = np.median(allx, axis=1, keepdims=True).astype(np.float32)
        q75, q25 = np.percentile(allx, [75, 25], axis=1, keepdims=True)
        self.scale = ((q75 - q25) / 1.349 + 1e-6).astype(np.float32)  # IQR -> sigma
        return self

    def __call__(self, w: np.ndarray) -> np.ndarray:
        y = (np.asarray(w, dtype=np.float32) - self.center) / self.scale
        return np.clip(y, -self.clip, self.clip)

    def state_dict(self):
        return {"center": self.center.tolist(), "scale": self.scale.tolist(), "clip": self.clip}
