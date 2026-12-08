"""v3: test-time stress tests. Nothing here changes training.

* PerturbedScaler: wraps the trained ChannelScaler and corrupts the scaled EEG
  before it reaches the model.
    noise_std      Gaussian noise, in units of the scaled signal (1.0 = one
                   robust standard deviation, i.e. as large as typical EEG)
    noise_band     "eeg" (default): noise is band-limited to 0.5-40 Hz, like
                   anything that passes the recording front end and our filter.
                   "white": full-band noise up to fs/2. This is unrealistic after
                   filtering and is very hard on delta encoding (it makes the
                   encoder fire on almost every sample); keep it only as an
                   extreme case.
    drop_channels  number of electrodes forced to zero (a lost electrode).
                   The same channels are dropped everywhere for one seed.
    scale          gain change (e.g. 0.5 = half-amplitude amplifier)
* quantize_model: post-training weight quantization to `bits` bits
  (symmetric, per output channel). Simulates storing the network on
  low-precision neuromorphic or edge hardware. Neuron state stays float.

Every perturbed run is scored with the tau chosen on clean validation data,
so the numbers show how a deployed model degrades.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy import signal


class PerturbedScaler:
    def __init__(self, scaler, noise_std=0.0, drop_channels=0, scale=1.0, n_channels=18, seed=0,
                 noise_band="eeg", fs=128.0):
        self.scaler = scaler
        self.noise_std, self.scale = float(noise_std), float(scale)
        self.noise_band = noise_band
        self._sos = (signal.butter(4, [0.5, min(40.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
                     if noise_band == "eeg" else None)
        self._warm = int(2 * fs)   # discard filter start-up transient
        rng = np.random.default_rng(seed + 7919)
        self.drop = np.sort(rng.choice(n_channels, size=int(drop_channels), replace=False)) if drop_channels else None
        self._rng = np.random.default_rng(seed + 104729)

    def __call__(self, w):
        y = self.scaler(w) * self.scale
        if self.noise_std > 0:
            y = y + self.noise_std * self._noise(y.shape)
        if self.drop is not None:
            y = y.copy()
            y[..., self.drop, :] = 0.0
        return y.astype(np.float32)

    def _noise(self, shape):
        if self._sos is None:
            return self._rng.standard_normal(shape).astype(np.float32)
        T = shape[-1]
        n = self._rng.standard_normal(shape[:-1] + (T + self._warm,))
        n = signal.sosfilt(self._sos, n, axis=-1)[..., self._warm:]
        n /= n.std() + 1e-12          # unit variance after filtering, so noise_std keeps its meaning
        return n.astype(np.float32)

    @staticmethod
    def name(p: dict) -> str:
        parts = [f"{k}={v}" for k, v in sorted(p.items())]
        return ",".join(parts) if parts else "clean"


@torch.no_grad()
def quantize_model(model, bits: int):
    """Return a copy whose weight matrices are rounded to `bits`-bit signed integers
    (symmetric, one scale per output row). Biases, LayerNorm/BatchNorm and neuron
    leak parameters stay in float, as on most fixed-point accelerators."""
    q = copy.deepcopy(model)
    levels = 2 ** (bits - 1) - 1
    for name, p in q.named_parameters():
        if p.dim() < 2:
            continue
        flat = p.reshape(p.shape[0], -1)
        s = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / levels
        flat.copy_(torch.round(flat / s).clamp(-levels, levels) * s)
    return q
