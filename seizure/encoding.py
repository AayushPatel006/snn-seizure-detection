"""Step 3: spike encoding by delta modulation.

Delta (step-forward) modulation, per channel: keep a reference level; when
the signal rises more than `thr` above it, emit an UP spike and raise the
reference by `thr`; when it falls more than `thr` below, emit a DOWN spike
and lower it. Each EEG channel becomes two spike trains (UP, DOWN), so 18
channels -> 36 spiking inputs. The encoder is causal and sample-by-sample,
so it works unchanged in a streaming deployment.

`thr` is in units of the scaled signal (robust z-score), so one value works
across channels and patients.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def delta_modulate(x: torch.Tensor, thr: float = 0.3, max_spikes_per_step: int = 1) -> torch.Tensor:
    """x: (B, C, T) -> spikes (B, 2C, T) in {0,1}; channel order [UP_0..UP_C-1, DOWN_0..DOWN_C-1]."""
    B, C, T = x.shape
    ref = x[:, :, 0].clone()
    up = torch.zeros_like(x)
    dn = torch.zeros_like(x)
    for t in range(1, T):
        d = x[:, :, t] - ref
        n_up = torch.clamp(torch.floor(d / thr), 0, max_spikes_per_step)
        n_dn = torch.clamp(torch.floor(-d / thr), 0, max_spikes_per_step)
        ref = ref + thr * (n_up - n_dn)
        up[:, :, t] = n_up
        dn[:, :, t] = n_dn
    s = torch.cat([up, dn], dim=1)
    return (s > 0).float() if max_spikes_per_step == 1 else s


def spike_rate(spikes: torch.Tensor) -> float:
    return float(spikes.mean())
