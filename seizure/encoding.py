"""Step 3: spike encoding by delta modulation.

Delta (step-forward) modulation, per channel: keep a reference level; when
the signal rises more than `thr` above it, emit an UP spike and raise the
reference by `thr`; when it falls more than `thr` below, emit a DOWN spike
and lower it. Each EEG channel becomes two spike trains (UP, DOWN), so 18
channels -> 36 spiking inputs. The encoder is causal and sample-by-sample,
so it works unchanged in a streaming deployment.

`thr` is in units of the scaled signal (robust z-score), so one value works
across channels and patients.

v2: the reference level can be passed in and returned, so a recording can be
encoded chunk by chunk (streaming) with exactly the same spikes as encoding it
in one go.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def delta_modulate(x: torch.Tensor, thr: float = 0.3, ref: torch.Tensor | None = None,
                   return_ref: bool = False, max_spikes_per_step: int = 1):
    """x: (B, C, T) -> spikes (B, 2C, T) in {0,1}; order [UP_0..UP_C-1, DOWN_0..DOWN_C-1].

    ref: (B, C) reference carried over from the previous chunk; None starts a new
    recording (reference = first sample, no spike at t = 0)."""
    B, C, T = x.shape
    start = 0
    if ref is None:
        ref = x[:, :, 0].clone()
        start = 1
    up = torch.zeros_like(x)
    dn = torch.zeros_like(x)
    for t in range(start, T):
        d = x[:, :, t] - ref
        n_up = torch.clamp(torch.floor(d / thr), 0, max_spikes_per_step)
        n_dn = torch.clamp(torch.floor(-d / thr), 0, max_spikes_per_step)
        ref = ref + thr * (n_up - n_dn)
        up[:, :, t] = n_up
        dn[:, :, t] = n_dn
    s = torch.cat([up, dn], dim=1)
    if max_spikes_per_step == 1:
        s = (s > 0).float()
    return (s, ref) if return_ref else s


def spike_rate(spikes: torch.Tensor) -> float:
    return float(spikes.mean())
