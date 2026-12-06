"""Step 4: recurrent spiking neural network trained with surrogate gradients.

Architecture (defaults):
    delta-modulated spikes (2C) -> recurrent LIF layer (H1) -> LIF layer (H2)
    -> leaky-integrator readout (non-spiking) -> logit at every time step

LIF dynamics, per neuron, per step:
    v[t] = beta * v[t-1] + I[t] - thr * s[t-1]        (soft reset)
    s[t] = H(v[t] - thr)                               (Heaviside spike)
with I[t] = W_in s_in[t] + W_rec s[t-1]. beta is learned per neuron.
H has no useful gradient, so backprop uses the fast-sigmoid surrogate
dH/dv ~ 1 / (1 + slope*|v - thr|)^2  (Zenke & Ganguli, 2018).

The readout produces a seizure logit at *every* time step. The window
decision used by the alarm rule is the mean readout over the last
`readout_s` seconds of the window, so the network is pushed to reflect the
current state rather than the start of the window.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..encoding import delta_modulate


class FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, slope):
        ctx.save_for_backward(v)
        ctx.slope = slope
        return (v > 0).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1.0 + ctx.slope * v.abs()) ** 2, None


spike_fn = FastSigmoidSpike.apply


def _beta_param(n, beta_init):
    raw = torch.full((n,), float(torch.logit(torch.tensor(beta_init))))
    return nn.Parameter(raw)


class LIFLayer(nn.Module):
    def __init__(self, n_in, n_out, recurrent=True, beta_init=0.9, thr=1.0, slope=10.0, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)
        self.rec = nn.Linear(n_out, n_out, bias=False) if recurrent else None
        if self.rec is not None:
            nn.init.orthogonal_(self.rec.weight, gain=0.5)
        self.beta_raw = _beta_param(n_out, beta_init)
        self.thr, self.slope = thr, slope
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(n_out)   # applied to input currents; stabilises firing across patients

    def forward(self, s_in):  # s_in: (B, T, n_in)
        B, T, _ = s_in.shape
        cur = self.norm(self.fc(s_in))          # precompute feed-forward currents for all t
        beta = torch.sigmoid(self.beta_raw).clamp(0.5, 0.995)
        v = cur.new_zeros(B, cur.shape[-1])
        s = cur.new_zeros(B, cur.shape[-1])
        out = []
        for t in range(T):
            i_t = cur[:, t]
            if self.rec is not None:
                i_t = i_t + self.rec(s)
            v = beta * v + i_t - self.thr * s
            s = spike_fn(v - self.thr, self.slope)
            out.append(s)
        return self.drop(torch.stack(out, 1))


class RecurrentSNN(nn.Module):
    kind = "snn"

    def __init__(self, n_channels=18, fs=128.0, hidden=(128, 64), recurrent=True, encoding="delta",
                 delta_thr=0.3, beta_init=0.9, readout_beta=0.95, readout_s=0.5, dropout=0.1,
                 slope=10.0, rate_reg=0.0, target_rate=0.05):
        super().__init__()
        self.encoding, self.delta_thr = encoding, delta_thr
        n_in = 2 * n_channels if encoding == "delta" else n_channels
        layers = []
        for i, h in enumerate(hidden):
            layers.append(LIFLayer(n_in, h, recurrent=recurrent and i == 0, beta_init=beta_init,
                                   slope=slope, dropout=dropout))
            n_in = h
        self.layers = nn.ModuleList(layers)
        self.readout = nn.Linear(n_in, 1)
        self.readout_beta = readout_beta
        self.readout_steps = max(1, int(round(readout_s * fs)))
        self.rate_reg, self.target_rate = rate_reg, target_rate
        self._last_rates = []

    def encode(self, x):
        if self.encoding == "delta":
            return delta_modulate(x, self.delta_thr)
        return x  # "current" ablation: analog input injected as current

    def per_step_logits(self, x):
        """x: (B, C, T) scaled EEG -> logits (B, T)."""
        s = self.encode(x).transpose(1, 2)  # (B, T, Cin)
        rates = []
        for layer in self.layers:
            s = layer(s)
            rates.append(s.mean())
        self._last_rates = rates
        z = self.readout(s).squeeze(-1)     # (B, T)
        # leaky integrator readout (causal exponential smoothing)
        u = torch.zeros_like(z[:, 0])
        out = []
        for t in range(z.shape[1]):
            u = self.readout_beta * u + (1 - self.readout_beta) * z[:, t]
            out.append(u)
        return torch.stack(out, 1)

    def forward(self, x):
        u = self.per_step_logits(x)
        return u[:, -self.readout_steps:].mean(1) * 1.0

    def reg_loss(self):
        if not self.rate_reg or not self._last_rates:
            return 0.0
        return self.rate_reg * sum((r - self.target_rate) ** 2 for r in self._last_rates)

    def head_parameters(self):
        return self.readout.parameters()

    def firing_rates(self):
        return [float(r.detach()) for r in self._last_rates]
