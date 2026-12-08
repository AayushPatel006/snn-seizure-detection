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
`readout_s` seconds.

v2 additions
------------
* streaming=True: at test time the network runs *continuously* over each
  whole recording, carrying neuron state from one moment to the next, instead
  of restarting from zero on every 2 s window. Decisions are still read out
  every stride seconds on the same time grid as the windowed models, and go
  through the same alarm rule. A recurrent SNN is a stateful filter, so this
  is how it would run on a device; the CNN cannot do this.
* seq_loss=True: train on longer windows (train_win_s) with a loss at *every*
  time step after a short burn-in, using per-step labels, so the network learns
  to switch on as soon as the seizure starts and to hold its state over time.
* rate_reg: one-sided firing-rate penalty. Only layers firing above
  target_rate are penalised, so the network is pushed towards sparse activity
  without being forced to fire.
"""
from __future__ import annotations

import numpy as np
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

    def forward(self, s_in, state=None):
        """s_in: (B, T, n_in). state: (v, s) from the previous chunk or None. Returns (spikes, state)."""
        B, T, _ = s_in.shape
        cur = self.norm(self.fc(s_in))          # precompute feed-forward currents for all t
        beta = torch.sigmoid(self.beta_raw).clamp(0.5, 0.995)
        if state is None:
            v = cur.new_zeros(B, cur.shape[-1])
            s = cur.new_zeros(B, cur.shape[-1])
        else:
            v, s = state
        out = []
        for t in range(T):
            i_t = cur[:, t]
            if self.rec is not None:
                i_t = i_t + self.rec(s)
            v = beta * v + i_t - self.thr * s
            s = spike_fn(v - self.thr, self.slope)
            out.append(s)
        return self.drop(torch.stack(out, 1)), (v, s)


class RecurrentSNN(nn.Module):
    kind = "snn"

    def __init__(self, n_channels=18, fs=128.0, hidden=(128, 64), recurrent=True, encoding="delta",
                 delta_thr=0.3, beta_init=0.9, readout_beta=0.95, readout_s=0.5, dropout=0.1,
                 slope=10.0, rate_reg=0.0, target_rate=0.05, streaming=False, seq_loss=False,
                 train_win_s=None, burn_in_s=1.0, stream_chunk_s=8.0, stream_batch=16, seq_neg_weight=1.0):
        super().__init__()
        self.encoding, self.delta_thr = encoding, delta_thr
        self.fs = fs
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
        self.streaming, self.seq_loss = streaming, seq_loss
        self.train_win_s = train_win_s
        self.burn_in_steps = int(round(burn_in_s * fs))
        self.stream_chunk = int(round(stream_chunk_s * fs))
        self.stream_batch = stream_batch
        self.seq_neg_weight = seq_neg_weight   # >1 penalises false-positive steps more (seq_loss only)
        self._last_rates = []
        self.reset_rate_meter()

    # ---------------- core ----------------
    def per_step_logits(self, x, state=None, return_state=False):
        """x: (B, C, T) scaled EEG -> logits (B, T). state carries over between chunks."""
        st = state or {}
        if self.encoding == "delta":
            s, ref = delta_modulate(x, self.delta_thr, ref=st.get("ref"), return_ref=True)
        else:
            s, ref = x, None
        s = s.transpose(1, 2)  # (B, T, Cin)
        rates, new_layers = [], []
        for i, layer in enumerate(self.layers):
            s, ls = layer(s, st.get("layers", [None] * len(self.layers))[i])
            new_layers.append(ls)
            rates.append(s.mean())
        self._last_rates = rates
        self._meter_add(rates, s.shape[0] * s.shape[1])
        z = self.readout(s).squeeze(-1)     # (B, T)
        u = st.get("u", torch.zeros_like(z[:, 0]))
        out = []
        for t in range(z.shape[1]):          # leaky integrator readout (causal exponential smoothing)
            u = self.readout_beta * u + (1 - self.readout_beta) * z[:, t]
            out.append(u)
        logits = torch.stack(out, 1)
        if return_state:
            return logits, {"ref": ref, "layers": new_layers, "u": u}
        return logits

    def forward(self, x):
        """Window decision: mean readout over the last readout_s seconds."""
        u = self.per_step_logits(x)
        return u[:, -self.readout_steps:].mean(1)

    # ---------------- streaming inference ----------------
    @torch.no_grad()
    def stream(self, x_full: np.ndarray, device=None) -> np.ndarray:
        """Run continuously over whole recordings.

        x_full: (B, C, N) scaled EEG (numpy, may be several recordings padded to the
        same length). Returns per-step logits (B, N) as numpy. State is carried
        across chunks, so the output equals running per_step_logits on the full
        sequence at once (tested in tests/test_streaming.py)."""
        device = device or next(self.parameters()).device
        B, C, N = x_full.shape
        out = np.empty((B, N), dtype=np.float32)
        state = None
        for a in range(0, N, self.stream_chunk):
            xb = torch.from_numpy(np.ascontiguousarray(x_full[:, :, a:a + self.stream_chunk])).to(device)
            u, state = self.per_step_logits(xb, state, return_state=True)
            out[:, a:a + xb.shape[-1]] = u.cpu().numpy()
        return out

    # ---------------- regularisation / diagnostics ----------------
    def reg_loss(self):
        if not self.rate_reg or not self._last_rates:
            return 0.0
        return self.rate_reg * sum(torch.relu(r - self.target_rate) ** 2 for r in self._last_rates)

    def reset_rate_meter(self):
        self._rate_sum, self._rate_n = None, 0

    def _meter_add(self, rates, n):
        if self.training:
            return
        r = np.array([float(x.detach()) for x in rates])
        self._rate_sum = r * n if self._rate_sum is None else self._rate_sum + r * n
        self._rate_n += n

    def mean_test_rates(self):
        """Mean firing rate per hidden layer over everything run since reset_rate_meter()."""
        if self._rate_sum is None or self._rate_n == 0:
            return None
        return (self._rate_sum / self._rate_n).tolist()

    def head_parameters(self):
        return self.readout.parameters()

    def firing_rates(self):
        return [float(r.detach()) for r in self._last_rates]
