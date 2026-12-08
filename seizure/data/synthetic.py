"""Synthetic multi-patient EEG used to smoke-test the full pipeline before
real data is available. It is NOT a substitute for CHB-MIT results.

Each synthetic patient has its own background rhythm, seizure frequency,
focal channels and artifact rate. Seizures start focal and low-amplitude,
then spread and grow over several seconds (so detection latency is a
meaningful quantity), and the background contains eye-blink and muscle
artifacts that can trigger false alarms.
"""
from __future__ import annotations

import numpy as np

from .recording import Recording

CHANNELS_18 = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
               "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
               "FZ-CZ", "CZ-PZ"]
FRONTAL = [0, 4, 8, 12]


def _pink(rng, C, N):
    f = np.fft.rfftfreq(N)
    f[0] = f[1]
    spec = (rng.standard_normal((C, f.size)) + 1j * rng.standard_normal((C, f.size))) / np.sqrt(f)
    x = np.fft.irfft(spec, n=N, axis=1)
    return x / x.std(axis=1, keepdims=True)


def _patient_params(rng, pid):
    focus_center = rng.integers(0, 18)
    return dict(
        alpha_f=rng.uniform(8.5, 11.5),
        sz_f=rng.uniform(3.0, 7.0),             # seizure rhythm (Hz)
        sz_amp=rng.uniform(1.0, 2.0),
        focus=sorted({int(focus_center), int((focus_center + 1) % 18), int((focus_center + 4) % 18)}),
        spread_s=rng.uniform(3.0, 10.0),        # time for seizure to reach all channels
        ramp_s=rng.uniform(5.0, 15.0),           # amplitude ramp
        blink_rate=rng.uniform(4, 12) / 60,     # per second
        muscle_rate=rng.uniform(0.5, 2.0) / 60,
        mimic_rate=rng.uniform(1.0, 3.0) / 60,  # rhythmic non-seizure bursts (hard negatives)
    )


def make_recording(rng, pid, rid, params, duration_s=600, fs=128.0, n_seizures=1):
    C, N = 18, int(duration_s * fs)
    t = np.arange(N) / fs
    x = _pink(rng, C, N)
    alpha = np.sin(2 * np.pi * params["alpha_f"] * t + rng.uniform(0, 2 * np.pi, (C, 1)))
    x += 0.6 * alpha * np.r_[np.full(8, 0.4), np.full(8, 1.0), np.full(2, 0.7)][:, None]

    # artifacts
    for _ in range(rng.poisson(params["blink_rate"] * duration_s)):
        c = rng.uniform(0, duration_s - 1)
        g = np.exp(-0.5 * ((t - c) / 0.12) ** 2)
        x[FRONTAL] += rng.uniform(4, 8) * g
    for _ in range(rng.poisson(params["muscle_rate"] * duration_s)):
        s = rng.uniform(0, duration_s - 3); d = rng.uniform(0.5, 3)
        m = (t > s) & (t < s + d)
        chans = rng.choice(C, size=rng.integers(3, 9), replace=False)
        x[np.ix_(chans, np.where(m)[0])] += rng.uniform(1.5, 3) * rng.standard_normal((len(chans), m.sum()))
    for _ in range(rng.poisson(params["mimic_rate"] * duration_s)):
        s = rng.uniform(0, duration_s - 4); d = rng.uniform(1, 3)
        m = (t > s) & (t < s + d)
        chans = rng.choice(C, size=3, replace=False)
        x[np.ix_(chans, np.where(m)[0])] += 1.5 * np.sin(2 * np.pi * params["sz_f"] * 1.3 * t[m])

    seizures = []
    if n_seizures:
        slots = np.linspace(60, duration_s - 120, n_seizures + 1)
        for i in range(n_seizures):
            on = rng.uniform(slots[i], slots[i + 1] - 0)
            dur = rng.uniform(20, 70)
            off = min(on + dur, duration_s - 5)
            seizures.append((float(on), float(off)))
            m = (t >= on) & (t < off)
            tt = t[m] - on
            f_inst = params["sz_f"] * (1.3 - 0.4 * tt / max(dur, 1))      # frequency slows over the seizure
            phase = 2 * np.pi * np.cumsum(f_inst) / fs
            wave = np.sin(phase) + 0.5 * np.sign(np.sin(phase)) * (np.sin(phase) > 0.8)  # spike-wave-ish
            ramp = np.clip(tt / params["ramp_s"], 0.15, 1.0)
            end_taper = np.clip((off - t[m]) / 2.0, 0, 1)
            for c in range(C):
                delay = 0.0 if c in params["focus"] else rng.uniform(0.3, 1.0) * params["spread_s"]
                gain = np.clip((tt - delay) / 2.0, 0, 1) * (1.0 if c in params["focus"] else 0.6)
                x[c, m] += params["sz_amp"] * ramp * end_taper * gain * wave
    x *= 20.0  # rough microvolt scale
    return Recording(patient=f"syn{pid:02d}", name=f"syn{pid:02d}_{rid:02d}", data=x.astype(np.float32),
                     fs=fs, seizures=seizures, channels=list(CHANNELS_18))


def make_synthetic_dataset(n_patients=4, recs_per_patient=8, duration_s=600, fs=128.0,
                           seizure_rec_fraction=0.6, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for p in range(n_patients):
        params = _patient_params(rng, p)
        recs = []
        for r in range(recs_per_patient):
            n_sz = int(rng.random() < seizure_rec_fraction) + int(rng.random() < 0.15)
            recs.append(make_recording(rng, p, r, params, duration_s, fs, n_sz))
        if not any(r.has_seizure for r in recs[:3]) or sum(r.has_seizure for r in recs) < 3:
            # guarantee enough seizure files for train/val/test splits
            for i in range(min(3, len(recs))):
                j = min(i * 2, len(recs) - 1 - (2 - i)) if len(recs) >= 5 else i
                recs[j] = make_recording(rng, p, j, params, duration_s, fs, 1)
        out[f"syn{p:02d}"] = recs
    return out
