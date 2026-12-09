# Low-Latency Epileptic Seizure Detection with Spiking Neural Networks

Brain Inspired Computing term project — Aayush Patel, Li-Hua Peng, Rupkatha Chowdhury, Sritama Ghosh.

Recurrent SNN (delta-modulation spike encoding, LIF neurons, surrogate gradients) vs CNN and LSTM
baselines, all scored with the **same windows, alarm rule and event metrics**. Primary metric: detection latency.

```
Raw EEG -> causal filter (0.5-40 Hz, 60 Hz notch) -> 128 Hz -> 2 s windows every 0.5 s
        -> [SNN only] delta-modulation spikes (18 ch -> 36 spike trains)
        -> model -> seizure probability per window
        -> alarm: k=4 consecutive >= tau, 60 s refractory
        -> event sensitivity, FA/h, latency, AUROC/AUPRC
```

## v3: more experiments (see CHANGES_v3.md)
Eight new experiments (rotating test seizures, window-length sweep, fewer electrodes, noise and lost
electrodes, weight quantization, alarm-rule sweep, early warnings, delay vs seizure length and SNN+CNN fusion).
No model or training rule changed, so v2 results stay reproducible.
```bash
python scripts/run.py --config configs/chbmit_v3_core.yaml
python scripts/report.py results/chbmit_v3_core
python scripts/analyze_preds.py results/chbmit_v3_core
```

## v2: improved SNN (see CHANGES_v2.md)
New model `snn_stream` runs continuously over each recording with carried neuron state, is trained with a
loss at every time step, and uses delta threshold 0.5. `snn_stream_sparse` adds a firing-rate penalty.
The alarm threshold is now chosen robustly, and training over-samples seizure onsets; both apply to all models.
```bash
python scripts/run.py --config configs/chbmit_v2.yaml
python scripts/report.py results/chbmit_v2
```

## Setup
```bash
pip install -r requirements.txt
python -m pytest -q tests          # 11 tests: alarm rule, metrics, encoder, parser, streaming == one pass
```

## 1. Smoke test (no download, ~1 h on 2 CPU cores, minutes on a GPU box)
```bash
python scripts/run.py --config configs/synthetic.yaml
python scripts/report.py results/synthetic
```
Synthetic EEG only checks that the pipeline works. Its numbers are not results.

## 2. CHB-MIT
```bash
bash scripts/download_chbmit.sh data/chbmit chb01 chb03 chb05 chb08 chb10
python scripts/preprocess_chbmit.py --root data/chbmit --cache data/cache --patients chb01 chb03 chb05 chb08 chb10
python scripts/run.py --config configs/chbmit_patient_specific.yaml    # Q1 + Q2
python scripts/run.py --config configs/chbmit_cross_patient.yaml       # Q3 (needs chb02, chb21 too)
python scripts/report.py results/chbmit_ps
```
SNN training is a Python loop over 256 time steps per window, so use a GPU (Colab, iLab, Amarel).
CUDA is used automatically when available; force it with `device: cuda` / `device: cpu` in the config.

## Layout
| Path | Pipeline step |
|---|---|
| `seizure/data/chbmit.py` | 1 raw EEG: summary parsing, 18-channel bipolar montage, EDF -> cached .npy |
| `seizure/data/segment_datasets.py` | Bonn / BEED segment loaders (window metrics only; no latency) |
| `seizure/data/synthetic.py` | synthetic multi-patient EEG for smoke tests |
| `seizure/preprocess.py` | 2 causal filtering, decimation, train-only robust scaling |
| `seizure/windows.py` | 2 causal windows, labels, balanced sampling, streaming inference |
| `seizure/encoding.py` | 3 delta modulation |
| `seizure/models/snn.py` | 4 recurrent LIF SNN + surrogate gradient |
| `seizure/models/baselines.py` | CNN, LSTM baselines |
| `seizure/train.py` | shared training loop, early stopping, per-recording prediction |
| `seizure/alarm.py` | 6 k-consecutive alarm rule |
| `seizure/metrics.py` | 7 event metrics, window metrics, threshold selection, tau sweep |
| `seizure/experiments.py` | Q1/Q2 patient-specific and Q3 leave-one-patient-out + adaptation |
| `scripts/report.py` | tables, figures, paired Wilcoxon latency test |

## Model variants (`model_list`)
`snn`, `cnn`, `lstm`, ablations `snn_norec` (no recurrence) and `snn_current` (no spike encoding),
and v2 `snn_stream`, `snn_stream_sparse` (any name starting with `snn` reads its settings from `models:`).
