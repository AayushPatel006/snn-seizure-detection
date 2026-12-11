# Low-Latency Epileptic Seizure Detection with Spiking Neural Networks

Brain Inspired Computing term project (Rutgers, Fall 2026): Aayush Patel, Li-Hua Peng, Rupkatha Chowdhury, Sritama Ghosh.

A recurrent spiking neural network (delta-modulation spike encoding, LIF neurons, surrogate gradients) compared
against CNN and LSTM baselines on CHB-MIT scalp EEG. All models share the **same windows, alarm rule and
event-level scoring**; the primary metric is detection delay.

**Paper:** [`paper/SNN_Seizure_Detection_Term_Paper.pdf`](paper/SNN_Seizure_Detection_Term_Paper.pdf)

![Pipeline](paper/figures/fig1_architecture.png)

## Results at a glance

Rotating test (version 3): every one of 38 seizures in 7 CHB-MIT patients is tested once.

| Model | Seizures caught | False alarms / h | Delay vs CNN (seizures both caught) |
|---|---|---|---|
| SNN (streaming, sparse) | **36 / 38** | 1.30 | median +1.0 s slower (p = 0.036) |
| CNN | 33 / 38 | **0.79** | reference |

- **Reliability:** the SNN catches more seizures than the CNN, including short ones the CNN misses.
- **Speed:** the SNN is not faster than the CNN; it is faster than the LSTM.
- **Energy:** estimated at 1/86 of the CNN per second of monitoring (operation counts, not measured on hardware).
- **Robustness:** the SNN is the most sensitive model to added noise and lost electrodes; 4-bit weights are fine.
- **Best combination:** averaging SNN and CNN outputs gave 38/39 seizures at 0.55 false alarms/h with a 3.9 s mean delay.

Full results per version: [`results/v1_full`](results/v1_full), [`results/v2_full`](results/v2_full),
[`results/v3_full`](results/v3_full).

## Versions

| Version | What changed | Code notes | Results |
|---|---|---|---|
| v1 | Windowed recurrent SNN (delta 0.3), CNN and LSTM baselines, ablations, delta sweep, energy estimate | this README | `results/v1_full` |
| v2 | Robust alarm threshold, streaming SNN, per-step loss, onset sampling, delta 0.5, firing-rate penalty | [`CHANGES_v2.md`](CHANGES_v2.md) | `results/v2_full` |
| v3 | No model change; 8 experiments: rotating test, window length, electrode sets, noise and lost electrodes, quantization, alarm rule, early warnings, fusion | [`CHANGES_v3.md`](CHANGES_v3.md) | `results/v3_full` |

Git tags `v1.0`, `v2.0` and `v3.0` mark each version.

## Setup
```bash
pip install -r requirements.txt
python -m pytest -q tests          # 18 tests: alarm rule, metrics, encoder, parser, streaming, v3 features
```

## Run

**Smoke test** (synthetic EEG, no download; checks the pipeline only, its numbers are not results):
```bash
python scripts/run.py --config configs/synthetic_v3.yaml
python scripts/report.py results/synthetic_v3
```

**CHB-MIT data** (about 42.6 GB for all cases; the commands below fetch the 7 used here):
```bash
bash scripts/download_chbmit.sh data/chbmit chb01 chb02 chb03 chb05 chb08 chb10 chb21
python scripts/preprocess_chbmit.py --root data/chbmit --cache data/cache \
    --patients chb01 chb02 chb03 chb05 chb08 chb10 chb21
```

**Experiments** (use a GPU: Colab, iLab or Amarel; CUDA is picked up automatically):
```bash
# v1: patient-specific and unseen-patient tests
python scripts/run.py --config configs/chbmit_patient_specific.yaml
python scripts/run.py --config configs/chbmit_cross_patient.yaml
# v2: improved SNN
python scripts/run.py --config configs/chbmit_v2.yaml
python scripts/run.py --config configs/chbmit_cross_patient_v2.yaml
# v3: stress tests
python scripts/run.py --config configs/chbmit_v3_core.yaml        # window length, noise, lost electrodes, quantization
python scripts/run.py --config configs/chbmit_v3_cv.yaml          # rotating test of every seizure
python scripts/run.py --config configs/chbmit_v3_channels.yaml    # one electrode set per run: edit channels and out_dir
# tables, figures and post-hoc analyses for any results folder
python scripts/report.py results/chbmit_v3_core
python scripts/analyze_preds.py results/chbmit_v3_core
```
Approximate GPU time: v2 about 32 h for all runs; v3 core 6–8 h, rotating test about 10 h, 1–1.5 h per electrode set.
The Colab notebooks (`BIC_project.ipynb`, `BIC_project_results_v2.ipynb`, `SNN_v3_Colab.ipynb`) show how each
version was run in pieces within Colab session limits.

## Layout
| Path | What it does |
|---|---|
| `seizure/data/recording.py` | Recording container shared by every loader |
| `seizure/data/chbmit.py` | CHB-MIT summary parsing, 18-channel bipolar montage, EDF to cached .npy |
| `seizure/data/channels.py` | Electrode subsets (wearable 4, temporal 8, left/right 8, midline 2) |
| `seizure/data/segment_datasets.py` | Bonn / BEED loaders (not used in final results: no timeline, so no latency) |
| `seizure/data/synthetic.py` | Synthetic multi-patient EEG for smoke tests |
| `seizure/preprocess.py` | Causal filtering, decimation, train-only robust scaling |
| `seizure/windows.py` | Causal windows, labels, balanced and onset sampling, streaming inference |
| `seizure/encoding.py` | Delta-modulation spike encoder (streaming-safe) |
| `seizure/models/snn.py` | Recurrent LIF SNN, surrogate gradient, streaming mode, firing-rate penalty |
| `seizure/models/baselines.py` | CNN and LSTM baselines |
| `seizure/train.py` | Shared training loop, early stopping, per-recording prediction |
| `seizure/alarm.py` | k-consecutive alarm rule |
| `seizure/metrics.py` | Event and window metrics, threshold selection |
| `seizure/robustness.py` | Test-time noise, lost electrodes, weaker signal, weight quantization |
| `seizure/experiments.py` | Patient-specific, unseen-patient and rotating-test protocols |
| `scripts/run.py` | Runs a config |
| `scripts/report.py` | Tables, figures, paired Wilcoxon tests |
| `scripts/analyze_preds.py` | Alarm-rule sweep, early warnings, delay vs seizure length, SNN+CNN fusion |
| `configs/` | One YAML per experiment |
| `tests/` | Unit tests |
| `results/` | Final results for v1, v2, v3 |
| `paper/` | Term paper and its figures |

## Model variants (`model_list`)
`snn`, `cnn`, `lstm`; ablations `snn_norec` (no recurrence) and `snn_current` (no spike encoding);
v2 `snn_stream` and `snn_stream_sparse`; v3 window-length variants `cnn_w1`, `cnn_w4`, `lstm_w1`, `lstm_w4`. Any name starting with
`snn` reads its settings from the config's `models:` block.

## Data
CHB-MIT Scalp EEG Database, PhysioNet (https://physionet.org/content/chbmit/1.0.0/), released under the
Open Data Commons Attribution License v1.0. The EEG itself is not stored in this repository.

## Team
| Member | Main contributions |
|---|---|
| Aayush Patel | Data pipeline, integration, GPU runs |
| Li-Hua Peng | SNN model and ablations |
| Rupkatha Chowdhury | Baselines, training, analysis scripts |
| Sritama Ghosh | Evaluation, stress tests, results reports |
