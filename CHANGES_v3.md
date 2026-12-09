# v3: more experiments (broader scope)

v3 changes **no model and no training rule**. Every v2 number can be reproduced with the v2
configs. It adds 8 new experiments in 3 groups, and each one answers a question a reviewer could ask.

| # | Experiment | Question it answers | Needs retraining? | Config / script |
|---|---|---|---|---|
| 1 | Rotating test seizure (cross-validation) | Is the SNN really faster than the CNN with ~38 test seizures instead of 13? | yes | `configs/chbmit_v3_cv.yaml` |
| 2 | Window-length sweep (1, 2, 4 s) | Is the CNN only slower because of its 2 s window? | yes (baselines only, cheap) | `configs/chbmit_v3_core.yaml` |
| 3 | Fewer electrodes (4-channel wearable, temporal, one hemisphere, 2 midline) | Can the SNN work on a wearable with 4 electrodes? Which brain areas matter? | yes | `configs/chbmit_v3_channels.yaml` |
| 4 | Noise and lost electrodes at test time | Which model breaks first when the signal is bad? | no | `robustness:` in `chbmit_v3_core.yaml` |
| 5 | Weight quantization (8, 4, 2 bits) | Does the SNN survive low-precision chips better than the CNN? | no | `quantize_bits:` in `chbmit_v3_core.yaml` |
| 6 | Alarm-rule sweep (k = 1 to 8) | How much of each model's delay is the alarm rule, not the model? | no | `scripts/analyze_preds.py` |
| 7 | Early warnings before onset | Do models react *before* the doctors' marked onset? | no | `scripts/analyze_preds.py` |
| 8 | Delay vs seizure length, and SNN+CNN fusion | Are short seizures caught later? Does combining the SNN and CNN beat both? | no | `scripts/analyze_preds.py` |

Experiments 4-8 reuse already-trained models or saved predictions, so they cost minutes, not hours.

## Run order (most useful first)

```bash
python -m pytest -q tests                                    # 18 tests
python scripts/run.py --config configs/chbmit_v3_core.yaml   # A: 2, 4, 5 + saved predictions  (~6-8 h; ~2.5 h with seeds: [0])
python scripts/report.py results/chbmit_v3_core
python scripts/analyze_preds.py results/chbmit_v3_core       # 6, 7, 8 (minutes)

python scripts/run.py --config configs/chbmit_v3_cv.yaml     # B: experiment 1  (~10 h; set cv.max_folds: 2 to try first)
python scripts/report.py results/chbmit_v3_cv
python scripts/analyze_preds.py results/chbmit_v3_cv

python scripts/run.py --config configs/chbmit_v3_channels.yaml   # C: experiment 3 (~1-1.5 h per channel set)
python scripts/report.py results/chbmit_v3_wearable4
```

## What each output contains
- `summary.md` (report.py): main table, pooled totals (false alarms / total hours), a paired latency
  test now with a **seed-averaged** p-value (the stricter one), plus robustness and quantization tables.
- `analysis.md`, `k_sweep.png`, `delay_vs_duration.png` (analyze_preds.py).
- `preds/*.pkl.gz`: validation + test probabilities of every run (a few MB each).

## Files changed
- new: `seizure/robustness.py` (PerturbedScaler, quantize_model), `seizure/data/channels.py`
  (channel sets), `scripts/analyze_preds.py`, `tests/test_v3.py`, `configs/*_v3*.yaml`
- changed: `seizure/experiments.py` (per-model window, stress tests, saved predictions, `run_seizure_cv`),
  `scripts/run.py` (`channels:`, `seizure_cv` protocol), `scripts/report.py` (CV results, stress tables,
  stricter test), `seizure/data/synthetic.py` (bug fix: patients with fewer than 5 recordings)
- `_fit_eval` keeps its old arguments (two new optional ones), so notebooks that call it still work.

## Reporting notes
- Report every v3 result, including ones where the SNN does worse.
- Experiment 1 trains on recordings from before *and* after the test recording; say so.
- Experiments 4 and 5 keep the clean-data threshold, which is what a deployed device would do.
- Test-time noise is band-limited to 0.5-40 Hz by default (`noise_band: eeg`), like anything that
  passes the recording front end and our filter. Full-band white noise (`noise_band: white`) is kept
  as one extreme case only: it makes the delta encoder fire on almost every sample, so it is very
  hard on the SNN. Noise levels 0.1-1.0 give a degradation curve; expect the SNN to be more
  noise-sensitive than the CNN, because delta encoding reacts to every fast change. That is a real
  finding worth reporting, not a bug.
- "Early warnings" are counted as false alarms in the main scoring; present them as a curiosity,
  not as seizure prediction.
