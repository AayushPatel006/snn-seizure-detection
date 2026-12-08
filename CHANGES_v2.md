# v2 changes: making the SNN better

Three improvements, each switchable from the config, so their effect can be measured one at a time.

## 1. Robust alarm threshold (all models)
**Problem in v1:** every missed seizure came from a threshold (tau) chosen on a single validation
seizure. Tau ended up near 0.99, and the test recordings raised no alarm at all, even though
the model ranked windows almost perfectly (AUROC 0.93-0.99). The SNN on chb05 was the worst case.

**Fix:**
- `eval.tau_cap_quantile: 0.25`: tau may not exceed the 25th percentile of the model's
  probabilities on validation seizure windows (so at least 75% of seizure windows sit above it).
- `eval.max_tau: 0.95`: hard ceiling.
- `split.val_seizure_recs: auto`: 2 validation seizure files for patients with >= 6.

Files: `seizure/metrics.py` (`choose_threshold`, new `choose_threshold_cfg`), `seizure/experiments.py`.

## 2. Sparser SNN
- One-sided firing-rate penalty: `rate_reg` now penalises only layers firing *above*
  `target_rate` (v1 also pushed quiet layers up). Used by `snn_stream_sparse` (rate_reg 1.0, target 10%).
- `delta_thr: 0.5`, the best setting in your delta sweep (fewer input spikes, best AUROC).
- Firing rates are now averaged over the **whole test set** (`firing_rates_test` in the results)
  instead of the last batch. Use these in the energy script.

Files: `seizure/models/snn.py`, `seizure/experiments.py`, `scripts/report.py`.

## 3. Streaming (stateful) SNN, model `snn_stream`
**Idea:** v1 restarted every neuron from zero on every 2 s window. A recurrent SNN is a stateful
filter, so v2 runs it **continuously over each whole recording**, carrying neuron state forward.
Decisions are still read every 0.5 s on the same time grid, with the same alarm rule.

- Training: 4 s windows (`train_win_s`) with a loss at **every time step** after a 1 s
  burn-in (`seq_loss: true`), using per-sample labels. The network learns to switch on as soon
  as a seizure begins.
- Inference: `RecurrentSNN.stream()` processes recordings in 8 s chunks, carrying the delta-encoder
  reference, membrane potentials, spikes and readout state between chunks. Unit test
  `tests/test_streaming.py` checks that chunked streaming gives exactly the same output as one pass.
  Recordings run in batches of 16 (about 7 s per hour of EEG on 2 CPU cores).

Files: `seizure/encoding.py`, `seizure/models/snn.py`, `seizure/train.py`, `seizure/windows.py`.

## 4. Onset-focused sampling (all models)
`train.onset_fraction: 0.3`: 30% of seizure training samples come from the first 10 s of
each seizure, where latency is decided. Applied to every model to keep the comparison fair.

Files: `seizure/windows.py`, `seizure/train.py`.

## How to run
```bash
python -m pytest -q tests                                       # 11 tests
python scripts/run.py --config configs/chbmit_v2.yaml           # Q1 + Q2, 5 models x 5 patients x 3 seeds
python scripts/report.py results/chbmit_v2
python scripts/run.py --config configs/chbmit_cross_patient_v2.yaml   # Q3, now 5 held-out patients
```
Quick first pass: set `seeds: [0]` in `configs/chbmit_v2.yaml`.

## Reading the results
`model_list` runs both SNN generations under the new threshold rule:
- `snn` vs your v1 numbers -> effect of the threshold fix alone
- `snn_stream` vs `snn` -> effect of streaming + per-step training + delta 0.5
- `snn_stream_sparse` vs `snn_stream` -> accuracy cost of sparsity (check `firing_rates_test`)
- CNN and LSTM are re-run because the threshold rule and onset sampling apply to them too.

## Merging into your copy
If your team's code has changed since v1 (energy script, delta sweep, parts/ files), copy these files
over and re-apply your own edits:
`seizure/{encoding,metrics,train,windows,experiments}.py`, `seizure/models/snn.py`, `scripts/report.py`,
`configs/*_v2.yaml`, `tests/test_streaming.py`. `git diff` against v1 is in `v2.patch`.

## Known issue from the synthetic test
On synthetic EEG every model caught all 8 seizures, and `snn_stream_sparse` cut firing rates from
about 18%/31% to 8%/18% with no loss of accuracy. But `snn_stream` raised more false alarms than the
v1 SNN (11 vs 3, on very little test data). The same trained model scored windowed raised about
as many, so the cause is the per-step training, not streaming. If you see this on CHB-MIT, set
`seq_neg_weight: 2` or `3` in the `snn_stream` block. That weights non-seizure time steps more
heavily in the loss. I added it but did not finish testing it.
