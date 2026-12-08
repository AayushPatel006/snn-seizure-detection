"""Experiment protocols for the three research questions.

Q1/Q2  patient-specific: for each patient, chronological split of recordings
       into train / val / test (each split keeps >= 1 seizure). Every model is
       trained on the same windows, its tau is chosen on val with the same rule,
       and it is scored on the same test seizures.
Q3     cross-patient (stretch): leave-one-patient-out. Train one general model
       on the other patients, then on the held-out patient compare
         (a) general          - no patient data used
         (b) thr_adapt        - general model, tau recalibrated on the patient's val split
         (c) head_finetune    - readout layer fine-tuned on the patient's small adaptation
                                split, tau recalibrated on its val split
       all on the same held-out test recordings.

v3 additions
  seizure_cv   rotating test seizure: every seizure recording of a patient is the
               test set once (the next one is validation, the rest is training),
               so every seizure becomes a test case. Seizure-free recordings are
               spread over the folds, so every hour of them is tested once.
  save_preds   store validation + test probabilities of every run (preds/*.pkl.gz)
               for post-hoc analysis without retraining (scripts/analyze_preds.py).
  robustness   re-score each trained model on corrupted test EEG (noise, lost
               electrodes, gain change) with its clean tau.
  quantize_bits  re-score each trained model with weights rounded to 8/4/2 bits.
  per-model win_s  `models: {cnn_w1: {win_s: 1.0}}` trains/tests that model on
               1 s windows (window-length sweep).
"""
from __future__ import annotations

import gzip
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from .data.chbmit import SAME_SUBJECT
from .metrics import choose_threshold_cfg, event_metrics, latency_fa_curve, window_metrics
from .models import build_model
from .preprocess import ChannelScaler
from .robustness import PerturbedScaler, quantize_model
from .train import predict_recordings, set_seed, train_model

BRIEF = ("event_sensitivity", "n_detected", "n_seizures", "fa_per_hour", "n_false_alarms",
         "latency_median", "latency_mean", "auroc", "auprc")


def _brief(m):
    return {k: m[k] for k in BRIEF if k in m}


def _model_kwargs(cfg, name):
    """Model settings from `models:`; `win_s` there overrides the window length for that model."""
    kw = dict(cfg["models"].get(name, {}))
    win = kw.pop("win_s", None)
    return kw, win


def _strip(preds):
    return [dict(name=r["name"], patient=r["patient"], t=r["t"].astype(np.float32), p=r["p"].astype(np.float32),
                 seizures=r["seizures"], duration=r["duration"]) for r in preds]


def split_recordings(recs, val_seizure_recs=1, test_frac=0.4):
    """Chronological split. Recordings are sorted by name (CHB-MIT names are in time order)."""
    recs = sorted(recs, key=lambda r: r.name)
    sz = [r for r in recs if r.has_seizure]
    nz = [r for r in recs if not r.has_seizure]
    if len(sz) < 3:
        raise ValueError(f"{recs[0].patient}: need >= 3 seizure recordings, found {len(sz)}")
    n_test = max(1, int(round(test_frac * len(sz))))
    if val_seizure_recs == "auto":   # 2 validation seizure files when the patient has >= 6
        val_seizure_recs = 2 if len(sz) >= 6 else 1
    n_val = val_seizure_recs
    tr_sz, va_sz, te_sz = sz[:len(sz) - n_test - n_val], sz[len(sz) - n_test - n_val:len(sz) - n_test], sz[len(sz) - n_test:]
    n = len(nz)
    a, b = int(round(0.6 * n)), int(round(0.8 * n))
    return dict(train=tr_sz + nz[:a], val=va_sz + nz[a:b], test=te_sz + nz[b:])


def _summ(preds, tau, ev):
    m = event_metrics(preds, tau, ev["k"], ev["refractory_s"], ev["pre_tol_s"], ev["post_tol_s"])
    m.update(window_metrics(preds, tau))
    m["tau"] = tau
    return m


def _fit_eval(model_name, train_recs, val_recs, test_recs, cfg, seed, log, out_dir=None, tag=None):
    tcfg, ev = dict(cfg["train"]), cfg["eval"]
    tcfg["seed"] = seed
    set_seed(seed)
    scaler = ChannelScaler().fit(train_recs, seed=seed)
    fs = train_recs[0].fs
    kw, win = _model_kwargs(cfg, model_name)
    if win is not None:
        tcfg["win_s"] = win
    model = build_model(model_name, train_recs[0].n_channels, fs, **kw)
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    t0 = time.time()
    model, hist = train_model(model, train_recs, val_recs, scaler, tcfg, log=log)
    train_s = time.time() - t0
    vp = predict_recordings(model, val_recs, scaler, tcfg["win_s"], tcfg["stride_s"])
    tau = choose_threshold_cfg(vp, ev)
    tp = predict_recordings(model, test_recs, scaler, tcfg["win_s"], tcfg["stride_s"])
    test_rates = model.mean_test_rates() if hasattr(model, "mean_test_rates") else None
    m = _summ(tp, tau, ev)
    m["curve"] = latency_fa_curve(tp, ev["k"], ev["refractory_s"], ev["pre_tol_s"], ev["post_tol_s"])
    m["train_seconds"] = train_s
    m["epochs_run"] = len(hist)
    if hasattr(model, "firing_rates"):
        m["firing_rates"] = model.firing_rates()
    if test_rates is not None:   # v2: mean over the whole test set, not the last batch
        m["firing_rates_test"] = test_rates
    m["win_s"] = tcfg["win_s"]
    m["n_params"] = int(sum(p.numel() for p in model.parameters()))

    # ---- v3: test-time stress tests (same tau, no retraining) ----
    n_ch = train_recs[0].n_channels
    if cfg.get("robustness"):
        m["robustness"] = {}
        for pert in cfg["robustness"]:
            ps = PerturbedScaler(scaler, n_channels=n_ch, seed=seed, fs=test_recs[0].fs, **pert)
            pp = predict_recordings(model, test_recs, scaler=ps, win_s=tcfg["win_s"], stride_s=tcfg["stride_s"])
            m["robustness"][PerturbedScaler.name(pert)] = _brief(_summ(pp, tau, ev))
    if cfg.get("quantize_bits"):
        m["quantized"] = {}
        for bits in cfg["quantize_bits"]:
            qm = quantize_model(model, int(bits))
            pp = predict_recordings(qm, test_recs, scaler, tcfg["win_s"], tcfg["stride_s"])
            b = _brief(_summ(pp, tau, ev))
            if hasattr(qm, "mean_test_rates"):
                b["firing_rates_test"] = qm.mean_test_rates()
            m["quantized"][str(bits)] = b
    if cfg.get("save_preds") and out_dir is not None and tag is not None:
        pdir = Path(out_dir) / "preds"; pdir.mkdir(parents=True, exist_ok=True)
        with gzip.open(pdir / f"{tag}.pkl.gz", "wb") as f:
            pickle.dump(dict(model=model_name, seed=seed, tau=tau, eval=ev, win_s=tcfg["win_s"],
                             val=_strip(vp), test=_strip(tp)), f)
    return model, scaler, m


def run_patient_specific(data, cfg, out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in cfg["patients"]:
        sp = split_recordings(data[pid], **cfg.get("split", {}))
        log(f"[{pid}] train {len(sp['train'])} recs / val {len(sp['val'])} / test {len(sp['test'])} "
            f"(test seizures: {sum(len(r.seizures) for r in sp['test'])})")
        for seed in cfg["seeds"]:
            for mname in cfg["model_list"]:
                log(f"[{pid}] {mname} seed {seed}")
                _, _, m = _fit_eval(mname, sp["train"], sp["val"], sp["test"], cfg, seed, log,
                                    out_dir=out_dir, tag=f"ps_{pid}_{mname}_s{seed}")
                m.update(patient=pid, model=mname, seed=seed, protocol="patient_specific")
                rows.append(m)
                log(f"   -> sens {m['event_sensitivity']:.2f}  FA/h {m['fa_per_hour']:.2f}  "
                    f"latency(med) {m['latency_median']:.1f}s  AUROC {m['auroc']:.3f}")
                (out_dir / "patient_specific.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


def _subject(p):
    return SAME_SUBJECT.get(p, p)


def run_cross_patient(data, cfg, out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ev, rows = cfg["eval"], []
    splits = {p: split_recordings(data[p], **cfg.get("split", {})) for p in cfg["patients"]}
    for held in cfg.get("held_out", cfg["patients"]):
        others = [p for p in cfg["patients"] if _subject(p) != _subject(held)]
        tr = [r for p in others for r in splits[p]["train"]]
        va = [r for p in others for r in splits[p]["val"]]
        hs = splits[held]
        adapt_n = cfg.get("adapt_seizure_recs", 1)
        adapt = [r for r in hs["train"] if r.has_seizure][:adapt_n] + \
                [r for r in hs["train"] if not r.has_seizure][:cfg.get("adapt_nonseizure_recs", 2)]
        for seed in cfg["seeds"]:
            for mname in cfg["model_list"]:
                log(f"[LOPO held={held}] {mname} seed {seed}: train on {others}")
                model, scaler, m_gen = _fit_eval(mname, tr, va, hs["test"], cfg, seed, log,
                                                 out_dir=out_dir, tag=f"lopo_{held}_{mname}_s{seed}")
                win, stride = m_gen["win_s"], cfg["train"]["stride_s"]
                res = {"general": m_gen}
                # (b) threshold-only adaptation
                hv = predict_recordings(model, hs["val"], scaler, win, stride)
                tau_b = choose_threshold_cfg(hv, ev)
                tp = predict_recordings(model, hs["test"], scaler, win, stride)
                res["thr_adapt"] = _summ(tp, tau_b, ev)
                # (c) readout fine-tune on adaptation split
                acfg = dict(cfg["train"]); acfg.update(cfg.get("adapt_train", {})); acfg["seed"] = seed
                for p in model.parameters():
                    p.requires_grad_(False)
                for p in model.head_parameters():
                    p.requires_grad_(True)
                model, _ = train_model(model, adapt, hs["val"], scaler, acfg, log=log,
                                       params=[p for p in model.parameters() if p.requires_grad])
                hv = predict_recordings(model, hs["val"], scaler, win, stride)
                tau_c = choose_threshold_cfg(hv, ev)
                tp = predict_recordings(model, hs["test"], scaler, win, stride)
                res["head_finetune"] = _summ(tp, tau_c, ev)
                for variant, m in res.items():
                    m = dict(m); m.pop("curve", None)
                    m.update(patient=held, model=mname, seed=seed, protocol="cross_patient", variant=variant)
                    rows.append(m)
                    log(f"   {variant:14s} sens {m['event_sensitivity']:.2f} FA/h {m['fa_per_hour']:.2f} "
                        f"latency(med) {m['latency_median']:.1f}s AUROC {m['auroc']:.3f}")
                (out_dir / "cross_patient.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


# ---------------------------------------------------------------------------
# v3: rotating test seizure (cross-validation over seizure recordings)
# ---------------------------------------------------------------------------
def seizure_cv_folds(recs, max_folds=None):
    """Fold i: test = i-th seizure recording (+ the i-th share of seizure-free
    recordings); validation = the next seizure recording (+ the next share);
    training = everything else. Every seizure recording is tested exactly once."""
    recs = sorted(recs, key=lambda r: r.name)
    sz = [r for r in recs if r.has_seizure]
    nz = [r for r in recs if not r.has_seizure]
    n = len(sz)
    if n < 3:
        raise ValueError(f"{recs[0].patient}: need >= 3 seizure recordings, found {n}")
    groups = [list(g) for g in np.array_split(np.arange(len(nz)), n)]
    folds = []
    for i in range(n if max_folds is None else min(n, max_folds)):
        j = (i + 1) % n
        test = [sz[i]] + [nz[k] for k in groups[i]]
        val = [sz[j]] + [nz[k] for k in groups[j]]
        used = {r.name for r in test + val}
        train = [r for r in recs if r.name not in used]
        folds.append(dict(train=train, val=val, test=test))
    return folds


def run_seizure_cv(data, cfg, out_dir, log=print):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cv = cfg.get("cv", {})
    for pid in cfg["patients"]:
        folds = seizure_cv_folds(data[pid], cv.get("max_folds"))
        for fi, sp in enumerate(folds):
            log(f"[{pid} fold {fi+1}/{len(folds)}] test {sp['test'][0].name} "
                f"({sum(len(r.seizures) for r in sp['test'])} seizures, "
                f"{sum(r.duration for r in sp['test'])/3600:.1f} h)")
            for seed in cfg["seeds"]:
                for mname in cfg["model_list"]:
                    _, _, m = _fit_eval(mname, sp["train"], sp["val"], sp["test"], cfg, seed, log,
                                        out_dir=out_dir, tag=f"cv_{pid}_f{fi}_{mname}_s{seed}")
                    m.pop("curve", None) if not cv.get("keep_curves", True) else None
                    m.update(patient=pid, fold=fi, model=mname, seed=seed, protocol="seizure_cv")
                    rows.append(m)
                    log(f"   {mname:18s} sens {m['event_sensitivity']:.2f} FA/h {m['fa_per_hour']:.2f} "
                        f"latency(med) {m['latency_median']:.1f}s")
                    (out_dir / "seizure_cv.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows
