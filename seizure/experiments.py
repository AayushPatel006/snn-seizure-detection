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
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .data.chbmit import SAME_SUBJECT
from .metrics import choose_threshold_cfg, event_metrics, latency_fa_curve, window_metrics
from .models import build_model
from .preprocess import ChannelScaler
from .train import predict_recordings, set_seed, train_model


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


def _fit_eval(model_name, train_recs, val_recs, test_recs, cfg, seed, log):
    tcfg, ev = dict(cfg["train"]), cfg["eval"]
    tcfg["seed"] = seed
    set_seed(seed)
    scaler = ChannelScaler().fit(train_recs, seed=seed)
    fs = train_recs[0].fs
    model = build_model(model_name, train_recs[0].n_channels, fs, **cfg["models"].get(model_name, {}))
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
                _, _, m = _fit_eval(mname, sp["train"], sp["val"], sp["test"], cfg, seed, log)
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
                model, scaler, m_gen = _fit_eval(mname, tr, va, hs["test"], cfg, seed, log)
                win, stride = cfg["train"]["win_s"], cfg["train"]["stride_s"]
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
