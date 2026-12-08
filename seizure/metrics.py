"""Step 7: metrics.

Event level (what a clinician cares about) -- scored per seizure, not per window:
  * event sensitivity: fraction of seizures with >= 1 alarm in
    [onset - pre_tol_s, offset + post_tol_s]
  * detection latency: first such alarm time - annotated onset (seconds);
    the primary metric. Reported as median / mean / IQR over detected seizures.
  * false alarms per hour: alarms outside every tolerance interval divided
    by hours of non-seizure recording.
Window level (overall discrimination): AUROC, AUPRC, F1, precision,
sensitivity, specificity at the chosen tau.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .alarm import alarm_times


def score_recording(alarms, seizures, duration_s, pre_tol_s=0.0, post_tol_s=30.0):
    """A seizure counts as detected only by an alarm in [onset - pre_tol, offset].
    Alarms in (offset, offset + post_tol] are late but not counted as false alarms
    (post-ictal activity), and they do not count as detections either."""
    detected, latencies = [], []
    used = np.zeros(len(alarms), bool)
    for on, off in seizures:
        lo = on - pre_tol_s
        hit = np.where((alarms >= lo) & (alarms <= off))[0]
        used[(alarms >= lo) & (alarms <= off + post_tol_s)] = True
        detected.append(len(hit) > 0)
        latencies.append(float(alarms[hit[0]] - on) if len(hit) else np.nan)
    n_fa = int((~used).sum())
    nonsz_h = max(duration_s - sum(off - on for on, off in seizures), 0.0) / 3600.0
    return dict(detected=detected, latencies=latencies, n_fa=n_fa, nonsz_hours=nonsz_h)


def event_metrics(preds: List[dict], tau: float, k: int, refractory_s=60.0, pre_tol_s=0.0,
                  post_tol_s=30.0) -> Dict:
    """preds: list of {t, p, seizures, duration, name} per recording."""
    det, lat, fa, hours, per_seizure = [], [], 0, 0.0, []
    for r in preds:
        a = alarm_times(r["t"], r["p"], tau, k, refractory_s)
        s = score_recording(a, r["seizures"], r["duration"], pre_tol_s, post_tol_s)
        det += s["detected"]; lat += s["latencies"]; fa += s["n_fa"]; hours += s["nonsz_hours"]
        for (on, off), d, l in zip(r["seizures"], s["detected"], s["latencies"]):
            per_seizure.append(dict(rec=r["name"], onset=on, offset=off, detected=bool(d), latency=l))
    lat_arr = np.array([l for l in lat if not np.isnan(l)])
    return dict(
        n_seizures=len(det),
        n_detected=int(np.sum(det)),
        event_sensitivity=float(np.mean(det)) if det else np.nan,
        fa_per_hour=fa / hours if hours > 0 else np.nan,
        n_false_alarms=fa,
        hours=hours,
        latency_median=float(np.median(lat_arr)) if len(lat_arr) else np.nan,
        latency_mean=float(np.mean(lat_arr)) if len(lat_arr) else np.nan,
        latency_q25=float(np.percentile(lat_arr, 25)) if len(lat_arr) else np.nan,
        latency_q75=float(np.percentile(lat_arr, 75)) if len(lat_arr) else np.nan,
        per_seizure=per_seizure,
    )


def window_metrics(preds: List[dict], tau: float) -> Dict:
    y = np.concatenate([r["y"] for r in preds])
    p = np.concatenate([r["p"] for r in preds])
    yhat = p >= tau
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum())
    fn = int((~yhat & (y == 1)).sum()); tn = int((~yhat & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    out = dict(precision=prec, sensitivity=sens, specificity=tn / (tn + fp) if tn + fp else 0.0,
               f1=2 * prec * sens / (prec + sens) if prec + sens else 0.0)
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = np.nan
    return out


def choose_threshold(preds, k, max_fa_per_hour=1.0, refractory_s=60.0, pre_tol_s=0.0, post_tol_s=30.0,
                     grid=None, cap_quantile=None, max_tau=None):
    """Same procedure for every model: on *validation* recordings pick the tau that
    maximises event sensitivity subject to FA/h <= max_fa_per_hour, breaking ties by
    lower median latency. If no tau meets the FA budget, take the tau with the
    fewest false alarms.

    Robustness (v2). With one validation seizure the rule above can return a tau
    so high (0.99) that the test recordings raise no alarm at all, even when the
    model ranks windows almost perfectly (AUROC > 0.95). Two optional caps:
      cap_quantile: tau may not exceed this quantile of the model's probabilities
                    on validation *seizure* windows (0.25 -> at least 75% of
                    seizure windows sit above tau);
      max_tau:      hard upper limit.
    Both are applied identically to every model."""
    if grid is None:
        grid = np.unique(np.r_[np.linspace(0.05, 0.95, 19), 0.975, 0.99, 0.995])
    best, best_key, fallback, fb_key = None, None, None, None
    for tau in grid:
        m = event_metrics(preds, tau, k, refractory_s, pre_tol_s, post_tol_s)
        lat = m["latency_median"] if not np.isnan(m["latency_median"]) else 1e9
        if m["fa_per_hour"] <= max_fa_per_hour:
            key = (m["event_sensitivity"], -lat)
            if best_key is None or key > best_key:
                best, best_key = tau, key
        key2 = (-m["fa_per_hour"], m["event_sensitivity"])
        if fb_key is None or key2 > fb_key:
            fallback, fb_key = tau, key2
    tau = float(best if best is not None else fallback)
    if cap_quantile is not None:
        ps = np.concatenate([r["p"][r["y"] == 1] for r in preds]) if preds else np.array([])
        if len(ps):
            tau = min(tau, float(np.quantile(ps, cap_quantile)))
    if max_tau is not None:
        tau = min(tau, float(max_tau))
    return tau


def choose_threshold_cfg(preds, ev):
    """choose_threshold driven by the `eval` block of a config."""
    return choose_threshold(preds, ev["k"], ev["max_fa_per_hour"], ev["refractory_s"], ev["pre_tol_s"],
                            ev["post_tol_s"], cap_quantile=ev.get("tau_cap_quantile"), max_tau=ev.get("max_tau"))


def latency_fa_curve(preds, k, refractory_s=60.0, pre_tol_s=0.0, post_tol_s=30.0, grid=None):
    """Sweep tau on the test set: (tau, FA/h, sensitivity, median latency) for Q2 plots."""
    if grid is None:
        grid = np.linspace(0.05, 0.99, 40)
    rows = []
    for tau in grid:
        m = event_metrics(preds, tau, k, refractory_s, pre_tol_s, post_tol_s)
        rows.append(dict(tau=float(tau), fa_per_hour=m["fa_per_hour"], sensitivity=m["event_sensitivity"],
                         latency_median=m["latency_median"]))
    return rows
