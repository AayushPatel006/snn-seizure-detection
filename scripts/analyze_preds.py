"""v3: post-hoc experiments on saved predictions (no retraining, runs in minutes).

    python scripts/analyze_preds.py results/chbmit_v3 [--fuse snn_stream_sparse cnn]

Needs `save_preds: true` in the config that produced the run. Writes
analysis.md and two figures into the results folder.

1. Alarm-rule sweep: k = 1..8 consecutive decisions. tau is re-chosen on
   validation for every k (same rule as the main runs), then scored on test.
   Shows how much of each model's delay is the alarm rule rather than the model.
2. Early warnings: how often a model's output crosses tau in the 60 s *before*
   the annotated onset. In the main scoring these count as false alarms, but
   they may mean the model sees pre-ictal changes or that the annotation is late.
3. Delay vs seizure length: Spearman correlation per model. Do short seizures
   get caught later (or missed)?
4. Fusion: average (or max) of two models' probabilities, tau chosen on fused
   validation output. Does combining the SNN and CNN beat both?
"""
import argparse
import gzip
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seizure.alarm import alarm_times  # noqa: E402
from seizure.metrics import choose_threshold_cfg, event_metrics  # noqa: E402
from seizure.windows import labels_at  # noqa: E402


def load_runs(d):
    runs = []
    for f in sorted((Path(d) / "preds").glob("*.pkl.gz")):
        with gzip.open(f, "rb") as fh:
            r = pickle.load(fh)
        r["group"] = f.name.split(f"_{r['model']}_s{r['seed']}")[0] + f"_s{r['seed']}"
        for split in ("val", "test"):
            for rec in r[split]:
                rec["y"] = labels_at(rec["t"], rec["seizures"])
        runs.append(r)
    if not runs:
        raise SystemExit(f"no predictions in {d}/preds - run with `save_preds: true`")
    return runs


def score(preds, tau, ev):
    return event_metrics(preds, tau, ev["k"], ev["refractory_s"], ev["pre_tol_s"], ev["post_tol_s"])


def pooled(rows):
    df = pd.DataFrame(rows)
    g = df.groupby("model").agg(seizures=("n_seizures", "sum"), detected=("n_detected", "sum"),
                                false_alarms=("n_false_alarms", "sum"), hours=("hours", "sum"))
    g["sensitivity"] = g.detected / g.seizures
    g["fa_per_hour"] = g.false_alarms / g.hours
    lat = defaultdict(list)
    for r in rows:
        lat[r["model"]] += [s["latency"] for s in r["per_seizure"] if s["detected"]]
    g["latency_mean"] = [np.mean(lat[m]) if lat[m] else np.nan for m in g.index]
    return g


def k_sweep(runs, ks=(1, 2, 3, 4, 6, 8)):
    out = []
    for k in ks:
        rows = []
        for r in runs:
            ev = dict(r["eval"], k=k)
            tau = choose_threshold_cfg(r["val"], ev)
            m = score(r["test"], tau, ev); m["model"] = r["model"]
            rows.append(m)
        g = pooled(rows); g["k"] = k
        out.append(g.reset_index())
    return pd.concat(out)


def early_warnings(runs, window_s=60.0, guard_s=300.0):
    """Share of seizures with an alarm in the `window_s` before onset, next to the share
    expected by chance: the probability that a random `window_s` stretch of seizure-free
    EEG (more than `guard_s` from any seizure) contains an alarm for the same model.
    Only an early-warning share clearly above chance is worth reporting."""
    rows, chance = [], defaultdict(lambda: [0, 0])
    for r in runs:
        ev = r["eval"]
        for rec in r["test"]:
            a = alarm_times(rec["t"], rec["p"], r["tau"], ev["k"], refractory_s=0.0)  # every crossing
            for on, off in rec["seizures"]:
                pre = a[(a >= on - window_s) & (a < on)]
                rows.append(dict(model=r["model"], pre_onset_alarm=len(pre) > 0,
                                 earliest_s=float(pre.min() - on) if len(pre) else np.nan))
            # chance: slide non-overlapping windows over seizure-free time
            for w0 in np.arange(0, rec["duration"] - window_s, window_s):
                if any(w0 + window_s > on - guard_s and w0 < off + guard_s for on, off in rec["seizures"]):
                    continue
                chance[r["model"]][0] += int(((a >= w0) & (a < w0 + window_s)).any())
                chance[r["model"]][1] += 1
    df = pd.DataFrame(rows)
    g = df.groupby("model").agg(seizures=("pre_onset_alarm", "size"),
                                with_early_warning=("pre_onset_alarm", "sum"),
                                median_lead_s=("earliest_s", lambda x: -np.nanmedian(x) if x.notna().any() else np.nan))
    g["share"] = g.with_early_warning / g.seizures
    g["share_by_chance"] = [chance[m][0] / chance[m][1] if chance[m][1] else np.nan for m in g.index]
    return g


def duration_vs_delay(runs):
    rows = []
    for r in runs:
        m = score(r["test"], r["tau"], r["eval"])
        for s in m["per_seizure"]:
            rows.append(dict(model=r["model"], duration=s["offset"] - s["onset"], latency=s["latency"],
                             detected=s["detected"]))
    df = pd.DataFrame(rows)
    res = []
    for mdl, g in df.groupby("model"):
        det = g[g.detected]
        rho, p = spearmanr(det.duration, det.latency) if len(det) > 3 else (np.nan, np.nan)
        res.append(dict(model=mdl, n=len(det), spearman_rho=rho, p=p,
                        missed_median_duration_s=float(g[~g.detected].duration.median()) if (~g.detected).any() else np.nan,
                        detected_median_duration_s=float(det.duration.median())))
    return pd.DataFrame(res).set_index("model"), df


def _fuse(a_list, b_list, how):
    out = []
    for a, b in zip(a_list, b_list):
        assert a["name"] == b["name"]
        t = np.intersect1d(np.round(a["t"], 3), np.round(b["t"], 3))
        pa = a["p"][np.isin(np.round(a["t"], 3), t)]
        pb = b["p"][np.isin(np.round(b["t"], 3), t)]
        p = (pa + pb) / 2 if how == "mean" else np.maximum(pa, pb)
        out.append(dict(a, t=t, p=p, y=labels_at(t, a["seizures"])))
    return out


def fusion(runs, m1, m2):
    by = defaultdict(dict)
    for r in runs:
        by[r["group"]][r["model"]] = r
    rows = []
    for g, d in by.items():
        if m1 not in d or m2 not in d:
            continue
        a, b = d[m1], d[m2]
        ev = a["eval"]
        for name, r in ((m1, a), (m2, b)):
            m = score(r["test"], r["tau"], ev); m["model"] = name; rows.append(m)
        for how in ("mean", "max"):
            fv, ft = _fuse(a["val"], b["val"], how), _fuse(a["test"], b["test"], how)
            tau = choose_threshold_cfg(fv, ev)
            m = score(ft, tau, ev); m["model"] = f"fusion_{how}({m1}+{m2})"; rows.append(m)
    return pooled(rows) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--fuse", nargs=2, default=["snn_stream_sparse", "cnn"])
    a = ap.parse_args()
    d = Path(a.results_dir)
    runs = load_runs(d)
    md = [f"# Post-hoc analysis: {d.name}\n", f"{len(runs)} saved runs.\n"]

    ks = k_sweep(runs)
    md += ["## 1. Alarm rule: k consecutive decisions (tau re-chosen on validation per k)\n",
           ks.set_index(["k", "model"])[["sensitivity", "fa_per_hour", "latency_mean"]].to_markdown(floatfmt=".2f")]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for mdl, g in ks.groupby("model"):
        axs[0].plot(g.k, g.latency_mean, "-o", ms=3, label=mdl)
        axs[1].plot(g.k, g.fa_per_hour, "-o", ms=3, label=mdl)
    axs[0].set(xlabel="k (consecutive decisions)", ylabel="mean delay (s)")
    axs[1].set(xlabel="k (consecutive decisions)", ylabel="false alarms / hour")
    axs[0].legend(fontsize=7); [ax.grid(alpha=.3) for ax in axs]
    fig.tight_layout(); fig.savefig(d / "k_sweep.png", dpi=150); plt.close(fig)

    md += ["\n\n## 2. Early warnings: output above tau in the 60 s before onset\n",
           early_warnings(runs).to_markdown(floatfmt=".1f")]
    dv, raw = duration_vs_delay(runs)
    md += ["\n\n## 3. Delay vs seizure length (detected seizures)\n", dv.to_markdown(floatfmt=".2f")]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for mdl, g in raw[raw.detected].groupby("model"):
        ax.scatter(g.duration, g.latency, s=12, label=mdl, alpha=.7)
    ax.set(xlabel="seizure length (s)", ylabel="delay (s)", xscale="log"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(d / "delay_vs_duration.png", dpi=150); plt.close(fig)

    fu = fusion(runs, *a.fuse)
    if fu is not None:
        md += [f"\n\n## 4. Fusion of {a.fuse[0]} and {a.fuse[1]}\n",
               fu[["seizures", "detected", "sensitivity", "fa_per_hour", "latency_mean"]].to_markdown(floatfmt=".2f")]
    (d / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
