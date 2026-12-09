"""Turn results/*.json into tables + figures.

    python scripts/report.py results/synthetic
Produces summary.md, latency_box.png, latency_vs_fa.png, and paired Wilcoxon
tests of SNN latency vs each baseline over seizures detected by both models.
v3: also reads seizure_cv.json, and tabulates robustness / quantization results.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

COLS = ["event_sensitivity", "fa_per_hour", "latency_median", "latency_mean", "auroc", "auprc", "f1",
        "precision", "specificity"]
COLORS = {"snn": "#2a6fdb",  # other models get matplotlib's default colours "cnn": "#e07b39", "lstm": "#3a9e6f", "snn_norec": "#7a5cc4", "snn_current": "#b5487a",
          "snn_stream": "#0b3d91", "snn_stream_sparse": "#17a2b8"}


def fmt(df):
    return df.to_markdown(floatfmt=".3f")


def paired_latency(rows, ref=None):
    out = []
    per = {}
    for r in rows:
        for s in r["per_seizure"]:
            per.setdefault(r["model"], {})[(r["patient"], r["seed"], s["rec"], s["onset"])] = s["latency"]
    if ref is None:  # compare the best SNN variant present against everything else
        ref = next((m for m in ("snn_stream_sparse", "snn_stream", "snn") if m in per), None)
    if ref not in per:
        return out
    for m in per:
        if m == ref:
            continue
        keys = [k for k in per[ref] if k in per[m] and not np.isnan(per[ref][k]) and not np.isnan(per[m][k])]
        a = np.array([per[ref][k] for k in keys]); b = np.array([per[m][k] for k in keys])
        p = wilcoxon(a, b).pvalue if len(keys) >= 6 and np.any(a != b) else np.nan
        # stricter test: average each seizure over seeds first (seeds share the same seizures)
        g = {}
        for k in keys:
            g.setdefault((k[0], k[2], k[3]), []).append(per[ref][k] - per[m][k])
        dz = np.array([np.mean(v) for v in g.values()])
        p2 = wilcoxon(dz).pvalue if len(dz) >= 6 and np.any(dz != 0) else np.nan
        out.append(dict(comparison=f"{ref} vs {m}", n_seizures_both_detected=len(keys),
                        mean_latency_diff_s=float(np.mean(a - b)) if len(keys) else np.nan,
                        median_latency_diff_s=float(np.median(a - b)) if len(keys) else np.nan,
                        faster=int((a < b).sum()), slower=int((a > b).sum()), tied=int((a == b).sum()),
                        wilcoxon_p=p, n_unique_seizures=len(dz), wilcoxon_p_seed_averaged=p2))
    return out


def stress_tables(df, key):
    """Flatten m['robustness'] or m['quantized'] into one table."""
    recs = []
    for _, r in df.iterrows():
        d = r.get(key)
        if not isinstance(d, dict):
            continue
        for cond, b in d.items():
            recs.append(dict(model=r["model"], condition=cond, **{k: b.get(k) for k in
                        ("event_sensitivity", "fa_per_hour", "latency_median", "auroc")}))
    if not recs:
        return None
    return pd.DataFrame(recs).groupby(["condition", "model"]).mean(numeric_only=True)


def main(d):
    d = Path(d)
    md = [f"# Results: {d.name}\n"]
    for fname, title, pre in (("patient_specific.json", "Q1/Q2 patient-specific", ""),
                              ("seizure_cv.json", "Rotating test seizure (cross-validation)", "cv_")):
        if (d / fname).exists():
            section(d, json.loads((d / fname).read_text()), title, pre, md)
    cp = d / "cross_patient.json"
    if cp.exists():
        df = pd.DataFrame(json.loads(cp.read_text()))
        md.append("\n\n## Q3 cross-patient (LOPO) with adaptation\n")
        md.append(fmt(df.groupby(["model", "variant"])[["event_sensitivity", "fa_per_hour", "latency_median", "auroc"]].mean()))
    (d / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def section(d, rows, title, pre, md):
    if True:
        df = pd.DataFrame(rows)
        md.append(f"## {title} (mean over runs)\n")
        md.append(fmt(df.groupby("model")[COLS].mean()))
        tot = df.groupby("model")[["n_seizures", "n_detected", "n_false_alarms", "hours"]].sum()
        tot["fa_per_hour_pooled"] = tot["n_false_alarms"] / tot["hours"]
        tot["latency_mean_detected"] = [np.nanmean([s["latency"] for r in rows if r["model"] == m
                                                    for s in r["per_seizure"] if s["detected"]]) for m in tot.index]
        if "win_s" in df:
            tot["win_s"] = df.groupby("model")["win_s"].first()
        if "firing_rates_test" in df:
            fr = df.dropna(subset=["firing_rates_test"]).copy()
            if len(fr):
                fr["layer1_rate"] = fr["firing_rates_test"].map(lambda r: r[0])
                fr["layer2_rate"] = fr["firing_rates_test"].map(lambda r: r[-1])
                md.append("\n\n### SNN firing rates over the whole test set\n")
                md.append(fmt(fr.groupby("model")[["layer1_rate", "layer2_rate"]].mean()))
        md.append("\n\n### Totals (all patients and seeds)\n")
        md.append(fmt(tot))
        for key, name in (("robustness", "Robustness: corrupted test EEG, same tau"),
                          ("quantized", "Weight quantization (bits), same tau")):
            if key in df:
                t = stress_tables(df, key)
                if t is not None:
                    md.append(f"\n\n### {name}\n")
                    md.append(fmt(t))
        md.append("\n\n### Per patient\n")
        md.append(fmt(df.groupby(["patient", "model"])[["event_sensitivity", "fa_per_hour", "latency_median", "auroc"]].mean()))
        md.append("\n\n### Paired latency test (seizures detected by both)\n")
        md.append(fmt(pd.DataFrame(paired_latency(rows)).set_index("comparison")) if paired_latency(rows) else "n/a")
        # figures
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        models = list(dict.fromkeys(df["model"]))
        lat = [[s["latency"] for r in rows if r["model"] == m for s in r["per_seizure"] if s["detected"]] for m in models]
        ax.boxplot(lat, tick_labels=models, showmeans=True)
        ax.set_ylabel("detection latency (s)"); ax.set_title("Latency per detected seizure")
        ax.grid(axis="y", alpha=.3); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout(); fig.savefig(d / f"{pre}latency_box.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for m in models:
            curves = [pd.DataFrame(r["curve"]) for r in rows if r["model"] == m and "curve" in r]
            if not curves:
                continue
            c = pd.concat(curves).groupby("tau").mean().sort_values("fa_per_hour")
            c = c[c["sensitivity"] >= 0.9]   # compare latency only where the model still catches the seizures
            ax.plot(c["fa_per_hour"], c["latency_median"], "-o", ms=3, label=m, color=COLORS.get(m))
        ax.set_xscale("symlog", linthresh=0.5); ax.set_xlabel("false alarms / hour")
        ax.set_ylabel("median latency (s)"); ax.set_title("Latency vs false-alarm rate (tau sweep, sensitivity >= 0.9)", fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(d / f"{pre}latency_vs_fa.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic")
