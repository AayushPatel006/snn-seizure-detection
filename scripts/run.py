"""Entry point.

    python scripts/run.py --config configs/synthetic.yaml
    python scripts/run.py --config configs/chbmit_patient_specific.yaml
    python scripts/run.py --config configs/chbmit_cross_patient.yaml
"""
import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seizure.data.chbmit import load_patients  # noqa: E402
from seizure.data.synthetic import make_synthetic_dataset  # noqa: E402
from seizure.data.channels import select_channels  # noqa: E402
from seizure.experiments import run_cross_patient, run_patient_specific, run_seizure_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--protocol", choices=["patient_specific", "cross_patient", "seizure_cv", "both"], default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))
    out = Path(cfg.get("out_dir", "results/run"))
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    ds = cfg["dataset"]
    if ds["name"] == "synthetic":
        data = make_synthetic_dataset(**ds.get("params", {}))
        cfg.setdefault("patients", sorted(data))
    elif ds["name"] == "chbmit":
        data = load_patients(ds["cache"], cfg["patients"])
    else:
        raise ValueError(ds["name"])
    if cfg.get("channels"):   # v3: train and test on a subset of electrodes
        data = select_channels(data, cfg["channels"])
        log(f"channels: {cfg['channels']} -> {data[cfg['patients'][0]][0].channels}")
    for p in cfg["patients"]:
        log(f"{p}: {len(data[p])} recordings, {sum(len(r.seizures) for r in data[p])} seizures, "
            f"{sum(r.duration for r in data[p])/3600:.1f} h")

    proto = args.protocol or cfg.get("protocol", "patient_specific")
    if proto in ("patient_specific", "both"):
        run_patient_specific(data, cfg, out, log)
    if proto in ("cross_patient", "both"):
        run_cross_patient(data, cfg, out, log)
    if proto == "seizure_cv":
        run_seizure_cv(data, cfg, out, log)


if __name__ == "__main__":
    main()
