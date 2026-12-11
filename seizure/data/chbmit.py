"""CHB-MIT Scalp EEG Database loader (PhysioNet, https://physionet.org/content/chbmit/1.0.0/).

Layout expected under `root`:
    chb01/chb01-summary.txt, chb01/chb01_01.edf, ...

Step 1 (raw EEG) + step 2 (filter) of the pipeline: every EDF is filtered,
reduced to the 18 standard bipolar channels that nearly all files share,
decimated to `fs_out`, and cached as float16 .npy so later runs memory-map
it instead of re-reading EDF.

Gotchas handled here:
  * summary files use both "Seizure Start Time:" and "Seizure 1 Start Time:".
  * some files label a duplicate channel "T8-P8-0" / "T8-P8-1"; the first is used.
  * a few files (mostly chb12, chb13, chb15...) use a different montage; files
    missing any of the 18 channels are skipped and logged.
  * chb21 is the same subject as chb01 recorded 1.5 years later. Keep them
    on the same side of any cross-patient split (see SAME_SUBJECT).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..preprocess import preprocess
from .recording import Recording
from .synthetic import CHANNELS_18

SAME_SUBJECT = {"chb21": "chb01"}
ALL_PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]


def parse_summary(path: str | Path) -> Dict[str, List[tuple]]:
    """Return {edf_file_name: [(onset_s, offset_s), ...]} for every file listed."""
    text = Path(path).read_text(errors="ignore")
    out: Dict[str, List[tuple]] = {}
    for block in re.split(r"\n(?=File Name:)", text):
        m = re.search(r"File Name:\s*(\S+\.edf)", block)
        if not m:
            continue
        starts = [int(s) for s in re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)", block)]
        ends = [int(s) for s in re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)", block)]
        out[m.group(1)] = list(zip(map(float, starts), map(float, ends)))
    return out


def _read_edf(path: Path):
    import pyedflib
    with pyedflib.EdfReader(str(path)) as f:
        labels = [l.strip().upper() for l in f.getSignalLabels()]
        fs = float(f.getSampleFrequency(0))
        idx = []
        for ch in CHANNELS_18:
            cands = [i for i, l in enumerate(labels) if l == ch or l.startswith(ch + "-")]
            if not cands:
                return None, fs, labels
            idx.append(cands[0])
        data = np.stack([f.readSignal(i) for i in idx]).astype(np.float32)
    return data, fs, labels


def cache_patient(root: str | Path, cache: str | Path, patient: str, fs_out: float = 128.0,
                  band=(0.5, 40.0), notch=60.0, overwrite=False, verbose=True) -> None:
    root, cache = Path(root), Path(cache)
    pdir = root / patient
    seizures = parse_summary(pdir / f"{patient}-summary.txt")
    (cache / patient).mkdir(parents=True, exist_ok=True)
    skipped = []
    for edf in sorted(pdir.glob("*.edf")):
        npy = cache / patient / (edf.stem + ".npy")
        meta = cache / patient / (edf.stem + ".json")
        if npy.exists() and meta.exists() and not overwrite:
            continue
        raw, fs, labels = _read_edf(edf)
        if raw is None:
            skipped.append(edf.name)
            continue
        x = preprocess(raw, fs, fs_out, band=band, notch=notch)
        np.save(npy, x.astype(np.float16))
        meta.write_text(json.dumps({"patient": patient, "name": edf.stem, "fs": fs_out,
                                    "seizures": seizures.get(edf.name, []),
                                    "channels": CHANNELS_18}))
        if verbose:
            print(f"cached {edf.name}: {x.shape[1]/fs_out/60:.1f} min, "
                  f"{len(seizures.get(edf.name, []))} seizures")
    if skipped and verbose:
        print(f"[{patient}] skipped (montage mismatch): {skipped}")


def load_patient(cache: str | Path, patient: str) -> List[Recording]:
    """Memory-mapped Recordings for one patient (from cache_patient output)."""
    recs = []
    for meta in sorted((Path(cache) / patient).glob("*.json")):
        m = json.loads(meta.read_text())
        data = np.load(meta.with_suffix(".npy"), mmap_mode="r")
        recs.append(Recording(patient=m["patient"], name=m["name"], data=data, fs=m["fs"],
                              seizures=[tuple(s) for s in m["seizures"]], channels=m["channels"]))
    return recs


def load_patients(cache, patients) -> Dict[str, List[Recording]]:
    return {p: load_patient(cache, p) for p in patients}
