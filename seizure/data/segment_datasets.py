"""Dataset 2 from the proposal: small *segment* datasets (Bonn, BEED) used to
get models training quickly before scaling up to CHB-MIT.

These datasets are collections of short, pre-cut segments with one label
each. They have no continuous timeline, so they can only answer
window-level questions (AUROC / F1); event sensitivity, FA/h and detection
latency must come from CHB-MIT. Do not report latency on these.

Bonn (Andrzejak et al., 2001): sets A-E, 100 single-channel .txt files each,
    4097 samples at 173.61 Hz (23.6 s). Set E = ictal. Folder layout assumed:
    root/{Z,O,N,F,S}/*.txt  (official folder names for sets A..E).
BEED (UCI ML repository, Bangalore EEG Epilepsy Dataset): distributed as a CSV
    with one row per segment. Column layout differs between releases, so the
    loader takes the label column name and treats the remaining numeric columns
    as the flattened signal; check the release notes and adjust
    `n_channels` before relying on it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..preprocess import preprocess

BONN_SETS = {"Z": "A", "O": "B", "N": "C", "F": "D", "S": "E"}


def load_bonn(root, fs_out=128.0, seizure_sets=("S",), use_sets=("Z", "O", "N", "F", "S")):
    X, y = [], []
    for folder in use_sets:
        for f in sorted(Path(root, folder).glob("*.[tT][xX][tT]")):
            sig = np.loadtxt(f, dtype=np.float32)[None, :]
            X.append(preprocess(sig, 173.61, fs_out, band=(0.5, 40.0), notch=None))
            y.append(int(folder in seizure_sets))
    n = min(x.shape[1] for x in X)
    return np.stack([x[:, :n] for x in X]), np.array(y)


def load_beed(csv_path, label_col="y", n_channels=16, fs_in=256.0, fs_out=128.0, seizure_labels=(1,)):
    import pandas as pd
    df = pd.read_csv(csv_path)
    labels = df[label_col].to_numpy()
    sig = df.drop(columns=[label_col]).select_dtypes("number").to_numpy(np.float32)
    if sig.shape[1] % n_channels:
        raise ValueError(f"{sig.shape[1]} signal columns not divisible by n_channels={n_channels}; "
                         "check the BEED release format")
    sig = sig.reshape(len(df), n_channels, -1)
    X = np.stack([preprocess(s, fs_in, fs_out, notch=None) for s in sig])
    return X, np.isin(labels, seizure_labels).astype(int)
