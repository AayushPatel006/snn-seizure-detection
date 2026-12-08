"""Training and inference shared by every model."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .windows import WindowDataset, WindowIndex, iter_recording_windows, labels_at, window_ends


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(index, rows, scaler, bs, augment, seed, workers=0, seq_labels=False):
    return DataLoader(WindowDataset(index, rows, scaler, augment, seed, seq_labels=seq_labels),
                      batch_size=bs, shuffle=False, num_workers=workers, drop_last=False)


@torch.no_grad()
def _logits(model, loader):
    model.eval()
    dev = next(model.parameters()).device
    zs, ys = [], []
    for x, y in loader:
        zs.append(model(x.to(dev)).cpu()); ys.append(y)
    return torch.cat(zs).numpy(), torch.cat(ys).numpy()


def train_model(model, train_recs, val_recs, scaler, cfg, log=print, params=None):
    """Balanced-sampling training with early stopping on validation AUPRC.

    cfg keys: win_s, stride_s, epochs, samples_per_epoch, pos_fraction, batch_size, lr,
              weight_decay, patience, val_samples, exclude_postictal_s, seed,
              onset_fraction (v2, default 0)
    Models may override the training window length (model.train_win_s) and ask for a
    loss at every time step (model.seq_loss) -- used by the streaming SNN.
    `params` lets adaptation fine-tune only a subset (e.g. the readout layer).
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    win = getattr(model, "train_win_s", None) or cfg["win_s"]
    seq = bool(getattr(model, "seq_loss", False))
    burn = getattr(model, "burn_in_steps", 0) if seq else 0
    tr = WindowIndex(train_recs, win, cfg["stride_s"], cfg.get("exclude_postictal_s", 0),
                     cfg.get("onset_s", 10.0))
    va = WindowIndex(val_recs, win, cfg["stride_s"])
    val_rows = va.balanced_sample(cfg.get("val_samples", 2000), 0.3, np.random.default_rng(123))
    val_loader = _loader(va, val_rows, scaler, cfg["batch_size"], False, 0)

    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 1e-4))
    pos_frac = cfg.get("pos_fraction", 0.3)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, hist = -1, None, 0, []
    dev = next(model.parameters()).device
    for ep in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        rows = tr.balanced_sample(cfg["samples_per_epoch"], pos_frac, rng, cfg.get("onset_fraction", 0.0))
        tot, nb = 0.0, 0
        for x, y in _loader(tr, rows, scaler, cfg["batch_size"], cfg.get("augment", True),
                            int(rng.integers(1e9)), seq_labels=seq):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            if seq:
                z = model.per_step_logits(x)              # (B, T): loss at every step after burn-in
                yy = y[:, burn:]
                w = 1.0 + (getattr(model, "seq_neg_weight", 1.0) - 1.0) * (1 - yy)
                loss = nn.functional.binary_cross_entropy_with_logits(z[:, burn:], yy, weight=w)
            else:
                loss = lossf(model(x), y)
            reg = model.reg_loss() if hasattr(model, "reg_loss") else 0.0
            (loss + reg).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        z, y = _logits(model, val_loader)
        ap = float(average_precision_score(y, z)) if 0 < y.sum() < len(y) else 0.0
        rates = model.firing_rates() if hasattr(model, "firing_rates") else None
        hist.append(dict(epoch=ep, loss=tot / max(nb, 1), val_auprc=ap, sec=time.time() - t0, rates=rates))
        rtxt = f" rates {[round(r, 3) for r in rates]}" if rates else ""
        log(f"  ep {ep:02d} loss {tot/max(nb,1):.4f} val_AUPRC {ap:.4f}{rtxt} ({time.time()-t0:.0f}s)")
        if ap > best + 1e-4:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.get("patience", 5):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


def _decisions_from_steps(u, ends, readout_steps):
    """Mean of per-step logits over the last readout_steps before each decision time."""
    c = np.concatenate([[0.0], np.cumsum(u, dtype=np.float64)])
    lo = np.maximum(ends - readout_steps, 0)
    return (c[ends] - c[lo]) / (ends - lo)


@torch.no_grad()
def predict_recordings(model, recs, scaler, win_s, stride_s, batch_size=512):
    """One seizure probability per decision time (every stride_s, first at win_s) for
    every recording. Windowed models see the last win_s seconds; a streaming model runs
    continuously over the whole recording and is read out on the same time grid."""
    model.eval()
    dev = next(model.parameters()).device
    if hasattr(model, "reset_rate_meter"):
        model.reset_rate_meter()
    out = []
    if getattr(model, "streaming", False):
        # Recordings of similar length run side by side as one batch (zero-padded at the
        # end; the model is causal, so padding never changes earlier outputs). Neuron
        # state is never reset inside a recording.
        bs = getattr(model, "stream_batch", 16)
        order = sorted(range(len(recs)), key=lambda i: recs[i].data.shape[1])
        res = {}
        for g in range(0, len(order), bs):
            grp = [recs[i] for i in order[g:g + bs]]
            n = max(r.data.shape[1] for r in grp)
            x = np.zeros((len(grp), grp[0].n_channels, n), np.float32)
            for j, r in enumerate(grp):
                x[j, :, :r.data.shape[1]] = scaler(r.data)
            u_all = model.stream(x, dev)
            for j, r in enumerate(grp):
                t = window_ends(r, win_s, stride_s)
                ends = np.round(t * r.fs).astype(np.int64)
                z = _decisions_from_steps(u_all[j, :r.data.shape[1]], ends, model.readout_steps)
                res[r.name] = dict(name=r.name, patient=r.patient, t=t, p=1 / (1 + np.exp(-z)),
                                   y=labels_at(t, r.seizures), seizures=list(r.seizures), duration=r.duration)
        return [res[r.name] for r in recs]
    for r in recs:
        ts, ps = [], []
        for t, xb in iter_recording_windows(r, scaler, win_s, stride_s, batch_size):
            ts.append(t); ps.append(torch.sigmoid(model(xb.to(dev))).cpu().numpy())
        t = np.concatenate(ts); p = np.concatenate(ps)
        out.append(dict(name=r.name, patient=r.patient, t=t, p=p, y=labels_at(t, r.seizures),
                        seizures=list(r.seizures), duration=r.duration))
    return out
