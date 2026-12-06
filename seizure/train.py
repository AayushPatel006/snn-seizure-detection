"""Training and streaming inference shared by every model."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .windows import WindowDataset, WindowIndex, iter_recording_windows, labels_at


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(index, rows, scaler, bs, augment, seed, workers=0):
    return DataLoader(WindowDataset(index, rows, scaler, augment, seed), batch_size=bs, shuffle=False,
                      num_workers=workers, drop_last=False)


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
              weight_decay, patience, val_samples, exclude_postictal_s, seed
    `params` lets adaptation fine-tune only a subset (e.g. the readout layer).
    """
    rng = np.random.default_rng(cfg.get("seed", 0))
    tr = WindowIndex(train_recs, cfg["win_s"], cfg["stride_s"], cfg.get("exclude_postictal_s", 0))
    va = WindowIndex(val_recs, cfg["win_s"], cfg["stride_s"])
    val_rows = va.balanced_sample(cfg.get("val_samples", 2000), 0.3, np.random.default_rng(123))
    val_loader = _loader(va, val_rows, scaler, cfg["batch_size"], False, 0)

    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 1e-4))
    pos_frac = cfg.get("pos_fraction", 0.3)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, hist = -1, None, 0, []
    for ep in range(cfg["epochs"]):
        t0 = time.time()
        model.train()
        rows = tr.balanced_sample(cfg["samples_per_epoch"], pos_frac, rng)
        tot, nb = 0.0, 0
        dev = next(model.parameters()).device
        for x, y in _loader(tr, rows, scaler, cfg["batch_size"], cfg.get("augment", True), int(rng.integers(1e9))):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            z = model(x)
            loss = lossf(z, y)
            reg = model.reg_loss() if hasattr(model, "reg_loss") else 0.0
            (loss + reg).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        z, y = _logits(model, val_loader)
        ap = float(average_precision_score(y, z)) if 0 < y.sum() < len(y) else 0.0
        hist.append(dict(epoch=ep, loss=tot / max(nb, 1), val_auprc=ap, sec=time.time() - t0))
        log(f"  ep {ep:02d} loss {tot/max(nb,1):.4f} val_AUPRC {ap:.4f} ({time.time()-t0:.0f}s)")
        if ap > best + 1e-4:
            best, best_state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.get("patience", 5):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_recordings(model, recs, scaler, win_s, stride_s, batch_size=512):
    """Run the model over every window of every recording (streaming order)."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for r in recs:
        ts, ps = [], []
        for t, xb in iter_recording_windows(r, scaler, win_s, stride_s, batch_size):
            ts.append(t); ps.append(torch.sigmoid(model(xb.to(dev))).cpu().numpy())
        t = np.concatenate(ts); p = np.concatenate(ps)
        out.append(dict(name=r.name, patient=r.patient, t=t, p=p, y=labels_at(t, r.seizures),
                        seizures=list(r.seizures), duration=r.duration))
    return out
