import numpy as np
import torch

from seizure.data.channels import CHANNEL_SETS, ChannelSubset, select_channels
from seizure.data.synthetic import make_synthetic_dataset
from seizure.experiments import _model_kwargs, seizure_cv_folds
from seizure.models import build_model
from seizure.preprocess import ChannelScaler
from seizure.robustness import PerturbedScaler, quantize_model


def test_channel_subset_matches_rows():
    x = np.arange(18 * 100, dtype=np.float32).reshape(18, 100)
    s = ChannelSubset(x, [3, 7])
    assert s.shape == (2, 100)
    assert np.array_equal(s[:, 10:20], x[[3, 7], 10:20])
    assert np.array_equal(np.asarray(s), x[[3, 7]])


def test_select_channels_names():
    d = make_synthetic_dataset(1, 3, 300, seed=0)
    d = select_channels(d, "wearable4")
    r = d["syn00"][0]
    assert r.n_channels == 4 and r.channels == CHANNEL_SETS["wearable4"]


def test_perturbed_scaler_drops_same_channels():
    recs = make_synthetic_dataset(1, 3, 300, seed=0)["syn00"]
    sc = ChannelScaler().fit(recs)
    ps = PerturbedScaler(sc, drop_channels=3, n_channels=18, seed=1)
    w = ps(recs[0].data[:, :256])
    assert (np.abs(w).sum(axis=1) == 0).sum() == 3
    assert np.array_equal(ps.drop, PerturbedScaler(sc, drop_channels=3, n_channels=18, seed=1).drop)


def test_quantize_levels():
    m = build_model("cnn", 18, 128.0)
    q = quantize_model(m, 2)                 # 2 bits -> values in {-s, 0, s} per row
    w = q.features[0].weight.reshape(q.features[0].weight.shape[0], -1)
    assert all(len(torch.unique(row)) <= 3 for row in w)
    assert not torch.equal(m.features[0].weight, q.features[0].weight)


def test_seizure_cv_covers_every_seizure_once():
    recs = make_synthetic_dataset(1, 10, 300, seizure_rec_fraction=0.6, seed=4)["syn00"]
    folds = seizure_cv_folds(recs)
    tested = [r.name for f in folds for r in f["test"]]
    assert len(tested) == len(set(tested)) == len(recs)          # every recording tested exactly once
    for f in folds:
        names = [r.name for r in f["train"] + f["val"] + f["test"]]
        assert len(names) == len(set(names)) == len(recs)        # no overlap inside a fold
        assert any(r.has_seizure for r in f["val"]) and any(r.has_seizure for r in f["train"])


def test_model_win_override():
    cfg = {"models": {"cnn_w1": {"win_s": 1.0}, "snn": {"hidden": [8]}}}
    assert _model_kwargs(cfg, "cnn_w1") == ({}, 1.0)
    assert _model_kwargs(cfg, "snn") == ({"hidden": [8]}, None)


def test_noise_is_band_limited_by_default():
    import numpy as np
    from scipy import signal
    from seizure.robustness import PerturbedScaler
    ident = lambda w: np.zeros_like(np.asarray(w, dtype=np.float32))
    x = np.zeros((18, 128 * 60), np.float32)
    eeg = PerturbedScaler(ident, noise_std=1.0, seed=0)(x)
    white = PerturbedScaler(ident, noise_std=1.0, seed=0, noise_band="white")(x)
    f, pe = signal.welch(eeg, fs=128, axis=-1)
    _, pw = signal.welch(white, fs=128, axis=-1)
    hi = f > 50
    assert pe[:, hi].mean() < 0.05 * pw[:, hi].mean()   # almost no power above 40 Hz
    assert abs(eeg.std() - 1.0) < 0.05                  # noise_std keeps its meaning
