import numpy as np
import torch

from seizure.encoding import delta_modulate
from seizure.models import build_model
from seizure.train import _decisions_from_steps
from seizure.windows import WindowIndex
from seizure.data.synthetic import make_synthetic_dataset


def test_delta_chunked_equals_full():
    x = torch.randn(2, 3, 500).cumsum(-1) * 0.1
    full = delta_modulate(x, 0.3)
    a, ref = delta_modulate(x[:, :, :173], 0.3, return_ref=True)
    b = delta_modulate(x[:, :, 173:], 0.3, ref=ref)
    assert torch.equal(full, torch.cat([a, b], -1))


def test_stream_equals_one_pass():
    torch.manual_seed(0)
    m = build_model("snn", 18, 128.0, streaming=True, stream_chunk_s=1.3).eval()
    x = torch.randn(1, 18, 1000)
    with torch.no_grad():
        ref = m.per_step_logits(x).numpy()
    out = m.stream(x.numpy())
    assert np.allclose(ref, out, atol=1e-5)


def test_decisions_from_steps():
    u = np.arange(10, dtype=float)
    d = _decisions_from_steps(u, np.array([4, 10]), 2)
    assert np.allclose(d, [2.5, 8.5])


def test_onset_sampling_and_seq_labels():
    recs = make_synthetic_dataset(1, 3, 300, seed=1)["syn00"]
    idx = WindowIndex(recs, 4.0, 0.5, onset_s=10)
    rows = idx.balanced_sample(400, 0.5, np.random.default_rng(0), onset_fraction=0.5)
    assert idx.rows[rows, 3].sum() >= 100           # half of the 200 positives come from onsets
    assert (idx.rows[idx.rows[:, 3] == 1, 2] == 1).all()   # onset windows are seizure windows


def test_rate_penalty_one_sided():
    m = build_model("snn", 18, 128.0, rate_reg=1.0, target_rate=0.5)
    m.train(); m(torch.randn(4, 18, 64))
    assert float(m.reg_loss()) == 0.0 or all(r > 0.5 for r in m.firing_rates())
