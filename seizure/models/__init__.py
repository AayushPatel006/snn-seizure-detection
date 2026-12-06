from .baselines import CNN1D, LSTMNet
from .snn import RecurrentSNN

REGISTRY = {"snn": RecurrentSNN, "cnn": CNN1D, "lstm": LSTMNet}


def build_model(name: str, n_channels: int, fs: float, **kwargs):
    """name: 'snn', 'cnn', 'lstm', or an ablation like 'snn_norec' / 'snn_current'."""
    base = name.split("_")[0]
    kw = dict(kwargs)
    if name == "snn_norec":
        kw["recurrent"] = False
    if name == "snn_current":
        kw["encoding"] = "current"
    if base == "snn":
        return RecurrentSNN(n_channels=n_channels, fs=fs, **kw)
    return REGISTRY[base](n_channels=n_channels, **kw)
