"""Baselines: CNN and LSTM on the *same* scaled EEG windows (no spike
encoding). Both output one seizure logit per window, consumed by the same
alarm rule and metrics as the SNN."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    kind = "cnn"

    def __init__(self, n_channels=18, widths=(32, 64, 64, 128), kernel=7, dropout=0.3, **_):
        super().__init__()
        blocks, c = [], n_channels
        for w in widths:
            blocks += [nn.Conv1d(c, w, kernel, padding=kernel // 2), nn.BatchNorm1d(w), nn.ReLU(),
                       nn.MaxPool1d(2)]
            c = w
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x).mean(-1)).squeeze(-1)

    def head_parameters(self):
        return self.head.parameters()


class LSTMNet(nn.Module):
    kind = "lstm"

    def __init__(self, n_channels=18, hidden=64, layers=2, frontend_stride=2, dropout=0.2, **_):
        super().__init__()
        # small strided conv frontend halves the sequence length (keeps CPU training tractable)
        self.front = nn.Sequential(nn.Conv1d(n_channels, 32, 5, stride=frontend_stride, padding=2), nn.ReLU())
        self.lstm = nn.LSTM(32, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.front(x).transpose(1, 2)
        o, _ = self.lstm(h)
        return self.head(o[:, -1]).squeeze(-1)

    def head_parameters(self):
        return self.head.parameters()
