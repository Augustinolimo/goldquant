"""Optional small Transformer encoder for log realised volatility (requires torch).

It is one ensemble member, never the sole decision maker: daily data is too small
for a large network to be trustworthy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

COLS = ["r1", "rv5", "rv22", "atm_iv", "shock_z", "vix"]
SEQ = 32


class _Net(nn.Module):
    def __init__(self, n: int, d: int = 16):
        super().__init__()
        self.inp = nn.Linear(n, d)
        self.pos = nn.Parameter(torch.zeros(1, SEQ, d))
        layer = nn.TransformerEncoderLayer(d, 2, 32, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1)
        self.out = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.enc(self.inp(x) + self.pos)[:, -1]).squeeze(-1)


class TransformerVol:
    def __init__(self, epochs: int = 8, seed: int = 0):
        self.epochs, self.seed = epochs, seed

    def _scale(self, f: pd.DataFrame) -> np.ndarray:
        return ((f[COLS].to_numpy() - self.mu) / self.sd).astype(np.float32)

    def fit(self, f: pd.DataFrame, target: pd.Series) -> "TransformerVol":
        torch.manual_seed(self.seed)
        train = f.loc[: target.index[-1]]
        self.mu, self.sd = train[COLS].mean().to_numpy(), train[COLS].std().to_numpy() + 1e-9
        self.y0 = float(target.mean())
        Z = self._scale(train)
        y = target.reindex(train.index).to_numpy()
        idx = [i for i in range(SEQ - 1, len(train)) if not np.isnan(y[i])]
        X = torch.from_numpy(np.stack([Z[i - SEQ + 1: i + 1] for i in idx]))
        Y = torch.tensor((y[idx] - self.y0).astype(np.float32))
        self.net = _Net(len(COLS))
        opt = torch.optim.AdamW(self.net.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(self.epochs):
            for b in torch.randperm(len(X)).split(64):
                opt.zero_grad()
                nn.functional.huber_loss(self.net(X[b]), Y[b]).backward()
                opt.step()
        self.net.eval()
        return self

    def predict(self, f: pd.DataFrame) -> float:
        with torch.no_grad():
            return float(self.net(torch.from_numpy(self._scale(f.iloc[-SEQ:])[None]))[0]) + self.y0
