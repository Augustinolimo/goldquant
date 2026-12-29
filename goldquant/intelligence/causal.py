"""Granger-style predictive check. It tests incremental predictability, NOT true causality."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist


def granger_p(y: pd.Series, x: pd.Series, lags: int = 3) -> float:
    d = pd.concat({"y": y, "x": x}, axis=1)
    Ly = [d.y.shift(i) for i in range(1, lags + 1)]
    Lx = [d.x.shift(i) for i in range(1, lags + 1)]
    m = pd.concat([d.y] + Ly + Lx, axis=1).dropna().to_numpy()
    target, const = m[:, 0], np.ones((len(m), 1))

    def rss(X):
        return float(((target - X @ np.linalg.lstsq(X, target, rcond=None)[0]) ** 2).sum())

    r0 = rss(np.hstack([const, m[:, 1:lags + 1]]))
    r1 = rss(np.hstack([const, m[:, 1:]]))
    dof = len(m) - 2 * lags - 1
    F = ((r0 - r1) / lags) / (r1 / dof)
    return float(f_dist.sf(F, lags, dof))
