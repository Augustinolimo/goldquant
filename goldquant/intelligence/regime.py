"""Two-state volatility regime using a causal forward filter (no smoothing, no lookahead).

States are Gaussian mixture components on daily returns, ordered calm -> stressed.
"""
from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture


class RegimeFilter:
    def __init__(self, persistence: float = 0.95, seed: int = 0):
        self.persistence, self.seed = persistence, seed

    def fit(self, returns: np.ndarray) -> "RegimeFilter":
        gm = GaussianMixture(2, random_state=self.seed, n_init=3).fit(returns.reshape(-1, 1))
        order = np.argsort(gm.covariances_.ravel())
        self.mu = gm.means_.ravel()[order]
        self.sd = np.sqrt(gm.covariances_.ravel()[order])
        return self

    def filter(self, returns: np.ndarray) -> np.ndarray:
        """P(stressed) at each t given returns up to t."""
        P = np.array([[self.persistence, 1 - self.persistence],
                      [1 - self.persistence, self.persistence]])
        p, out = np.array([0.5, 0.5]), np.empty(len(returns))
        for t, x in enumerate(returns):
            like = np.exp(-0.5 * ((x - self.mu) / self.sd) ** 2) / self.sd
            p = (p @ P) * (like + 1e-300)
            p /= p.sum()
            out[t] = p[1]
        return out
