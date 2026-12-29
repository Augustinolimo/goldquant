"""Scenario generator: filtered block bootstrap rescaled to the forecast volatility,
plus fixed stress shocks. A simple, transparent generative model (no GAN/diffusion).
"""
from __future__ import annotations

import numpy as np

STRESS_MOVES = (-0.08, -0.05, -0.03, 0.03, 0.05, 0.08)


def simulate_terminal(S: float, hist_returns: np.ndarray, vol: float, days: int,
                      n: int = 4000, block: int = 5, seed: int = 0) -> np.ndarray:
    """Terminal prices with ZERO drift. Directional views are added by the caller."""
    rng = np.random.default_rng(seed)
    z = (hist_returns - hist_returns.mean()) / (hist_returns.std() + 1e-12)
    k = int(np.ceil(days / block))
    starts = rng.integers(0, len(z) - block, (n, k))
    paths = z[starts[..., None] + np.arange(block)].reshape(n, -1)[:, :days]
    daily = vol / np.sqrt(252)
    return S * np.exp(paths.sum(axis=1) * daily - 0.5 * daily ** 2 * days)


def tilt(prices: np.ndarray, p_up: float, S: float) -> np.ndarray:
    """Reweight scenarios so that P(price > S) matches p_up. Returns weights."""
    up = prices > S
    share = up.mean()
    if share in (0.0, 1.0):
        return np.full(len(prices), 1 / len(prices))
    w = np.where(up, p_up / share, (1 - p_up) / (1 - share))
    return w / w.sum()
