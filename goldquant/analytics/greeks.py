"""Black-Scholes-Merton prices and Greeks, IV solver and a simple skew surface.

For options on GC futures (Black-76) pass q = r. GLD options are American; this European
approximation ignores early exercise, which matters for deep ITM short legs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class Greeks:
    price: float
    delta: float
    gamma: float
    vega: float    # per 1 vol point (0.01)
    theta: float   # per calendar day
    rho: float     # per 1% rate


def black_scholes(S: float, K: float, T: float, iv: float, r: float,
                  kind: str, q: float = 0.0) -> Greeks:
    if kind not in ("C", "P"):
        raise ValueError("kind must be 'C' or 'P'")
    w = 1.0 if kind == "C" else -1.0
    if T <= 0 or iv <= 0:
        return Greeks(max(w * (S - K), 0.0), w * float(w * (S - K) > 0), 0, 0, 0, 0)
    sq = iv * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * iv ** 2) * T) / sq
    d2 = d1 - sq
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    price = w * (S * dq * norm.cdf(w * d1) - K * dr * norm.cdf(w * d2))
    theta = (-S * dq * norm.pdf(d1) * iv / (2 * np.sqrt(T))
             - w * r * K * dr * norm.cdf(w * d2) + w * q * S * dq * norm.cdf(w * d1))
    return Greeks(float(price), float(w * dq * norm.cdf(w * d1)),
                  float(dq * norm.pdf(d1) / (S * sq)),
                  float(S * dq * norm.pdf(d1) * np.sqrt(T) / 100),
                  float(theta / 365), float(w * K * T * dr * norm.cdf(w * d2) / 100))


def implied_vol(price: float, S: float, K: float, T: float, r: float,
                kind: str, q: float = 0.0) -> float:
    """Return NaN when the quote is outside no-arbitrage bounds."""
    f = lambda v: black_scholes(S, K, T, v, r, kind, q).price - price
    try:
        return float(brentq(f, 1e-4, 5.0))
    except ValueError:
        return float("nan")


def strike_iv(atm_iv: float, S: float, K: float, T: float,
              skew: float = 0.03, curve: float = 0.04) -> float:
    """Parametric smile in standardised moneyness; gold often has call skew (skew > 0).

    TODO(live): replace with a surface fitted to real chains (e.g. SVI).
    """
    m = np.log(K / S) / max(atm_iv * np.sqrt(max(T, 1 / 365)), 1e-6)
    m = float(np.clip(m, -3, 3))
    return float(max(atm_iv * (1 + skew * m + curve * m * m), 0.03))
