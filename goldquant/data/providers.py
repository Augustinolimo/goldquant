"""Data providers. Every provider returns the same daily table, indexed by date.

Columns: open high low close volume open_interest atm_iv iv_far dxy real_yield vix
Optional news: DataFrame(date, headline).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DataConfig

REQUIRED = ["open", "high", "low", "close", "volume", "open_interest",
            "atm_iv", "iv_far", "dxy", "real_yield", "vix"]


@dataclass
class MarketData:
    frame: pd.DataFrame
    news: pd.DataFrame | None = None
    synthetic: bool = False


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Reject bad data instead of silently repairing it."""
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("dates must be sorted and unique")
    if df[REQUIRED].isna().any().any():
        raise ValueError("NaNs in data; fix at source (no silent forward fill)")
    if (df[["open", "high", "low", "close", "atm_iv", "iv_far"]] <= 0).any().any():
        raise ValueError("prices and IV must be positive")
    if (df.high < df[["open", "close", "low"]].max(axis=1) - 1e-9).any() or \
       (df.low > df[["open", "close", "high"]].min(axis=1) + 1e-9).any():
        raise ValueError("inconsistent OHLC bars")
    if (df.atm_iv > 3).any():
        raise ValueError("atm_iv must be a decimal (0.18), not a percent (18)")
    return df


class DataProvider(ABC):
    """TODO(live): add a vendor adapter (CME, Databento, broker API) by subclassing this."""

    @abstractmethod
    def load(self) -> MarketData: ...


class SyntheticProvider(DataProvider):
    """Regime-switching fake data for testing the PLUMBING. It has no real-world meaning."""

    def __init__(self, cfg: DataConfig):
        self.cfg = cfg

    def load(self) -> MarketData:
        rng = np.random.default_rng(self.cfg.seed)
        n = self.cfg.days
        P = np.array([[0.98, 0.02], [0.06, 0.94]])       # calm <-> stressed
        state = np.zeros(n, int)
        for t in range(1, n):
            state[t] = rng.choice(2, p=P[state[t - 1]])
        var = np.zeros(n)
        ret = np.zeros(n)
        var[0] = (0.14 ** 2) / 252
        for t in range(1, n):                              # GARCH-like clustering
            base = ((0.12, 0.28)[state[t]] ** 2) / 252
            var[t] = 0.07 * base + 0.08 * ret[t - 1] ** 2 + 0.85 * var[t - 1]
            ret[t] = rng.standard_t(6) * np.sqrt(var[t] * 4 / 6)
        close = 300 * np.exp(np.cumsum(ret))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.002, n))
        wick = np.abs(rng.normal(0, np.sqrt(var), (2, n)))
        iv = np.clip(np.sqrt(var * 252) * np.exp(rng.normal(0.08, 0.08, n)), 0.07, 0.8)
        dxy = 103 * np.exp(np.cumsum(-0.15 * ret + rng.normal(0, 0.003, n)))
        df = pd.DataFrame({
            "open": op,
            "high": np.maximum(op, close) * (1 + wick[0]),
            "low": np.minimum(op, close) * (1 - wick[1]),
            "close": close,
            "volume": rng.lognormal(16, 0.3, n) * (1 + state),
            "open_interest": 3e5 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
            "atm_iv": iv,
            "iv_far": 0.7 * iv + 0.3 * 0.16,
            "dxy": dxy,
            "real_yield": 1.8 + np.cumsum(rng.normal(0, 0.02, n)),
            "vix": np.clip(14 + 10 * state + rng.normal(0, 2, n), 9, 80),
        }, index=pd.bdate_range(end="2026-12-28", periods=n, name="date"))
        return MarketData(validate_frame(df), synthetic=True)


class CSVProvider(DataProvider):
    """Reads <dir>/market.csv (date + REQUIRED columns) and optional <dir>/news.csv."""

    def __init__(self, cfg: DataConfig):
        self.dir = Path(cfg.csv_dir)

    def load(self) -> MarketData:
        df = pd.read_csv(self.dir / "market.csv", parse_dates=["date"]).set_index("date")
        news_path = self.dir / "news.csv"
        news = pd.read_csv(news_path, parse_dates=["date"]) if news_path.exists() else None
        return MarketData(validate_frame(df), news=news)


def make_provider(cfg: DataConfig) -> DataProvider:
    providers = {"synthetic": SyntheticProvider, "csv": CSVProvider}
    if cfg.provider not in providers:
        raise ValueError(f"unknown provider {cfg.provider!r}")
    return providers[cfg.provider](cfg)
