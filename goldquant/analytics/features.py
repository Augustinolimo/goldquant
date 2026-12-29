"""Causal features: every value at date t uses information up to and including t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.providers import MarketData
from ..intelligence.sentiment import daily_sentiment

FEATURES = ["r1", "r5", "r20", "rv5", "rv22", "rv66", "gk22", "atm_iv", "iv_rank",
            "iv_pct", "vrp", "term", "dxy_r5", "ry_d5", "vix", "vol_z", "oi_chg",
            "shock_z", "sentiment"]


def realized_vol(ret: pd.Series, n: int) -> pd.Series:
    return np.sqrt((ret ** 2).rolling(n).mean() * 252)


def garman_klass(df: pd.DataFrame, n: int) -> pd.Series:
    hl = np.log(df.high / df.low) ** 2
    co = np.log(df.close / df.open) ** 2
    return np.sqrt((0.5 * hl - (2 * np.log(2) - 1) * co).clip(lower=0).rolling(n).mean() * 252)


def build_features(data: MarketData) -> pd.DataFrame:
    d = data.frame
    r = np.log(d.close).diff()
    f = pd.DataFrame(index=d.index)
    f["r1"], f["r5"], f["r20"] = r, r.rolling(5).sum(), r.rolling(20).sum()
    for n in (5, 22, 66):
        f[f"rv{n}"] = realized_vol(r, n)
    f["gk22"] = garman_klass(d, 22)
    f["atm_iv"] = d.atm_iv
    lo, hi = d.atm_iv.rolling(252).min(), d.atm_iv.rolling(252).max()
    f["iv_rank"] = (d.atm_iv - lo) / (hi - lo).replace(0, np.nan)
    f["iv_pct"] = d.atm_iv.rolling(252).rank(pct=True)
    f["vrp"] = d.atm_iv - f.rv22                        # volatility risk premium
    f["term"] = d.iv_far - d.atm_iv                     # > 0: contango
    f["dxy_r5"] = np.log(d.dxy).diff(5)
    f["ry_d5"] = d.real_yield.diff(5)
    f["vix"] = d.vix
    lv = np.log(d.volume)
    f["vol_z"] = (lv - lv.rolling(60).mean()) / lv.rolling(60).std()
    f["oi_chg"] = d.open_interest.pct_change(5)
    f["shock_z"] = r / r.rolling(60).std().shift(1)     # today versus prior volatility
    f["sentiment"] = daily_sentiment(data.news, d.index)
    f["close"] = d.close
    return f.dropna()
