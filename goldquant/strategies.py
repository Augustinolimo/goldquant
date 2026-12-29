"""Rule-based gold exposure strategies (long GLD or cash), compared with buy-and-hold.

The rules and their parameters are FIXED IN ADVANCE and are not tuned to results. Changing
them until something passes would be overfitting.

Input: daily frame with close, dxy, real_yield and optional cot_oi, mm_net, swap_net.
Optional central-bank file: CSV (published, tonnes) dated when each figure was PUBLIC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COST_PER_TURN = 0.0005   # 5 bps per unit of exposure traded
TRADE_DELAY = 2          # decide on close t, trade next close, earn from the day after
PASS_T = 2.5             # stricter than 2 because several rules are tried


def signals(d: pd.DataFrame, central: pd.DataFrame | None = None) -> pd.DataFrame:
    """Target exposure (0..1) decided with information available at each close."""
    r = np.log(d.close).diff()
    s = pd.DataFrame(index=d.index)
    s["buy_hold"] = 1.0
    above = (d.close > d.close.rolling(200).mean()).astype(float)
    momentum = (d.close > d.close.shift(252)).astype(float)
    s["trend"] = (above + momentum) / 2
    vol = r.rolling(60).std() * np.sqrt(252)
    s["trend_voltarget"] = s.trend * (0.12 / vol).clip(upper=1)
    falling_yield = (d.real_yield.diff(63) < 0).astype(float)
    weak_dollar = (d.dxy < d.dxy.rolling(200).mean()).astype(float)
    s["macro"] = (falling_yield + weak_dollar) / 2
    if {"cot_oi", "mm_net", "swap_net"} <= set(d.columns):
        crowd = (d.mm_net / d.cot_oi).rolling(756, min_periods=504).rank(pct=True)
        s["trend_uncrowded"] = (s.trend * np.where(crowd > 0.9, 0.5, 1.0)).where(crowd.notna())
        bank = d.swap_net / d.cot_oi          # experimental: follow dealers' 13-week change
        s["bank_dealers"] = (bank.diff(65) > 0).astype(float).where(bank.diff(65).notna())
    if central is not None and len(central) >= 15:
        t = central.set_index("published").tonnes.sort_index()
        strong = (t.rolling(3).mean() > t.rolling(12).mean()).astype(float)
        strong = strong.where(t.rolling(12).mean().notna()).dropna()
        s["central_banks"] = strong.reindex(d.index.union(strong.index)).ffill().reindex(d.index)
    extra = [c for c in ("trend_voltarget", "macro", "trend_uncrowded", "bank_dealers",
                         "central_banks") if c in s]
    s["ensemble"] = s[extra].mean(axis=1, skipna=False)
    warm = d.close.shift(252).notna() & vol.notna() & d.dxy.rolling(200).mean().notna()
    return s.where(warm).dropna()


def evaluate_strategies(d: pd.DataFrame, central: pd.DataFrame | None = None) -> pd.DataFrame:
    s = signals(d, central)
    ret = d.close.pct_change().reindex(s.index)
    weights = s.shift(TRADE_DELAY).dropna()
    ret = ret.loc[weights.index]
    out = {}
    for name in weights:
        w = weights[name]
        net = w * ret - w.diff().abs().fillna(w.iloc[0]) * COST_PER_TURN
        eq = (1 + net).cumprod()
        half = len(net) // 2
        sharpe = lambda x: float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else 0.0
        out[name] = {"cagr": float(eq.iloc[-1] ** (252 / len(eq)) - 1), "sharpe": sharpe(net),
                     "max_dd": float((1 - eq / eq.cummax().clip(lower=1)).max()),
                     "sharpe_1st": sharpe(net.iloc[:half]), "sharpe_2nd": sharpe(net.iloc[half:]),
                     "alpha_t": _alpha_t(net, ret)}
    res = pd.DataFrame(out).T
    res.attrs["start"], res.attrs["end"] = weights.index[0], weights.index[-1]
    return res


def _alpha_t(y: pd.Series, x: pd.Series) -> float:
    """t-stat of the return NOT explained by simply holding gold."""
    var = x.var()
    if var == 0 or np.allclose(y, x, atol=1e-3):
        return 0.0
    resid = y - (np.cov(y, x)[0, 1] / var) * x
    return float(resid.mean() / resid.std() * np.sqrt(len(resid))) if resid.std() > 0 else 0.0


def report(res: pd.DataFrame, stance: pd.Series) -> str:
    lines = [f"Test {res.attrs['start'].date()} to {res.attrs['end'].date()}, after costs",
             "", f"{'strategy':16s}{'yr%':>6s}{'sharpe':>7s}{'drop%':>6s}{'t':>6s}{'now':>6s}"]
    for name, m in res.iterrows():
        lines.append(f"{name:16s}{m.cagr * 100:6.1f}{m.sharpe:7.2f}{m.max_dd * 100:6.0f}"
                     f"{m.alpha_t:6.1f}{stance[name]:6.0%}")
    passed = [n for n, m in res.iterrows()
              if n != "buy_hold" and m.alpha_t >= PASS_T
              and m.sharpe_1st > res.sharpe_1st["buy_hold"]
              and m.sharpe_2nd > res.sharpe_2nd["buy_hold"]]
    lines += ["", f"Pass = t >= {PASS_T} AND better Sharpe than buy_hold in both halves.",
              "PASSED: " + (", ".join(passed) if passed else "none"),
              "'now' = share of the gold allocation the rule would hold. Not advice."]
    return "\n".join(lines)
