"""Walk-forward forecast check: do the models beat simple baselines on data they never saw?

Test windows do not overlap, and every model and baseline uses past data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analytics.features import build_features
from .config import Config
from .data.providers import MarketData
from .intelligence.forecast import EnsembleForecaster, make_labels


def forecast_table(data: MarketData, cfg: Config, train_min: int = 500,
                   refit_every: int = 63) -> pd.DataFrame:
    f, h = build_features(data), cfg.signal.horizon
    y = make_labels(f, h)
    rows, model, fitted_at = [], None, -refit_every
    for i in range(train_min, len(f) - h, h):
        if i - fitted_at >= refit_every:
            model = EnsembleForecaster(h, cfg.signal.use_transformer).fit(f.iloc[:i + 1])
            fitted_at = i
        fc = model.predict(f.iloc[:i + 1])
        past = y.iloc[:i - h + 1].dropna()          # outcomes already known on day i
        # Implied vol usually overstates realised vol, so correct it using the past only.
        ratio = float(np.median(past.vol / f.atm_iv.loc[past.index]))
        rows.append({"date": f.index[i], "p_up": fc.p_up, "base_rate": (past.ret > 0).mean(),
                     "up": float(y.ret.iloc[i] > 0), "vol": max(y.vol.iloc[i], 0.02),
                     "model_vol": fc.vol, "iv_vol": max(f.atm_iv.iloc[i] * ratio, 0.02)})
    if len(rows) < 30:
        raise ValueError("not enough history to judge forecasts")
    return pd.DataFrame(rows).set_index("date")


def _t_stat(gain: pd.Series) -> float:
    """t-statistic of the average improvement (positive = model is better)."""
    sd = gain.std()
    return float(gain.mean() / sd * np.sqrt(len(gain))) if sd > 0 else 0.0


def judge(t: pd.DataFrame) -> dict[str, float]:
    brier_model = (t.p_up - t.up) ** 2
    brier_base = (t.base_rate - t.up) ** 2

    def qlike(forecast):  # standard loss for noisy volatility targets; lower is better
        return (t.vol / forecast) ** 2 + 2 * np.log(forecast)

    return {
        "n": len(t),
        "model_hit": float(((t.p_up > 0.5) == (t.up > 0.5)).mean()),
        "up_hit": float(t.up.mean()),
        "direction_t": _t_stat(brier_base - brier_model),
        "model_vol_loss": float(qlike(t.model_vol).mean()),
        "iv_vol_loss": float(qlike(t.iv_vol).mean()),
        "vol_t": _t_stat(qlike(t.iv_vol) - qlike(t.model_vol)),
    }


def report(r: dict[str, float]) -> str:
    verdict = lambda t: "BEATS baseline" if t >= 2 else "NOT PROVEN"
    return "\n".join([
        f"Test windows: {r['n']}",
        "",
        "DIRECTION",
        f" model right     {r['model_hit']:.1%}",
        f" 'always up'     {r['up_hit']:.1%}",
        f" score t={r['direction_t']:+.1f}  -> {verdict(r['direction_t'])}",
        "",
        "VOLATILITY (lower is better)",
        f" model loss      {r['model_vol_loss']:.3f}",
        f" market IV loss  {r['iv_vol_loss']:.3f}",
        f" score t={r['vol_t']:+.1f}  -> {verdict(r['vol_t'])}",
        "",
        "t of +2 or more is needed. A pass is not proof of profit.",
    ])
