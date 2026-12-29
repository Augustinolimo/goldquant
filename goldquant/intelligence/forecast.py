"""Ensemble forecasts with uncertainty.

Volatility: HAR regression + quantile gradient boosting (+ optional transformer).
Direction: a small bag of gradient-boosted trees on different recent windows.
Training labels that overlap the prediction date are purged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import Ridge

from ..analytics.features import FEATURES
from ..utils import get_logger

HAR = ["rv5", "rv22", "rv66", "atm_iv"]


@dataclass(frozen=True)
class Forecast:
    p_up: float
    vol: float          # annualised, over the horizon
    vol_low: float      # ~10th percentile
    vol_high: float     # ~90th percentile
    uncertainty: float  # 0 (confident) .. 1 (no idea)


def make_labels(f: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Forward labels. NaN where the future is not yet known."""
    r = np.log(f.close).diff()
    fwd_ret = np.log(f.close.shift(-horizon) / f.close)
    fwd_var = sum((r.shift(-i) ** 2) for i in range(1, horizon + 1)) / horizon
    return pd.DataFrame({"ret": fwd_ret, "vol": np.sqrt(fwd_var * 252)}, index=f.index)


class EnsembleForecaster:
    def __init__(self, horizon: int = 5, use_transformer: bool = False, seed: int = 0):
        self.horizon, self.use_transformer, self.seed = horizon, use_transformer, seed

    def fit(self, f: pd.DataFrame) -> "EnsembleForecaster":
        """Train using only rows whose labels are fully known inside `f`."""
        y = make_labels(f, self.horizon).dropna()
        if len(y) < 250:
            raise ValueError("need at least 250 labelled rows to train")
        X = f.loc[y.index]
        logv = np.log(y.vol.clip(lower=0.02))
        self.har = Ridge(alpha=1e-3).fit(np.log(X[HAR]), logv)
        self.q = {a: GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=80,
                                               max_depth=2, learning_rate=0.05,
                                               random_state=self.seed).fit(X[FEATURES], logv)
                  for a in (0.1, 0.5, 0.9)}
        up = (y.ret > 0).astype(int)
        self.trees = [GradientBoostingClassifier(
            n_estimators=60, max_depth=2, learning_rate=0.03, subsample=0.7,
            random_state=self.seed + i).fit(X[FEATURES].iloc[-n:], up.iloc[-n:])
            for i, n in enumerate((len(X), min(len(X), 750), min(len(X), 500)))]
        self.net = None
        if self.use_transformer:
            try:
                from .transformer import TransformerVol
                self.net = TransformerVol(seed=self.seed).fit(f.loc[: y.index[-1]], logv)
            except ImportError:
                get_logger().warning("torch not installed; transformer disabled")
        return self

    def predict(self, f: pd.DataFrame) -> Forecast:
        """Forecast from the LAST row of `f` (which may include history for sequences)."""
        x = f.iloc[[-1]]
        vols = [float(np.exp(self.har.predict(np.log(x[HAR]))[0])),
                float(np.exp(self.q[0.5].predict(x[FEATURES])[0]))]
        if self.net is not None:
            vols.append(float(np.exp(self.net.predict(f))))
        lo, hi = sorted(float(np.exp(self.q[a].predict(x[FEATURES])[0])) for a in (0.1, 0.9))
        vol = float(np.mean(vols))
        probs = np.array([m.predict_proba(x[FEATURES])[0, 1] for m in self.trees])
        p = 0.5 + 0.7 * (probs.mean() - 0.5)          # shrink: trees are overconfident
        disagreement = probs.std() * 4 + np.std(vols) / vol
        width = max(hi - lo, 0) / vol
        unc = float(np.clip(0.5 * disagreement + 0.35 * width, 0, 1))
        return Forecast(float(p), vol, min(lo, vol), max(hi, vol), unc)
