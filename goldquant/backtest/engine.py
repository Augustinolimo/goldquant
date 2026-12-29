"""Walk-forward daily backtest with periodic refits and costs.

LIMITATIONS: option values are MODEL prices from ATM IV and a parametric skew, fills are
assumed, stops are checked on daily closes, and assignment/pin risk is ignored.
Real results would likely be worse.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..analytics.features import build_features
from ..config import Config
from ..data.providers import MarketData
from ..pipeline import analyze, fit_models
from ..positions import exit_reason, liquidation_pnl
from ..risk.manager import Position, RiskManager
from ..strategy.structures import TradeIdea


@dataclass
class _Open:
    idea: TradeIdea
    position: Position
    opened: pd.Timestamp


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    rejections: Counter = field(default_factory=Counter)  # why no trade was taken

    def metrics(self) -> dict[str, float]:
        e, t = self.equity, self.trades
        r = e.pct_change().dropna()
        pnl = t.pnl.astype(float)
        gains, losses = float(pnl[pnl > 0].sum()), float(-pnl[pnl <= 0].sum())
        return {
            "total_return": float(e.iloc[-1] / e.iloc[0] - 1),
            "max_drawdown": float((1 - e / e.cummax()).max()),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
            "trades": int(len(t)),
            "win_rate": float((pnl > 0).mean()) if len(t) else 0.0,
            "profit_factor": gains / losses if losses > 0 else float("nan"),
            "worst_trade": float(pnl.min()) if len(t) else 0.0,
        }


def run_backtest(data: MarketData, cfg: Config, train_min: int = 500,
                 refit_every: int = 63, entry_every: int = 5) -> BacktestResult:
    f = build_features(data)
    if len(f) <= train_min + 20:
        raise ValueError("not enough history for a walk-forward test")
    risk, mult = RiskManager(cfg), cfg.instrument.multiplier
    cash, book, curve, trades = cfg.risk.equity, [], {}, []
    model = regime = None
    rejected: Counter = Counter()

    def value(o: _Open, day: pd.Timestamp) -> tuple[float, int]:
        row = f.loc[day]
        return liquidation_pnl(o.idea, o.position.qty, (day - o.opened).days,
                               row.close, row.atm_iv, cfg)

    for n, i in enumerate(range(train_min, len(f))):
        day = f.index[i]
        marks = [(o, *value(o, day)) for o in book]
        equity = cash + sum(p for _, p, _ in marks)
        risk.mark(day.date(), equity)

        for o, pnl, dte in marks:                               # exits first
            qty = o.position.qty
            reason = exit_reason(o.idea, qty, pnl, dte, risk.killed, cfg)
            if reason:
                cash += pnl
                book.remove(o)
                risk.remove(o.position)
                trades.append({"opened": o.opened, "closed": day, "structure": o.idea.structure.name,
                               "qty": qty, "pnl": pnl, "reason": reason})

        if n % refit_every == 0:
            model, regime = fit_models(f.iloc[:i + 1], cfg)     # past data only
        if n % entry_every == 0 and i < len(f) - 1:
            s = analyze(f.iloc[:i + 1], model, regime, risk, cfg)
            if s.decision and s.decision.approved:
                # Filled at the signal close plus costs. TODO: use next-day real quotes.
                book.append(_Open(s.idea, risk.add(s.idea, s.decision.qty), day))
            elif s.decision:
                vetoes = [x.split("]")[0].split("[")[1] for x in s.notes if x.startswith("VETO")]
                rejected.update([f"veto:{v}" for v in vetoes]
                                if s.decision.reasons == ("vetoed by critic panel",)
                                else s.decision.reasons)
            else:
                rejected.update(s.notes[:1])
        curve[day] = cash + sum(value(o, day)[0] for o in book)

    for o in book:                                              # close what remains
        pnl, _ = value(o, f.index[-1])
        trades.append({"opened": o.opened, "closed": f.index[-1], "structure": o.idea.structure.name,
                       "qty": o.position.qty, "pnl": pnl, "reason": "end_of_test"})
    cols = ["opened", "closed", "structure", "qty", "pnl", "reason"]
    return BacktestResult(pd.Series(curve), pd.DataFrame(trades, columns=cols), rejected)
