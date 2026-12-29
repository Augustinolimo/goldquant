"""Automatic PAPER trader: each new daily bar it closes and opens simulated trades.

No broker, no orders, no real money. Running it twice on the same bar does nothing.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd

from .analytics.features import build_features
from .config import Config
from .data.providers import MarketData
from .pipeline import analyze, fit_models
from .positions import exit_reason, liquidation_pnl
from .risk.manager import Position, RiskManager
from .strategy.structures import Leg, Structure, TradeIdea

ENTRY_EVERY = 5  # bars between entry checks (same as the backtest)


class PaperTrader:
    def __init__(self, cfg: Config, out_dir: str | Path):
        self.cfg = cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "paper_state.json"
        self.risk = RiskManager(cfg)
        self.trades: list[dict] = []
        self.cash, self.last_bar, self.bars_since_check = cfg.risk.equity, None, ENTRY_EVERY
        if self.path.exists():
            s = json.loads(self.path.read_text())
            self.cash, self.last_bar = s["cash"], s["last_bar"]
            self.bars_since_check, self.trades = s["bars_since_check"], s["trades"]
            r = s["risk"]
            for k in ("equity", "peak", "day_start", "week_start", "killed"):
                setattr(self.risk, k, r[k])
            self.risk._day = date.fromisoformat(r["day"]) if r["day"] else None
            self.risk.positions = [Position(**t["position"]) for t in self.trades]

    def _save(self) -> None:
        r = self.risk
        state = {"cash": self.cash, "last_bar": self.last_bar,
                 "bars_since_check": self.bars_since_check, "trades": self.trades,
                 "risk": {"equity": r.equity, "peak": r.peak, "day_start": r.day_start,
                          "week_start": r.week_start, "killed": r.killed,
                          "day": r._day.isoformat() if r._day else None}}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, self.path)  # atomic: a crash cannot leave half a file

    @staticmethod
    def _idea(t: dict) -> TradeIdea:
        s = Structure(t["name"], tuple(Leg(**l) for l in t["legs"]), t["position"]["direction"])
        return TradeIdea(s, t["entry"], t["max_loss"], t["max_profit"], 0.0, {}, 0.0)

    def _log(self, row: dict) -> None:
        path = self.out / "paper_trades.csv"
        new = not path.exists()
        with path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def step(self, data: MarketData, today: date | None = None,
             features: pd.DataFrame | None = None) -> list[str]:
        f = features if features is not None else build_features(data)
        day, row = f.index[-1], f.iloc[-1]
        bar = day.date().isoformat()
        if self.last_bar and bar <= self.last_bar:
            return [f"{bar}: no new data, nothing done"]
        age = 0 if data.synthetic or today is None else (today - day.date()).days
        if age > self.cfg.risk.max_data_age_days:
            return [f"STALE DATA ({age} days old): nothing done. Update market.csv."]

        def value(t: dict) -> tuple[float, int]:
            held = (day.date() - date.fromisoformat(t["opened"])).days
            return liquidation_pnl(self._idea(t), t["position"]["qty"], held,
                                   row.close, row.atm_iv, self.cfg)

        events: list[str] = []
        marks = [value(t) for t in self.trades]
        self.risk.mark(day.date(), self.cash + sum(p for p, _ in marks))
        for t, (pnl, dte) in list(zip(self.trades, marks)):
            qty = t["position"]["qty"]
            why = exit_reason(self._idea(t), qty, pnl, dte, self.risk.killed, self.cfg)
            if why:
                self.cash += pnl
                self.risk.remove(Position(**t["position"]))
                self.trades.remove(t)
                self._log({"opened": t["opened"], "closed": bar, "structure": t["name"],
                           "qty": qty, "pnl": round(pnl, 2), "reason": why})
                events.append(f"{bar}: CLOSE {t['name']} x{qty}  P&L ${pnl:+.2f} ({why})")

        self.bars_since_check += 1
        if self.bars_since_check >= ENTRY_EVERY:
            self.bars_since_check = 0
            model, regime = fit_models(f, self.cfg)
            sig = analyze(f, model, regime, self.risk, self.cfg, age)
            if sig.decision and sig.decision.approved:
                i, qty = sig.idea, sig.decision.qty
                pos = self.risk.add(i, qty)
                self.trades.append({"opened": bar, "name": i.structure.name,
                                    "legs": [asdict(l) for l in i.structure.legs],
                                    "entry": i.entry, "max_loss": i.max_loss,
                                    "max_profit": i.max_profit, "position": asdict(pos)})
                events.append(f"{bar}: OPEN  {i.structure.name} x{qty}  "
                              f"max loss ${pos.max_loss:.0f}")

        self.risk.equity = self.cash + sum(value(t)[0] for t in self.trades)
        self.last_bar = bar
        self._save()
        return events or [f"{bar}: no trade"]

    def summary(self) -> str:
        return (f"Paper equity ${self.risk.equity:,.2f}  open positions {len(self.trades)}  "
                f"kill switch {'ON' if self.risk.killed else 'off'}")


def replay(cfg: Config, data: MarketData, out_dir: str | Path, bars: int) -> PaperTrader:
    """Step through the last `bars` days from a fresh account, to watch it work."""
    out = Path(out_dir)
    for name in ("paper_state.json", "paper_trades.csv"):
        (out / name).unlink(missing_ok=True)
    trader = PaperTrader(cfg, out)
    f = build_features(data)
    bars = min(bars, len(f) - 500)
    if bars < 1:
        raise ValueError("not enough history to replay")
    for end in range(len(f) - bars + 1, len(f) + 1):
        for e in trader.step(data, features=f.iloc[:end]):
            if "OPEN" in e or "CLOSE" in e:
                print(e)
    return trader
