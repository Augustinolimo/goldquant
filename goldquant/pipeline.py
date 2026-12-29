"""Orchestration: data -> features -> forecast -> ideas -> critics -> risk.

Research output only. There is deliberately no execution layer in this package.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from .analytics.features import build_features
from .config import Config
from .data.providers import MarketData, make_provider
from .intelligence.agents import critique
from .intelligence.forecast import EnsembleForecaster, Forecast
from .intelligence.regime import RegimeFilter
from .intelligence.scenarios import STRESS_MOVES, simulate_terminal, tilt
from .risk.manager import Decision, RiskManager
from .strategy.structures import TradeIdea, candidates, evaluate


@dataclass
class Signal:
    asof: pd.Timestamp
    spot: float
    iv: float
    iv_rank: float
    p_stress: float
    forecast: Forecast
    idea: TradeIdea | None = None
    decision: Decision | None = None
    notes: list[str] = field(default_factory=list)
    stress: dict[str, float] = field(default_factory=dict)


def analyze(history: pd.DataFrame, model: EnsembleForecaster, regime: RegimeFilter,
            risk: RiskManager, cfg: Config, data_age_days: int = 0,
            llm_critic=None) -> Signal:
    """Analyse the last row of `history`. Shared by live research and the backtest."""
    row = history.iloc[-1]
    fc = model.predict(history)
    rets = history.r1.to_numpy()
    p_stress = float(regime.filter(rets[-250:])[-1])
    sig = Signal(history.index[-1], float(row.close), float(row.atm_iv),
                 float(row.iv_rank), p_stress, fc)

    halts = risk.halt_reasons(data_age_days, float(row.shock_z))
    if halts:
        sig.notes += ["STAND ASIDE: " + h for h in halts]
        return sig

    # Planned holding period drives the scenarios and EV.
    hold = max(int((cfg.instrument.dte - cfg.signal.exit_dte) * 5 / 7), 1)
    hold = min(hold, 3 * cfg.signal.horizon)
    scen = simulate_terminal(row.close, rets[-500:], fc.vol, hold)
    # The direction model only forecasts `horizon` days, so do not extrapolate its edge.
    p_hold = 0.5 + (fc.p_up - 0.5) * min(cfg.signal.horizon / hold, 1) ** 0.5
    weights = tilt(scen, p_hold, row.close)

    ideas = [evaluate(s, row.close, row.atm_iv, scen, weights, hold, cfg)
             for s in candidates(row.close, row.atm_iv, fc.p_up, row.iv_rank, fc.vol, cfg)]
    if not ideas:
        sig.notes.append("STAND ASIDE: no structure fits this view and volatility regime")
        return sig

    for idea in sorted(ideas, key=lambda i: i.turnover_score, reverse=True):
        reviews = critique(idea, fc, row, p_stress, cfg, llm_critic)
        sig.notes += [f"{'VETO' if r.veto else 'ok'} [{r.agent}] {r.note}" for r in reviews]
        sig.idea = idea
        if any(r.veto for r in reviews):
            sig.decision = Decision(False, 0, ("vetoed by critic panel",))
            continue
        sig.decision = risk.approve(idea, fc.uncertainty, data_age_days, float(row.shock_z))
        if sig.decision.approved:
            break

    # Stress table: instantaneous move with IV up 30%.
    i, T = sig.idea, cfg.instrument.dte / 365
    for move in STRESS_MOVES:
        v = i.structure.value(row.close * (1 + move), T, row.atm_iv * 1.3, cfg.instrument.rate)
        sig.stress[f"{move:+.0%}"] = round((v - i.entry) * cfg.instrument.multiplier, 2)
    return sig


def fit_models(features: pd.DataFrame, cfg: Config):
    model = EnsembleForecaster(cfg.signal.horizon, cfg.signal.use_transformer).fit(features)
    regime = RegimeFilter().fit(features.r1.to_numpy())
    return model, regime


def run_research(cfg: Config, data: MarketData | None = None, today: date | None = None,
                 risk: RiskManager | None = None) -> tuple[Signal, MarketData]:
    data = data or make_provider(cfg.data).load()
    feats = build_features(data)
    model, regime = fit_models(feats, cfg)
    risk = risk or RiskManager(cfg)
    # Synthetic data is dated artificially, so staleness only applies to real data.
    age = 0 if data.synthetic else ((today or date.today()) - feats.index[-1].date()).days
    return analyze(feats, model, regime, risk, cfg, age), data


def format_signal(s: Signal, cfg: Config, synthetic: bool) -> str:
    fc = s.forecast
    out = ["=" * 68, "RESEARCH SIGNAL - NOT FINANCIAL ADVICE - PAPER ONLY"]
    if synthetic:
        out.append("*** SYNTHETIC DATA: these numbers mean nothing about real gold ***")
    out += ["=" * 68,
            f"As of {s.asof.date()}  {cfg.instrument.symbol} {s.spot:.2f}",
            f"ATM IV {s.iv:.1%}  IV rank {s.iv_rank:.0%}  P(stressed) {s.p_stress:.0%}",
            f"Forecast vol {fc.vol:.1%} [{fc.vol_low:.1%}, {fc.vol_high:.1%}]  "
            f"P(up, {cfg.signal.horizon}d) {fc.p_up:.0%}  uncertainty {fc.uncertainty:.2f}"]
    if s.idea:
        i = s.idea
        legs = ", ".join(f"{'+' if l.qty > 0 else '-'}{l.kind}{l.strike:g}" for l in i.structure.legs)
        g = i.greeks
        out += [f"\nCandidate: {i.structure.name} ({legs}), {cfg.instrument.dte} DTE",
                f"  {'Debit' if i.entry > 0 else 'Credit'} {abs(i.entry):.2f}  "
                f"max loss ${i.max_loss:.0f}  model EV ${i.ev:+.0f} (per contract set)",
                "  Greeks: " + "  ".join(f"{k} {v:+.4f}" for k, v in g.items()),
                f"  Exits: take {cfg.signal.profit_take:.0%} of max profit, stop at "
                f"{cfg.signal.stop_loss:.0%} of max loss, close at {cfg.signal.exit_dte} DTE",
                f"  Stress P&L per set (IV +30%): {s.stress}"]
    if s.notes:
        out += ["\nNotes:"] + [f"  {n}" for n in s.notes]
    if s.decision and s.decision.approved:
        out.append(f"\nDECISION: PAPER CANDIDATE, size {s.decision.qty}")
    else:
        why = "; ".join(s.decision.reasons) if s.decision else "no trade"
        out.append(f"\nDECISION: STAND ASIDE ({why})")
    return "\n".join(out)
