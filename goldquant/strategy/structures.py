"""Defined-risk structures only: every short option is covered by a long wing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analytics.greeks import black_scholes, strike_iv
from ..config import Config


@dataclass(frozen=True)
class Leg:
    kind: str   # "C" or "P"
    strike: float
    qty: int    # +1 long, -1 short


@dataclass(frozen=True)
class Structure:
    name: str
    legs: tuple[Leg, ...]
    direction: int  # +1 bullish, -1 bearish, 0 neutral

    def value(self, S: float, T: float, atm_iv: float, r: float) -> float:
        """Mid value per unit (negative for credit structures)."""
        return sum(l.qty * black_scholes(S, l.strike, T, strike_iv(atm_iv, S, l.strike, T),
                                         r, l.kind).price for l in self.legs)

    def payoff(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, float)
        return sum(l.qty * np.maximum((S - l.strike) if l.kind == "C" else (l.strike - S), 0)
                   for l in self.legs)

    def greeks(self, S: float, T: float, atm_iv: float, r: float) -> dict[str, float]:
        out = dict.fromkeys(("delta", "gamma", "vega", "theta", "rho"), 0.0)
        for l in self.legs:
            g = black_scholes(S, l.strike, T, strike_iv(atm_iv, S, l.strike, T), r, l.kind)
            for k in out:
                out[k] += l.qty * getattr(g, k)
        return out

    def validate_defined_risk(self) -> None:
        """Every short option must be covered by a long option of the same type."""
        for kind in ("C", "P"):
            if sum(l.qty for l in self.legs if l.kind == kind) < 0:
                raise ValueError(f"naked short {kind} is not allowed")


@dataclass(frozen=True)
class TradeIdea:
    structure: Structure
    entry: float            # per unit, incl. spread and slippage (+debit / -credit)
    max_loss: float         # dollars per contract set, incl. round-trip fees
    max_profit: float       # dollars per contract set
    ev: float               # model expected value in dollars, after costs
    greeks: dict[str, float]
    turnover_score: float   # expected return on risk per day of capital tied up
    rationale: str = ""


def leg_cost(cfg: Config, s: Structure) -> float:
    """One-way execution cost per unit (premium terms)."""
    return len(s.legs) * (cfg.costs.half_spread_per_leg + cfg.costs.slippage_per_leg)


def fees(cfg: Config, s: Structure) -> float:
    return len(s.legs) * cfg.costs.commission_per_contract


def candidates(S: float, iv: float, p_up: float, iv_rank: float, forecast_vol: float,
               cfg: Config) -> list[Structure]:
    """Map (direction view, volatility regime) to structures. Empty list = stand aside."""
    step, T = cfg.instrument.strike_step, cfg.instrument.dte / 365
    k = lambda x: float(round(x / step) * step)
    em = S * iv * np.sqrt(T)                       # one-sigma expected move
    wide = max(k(0.25 * em), step)
    edge, sig = p_up - 0.5, cfg.signal
    rich, cheap = iv > forecast_vol * 1.05, iv < forecast_vol * 1.0
    out: list[Structure] = []
    if abs(edge) >= sig.min_edge:
        d = 1 if edge > 0 else -1
        near, far = ("C", "P") if d > 0 else ("P", "C")
        if iv_rank >= sig.iv_rank_high and rich:    # sell premium, direction-aligned
            short = k(S - d * 0.5 * em)
            out.append(Structure(f"{'bull_put' if d > 0 else 'bear_call'}_credit",
                                 (Leg(far, short, -1), Leg(far, short - d * wide, 1)), d))
        else:                                       # buy a debit spread
            atm = k(S)
            out.append(Structure(f"{'bull_call' if d > 0 else 'bear_put'}_debit",
                                 (Leg(near, atm, 1), Leg(near, atm + d * wide, -1)), d))
    elif iv_rank >= sig.iv_rank_high and rich:
        sp, sc = k(S - em), k(S + em)
        out.append(Structure("iron_condor", (Leg("P", sp - wide, 1), Leg("P", sp, -1),
                                             Leg("C", sc, -1), Leg("C", sc + wide, 1)), 0))
    elif iv_rank <= sig.iv_rank_low and cheap:
        atm = k(S)
        out.append(Structure("long_strangle", (Leg("P", atm - wide, 1),
                                               Leg("C", atm + wide, 1)), 0))
    for s in out:
        s.validate_defined_risk()
    return out


def evaluate(s: Structure, S: float, iv: float, scen: np.ndarray, weights: np.ndarray,
             hold_days: int, cfg: Config) -> TradeIdea:
    """Price entry with costs and estimate EV at the planned holding date.

    `scen` are terminal prices after `hold_days` trading days. IV is held flat.
    """
    r, mult = cfg.instrument.rate, cfg.instrument.multiplier
    T0 = cfg.instrument.dte / 365
    T1 = max(T0 - hold_days * 7 / 5 / 365, 0)
    entry = s.value(S, T0, iv, r) + leg_cost(cfg, s)
    grid = np.linspace(scen.min(), scen.max(), 121)
    values = np.interp(scen, grid, [s.value(x, T1, iv, r) for x in grid])
    round_fees = 2 * fees(cfg, s)
    ev = float(np.dot(weights, values - leg_cost(cfg, s) - entry)) * mult - round_fees
    pay = s.payoff(np.linspace(0.01, S * 3, 30_000))
    max_loss = float((entry - pay.min()) * mult) + round_fees + leg_cost(cfg, s) * mult
    max_profit = float((pay.max() - entry) * mult) - round_fees
    if s.name == "long_strangle":
        max_profit = max_loss * 2                     # nominal target; upside is open
    score = ev / max(max_loss, 1e-9) / max(hold_days, 1)
    return TradeIdea(s, entry, max_loss, max_profit, ev, s.greeks(S, T0, iv, r), score)
