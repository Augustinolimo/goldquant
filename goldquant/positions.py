"""Valuation and exit rules shared by the backtest and the paper trader."""
from __future__ import annotations

from .config import Config
from .strategy.structures import TradeIdea, fees, leg_cost


def liquidation_pnl(idea: TradeIdea, qty: int, days_held: int, spot: float, iv: float,
                    cfg: Config) -> tuple[float, int]:
    """(P&L if closed now including all costs, days to expiry). Uses MODEL prices."""
    dte = cfg.instrument.dte - days_held
    value = idea.structure.value(spot, max(dte, 0) / 365, iv, cfg.instrument.rate)
    per = (value - leg_cost(cfg, idea.structure) - idea.entry) * cfg.instrument.multiplier
    return (per - 2 * fees(cfg, idea.structure)) * qty, dte


def exit_reason(idea: TradeIdea, qty: int, pnl: float, dte: int, killed: bool,
                cfg: Config) -> str | None:
    s = cfg.signal
    if killed:
        return "kill_switch"
    if pnl >= s.profit_take * idea.max_profit * qty:
        return "profit_take"
    if pnl <= -s.stop_loss * idea.max_loss * qty:
        return "stop_loss"
    if dte <= s.exit_dte:
        return "time_exit"
    return None
