"""Risk manager: the final authority. Nothing reaches the journal without its approval.

Sizing uses the structure's full MAX LOSS (not the stop), because gold can gap.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from ..config import HARD_MAX_RISK_PER_TRADE, Config
from ..strategy.structures import TradeIdea


@dataclass
class Position:
    name: str
    qty: int
    max_loss: float   # total dollars
    direction: int
    vega: float       # total dollars per vol point


@dataclass(frozen=True)
class Decision:
    approved: bool
    qty: int
    reasons: tuple[str, ...]


class RiskManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.equity = self.peak = self.day_start = self.week_start = cfg.risk.equity
        self._day: date | None = None
        self.killed = False
        self.positions: list[Position] = []

    # ----- state -----
    def mark(self, day: date, equity: float) -> None:
        """Call once per day with marked-to-market equity, before approving anything."""
        if self._day is None or day != self._day:
            previous = self.equity
            if self._day is None or day.isocalendar()[:2] != self._day.isocalendar()[:2]:
                self.week_start = previous
            self.day_start, self._day = previous, day
        self.equity = equity
        self.peak = max(self.peak, equity)
        if 1 - equity / self.peak >= self.cfg.risk.max_drawdown_kill:
            self.killed = True                       # latched

    def reset_kill_switch(self, confirm: str) -> None:
        if confirm != "I HAVE REVIEWED THE LOSSES":
            raise ValueError("confirmation phrase required")
        self.killed, self.peak = False, self.equity

    def halt_reasons(self, data_age_days: int = 0, shock_z: float = 0.0) -> list[str]:
        r, out = self.cfg.risk, []
        if self.killed:
            out.append("kill switch latched (max drawdown)")
        if self.equity - self.day_start <= -r.daily_loss_limit * self.day_start:
            out.append("daily loss limit hit")
        if self.equity - self.week_start <= -r.weekly_loss_limit * self.week_start:
            out.append("weekly loss limit hit")
        if data_age_days > r.max_data_age_days:
            out.append(f"stale data ({data_age_days} days old)")
        if not math.isfinite(shock_z) or abs(shock_z) >= r.vol_shock_z:
            out.append("abnormal price shock")
        return out

    # ----- decision -----
    def approve(self, idea: TradeIdea, uncertainty: float, data_age_days: int = 0,
                shock_z: float = 0.0) -> Decision:
        r = self.cfg.risk
        reasons = self.halt_reasons(data_age_days, shock_z)
        d = idea.structure.direction
        if not math.isfinite(uncertainty) or uncertainty > r.max_uncertainty:
            reasons.append("uncertainty too high")
        if not (math.isfinite(idea.max_loss) and idea.max_loss > 0):
            reasons.append("max loss undefined")
        if len(self.positions) >= r.max_positions:
            reasons.append("position count limit")
        if sum(p.direction == d for p in self.positions) >= r.max_same_direction:
            reasons.append("too many correlated positions")
        if reasons:
            return Decision(False, 0, tuple(reasons))

        frac = min(r.risk_per_trade, HARD_MAX_RISK_PER_TRADE) * (1 - 0.6 * uncertainty)
        heat_left = r.max_open_heat * self.equity - sum(p.max_loss for p in self.positions)
        qty = int(max(min(frac * self.equity, heat_left), 0) // idea.max_loss)
        vega = sum(p.vega for p in self.positions)
        unit_vega = idea.greeks["vega"] * self.cfg.instrument.multiplier
        while qty > 0 and abs(vega + qty * unit_vega) > r.max_abs_vega_pct * self.equity:
            qty -= 1
        if qty < 1:
            return Decision(False, 0, ("one contract exceeds the risk budget: stand aside",))
        return Decision(True, qty, ("within limits",))

    def add(self, idea: TradeIdea, qty: int) -> Position:
        p = Position(idea.structure.name, qty, qty * idea.max_loss, idea.structure.direction,
                     qty * idea.greeks["vega"] * self.cfg.instrument.multiplier)
        self.positions.append(p)
        return p

    def remove(self, p: Position) -> None:
        self.positions.remove(p)

    # ----- persistence (so restarting does not clear limits) -----
    def save(self, path: str | Path) -> None:
        state = {"equity": self.equity, "peak": self.peak, "day_start": self.day_start,
                 "week_start": self.week_start, "killed": self.killed,
                 "day": self._day.isoformat() if self._day else None,
                 "positions": [asdict(p) for p in self.positions]}
        Path(path).write_text(json.dumps(state, indent=2))

    def load(self, path: str | Path) -> "RiskManager":
        if Path(path).exists():
            s = json.loads(Path(path).read_text())
            for k in ("equity", "peak", "day_start", "week_start", "killed"):
                setattr(self, k, s[k])
            self._day = date.fromisoformat(s["day"]) if s["day"] else None
            self.positions = [Position(**p) for p in s["positions"]]
        return self
