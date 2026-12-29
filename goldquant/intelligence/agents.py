"""Deterministic critic panel: each agent can VETO, none can force a trade.

`llm_critic` is an optional hook (str -> str). An LLM reply starting with "VETO" blocks
the idea; no reply can approve or enlarge a trade. Errors fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..config import Config
from ..strategy.structures import TradeIdea
from .forecast import Forecast


@dataclass(frozen=True)
class Review:
    agent: str
    veto: bool
    note: str


def critique(idea: TradeIdea, fc: Forecast, row, p_stress: float, cfg: Config,
             llm_critic: Callable[[str], str] | None = None) -> list[Review]:
    credit = idea.entry < 0
    short_vol = idea.structure.name == "iron_condor"
    reviews = [
        Review("economist", idea.ev / idea.max_loss < cfg.signal.min_ev_per_risk,
               f"EV/risk {idea.ev / idea.max_loss:+.1%} after costs"),
        Review("skeptic", fc.uncertainty > cfg.risk.max_uncertainty,
               f"model uncertainty {fc.uncertainty:.2f}"),
        Review("regime", short_vol and p_stress > 0.5,
               f"P(stressed regime) {p_stress:.2f}"),
        Review("vol", credit and fc.vol_high > row.atm_iv * 1.5,
               f"forecast vol upper bound {fc.vol_high:.1%} vs IV {row.atm_iv:.1%}"),
    ]
    if llm_critic is not None:
        prompt = (f"Argue against this paper trade. Reply VETO or OK then one sentence. "
                  f"{idea.structure.name}, EV ${idea.ev:.0f}, max loss ${idea.max_loss:.0f}, "
                  f"P(up) {fc.p_up:.2f}, IV {row.atm_iv:.1%}.")
        try:
            reply = llm_critic(prompt)
            reviews.append(Review("llm", reply.strip().upper().startswith("VETO"), reply[:200]))
        except Exception as exc:  # fail closed
            reviews.append(Review("llm", True, f"critic failed: {exc}"))
    return reviews
