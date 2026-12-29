"""Typed configuration. Risk ceilings are enforced in code, so YAML cannot loosen them."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

HARD_MAX_RISK_PER_TRADE = 0.01  # 1% of equity: absolute ceiling


@dataclass(frozen=True)
class DataConfig:
    provider: str = "synthetic"        # synthetic | csv
    csv_dir: str = "sample_data"
    days: int = 1500                   # synthetic history length
    seed: int = 7


@dataclass(frozen=True)
class InstrumentConfig:
    symbol: str = "GLD"
    multiplier: int = 100              # GLD options 100; GC 100 oz; MGC 10 oz
    strike_step: float = 1.0
    rate: float = 0.04
    dte: int = 30                      # calendar days to expiry at entry


@dataclass(frozen=True)
class CostConfig:
    commission_per_contract: float = 0.65
    half_spread_per_leg: float = 0.03  # premium units. TODO: calibrate from real quotes
    slippage_per_leg: float = 0.01


@dataclass(frozen=True)
class RiskConfig:
    equity: float = 25_000.0
    risk_per_trade: float = 0.005
    max_open_heat: float = 0.02        # sum of max losses of open trades
    max_positions: int = 3
    max_same_direction: int = 2        # crude correlation limit (all trades are gold)
    daily_loss_limit: float = 0.015
    weekly_loss_limit: float = 0.03
    max_drawdown_kill: float = 0.08    # latches until manual reset
    max_abs_vega_pct: float = 0.005    # $ per vol point, as a fraction of equity
    max_data_age_days: int = 4
    vol_shock_z: float = 3.0           # stand aside after an abnormal daily move
    max_uncertainty: float = 0.60


@dataclass(frozen=True)
class SignalConfig:
    horizon: int = 5                   # trading days
    min_edge: float = 0.05             # |p_up - 0.5| needed for a directional view
    iv_rank_high: float = 0.60
    iv_rank_low: float = 0.30
    profit_take: float = 0.50          # fraction of max profit
    stop_loss: float = 0.50            # fraction of max loss
    exit_dte: int = 7                  # avoid gamma/assignment risk near expiry
    min_ev_per_risk: float = 0.02      # expected value after costs / max loss
    use_transformer: bool = False      # needs torch


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    instrument: InstrumentConfig = field(default_factory=InstrumentConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)

    def validate(self) -> "Config":
        r = self.risk
        if not 0 < r.risk_per_trade <= HARD_MAX_RISK_PER_TRADE:
            raise ValueError(f"risk_per_trade must be in (0, {HARD_MAX_RISK_PER_TRADE}]")
        if not 0 < r.max_open_heat <= 0.05:
            raise ValueError("max_open_heat must be in (0, 0.05]")
        if not 0 < r.daily_loss_limit <= 0.03 or not 0 < r.max_drawdown_kill <= 0.20:
            raise ValueError("loss limits are outside the allowed range")
        if r.equity <= 0:
            raise ValueError("equity must be positive")
        if self.signal.exit_dte >= self.instrument.dte:
            raise ValueError("exit_dte must be smaller than dte")
        return self


def load_config(path: str | Path | None = None) -> Config:
    """Load YAML over the defaults. Unknown keys raise, so typos cannot pass silently."""
    raw = (yaml.safe_load(Path(path).read_text()) or {}) if path else {}
    sections = {f.name: f.default_factory for f in fields(Config)}  # type: ignore[misc]
    unknown = set(raw) - set(sections)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return Config(**{k: cls(**(raw.get(k) or {})) for k, cls in sections.items()}).validate()
