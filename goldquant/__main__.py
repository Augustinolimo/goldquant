"""CLI: python -m goldquant {run|signal|backtest|export-sample} [--config FILE]"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .analytics.features import build_features
from . import broker
from .backtest.engine import run_backtest
from .config import load_config
from .data.providers import make_provider
from .intelligence.causal import granger_p
from .paper import PaperTrader, replay
from .pipeline import format_signal, run_research
from .risk.manager import RiskManager
from .skill import forecast_table, judge, report
from .strategies import evaluate_strategies, report as strategy_report, signals


def run_strategies(cfg, demo: bool) -> None:
    central = None
    if demo:
        print("*** FAKE DATA: tests the code only ***")
        d = make_provider(replace(cfg.data, provider="synthetic", days=3000)).load().frame
        rng = np.random.default_rng(1)
        d = d.assign(cot_oi=4e5, mm_net=1e5 + np.cumsum(rng.normal(0, 2e3, len(d))),
                     swap_net=-1e5 + np.cumsum(rng.normal(0, 2e3, len(d))))
    else:
        path = Path("real_data/long.csv")
        if not path.exists():
            raise SystemExit("run first: python -m scripts.fetch_long")
        d = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        cb = Path("real_data/central_banks.csv")
        if cb.exists():
            central = pd.read_csv(cb, parse_dates=["published"])
    print(strategy_report(evaluate_strategies(d, central), signals(d, central).iloc[-1]))


def main() -> None:
    ap = argparse.ArgumentParser(prog="goldquant", description="Research and paper signals only.")
    ap.add_argument("command", choices=["signal", "backtest", "export-sample", "close",
                                        "reset-kill", "run", "skill", "strategies",
                                        "broker-status", "broker-trade"])
    ap.add_argument("--record", action="store_true", help="signal: book an approved PAPER trade")
    ap.add_argument("--index", type=int, help="close: paper position number (0 = first)")
    ap.add_argument("--pnl", type=float, help="close: realised dollar P&L after costs")
    ap.add_argument("--confirm", default="", help="reset-kill: phrase; broker-trade: yes")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="output")
    ap.add_argument("--replay", type=int, help="run: step through the last N days (demo)")
    ap.add_argument("--demo", action="store_true", help="strategies: use fake data")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    state = out / "risk_state.json"

    if args.command in ("close", "reset-kill"):
        risk = RiskManager(cfg).load(state)
        risk.mark(date.today(), risk.equity)
        if args.command == "reset-kill":
            risk.reset_kill_switch(args.confirm)
        else:
            if args.index is None or args.pnl is None:
                ap.error("close needs --index and --pnl")
            risk.remove(risk.positions[args.index])
            risk.mark(date.today(), risk.equity + args.pnl)
        risk.save(state)
        print(f"equity {risk.equity:.2f}  open {len(risk.positions)}  killed {risk.killed}")
        return

    if args.command == "broker-status":
        print(broker.status())
        return
    if args.command == "broker-trade":
        path = Path("real_data/long.csv")
        if not path.exists():
            raise SystemExit("run first: python -m scripts.fetch_long")
        d = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        print(broker.trade(d, args.confirm == "yes", date.today(), out))
        return

    if args.command == "strategies":
        run_strategies(cfg, args.demo)
        return

    data = make_provider(cfg.data).load()

    if args.command == "skill":
        if data.synthetic:
            print("*** SYNTHETIC DATA: tests the code only ***")
        table = forecast_table(data, cfg)
        table.to_csv(out / "forecasts.csv")
        print(report(judge(table)))
        return

    if args.command == "run":
        if data.synthetic:
            print("*** SYNTHETIC DATA: simulated trades on made-up prices ***")
        if args.replay:
            trader = replay(cfg, data, out / "replay", args.replay)
        else:
            trader = PaperTrader(cfg, out)
            print("\n".join(trader.step(data, today=date.today())))
        print(trader.summary())
        return

    if args.command == "export-sample":
        data.frame.to_csv(out / "market.csv")
        print(f"wrote {out / 'market.csv'} (synthetic template)")
        return

    if args.command == "signal":
        risk = RiskManager(cfg).load(state)
        risk.mark(date.today(), risk.equity)
        sig, _ = run_research(cfg, data, risk=risk)
        text = format_signal(sig, cfg, data.synthetic)
        print(text)
        if args.record and sig.decision and sig.decision.approved:
            risk.add(sig.idea, sig.decision.qty)
            print(f"Recorded paper position #{len(risk.positions) - 1}")
        risk.save(state)
        f = build_features(data)
        print("Predictive check (Granger p-values, not proof of causality): " + ", ".join(
            f"{c} {granger_p(f.r1, f[c]):.2f}" for c in ("dxy_r5", "ry_d5")))
        with (out / "journal.jsonl").open("a") as fh:
            fh.write(json.dumps({"run": datetime.now(timezone.utc).isoformat(),
                                 "synthetic": data.synthetic, "report": text}) + "\n")
        return

    res = run_backtest(data, cfg)
    res.equity.to_csv(out / "equity.csv", header=["equity"])
    res.trades.to_csv(out / "trades.csv", index=False)
    if data.synthetic:
        print("*** SYNTHETIC DATA: this tests the code, not a trading edge ***")
    for k, v in res.metrics().items():
        print(f"{k:15s} {v:,.4f}" if isinstance(v, float) else f"{k:15s} {v}")
    print("Why no trade:", dict(res.rejections.most_common()))


if __name__ == "__main__":
    main()
