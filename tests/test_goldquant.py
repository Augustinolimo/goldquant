from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from goldquant.analytics.features import build_features
from goldquant.analytics.greeks import black_scholes as bs, implied_vol
from goldquant.backtest.engine import run_backtest
from goldquant.config import Config, load_config
from goldquant.data.providers import CSVProvider, MarketData, make_provider
from goldquant.intelligence.forecast import make_labels
from goldquant.intelligence.regime import RegimeFilter
from goldquant.pipeline import run_research
from goldquant.risk.manager import RiskManager
from goldquant.strategy.structures import Leg, Structure, TradeIdea

CFG = Config()


@pytest.fixture(scope="module")
def data():
    return make_provider(replace(CFG.data, days=900)).load()


@pytest.mark.parametrize("kind", ["C", "P"])
def test_greeks_match_finite_differences(kind):
    S, K, T, v, r = 400, 410, 0.25, 0.2, 0.04
    g, p = bs(S, K, T, v, r, kind), lambda **k: bs(**{**dict(S=S, K=K, T=T, iv=v, r=r, kind=kind), **k}).price
    assert g.delta == pytest.approx((p(S=S + .01) - p(S=S - .01)) / .02, rel=1e-4)
    assert g.gamma == pytest.approx((p(S=S + .1) - 2 * g.price + p(S=S - .1)) / .01, rel=1e-3)
    assert g.vega == pytest.approx((p(iv=v + 1e-4) - p(iv=v - 1e-4)) / 2e-4 / 100, rel=1e-4)
    assert g.theta == pytest.approx(-(p(T=T + 1e-5) - p(T=T - 1e-5)) / 2e-5 / 365, rel=1e-3)
    assert g.rho == pytest.approx((p(r=r + 1e-5) - p(r=r - 1e-5)) / 2e-5 / 100, rel=1e-4)


def test_parity_and_iv_roundtrip():
    S, K, T, r = 400, 390, 0.2, 0.04
    c, p = bs(S, K, T, .18, r, "C").price, bs(S, K, T, .18, r, "P").price
    assert c - p == pytest.approx(S - K * np.exp(-r * T))
    assert implied_vol(c, S, K, T, r, "C") == pytest.approx(.18, abs=1e-6)
    assert np.isnan(implied_vol(1000, S, K, T, r, "C"))


def test_naked_short_rejected():
    with pytest.raises(ValueError):
        Structure("naked", (Leg("C", 400, -1),), -1).validate_defined_risk()
    with pytest.raises(ValueError):
        Structure("ratio", (Leg("P", 390, -2), Leg("P", 380, 1)), 1).validate_defined_risk()


def test_config_cannot_exceed_hard_ceiling(tmp_path):
    for text in ("risk: {risk_per_trade: 0.05}", "risk: {risk_per_trad: 0.001}"):
        (tmp_path / "c.yaml").write_text(text)
        with pytest.raises((ValueError, TypeError)):
            load_config(tmp_path / "c.yaml")


def idea(max_loss=50.0, direction=1, vega=0.01):
    s = Structure("x", (Leg("C", 400, 1), Leg("C", 402, -1)), direction)
    return TradeIdea(s, 1.0, max_loss, 80, 5, {"vega": vega}, 0.1)


def test_sizing_heat_and_limits():
    rm = RiskManager(CFG)
    d = rm.approve(idea(), uncertainty=0.0)
    assert d.approved and d.qty * 50 <= 0.005 * rm.equity
    assert rm.approve(idea(), uncertainty=0.5).qty < d.qty
    assert not rm.approve(idea(max_loss=500), 0.0).approved       # too big: stand aside
    assert not rm.approve(idea(), 0.9).approved
    assert not rm.approve(idea(), float("nan")).approved
    assert not rm.approve(idea(), 0.0, data_age_days=30).approved
    assert not rm.approve(idea(), 0.0, shock_z=-5).approved
    rm.add(idea(), 1), rm.add(idea(), 1)
    assert not rm.approve(idea(), 0.0).approved                   # correlated limit


def test_daily_limit_and_latched_kill_switch(tmp_path):
    rm = RiskManager(CFG)
    rm.mark(date(2026, 1, 5), 25_000)
    rm.mark(date(2026, 1, 6), 24_500)
    assert "daily loss limit hit" in rm.halt_reasons()
    rm.mark(date(2026, 1, 12), 22_000)
    rm.mark(date(2026, 2, 2), 25_000)
    rm.save(tmp_path / "s.json")
    again = RiskManager(CFG).load(tmp_path / "s.json")
    assert again.killed and not again.approve(idea(), 0.0).approved
    with pytest.raises(ValueError):
        again.reset_kill_switch("yes")


def test_no_lookahead(data):
    full = build_features(data)
    cut = MarketData(data.frame.iloc[:700], synthetic=True)
    part = build_features(cut)
    pd.testing.assert_frame_equal(part, full.loc[part.index])
    r = full.r1.to_numpy()
    rf = RegimeFilter().fit(r[:400])
    assert np.allclose(rf.filter(r[:400]), rf.filter(r)[:400])
    assert make_labels(part, 5).tail(5).isna().all().all()


def test_backtest_prefix_is_unchanged_by_future_data(data):
    cfg = replace(CFG, signal=replace(CFG.signal, min_ev_per_risk=-1.0))  # force activity
    cfg = replace(cfg, risk=replace(cfg.risk, equity=100_000))
    a = run_backtest(MarketData(data.frame.iloc[:850], synthetic=True), cfg, train_min=400)
    b = run_backtest(data, cfg, train_min=400)
    assert len(b.trades) > 0
    pd.testing.assert_series_equal(a.equity, b.equity.loc[a.equity.index])
    assert b.trades.pnl.min() > -0.01 * 100_000 * 1.05            # loss stays bounded
    assert set(b.metrics()) >= {"sharpe", "profit_factor"}


def test_csv_roundtrip_and_stale_data_stands_aside(data, tmp_path):
    data.frame.to_csv(tmp_path / "market.csv")
    loaded = CSVProvider(replace(CFG.data, csv_dir=str(tmp_path))).load()
    sig, _ = run_research(CFG, loaded, today=date(2030, 1, 1))
    assert sig.idea is None and any("stale" in n for n in sig.notes)


def test_bad_data_rejected(data, tmp_path):
    bad = data.frame.copy()
    bad["atm_iv"] = 18.0
    bad.to_csv(tmp_path / "market.csv")
    with pytest.raises(ValueError):
        CSVProvider(replace(CFG.data, csv_dir=str(tmp_path))).load()


def test_llm_critic_can_only_veto(data):
    sig, _ = run_research(CFG, data)
    from goldquant.intelligence.agents import critique
    if sig.idea:
        row = build_features(data).iloc[-1]
        def boom(_):
            raise RuntimeError("offline")
        assert critique(sig.idea, sig.forecast, row, 0.1, CFG, boom)[-1].veto


def test_transformer_member(data):
    pytest.importorskip("torch")
    cfg = replace(CFG, signal=replace(CFG.signal, use_transformer=True))
    sig, _ = run_research(cfg, data)
    assert 0 < sig.forecast.vol < 3


def test_paper_trader_opens_closes_persists_and_is_idempotent(data, tmp_path):
    from goldquant.paper import PaperTrader, replay
    cfg = load_config("config/demo.yaml")
    t = replay(cfg, data, tmp_path, 120)
    log = pd.read_csv(tmp_path / "paper_trades.csv")
    assert len(log) > 0
    again = PaperTrader(cfg, tmp_path)
    assert again.risk.equity == pytest.approx(t.risk.equity)
    assert again.step(data)[0].endswith("nothing done")
    open_value = again.risk.equity - again.cash
    assert again.cash == pytest.approx(100_000 + log.pnl.sum(), abs=1)
    assert abs(open_value) <= sum(p.max_loss for p in again.risk.positions) + 1e-6


def test_paper_trader_refuses_stale_data(data, tmp_path):
    from goldquant.paper import PaperTrader
    real = MarketData(data.frame, synthetic=False)
    assert "STALE" in PaperTrader(CFG, tmp_path).step(real, today=date(2030, 1, 1))[0]


def test_fetch_builder_produces_valid_frame(data):
    from goldquant.data.providers import validate_frame
    from scripts.fetch_data import build
    d = data.frame
    close = lambda s: pd.DataFrame({"close": s})
    df = build(d[["open", "high", "low", "close", "volume"]], close(d.atm_iv * 100),
               close(d.dxy), close(d.vix), d.real_yield, date(2026, 12, 29))
    assert len(validate_frame(df)) == len(d)


def test_skill_check_uses_only_past_data(data):
    from goldquant.skill import forecast_table, judge, report
    short = forecast_table(MarketData(data.frame.iloc[:850], synthetic=True), CFG, train_min=400)
    full = forecast_table(data, CFG, train_min=400)
    cols = ["p_up", "base_rate", "model_vol", "iv_vol"]
    pd.testing.assert_frame_equal(short[cols], full.loc[short.index, cols])
    assert "DIRECTION" in report(judge(full))


def test_strategies_no_lookahead_and_cot_lag():
    from goldquant.strategies import evaluate_strategies, report, signals
    from scripts.fetch_long import combine, parse_cot
    d = make_provider(replace(CFG.data, days=2000)).load().frame
    weeks = d.index[d.index.dayofweek == 1]
    rng = np.random.default_rng(0)
    raw = pd.DataFrame({"report_date_as_yyyy_mm_dd": weeks.strftime("%Y-%m-%dT00:00:00.000"),
                        "open_interest_all": 4e5})
    for c in ("m_money_positions_long_all", "m_money_positions_short_all",
              "swap_positions_long_all", "swap__positions_short_all"):
        raw[c] = rng.uniform(1e4, 1e5, len(weeks))
    cot = parse_cot(raw)
    assert cot.index[0] == weeks[0] + pd.Timedelta(days=6)        # not before publication
    x = combine(d.close, d.dxy, d.real_yield, cot, date(2027, 1, 1))
    pd.testing.assert_frame_equal(signals(x.iloc[:1500]), signals(x).loc[:x.index[1499]])
    res = evaluate_strategies(x)
    assert {"buy_hold", "trend", "bank_dealers", "ensemble"} <= set(res.index)
    assert res.alpha_t["buy_hold"] == 0 and "PASSED" in report(res, signals(x).iloc[-1])


def test_broker_is_paper_only_previews_and_caps_size(data, tmp_path):
    from goldquant import broker
    assert broker.PAPER_URL == "https://paper-api.alpaca.markets"
    d = data.frame.copy()
    d["close"] = np.linspace(100, 200, len(d))            # steady uptrend: rule is on
    day, sent = d.index[-1].date(), []

    def fake(held=None, open_orders=()):
        def api(method, path, body=None):
            if method == "POST":
                sent.append(body)
                return {"status": "accepted"}
            if "account" in path:
                return {"status": "ACTIVE", "equity": "100000", "cash": "100000"}
            if "orders" in path:
                return list(open_orders)
            return {"qty": str(held), "market_value": "0"} if held else None
        return api

    assert "PREVIEW: BUY 50" in broker.trade(d, False, day, tmp_path, fake()) and not sent
    assert "SENT" in broker.trade(d, True, day, tmp_path, fake())
    assert sent[0]["side"] == "buy" and int(sent[0]["qty"]) * 200 <= 10_000
    assert "waiting" in broker.trade(d, True, day, tmp_path, fake(open_orders=[{}]))
    assert "STALE" in broker.trade(d, True, date(2030, 1, 1), tmp_path, fake())
    d["close"] = np.linspace(200, 100, len(d))            # downtrend: sell only what is held
    broker.trade(d, True, day, tmp_path, fake(held=30))
    assert sent[-1]["side"] == "sell" and sent[-1]["qty"] == "30" and len(sent) == 2
