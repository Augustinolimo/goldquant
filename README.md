# goldquant: gold options research and paper-signal framework

> **Risk warning.** This is a research and analysis tool. It is not financial advice and it
> does not guarantee profits. Trading options and futures involves substantial risk, including
> total loss of capital. "Defined risk" limits a structure's payoff loss; it does not remove
> early assignment, pin risk, gaps, bad fills or software bugs. The bundled data is
> **synthetic**, so no output from it says anything about real gold. No part of this package
> places real orders. `run` only simulates trades.

## Setup (Python 3.11+)

Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
python -m goldquant signal
```
Linux/macOS: activate with `source .venv/bin/activate`. Optional transformer:
`pip install torch`, then set `signal.use_transformer: true`.

## Automatic paper trading

```
python -m goldquant run --config config/demo.yaml --replay 120   # watch it trade FAKE data
pip install yfinance
python -m scripts.fetch_data                                     # download daily data
python -m goldquant run --config config/real.yaml                # one daily step
```
`run` closes paper trades (profit take, stop, time exit, kill switch) and opens new ones
(checked every 5 bars) within the risk limits. It processes only the newest bar, so run it
every trading day: missed days are not replayed and a stop can be seen late. On Windows
use `run_daily.ps1` (it can be added to Task Scheduler). State is in
`output/paper_state.json`, closed trades in `output/paper_trades.csv`. Fills and values are
modelled, not real quotes. `config/demo.yaml` disables the value check and tends to lose.

The downloader depends on the Yahoo and FRED services, which can change. It does not
provide term structure or open interest, so those features stay inactive.

## Are the forecasts any good?

```
python -m goldquant skill --config config/demo.yaml    # fake data, tests the code
python -m goldquant skill --config config/real.yaml    # downloaded data
```
Compares direction forecasts with the past share of up moves, and volatility forecasts with
bias-corrected implied volatility, walk-forward on non-overlapping windows. "BEATS baseline"
needs t >= 2. Re-running after many model changes will eventually pass by luck.

## Rule-based strategies and bank positioning

```
python -m goldquant strategies --demo    # fake data, tests the code
python -m scripts.fetch_long             # GLD, dollar, real yield, CFTC positioning
python -m goldquant strategies           # real data
```
Long GLD or cash: trend, volatility-targeted trend, macro, crowding filter, bank-dealer
positioning (experimental), and an ensemble, against buy-and-hold. Rules are fixed in advance.
Results are research only and are not connected to the options paper trader.
Optional: `real_data/central_banks.csv` with `published,tonnes` (monthly net purchases, dated
when published, e.g. from the World Gold Council) adds a central-bank rule.

## Alpaca paper account (demo money only)

Save `ALPACA_PAPER_KEY` and `ALPACA_PAPER_SECRET` as Codespaces secrets, never in files.

```
python -m goldquant broker-status                  # check the connection
python -m scripts.fetch_long
python -m goldquant broker-trade                   # preview only
python -m goldquant broker-trade --confirm yes     # send to the PAPER account
```
Follows `trend_voltarget` with GLD shares, long only, at most 10% of paper equity. The
address is fixed to Alpaca's paper server. This rule did **not** pass the significance test.

## Usage

```
python -m goldquant signal   --config config/example.yaml            # today's analysis
python -m goldquant signal   --config config/example.yaml --record   # book approved PAPER trade
python -m goldquant close    --index 0 --pnl -42.50                  # record a paper result
python -m goldquant backtest --config config/example.yaml            # walk-forward test
python -m goldquant export-sample                                    # CSV template
python -m goldquant reset-kill --confirm "I HAVE REVIEWED THE LOSSES"
```
Outputs go to `output/`: `journal.jsonl`, `risk_state.json`, `equity.csv`, `trades.csv`.
Equity and open positions persist in `risk_state.json`, which overrides `risk.equity`.
The CLI does not mark open paper positions to market; record results with `close`.
Use the same `--config` for all commands.

## Using real data

Set `data.provider: csv` and `data.csv_dir`. `market.csv` needs:

`date, open, high, low, close, volume, open_interest, atm_iv, iv_far, dxy, real_yield, vix`

- IV is a decimal (0.18). `atm_iv` is about 30 days, `iv_far` a later expiry.
- Prices must match `instrument.symbol` and `instrument.multiplier`.
- You need 252 rows to warm up IV rank plus 250 to train; the backtest needs over 800.
- Optional `news.csv`: `date, headline` (lagged one day).
- Data older than `max_data_age_days` causes a stand-aside.
- For continuous futures, back-adjust rolls before loading. Raw roll gaps look like shocks.

## Configuration

See `config/example.yaml`. Code-level ceilings: risk per trade 1%, open heat 5%,
daily loss 3%, drawdown kill 20%. Unknown keys raise errors.

A small account will often be told to stand aside. At $25,000 and 0.5% the budget is at
most $125 per trade, less when uncertain. Do not raise the limit just to get a trade.

## Layout

```
goldquant/
  config.py            typed settings with hard ceilings
  data/                providers (synthetic, CSV) and validation
  analytics/           Greeks, IV solver, skew, causal features
  intelligence/        ensemble forecaster, transformer, regime, scenarios,
                       critics, sentiment hook, Granger check
  strategy/            defined-risk structures and cost-aware EV
  risk/                sizing, limits, kill switch, persisted state
  backtest/            walk-forward engine
  pipeline.py          orchestration
  paper.py             automatic paper trader
  positions.py         shared exit rules
  __main__.py          CLI
  utils/               logging
config/  scripts/  tests/
```

## Design decisions

| Component | What it adds | Guard against misuse |
|---|---|---|
| HAR + quantile boosting (+ transformer) | Volatility forecast with a range | Simple baseline stays in the ensemble |
| Three boosted-tree classifiers | Direction probability | Shrunk toward 50%; edge not extrapolated past its horizon |
| Disagreement and interval width | Uncertainty score | Shrinks size; high values veto |
| Mixture + forward filter | Calm/stressed regime | No smoothing, so no lookahead |
| Block bootstrap scenarios | Fat tails and clustering | Zero drift before the model tilt |
| Critic panel (optional LLM hook) | Challenges each idea | Can only veto; errors veto |
| Turnover score | EV per dollar at risk per day | Ranks only; cannot override risk |
| Granger check | Tests whether macro series add predictability | Reported, not traded; not causality |

Whether any of these improves precision on **real** gold is untested. Compare each with a
simpler baseline out of sample before trusting it. The uncertainty score is a heuristic,
not a calibrated or Bayesian posterior.

## Backtest limitations

- Option prices are modelled from ATM IV and a fixed skew, not historical chains.
- Entries fill at the signal close plus assumed spread, slippage and commission.
- Stops use daily closes; real gaps can jump through them.
- EV is computed at the planned holding date and ignores early exits.
- Early assignment (GLD options are American) and expiry mechanics are not modelled.
- Tuning parameters on the same history you report will overfit.

## Before trusting it (TODO)

1. Real price, IV and option-chain data (`data/providers.py`).
2. Fit the volatility surface and calibrate costs from real quotes.
3. Calibration plots and baseline comparisons for both forecasts.
4. Several months of paper trading, comparing assumed and observed fills.
5. An economic-event calendar with stand-aside rules (FOMC, CPI, payrolls).
6. Any broker adapter should be a **separate** package with manual confirmation,
   read-only keys first, order limits, and secrets in environment variables.

In Kenya, check that any broker you use is properly licensed and that you may trade the
product there.

## MetaTrader 5 (Strategy Tester and demo)
`mt5/GoldTrendVolTarget.mq5` is the `trend_voltarget` rule as an Expert Advisor for a gold
(XAUUSD) chart. It refuses real accounts. Not yet compiled or tested in MetaTrader.
Results differ from the Python backtest (broker prices, spread, overnight swap, trade timing).

`mt5/GoldCBDR.mq5` is an intraday Central Bank Dealers Range sweep-and-return idea (M15, gold).
Demo or Strategy Tester only. Not compiled, tested or proven. No options Greeks or COT data.
