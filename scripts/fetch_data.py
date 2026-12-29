"""Download daily data into real_data/market.csv (free sources, research quality only).

GLD, ^GVZ (gold ETF implied volatility), DXY and VIX from Yahoo via yfinance;
10-year real yield (DFII10) from FRED. Needs: pip install yfinance
Notes: iv_far = atm_iv and open_interest = 1 (not available free), so those features are
inactive. Macro series are carried forward at most 3 days. Today's unfinished bar is dropped.
"""
from datetime import date
from pathlib import Path

import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFII10"


def yahoo(ticker: str) -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker(ticker).history(period="8y", auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    df.index = pd.DatetimeIndex(df.index.date, name="date")
    return df[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)


def fred_real_yield() -> pd.Series:
    df = pd.read_csv(FRED, na_values=".")
    return pd.Series(df.iloc[:, 1].to_numpy(), index=pd.to_datetime(df.iloc[:, 0])).dropna()


def build(gld, gvz, dxy, vix, real_yield, today: date) -> pd.DataFrame:
    df = gld.copy()
    macro = {"atm_iv": gvz.close / 100, "dxy": dxy.close, "vix": vix.close,
             "real_yield": real_yield}
    for name, s in macro.items():
        df[name] = s.reindex(df.index.union(s.index)).ffill(limit=3).reindex(df.index)
    df = df[df.index < pd.Timestamp(today)].dropna()
    df["iv_far"], df["open_interest"] = df.atm_iv, 1.0
    # Yahoo bars are occasionally off by a rounding error.
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df[df.volume > 0]


def main() -> None:
    from goldquant.data.providers import validate_frame
    df = build(yahoo("GLD"), yahoo("^GVZ"), yahoo("DX-Y.NYB"), yahoo("^VIX"),
               fred_real_yield(), date.today())
    validate_frame(df)
    out = Path("real_data")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "market.csv", index_label="date")
    print(f"saved {len(df)} days up to {df.index[-1].date()}")


if __name__ == "__main__":
    main()
