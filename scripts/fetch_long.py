"""Long daily history for `strategies`: GLD, dollar index, real yield, CFTC positioning.

CFTC Disaggregated COT, COMEX gold (code 088691). "Swap dealers" are mostly bank dealing
desks but not only banks; "managed money" is mainly funds. Positions are measured on Tuesday
and normally published Friday, so they are used from the following Monday. Publication delays
(for example government shutdowns) are NOT modelled.
"""
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from scripts.fetch_data import fred_real_yield

COT_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.csv"
FIELDS = {"cot_oi": "openinterestall", "mm_long": "mmoneypositionslongall",
          "mm_short": "mmoneypositionsshortall", "swap_long": "swappositionslongall",
          "swap_short": "swappositionsshortall", "report": "reportdateasyyyymmdd"}


def parse_cot(raw: pd.DataFrame) -> pd.DataFrame:
    """Weekly positions indexed by the first date they could have been used."""
    norm = {c.replace("_", "").lower(): c for c in raw.columns}  # names vary in underscores
    missing = [v for v in FIELDS.values() if v not in norm]
    if missing:
        raise ValueError(f"CFTC columns changed, missing {missing}; got {list(raw.columns)}")
    x = {k: raw[norm[v]] for k, v in FIELDS.items()}
    idx = pd.to_datetime(x.pop("report")).dt.normalize() + pd.Timedelta(days=6)
    df = pd.DataFrame({k: pd.to_numeric(v).to_numpy() for k, v in x.items()}, index=idx)
    return pd.DataFrame({"cot_oi": df.cot_oi, "mm_net": df.mm_long - df.mm_short,
                         "swap_net": df.swap_long - df.swap_short}).sort_index()


def combine(price: pd.Series, dxy: pd.Series, ry: pd.Series, cot: pd.DataFrame,
            today: date) -> pd.DataFrame:
    idx = price.index[price.index < pd.Timestamp(today)]
    asof = lambda s, n: s.reindex(idx.union(s.index)).ffill(limit=n).reindex(idx)
    df = pd.DataFrame({"close": price.loc[idx], "dxy": asof(dxy, 3), "real_yield": asof(ry, 3)})
    for c in cot:
        df[c] = asof(cot[c], 15)
    return df.dropna(subset=["close", "dxy", "real_yield"])


def main() -> None:
    import yfinance as yf

    def close(ticker: str) -> pd.Series:
        h = yf.Ticker(ticker).history(period="max", auto_adjust=False)
        if h.empty:
            raise RuntimeError(f"no data for {ticker}")
        return pd.Series(h.Close.to_numpy(), index=pd.DatetimeIndex(h.index.date, name="date"))

    query = urlencode({"cftc_contract_market_code": "088691", "$limit": 5000})
    cot = parse_cot(pd.read_csv(f"{COT_URL}?{query}"))
    df = combine(close("GLD"), close("DX-Y.NYB"), fred_real_yield(), cot, date.today())
    Path("real_data").mkdir(exist_ok=True)
    df.to_csv("real_data/long.csv", index_label="date")
    print(f"saved {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}; "
          f"{len(cot)} positioning reports")


if __name__ == "__main__":
    main()
