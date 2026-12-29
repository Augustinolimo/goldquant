"""Alternative-data hook: a tiny keyword scorer.

TODO: swap in a finance NLP model. Timestamp headlines correctly to avoid lookahead.
"""
import pandas as pd

BULL = ("rate cut", "safe haven", "war", "central bank buying", "weaker dollar", "inflation surge")
BEAR = ("rate hike", "stronger dollar", "ceasefire", "etf outflow", "yields rise", "hawkish")


def score(text: str) -> float:
    t = text.lower()
    b, s = sum(k in t for k in BULL), sum(k in t for k in BEAR)
    return 0.0 if b + s == 0 else (b - s) / (b + s)


def daily_sentiment(news: pd.DataFrame | None, index: pd.DatetimeIndex) -> pd.Series:
    if news is None or news.empty:
        return pd.Series(0.0, index=index)
    s = news.assign(s=news.headline.map(score)).groupby(news.date.dt.normalize()).s.mean()
    # Lag one day: we cannot know whether a headline arrived before that day's close.
    return s.reindex(index).shift(1).fillna(0.0)
