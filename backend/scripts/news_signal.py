"""Does news sentiment predict returns? FinBERT vs the lexicon, on stored Alpaca news.

    python scripts/news_signal.py [--horizons 1 5]

For each (ticker, trading day): the mean sentiment of articles published
after the previous close and before this day's close (16:00 New York), so a
signal only uses news a trader could have read before acting at the close.
Target: the return from this close to the close ``h`` days later.

Reported per scorer and horizon:
* pooled rank IC across all ticker-days with news, with a t-stat clustered by
  day (news on the same day is correlated across tickers, so treating every
  ticker-day as independent would overstate significance);
* the long-short spread: mean next return of positive-news minus negative-news days.

Tetlock (2007) and Loughran & McDonald (2011) find a short-lived effect of
news tone that mostly reverses or decays within days; that is what to expect.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sqlalchemy import text  # noqa: E402

from central_trading.db import get_engine, init_db  # noqa: E402
from central_trading.ingestion.service import IngestionService  # noqa: E402
from central_trading.ingestion.storage import bars_to_frame  # noqa: E402
from central_trading.sentiment.lexicon import score_text  # noqa: E402

NY = "America/New_York"


def load_news() -> pd.DataFrame:
    q = text("""select a.id, t.ticker, a.title, a.summary, a.published_at
                from news_articles a join article_tickers t on t.article_id = a.id""")
    with get_engine().connect() as c:
        df = pd.read_sql(q, c)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    # Assign each article to the trading day whose close it precedes.
    local = df["published_at"].dt.tz_convert(NY)
    day = local.dt.normalize()
    after_close = local.dt.hour * 60 + local.dt.minute >= 16 * 60
    df["day"] = (day + pd.to_timedelta(after_close.astype(int), unit="D")).dt.tz_localize(None)
    df["text"] = (df["title"] + ". " + df["summary"].fillna("")).str.slice(0, 1000)
    return df


def score(df: pd.DataFrame) -> pd.DataFrame:
    from central_trading.sentiment.scorers import finbert_sentiment

    df = df.copy()
    df["lexicon"] = [score_text(t).sentiment for t in df["text"]]
    uniq = df.drop_duplicates("id")
    fb = dict(zip(uniq["id"], finbert_sentiment(uniq["text"].tolist(), batch=64), strict=True))
    df["finbert"] = df["id"].map(fb)
    return df


def forward_returns(tickers: list[str], start: datetime, end: datetime, horizons: list[int]) -> pd.DataFrame:
    svc = IngestionService()
    rows = []
    for t in tickers:
        bars = bars_to_frame(svc.get_bars(t, start - timedelta(days=10), end))
        if bars.empty:
            continue
        close = bars["close"].copy()
        close.index = pd.to_datetime(close.index, utc=True).tz_convert(NY).normalize().tz_localize(None)
        close = close[~close.index.duplicated(keep="last")]
        for h in horizons:
            fwd = close.shift(-h) / close - 1
            rows.append(pd.DataFrame({"ticker": t, "day": fwd.index, "h": h, "fwd": fwd.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def evaluate(daily: pd.DataFrame, col: str) -> dict:
    ok = daily.dropna(subset=[col, "fwd"])
    by_day = []
    for _, g in ok.groupby("day"):
        if len(g) >= 3 and g[col].nunique() > 1:
            by_day.append(spearmanr(g[col], g["fwd"]).statistic)
    ics = np.array([x for x in by_day if np.isfinite(x)])
    pooled = spearmanr(ok[col], ok["fwd"]).statistic if len(ok) > 10 else np.nan
    pos, neg = ok[ok[col] > 0.1]["fwd"], ok[ok[col] < -0.1]["fwd"]
    return {"ticker_days": len(ok), "pooled_ic": pooled,
            "daily_ic": ics.mean() if len(ics) else np.nan,
            "t": ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))) if len(ics) > 2 else np.nan,
            "days": len(ics), "pos_minus_neg_bps": 1e4 * (pos.mean() - neg.mean()) if len(pos) and len(neg) else np.nan}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5])
    args = ap.parse_args()
    init_db()
    news = score(load_news())
    daily = news.groupby(["ticker", "day"])[["lexicon", "finbert"]].mean().reset_index()
    start = datetime.combine(daily["day"].min().date(), datetime.min.time(), tzinfo=timezone.utc)
    rets = forward_returns(sorted(daily["ticker"].unique()), start, datetime.now(timezone.utc), args.horizons)
    print(f"{len(news)} article-ticker pairs, {len(daily)} ticker-days, "
          f"{daily['day'].min():%Y-%m-%d}..{daily['day'].max():%Y-%m-%d}")
    print(f"agreement FinBERT vs lexicon (per article, Spearman): "
          f"{spearmanr(news['finbert'], news['lexicon']).statistic:.2f}")
    print(f"{'scorer':<9}{'h':>3}{'ticker-days':>13}{'pooled IC':>11}{'daily IC':>10}{'t':>7}{'days':>6}"
          f"{'pos-neg bps':>13}")
    for h in args.horizons:
        merged = daily.merge(rets[rets["h"] == h], on=["ticker", "day"], how="inner")
        for col in ("lexicon", "finbert"):
            r = evaluate(merged, col)
            print(f"{col:<9}{h:>3}{r['ticker_days']:>13}{r['pooled_ic']:>11.3f}{r['daily_ic']:>10.3f}"
                  f"{r['t']:>7.2f}{r['days']:>6}{r['pos_minus_neg_bps']:>13.1f}")


if __name__ == "__main__":
    main()
