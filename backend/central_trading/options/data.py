"""Market inputs for options: the underlying, its implied-volatility index,
the VIX term structure, and the risk-free rate.

* Implied volatility history comes from CBOE's free daily index files: VIX
  (S&P 500 / SPY, since 1990), VXN (Nasdaq-100 / QQQ), RVX (Russell 2000 /
  IWM) and VIX3M (3-month VIX, for the term structure), all since 2009.
* The risk-free rate is the 3-month T-bill (FRED series DTB3). It prices
  options and is the interest earned on cash held as collateral.
* Underlying prices are **unadjusted** (raw) here, because option strikes
  refer to actual traded prices. Benchmarks use adjusted (total-return) prices.

Everything is cached in ``market_bars`` (symbols like ``^VIX``) and
refreshed when more than a few days stale.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..db import session_scope
from ..ingestion.market_data import get_market_data_provider
from ..ingestion.storage import MarketDataRepository, bars_to_frame, utc
from ..ingestion.types import Bar

log = logging.getLogger(__name__)

UNDERLYING_INDEX = {"SPY": "^VIX", "QQQ": "^VXN", "IWM": "^RVX"}
CBOE_FILES = {"^VIX": "VIX", "^VIX3M": "VIX3M", "^VXN": "VXN", "^RVX": "RVX"}
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
STALE = timedelta(days=4)


class ReferenceData:
    """CBOE volatility indexes + FRED T-bill rate, cached in the database."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client or httpx.Client(timeout=60.0, follow_redirects=True)

    def series(self, symbol: str) -> pd.Series:
        """Daily closes indexed by date (tz-naive). ``^DTB3`` is in percent."""
        with session_scope() as session:
            repo = MarketDataRepository(session)
            bars = repo.load_bars(symbol, datetime(1990, 1, 1, tzinfo=timezone.utc), datetime.now(timezone.utc))
            if not bars or datetime.now(timezone.utc) - bars[-1].ts > STALE:
                fresh = self._download(symbol)
                if fresh:
                    repo.upsert_bars(fresh)
                    bars = fresh
        s = pd.Series([b.close for b in bars], index=pd.DatetimeIndex([b.ts.date() for b in bars]), name=symbol)
        return s[~s.index.duplicated(keep="last")].sort_index()

    def _download(self, symbol: str) -> list[Bar]:
        if symbol == "^DTB3":
            resp = self._client.get(FRED_URL, params={"id": "DTB3"})
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text), na_values=["."]).dropna()
            dates, values = pd.to_datetime(df.iloc[:, 0]), df.iloc[:, 1].astype(float)
            return [Bar(symbol, utc(d.to_pydatetime()), v, v, v, v, 0.0) for d, v in zip(dates, values)]
        resp = self._client.get(CBOE_URL.format(name=CBOE_FILES[symbol]))
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
        return [Bar(symbol, utc(r.DATE.to_pydatetime()), r.OPEN, r.HIGH, r.LOW, r.CLOSE, 0.0) for r in df.itertuples()]


class SyntheticReferenceData:
    """Offline stand-in for tests: an implied-vol index derived from the
    underlying's own realized vol plus a typical premium."""

    def __init__(self, underlying: pd.DataFrame) -> None:
        r = np.log(underlying["close"]).diff()
        self._vix = (r.rolling(21).std() * np.sqrt(252) * 115).bfill().clip(lower=9)

    def series(self, symbol: str) -> pd.Series:
        if symbol == "^DTB3":
            return pd.Series(2.0, index=self._vix.index)
        if symbol == "^VIX3M":
            return self._vix * 1.05
        return self._vix


def underlying_frame(symbol: str, start: datetime, end: datetime, settings: Settings | None = None) -> pd.DataFrame:
    """Raw daily bars for the underlying, indexed by date, cached under ``SYMBOL:RAW``."""
    settings = settings or get_settings()
    key = f"{symbol}:RAW"
    with session_scope() as session:
        repo = MarketDataRepository(session)
        bars = repo.load_bars(key, start, end)
        stale = not bars or bars[0].ts > utc(start) + timedelta(days=7) or utc(end) - bars[-1].ts > STALE
        if stale:
            fetched = get_market_data_provider(settings).get_bars(symbol, start, end, adjustment="raw")
            repo.upsert_bars([Bar(key, b.ts, b.open, b.high, b.low, b.close, b.volume, b.timeframe) for b in fetched])
            bars = repo.load_bars(key, start, end)
    frame = bars_to_frame(bars)
    frame.index = pd.DatetimeIndex(frame.index.tz_convert("America/New_York").date)
    return frame[~frame.index.duplicated(keep="last")]


def options_frame(symbol: str, years: int = 10, settings: Settings | None = None,
                  reference: ReferenceData | SyntheticReferenceData | None = None) -> pd.DataFrame:
    """Daily frame: open/high/low/close, iv (index/100), vix, vix3m, rate (decimal)."""
    settings = settings or get_settings()
    if symbol not in UNDERLYING_INDEX:
        raise ValueError(f"Options are supported on {', '.join(UNDERLYING_INDEX)} (liquid ETFs with a volatility index)")
    end = datetime.now(timezone.utc)
    df = underlying_frame(symbol, end - timedelta(days=365 * years), end, settings)
    if df.empty:
        raise ValueError(f"No price history for {symbol}")
    ref = reference or (SyntheticReferenceData(df) if settings.market_data_provider == "synthetic" else ReferenceData())
    df["iv"] = ref.series(UNDERLYING_INDEX[symbol]).reindex(df.index).ffill() / 100.0
    df["vix"] = ref.series("^VIX").reindex(df.index).ffill() / 100.0
    df["vix3m"] = ref.series("^VIX3M").reindex(df.index).ffill() / 100.0
    df["rate"] = np.log1p(ref.series("^DTB3").reindex(df.index).ffill() / 100.0)
    return df.dropna(subset=["iv", "vix", "rate"])
