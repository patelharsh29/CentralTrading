"""Daily history from Yahoo Finance's chart endpoint, cached on disk.

Research use only (see package docstring). Being a good citizen of a free,
unofficial endpoint:

* one request per symbol for its whole history, then a local cache
  (``<data>/history/yahoo/<SYMBOL>.csv.gz``); cached symbols are refreshed only
  when older than ``max_age`` and only for the missing tail;
* a fixed minimum gap between requests (``min_interval``) and exponential
  backoff on HTTP 429/5xx, so a 1,000-symbol download takes ~15 minutes
  instead of hammering the service.

Prices are adjusted to the *latest* dividend and split basis using Yahoo's
``adjclose``: every OHLC value is scaled by adjclose / close on its day, so
returns across splits and dividends are correct (the same convention as
Alpaca's ``adjustment=all`` bars the models use live).

``close_raw`` is the price that actually traded that day (no split or
dividend adjustment), rebuilt from Yahoo's split events. It is what share
counts in filings must be multiplied by to get the market cap *at the time*:
an adjusted price times an old share count would be off by every later split.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from ...config import DATA_DIR

log = logging.getLogger(__name__)
CACHE_DIR = DATA_DIR / "history" / "yahoo"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
# A plain, generic client name: no personal details go to this service.
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; central-trading-research/1.0)"}
EPOCH_START = datetime(1970, 1, 2, tzinfo=timezone.utc)


def yahoo_symbol(symbol: str) -> str:
    """Our ticker -> Yahoo's (BRK.B -> BRK-B; indices keep their caret)."""
    return symbol.replace(".", "-").replace("/", "-")


class YahooHistory:
    def __init__(self, cache_dir: Path = CACHE_DIR, min_interval: float = 0.5, max_age: timedelta = timedelta(days=1),
                 client: httpx.Client | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.min_interval, self.max_age = min_interval, max_age
        self.client = client or httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True)
        self._lock = threading.Lock()  # serialises the rate limiter across threads
        self._last = 0.0

    # -- cache ----------------------------------------------------------------
    def _path(self, symbol: str) -> Path:
        return self.cache_dir / f"{yahoo_symbol(symbol)}.csv.gz"

    def _missing_path(self, symbol: str) -> Path:
        return self.cache_dir / f"{yahoo_symbol(symbol)}.missing"

    def cached(self, symbol: str) -> pd.DataFrame | None:
        p = self._path(symbol)
        if not p.exists():
            return None
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df.index = pd.DatetimeIndex(df.index, tz="UTC") if df.index.tz is None else df.index.tz_convert("UTC")
        return df

    # -- network --------------------------------------------------------------
    def _wait_turn(self) -> None:
        with self._lock:
            gap = self.min_interval - (time.monotonic() - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.monotonic()

    def _fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame | None:
        params = {"period1": int(start.timestamp()), "period2": int(end.timestamp()), "interval": "1d",
                  "events": "div,split", "includeAdjustedClose": "true"}
        for attempt in range(5):
            self._wait_turn()
            try:
                r = self.client.get(URL.format(symbol=yahoo_symbol(symbol)), params=params)
            except httpx.HTTPError as exc:
                log.warning("yahoo %s: %s (attempt %d)", symbol, exc, attempt + 1)
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:
                return None  # unknown or delisted ticker
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** (attempt + 1))  # back off: 2, 4, 8, 16 s
                continue
            r.raise_for_status()
            result = (r.json().get("chart") or {}).get("result") or []
            if not result or not result[0].get("timestamp"):
                return None
            return _frame(result[0])
        raise RuntimeError(f"yahoo {symbol}: gave up after retries")

    # -- public ---------------------------------------------------------------
    def daily(self, symbol: str, start: datetime | None = None, end: datetime | None = None,
              refresh: bool = True) -> pd.DataFrame:
        """Adjusted daily OHLCV (UTC index) for ``symbol``; empty frame if Yahoo has none."""
        end = end or datetime.now(timezone.utc)
        start = start or EPOCH_START
        df = self.cached(symbol)
        if df is None and self._missing_path(symbol).exists():
            return _empty()
        stale = df is None or (refresh and datetime.now(timezone.utc) - df.index[-1].to_pydatetime() > self.max_age
                               and time.time() - self._path(symbol).stat().st_mtime > self.max_age.total_seconds())
        if stale:
            # Adjusted prices are rebased after every dividend, so a refresh
            # re-downloads the whole series rather than splicing a new tail
            # onto an old basis.
            fresh = self._fetch(symbol, EPOCH_START, datetime.now(timezone.utc))
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if fresh is None or fresh.empty:
                if df is None:
                    self._missing_path(symbol).touch()
                    return _empty()
            else:
                fresh.to_csv(self._path(symbol), compression="gzip", float_format="%.6g")
                df = fresh
        return df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]

    def coverage(self, symbols: list[str]) -> dict:
        have = [s for s in symbols if self._path(s).exists()]
        missing = [s for s in symbols if self._missing_path(s).exists()]
        return {"requested": len(symbols), "with_data": len(have), "missing": len(missing),
                "missing_symbols": sorted(missing)[:50]}


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "close_raw"],
                        index=pd.DatetimeIndex([], tz="UTC"), dtype=float)


def _frame(result: dict) -> pd.DataFrame:
    q = result["indicators"]["quote"][0]
    adj = ((result["indicators"].get("adjclose") or [{}])[0]).get("adjclose")
    df = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(result["timestamp"], unit="s", utc=True).normalize())
    df = df.astype(float)
    # Yahoo's "close" is split-adjusted (not dividend-adjusted). Undo later
    # splits to get the traded price: multiply by every split ratio after t.
    splits = ((result.get("events") or {}).get("splits") or {}).values()
    mult = pd.Series(1.0, index=df.index)
    for sp in splits:
        ratio = float(sp.get("numerator") or 1) / float(sp.get("denominator") or 1)
        when = pd.to_datetime(int(sp["date"]), unit="s", utc=True).normalize()
        if ratio > 0:
            mult[df.index < when] *= ratio
    df["close_raw"] = df["close"] * mult
    if adj is not None:
        factor = pd.Series(adj, index=df.index, dtype=float) / df["close"]
        for k in ("open", "high", "low", "close"):
            df[k] = df[k] * factor
        df["volume"] = df["volume"] / factor  # keep dollar volume consistent across splits
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    return df[df["close"] > 0]


__all__ = ["CACHE_DIR", "YahooHistory", "yahoo_symbol"]
