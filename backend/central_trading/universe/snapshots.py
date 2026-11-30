"""Whole-market quotes and bulk daily history from Alpaca's multi-symbol endpoints.

Why multi-symbol endpoints: scanning ~10k stocks one request per symbol
would take ~10k requests (an hour at the free plan's 200 requests/minute).
Alpaca's snapshot and bars endpoints accept a comma-separated symbol list,
so the whole US market is ~50 snapshot requests and a 500-stock, 6-year
daily panel is a few dozen paginated bar requests.

Endpoints (https://docs.alpaca.markets/reference/stocksnapshots,
https://docs.alpaca.markets/reference/cryptosnapshots,
https://docs.alpaca.markets/reference/stockbars):

* ``GET /v2/stocks/snapshots?symbols=A,B&feed=..`` -> ``{"A": {latestTrade, dailyBar, prevDailyBar, ...}, ...}``
* ``GET /v1beta3/crypto/us/snapshots?symbols=BTC/USD,..`` -> ``{"snapshots": {...}}``
* ``GET /v2/stocks/bars?symbols=..&timeframe=1Day&adjustment=all`` and
  ``GET /v1beta3/crypto/us/bars?symbols=..`` -> ``{"bars": {"A": [...]}, "next_page_token": ..}``

Robustness rules, because a market-wide scan must not fall over on one bad
row: malformed or missing symbols are skipped; a 400/404/422 on a batch is
bisected to isolate the offending symbol instead of losing the other 199;
429 and 5xx are retried with exponential backoff; a 403 on the SIP feed
(free plans may not query recent SIP data) falls back to IEX, like the
single-symbol adapter in ``ingestion.market_data.alpaca``.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx

from ..config import Settings
from ..ingestion.market_data.base import MarketDataError, MarketDataProvider
from ..ingestion.types import Bar
from ..providers import ProviderNotConfiguredError

log = logging.getLogger(__name__)

SNAPSHOT_BATCH = 200  # Alpaca accepts more, but URLs stay short and one failure costs little
BARS_BATCH = 100  # bars pages are shared across the batch's symbols (limit 10k rows/page)
MAX_CONCURRENCY = 4  # parallel requests; well inside the 200 req/min free-plan limit
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_BISECT_STATUSES = frozenset({400, 404, 422})
_MAX_ATTEMPTS = 4


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(value) -> float | None:
    """A finite float or ``None``; Alpaca occasionally sends nulls or zeros."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def batched(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


# ---------------------------------------------------------------------------
# Snapshot -> scan row
# ---------------------------------------------------------------------------
def _bar_dollar_volume(bar: dict | None) -> float:
    """Dollar volume of a daily bar: volume x VWAP (close if VWAP missing)."""
    if not isinstance(bar, dict):
        return 0.0
    volume = _num(bar.get("v")) or 0.0
    px = _num(bar.get("vw")) or _num(bar.get("c")) or 0.0
    return max(volume * px, 0.0)


def parse_snapshot(raw: dict | None) -> dict | None:
    """Price fields of one Alpaca snapshot, or ``None`` if it can't be priced.

    * ``price``: last trade, falling back to the latest daily close.
    * ``prev_close``: the previous session's close; ``change_pct`` is the
      percent move from it (``1.5`` means +1.5%), matching how every
      brokerage app quotes "today's change".
    * ``volume`` / ``dollar_volume``: the current (or latest) session.
    * ``avg_dollar_volume``: mean of the current and previous session's
      dollar volume. Liquidity ranking uses this, because early in the
      morning today's bar holds a few minutes of trading and would rank the
      whole market on noise.
    """
    if not isinstance(raw, dict):
        return None
    daily = raw.get("dailyBar") if isinstance(raw.get("dailyBar"), dict) else None
    prev = raw.get("prevDailyBar") if isinstance(raw.get("prevDailyBar"), dict) else None
    trade = raw.get("latestTrade") if isinstance(raw.get("latestTrade"), dict) else None
    price = _num(trade.get("p")) if trade else None
    if not price or price <= 0:
        price = _num(daily.get("c")) if daily else None
    if not price or price <= 0:
        return None
    prev_close = _num(prev.get("c")) if prev else None
    if prev_close is not None and prev_close <= 0:
        prev_close = None
    change_pct = (price / prev_close - 1.0) * 100.0 if prev_close else None
    today_dv, prev_dv = _bar_dollar_volume(daily), _bar_dollar_volume(prev)
    dvs = [d for d in (today_dv, prev_dv) if d > 0]
    return {
        "price": price,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "volume": (_num(daily.get("v")) or 0.0) if daily else 0.0,
        "dollar_volume": today_dv,
        "avg_dollar_volume": sum(dvs) / len(dvs) if dvs else 0.0,
        "prev_close": prev_close,
    }


def snapshot_from_bars(bars: Sequence[Bar]) -> dict | None:
    """Scan fields from daily bars (synthetic mode / any provider without snapshots)."""
    if not bars:
        return None
    last = bars[-1]
    prev = bars[-2] if len(bars) > 1 else None
    as_snapshot = {
        "latestTrade": {"p": last.close},
        "dailyBar": {"c": last.close, "v": last.volume},
        "prevDailyBar": {"c": prev.close, "v": prev.volume} if prev else None,
    }
    return parse_snapshot(as_snapshot)


# ---------------------------------------------------------------------------
# Alpaca client
# ---------------------------------------------------------------------------
class AlpacaSnapshotsClient:
    """Batched, concurrent, retrying access to Alpaca's multi-symbol data endpoints."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep, max_concurrency: int = MAX_CONCURRENCY) -> None:
        if not settings.alpaca_configured and client is None:
            raise ProviderNotConfiguredError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env")
        self._feed = settings.alpaca_data_feed or "iex"
        self._client = client or httpx.Client(base_url=settings.alpaca_data_url, timeout=30.0)
        self._client.headers.update({
            "APCA-API-KEY-ID": settings.alpaca_api_key or "",
            "APCA-API-SECRET-KEY": settings.alpaca_api_secret or "",
        })
        self._sleep = sleep
        self._max_concurrency = max(1, max_concurrency)

    @property
    def feed(self) -> str:
        return self._feed

    # -- HTTP ---------------------------------------------------------------
    def _get(self, path: str, params: dict) -> httpx.Response:
        """GET with backoff on rate limits / server errors and the SIP->IEX fallback."""
        delay = 0.5
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                resp = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                if attempt == _MAX_ATTEMPTS:
                    raise MarketDataError(f"Alpaca unreachable on {path}: {exc}") from exc
                self._sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 403 and params.get("feed") not in (None, "iex"):
                # Free plans can't query recent SIP data; IEX is always allowed.
                log.info("Alpaca refused feed=%s on %s; falling back to IEX", params["feed"], path)
                self._feed = params["feed"] = "iex"
                continue
            if resp.status_code in _RETRY_STATUSES and attempt < _MAX_ATTEMPTS:
                retry_after = _num(resp.headers.get("Retry-After"))
                self._sleep(retry_after if retry_after and retry_after < 30 else delay)
                delay *= 2
                continue
            return resp
        return resp  # pragma: no cover - loop always returns or raises

    def _map(self, fn: Callable[[list[str]], dict], batches: list[list[str]]) -> list[dict | Exception]:
        """Run ``fn`` over batches with bounded concurrency, capturing per-batch errors."""
        def safe(batch: list[str]) -> dict | Exception:
            try:
                return fn(batch)
            except Exception as exc:  # one bad batch must not sink the scan
                return exc

        if len(batches) <= 1 or self._max_concurrency == 1:
            return [safe(b) for b in batches]
        with ThreadPoolExecutor(max_workers=min(self._max_concurrency, len(batches))) as pool:
            return list(pool.map(safe, batches))

    @staticmethod
    def _gather(results: list[dict | Exception], what: str) -> dict:
        out: dict = {}
        errors = [r for r in results if isinstance(r, Exception)]
        for r in results:
            if isinstance(r, dict):
                out.update(r)
        if errors:
            log.warning("%d of %d %s batches failed; first error: %s", len(errors), len(results), what, errors[0])
            if len(errors) == len(results):
                raise MarketDataError(f"All {what} requests failed: {errors[0]}")
        return out

    # -- snapshots ------------------------------------------------------------
    def snapshots(self, asset_class: str, symbols: Sequence[str]) -> dict[str, dict]:
        """Raw snapshot per symbol (symbols Alpaca doesn't know are simply absent)."""
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            return {}
        results = self._map(lambda b: self._snapshot_batch(asset_class, b), batched(symbols, SNAPSHOT_BATCH))
        return self._gather(results, "snapshot")

    def _snapshot_batch(self, asset_class: str, batch: list[str]) -> dict[str, dict]:
        if asset_class == "crypto":
            path, params = "/v1beta3/crypto/us/snapshots", {"symbols": ",".join(batch)}
        else:
            path, params = "/v2/stocks/snapshots", {"symbols": ",".join(batch), "feed": self._feed}
        resp = self._get(path, params)
        if resp.status_code in _BISECT_STATUSES and len(batch) > 1:
            # One malformed/unknown symbol can fail the whole request; split
            # the batch until the culprit is isolated and dropped.
            mid = len(batch) // 2
            out = {}
            for half in (batch[:mid], batch[mid:]):
                out.update(self._snapshot_batch(asset_class, half))
            return out
        if resp.status_code in _BISECT_STATUSES:
            log.info("skipping symbol Alpaca rejected: %s (%s)", batch[0], resp.status_code)
            return {}
        if resp.status_code >= 400:
            raise MarketDataError(f"Alpaca {resp.status_code} on {path}: {resp.text[:200]}")
        body = resp.json()
        if isinstance(body, dict) and isinstance(body.get("snapshots"), dict):
            body = body["snapshots"]  # crypto wraps the map; stocks don't
        if not isinstance(body, dict):
            return {}
        return {str(sym).upper(): snap for sym, snap in body.items() if isinstance(snap, dict)}

    # -- bars -----------------------------------------------------------------
    def bars(self, asset_class: str, symbols: Sequence[str], start: datetime, end: datetime,
             timeframe: str = "1Day") -> dict[str, list[Bar]]:
        """Adjusted bars for many symbols, paginated, keyed by symbol (sorted by time)."""
        symbols = list(dict.fromkeys(symbols))
        if not symbols:
            return {}
        if asset_class == "stocks":
            # Free plans may only query SIP data older than 15 minutes.
            end = min(end, datetime.now(timezone.utc) - timedelta(minutes=16))
        if end <= start:
            return {}
        results = self._map(lambda b: self._bars_batch(asset_class, b, start, end, timeframe),
                            batched(symbols, BARS_BATCH))
        return self._gather(results, "bars")

    def _bars_batch(self, asset_class: str, batch: list[str], start: datetime, end: datetime,
                    timeframe: str) -> dict[str, list[Bar]]:
        params: dict = {"symbols": ",".join(batch), "timeframe": timeframe, "start": _iso(start),
                        "end": _iso(end), "limit": 10000}
        if asset_class == "crypto":
            path = "/v1beta3/crypto/us/bars"
        else:
            path = "/v2/stocks/bars"
            params.update({"adjustment": "all", "feed": self._feed})
        # Every symbol of a batch that succeeds gets a key, even with no bars
        # (pre-IPO, delisted): the caller records "asked, nothing there" so it
        # isn't re-requested, while symbols of a *failed* batch get no key and
        # are retried next time.
        out: dict[str, list[Bar]] = {s.upper(): [] for s in batch}
        while True:
            resp = self._get(path, params)
            if resp.status_code in _BISECT_STATUSES and "page_token" not in params:
                if len(batch) == 1:
                    log.info("skipping symbol Alpaca rejected: %s (%s)", batch[0], resp.status_code)
                    return out  # an invalid symbol has no data; don't retry it forever
                mid = len(batch) // 2
                out = {}
                for half in (batch[:mid], batch[mid:]):
                    for sym, bars in self._bars_batch(asset_class, half, start, end, timeframe).items():
                        out.setdefault(sym, []).extend(bars)
                return out
            if resp.status_code >= 400:
                raise MarketDataError(f"Alpaca {resp.status_code} on {path}: {resp.text[:200]}")
            body = resp.json()
            chunk = body.get("bars") or {}
            if isinstance(chunk, dict):
                for sym, rows in chunk.items():
                    parsed = [b for b in (_to_bar(str(sym).upper(), r, timeframe) for r in rows or []) if b]
                    out.setdefault(str(sym).upper(), []).extend(parsed)
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        for sym in out:
            out[sym].sort(key=lambda b: b.ts)
        return out


def _to_bar(symbol: str, raw: dict, timeframe: str) -> Bar | None:
    try:
        return Bar(
            symbol=symbol,
            ts=datetime.fromisoformat(str(raw["t"]).replace("Z", "+00:00")).astimezone(timezone.utc),
            open=float(raw["o"]), high=float(raw["h"]), low=float(raw["l"]), close=float(raw["c"]),
            volume=float(raw.get("v", 0.0) or 0.0), timeframe=timeframe,
        )
    except (KeyError, TypeError, ValueError):
        return None  # malformed row: skip, never fatal


# ---------------------------------------------------------------------------
# Bulk bar fetching behind the provider pattern
# ---------------------------------------------------------------------------
class BulkBarFetcher:
    """Fetch bars for many symbols: Alpaca's multi-symbol endpoint when the
    service runs on Alpaca data (``alpaca`` given), otherwise one
    ``MarketDataProvider.get_bars`` call per symbol.

    The fallback keeps any future provider (Polygon, IBKR, synthetic) working
    with ``UniverseService.daily_panel`` without code changes; it is just
    slower for providers that lack a bulk endpoint.
    """

    def __init__(self, provider: MarketDataProvider, alpaca: AlpacaSnapshotsClient | None = None) -> None:
        self.provider = provider
        self.alpaca = alpaca

    def fetch(self, asset_class: str, symbols: Sequence[str], start: datetime, end: datetime,
              timeframe: str = "1Day") -> dict[str, list[Bar]]:
        if self.alpaca is not None:
            return self.alpaca.bars(asset_class, symbols, start, end, timeframe)
        out: dict[str, list[Bar]] = {}
        for sym in symbols:
            try:
                out[sym] = self.provider.get_bars(sym, start, end, timeframe)
            except MarketDataError as exc:
                log.warning("bars fetch failed for %s: %s", sym, exc)
        return out
