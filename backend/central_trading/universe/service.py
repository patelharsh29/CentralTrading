"""UniverseService: the whole market, scanned, ranked by liquidity, with history.

This is the single entry point for "what can we trade and what is it doing
right now". The auto-traders ask it for the most liquid symbols and a bulk
daily panel to train on; the Markets pages ask it for a sortable table of
every tradable stock or coin; charts ask it for price history; the live
portfolio asks it for latest prices.

Design choices:

* **Everything, then filter mechanically.** ``scan`` returns a row for
  *every* tradable asset (~10k US stocks/ETFs, every USD crypto pair). What
  the models trade is then cut by dollar volume (``liquid_symbols``), the
  standard construction in empirical asset pricing: a portfolio can only
  capture an edge in names it can trade without moving the price (Amihud
  2002 shows illiquidity is itself priced, and Novy-Marx & Velikov 2016
  show trading costs erase most anomalies in illiquid names).
* **Cached at the right grain.** The asset list changes daily, so it is
  refreshed once a day into the ``assets`` table. Quotes change by the
  second, so scans live in an in-process cache (default 2 minutes) and the
  Markets page may serve a slightly stale scan instantly while a fresh one
  is fetched in the background. Daily bars are append-only history, so they
  go through the same read-through ``market_bars`` cache + watermarks as
  ``IngestionService.get_bars``, sharing rows with it.
* **Synthetic mode is a first-class provider.** With
  ``MARKET_DATA_PROVIDER=synthetic`` (tests, demos, offline dev) the
  universe is a built-in list of real tickers priced by
  ``SyntheticMarketData``, so every caller works with no network at all.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sqlalchemy import desc, select

from ..config import Settings, get_settings
from ..db import session_scope
from ..events import EventBus, get_event_bus
from ..ingestion.market_data import MarketDataProvider, get_market_data_provider
from ..ingestion.market_data.base import MarketDataError
from ..ingestion.market_data.synthetic import SyntheticMarketData
from ..ingestion.models import MarketBarRow
from ..ingestion.service import IngestionService
from ..ingestion.storage import MarketDataRepository, utc
from ..ingestion.types import Bar, normalize_symbol
from ..providers import ProviderNotConfiguredError
from .assets import ASSET_CLASSES, AlpacaAssetsClient, AssetInfo, AssetRepository, synthetic_assets
from .snapshots import AlpacaSnapshotsClient, BulkBarFetcher, parse_snapshot, snapshot_from_bars

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
ASSET_REFRESH = timedelta(days=1)  # listings change slowly; one refresh a day is plenty
ASSET_MEMO_SECONDS = 600.0  # in-process memo so a scan doesn't re-read 12k DB rows each time
STALE_SCAN_SECONDS = 1800.0  # oldest scan the Markets page may show while refreshing
INTRADAY_CACHE_SECONDS = 60.0
DAILY = "1Day"

# Chart ranges -> (bar timeframe, lookback). 1D looks back several days so a
# Monday morning (or the day after a holiday) still finds the last session.
RANGES: dict[str, tuple[str, timedelta]] = {
    "1D": ("5Min", timedelta(days=5)),
    "1W": ("1Hour", timedelta(days=7)),
    "1M": (DAILY, timedelta(days=31)),
    "1Y": (DAILY, timedelta(days=366)),
    "5Y": (DAILY, timedelta(days=5 * 365 + 2)),
}

SCAN_FIELDS = ("symbol", "name", "exchange", "price", "change_pct", "volume", "dollar_volume",
               "avg_dollar_volume", "prev_close", "options_enabled")


def asset_class_of(symbol: str) -> str:
    """``stocks`` or ``crypto`` (crypto pairs are written ``BASE/QUOTE``)."""
    return "crypto" if "/" in symbol else "stocks"


def _check_class(asset_class: str) -> str:
    if asset_class not in ASSET_CLASSES:
        raise ValueError(f"asset_class must be one of {', '.join(ASSET_CLASSES)} (got '{asset_class}')")
    return asset_class


# ---------------------------------------------------------------------------
# In-process caches (shared by every UniverseService in the process)
# ---------------------------------------------------------------------------
@dataclass
class ScanResult:
    as_of: datetime
    rows: list[dict]


@dataclass
class UniverseCache:
    """Thread-safe process cache for scans, asset lists, prices and chart bars.

    The API builds a ``UniverseService`` per request, so the cache must live
    outside the instance or every page view would rescan the market. Tests
    pass a fresh ``UniverseCache()`` for isolation.
    """

    scans: dict[tuple[str, str], tuple[float, ScanResult]] = field(default_factory=dict)
    assets: dict[tuple[str, str], tuple[float, list[AssetInfo]]] = field(default_factory=dict)
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)  # symbol -> (mono time, price)
    intraday: dict[tuple[str, str], tuple[float, list[Bar]]] = field(default_factory=dict)
    picks: dict[str, tuple[str, dict[str, dict]]] = field(default_factory=dict)  # class -> (run id, map)
    refreshing: set[tuple[str, str]] = field(default_factory=set)
    # Single-flight for prices: symbol -> Event set when the in-flight fetch lands.
    price_inflight: dict[str, threading.Event] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    _scan_locks: dict[tuple[str, str], threading.Lock] = field(default_factory=dict)

    def scan_lock(self, key: tuple[str, str]) -> threading.Lock:
        """One fetch per (provider, class) at a time: concurrent page views wait
        for the in-flight scan instead of each firing ~50 requests at Alpaca."""
        with self.lock:
            return self._scan_locks.setdefault(key, threading.Lock())

    def put_prices(self, prices: dict[str, float]) -> None:
        now = time.monotonic()
        with self.lock:
            self.prices.update({s: (now, p) for s, p in prices.items()})

    def clear(self) -> None:
        with self.lock:
            for d in (self.scans, self.assets, self.prices, self.intraday, self.picks):
                d.clear()


_SHARED_CACHE = UniverseCache()
# How long a thread waits for another thread's in-flight price fetch.
PRICE_WAIT_SECONDS = 10.0
# One synthetic provider for the process: it memoises each symbol's ~10-year
# path, and regenerating 95 paths per request would dominate test time.
_SYNTHETIC = SyntheticMarketData()


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------
class UniverseService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        market_data: MarketDataProvider | None = None,
        assets_client: AlpacaAssetsClient | None = None,
        data_client: AlpacaSnapshotsClient | None = None,
        cache: UniverseCache | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._market_data = market_data
        self._assets_client = assets_client
        self._data_client = data_client
        self.cache = cache if cache is not None else _SHARED_CACHE
        self._bus = bus

    # -- providers (lazy, so the API boots without credentials) ---------------
    @property
    def synthetic(self) -> bool:
        return self.settings.market_data_provider.strip().lower() == "synthetic"

    @property
    def _uses_alpaca_data(self) -> bool:
        return self._data_client is not None or self.settings.market_data_provider.strip().lower() == "alpaca"

    @property
    def market_data(self) -> MarketDataProvider:
        if self._market_data is None:
            self._market_data = _SYNTHETIC if self.synthetic else get_market_data_provider(self.settings)
        return self._market_data

    @property
    def data_client(self) -> AlpacaSnapshotsClient | None:
        """Alpaca multi-symbol client, or ``None`` when data comes from another provider."""
        if self._data_client is None and self._uses_alpaca_data and not self.synthetic:
            self._data_client = AlpacaSnapshotsClient(self.settings)
        return self._data_client

    @property
    def assets_client(self) -> AlpacaAssetsClient:
        if self._assets_client is None:
            self._assets_client = AlpacaAssetsClient(self.settings)
        return self._assets_client

    @property
    def bus(self) -> EventBus:
        if self._bus is None:
            self._bus = get_event_bus()
        return self._bus

    def _key(self, asset_class: str) -> tuple[str, str]:
        return (self.settings.market_data_provider.strip().lower(), asset_class)

    # =========================================================================
    # Assets
    # =========================================================================
    def assets(self, asset_class: str) -> list[dict]:
        """Every tradable asset of a class:
        ``{symbol, name, asset_class, exchange, tradable, fractionable, shortable, options_enabled}``."""
        return [a.to_dict() for a in self._asset_infos(_check_class(asset_class))]

    def _asset_infos(self, asset_class: str) -> list[AssetInfo]:
        key = self._key(asset_class)
        with self.cache.lock:
            hit = self.cache.assets.get(key)
        if hit and time.monotonic() - hit[0] < ASSET_MEMO_SECONDS:
            return hit[1]
        infos = self._load_assets(asset_class)
        with self.cache.lock:
            self.cache.assets[key] = (time.monotonic(), infos)
        return infos

    def _load_assets(self, asset_class: str) -> list[AssetInfo]:
        if self.synthetic:
            infos = synthetic_assets(asset_class)
            # Mirror into the table so code that joins on ``assets`` (names,
            # optionability) behaves the same offline as against Alpaca.
            with session_scope() as session:
                AssetRepository(session).replace_class(asset_class, infos)
            return infos
        with session_scope() as session:
            repo = AssetRepository(session)
            last = repo.last_refreshed(asset_class)
        if last is None or datetime.now(timezone.utc) - last > ASSET_REFRESH:
            try:
                self.refresh_assets(asset_class)
            except (MarketDataError, ProviderNotConfiguredError, OSError) as exc:
                if last is None:
                    raise
                # A stale list (yesterday's) is far better than no market page.
                log.warning("asset refresh failed for %s, serving list from %s: %s", asset_class, last, exc)
        with session_scope() as session:
            return AssetRepository(session).load_class(asset_class)

    def refresh_assets(self, asset_class: str) -> int:
        """Re-download the asset list from Alpaca into the ``assets`` table."""
        _check_class(asset_class)
        infos = synthetic_assets(asset_class) if self.synthetic else self.assets_client.list_assets(asset_class)
        if not infos:
            # Never let an empty (broken) response mark the whole market untradable.
            raise MarketDataError(f"Alpaca returned no tradable {asset_class}")
        with session_scope() as session:
            count = AssetRepository(session).replace_class(asset_class, infos)
        with self.cache.lock:
            self.cache.assets.pop(self._key(asset_class), None)
        log.info("refreshed %d %s assets", count, asset_class)
        return count

    def asset(self, symbol: str) -> dict | None:
        symbol = normalize_symbol(symbol)
        for a in self._asset_infos(asset_class_of(symbol)):
            if a.symbol == symbol:
                return a.to_dict()
        return None

    # =========================================================================
    # Scan
    # =========================================================================
    def scan(self, asset_class: str, max_age_seconds: float = 120, allow_stale: bool = False) -> list[dict]:
        """One row per tradable asset with a usable quote:
        ``{symbol, name, exchange, price, change_pct (percent), volume, dollar_volume,
        avg_dollar_volume, prev_close, options_enabled}``, sorted by dollar volume."""
        return self.scan_result(asset_class, max_age_seconds, allow_stale).rows

    def scan_result(self, asset_class: str, max_age_seconds: float = 120, allow_stale: bool = False) -> ScanResult:
        """``scan`` plus its ``as_of`` time.

        ``allow_stale`` (used by the Markets page): if a scan younger than
        ``STALE_SCAN_SECONDS`` exists, return it immediately and refresh in the
        background, so the page never blocks on a ~50-request market scan.
        """
        key = self._key(_check_class(asset_class))
        cached = self._cached_scan(key, max_age_seconds)
        if cached is not None:
            return cached
        if allow_stale:
            stale = self._cached_scan(key, STALE_SCAN_SECONDS)
            if stale is not None:
                self._refresh_in_background(asset_class)
                return stale
        with self.cache.scan_lock(key):
            cached = self._cached_scan(key, max_age_seconds)  # another thread may have just finished
            if cached is not None:
                return cached
            return self._refresh_scan(asset_class)

    def _cached_scan(self, key: tuple[str, str], max_age: float) -> ScanResult | None:
        with self.cache.lock:
            hit = self.cache.scans.get(key)
        if hit is None or time.monotonic() - hit[0] > max_age:
            return None
        res = hit[1]
        return ScanResult(res.as_of, [dict(r) for r in res.rows])  # callers may decorate rows

    def _refresh_scan(self, asset_class: str) -> ScanResult:
        infos = self._asset_infos(asset_class)
        quotes = self._quotes(asset_class, [a.symbol for a in infos])
        rows = []
        for a in infos:
            q = quotes.get(a.symbol)
            if q is None:
                continue  # no quote (halted, brand new, odd row): skip, never fatal
            rows.append({"symbol": a.symbol, "name": a.name, "exchange": a.exchange, **q,
                         "options_enabled": a.options_enabled})
        rows.sort(key=lambda r: (-r["dollar_volume"], r["symbol"]))
        result = ScanResult(datetime.now(timezone.utc), rows)
        with self.cache.lock:
            self.cache.scans[self._key(asset_class)] = (time.monotonic(), result)
        log.info("scanned %d/%d %s", len(rows), len(infos), asset_class)
        return ScanResult(result.as_of, [dict(r) for r in rows])

    def _refresh_in_background(self, asset_class: str) -> None:
        key = self._key(asset_class)
        with self.cache.lock:
            if key in self.cache.refreshing:
                return
            self.cache.refreshing.add(key)

        def run() -> None:
            try:
                with self.cache.scan_lock(key):
                    self._refresh_scan(asset_class)
            except Exception:  # background: log, the stale scan keeps serving
                log.exception("background %s scan failed", asset_class)
            finally:
                with self.cache.lock:
                    self.cache.refreshing.discard(key)

        threading.Thread(target=run, name=f"scan-{asset_class}", daemon=True).start()

    def _quotes(self, asset_class: str, symbols: Sequence[str]) -> dict[str, dict]:
        """Scan fields per symbol from snapshots (Alpaca) or recent daily bars (others)."""
        out: dict[str, dict] = {}
        client = self.data_client
        if client is not None:
            for sym, raw in client.snapshots(asset_class, symbols).items():
                row = parse_snapshot(raw)
                if row is not None:
                    out[sym] = row
        else:
            now = datetime.now(timezone.utc)
            for sym in symbols:
                try:
                    bars = self.market_data.get_bars(sym, now - timedelta(days=10), now)
                except MarketDataError as exc:
                    log.debug("no bars for %s: %s", sym, exc)
                    continue
                row = snapshot_from_bars(bars)
                if row is not None:
                    out[sym] = row
        self.cache.put_prices({s: r["price"] for s, r in out.items()})
        return out

    # =========================================================================
    # Liquidity filter
    # =========================================================================
    def liquid_symbols(self, asset_class: str, top_n: int, min_price: float | None = None,
                       require_options: bool = False) -> list[str]:
        """The ``top_n`` most traded symbols by (two-day average) dollar volume.

        ``min_price`` defaults to $5 for stocks: sub-$5 stocks are excluded
        throughout the anomalies literature (e.g. Jegadeesh & Titman 2001,
        Amihud 2002) because their returns are dominated by bid-ask bounce and
        microstructure noise. For crypto the default is no floor, because a
        coin's unit price is an arbitrary choice of denomination (DOGE at $0.20
        is not a "penny stock"); pass ``min_price`` to apply one anyway.
        """
        floor = min_price if min_price is not None else (5.0 if asset_class == "stocks" else 0.0)
        rows = self.scan(asset_class, max_age_seconds=3600)  # liquidity ranks barely move intraday
        eligible = [
            r for r in rows
            if r["price"] >= floor and r["avg_dollar_volume"] > 0
            and (not require_options or r["options_enabled"])
        ]
        eligible.sort(key=lambda r: (-r["avg_dollar_volume"], r["symbol"]))
        return [r["symbol"] for r in eligible[:max(0, int(top_n))]]

    # =========================================================================
    # Bulk daily history
    # =========================================================================
    def daily_panel(self, symbols: Iterable[str], start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
        """Adjusted daily OHLCV per symbol, read through the ``market_bars`` cache.

        Same semantics as ``IngestionService.get_bars`` (watermarks, tail
        overlap, rows shared with it) but fetched with multi-symbol requests.
        Frames are indexed by tz-aware UTC timestamps (like ``bars_to_frame``)
        with columns open, high, low, close, volume. Symbols with no bars in
        the range are omitted, so models never see empty series.
        """
        syms = list(dict.fromkeys(normalize_symbol(s) for s in symbols if s and s.strip()))
        if not syms:
            return {}
        now = datetime.now(timezone.utc)
        start, end = utc(start), min(utc(end), now)
        if end <= start:
            return {}
        fetcher = BulkBarFetcher(self.market_data, self.data_client)
        with session_scope() as session:
            repo = MarketDataRepository(session)
            # Plan: group symbols needing the same (day-rounded) range, so the
            # common case (all 500 symbols need the same tail) is one bulk fetch.
            groups: dict[tuple[str, date, date], list[tuple[str, datetime, datetime]]] = {}
            for sym in syms:
                for a, b in IngestionService._missing_ranges(repo.watermark(sym, DAILY), start, end):
                    groups.setdefault((asset_class_of(sym), a.date(), b.date()), []).append((sym, a, b))
            for (cls, _, _), members in groups.items():
                a = min(m[1] for m in members)
                b = max(m[2] for m in members)
                fetched = fetcher.fetch(cls, [m[0] for m in members], a, b, DAILY)
                for sym, _, _ in members:
                    if sym not in fetched:
                        continue  # its batch failed: no watermark, so it is retried next time
                    bars = fetched[sym]
                    repo.upsert_bars(bars)
                    repo.set_watermark(sym, DAILY, a, b)
                    # Commit per symbol, not per group: SQLite has a single writer, and a
                    # 500-symbol group in one transaction holds the write lock long enough
                    # to time out every API request that writes meanwhile.
                    session.commit()
                    if bars:
                        self.bus.publish("market.bars", {"symbol": sym, "timeframe": DAILY,
                                                         "count": len(bars), "end": b.isoformat()})
                log.info("bulk-ingested daily bars for %d %s symbols (%s..%s)", len(members), cls, a.date(), b.date())
            return _load_panel(session, syms, start, end)

    # =========================================================================
    # Prices
    # =========================================================================
    def latest_prices(self, symbols: Iterable[str], max_age_seconds: float = 5.0) -> dict[str, float]:
        """Latest trade price per symbol (mixed stocks and crypto). Unknown symbols are omitted."""
        syms = list(dict.fromkeys(normalize_symbol(s) for s in symbols if s and s.strip()))
        now = time.monotonic()
        out: dict[str, float] = {}
        with self.cache.lock:
            for s in syms:
                hit = self.cache.prices.get(s)
                if hit and now - hit[0] <= max_age_seconds:
                    out[s] = hit[1]
        missing = [s for s in syms if s not in out]
        if not missing:
            return out
        # Single-flight: when the 5 s cache expires, every open live screen
        # misses at the same moment. Without coordination each would send its
        # own request for the same symbols (a "thundering herd": N users ->
        # N identical Alpaca calls every few seconds, straight into the rate
        # limit). Instead the first thread to miss a symbol owns its fetch;
        # threads that miss it meanwhile wait for that fetch to land and read
        # the cache. The owner fetches all its symbols in one batched request.
        mine: list[str] = []
        waits: dict[str, threading.Event] = {}
        with self.cache.lock:
            for s in missing:
                ev = self.cache.price_inflight.get(s)
                if ev is None:
                    self.cache.price_inflight[s] = threading.Event()
                    mine.append(s)
                else:
                    waits[s] = ev
        try:
            fresh = self._fetch_prices(mine) if mine else {}
            self.cache.put_prices(fresh)  # before waking waiters, so they find it
        finally:
            with self.cache.lock:
                for s in mine:
                    ev = self.cache.price_inflight.pop(s, None)
                    if ev is not None:
                        ev.set()
        out.update(fresh)
        for s, ev in waits.items():
            ev.wait(timeout=PRICE_WAIT_SECONDS)
        if waits:
            with self.cache.lock:
                for s in waits:
                    hit = self.cache.prices.get(s)
                    if hit:  # just fetched by the owner (any failure simply leaves it missing)
                        out[s] = hit[1]
        return out

    def _fetch_prices(self, missing: list[str]) -> dict[str, float]:
        """One provider round-trip for ``missing`` (batched per asset class when possible)."""
        fresh: dict[str, float] = {}
        if self.data_client is not None:
            for cls in ASSET_CLASSES:
                group = [s for s in missing if asset_class_of(s) == cls]
                if group:
                    try:
                        fresh.update({s: q["price"] for s, q in self._quotes(cls, group).items()})
                    except MarketDataError as exc:
                        log.warning("latest prices failed for %d %s: %s", len(group), cls, exc)
        else:
            for s in missing:
                try:
                    price = float(self.market_data.get_latest_price(s))
                except (MarketDataError, IndexError, KeyError, ValueError) as exc:
                    log.debug("no latest price for %s: %s", s, exc)
                    continue
                if price > 0:
                    fresh[s] = price
        return {s: p for s, p in fresh.items() if s in missing}

    # =========================================================================
    # Charts
    # =========================================================================
    def history(self, symbol: str, range: str = "1M") -> list[dict]:  # noqa: A002 - API name
        """Chart points ``[{"t": iso, "price": float}]`` for 1D/1W/1M/1Y/5Y.

        1D = 5-minute bars of the latest session, 1W = hourly bars, longer
        ranges = daily closes. The live price is folded in at the end so the
        chart moves with the market instead of ending at the last full bar.
        """
        range_ = range.upper()
        if range_ not in RANGES:
            raise ValueError(f"range must be one of {', '.join(RANGES)}")
        symbol = normalize_symbol(symbol)
        timeframe, lookback = RANGES[range_]
        now = datetime.now(timezone.utc)
        if timeframe == DAILY:
            bars = IngestionService(self.settings, market_data=self.market_data).get_bars(symbol, now - lookback, now)
        elif self.synthetic:
            bars = _synthetic_intraday(self.market_data, symbol, range_, now)
        else:
            bars = self._intraday(symbol, timeframe, now - lookback, now)
            if range_ == "1D":
                bars = _latest_session(bars, asset_class_of(symbol))
        points = [{"t": b.ts.isoformat(), "price": round(b.close, 8)} for b in bars]
        return self._with_live_price(symbol, points, bars, timeframe, now)

    def _intraday(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> list[Bar]:
        """Intraday bars straight from the provider with a 60 s cache.

        Not persisted: intraday bars are only for charts, and the watermark
        scheme (which skips refetching within an hour) would freeze a 1D chart.
        """
        key = (symbol, timeframe)
        with self.cache.lock:
            hit = self.cache.intraday.get(key)
        if hit and time.monotonic() - hit[0] < INTRADAY_CACHE_SECONDS:
            return hit[1]
        try:
            bars = self.market_data.get_bars(symbol, start, end, timeframe)
        except MarketDataError as exc:
            log.warning("intraday %s bars failed for %s: %s", timeframe, symbol, exc)
            return hit[1] if hit else []
        with self.cache.lock:
            self.cache.intraday[key] = (time.monotonic(), bars)
        return bars

    def _with_live_price(self, symbol: str, points: list[dict], bars: list[Bar], timeframe: str,
                         now: datetime) -> list[dict]:
        if not bars or (self.synthetic and timeframe != DAILY):
            # Synthetic intraday paths already end where the day's bar ends;
            # there is no separate "live" trade to fold in.
            return points
        live = self.latest_prices([symbol]).get(symbol)
        if not live:
            return points
        last = bars[-1]
        if timeframe == DAILY:
            # Today's daily bar is partial: update its close to the live price.
            # Bars from earlier days are final and stay untouched.
            if _session_date(last.ts, symbol) == _session_date(now, symbol):
                points[-1] = {**points[-1], "price": round(live, 8)}
        elif now - last.ts < timedelta(hours=3) and now - last.ts > timedelta(minutes=1):
            # Session in progress (bars lag ~16 min on the free SIP feed): append
            # the live point. After the close, adding "now" would draw a flat
            # line across the night or weekend, so we don't.
            points.append({"t": now.isoformat(), "price": round(live, 8)})
        return points

    # =========================================================================
    # Model picks (written by the auto-trader model service)
    # =========================================================================
    def latest_picks(self, asset_class: str) -> dict[str, dict]:
        """``{symbol: pick}`` from the newest ``ModelRun(kind="picks")``, or ``{}``."""
        from ..autotrader.models import ModelRun  # local: autotrader imports universe

        with session_scope() as session:
            row = session.execute(
                select(ModelRun.id, ModelRun.result)
                .where(ModelRun.asset_class == _check_class(asset_class), ModelRun.kind == "picks")
                .order_by(desc(ModelRun.created_at)).limit(1)
            ).first()
            if row is None:
                return {}
            run_id = row[0]
            with self.cache.lock:
                hit = self.cache.picks.get(asset_class)
            if hit and hit[0] == run_id:
                return hit[1]
            picks = {}
            for p in (row[1] or {}).get("picks") or []:
                if isinstance(p, dict) and p.get("symbol"):
                    picks[str(p["symbol"])] = p
        with self.cache.lock:
            self.cache.picks[asset_class] = (run_id, picks)
        return picks

    # =========================================================================
    # Quote (one symbol, for the detail view)
    # =========================================================================
    def quote(self, symbol: str, range: str = "1D") -> dict:  # noqa: A002 - API name
        """``{symbol, name, price, change_pct, points, pick}``; ``LookupError`` if unpriceable."""
        symbol = normalize_symbol(symbol)
        if not symbol:
            raise LookupError("symbol is required")
        cls = asset_class_of(symbol)
        info = self.asset(symbol)
        row = None
        cached = self._cached_scan(self._key(cls), 120)
        if cached is not None:
            row = next((r for r in cached.rows if r["symbol"] == symbol), None)
        if row is None:
            row = self._quotes(cls, [symbol]).get(symbol)
        if row is None:
            raise LookupError(f"No market data for {symbol}")
        return {
            "symbol": symbol,
            "name": (info or {}).get("name") or row.get("name") or symbol,
            "asset_class": cls,
            "price": row["price"],
            "change_pct": row["change_pct"],
            "prev_close": row["prev_close"],
            "options_enabled": bool((info or {}).get("options_enabled", False)),
            "points": self.history(symbol, range),
            "pick": self.latest_picks(cls).get(symbol),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_panel(session, symbols: list[str], start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    """Bulk-read daily bars for many symbols in a few column queries.

    Column selects (not ORM objects) because a 500 x 1500-bar panel is ~750k
    rows; building ORM instances for each would take far longer than the
    query itself.
    """
    cols = (MarketBarRow.symbol, MarketBarRow.ts, MarketBarRow.open, MarketBarRow.high, MarketBarRow.low,
            MarketBarRow.close, MarketBarRow.volume)
    records: list[tuple] = []
    for i in range(0, len(symbols), 500):
        stmt = select(*cols).where(
            MarketBarRow.symbol.in_(symbols[i:i + 500]), MarketBarRow.timeframe == DAILY,
            MarketBarRow.ts >= start, MarketBarRow.ts <= end,
        )
        records.extend(session.execute(stmt).all())
    if not records:
        return {}
    df = pd.DataFrame.from_records(records, columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True)  # SQLite returns naive datetimes; everything is UTC
    out: dict[str, pd.DataFrame] = {}
    grouped = dict(tuple(df.groupby("symbol", sort=False)))
    for sym in symbols:
        g = grouped.get(sym)
        if g is None or g.empty:
            continue
        frame = g.drop(columns="symbol").set_index("ts").sort_index()
        frame.index.name = "ts"
        out[sym] = frame[~frame.index.duplicated(keep="last")].astype(float)
    return out


def _session_date(ts: datetime, symbol: str) -> date:
    """Trading-session date: New York calendar day for stocks, UTC day for crypto."""
    return ts.astimezone(ET).date() if asset_class_of(symbol) == "stocks" else ts.astimezone(timezone.utc).date()


def _latest_session(bars: list[Bar], asset_class: str) -> list[Bar]:
    """Bars of the most recent session: same NY date for stocks, last 24 h for crypto."""
    if not bars:
        return bars
    last = bars[-1].ts
    if asset_class == "crypto":
        return [b for b in bars if b.ts > last - timedelta(hours=24)]
    day = last.astimezone(ET).date()
    return [b for b in bars if b.ts.astimezone(ET).date() == day]


def _synthetic_intraday(provider: MarketDataProvider, symbol: str, range_: str, now: datetime) -> list[Bar]:
    """Deterministic intraday path for offline charts, consistent with the daily bars.

    Each day's path is a Brownian bridge from that day's open to its close
    (clipped to the day's high/low), seeded by symbol and date, so the 1D and
    1W charts agree with the 1M chart and look the same on every reload.
    """
    crypto = asset_class_of(symbol) == "crypto"
    days = provider.get_bars(symbol, now - timedelta(days=14), now)
    if not crypto:
        # The synthetic daily feed includes today's bar even before the open;
        # a session that hasn't started yet has no intraday points to draw.
        days = [d for d in days
                if datetime(d.ts.year, d.ts.month, d.ts.day, 9, 30, tzinfo=ET).astimezone(timezone.utc) <= now]
    if not days:
        return []
    # Points per day and spacing. Stock days run 9:30-16:00 ET inclusive
    # (6.5 h = 78 five-minute steps -> 79 points); crypto trades around the clock.
    if range_ == "1D":
        days = days[-1:]
        steps, step = (289, timedelta(minutes=5)) if crypto else (79, timedelta(minutes=5))
    else:
        days = days[-7:] if crypto else days[-5:]
        steps, step = (24, timedelta(hours=1)) if crypto else (14, timedelta(minutes=30))
    out: list[Bar] = []
    for d in days:
        day = d.ts.astimezone(timezone.utc).date()
        if crypto:
            t0 = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        else:
            t0 = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET).astimezone(timezone.utc)
        seed = int(hashlib.sha256(f"{symbol}:{day.isoformat()}".encode()).hexdigest()[:8], 16)
        path = _bridge(np.random.default_rng(seed), d.open, d.close, steps, d.low, d.high)
        for i, px in enumerate(path):
            ts = t0 + step * i
            if ts > now:
                break
            out.append(Bar(symbol, ts, px, px, px, px, 0.0, "5Min" if range_ == "1D" else "30Min"))
    return out


def _bridge(rng: np.random.Generator, start: float, end: float, steps: int, low: float, high: float) -> list[float]:
    """Brownian bridge in log price from ``start`` to ``end`` over ``steps`` points."""
    n = max(steps, 2)
    walk = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, 1.0, n - 1))])
    t = np.linspace(0.0, 1.0, n)
    bridge = walk - t * walk[-1]  # pinned to 0 at both ends
    span = max(np.log(high / low), 1e-6) if low > 0 and high > 0 else 0.01
    scale = span / (4.0 * max(float(np.abs(bridge).max()), 1e-9))
    log_path = np.log(start) + t * (np.log(end) - np.log(start)) + bridge * scale
    return [float(x) for x in np.clip(np.exp(log_path), min(low, start, end), max(high, start, end))]
