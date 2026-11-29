"""Ingestion service: read-through caching of provider data into our DB.

Callers (the API, the ML trainer, the trading worker) always ask *this*
service for bars or news, never a provider directly. The service:

1. checks the watermark to see which part of the requested range we have
   already fetched,
2. fetches only the missing head/tail from the configured provider,
3. upserts it and publishes an event, then
4. answers from the database.

So the provider is hit once per new range, our own DB is the system of
record for backtests (reproducible even if a provider revises history),
and the provider behind it is whatever ``*_PROVIDER`` is configured.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from ..config import Settings, get_settings
from ..db import session_scope
from ..events import EventBus, get_event_bus
from .market_data import MarketDataProvider, get_market_data_provider
from .news import NewsError, NewsProvider, get_news_provider
from .storage import MarketDataRepository, NewsRepository, utc
from .types import Bar, NewsArticle, normalize_symbol

log = logging.getLogger(__name__)

# Re-fetch this much before the last stored bar on every tail update: the
# most recent daily bar may have been partial when we stored it, and
# providers occasionally revise the last few bars.
_TAIL_OVERLAP = timedelta(days=3)


class IngestionService:
    def __init__(
        self,
        settings: Settings | None = None,
        market_data: MarketDataProvider | None = None,
        news: NewsProvider | None = None,
        bus: EventBus | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._market_data = market_data
        self._news = news
        self._bus = bus

    # Providers are created lazily so that, e.g., the API can boot and serve
    # chat even when market data credentials are not configured yet.
    @property
    def market_data(self) -> MarketDataProvider:
        if self._market_data is None:
            self._market_data = get_market_data_provider(self.settings)
        return self._market_data

    @property
    def bus(self) -> EventBus:
        if self._bus is None:
            self._bus = get_event_bus()
        return self._bus

    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day") -> list[Bar]:
        symbol = normalize_symbol(symbol)
        now = datetime.now(timezone.utc)
        start, end = utc(start), min(utc(end), now)
        with session_scope() as session:
            repo = MarketDataRepository(session)
            for a, b in self._missing_ranges(repo.watermark(symbol, timeframe), start, end):
                bars = self.market_data.get_bars(symbol, a, b, timeframe)
                repo.upsert_bars(bars)
                repo.set_watermark(symbol, timeframe, a, b)
                log.info("ingested %d %s bars for %s (%s..%s)", len(bars), timeframe, symbol, a.date(), b.date())
                self.bus.publish("market.bars", {
                    "symbol": symbol, "timeframe": timeframe, "count": len(bars), "end": b.isoformat()
                })
            return repo.load_bars(symbol, start, end, timeframe)

    @staticmethod
    def _missing_ranges(
        watermark: tuple[datetime, datetime, datetime] | None, start: datetime, end: datetime
    ) -> list[tuple[datetime, datetime]]:
        if watermark is None:
            return [(start, end)]
        have_start, have_end, _updated = watermark
        ranges = []
        if start < have_start - timedelta(days=1):
            ranges.append((start, have_start))
        if end > have_end + timedelta(hours=1):
            ranges.append((max(start, have_end - _TAIL_OVERLAP), end))
        return ranges

    def backfill_bars(self, symbols: list[str], start: datetime, end: datetime, timeframe: str = "1Day") -> dict[str, int]:
        return {normalize_symbol(s): len(self.get_bars(s, start, end, timeframe)) for s in symbols}

    # -- news ---------------------------------------------------------------
    @property
    def news(self) -> NewsProvider:
        if self._news is None:
            self._news = get_news_provider(self.settings)
        return self._news

    def get_news(self, symbol: str, start: datetime, end: datetime) -> list[NewsArticle]:
        """Read-through like ``get_bars``; watermarks use the pseudo-timeframe "news"."""
        symbol = normalize_symbol(symbol)
        now = datetime.now(timezone.utc)
        start, end = utc(start), min(utc(end), now)
        with session_scope() as session:
            bars_repo, news_repo = MarketDataRepository(session), NewsRepository(session)
            for a, b in self._missing_ranges(bars_repo.watermark(symbol, "news"), start, end):
                try:
                    articles = self.news.get_news([symbol], a, b)
                except NewsError as exc:
                    # Quota, plan, or outage: serve what we have and don't
                    # advance the watermark, so the gap is retried later.
                    log.warning("news fetch failed for %s: %s", symbol, exc)
                    continue
                stored = news_repo.upsert_articles(articles)
                bars_repo.set_watermark(symbol, "news", a, b)
                if stored:
                    self.bus.publish("news.articles", {
                        "article_ids": [x.id for x in articles], "tickers": [symbol]
                    })
            return news_repo.load_articles(symbol, start, end)

    def ingest_news(self, symbols: list[str], start: datetime, end: datetime) -> dict[str, int]:
        return {normalize_symbol(s): len(self.get_news(s, start, end)) for s in symbols}
