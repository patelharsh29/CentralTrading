"""Repositories: the only code that knows how bars and articles are stored.

Writes are idempotent upserts keyed on natural keys, so re-running a
backfill (or receiving the same article from two feeds) never duplicates
rows. The dialect-specific ``INSERT ... ON CONFLICT`` is used because a
read-then-write upsert races under concurrent ingestion workers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import and_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from .models import ArticleTickerRow, IngestionWatermarkRow, MarketBarRow, NewsArticleRow
from .types import Bar, NewsArticle, TickerSentiment

_CHUNK = 500  # keep statements under SQLite's bound-parameter limit


def utc(dt: datetime) -> datetime:
    """SQLite drops tzinfo on read; every timestamp in the system is UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _insert(session: Session, table):
    return (pg_insert if session.get_bind().dialect.name == "postgresql" else sqlite_insert)(table)


def _upsert(session: Session, model, rows: list[dict], keys: Sequence[str], update: Sequence[str]) -> None:
    for i in range(0, len(rows), _CHUNK):
        stmt = _insert(session, model).values(rows[i : i + _CHUNK])
        if update:
            stmt = stmt.on_conflict_do_update(
                index_elements=list(keys), set_={c: getattr(stmt.excluded, c) for c in update}
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=list(keys))
        session.execute(stmt)


class MarketDataRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_bars(self, bars: Iterable[Bar]) -> int:
        rows = [
            {
                "symbol": b.symbol,
                "timeframe": b.timeframe,
                "ts": utc(b.ts),
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": b.volume,
            }
            for b in bars
        ]
        if rows:
            _upsert(
                self.session, MarketBarRow, rows,
                keys=("symbol", "timeframe", "ts"), update=("open", "high", "low", "close", "volume"),
            )
        return len(rows)

    def load_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day") -> list[Bar]:
        stmt = (
            select(MarketBarRow)
            .where(
                MarketBarRow.symbol == symbol,
                MarketBarRow.timeframe == timeframe,
                MarketBarRow.ts >= utc(start),
                MarketBarRow.ts <= utc(end),
            )
            .order_by(MarketBarRow.ts)
        )
        return [
            Bar(r.symbol, utc(r.ts), r.open, r.high, r.low, r.close, r.volume, r.timeframe)
            for r in self.session.scalars(stmt)
        ]

    # Watermarks record which ranges we've already asked the provider for,
    # so a symbol that simply has no data before its IPO isn't re-fetched
    # on every request.
    def watermark(self, symbol: str, timeframe: str) -> tuple[datetime, datetime, datetime] | None:
        row = self.session.get(IngestionWatermarkRow, (symbol, timeframe))
        if row is None:
            return None
        return utc(row.fetched_start), utc(row.fetched_end), utc(row.updated_at)

    def set_watermark(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> None:
        row = self.session.get(IngestionWatermarkRow, (symbol, timeframe))
        now = datetime.now(timezone.utc)
        if row is None:
            self.session.add(IngestionWatermarkRow(
                symbol=symbol, timeframe=timeframe, fetched_start=utc(start), fetched_end=utc(end), updated_at=now
            ))
        else:
            row.fetched_start = min(utc(row.fetched_start), utc(start))
            row.fetched_end = max(utc(row.fetched_end), utc(end))
            row.updated_at = now


class NewsRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert_articles(self, articles: Iterable[NewsArticle]) -> int:
        now = datetime.now(timezone.utc)
        rows, links = [], []
        seen: set[str] = set()
        for a in articles:
            if a.id in seen:
                continue
            seen.add(a.id)
            rows.append({
                "id": a.id,
                "provider": a.provider,
                "source": a.source[:128],
                "url": a.url,
                "title": a.title,
                "summary": a.summary,
                "published_at": utc(a.published_at),
                "tickers": list(a.tickers),
                "provider_sentiment": {t: [s.score, s.relevance] for t, s in a.provider_sentiment.items()},
                "ingested_at": now,
            })
            links += [{"article_id": a.id, "ticker": t, "published_at": utc(a.published_at)} for t in a.tickers]
        if rows:
            # First writer wins for the article body; a second feed carrying
            # the same URL only adds ticker links it didn't have.
            _upsert(self.session, NewsArticleRow, rows, keys=("id",), update=())
            _upsert(self.session, ArticleTickerRow, links, keys=("article_id", "ticker"), update=())
        return len(rows)

    def load_articles(self, ticker: str, start: datetime, end: datetime) -> list[NewsArticle]:
        stmt = (
            select(NewsArticleRow)
            .join(ArticleTickerRow, ArticleTickerRow.article_id == NewsArticleRow.id)
            .where(and_(
                ArticleTickerRow.ticker == ticker,
                ArticleTickerRow.published_at >= utc(start),
                ArticleTickerRow.published_at <= utc(end),
            ))
            .order_by(NewsArticleRow.published_at)
        )
        return [_row_to_article(r) for r in self.session.scalars(stmt)]


def _row_to_article(r: NewsArticleRow) -> NewsArticle:
    return NewsArticle(
        provider=r.provider,
        source=r.source,
        url=r.url,
        title=r.title,
        summary=r.summary or "",
        published_at=utc(r.published_at),
        tickers=tuple(r.tickers or ()),
        provider_sentiment={t: TickerSentiment(v[0], v[1]) for t, v in (r.provider_sentiment or {}).items()},
    )


def bars_to_frame(bars: Sequence[Bar]) -> pd.DataFrame:
    """Bars -> DataFrame indexed by UTC timestamp (open, high, low, close, volume)."""
    if not bars:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(
        {"open": [b.open for b in bars], "high": [b.high for b in bars], "low": [b.low for b in bars],
         "close": [b.close for b in bars], "volume": [b.volume for b in bars]},
        index=pd.DatetimeIndex([b.ts for b in bars], name="ts"),
    )
    return df[~df.index.duplicated(keep="last")].sort_index()
