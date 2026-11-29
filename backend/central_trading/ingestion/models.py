"""Tables for ingested market data and news.

``market_bars`` uses (symbol, timeframe, ts) as its primary key. That makes
re-ingestion idempotent (upserts on the key) and satisfies TimescaleDB's
rule that every unique index on a hypertable includes the time column.

News lives in two tables: ``news_articles`` holds the raw story once, and
``article_scores`` holds one row per (article, ticker, scorer). Keeping
scores separate means we can re-score history with a better model later
and compare scorers side by side without re-downloading anything.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from ..db import Base


class MarketBarRow(Base):
    __tablename__ = "market_bars"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(8), primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)


class IngestionWatermarkRow(Base):
    """The time range already requested from the provider per symbol."""

    __tablename__ = "ingestion_watermarks"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(8), primary_key=True)
    fetched_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    fetched_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class NewsArticleRow(Base):
    __tablename__ = "news_articles"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    provider: Mapped[str] = mapped_column(String(32))
    source: Mapped[str] = mapped_column(String(128))
    url: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    summary: Mapped[str] = mapped_column(Text, default="")
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    tickers: Mapped[list] = mapped_column(JSON, default=list)
    provider_sentiment: Mapped[dict] = mapped_column(JSON, default=dict)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ArticleTickerRow(Base):
    """Join table so "all news for AAPL in a date range" is an indexed query."""

    __tablename__ = "article_tickers"

    article_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(24), primary_key=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    __table_args__ = (Index("ix_article_tickers_ticker_time", "ticker", "published_at"),)


class ArticleScoreRow(Base):
    __tablename__ = "article_scores"

    article_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(24), primary_key=True)
    scorer: Mapped[str] = mapped_column(String(64), primary_key=True)
    sentiment: Mapped[float] = mapped_column(Float)  # -1 .. 1
    relevance: Mapped[float] = mapped_column(Float)  # 0 .. 1
    event_type: Mapped[str] = mapped_column(String(32))
    magnitude: Mapped[float] = mapped_column(Float, default=0.5)  # 0 .. 1, "how big is this news"
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
