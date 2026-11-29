"""Sentiment pipeline: news in, cached scores and daily features out.

    pipeline = SentimentPipeline()
    feats = pipeline.daily_features("AAPL", bars.index)   # DataFrame aligned to bars

Scores are persisted in ``article_scores`` keyed by (article, ticker,
scorer). Re-running a backtest re-uses them, and an expensive scorer such as
the LLM pays for each article exactly once.

The same pipeline also runs as a worker: it subscribes to ``news.articles``
events and scores new stories as they arrive (``run_worker``).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select

from ..config import Settings, get_settings
from ..db import session_scope
from ..ingestion.models import ArticleScoreRow
from ..ingestion.service import IngestionService
from ..ingestion.storage import upsert
from ..ingestion.types import AssetClass, NewsArticle, asset_class_for, normalize_symbol
from .events import coerce_event
from .features import CRYPTO_CUTOFF, EQUITY_CUTOFF, daily_sentiment_features
from .scorers import SentimentScorer, get_scorer
from .types import ArticleScore

log = logging.getLogger(__name__)
LOOKBACK = timedelta(days=90)  # matches features.max_age_days


class SentimentPipeline:
    def __init__(
        self, settings: Settings | None = None, ingestion: IngestionService | None = None,
        scorer: SentimentScorer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ingestion = ingestion or IngestionService(self.settings)
        self.scorer = scorer or get_scorer(self.settings)

    def score(self, articles: list[NewsArticle], ticker: str) -> list[ArticleScore]:
        """Return scores for ``articles``, computing only those not cached."""
        if not articles:
            return []
        ids = [a.id for a in articles]
        with session_scope() as session:
            rows = session.scalars(select(ArticleScoreRow).where(
                ArticleScoreRow.ticker == ticker,
                ArticleScoreRow.scorer == self.scorer.name,
                ArticleScoreRow.article_id.in_(ids),
            )).all()
            cached = {r.article_id: ArticleScore(r.article_id, r.ticker, r.scorer, r.sentiment, r.relevance,
                                                 coerce_event(r.event_type), r.magnitude) for r in rows}
            todo = [a for a in articles if a.id not in cached]
            if todo:
                fresh = self.scorer.score(todo, ticker)
                now = datetime.now(timezone.utc)
                upsert(session, ArticleScoreRow, [
                    {**s._asdict(), "event_type": s.event_type.value, "scored_at": now} for s in fresh
                ], keys=("article_id", "ticker", "scorer"),
                    update=("sentiment", "relevance", "event_type", "magnitude", "scored_at"))
                cached.update({s.article_id: s for s in fresh})
        return [cached[i] for i in ids if i in cached]

    def daily_features(self, symbol: str, index: pd.DatetimeIndex) -> pd.DataFrame:
        symbol = normalize_symbol(symbol)
        if len(index) == 0:
            return daily_sentiment_features(index, [], {})
        start = index[0].to_pydatetime() - LOOKBACK
        end = index[-1].to_pydatetime() + timedelta(days=1)
        articles = self.ingestion.get_news(symbol, start, end)
        scores = self.score(articles, symbol)
        crypto = asset_class_for(symbol) is AssetClass.CRYPTO
        return daily_sentiment_features(
            index, scores, {a.id: a.published_at for a in articles},
            cutoff_offset=CRYPTO_CUTOFF if crypto else EQUITY_CUTOFF,
        )

    def latest_snapshot(self, symbol: str, days: int = 14) -> dict:
        """Compact summary used by the chat assistant's market context."""
        symbol = normalize_symbol(symbol)
        end = datetime.now(timezone.utc)
        articles = self.ingestion.get_news(symbol, end - timedelta(days=days), end)
        scores = {s.article_id: s for s in self.score(articles, symbol)}
        index = pd.DatetimeIndex([pd.Timestamp(end.date(), tz="UTC")])
        feats = daily_sentiment_features(index, list(scores.values()), {a.id: a.published_at for a in articles},
                                         cutoff_offset=timedelta(hours=23, minutes=59))
        recent = sorted(articles, key=lambda a: a.published_at, reverse=True)[:5]
        return {
            "symbol": symbol,
            "sentiment": round(float(feats["sent_score"].iloc[0]), 3),
            "attention": round(float(feats["sent_attention"].iloc[0]), 3),
            "articles": len(articles),
            "headlines": [
                {"title": a.title, "source": a.source, "published_at": a.published_at.isoformat(),
                 "sentiment": round(scores[a.id].sentiment, 2) if a.id in scores else None,
                 "event": scores[a.id].event_type.value if a.id in scores else None, "url": a.url}
                for a in recent
            ],
        }

    def run_worker(self) -> None:  # pragma: no cover - long-running process
        from ..events import get_event_bus

        def handle(event: dict) -> None:
            for ticker in event.get("tickers", []):
                end = datetime.now(timezone.utc)
                self.score(self.ingestion.get_news(ticker, end - timedelta(days=2), end), ticker)

        get_event_bus().consume("news.articles", "sentiment-scorer", handle)
