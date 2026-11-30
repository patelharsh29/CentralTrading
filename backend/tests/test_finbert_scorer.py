"""FinBERT scorer: maps model probabilities onto ArticleScore, and degrades gracefully.

The real model (~440 MB) isn't downloaded in tests; ``finbert_sentiment`` is
stubbed, which is what the scorer depends on.
"""

from __future__ import annotations

from datetime import datetime, timezone

from central_trading.ingestion.types import NewsArticle
from central_trading.sentiment import scorers


def _article(title: str) -> NewsArticle:
    return NewsArticle(provider="test", source="wire", url=f"https://example.com/{title[:12]}", title=title,
                       summary="", published_at=datetime(2026, 11, 2, tzinfo=timezone.utc), tickers=("AAPL",))


def test_uses_model_sentiment_and_keeps_lexicon_events(monkeypatch):
    monkeypatch.setattr(scorers, "finbert_sentiment", lambda texts, **kw: [0.8, -0.6][: len(texts)])
    out = scorers.FinBertScorer().score([_article("Apple beats earnings estimates"),
                                         _article("Apple faces lawsuit over patents")], "AAPL")
    assert [round(s.sentiment, 2) for s in out] == [0.8, -0.6]
    assert all(s.scorer == "finbert-v1" for s in out)
    assert out[0].magnitude >= 0.8 and out[0].event_type is not None


def test_falls_back_to_hybrid_when_model_unavailable(monkeypatch):
    def boom(texts, **kw):
        raise ImportError("no transformers")

    monkeypatch.setattr(scorers, "finbert_sentiment", boom)
    out = scorers.FinBertScorer().score([_article("Apple beats earnings estimates")], "AAPL")
    assert len(out) == 1 and out[0].scorer == "hybrid-v1"


def test_registered_under_finbert():
    assert "finbert" in scorers.scorer_registry.available()
