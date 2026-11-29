from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from central_trading.ingestion.news.synthetic import SyntheticNews
from central_trading.ingestion.service import IngestionService
from central_trading.ingestion.types import NewsArticle, TickerSentiment
from central_trading.sentiment.events import EventType, classify_event
from central_trading.sentiment.features import daily_sentiment_features
from central_trading.sentiment.lexicon import score_text
from central_trading.sentiment.pipeline import SentimentPipeline
from central_trading.sentiment.scorers import HybridScorer, LexiconScorer
from central_trading.sentiment.types import ArticleScore


def test_lexicon_tone_and_negation():
    assert score_text("Apple beats estimates and raises guidance on record demand").sentiment > 0.5
    assert score_text("Shares plunge after weak results and a guidance cut").sentiment < -0.5
    assert score_text("Results were not strong").sentiment < 0  # negated positive
    # Finance-neutral words that generic dictionaries mark negative:
    assert score_text("The company reported tax liability and cost of revenue").sentiment == 0


@pytest.mark.parametrize("headline,event", [
    ("NVIDIA beats Q3 earnings estimates", EventType.EARNINGS),
    ("Microsoft raises full-year guidance", EventType.GUIDANCE),
    ("Pfizer to acquire Seagen in $43B deal", EventType.MERGER_ACQUISITION),
    ("Apple sued over App Store antitrust practices", EventType.LEGAL_REGULATORY),
    ("Goldman upgrades Tesla to buy", EventType.ANALYST),
    ("Meta announces $50B buyback", EventType.CAPITAL_RETURN),
    ("Stocks wait on the weather", EventType.OTHER),
])
def test_event_classification(headline, event):
    assert classify_event(headline) is event


def test_hybrid_blends_provider_scores():
    now = datetime.now(timezone.utc)
    a = NewsArticle("alpha_vantage", "w", "u", "Apple beats estimates", "", now, ("AAPL",),
                    {"AAPL": TickerSentiment(-0.35, 1.0)})
    lex = LexiconScorer().score_one(a, "AAPL").sentiment
    hybrid = HybridScorer().score_one(a, "AAPL").sentiment
    assert hybrid == pytest.approx(0.5 * (lex - 1.0))


def _score(article_id: str, sentiment: float, event=EventType.OTHER) -> ArticleScore:
    return ArticleScore(article_id, "X", "test", sentiment, 1.0, event, 1.0)


def test_features_have_no_look_ahead():
    # Equity bars are stamped at midnight ET (05:00 UTC in winter); close is +16h.
    index = pd.DatetimeIndex(["2024-01-08 05:00", "2024-01-09 05:00"], tz="UTC")
    after_close_day1 = datetime(2024, 1, 8, 22, 0, tzinfo=timezone.utc)  # 17:00 ET, after the close
    feats = daily_sentiment_features(index, [_score("a", 1.0)], {"a": after_close_day1})
    assert feats["sent_score"].iloc[0] == 0.0  # not visible on the day it was published
    assert feats["sent_score"].iloc[1] > 0.0  # visible the next day
    assert feats["news_count"].tolist() == [0.0, 1.0]


def test_decay_respects_event_half_life():
    index = pd.date_range("2024-01-01 05:00", periods=30, freq="D", tz="UTC")
    t0 = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    earnings = daily_sentiment_features(index, [_score("e", 1.0, EventType.EARNINGS)], {"e": t0})["sent_score"]
    analyst = daily_sentiment_features(index, [_score("n", 1.0, EventType.ANALYST)], {"n": t0})["sent_score"]
    assert earnings.is_monotonic_decreasing and analyst.is_monotonic_decreasing
    assert earnings.iloc[-1] > analyst.iloc[-1]  # earnings news persists longer (PEAD)


class CountingScorer(LexiconScorer):
    name = "counting-v1"

    def __init__(self):
        self.calls = 0

    def score(self, articles, ticker):
        self.calls += 1
        return super().score(articles, ticker)


def test_pipeline_caches_scores():
    scorer = CountingScorer()
    pipe = SentimentPipeline(ingestion=IngestionService(news=SyntheticNews()), scorer=scorer)
    index = pd.date_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=40, freq="B")
    first = pipe.daily_features("SENTX", index)
    second = pipe.daily_features("SENTX", index)
    assert scorer.calls == 1  # second run is served from article_scores
    pd.testing.assert_frame_equal(first, second)
    assert (first["news_count"] > 0).any()
