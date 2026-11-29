from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from central_trading.config import Settings
from central_trading.events import InMemoryBus
from central_trading.ingestion.news import CompositeNewsProvider
from central_trading.ingestion.news.alpha_vantage import AlphaVantageNews
from central_trading.ingestion.news.base import NewsProvider, NewsRateLimitedError
from central_trading.ingestion.news.synthetic import SyntheticNews
from central_trading.ingestion.service import IngestionService
from central_trading.ingestion.types import NewsArticle

NOW = datetime.now(timezone.utc)

AV_FEED = {
    "feed": [{
        "title": "Apple beats on earnings",
        "url": "https://news.example/apple-beats",
        "time_published": "20241031T203000",
        "summary": "Revenue topped estimates.",
        "source": "Example Wire",
        "ticker_sentiment": [
            {"ticker": "AAPL", "relevance_score": "0.91", "ticker_sentiment_score": "0.42"},
            {"ticker": "CRYPTO:BTC", "relevance_score": "0.10", "ticker_sentiment_score": "0.01"},
        ],
    }]
}


def test_alpha_vantage_parses_provider_sentiment():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=AV_FEED)))
    articles = AlphaVantageNews(Settings(alpha_vantage_api_key="k"), client=client).get_news(
        ["AAPL"], NOW - timedelta(days=30), NOW
    )
    (a,) = articles
    assert a.tickers == ("AAPL", "BTC/USD")
    assert a.provider_sentiment["AAPL"].score == 0.42
    assert a.published_at.tzinfo is not None


def test_alpha_vantage_rate_limit_is_typed():
    body = {"Information": "We have detected your API key... our standard API rate limit is 25 requests per day."}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    provider = AlphaVantageNews(Settings(alpha_vantage_api_key="k"), client=client)
    try:
        provider.get_news(["AAPL"], NOW - timedelta(days=1), NOW)
    except NewsRateLimitedError:
        pass
    else:
        raise AssertionError("expected NewsRateLimitedError")


class _Failing(NewsProvider):
    name = "failing"

    def get_news(self, *args, **kwargs):
        raise NewsRateLimitedError("quota")


def test_composite_survives_a_failing_feed_and_dedupes():
    article = NewsArticle("x", "src", "https://same/url", "t", "", NOW, ("AAPL",))
    dup = NewsArticle("y", "src", "https://same/url", "t", "", NOW, ("MSFT",))

    class _Static(NewsProvider):
        def __init__(self, items):
            self.items = items

        def get_news(self, *args, **kwargs):
            return self.items

    merged = CompositeNewsProvider([_Failing(), _Static([article]), _Static([dup])]).get_news(["AAPL"], NOW, NOW)
    assert len(merged) == 1 and set(merged[0].tickers) == {"AAPL", "MSFT"}


def test_news_read_through_publishes_events():
    bus = InMemoryBus()
    service = IngestionService(news=SyntheticNews(), bus=bus)
    articles = service.get_news("NEWSY", NOW - timedelta(days=60), NOW)
    assert articles and all(a.tickers == ("NEWSY",) for a in articles)
    assert any(topic == "news.articles" for topic, _ in bus.history)
    assert service.get_news("NEWSY", NOW - timedelta(days=60), NOW) == articles


class _Paged(NewsProvider):
    """Serves one article per day, like a feed with deep history."""

    def __init__(self):
        self.windows = []

    def get_news(self, symbols, start, end, limit=None):
        self.windows.append((start, end))
        day, out = start, []
        while day < end:
            out.append(NewsArticle("p", "s", f"https://deep/{symbols[0]}/{day.date()}", "t", "", day, tuple(symbols)))
            day += timedelta(days=1)
        return out


def test_long_history_is_fetched_completely_in_windows():
    provider = _Paged()
    service = IngestionService(news=provider, bus=InMemoryBus())
    start = NOW - timedelta(days=800)
    articles = service.get_news("DEEP", start, NOW)
    assert len(articles) >= 795  # every day of the 800-day range, not a capped first page
    assert len(provider.windows) >= 9  # fetched in 90-day windows
    assert provider.windows[0][1] >= NOW - timedelta(minutes=1)  # newest window first
