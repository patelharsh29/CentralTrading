"""Alpha Vantage NEWS_SENTIMENT adapter.

Docs: https://www.alphavantage.co/documentation/#news-sentiment
Valuable because each article carries Alpha Vantage's own per-ticker
sentiment and relevance scores, which our "provider"/"hybrid" scorers use.
The free tier allows ~25 requests/day, so this feed is best for recent
news; deep history comes from the Alpaca feed (see the composite provider).
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from ...config import Settings
from ...providers import ProviderNotConfiguredError
from ..types import AssetClass, NewsArticle, TickerSentiment, asset_class_for
from .base import NewsError, NewsNotEntitledError, NewsProvider, NewsRateLimitedError, news_registry


def _to_av_ticker(symbol: str) -> str:
    return f"CRYPTO:{symbol.split('/')[0]}" if asset_class_for(symbol) is AssetClass.CRYPTO else symbol


def _from_av_ticker(ticker: str) -> str:
    return f"{ticker.split(':', 1)[1]}/USD" if ticker.startswith("CRYPTO:") else ticker


@news_registry.register("alpha_vantage")
class AlphaVantageNews(NewsProvider):
    name = "alpha_vantage"
    URL = "https://www.alphavantage.co/query"

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.alpha_vantage_api_key:
            raise ProviderNotConfiguredError("Set ALPHA_VANTAGE_API_KEY in .env")
        self._key = settings.alpha_vantage_api_key
        self._client = client or httpx.Client(timeout=30.0)

    def get_news(self, symbols: list[str], start: datetime, end: datetime, limit: int | None = None) -> list[NewsArticle]:
        articles: list[NewsArticle] = []
        # One request per symbol: AV ANDs multiple tickers together, which
        # would only return articles mentioning *all* of them.
        for symbol in symbols:
            params = {
                "function": "NEWS_SENTIMENT",
                "tickers": _to_av_ticker(symbol),
                "time_from": start.astimezone(timezone.utc).strftime("%Y%m%dT%H%M"),
                "time_to": end.astimezone(timezone.utc).strftime("%Y%m%dT%H%M"),
                "sort": "LATEST",
                "limit": min(limit or 1000, 1000),  # API maximum per request
                "apikey": self._key,
            }
            resp = self._client.get(self.URL, params=params)
            if resp.status_code >= 400:
                raise NewsError(f"Alpha Vantage HTTP {resp.status_code}")
            body = resp.json()
            if "feed" not in body:
                message = body.get("Information") or body.get("Note") or body.get("Error Message") or str(body)[:200]
                if "rate limit" in message.lower() or "frequency" in message.lower():
                    raise NewsRateLimitedError(message)
                if "premium" in message.lower():
                    raise NewsNotEntitledError("Alpha Vantage NEWS_SENTIMENT requires a premium plan for this key")
                if "No articles found" in message or "Invalid inputs" in message:
                    continue
                raise NewsError(message)
            articles.extend(self._parse(item) for item in body["feed"])
        return articles

    @staticmethod
    def _parse(item: dict) -> NewsArticle:
        sentiments = {
            _from_av_ticker(ts["ticker"]): TickerSentiment(
                score=float(ts.get("ticker_sentiment_score", 0.0)),
                relevance=float(ts.get("relevance_score", 0.0)),
            )
            for ts in item.get("ticker_sentiment", [])
        }
        published = datetime.strptime(item["time_published"][:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        return NewsArticle(
            provider="alpha_vantage",
            source=item.get("source", ""),
            url=item.get("url", ""),
            title=item.get("title", ""),
            summary=item.get("summary", "") or "",
            published_at=published,
            tickers=tuple(sentiments),
            provider_sentiment=sentiments,
        )
