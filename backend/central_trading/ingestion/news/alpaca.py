"""Alpaca News API adapter (Benzinga-sourced, history back to 2015).

Docs: https://docs.alpaca.markets/reference/news-3
Same key pair as market data; generous rate limits, so this is the feed
that makes multi-year sentiment backtests possible.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import httpx

from ...config import Settings
from ...providers import ProviderNotConfiguredError
from ..types import KNOWN_CRYPTO, NewsArticle
from .base import NewsError, NewsProvider, NewsRateLimitedError, news_registry


def _to_alpaca(symbol: str) -> str:
    return symbol.replace("/", "")  # BTC/USD -> BTCUSD


def _from_alpaca(symbol: str) -> str:
    for quote in ("USDT", "USDC", "USD"):
        base = symbol[: -len(quote)]
        if symbol.endswith(quote) and base in KNOWN_CRYPTO:
            return f"{base}/{quote}"
    return symbol


@news_registry.register("alpaca")
class AlpacaNews(NewsProvider):
    name = "alpaca"
    PAGE = 50  # API maximum

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.alpaca_configured:
            raise ProviderNotConfiguredError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env")
        self._client = client or httpx.Client(base_url=settings.alpaca_data_url, timeout=30.0)
        self._client.headers.update({
            "APCA-API-KEY-ID": settings.alpaca_api_key or "",
            "APCA-API-SECRET-KEY": settings.alpaca_api_secret or "",
        })

    def get_news(self, symbols: list[str], start: datetime, end: datetime, limit: int | None = None) -> list[NewsArticle]:
        params = {
            "symbols": ",".join(_to_alpaca(s) for s in symbols),
            "start": start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": self.PAGE,
            "sort": "desc",
            "include_content": "false",
        }
        out: list[NewsArticle] = []
        while limit is None or len(out) < limit:
            body = self._get_page(params)
            out.extend(self._parse(item) for item in body.get("news", []))
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        return out if limit is None else out[:limit]

    def _get_page(self, params: dict) -> dict:
        # The free plan allows ~200 requests/minute; back off politely on 429.
        for attempt in range(6):
            resp = self._client.get("/v1beta1/news", params=params)
            if resp.status_code == 429:
                time.sleep(min(30.0, float(resp.headers.get("Retry-After", 2 ** attempt))))
                continue
            if resp.status_code >= 400:
                raise NewsError(f"Alpaca news HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()
        raise NewsRateLimitedError("Alpaca news rate limit: retries exhausted")

    @staticmethod
    def _parse(item: dict) -> NewsArticle:
        return NewsArticle(
            provider="alpaca",
            source=item.get("source", "") or "",
            url=item.get("url", "") or f"alpaca-news:{item.get('id')}",
            title=item.get("headline", "") or "",
            summary=item.get("summary", "") or "",
            published_at=datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")).astimezone(timezone.utc),
            tickers=tuple(_from_alpaca(s) for s in item.get("symbols", [])),
        )
