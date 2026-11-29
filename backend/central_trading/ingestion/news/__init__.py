"""News providers.

``NEWS_PROVIDER`` may name one feed or a comma-separated list. A list
builds a ``CompositeNewsProvider`` that queries each feed, tolerates any
one of them failing (quota, outage, missing key), and merges duplicates
by URL - so adding a third feed later is purely a config change.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import datetime

from ...config import Settings
from ...providers import ProviderNotConfiguredError
from ..types import NewsArticle
from . import alpaca, alpha_vantage, synthetic  # noqa: F401  (registration side effect)
from .base import NewsError, NewsProvider, NewsRateLimitedError, news_registry

log = logging.getLogger(__name__)


class CompositeNewsProvider(NewsProvider):
    name = "composite"

    def __init__(self, providers: list[NewsProvider]) -> None:
        if not providers:
            raise ProviderNotConfiguredError("No news provider is configured")
        self.providers = providers

    def get_news(self, symbols: list[str], start: datetime, end: datetime, limit: int | None = None) -> list[NewsArticle]:
        merged: dict[str, NewsArticle] = {}
        errors = []
        for provider in self.providers:
            try:
                articles = provider.get_news(symbols, start, end, limit)
            except NewsError as exc:
                log.warning("news provider %s failed: %s", provider.name, exc)
                errors.append(exc)
                continue
            for a in articles:
                prev = merged.get(a.id)
                if prev is None:
                    merged[a.id] = a
                else:  # same story from two feeds: union tickers, keep any provider scores
                    merged[a.id] = replace(
                        prev,
                        tickers=tuple(dict.fromkeys(prev.tickers + a.tickers)),
                        provider_sentiment={**a.provider_sentiment, **prev.provider_sentiment},
                    )
        if not merged and errors and len(errors) == len(self.providers):
            raise errors[0]
        return sorted(merged.values(), key=lambda a: a.published_at)


def get_news_provider(settings: Settings) -> NewsProvider:
    names = [n.strip() for n in settings.news_provider.split(",") if n.strip()]
    providers = []
    for name in names:
        try:
            providers.append(news_registry.create(name, settings))
        except ProviderNotConfiguredError as exc:
            log.warning("skipping news provider %s: %s", name, exc)
    return providers[0] if len(providers) == 1 else CompositeNewsProvider(providers)


__all__ = ["CompositeNewsProvider", "NewsError", "NewsProvider", "NewsRateLimitedError", "get_news_provider"]
