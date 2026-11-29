"""News provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from ...providers import ProviderRegistry
from ..types import NewsArticle


class NewsError(RuntimeError):
    pass


class NewsRateLimitedError(NewsError):
    """Provider quota exhausted; callers fall back to other feeds / cached data."""


class NewsNotEntitledError(NewsError):
    """The account's plan doesn't include this endpoint."""


class NewsProvider(ABC):
    name: str = "base"

    @abstractmethod
    def get_news(self, symbols: list[str], start: datetime, end: datetime, limit: int = 1000) -> list[NewsArticle]:
        """Articles mentioning any of ``symbols`` published in [start, end]."""


news_registry: ProviderRegistry[NewsProvider] = ProviderRegistry("news")
