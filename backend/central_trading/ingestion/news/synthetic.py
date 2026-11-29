"""Deterministic fake headlines for tests and offline demos."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from ...config import Settings
from ..types import NewsArticle
from .base import NewsProvider, news_registry

_TEMPLATES = (
    ("{s} beats earnings expectations, raises full-year guidance", 0.7),
    ("{s} shares fall after weak quarterly revenue and guidance cut", -0.7),
    ("Analyst upgrades {s} to buy, citing strong demand", 0.5),
    ("{s} faces lawsuit over alleged patent infringement", -0.5),
    ("{s} unveils new product line at annual event", 0.3),
    ("{s} CEO steps down unexpectedly amid investigation", -0.6),
    ("{s} announces share buyback and dividend increase", 0.5),
    ("{s} trading flat as markets await Fed decision", 0.0),
)


@news_registry.register("synthetic")
class SyntheticNews(NewsProvider):
    name = "synthetic"

    def __init__(self, settings: Settings | None = None) -> None:
        pass

    def get_news(self, symbols: list[str], start: datetime, end: datetime, limit: int | None = None) -> list[NewsArticle]:
        out: list[NewsArticle] = []
        for symbol in symbols:
            day = start.astimezone(timezone.utc).replace(hour=14, minute=0, second=0, microsecond=0)
            while day <= end and (limit is None or len(out) < limit):
                h = int(hashlib.sha256(f"{symbol}{day.date()}".encode()).hexdigest()[:8], 16)
                if h % 3 == 0:  # roughly one story every three days
                    title, _ = _TEMPLATES[h % len(_TEMPLATES)]
                    out.append(NewsArticle(
                        provider="synthetic", source="Synthetic Wire",
                        url=f"https://synthetic.example/{symbol}/{day.date()}",
                        title=title.format(s=symbol), summary="", published_at=day, tickers=(symbol,),
                    ))
                day += timedelta(days=1)
        return out
