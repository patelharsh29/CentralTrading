from __future__ import annotations

from typing import NamedTuple

from .events import EventType


class ArticleScore(NamedTuple):
    article_id: str
    ticker: str
    scorer: str
    sentiment: float  # -1 .. 1
    relevance: float  # 0 .. 1
    event_type: EventType
    magnitude: float  # 0 .. 1
