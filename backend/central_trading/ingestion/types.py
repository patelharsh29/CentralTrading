"""Provider-neutral data types for market data and news.

Every provider adapter converts its own wire format into these types at the
boundary, so nothing downstream (storage, sentiment, the engine, the API)
ever sees an Alpaca- or Alpha-Vantage-shaped dict.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class AssetClass(str, Enum):
    EQUITY = "equity"
    CRYPTO = "crypto"


def asset_class_for(symbol: str) -> AssetClass:
    """Crypto pairs use the ``BASE/QUOTE`` form (``BTC/USD``), equities don't."""
    return AssetClass.CRYPTO if "/" in symbol else AssetClass.EQUITY


KNOWN_CRYPTO = {"BTC", "ETH", "SOL", "DOGE", "LTC", "AVAX", "LINK", "UNI", "AAVE", "BCH", "DOT", "XRP", "SHIB"}


def normalize_symbol(symbol: str) -> str:
    """Uppercase, trim, and accept ``BTCUSD`` / ``BTC-USD`` as ``BTC/USD``."""
    s = symbol.strip().upper().lstrip("$").replace("-", "/")
    if "/" in s:
        return s
    for quote in ("USDT", "USDC", "USD"):
        base = s[: -len(quote)]
        if s.endswith(quote) and base in KNOWN_CRYPTO:
            return f"{base}/{quote}"
    return f"{s}/USD" if s in KNOWN_CRYPTO else s


@dataclass(frozen=True, slots=True)
class Bar:
    symbol: str
    ts: datetime  # bar open time, timezone-aware UTC
    open: float
    high: float
    low: float
    close: float
    volume: float
    timeframe: str = "1Day"


@dataclass(frozen=True, slots=True)
class TickerSentiment:
    """A provider's own per-ticker sentiment (e.g. Alpha Vantage), if any."""

    score: float  # -1 (bearish) .. +1 (bullish)
    relevance: float  # 0 .. 1


@dataclass(frozen=True, slots=True)
class NewsArticle:
    provider: str
    source: str
    url: str
    title: str
    summary: str
    published_at: datetime  # timezone-aware UTC
    tickers: tuple[str, ...]
    provider_sentiment: dict[str, TickerSentiment] = field(default_factory=dict)

    @property
    def id(self) -> str:
        # The URL is the most stable cross-provider identity for a story, so
        # the same article seen via two feeds dedupes to one row.
        key = (self.url or f"{self.source}:{self.title}").strip().lower()
        return hashlib.sha256(key.encode()).hexdigest()[:32]

    @property
    def text(self) -> str:
        return f"{self.title}. {self.summary}".strip()
