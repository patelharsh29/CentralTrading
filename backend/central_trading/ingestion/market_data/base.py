"""Market data provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from ...providers import ProviderRegistry
from ..types import Bar


class MarketDataError(RuntimeError):
    pass


class MarketDataProvider(ABC):
    """Historical bars + latest price for equities and crypto.

    Adapters must return bars sorted by time, timezone-aware UTC, and
    split/dividend-adjusted where the provider supports it. Adjusted prices
    matter: an unadjusted 4:1 split looks like a -75% crash to every
    indicator and model downstream.
    """

    name: str = "base"

    @abstractmethod
    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day",
                 adjustment: str = "all") -> list[Bar]:
        """``adjustment="raw"`` returns actual traded prices (needed to price options,
        whose strikes refer to real prices); the default adjusts for splits/dividends."""

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float:
        ...


market_data_registry: ProviderRegistry[MarketDataProvider] = ProviderRegistry("market data")
