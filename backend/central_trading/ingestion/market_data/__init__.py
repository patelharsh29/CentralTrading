"""Market data providers. Importing this package registers every adapter."""

from ...config import Settings
from . import alpaca, synthetic  # noqa: F401  (registration side effect)
from .base import MarketDataError, MarketDataProvider, market_data_registry


def get_market_data_provider(settings: Settings) -> MarketDataProvider:
    return market_data_registry.create(settings.market_data_provider, settings)


__all__ = ["MarketDataError", "MarketDataProvider", "get_market_data_provider", "market_data_registry"]
