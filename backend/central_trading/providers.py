"""Provider registry: the mechanism that keeps every integration swappable.

Each capability (market data, news, LLM, broker, payments, banking, sentiment
scoring) defines an abstract base class and one ``ProviderRegistry``. Concrete
adapters register themselves under a short name::

    market_data_registry = ProviderRegistry[MarketDataProvider]("market data")

    @market_data_registry.register("alpaca")
    class AlpacaMarketData(MarketDataProvider): ...

and the rest of the system asks for "whatever MARKET_DATA_PROVIDER says"::

    provider = market_data_registry.create(settings.market_data_provider, settings)

Adding a provider later (Polygon, IBKR, a bigger LLM, a self-hosted model)
means writing one adapter class and setting one env var. No caller changes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")


class ProviderNotFoundError(LookupError):
    """Raised when config names a provider that was never registered."""


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider is selected but its credentials are missing.

    Callers turn this into a clear "add X to .env" message instead of a
    stack trace deep inside an HTTP client.
    """


class ProviderRegistry(Generic[T]):
    def __init__(self, capability: str) -> None:
        self.capability = capability
        self._factories: dict[str, Callable[..., T]] = {}

    def register(self, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorator(factory: Callable[..., T]) -> Callable[..., T]:
            key = name.lower()
            if key in self._factories:
                raise ValueError(f"{self.capability} provider '{name}' registered twice")
            self._factories[key] = factory
            return factory

        return decorator

    def create(self, name: str, *args, **kwargs) -> T:
        key = (name or "").strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            raise ProviderNotFoundError(
                f"No {self.capability} provider named '{name}'. "
                f"Available: {', '.join(sorted(self._factories)) or 'none'}"
            )
        return factory(*args, **kwargs)

    def available(self) -> list[str]:
        return sorted(self._factories)
