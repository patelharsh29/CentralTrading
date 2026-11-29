"""Deterministic synthetic market data for tests, demos, and offline dev.

Prices follow a two-regime geometric Brownian motion (a calm, slowly
trending regime and a volatile, mean-reverting one, switched by a Markov
chain). That gives the engine and models something with realistic texture
(volatility clustering, trends, drawdowns) rather than pure white noise,
while staying reproducible: the same symbol always yields the same path.

Never use this for anything you intend to trade.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import numpy as np

from ...config import Settings
from ..types import AssetClass, Bar, asset_class_for
from .base import MarketDataProvider, market_data_registry

_EPOCH = datetime(2015, 1, 1, tzinfo=timezone.utc)


def _seed(symbol: str) -> int:
    return int(hashlib.sha256(symbol.encode()).hexdigest()[:8], 16)


@market_data_registry.register("synthetic")
class SyntheticMarketData(MarketDataProvider):
    name = "synthetic"

    def __init__(self, settings: Settings | None = None) -> None:
        self._cache: dict[str, list[Bar]] = {}

    def _series(self, symbol: str) -> list[Bar]:
        if symbol in self._cache:
            return self._cache[symbol]
        rng = np.random.default_rng(_seed(symbol))
        crypto = asset_class_for(symbol) is AssetClass.CRYPTO
        step = timedelta(days=1)
        days = (datetime.now(timezone.utc) - _EPOCH).days
        mu = (0.25 if crypto else 0.09) / 252
        vols = (0.025, 0.06) if crypto else (0.010, 0.025)
        stay = (0.98, 0.93)  # regime persistence probabilities
        price = float(rng.uniform(20, 400)) * (100 if crypto else 1)
        regime = 0
        bars: list[Bar] = []
        ts = _EPOCH
        for _ in range(days):
            ts += step
            if not crypto and ts.weekday() >= 5:  # equities: skip weekends
                continue
            if rng.random() > stay[regime]:
                regime = 1 - regime
            sigma = vols[regime]
            ret = rng.normal(mu if regime == 0 else -0.5 * mu, sigma)
            open_ = price * (1 + rng.normal(0, sigma / 4))
            close = open_ * float(np.exp(ret))
            wick = abs(rng.normal(0, sigma / 2))
            high = max(open_, close) * (1 + wick)
            low = min(open_, close) * (1 - wick)
            volume = float(rng.lognormal(15 if not crypto else 10, 0.4)) * (1 + 3 * abs(ret) / sigma)
            bars.append(Bar(symbol, ts, open_, high, low, close, volume))
            price = close
        self._cache[symbol] = bars
        return bars

    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day",
                 adjustment: str = "all") -> list[Bar]:
        return [b for b in self._series(symbol) if start <= b.ts <= end]

    def get_latest_price(self, symbol: str) -> float:
        return self._series(symbol)[-1].close
