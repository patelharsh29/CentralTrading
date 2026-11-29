from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from central_trading.config import Settings
from central_trading.ingestion.market_data.alpaca import AlpacaMarketData
from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ingestion.service import IngestionService
from central_trading.ingestion.types import AssetClass, asset_class_for, normalize_symbol

NOW = datetime.now(timezone.utc)


def test_symbol_normalization():
    assert normalize_symbol(" aapl ") == "AAPL"
    assert normalize_symbol("$nvda") == "NVDA"
    assert normalize_symbol("btcusd") == "BTC/USD"
    assert normalize_symbol("ETH-USD") == "ETH/USD"
    assert normalize_symbol("BTC") == "BTC/USD"
    assert asset_class_for("BTC/USD") is AssetClass.CRYPTO
    assert asset_class_for("AAPL") is AssetClass.EQUITY


def test_synthetic_is_deterministic_and_valid():
    a = SyntheticMarketData().get_bars("TEST", NOW - timedelta(days=100), NOW)
    b = SyntheticMarketData().get_bars("TEST", NOW - timedelta(days=100), NOW)
    assert a == b and len(a) > 50
    assert all(bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high for bar in a)
    assert all(bar.ts.weekday() < 5 for bar in a)  # equities trade weekdays only


class CountingProvider(SyntheticMarketData):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def get_bars(self, *args, **kwargs):
        self.calls += 1
        return super().get_bars(*args, **kwargs)


def test_read_through_cache_fetches_each_range_once():
    provider = CountingProvider()
    service = IngestionService(market_data=provider)
    start = NOW - timedelta(days=200)
    first = service.get_bars("CACHE", start, NOW)
    second = service.get_bars("CACHE", start, NOW)
    assert first == second and len(first) > 100
    assert provider.calls == 1  # second call served entirely from the DB
    service.get_bars("CACHE", start - timedelta(days=100), NOW)
    assert provider.calls == 2  # only the missing head was fetched


def test_alpaca_parses_and_paginates():
    pages = {
        None: {"bars": [{"t": "2024-01-02T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}],
               "next_page_token": "p2"},
        "p2": {"bars": [{"t": "2024-01-03T05:00:00Z", "o": 1.5, "h": 2.5, "l": 1, "c": 2, "v": 200}],
               "next_page_token": None},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["APCA-API-KEY-ID"] == "k"
        assert request.url.params["adjustment"] == "all"
        return httpx.Response(200, json=pages[request.url.params.get("page_token")])

    settings = Settings(alpaca_api_key="k", alpaca_api_secret="s")
    client = httpx.Client(base_url="https://data.test", transport=httpx.MockTransport(handler))
    bars = AlpacaMarketData(settings, client=client).get_bars("AAPL", datetime(2024, 1, 1, tzinfo=timezone.utc), NOW)
    assert [b.close for b in bars] == [1.5, 2.0]
    assert bars[0].ts.tzinfo is not None
