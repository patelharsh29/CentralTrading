"""Alpaca Market Data API v2 adapter (stocks) and v1beta3 (crypto).

Docs: https://docs.alpaca.markets/reference/stockbars
Uses the same key pair as trading. Bars are requested split/dividend
adjusted (``adjustment=all``). On the free plan the SIP feed (all US
exchanges) is available for data older than 15 minutes; if the account
can't use SIP we fall back to IEX automatically.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from ...config import Settings
from ...providers import ProviderNotConfiguredError
from ..types import AssetClass, Bar, asset_class_for
from .base import MarketDataError, MarketDataProvider, market_data_registry

_TIMEFRAMES = {"1Day", "1Hour", "15Min", "5Min", "1Min"}


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


@market_data_registry.register("alpaca")
class AlpacaMarketData(MarketDataProvider):
    name = "alpaca"

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        if not settings.alpaca_configured:
            raise ProviderNotConfiguredError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env")
        self._feed = settings.alpaca_data_feed
        self._client = client or httpx.Client(base_url=settings.alpaca_data_url, timeout=30.0)
        self._client.headers.update({
            "APCA-API-KEY-ID": settings.alpaca_api_key or "",
            "APCA-API-SECRET-KEY": settings.alpaca_api_secret or "",
        })

    # -- bars -------------------------------------------------------------
    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day",
                 adjustment: str = "all") -> list[Bar]:
        if timeframe not in _TIMEFRAMES:
            raise MarketDataError(f"Unsupported timeframe {timeframe}")
        # SIP data must be >15 min old on the free plan.
        end = min(end, datetime.now(timezone.utc) - timedelta(minutes=16))
        if asset_class_for(symbol) is AssetClass.CRYPTO:
            return self._crypto_bars(symbol, start, end, timeframe)
        return self._stock_bars(symbol, start, end, timeframe, adjustment)

    def _stock_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str, adjustment: str = "all") -> list[Bar]:
        params = {
            "timeframe": timeframe,
            "start": _iso(start),
            "end": _iso(end),
            "adjustment": adjustment,
            "limit": 10000,
            "feed": self._feed,
        }
        try:
            raw = self._paginate(f"/v2/stocks/{symbol}/bars", params, key="bars")
        except MarketDataError as exc:
            if self._feed != "iex" and "403" in str(exc):
                self._feed = params["feed"] = "iex"
                raw = self._paginate(f"/v2/stocks/{symbol}/bars", params, key="bars")
            else:
                raise
        return [self._to_bar(symbol, b, timeframe) for b in raw]

    def _crypto_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str) -> list[Bar]:
        params = {"symbols": symbol, "timeframe": timeframe, "start": _iso(start), "end": _iso(end), "limit": 10000}
        raw = self._paginate("/v1beta3/crypto/us/bars", params, key="bars", symbol=symbol)
        return [self._to_bar(symbol, b, timeframe) for b in raw]

    def _paginate(self, path: str, params: dict, key: str, symbol: str | None = None) -> list[dict]:
        out: list[dict] = []
        params = dict(params)
        while True:
            resp = self._client.get(path, params=params)
            if resp.status_code >= 400:
                raise MarketDataError(f"Alpaca {resp.status_code} on {path}: {resp.text[:200]}")
            body = resp.json()
            chunk = body.get(key) or []
            if symbol is not None and isinstance(chunk, dict):  # crypto: keyed by symbol
                chunk = chunk.get(symbol, [])
            out.extend(chunk)
            token = body.get("next_page_token")
            if not token:
                return out
            params["page_token"] = token

    @staticmethod
    def _to_bar(symbol: str, b: dict, timeframe: str) -> Bar:
        return Bar(
            symbol=symbol,
            ts=_parse_ts(b["t"]),
            open=float(b["o"]),
            high=float(b["h"]),
            low=float(b["l"]),
            close=float(b["c"]),
            volume=float(b.get("v", 0.0)),
            timeframe=timeframe,
        )

    # -- latest -------------------------------------------------------------
    def get_latest_price(self, symbol: str) -> float:
        if asset_class_for(symbol) is AssetClass.CRYPTO:
            resp = self._client.get("/v1beta3/crypto/us/latest/trades", params={"symbols": symbol})
            self._raise_for(resp)
            return float(resp.json()["trades"][symbol]["p"])
        resp = self._client.get(f"/v2/stocks/{symbol}/trades/latest", params={"feed": "iex"})
        self._raise_for(resp)
        return float(resp.json()["trade"]["p"])

    @staticmethod
    def _raise_for(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise MarketDataError(f"Alpaca {resp.status_code}: {resp.text[:200]}")
