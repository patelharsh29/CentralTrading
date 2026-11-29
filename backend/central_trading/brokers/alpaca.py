"""Alpaca Trading API v2 (stocks + crypto; paper or live by base URL).

Docs: https://docs.alpaca.markets/reference/postorder
"""

from __future__ import annotations

import httpx

from ..ingestion.types import AssetClass, KNOWN_CRYPTO, asset_class_for
from .base import Account, BrokerError, BrokerProvider, OrderRequest, OrderResult, Position

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"


def _from_alpaca_symbol(symbol: str) -> str:
    for quote in ("USDT", "USDC", "USD"):
        base = symbol[: -len(quote)]
        if symbol.endswith(quote) and base in KNOWN_CRYPTO:
            return f"{base}/{quote}"
    return symbol


class AlpacaBroker(BrokerProvider):
    name = "alpaca"

    def __init__(self, api_key: str, api_secret: str, paper: bool = True, base_url: str | None = None,
                 client: httpx.Client | None = None) -> None:
        self.is_paper = paper
        self._client = client or httpx.Client(base_url=(base_url or (PAPER_URL if paper else LIVE_URL)).removesuffix("/v2"),
                                              timeout=20.0)
        self._client.headers.update({"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": api_secret})

    def _get(self, path: str):
        resp = self._client.get(path)
        if resp.status_code >= 400:
            raise BrokerError(f"Alpaca {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def get_account(self) -> Account:
        a = self._get("/v2/account")
        return Account(float(a["equity"]), float(a["cash"]), float(a["buying_power"]), a.get("currency", "USD"), a.get("status", ""))

    def get_positions(self) -> list[Position]:
        return [
            Position(_from_alpaca_symbol(p["symbol"]), float(p["qty"]), float(p["avg_entry_price"]),
                     float(p["market_value"]), float(p["unrealized_pl"]))
            for p in self._get("/v2/positions")
        ]

    def submit_order(self, order: OrderRequest) -> OrderResult:
        crypto = asset_class_for(order.symbol) is AssetClass.CRYPTO
        body = {
            "symbol": order.symbol, "qty": f"{order.qty:.6f}".rstrip("0").rstrip("."), "side": order.side,
            "type": "market",
            # Fractional equity orders must be DAY; crypto trades 24/7 and uses GTC.
            "time_in_force": "gtc" if crypto else "day",
        }
        resp = self._client.post("/v2/orders", json=body)
        if resp.status_code >= 400:
            raise BrokerError(f"Alpaca rejected {order.side} {order.symbol}: {resp.text[:200]}")
        o = resp.json()
        avg = o.get("filled_avg_price")
        return OrderResult(o["id"], o["status"], float(o.get("filled_qty") or 0), float(avg) if avg else None)
