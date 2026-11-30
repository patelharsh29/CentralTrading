"""Alpaca options API: contracts, chain snapshots (quotes, greeks, IV),
multi-leg orders, and option positions.

Docs (Alpaca, 2024-2026):

* Contracts      ``GET  {trading}/v2/options/contracts``
                 https://docs.alpaca.markets/reference/get-options-contracts
* Chain          ``GET  {data}/v1beta1/options/snapshots/{underlying}``
                 https://docs.alpaca.markets/reference/optionchain
* Snapshots      ``GET  {data}/v1beta1/options/snapshots?symbols=...``
* Orders         ``POST {trading}/v2/orders`` with ``order_class: "mleg"``
                 https://docs.alpaca.markets/docs/options-level-3-trading
* Positions      ``GET  {trading}/v2/positions`` (``asset_class == "us_option"``)
* Account level  ``GET  {trading}/v2/account`` -> ``options_trading_level``
                 (1 covered calls / cash-secured puts, 2 buy calls and puts,
                 3 spreads).

Design notes:

* **Wire format stops here.** Everything is converted into ``OptionQuote`` /
  plain dicts at this boundary, the same rule ``ingestion/types.py`` applies
  to bars and news, so nothing downstream sees Alpaca-shaped JSON.
* **Greeks are filled in when the feed lacks them.** Alpaca's free
  "indicative" feed often omits greeks/IV for illiquid strikes. We back the
  implied volatility out of the quote mid with Black-Scholes-Merton and
  compute the greeks ourselves (``options/pricing.py``; Hull ch. 19), and
  mark the source as ``"model"`` so the UI can say so.
* **Limit orders only.** Option bid/ask spreads are wide relative to the
  price (often 5-20% of premium for single names), so a market order can
  give away most of a trade's edge in one fill (Natenberg ch. 4; Sinclair,
  *Positional Option Trading*, on execution costs). Every order here is a
  DAY limit order at a net price.
* **Net-price sign follows Alpaca:** for a multi-leg order a positive
  ``limit_price`` is a net debit (you pay), a negative one is a net credit
  (you receive).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from typing import Literal

import httpx

from ..config import Settings
from ..providers import ProviderNotConfiguredError
from .pricing import greeks, implied_vol, parse_occ

Side = Literal["buy", "sell"]
Intent = Literal["buy_to_open", "sell_to_open", "buy_to_close", "sell_to_close"]

# The free plan serves the "indicative" options feed (derived from OPRA,
# 15-minute delayed); "opra" needs a paid subscription. We try what we're
# told and fall back to indicative on a 403, like the stock feed does.
DEFAULT_FEED = "indicative"
SNAPSHOT_BATCH = 100  # symbols per /options/snapshots request (Alpaca's documented maximum)
CHAIN_PAGE = 1000  # chain endpoint page size limit


class OptionsAPIError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _f(value) -> float | None:
    """Float or None for missing / non-finite / non-numeric values."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass(frozen=True)
class OptionQuote:
    """One contract's latest market: quote, last trade, implied vol and greeks."""

    symbol: str  # OCC, e.g. SPY260116P00500000
    underlying: str
    expiry: date
    kind: str  # "C" | "P"
    strike: float
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None  # per calendar day, per share
    vega: float | None = None  # per 1 vol point, per share
    greeks_source: str = "none"  # alpaca | model | none

    @property
    def mid(self) -> float | None:
        """Quote midpoint; the last trade only if there is no two-sided quote."""
        if self.bid is not None and self.ask is not None and self.ask > 0 and self.ask >= self.bid:
            return (self.bid + self.ask) / 2.0
        return self.last if self.last and self.last > 0 else None

    @property
    def spread_pct(self) -> float | None:
        m = self.mid
        if m and self.bid is not None and self.ask is not None and m > 0:
            return (self.ask - self.bid) / m
        return None

    def dte(self, today: date) -> int:
        return (self.expiry - today).days

    def to_dict(self, today: date | None = None) -> dict:
        d = asdict(self)
        d["expiry"] = self.expiry.isoformat()
        d["mid"] = None if self.mid is None else round(self.mid, 4)
        for k in ("iv", "delta", "gamma", "theta", "vega"):
            if d[k] is not None:
                d[k] = round(d[k], 4)
        if today is not None:
            d["dte"] = self.dte(today)
        return d


def quote_from_snapshot(symbol: str, snap: dict) -> OptionQuote:
    """Alpaca snapshot JSON -> ``OptionQuote`` (contract terms parsed from the OCC symbol)."""
    underlying, expiry, kind, strike = parse_occ(symbol)
    q, t, g = snap.get("latestQuote") or {}, snap.get("latestTrade") or {}, snap.get("greeks") or {}
    bid, ask = _f(q.get("bp")), _f(q.get("ap"))
    iv = _f(snap.get("impliedVolatility"))
    has_greeks = g and _f(g.get("delta")) is not None
    return OptionQuote(
        symbol=symbol, underlying=underlying, expiry=expiry, kind=kind, strike=strike,
        # A zero bid is real information (nobody will buy it); a zero ask is not a market.
        bid=bid if bid is not None and bid >= 0 else None, ask=ask if ask and ask > 0 else None,
        last=_f(t.get("p")), iv=iv if iv and iv > 0 else None,
        delta=_f(g.get("delta")), gamma=_f(g.get("gamma")), theta=_f(g.get("theta")), vega=_f(g.get("vega")),
        greeks_source="alpaca" if has_greeks else "none",
    )


def with_model_greeks(quote: OptionQuote, spot: float, r: float, q: float, today: date) -> OptionQuote:
    """Fill a missing IV (from the mid) and missing greeks (from the IV) with BSM.

    European BSM is a close approximation for the short-dated options we look
    at; early exercise matters mainly for deep in-the-money puts (Hull ch. 15).
    """
    T = max(quote.dte(today), 0) / 365.0
    iv = quote.iv
    if iv is None and quote.mid and T > 0:
        solved = implied_vol(quote.mid, spot, quote.strike, T, r, q, quote.kind)
        iv = solved if math.isfinite(solved) else None
    if quote.delta is not None and iv is not None:
        return replace(quote, iv=iv)
    if iv is None or T <= 0:
        return replace(quote, iv=iv)
    g = greeks(spot, quote.strike, T, r, q, iv, quote.kind)
    return replace(quote, iv=iv, delta=g["delta"], gamma=g["gamma"], theta=g["theta"], vega=g["vega"],
                   greeks_source="model")


@dataclass(frozen=True)
class OrderLeg:
    symbol: str
    side: Side
    ratio_qty: int
    position_intent: Intent


def order_body(legs: list[OrderLeg], qty: int, limit_price: float, client_order_id: str | None = None) -> dict:
    """Alpaca order JSON. One leg -> a simple option order; 2-4 legs -> ``mleg``.

    Alpaca's multi-leg orders are all-or-nothing at a single *net* price, which
    is what makes a spread defined-risk from the moment it fills: you can never
    be left holding the short leg without its protective long leg.
    """
    if not 1 <= len(legs) <= 4:
        raise ValueError("an option order has 1 to 4 legs")
    if qty < 1:
        raise ValueError("quantity must be at least 1 contract")
    price = f"{round(limit_price, 2):.2f}"
    if len(legs) == 1:
        leg = legs[0]
        body = {"symbol": leg.symbol, "qty": str(qty * leg.ratio_qty), "side": leg.side, "type": "limit",
                "limit_price": f"{abs(round(limit_price, 2)):.2f}",  # single-leg prices are always positive
                "time_in_force": "day", "position_intent": leg.position_intent}
    else:
        body = {"order_class": "mleg", "qty": str(qty), "type": "limit", "limit_price": price, "time_in_force": "day",
                "legs": [{"symbol": l.symbol, "ratio_qty": str(l.ratio_qty), "side": l.side,
                          "position_intent": l.position_intent} for l in legs]}
    if client_order_id:
        body["client_order_id"] = client_order_id
    return body


class AlpacaOptionsClient:
    """Thin, typed wrapper over Alpaca's options endpoints.

    ``client`` carries the API-key headers. Data and trading live on different
    hosts, so every call uses an absolute URL; httpx ignores ``base_url`` for
    absolute URLs, which lets one authenticated client (and, in tests, one
    ``httpx.MockTransport``) serve both.
    """

    def __init__(self, client: httpx.Client, *, trading_url: str, data_url: str, feed: str = DEFAULT_FEED) -> None:
        self._client = client
        self.trading_url = trading_url.rstrip("/").removesuffix("/v2")
        self.data_url = data_url.rstrip("/")
        self.feed = feed
        self.is_paper = "paper" in self.trading_url

    # -- construction --------------------------------------------------------
    @classmethod
    def from_keys(cls, api_key: str, api_secret: str, *, trading_url: str, data_url: str, feed: str = DEFAULT_FEED,
                  transport: httpx.BaseTransport | None = None) -> "AlpacaOptionsClient":
        client = httpx.Client(timeout=30.0, transport=transport,
                              headers={"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": api_secret})
        return cls(client, trading_url=trading_url, data_url=data_url, feed=feed)

    @classmethod
    def for_market_data(cls, settings: Settings, transport: httpx.BaseTransport | None = None) -> "AlpacaOptionsClient":
        """Platform keys from .env: used for read-only chain data (scanner, outlook)."""
        if not settings.alpaca_configured:
            raise ProviderNotConfiguredError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env for option chains")
        return cls.from_keys(settings.alpaca_api_key or "", settings.alpaca_api_secret or "",
                             trading_url=settings.alpaca_trading_url, data_url=settings.alpaca_data_url,
                             transport=transport)

    @classmethod
    def for_broker(cls, broker, data_url: str) -> "AlpacaOptionsClient":
        """Reuse the user's resolved ``AlpacaBroker`` session (its keys and account).

        ``brokers.broker_for_user`` is the single place that decides which
        account a user trades in and decrypts their keys. Reusing its HTTP
        session, rather than decrypting the credentials a second time here,
        keeps that decision in one place: options orders go to exactly the
        account the stock orders go to.
        """
        session: httpx.Client = broker._client  # noqa: SLF001 - see docstring
        out = cls(session, trading_url=str(session.base_url), data_url=data_url)
        out.is_paper = bool(getattr(broker, "is_paper", True))
        return out

    # -- plumbing ------------------------------------------------------------
    def _request(self, method: str, url: str, **kwargs) -> dict | list:
        try:
            resp = self._client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise OptionsAPIError(f"Alpaca options request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise OptionsAPIError(f"Alpaca {resp.status_code}: {resp.text[:300]}", resp.status_code)
        return resp.json()

    def _data_get(self, path: str, params: dict) -> dict:
        """Data-API GET with the feed parameter, falling back to the free feed on 403."""
        params = {**params, "feed": self.feed}
        try:
            return self._request("GET", f"{self.data_url}{path}", params=params)  # type: ignore[return-value]
        except OptionsAPIError as exc:
            if exc.status == 403 and self.feed != DEFAULT_FEED:
                self.feed = params["feed"] = DEFAULT_FEED
                return self._request("GET", f"{self.data_url}{path}", params=params)  # type: ignore[return-value]
            raise

    # -- account / positions -------------------------------------------------
    def account(self) -> dict:
        a = self._request("GET", f"{self.trading_url}/v2/account")
        assert isinstance(a, dict)
        return {
            "equity": _f(a.get("equity")) or 0.0,
            "cash": _f(a.get("cash")) or 0.0,
            "options_level": int(_f(a.get("options_trading_level")) or 0),
            "options_approved_level": int(_f(a.get("options_approved_level")) or 0),
            "options_buying_power": _f(a.get("options_buying_power")),
            "status": a.get("status", ""),
        }

    def positions(self) -> list[dict]:
        """Option positions only; quantities are signed (short < 0)."""
        out = []
        for p in self._request("GET", f"{self.trading_url}/v2/positions") or []:
            if p.get("asset_class") != "us_option":
                continue
            try:
                underlying, expiry, kind, strike = parse_occ(p["symbol"])
            except ValueError:
                continue
            qty = _f(p.get("qty")) or 0.0
            if p.get("side") == "short" and qty > 0:  # Alpaca reports short qty negative; be defensive
                qty = -qty
            out.append({
                "symbol": p["symbol"], "underlying": underlying, "expiry": expiry, "kind": kind, "strike": strike,
                "qty": qty, "avg_entry_price": _f(p.get("avg_entry_price")), "current_price": _f(p.get("current_price")),
                "market_value": _f(p.get("market_value")) or 0.0, "cost_basis": _f(p.get("cost_basis")),
                "unrealized_pl": _f(p.get("unrealized_pl")) or 0.0, "unrealized_plpc": _f(p.get("unrealized_plpc")),
            })
        return out

    # -- reference + market data -------------------------------------------
    def contracts(self, underlying: str, *, expiration_gte: date | None = None, expiration_lte: date | None = None,
                  kind: Literal["call", "put"] | None = None, strike_gte: float | None = None,
                  strike_lte: float | None = None, max_pages: int = 10) -> list[dict]:
        params: dict = {"underlying_symbols": underlying.upper(), "status": "active", "limit": 10000}
        if expiration_gte:
            params["expiration_date_gte"] = expiration_gte.isoformat()
        if expiration_lte:
            params["expiration_date_lte"] = expiration_lte.isoformat()
        if kind:
            params["type"] = kind
        if strike_gte is not None:
            params["strike_price_gte"] = f"{strike_gte:.2f}"
        if strike_lte is not None:
            params["strike_price_lte"] = f"{strike_lte:.2f}"
        out: list[dict] = []
        for _ in range(max_pages):
            body = self._request("GET", f"{self.trading_url}/v2/options/contracts", params=params)
            assert isinstance(body, dict)
            for c in body.get("option_contracts") or []:
                try:
                    out.append({
                        "symbol": c["symbol"], "underlying": c.get("underlying_symbol", underlying),
                        "expiry": date.fromisoformat(c["expiration_date"]),
                        "kind": "C" if c.get("type") == "call" else "P", "strike": float(c["strike_price"]),
                        "tradable": bool(c.get("tradable", True)), "open_interest": _f(c.get("open_interest")),
                        "close_price": _f(c.get("close_price")), "multiplier": _f(c.get("size")) or 100.0,
                    })
                except (KeyError, ValueError, TypeError):
                    continue  # a malformed row is skipped, never fatal
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        return out

    def chain(self, underlying: str, *, expiration_gte: date | None = None, expiration_lte: date | None = None,
              kind: Literal["call", "put"] | None = None, strike_gte: float | None = None,
              strike_lte: float | None = None, max_pages: int = 10) -> list[OptionQuote]:
        """Snapshots (quote + greeks + IV) for an underlying's chain, filtered server-side."""
        params: dict = {"limit": CHAIN_PAGE}
        if expiration_gte:
            params["expiration_date_gte"] = expiration_gte.isoformat()
        if expiration_lte:
            params["expiration_date_lte"] = expiration_lte.isoformat()
        if kind:
            params["type"] = kind
        if strike_gte is not None:
            params["strike_price_gte"] = f"{strike_gte:.2f}"
        if strike_lte is not None:
            params["strike_price_lte"] = f"{strike_lte:.2f}"
        out: list[OptionQuote] = []
        for _ in range(max_pages):
            body = self._data_get(f"/v1beta1/options/snapshots/{underlying.upper()}", params)
            out.extend(self._parse_snapshots(body.get("snapshots") or {}))
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        return out

    def snapshots(self, symbols: list[str]) -> dict[str, OptionQuote]:
        out: dict[str, OptionQuote] = {}
        for i in range(0, len(symbols), SNAPSHOT_BATCH):
            body = self._data_get("/v1beta1/options/snapshots", {"symbols": ",".join(symbols[i : i + SNAPSHOT_BATCH])})
            out.update({q.symbol: q for q in self._parse_snapshots(body.get("snapshots") or {})})
        return out

    @staticmethod
    def _parse_snapshots(snaps: dict) -> list[OptionQuote]:
        out = []
        for sym, snap in snaps.items():
            try:
                out.append(quote_from_snapshot(sym, snap or {}))
            except (ValueError, TypeError):
                continue
        return out

    # -- orders --------------------------------------------------------------
    def submit_order(self, legs: list[OrderLeg], qty: int, limit_price: float,
                     client_order_id: str | None = None) -> dict:
        body = order_body(legs, qty, limit_price, client_order_id)
        o = self._request("POST", f"{self.trading_url}/v2/orders", json=body)
        assert isinstance(o, dict)
        return {"id": o.get("id", ""), "status": o.get("status", "submitted"), "order_class": o.get("order_class"),
                "submitted_at": o.get("submitted_at"), "filled_avg_price": _f(o.get("filled_avg_price")),
                "request": body}


def today_new_york(now: datetime | None = None) -> date:
    """Options expire on New York dates; count days to expiry from there."""
    from zoneinfo import ZoneInfo

    return (now or datetime.now(ZoneInfo("America/New_York"))).astimezone(ZoneInfo("America/New_York")).date()
