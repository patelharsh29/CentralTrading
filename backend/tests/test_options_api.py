"""Options page backend: Alpaca options client, scanner, outlook, chain,
research, and manual defined-risk trades.

Everything runs offline: synthetic market data (conftest) for the scanner,
outlook and research, and ``httpx.MockTransport`` standing in for Alpaca's
trading and options data APIs.
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from central_trading.api.app import create_app
from central_trading.api.deps import settings_dep
from central_trading.brokers import AlpacaBroker
from central_trading.config import get_settings
from central_trading.options import service as options_service
from central_trading.options.alpaca import (AlpacaOptionsClient, OptionQuote, OrderLeg, order_body,
                                            quote_from_snapshot, today_new_york, with_model_greeks)
from central_trading.options.pricing import delta as bsm_delta
from central_trading.options.pricing import occ_symbol, price
from central_trading.options.scan import CHEAP, RICH, atm_iv_from_chain, classify
from central_trading.options.service import (ParsedLeg, modeled_expiries, modeled_quote, parse_legs, payoff,
                                             put_spread_from_chain, structure_name, uncovered_short)
from central_trading.options.strategy import entry_decision, rules_for

TODAY = today_new_york()
EXP = TODAY + timedelta(days=45)


def occ(kind: str, strike: float, expiry: date = EXP, root: str = "SPY") -> str:
    return occ_symbol(root, expiry, kind, strike)


def leg(kind: str, strike: float, side: str, ratio: int = 1, expiry: date = EXP) -> ParsedLeg:
    return ParsedLeg(occ(kind, strike, expiry), "SPY", expiry, kind, strike, side, ratio)


# ---------------------------------------------------------------------------
# Order JSON (Alpaca's documented wire format)
def test_mleg_order_body_uses_net_price_and_intents():
    legs = [OrderLeg(occ("P", 480), "sell", 1, "sell_to_open"), OrderLeg(occ("P", 475), "buy", 1, "buy_to_open")]
    body = order_body(legs, 3, -1.204)
    assert body["order_class"] == "mleg" and body["type"] == "limit" and body["time_in_force"] == "day"
    assert body["qty"] == "3" and body["limit_price"] == "-1.20"  # negative = credit
    assert body["legs"][0] == {"symbol": occ("P", 480), "ratio_qty": "1", "side": "sell", "position_intent": "sell_to_open"}
    single = order_body([OrderLeg(occ("C", 500), "buy", 1, "buy_to_open")], 2, 3.456)
    assert "order_class" not in single and single["symbol"] == occ("C", 500)
    assert single["limit_price"] == "3.46" and single["qty"] == "2" and single["position_intent"] == "buy_to_open"
    with pytest.raises(ValueError):
        order_body([], 1, 1.0)


# ---------------------------------------------------------------------------
# Snapshots and model greeks
def test_snapshot_parsing_and_model_greeks_fill_in():
    sym = occ("P", 480)
    full = quote_from_snapshot(sym, {"latestQuote": {"bp": 2.0, "ap": 2.2}, "latestTrade": {"p": 2.1},
                                     "impliedVolatility": 0.19, "greeks": {"delta": -0.21, "gamma": 0.01,
                                                                           "theta": -0.05, "vega": 0.4}})
    assert full.mid == pytest.approx(2.1) and full.greeks_source == "alpaca" and full.strike == 480 and full.kind == "P"
    assert with_model_greeks(full, 500, 0.04, 0.013, TODAY).delta == -0.21  # never overwrite the feed's greeks

    # Quote only (common on the free feed): back IV out of the mid, then compute greeks.
    S, K, T, r, q, sigma = 500.0, 480.0, 45 / 365, 0.04, 0.013, 0.22
    mid = price(S, K, T, r, q, sigma, "P")
    bare = quote_from_snapshot(sym, {"latestQuote": {"bp": mid - 0.05, "ap": mid + 0.05}})
    assert bare.iv is None and bare.delta is None and bare.greeks_source == "none"
    filled = with_model_greeks(bare, S, r, q, TODAY)
    assert filled.iv == pytest.approx(sigma, abs=1e-4) and filled.greeks_source == "model"
    assert filled.delta == pytest.approx(bsm_delta(S, K, T, r, q, sigma, "P"), abs=1e-3)
    no_market = quote_from_snapshot(sym, {"latestQuote": {"bp": 0, "ap": 0}})
    assert no_market.mid is None  # a zero ask is not a market


# ---------------------------------------------------------------------------
# Alpaca client against a mock server
class FakeAlpaca:
    """Just enough of Alpaca's trading + options data APIs for these tests."""

    def __init__(self, equity: float = 100_000.0, level: int = 3) -> None:
        self.account = {"equity": str(equity), "cash": str(equity), "buying_power": str(equity),
                        "options_trading_level": level, "options_approved_level": level,
                        "options_buying_power": str(equity), "status": "ACTIVE", "currency": "USD"}
        self.positions: list[dict] = []
        self.orders: list[dict] = []
        self.snapshots: dict[str, dict] = {}
        self.requests: list[httpx.Request] = []
        self.chain_pages: list[dict] = []
        self.forbid_feed: str | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, host = request.url.path, request.url.host
        if host.startswith("data."):
            if self.forbid_feed and request.url.params.get("feed") == self.forbid_feed:
                return httpx.Response(403, json={"message": "subscription does not permit this feed"})
            if path.startswith("/v1beta1/options/snapshots/"):
                token = request.url.params.get("page_token")
                return httpx.Response(200, json=self.chain_pages[int(token) if token else 0])
            if path == "/v1beta1/options/snapshots":
                wanted = request.url.params["symbols"].split(",")
                return httpx.Response(200, json={"snapshots": {s: self.snapshots[s] for s in wanted if s in self.snapshots}})
        if path == "/v2/account":
            return httpx.Response(200, json=self.account)
        if path == "/v2/positions":
            return httpx.Response(200, json=self.positions)
        if path == "/v2/orders" and request.method == "POST":
            body = json.loads(request.content)
            self.orders.append(body)
            return httpx.Response(200, json={"id": f"ord-{len(self.orders)}", "status": "accepted",
                                             "order_class": body.get("order_class", "simple")})
        if path == "/v2/options/contracts":
            return httpx.Response(200, json={"option_contracts": [
                {"symbol": occ("P", 480), "underlying_symbol": "SPY", "expiration_date": EXP.isoformat(),
                 "type": "put", "strike_price": "480", "tradable": True, "size": "100", "open_interest": "1200"},
                {"symbol": "garbage", "expiration_date": "not-a-date"},
            ], "next_page_token": None})
        return httpx.Response(404, json={"message": f"no route {request.method} {path}"})

    def broker(self, paper: bool = True) -> AlpacaBroker:
        base = "https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets"
        return AlpacaBroker("key-123456", "secret-123456", paper=paper,
                            client=httpx.Client(base_url=base, transport=httpx.MockTransport(self.handler)))

    def option_position(self, symbol: str, qty: float, price_: float = 1.0) -> dict:
        return {"symbol": symbol, "asset_class": "us_option", "qty": str(qty), "side": "long" if qty > 0 else "short",
                "avg_entry_price": str(price_), "current_price": str(price_), "market_value": str(qty * price_ * 100),
                "cost_basis": str(qty * price_ * 100), "unrealized_pl": "0", "unrealized_plpc": "0"}


def test_client_pagination_feed_fallback_contracts_positions():
    fake = FakeAlpaca(level=2)
    fake.forbid_feed = "opra"
    s1, s2 = occ("P", 480), occ("C", 520)
    fake.chain_pages = [
        {"snapshots": {s1: {"latestQuote": {"bp": 1.0, "ap": 1.1}}, "BAD": {}}, "next_page_token": "1"},
        {"snapshots": {s2: {"latestQuote": {"bp": 2.0, "ap": 2.1}}}, "next_page_token": None},
    ]
    fake.positions = [fake.option_position(s1, -2), {"symbol": "AAPL", "asset_class": "us_equity", "qty": "5"}]
    client = AlpacaOptionsClient.for_broker(fake.broker(), "https://data.alpaca.markets")
    client.feed = "opra"  # paid feed not permitted -> falls back to the free indicative feed
    quotes = client.chain("SPY", expiration_gte=TODAY, expiration_lte=EXP)
    assert {q.symbol for q in quotes} == {s1, s2}  # both pages, malformed row skipped
    assert client.feed == "indicative"
    contracts = client.contracts("SPY")
    assert len(contracts) == 1 and contracts[0]["kind"] == "P" and contracts[0]["strike"] == 480.0
    pos = client.positions()
    assert len(pos) == 1 and pos[0]["qty"] == -2 and pos[0]["expiry"] == EXP  # equities filtered out
    acct = client.account()
    assert acct["options_level"] == 2 and acct["equity"] == 100_000.0
    assert all(r.headers["APCA-API-KEY-ID"] == "key-123456" for r in fake.requests)  # same keys for both hosts


# ---------------------------------------------------------------------------
# Choosing ATM vol and the spread from a chain
def _bsm_chain(S: float, r: float, q: float, expiries_dte: list[int], vol_at) -> list[OptionQuote]:
    """A chain of quotes priced by BSM (no greeks/IV given, like the free feed)."""
    out = []
    for dte in expiries_dte:
        expiry = TODAY + timedelta(days=dte)
        T = dte / 365
        for K in range(int(S * 0.75), int(S * 1.06) + 1, 5):
            for kind in ("C", "P"):
                mid = price(S, K, T, r, q, vol_at(K, dte), kind)
                if mid < 0.02:
                    continue
                out.append(OptionQuote(occ(kind, K, expiry), "SPY", expiry, kind, float(K), bid=round(mid * 0.98, 4),
                                       ask=round(mid * 1.02, 4)))
    return out


def test_atm_iv_from_chain_picks_month_expiry_and_recovers_vol():
    S, r, q = 500.0, 0.04, 0.013
    chain = _bsm_chain(S, r, q, [10, 33, 60], lambda K, dte: 0.30 if dte != 33 else 0.18)
    info = atm_iv_from_chain(chain, S, TODAY, r, q)
    assert info is not None and info["dte"] == 33  # inside 25-50 days and nearest 35
    assert info["iv"] == pytest.approx(0.18, abs=0.003)
    assert atm_iv_from_chain(_bsm_chain(S, r, q, [5, 90], lambda K, d: 0.2), S, TODAY, r, q) is None


def test_put_spread_from_chain_targets_20_and_10_delta():
    S, r, q = 500.0, 0.04, 0.013
    skewed = lambda K, dte: 0.17 * (1 + 0.8 * max(0.0, (S - K) / S))  # noqa: E731 - puts richer below spot
    chain = _bsm_chain(S, r, q, [30, 44, 70], skewed)
    rules = rules_for()
    short, long = put_spread_from_chain(chain, S, TODAY, r, q, rules)
    assert short.dte(TODAY) == 44 and long.expiry == short.expiry
    assert long.strike < short.strike < S
    assert abs(short.delta + 0.20) < 0.05 and abs(long.delta + 0.10) < 0.05
    desc = options_service.describe_put_spread(short, long, TODAY, "live chain", rules)
    assert desc["max_loss"] == pytest.approx((desc["width"] - desc["credit_mid"]) * 100, abs=1.0)
    assert desc["chance_of_profit"] == pytest.approx(1 - abs(short.delta), abs=1e-3)
    assert desc["order"]["limit_price"] < 0 and [l["side"] for l in desc["order"]["legs"]] == ["sell", "buy"]


# ---------------------------------------------------------------------------
# Defined-risk validation and payoff
def test_uncovered_short_detection():
    units = lambda legs: [(l.kind, l.expiry, l.strike, l.sign * l.ratio) for l in legs]  # noqa: E731
    ok = [
        [leg("P", 480, "sell"), leg("P", 475, "buy")],  # bull put
        [leg("C", 520, "sell"), leg("C", 525, "buy")],  # bear call
        [leg("P", 480, "sell"), leg("P", 475, "buy"), leg("C", 520, "sell"), leg("C", 525, "buy")],  # condor
        [leg("P", 480, "sell"), leg("P", 470, "buy", 2)],  # put back-spread: more longs than shorts
        [leg("C", 500, "buy")],  # a long option is defined risk
        [leg("P", 480, "sell"), leg("P", 485, "buy")],  # bear put debit spread: loss capped at the debit
        [leg("C", 520, "sell"), leg("C", 515, "buy")],  # bull call debit spread
    ]
    for legs in ok:
        assert uncovered_short(units(legs)) is None, legs
    bad = [
        [leg("P", 480, "sell")],  # naked put
        [leg("P", 480, "sell", 2), leg("P", 475, "buy")],  # ratio spread: one short uncovered
        [leg("P", 480, "sell"), leg("P", 475, "buy", expiry=EXP + timedelta(days=7))],  # different expiry
        [leg("P", 480, "sell"), leg("C", 470, "buy")],  # a call can't cover a put
    ]
    for legs in bad:
        assert uncovered_short(units(legs)) is not None, legs


def test_payoff_profiles():
    bull_put = payoff([leg("P", 480, "sell"), leg("P", 475, "buy")], -1.20)
    assert bull_put["max_loss"] == pytest.approx(380.0) and bull_put["max_profit"] == pytest.approx(120.0)
    assert bull_put["breakevens"] == [478.8]
    long_call = payoff([leg("C", 500, "buy")], 4.0)
    assert long_call["max_loss"] == pytest.approx(400.0) and math.isinf(long_call["max_profit"])
    assert long_call["breakevens"] == [504.0]
    condor = payoff([leg("P", 480, "sell"), leg("P", 475, "buy"), leg("C", 520, "sell"), leg("C", 525, "buy")], -2.0)
    assert condor["max_loss"] == pytest.approx(300.0) and condor["max_profit"] == pytest.approx(200.0)
    assert condor["breakevens"] == [478.0, 522.0]
    naked_call = payoff([leg("C", 520, "sell")], -2.0)
    assert math.isinf(naked_call["max_loss"])


def test_structure_names_and_leg_parsing():
    assert structure_name([leg("P", 480, "sell"), leg("P", 475, "buy")]).startswith("put credit spread")
    assert structure_name([leg("P", 480, "buy"), leg("P", 475, "sell")]).startswith("put debit spread")
    assert structure_name([leg("C", 520, "sell"), leg("C", 525, "buy")]).startswith("call credit spread")
    assert structure_name([leg("C", 500, "buy"), leg("C", 510, "sell")]).startswith("call debit spread")
    assert structure_name([leg("P", 480, "sell"), leg("P", 475, "buy"), leg("C", 520, "sell"),
                           leg("C", 525, "buy")]) == "iron condor"
    assert structure_name([leg("C", 500, "buy")]) == "long call"

    good = parse_legs("spy", [{"symbol": occ("P", 480), "side": "sell"}, {"symbol": occ("P", 475), "side": "buy"}], TODAY)
    assert [l.strike for l in good] == [480.0, 475.0] and good[0].sign == -1
    for legs, msg in [
        ([{"symbol": "NOTANOPTION", "side": "buy"}], "OCC"),
        ([{"symbol": occ("P", 480, root="QQQ"), "side": "buy"}], "not SPY"),
        ([{"symbol": occ("P", 480, TODAY - timedelta(days=3)), "side": "buy"}], "expired"),
        ([{"symbol": occ("P", 480), "side": "sell", "ratio_qty": 2},
          {"symbol": occ("P", 475), "side": "buy", "ratio_qty": 2}], "simplest form"),
        ([{"symbol": occ("P", 480), "side": "buy"}, {"symbol": occ("P", 480), "side": "sell"}], "only one leg"),
        ([], "1 to 4"),
    ]:
        with pytest.raises(ValueError, match=msg):
            parse_legs("SPY", legs, TODAY)


def test_signal_thresholds_match_entry_rule():
    assert classify(RICH)[0] == "options rich" and classify(RICH - 0.01)[0] == "fair"
    assert classify(CHEAP)[0] == "options cheap" and classify(None)[0] == "no data"
    rules = rules_for()
    # The scanner's "rich" is exactly the strategy's volatility condition.
    assert entry_decision(0.15 * (1 + RICH), 0.15, 0.18, 0.20, rules)[0]
    assert not entry_decision(0.15 * (1 + RICH - 0.01), 0.15, 0.18, 0.20, rules)[0]


def test_modeled_chain_is_arbitrage_consistent():
    S, r = 500.0, 0.04
    expiries = modeled_expiries(TODAY)
    assert expiries == sorted(expiries) and all(e > TODAY for e in expiries)
    assert all(e.weekday() == 4 or (e + timedelta(days=1)).weekday() == 4 for e in expiries)  # Fri (Thu if holiday)
    assert max(expiries) <= TODAY + timedelta(days=120)
    e = expiries[4]
    T = (e - TODAY).days / 365
    for K in (450.0, 500.0, 540.0):
        c, p = modeled_quote("SPY", S, e, "C", K, TODAY, r, 0.18), modeled_quote("SPY", S, e, "P", K, TODAY, r, 0.18)
        assert c.bid <= c.mid <= c.ask and c.iv == p.iv  # same strike, same vol
        q = 0.013  # SPY dividend yield used by the model
        assert c.mid - p.mid == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=0.02)  # parity
    lo, atm = modeled_quote("SPY", S, e, "P", 450.0, TODAY, r, 0.18), modeled_quote("SPY", S, e, "P", 500.0, TODAY, r, 0.18)
    assert lo.iv > atm.iv  # index put skew


# ---------------------------------------------------------------------------
# API
@pytest.fixture(scope="module")
def client():
    options_service.clear_caches()
    app = create_app()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def _user(client, email: str, tier: str | None = "pro") -> dict:
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    if tier:
        from central_trading.accounts.models import User
        from central_trading.db import session_scope

        with session_scope() as s:
            s.scalar(select(User).where(User.email == email)).tier = tier
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="module")
def pro(client):
    return _user(client, "options-pro@example.com")


def test_free_tier_is_blocked(client):
    h = _user(client, "options-free@example.com", tier=None)
    r = client.get("/api/options/scan", headers=h)
    assert r.status_code == 403 and "Pro" in r.json()["detail"]
    assert client.get("/api/options/scan").status_code == 401


def test_scan_ranks_every_underlying_honestly(client, pro):
    r = client.get("/api/options/scan", headers=pro)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["auto_trader"]["available"] is False and "buy & hold" in body["auto_trader"]["reason"]
    assert body["data_source"] == "synthetic" and body["count"] >= 10
    rows = body["rows"]
    assert {"SPY", "QQQ", "IWM"} <= {row["symbol"] for row in rows}
    premiums = [row["premium"] for row in rows if row["premium"] is not None]
    assert premiums == sorted(premiums, reverse=True)  # richest first
    for row in rows:
        assert row["iv_source"].startswith("modeled")  # never pretend synthetic vols are quotes
        if row["premium"] is not None:
            assert row["premium"] == pytest.approx(row["atm_iv"] / row["forecast_vol"] - 1, abs=2e-3)
            assert row["signal"] == classify(row["premium"])[0]
    spy = next(row for row in rows if row["symbol"] == "SPY")
    assert spy["forecast_model"] == "HAR-IV"
    assert sum(body["counts"].values()) == body["count"]
    cheap = client.get("/api/options/scan", params={"signal": "options cheap"}, headers=pro).json()["rows"]
    assert all(row["signal"] == "options cheap" for row in cheap)


def test_outlook_combines_forecast_decision_candidate_and_accuracy(client, pro):
    r = client.get("/api/options/outlook", params={"symbol": "spy"}, headers=pro)
    assert r.status_code == 200, r.text
    o = r.json()
    vol, ts = o["volatility"], o["term_structure"]
    assert o["symbol"] == "SPY" and o["auto_trader"]["available"] is False
    assert ts["state"] in ("contango", "inverted") and ts["vix"] > 0 and ts["index"] == "^VIX"
    go, reasons = entry_decision(vol["atm_iv"], vol["forecast_vol"], ts["vix"], ts["vix3m"], rules_for())
    assert o["decision"]["sell_premium"] == go and len(o["decision"]["reasons"]) == len(reasons)
    c = o["candidate"]
    assert c["structure"].startswith("put credit spread") and c["source"].startswith("modeled")
    short, long = c["legs"]
    assert short["side"] == "sell" and long["side"] == "buy" and long["strike"] < short["strike"] < o["price"]
    assert 28 <= c["dte"] <= 60 and short["expiry"] == long["expiry"]
    assert c["max_loss"] == pytest.approx((c["width"] - c["credit_mid"]) * 100, abs=0.6)
    assert c["chance_of_profit"] == pytest.approx(1 - abs(short["delta"]), abs=1e-3)
    assert c["order"]["limit_price"] == pytest.approx(-c["credit_mid"])
    acc = o["accuracy"]
    assert acc["days"] > 200 and "model" in acc and "naive_last_month" in acc and acc["history"]
    assert {"date", "forecast", "realized", "implied"} <= set(acc["history"][0])

    stock = client.get("/api/options/outlook", params={"symbol": "AAPL"}, headers=pro).json()
    assert stock["volatility"]["forecast_model"] == "HAR-RV" and stock["term_structure"]["scope"].startswith("market")


def test_chain_for_manual_trades(client, pro):
    r = client.get("/api/options/chain", params={"symbol": "AAPL"}, headers=pro)
    assert r.status_code == 200, r.text
    ch = r.json()
    assert ch["calls"] and ch["puts"] and ch["expiry"] in ch["expirations"]
    assert abs(ch["dte"] - 45) <= 10
    strikes = [p["strike"] for p in ch["puts"]]
    assert strikes == sorted(strikes) and min(strikes) < ch["price"] < max(strikes)
    assert all(p["bid"] <= p["mid"] <= p["ask"] for p in ch["puts"])
    other = ch["expirations"][0]
    assert client.get("/api/options/chain", params={"symbol": "AAPL", "expiry": other},
                      headers=pro).json()["expiry"] == other
    bad = client.get("/api/options/chain", params={"symbol": "AAPL", "expiry": "2031-01-01"}, headers=pro)
    assert bad.status_code == 400


def test_research_reports_backtests_and_validation(client, pro):
    r = client.get("/api/options/research", params={"symbol": "SPY"}, headers=pro)
    assert r.status_code == 200, r.text
    res = r.json()
    assert {s["id"] for s in res["strategies"]} == {"put_spread", "put_spread_unfiltered", "iron_condor", "put_write"}
    for s in res["strategies"]:
        assert "metrics" in s and s["curve"] and {"cagr", "max_drawdown", "sharpe"} <= set(s["metrics"])
    assert res["benchmark"]["name"] == "Buy & hold SPY" and res["benchmark"]["curve"]
    put = res["validation"]["put_index"]
    assert put["simulated"]["cagr"] == 0.079 and put["actual"]["cagr"] == 0.080
    assert res["documented_results"]["strategies"][-1]["cagr"] == 0.134
    assert res["auto_trader"]["available"] is False and res["conclusion"]
    assert any("Synthetic" in n for n in res["notes"])
    assert client.get("/api/options/research", params={"symbol": "AAPL"}, headers=pro).status_code == 400


def test_paper_broker_users_are_told_to_connect_alpaca(client, pro):
    pos = client.get("/api/options/positions", headers=pro).json()
    assert pos["connected"] is False and "Alpaca" in pos["message"] and pos["positions"] == []
    r = client.post("/api/options/trade", headers=pro, json={
        "symbol": "SPY", "qty": 1, "limit_price": -1.2,
        "legs": [{"symbol": occ("P", 480), "side": "sell"}, {"symbol": occ("P", 475), "side": "buy"}]})
    assert r.status_code == 409 and "Alpaca" in r.json()["detail"]


SPREAD = {"symbol": "SPY", "qty": 2, "limit_price": -1.20,
          "legs": [{"symbol": occ("P", 480), "side": "sell"}, {"symbol": occ("P", 475), "side": "buy"}]}


@pytest.fixture
def fake(monkeypatch):
    fake = FakeAlpaca()
    fake.snapshots = {occ("P", 480): {"latestQuote": {"bp": 3.0, "ap": 3.2}},
                      occ("P", 475): {"latestQuote": {"bp": 1.8, "ap": 2.0}}}
    state = {"paper": True}
    monkeypatch.setattr(options_service, "broker_for_user", lambda db, user, settings: fake.broker(state["paper"]))
    fake.state = state
    return fake


def _records(email: str):
    from central_trading.accounts.models import User
    from central_trading.db import session_scope
    from central_trading.trading.models import OrderRecord

    with session_scope() as s:
        uid = s.scalar(select(User).where(User.email == email)).id
        return [(o.symbol, o.side, o.qty, o.status, o.strategy_id, o.broker_order_id, o.notional)
                for o in s.scalars(select(OrderRecord).where(OrderRecord.user_id == uid).order_by(OrderRecord.created_at))]


def test_credit_spread_is_sent_as_mleg_and_recorded(client, fake):
    h = _user(client, "options-trader@example.com")
    r = client.post("/api/options/trade", headers=h, json=SPREAD)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["status"] == "accepted" and out["structure"].startswith("put credit spread") and out["is_paper"]
    assert out["risk"]["max_loss"] == pytest.approx(2 * 380.0) and out["risk"]["breakevens"] == [478.8]
    assert len(fake.orders) == 1
    sent = fake.orders[0]
    assert sent["order_class"] == "mleg" and sent["qty"] == "2" and sent["limit_price"] == "-1.20"
    assert [(l["side"], l["position_intent"]) for l in sent["legs"]] == [("sell", "sell_to_open"), ("buy", "buy_to_open")]
    recs = _records("options-trader@example.com")
    assert [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in recs] == [
        (occ("P", 480), "sell", 2.0, "accepted", None, "ord-1"), (occ("P", 475), "buy", 2.0, "accepted", None, "ord-1")]
    assert recs[0][6] == pytest.approx(3.1 * 100 * 2)  # notional at the quote mid
    assert out["auto_trader"]["available"] is False


def test_naked_and_mispriced_orders_are_refused_before_reaching_alpaca(client, fake):
    h = _user(client, "options-naked@example.com")
    naked = client.post("/api/options/trade", headers=h, json={**SPREAD, "legs": SPREAD["legs"][:1]})
    assert naked.status_code == 400  # single short leg: negative price + uncovered
    naked2 = client.post("/api/options/trade", headers=h,
                         json={**SPREAD, "limit_price": 1.0, "legs": SPREAD["legs"][:1]})
    assert naked2.status_code == 400 and "not covered" in naked2.json()["detail"]
    riskless = client.post("/api/options/trade", headers=h, json={**SPREAD, "limit_price": -5.5})
    assert riskless.status_code == 400 and "riskless" in riskless.json()["detail"]
    overpaid = client.post("/api/options/trade", headers=h, json={
        **SPREAD, "limit_price": 5.5, "legs": [{"symbol": occ("P", 480), "side": "buy"}, {"symbol": occ("P", 475), "side": "sell"}]})
    assert overpaid.status_code == 400 and "can't make money" in overpaid.json()["detail"]
    calendar = client.post("/api/options/trade", headers=h, json={**SPREAD, "legs": [
        SPREAD["legs"][0], {"symbol": occ("P", 475, EXP + timedelta(days=7)), "side": "buy"}]})
    assert calendar.status_code == 400 and "expiry" in calendar.json()["detail"]
    assert fake.orders == [] and _records("options-naked@example.com") == []


def test_options_level_is_enforced(client, fake):
    h = _user(client, "options-level@example.com")
    fake.account["options_trading_level"] = 2
    r = client.post("/api/options/trade", headers=h, json=SPREAD)
    assert r.status_code == 403 and "level 3" in r.json()["detail"]
    long_put = client.post("/api/options/trade", headers=h, json={
        "symbol": "SPY", "qty": 1, "limit_price": 3.2, "legs": [{"symbol": occ("P", 480), "side": "buy"}]})
    assert long_put.status_code == 200 and long_put.json()["structure"] == "long put"  # level 2 may buy options
    assert "order_class" not in fake.orders[-1] and fake.orders[-1]["limit_price"] == "3.20"


def test_risk_checks_apply_kill_switch_live_gate_and_size_cap(client, fake):
    h = _user(client, "options-risk@example.com")
    app = client.app
    app.dependency_overrides[settings_dep] = lambda: get_settings().model_copy(update={"trading_kill_switch": True})
    try:
        r = client.post("/api/options/trade", headers=h, json=SPREAD).json()
    finally:
        app.dependency_overrides.pop(settings_dep, None)
    assert r["status"] == "rejected" and "kill switch" in r["reason"] and fake.orders == []
    assert {rec[3] for rec in _records("options-risk@example.com")} == {"rejected"}

    fake.state["paper"] = False  # a live (real-money) Alpaca account, live trading not enabled
    live = client.post("/api/options/trade", headers=h, json=SPREAD).json()
    assert live["status"] == "rejected" and "Live" in live["reason"] and not live["is_paper"] and fake.orders == []
    fake.state["paper"] = True

    fake.account.update({"equity": "10000", "cash": "10000", "buying_power": "10000"})
    clipped = client.post("/api/options/trade", headers=h, json={**SPREAD, "qty": 5}).json()
    # $380 max loss per spread, at most 10% of $10k equity -> 2 spreads
    assert clipped["status"] == "accepted" and clipped["qty"] == 2 and clipped["requested_qty"] == 5
    assert fake.orders[-1]["qty"] == "2" and clipped["notes"]
    fake.account.update({"equity": "2000", "cash": "2000", "buying_power": "2000"})
    tiny = client.post("/api/options/trade", headers=h, json=SPREAD).json()
    assert tiny["status"] == "rejected" and len(fake.orders) == 1


def test_closing_trades_and_positions(client, fake):
    h = _user(client, "options-close@example.com")
    fake.positions = [fake.option_position(occ("P", 480), -2, 3.1), fake.option_position(occ("P", 475), 2, 1.9),
                      {"symbol": "AAPL", "asset_class": "us_equity", "qty": "3", "avg_entry_price": "100",
                       "market_value": "300", "unrealized_pl": "0"}]
    pos = client.get("/api/options/positions", headers=h).json()
    assert pos["connected"] and pos["account"]["can_trade_spreads"] and len(pos["positions"]) == 2
    assert pos["groups"][0]["legs"] == [occ("P", 480), occ("P", 475)]
    assert {p["side"] for p in pos["positions"]} == {"long", "short"}

    close_legs = [{"symbol": occ("P", 480), "side": "buy"}, {"symbol": occ("P", 475), "side": "sell"}]
    only_long = client.post("/api/options/trade", headers=h, json={
        "symbol": "SPY", "qty": 2, "limit_price": 1.0, "intent": "close", "legs": [close_legs[1]]})
    assert only_long.status_code == 400 and "uncovered" in only_long.json()["detail"]  # would leave a naked short
    too_many = client.post("/api/options/trade", headers=h, json={
        "symbol": "SPY", "qty": 3, "limit_price": 0.6, "intent": "close", "legs": close_legs})
    assert too_many.status_code == 400 and "only hold" in too_many.json()["detail"]
    wrong_side = client.post("/api/options/trade", headers=h, json={
        "symbol": "SPY", "qty": 1, "limit_price": 0.6, "intent": "close", "legs": [close_legs[0] | {"side": "sell"},
                                                                                     close_legs[1] | {"side": "buy"}]})
    assert wrong_side.status_code == 400
    assert fake.orders == []

    ok = client.post("/api/options/trade", headers=h, json={
        "symbol": "SPY", "qty": 2, "limit_price": 0.60, "intent": "close", "legs": close_legs})
    assert ok.status_code == 200, ok.text
    assert ok.json()["status"] == "accepted" and ok.json()["risk"] is None
    sent = fake.orders[-1]
    assert [l["position_intent"] for l in sent["legs"]] == ["buy_to_close", "sell_to_close"] and sent["limit_price"] == "0.60"
