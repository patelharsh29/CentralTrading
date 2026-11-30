"""Live portfolio: summary + attribution, snapshots/history, activity, the SSE stream, and cash-out.

Offline throughout: the built-in paper broker priced by synthetic market data,
and an ``AlpacaBroker`` on an ``httpx.MockTransport`` for the Alpaca paths.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from central_trading.accounts.models import User
from central_trading.api.app import create_app
from central_trading.autotrader.models import AutoTrader
from central_trading.brokers import AlpacaBroker, BrokerError, PaperBroker
from central_trading.brokers.base import Account, BrokerProvider, OrderRequest, OrderResult, Position
from central_trading.config import get_settings
from central_trading.db import session_scope
from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.portfolio import service as portfolio_service
from central_trading.portfolio.service import (
    CASH_OUT_REASON, Manager, PortfolioService, StreamCursor, position_asset_class, sse, tick_events,
    us_market_open,
)
from central_trading.practice.models import PracticeStrategy
from central_trading.trading.models import EquitySnapshot, OrderRecord, PaperAccount, Strategy, Transfer

PRICES = SyntheticMarketData()
UTC = timezone.utc


def px(symbol: str) -> float:
    return PRICES.get_latest_price(symbol)


# --------------------------------------------------------------------------
# fixtures / seeding helpers
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def _signup(client, email: str) -> tuple[dict, str]:
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    with session_scope() as db:
        user_id = db.scalar(select(User.id).where(User.email == email))
    return {"Authorization": f"Bearer {token}"}, user_id


def _new_user(db, **kw) -> User:
    user = User(email=f"{uuid.uuid4().hex[:10]}@example.com", display_name="T", **kw)
    db.add(user)
    db.flush()
    return user


def _seed_book(db, user_id: str) -> dict:
    """A realistic mixed book: an auto-trader, a practice strategy, a legacy strategy, and the user's own coin.

    AAPL 10: auto-trader 6 + practice 3 + 1 bought by hand.
    MSFT 5:  legacy prompt strategy (via its orders).
    BTC/USD 0.5: nobody's (the user's own).
    """
    db.add(PaperAccount(user_id=user_id, cash=50_000.0, positions={
        "AAPL": {"qty": 10.0, "avg_price": 100.0},
        "MSFT": {"qty": 5.0, "avg_price": 200.0},
        "BTC/USD": {"qty": 0.5, "avg_price": 20_000.0},
    }))
    trader = AutoTrader(user_id=user_id, asset_class="stocks", status="active",
                        settings={"allocation": 10_000}, holdings={"AAPL": 6.0}, started_value=10_000)
    paused_trader = AutoTrader(user_id=user_id, asset_class="crypto", status="paused",
                               settings={"allocation": 5_000}, holdings={}, started_value=5_000)
    practice = PracticeStrategy(user_id=user_id, asset_class="stocks", name="Apple to the peak",
                                instructions="buy apple, sell at the peak", program={"asset_class": "stocks", "legs": []},
                                status="active", state={"AAPL": {"status": "holding", "qty": 3.0, "entry_price": 100.0}})
    legacy = Strategy(user_id=user_id, name="Trend on MSFT", prompt="trend on MSFT", spec={}, status="active")
    db.add_all([trader, paused_trader, practice, legacy])
    db.flush()
    db.add_all([
        OrderRecord(user_id=user_id, strategy_id=legacy.id, broker="paper", symbol="MSFT", side="buy", qty=7.0,
                    notional=1400, status="filled"),
        OrderRecord(user_id=user_id, strategy_id=legacy.id, broker="paper", symbol="MSFT", side="sell", qty=2.0,
                    notional=400, status="filled"),
        # a rejected order never became a position and must not count
        OrderRecord(user_id=user_id, strategy_id=legacy.id, broker="paper", symbol="MSFT", side="buy", qty=50.0,
                    notional=10_000, status="rejected", reason="too big"),
    ])
    db.flush()
    return {"trader": trader.id, "paused_trader": paused_trader.id, "practice": practice.id, "legacy": legacy.id}


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------
def test_asset_class_detection_covers_all_three_areas():
    assert position_asset_class("AAPL") == "stocks"
    assert position_asset_class("BRK.B") == "stocks"
    assert position_asset_class("BTC/USD") == "crypto"
    assert position_asset_class("SPY260116P00550000") == "options"  # OCC symbol (Alpaca us_option)


def test_market_hours_use_new_york_time():
    # 2026-11-30 is a Monday. 14:00 UTC = 09:00 ET (pre-market), 15:00 UTC = 10:00 ET.
    assert not us_market_open(datetime(2026, 11, 30, 14, 0, tzinfo=UTC))
    assert us_market_open(datetime(2026, 11, 30, 15, 0, tzinfo=UTC))
    assert not us_market_open(datetime(2026, 11, 30, 21, 30, tzinfo=UTC))  # 16:30 ET
    assert not us_market_open(datetime(2026, 11, 29, 17, 0, tzinfo=UTC))  # Sunday


def test_sse_framing_matches_chat():
    assert sse({"type": "tick", "x": 1}) == 'data: {"type": "tick", "x": 1}\n\n'


def test_attribution_caps_claims_at_what_the_broker_holds():
    claims = [Manager("strategy", "s", "legacy", 4), Manager("auto", "a", "AI", 8), Manager("practice", "p", "mine", 4)]
    out = PortfolioService._attribute(10, claims)
    assert [(m.type, m.qty) for m in out] == [("auto", 8), ("practice", 2)]  # biggest first, tie -> practice
    assert PortfolioService._attribute(-3, claims) == []  # nothing here shorts


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------
def test_summary_values_and_attributes_every_position(client):
    h, user_id = _signup(client, "book@example.com")
    with session_scope() as db:
        ids = _seed_book(db, user_id)
    r = client.get("/api/portfolio/summary", headers=h)
    assert r.status_code == 200
    s = r.json()
    assert s["broker"] == "paper" and s["is_paper"] is True
    expected_equity = 50_000 + 10 * px("AAPL") + 5 * px("MSFT") + 0.5 * px("BTC/USD")
    assert s["equity"] == pytest.approx(expected_equity, abs=0.02)
    assert s["cash"] == 50_000 and s["buying_power"] == 50_000
    assert s["invested"] == pytest.approx(expected_equity - 50_000, abs=0.02)
    # three active things running (the paused crypto trader doesn't count)
    assert s["strategies_running"] == 3
    assert {(x["type"], x["id"]) for x in s["running"]} == {
        ("auto", ids["trader"]), ("practice", ids["practice"]), ("strategy", ids["legacy"])}

    pos = {p["symbol"]: p for p in s["positions"]}
    assert set(pos) == {"AAPL", "MSFT", "BTC/USD"}
    assert [p["market_value"] for p in s["positions"]] == sorted((p["market_value"] for p in s["positions"]),
                                                                 reverse=True)
    aapl = pos["AAPL"]
    assert aapl["asset_class"] == "stocks" and aapl["qty"] == 10 and aapl["avg_price"] == 100
    assert aapl["price"] == pytest.approx(px("AAPL"), rel=1e-6)
    assert aapl["unrealized_pl"] == pytest.approx(10 * (px("AAPL") - 100), abs=0.02)
    assert aapl["unrealized_pl_pct"] == pytest.approx(100 * (px("AAPL") - 100) / 100, abs=1e-3)
    assert aapl["managed_by"] == {"type": "auto", "id": ids["trader"], "name": "Stocks AI auto-trader"}
    assert [(m["type"], m["qty"]) for m in aapl["managers"]] == [("auto", 6), ("practice", 3)]
    assert aapl["unmanaged_qty"] == 1
    # legacy strategy: 7 bought - 2 sold (the rejected 50 ignored)
    assert pos["MSFT"]["managed_by"] == {"type": "strategy", "id": ids["legacy"], "name": "Trend on MSFT"}
    assert pos["MSFT"]["managers"][0]["qty"] == 5
    assert pos["BTC/USD"]["asset_class"] == "crypto" and pos["BTC/USD"]["managed_by"] is None
    assert pos["BTC/USD"]["unmanaged_qty"] == 0.5
    # looking at the summary records an equity point for the chart
    with session_scope() as db:
        assert db.query(EquitySnapshot).filter_by(user_id=user_id).count() == 1


def test_summary_requires_sign_in(client):
    assert client.get("/api/portfolio/summary").status_code == 401
    assert client.get("/api/portfolio/stream").status_code == 401


def test_stale_strategy_claims_never_exceed_the_real_position():
    settings = get_settings()
    with session_scope() as db:
        user = _new_user(db)
        db.add(PaperAccount(user_id=user.id, cash=1_000.0, positions={"AAPL": {"qty": 2.0, "avg_price": 100.0}}))
        db.add(AutoTrader(user_id=user.id, asset_class="stocks", status="active", settings={"allocation": 1},
                          holdings={"AAPL": 20.0, "NVDA": 4.0}))  # NVDA isn't held at all
        s = PortfolioService(db, settings, user).summary(record_snapshot=False)
    assert [p["symbol"] for p in s["positions"]] == ["AAPL"]
    assert s["positions"][0]["managers"][0]["qty"] == 2 and s["positions"][0]["unmanaged_qty"] == 0


def test_day_change_is_net_of_deposits():
    settings = get_settings()
    now = datetime.now(UTC)
    with session_scope() as db:
        user = _new_user(db)
        db.add(PaperAccount(user_id=user.id, cash=11_000.0, positions={}))
        # Yesterday's close (well before New York midnight): $10,000 with no deposits.
        db.add(EquitySnapshot(user_id=user.id, equity=10_000.0, net_deposits=0.0, created_at=now - timedelta(days=2)))
        # Today the user deposited $1,000: equity is up $1,000 but they made nothing.
        db.add(Transfer(user_id=user.id, bank_link_id="x", direction="deposit", amount=1_000.0, status="completed"))
        db.flush()
        s = PortfolioService(db, settings, user).summary(record_snapshot=False, now=now)
        assert s["equity"] == 11_000 and s["day_change"] == 0 and s["day_change_pct"] == 0
        # A real gain on top of that shows up.
        db.get(PaperAccount, user.id).cash = 11_550.0
        s = PortfolioService(db, settings, user).summary(record_snapshot=False, now=now)
        assert s["day_change"] == 550 and s["day_change_pct"] == pytest.approx(5.0)


def test_day_change_without_history_is_zero():
    with session_scope() as db:
        user = _new_user(db)
        s = PortfolioService(db, get_settings(), user).summary(record_snapshot=False)
    assert s["equity"] == 100_000 and s["day_change"] == 0 and s["positions"] == []  # fresh paper account


# --------------------------------------------------------------------------
# snapshots & history
# --------------------------------------------------------------------------
def test_snapshots_are_recorded_at_most_once_a_minute():
    now = datetime(2026, 11, 30, 15, 0, 5, tzinfo=UTC)
    with session_scope() as db:
        user = _new_user(db)
        svc = PortfolioService(db, get_settings(), user)
        assert svc.maybe_record_snapshot(100.0, now)
        assert not svc.maybe_record_snapshot(101.0, now + timedelta(seconds=30))
        assert svc.maybe_record_snapshot(102.0, now + timedelta(seconds=61))
        assert [s.equity for s in db.scalars(select(EquitySnapshot).where(EquitySnapshot.user_id == user.id)
                                             .order_by(EquitySnapshot.created_at))] == [100.0, 102.0]


def test_week_old_minute_points_are_thinned_but_peaks_survive():
    now = datetime(2026, 11, 30, 15, 0, 5, tzinfo=UTC)
    old = (now - timedelta(days=7, hours=12)).replace(minute=0, second=0, microsecond=0)
    with session_scope() as db:
        user = _new_user(db)
        for i in range(120):  # two hours of minute points, with a spike in the first hour
            db.add(EquitySnapshot(user_id=user.id, equity=5_000.0 if i == 17 else 1_000.0 + i,
                                  created_at=old + timedelta(minutes=i)))
        db.add(EquitySnapshot(user_id=user.id, equity=1.0, created_at=now - timedelta(hours=1, minutes=5)))
        db.flush()
        PortfolioService(db, get_settings(), user).maybe_record_snapshot(2_000.0, now)  # new hour -> thin
        left = list(db.scalars(select(EquitySnapshot).where(EquitySnapshot.user_id == user.id,
                                                            EquitySnapshot.created_at < now - timedelta(days=7))
                               .order_by(EquitySnapshot.created_at)))
    # per hour: its highest and its last point
    assert [s.equity for s in left] == [5_000.0, 1_059.0, 1_119.0]


def test_history_from_snapshots_filters_downsamples_and_nets_deposits(client):
    h, user_id = _signup(client, "history@example.com")
    now = datetime.now(UTC)
    with session_scope() as db:
        db.add(EquitySnapshot(user_id=user_id, equity=900.0, created_at=now - timedelta(days=40)))
        for i in range(30):  # 30 minute points in the last half hour, ~1 per minute
            db.add(EquitySnapshot(user_id=user_id, equity=1_000.0 + i, created_at=now - timedelta(minutes=30 - i)))
        # a $500 deposit made inside the window, then equity 1,529 + 500
        db.add(EquitySnapshot(user_id=user_id, equity=2_029.0, net_deposits=500.0, created_at=now))
    day = client.get("/api/portfolio/history?range=1D", headers=h).json()
    assert day["source"] == "snapshots" and day["range"] == "1D"
    assert 6 <= len(day["points"]) <= 8  # 5-minute buckets over ~30 minutes
    assert day["points"][-1]["equity"] == 2_029.0
    assert day["start_equity"] == pytest.approx(day["points"][0]["equity"])
    # change excludes the $500 deposit
    assert day["change"] == pytest.approx(2_029.0 - 500.0 - day["start_equity"], abs=0.01)
    everything = client.get("/api/portfolio/history?range=ALL", headers=h).json()
    assert everything["points"][0]["equity"] == 900.0  # the 40-day-old point is in ALL but not 1D or 1M
    assert client.get("/api/portfolio/history?range=1M", headers=h).json()["points"][0]["equity"] != 900.0
    assert client.get("/api/portfolio/history?range=5D", headers=h).status_code == 422
    empty_h, _ = _signup(client, "nohistory@example.com")
    assert client.get("/api/portfolio/history", headers=empty_h).json()["points"] == []


# --------------------------------------------------------------------------
# activity
# --------------------------------------------------------------------------
def test_activity_is_newest_first_with_strategy_names(client):
    h, user_id = _signup(client, "activity@example.com")
    t0 = datetime.now(UTC) + timedelta(seconds=5)  # newer than the seeded book's orders
    with session_scope() as db:
        ids = _seed_book(db, user_id)
        db.add_all([
            OrderRecord(user_id=user_id, strategy_id=ids["trader"], broker="paper", symbol="AAPL", side="buy", qty=6,
                        notional=6 * 150, status="filled", created_at=t0 + timedelta(minutes=1)),
            OrderRecord(user_id=user_id, strategy_id=ids["practice"], broker="paper", symbol="AAPL", side="buy", qty=3,
                        notional=3 * 150, status="filled", created_at=t0 + timedelta(minutes=2)),
            OrderRecord(user_id=user_id, strategy_id=None, broker="paper", symbol="BTC/USD", side="buy", qty=0.5,
                        notional=10_000, status="filled", created_at=t0 + timedelta(minutes=3)),
        ])
    orders = client.get("/api/portfolio/activity?limit=3", headers=h).json()["orders"]
    assert len(orders) == 3
    assert [(o["symbol"], o["strategy"]["type"] if o["strategy"] else None) for o in orders] == [
        ("BTC/USD", None), ("AAPL", "practice"), ("AAPL", "auto")]
    times = [o["created_at"] for o in orders]
    assert times == sorted(times, reverse=True)
    everything = client.get("/api/portfolio/activity", headers=h).json()["orders"]
    names = {o["strategy"]["name"] for o in everything if o["strategy"]}
    assert names == {"Stocks AI auto-trader", "Apple to the peak", "Trend on MSFT"}
    btc = next(o for o in everything if o["symbol"] == "BTC/USD")
    assert btc["strategy"] is None and btc["asset_class"] == "crypto" and btc["price"] == 20_000
    assert client.get("/api/portfolio/activity?limit=0", headers=h).status_code == 422


# --------------------------------------------------------------------------
# live stream
# --------------------------------------------------------------------------
def _events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def test_stream_ticks_and_pushes_new_orders_live(client, monkeypatch):
    h, user_id = _signup(client, "stream@example.com")
    with session_scope() as db:
        ids = _seed_book(db, user_id)
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        # While the client is watching, the auto-trader buys something.
        sleeps.append(seconds)
        with session_scope() as db:
            db.add(OrderRecord(user_id=user_id, strategy_id=ids["trader"], broker="paper", symbol="NVDA",
                               side="buy", qty=1.5, notional=1.5 * px("NVDA"), status="filled"))

    monkeypatch.setattr(portfolio_service, "_sleep", fake_sleep)
    with client.stream("GET", "/api/portfolio/stream?max_ticks=2&interval=2", headers=h) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        events = _events(r)
    assert [e["type"] for e in events] == ["tick", "activity", "tick"]
    assert sleeps == [2.0]
    tick = events[0]
    assert tick["ts"] and tick["equity"] > 0 and {p["symbol"] for p in tick["positions"]} == {"AAPL", "MSFT", "BTC/USD"}
    assert tick["strategies_running"] == 3
    order = events[1]["order"]
    assert order["symbol"] == "NVDA" and order["side"] == "buy"
    assert order["strategy"] == {"type": "auto", "id": ids["trader"], "name": "Stocks AI auto-trader"}
    # orders placed *before* the stream began (the seeded MSFT ones) are not replayed as activity
    assert not any(e["type"] == "activity" and e["order"]["symbol"] == "MSFT" for e in events)
    # two ticks inside the same minute -> one equity snapshot
    with session_scope() as db:
        assert db.query(EquitySnapshot).filter_by(user_id=user_id).count() == 1


def test_stream_cursor_sends_each_order_once():
    settings = get_settings()
    with session_scope() as db:
        user = _new_user(db)
        user_id = user.id
    cursor = StreamCursor(since=datetime.now(UTC) - timedelta(seconds=1), seen={})
    with session_scope() as db:
        db.add(OrderRecord(user_id=user_id, broker="paper", symbol="AAPL", side="buy", qty=1, notional=1,
                           status="filled"))
    first = tick_events(settings, user_id, cursor)
    second = tick_events(settings, user_id, cursor)
    assert [e["type"] for e in first] == ["activity", "tick"]
    assert [e["type"] for e in second] == ["tick"]


class _DownBroker(BrokerProvider):
    name, is_paper = "down", True

    def get_account(self) -> Account:
        raise BrokerError("503 maintenance")

    def get_positions(self) -> list[Position]:
        raise BrokerError("503 maintenance")

    def submit_order(self, order: OrderRequest) -> OrderResult:
        raise BrokerError("503 maintenance")


def test_stream_survives_a_broker_outage_and_ends_for_deleted_accounts():
    settings = get_settings()
    with session_scope() as db:
        user_id = _new_user(db).id
    cursor = StreamCursor(since=datetime.now(UTC), seen={})
    events = tick_events(settings, user_id, cursor, broker_factory=lambda db, u, s: _DownBroker())
    assert events == [{"type": "error", "message": "Couldn't reach your broker: 503 maintenance", "fatal": False}]
    gone = tick_events(settings, str(uuid.uuid4()), cursor)
    assert gone[0]["type"] == "error" and gone[0]["fatal"] is True


def test_summary_broker_outage_is_a_502(client, monkeypatch):
    from central_trading.api.routers import portfolio as router_mod

    h, _ = _signup(client, "outage@example.com")
    monkeypatch.setattr(router_mod, "_svc", lambda db, settings, user: PortfolioService(db, settings, user,
                                                                                         broker=_DownBroker()))
    r = client.get("/api/portfolio/summary", headers=h)
    assert r.status_code == 502 and "maintenance" in r.json()["detail"]


# --------------------------------------------------------------------------
# cash out (paper)
# --------------------------------------------------------------------------
def test_cash_out_needs_explicit_confirmation(client):
    h, _ = _signup(client, "careful@example.com")
    assert client.post("/api/portfolio/cash-out", json={}, headers=h).status_code == 400
    assert client.post("/api/portfolio/cash-out", json={"confirm": False}, headers=h).status_code == 400


def test_cash_out_pauses_everything_and_sells_every_position(client):
    h, user_id = _signup(client, "cashout@example.com")
    with session_scope() as db:
        ids = _seed_book(db, user_id)
        draft = PracticeStrategy(user_id=user_id, asset_class="crypto", name="draft", instructions="x",
                                 program={}, status="draft", state={})
        db.add(draft)
        db.flush()
        draft_id = draft.id
    before = client.get("/api/portfolio/summary", headers=h).json()
    r = client.post("/api/portfolio/cash-out", json={"confirm": True}, headers=h)
    assert r.status_code == 200
    out = r.json()
    assert out["blocked"] is False
    assert out["paused"] == {"auto": 1, "practice": 1, "strategy": 1}
    assert {(o["symbol"], o["side"], o["status"]) for o in out["orders"]} == {
        ("AAPL", "sell", "filled"), ("MSFT", "sell", "filled"), ("BTC/USD", "sell", "filled")}
    assert all(o["reason"] == CASH_OUT_REASON and o["cash_out"] and o["strategy"] is None for o in out["orders"])
    btc = next(o for o in out["orders"] if o["symbol"] == "BTC/USD")
    assert btc["qty"] == 0.5
    # everything is cash now (minus 5 bps paper slippage)
    assert out["equity"] == pytest.approx(out["cash"])
    assert out["cash"] == pytest.approx(before["equity"], rel=1e-3)
    assert "Paused 3 strategies" in out["message"] and "Transfers" in out["message"]

    after = client.get("/api/portfolio/summary", headers=h).json()
    assert after["positions"] == [] and after["strategies_running"] == 0
    with session_scope() as db:
        assert db.get(AutoTrader, ids["trader"]).status == "paused"
        assert db.get(AutoTrader, ids["trader"]).holdings == {}  # no phantom holdings on resume
        assert db.get(AutoTrader, ids["paused_trader"]).status == "paused"
        practice = db.get(PracticeStrategy, ids["practice"])
        assert practice.status == "paused"
        leg = practice.state["AAPL"]
        assert leg["status"] == "sold" and leg["exit_reason"] == CASH_OUT_REASON and leg["exit_price"] > 0
        assert db.get(Strategy, ids["legacy"]).status == "paused"
        assert db.get(PracticeStrategy, draft_id).status == "draft"  # drafts aren't running; left alone
        recs = list(db.scalars(select(OrderRecord).where(OrderRecord.user_id == user_id,
                                                         OrderRecord.reason == CASH_OUT_REASON)))
        assert len(recs) == 3 and all(r.strategy_id is None for r in recs)

    # Later the user buys MSFT by hand: the old strategy's pre-cash-out orders don't claim it.
    with session_scope() as db:
        acct = db.get(PaperAccount, user_id)
        acct.positions = {"MSFT": {"qty": 2.0, "avg_price": 300.0}}
    msft = client.get("/api/portfolio/summary", headers=h).json()["positions"][0]
    assert msft["symbol"] == "MSFT" and msft["managed_by"] is None

    # Nothing left: a second cash-out is a harmless no-op with a clear message.
    with session_scope() as db:
        db.get(PaperAccount, user_id).positions = {}
    again = client.post("/api/portfolio/cash-out", json={"confirm": True}, headers=h).json()
    assert again["orders"] == [] and "nothing to sell" in again["message"]


def test_cash_out_bypasses_pre_trade_risk_checks():
    """Liquidation must work even where check_orders would refuse (tiny order, crypto disabled)."""
    settings = get_settings().model_copy(update={"flag_crypto_trading": False})
    with session_scope() as db:
        user = _new_user(db)
        db.add(PaperAccount(user_id=user.id, cash=0.0, positions={
            "BTC/USD": {"qty": 0.00001, "avg_price": 1.0},  # worth well under the $1 minimum order
            "AAPL": {"qty": 0.001, "avg_price": 1.0},
        }))
        db.flush()
        out = PortfolioService(db, settings, user).cash_out()
        assert {o["symbol"]: o["status"] for o in out["orders"]} == {"BTC/USD": "filled", "AAPL": "filled"}
        assert db.get(PaperAccount, user.id).positions == {}


def test_cash_out_respects_kill_switches_but_still_pauses():
    for update, halted in (({"trading_kill_switch": True}, False), ({}, True)):
        settings = get_settings().model_copy(update=update)
        with session_scope() as db:
            user = _new_user(db, trading_halted=halted)
            db.add(PaperAccount(user_id=user.id, cash=0.0, positions={"AAPL": {"qty": 1.0, "avg_price": 1.0}}))
            trader = AutoTrader(user_id=user.id, asset_class="stocks", status="active", settings={}, holdings={"AAPL": 1})
            db.add(trader)
            db.flush()
            out = PortfolioService(db, settings, user).cash_out()
            assert out["blocked"] is True and out["orders"] == [] and out["paused"]["auto"] == 1
            assert "no orders were sent" in out["message"]
            assert db.get(PaperAccount, user.id).positions == {"AAPL": {"qty": 1.0, "avg_price": 1.0}}
            assert trader.status == "paused" and trader.holdings == {"AAPL": 1}


class _FlakyPaper(PaperBroker):
    """Paper broker whose AAPL sell fails (e.g. a halted stock)."""

    def submit_order(self, order: OrderRequest) -> OrderResult:
        if order.symbol == "AAPL":
            raise BrokerError("AAPL is halted")
        return super().submit_order(order)


def test_one_failed_sale_does_not_stop_the_rest():
    with session_scope() as db:
        user = _new_user(db)
        db.add(PaperAccount(user_id=user.id, cash=0.0, positions={
            "AAPL": {"qty": 1.0, "avg_price": 1.0}, "MSFT": {"qty": 1.0, "avg_price": 1.0}}))
        db.add(AutoTrader(user_id=user.id, asset_class="stocks", status="active", settings={},
                          holdings={"AAPL": 1.0, "MSFT": 1.0}))
        db.flush()
        broker = _FlakyPaper(db, user.id, px)
        out = PortfolioService(db, get_settings(), user, broker=broker).cash_out()
        status = {o["symbol"]: (o["status"], o["reason"]) for o in out["orders"]}
        assert status["MSFT"] == ("filled", CASH_OUT_REASON)
        assert status["AAPL"][0] == "error" and "halted" in status["AAPL"][1]
        assert "1 order failed" in out["message"]
        trader = db.scalar(select(AutoTrader).where(AutoTrader.user_id == user.id))
        assert trader.holdings == {"AAPL": 1.0}  # still owns what couldn't be sold


# --------------------------------------------------------------------------
# Alpaca account (MockTransport)
# --------------------------------------------------------------------------
class _FakeAlpaca:
    def __init__(self, history_status: int = 200) -> None:
        self.requests: list[httpx.Request] = []
        self.history_status = history_status
        self.closed = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method
        if path == "/v2/account":
            return httpx.Response(200, json={"equity": "10500.00", "cash": "2000.00", "buying_power": "4000.00",
                                             "last_equity": "10000.00", "currency": "USD", "status": "ACTIVE"})
        if path == "/v2/positions" and method == "GET":
            if self.closed:
                return httpx.Response(200, json=[])
            return httpx.Response(200, json=[
                {"symbol": "AAPL", "qty": "10", "avg_entry_price": "150", "market_value": "1600", "unrealized_pl": "100"},
                {"symbol": "BTCUSD", "qty": "0.1", "avg_entry_price": "60000", "market_value": "6500",
                 "unrealized_pl": "500"},
                # long put of a put spread: 2 contracts at $4.00 now ($800), bought at $5.00
                {"symbol": "SPY260116P00550000", "qty": "2", "avg_entry_price": "5.00", "market_value": "800",
                 "unrealized_pl": "-200"},
            ])
        if path == "/v2/positions" and method == "DELETE":
            assert request.url.params["cancel_orders"] == "true"
            self.closed = True
            return httpx.Response(207, json=[
                {"symbol": "AAPL", "status": 200, "body": {"id": "o-1", "status": "accepted", "symbol": "AAPL",
                                                           "qty": "10", "side": "sell"}},
                {"symbol": "BTCUSD", "status": 200, "body": {"id": "o-2", "status": "filled", "symbol": "BTCUSD",
                                                             "qty": "0.1", "side": "sell",
                                                             "filled_avg_price": "65100"}},
                {"symbol": "SPY260116P00550000", "status": 403,
                 "body": {"code": 40310000, "message": "insufficient options level"}},
            ])
        if path == "/v2/account/portfolio/history":
            if self.history_status != 200:
                return httpx.Response(self.history_status, json={"message": "nope"})
            base = 1_764_000_000
            return httpx.Response(200, json={
                "timestamp": [base, base + 300, base + 600, base + 900],
                "equity": [0, 10_000.0, None, 10_250.5],  # leading zero (before funding) and a gap
                "profit_loss": [0, 0, 0, 250.5], "base_value": 10_000.0, "timeframe": "5Min",
            })
        return httpx.Response(404, json={"message": f"unexpected {method} {path}"})

    def broker(self) -> AlpacaBroker:
        client = httpx.Client(base_url="https://paper-api.alpaca.markets", transport=httpx.MockTransport(self.handler))
        return AlpacaBroker("key", "secret", paper=True, client=client)


def test_alpaca_summary_uses_brokers_day_baseline_and_detects_options():
    fake = _FakeAlpaca()
    with session_scope() as db:
        user = _new_user(db)
        s = PortfolioService(db, get_settings(), user, broker=fake.broker()).summary(record_snapshot=False)
    assert s["broker"] == "alpaca" and s["is_paper"] is True
    assert (s["equity"], s["cash"], s["buying_power"]) == (10_500, 2_000, 4_000)
    assert s["day_change"] == 500 and s["day_change_pct"] == pytest.approx(5.0)  # vs Alpaca's last_equity
    pos = {p["symbol"]: p for p in s["positions"]}
    assert pos["BTC/USD"]["asset_class"] == "crypto" and pos["BTC/USD"]["price"] == pytest.approx(65_000)
    opt = pos["SPY260116P00550000"]
    assert opt["asset_class"] == "options"
    assert opt["price"] == pytest.approx(4.0)  # per-share premium, not per contract
    assert opt["unrealized_pl_pct"] == pytest.approx(-20.0)  # -200 on a $1,000 cost basis
    assert all(r.headers["APCA-API-KEY-ID"] == "key" for r in fake.requests)


def test_alpaca_history_comes_from_the_broker():
    fake = _FakeAlpaca()
    with session_scope() as db:
        user = _new_user(db)
        hist = PortfolioService(db, get_settings(), user, broker=fake.broker()).history("1D")
    assert hist["source"] == "alpaca"
    assert [p["equity"] for p in hist["points"]] == [10_000.0, 10_250.5]
    assert hist["change"] == pytest.approx(250.5) and hist["change_pct"] == pytest.approx(2.505)
    req = next(r for r in fake.requests if r.url.path == "/v2/account/portfolio/history")
    assert dict(req.url.params) == {"period": "1D", "timeframe": "5Min", "intraday_reporting": "continuous"}
    with session_scope() as db:
        user = _new_user(db)
        PortfolioService(db, get_settings(), user, broker=fake.broker()).history("1Y")
    year = [r for r in fake.requests if r.url.path == "/v2/account/portfolio/history"][-1]
    assert dict(year.url.params) == {"period": "1A", "timeframe": "1D"}


def test_alpaca_history_falls_back_to_snapshots_when_unavailable():
    fake = _FakeAlpaca(history_status=422)
    with session_scope() as db:
        user = _new_user(db)
        db.add(EquitySnapshot(user_id=user.id, equity=123.0, created_at=datetime.now(UTC) - timedelta(minutes=1)))
        db.flush()
        hist = PortfolioService(db, get_settings(), user, broker=fake.broker()).history("1D")
    assert hist["source"] == "snapshots" and hist["points"][0]["equity"] == 123.0


def test_alpaca_cash_out_uses_close_all_and_records_each_result():
    fake = _FakeAlpaca()
    with session_scope() as db:
        user = _new_user(db)
        db.add(AutoTrader(user_id=user.id, asset_class="crypto", status="active", settings={},
                          holdings={"BTC/USD": 0.1}))
        db.flush()
        out = PortfolioService(db, get_settings(), user, broker=fake.broker()).cash_out(
            now=datetime(2026, 11, 29, 17, 0, tzinfo=UTC))  # a Sunday: stock orders wait for Monday
        orders = {o["symbol"]: o for o in out["orders"]}
        assert orders["AAPL"]["status"] == "accepted" and orders["AAPL"]["broker_order_id"] == "o-1"
        assert orders["AAPL"]["notional"] == pytest.approx(1_600)
        assert orders["BTC/USD"]["status"] == "filled" and orders["BTC/USD"]["price"] == pytest.approx(65_100)
        opt = orders["SPY260116P00550000"]
        assert opt["status"] == "error" and "options level" in opt["reason"]
        # Alpaca (even paper) queues stock orders on a Sunday; the built-in paper broker wouldn't
        assert "1 order failed" in out["message"] and "fill at the next open" in out["message"]
        trader = db.scalar(select(AutoTrader).where(AutoTrader.user_id == user.id))
        assert trader.status == "paused" and trader.holdings == {}
        recs = list(db.scalars(select(OrderRecord).where(OrderRecord.user_id == user.id)))
        assert len(recs) == 3 and {r.broker for r in recs} == {"alpaca"}
    assert any(r.method == "DELETE" for r in fake.requests)
