"""End-to-end smoke test of the v2 product surface with synthetic providers.

Walks the path a real user takes: scan the market, look at the AI model,
start an auto-trader, write a practice plan, chat to change it, watch the
portfolio, check options, and cash out. Each step only asserts that the
pieces built by separate modules fit together; the modules' own tests cover
their logic in depth.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from central_trading.api.app import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


@pytest.fixture(scope="module")
def h(client):
    r = client.post("/api/auth/login", json={"email": "owner@example.com", "password": "correct-horse-1"})
    if r.status_code != 200:
        r = client.post("/api/auth/signup", json={"email": "owner@example.com", "password": "correct-horse-1"})
    return {"Authorization": f"Bearer {r.json()['token']}"}


def ok(r, *codes):
    assert r.status_code in (codes or (200,)), f"{r.request.method} {r.request.url.path}: {r.status_code} {r.text[:400]}"
    return r.json() if r.content else None


def test_full_user_journey(client, h):
    stocks = ok(client.get("/api/markets/stocks?limit=20", headers=h))
    assert stocks["total"] >= 20 and stocks["rows"]
    crypto = ok(client.get("/api/markets/crypto?limit=5", headers=h))
    assert crypto["rows"]
    sym = stocks["rows"][0]["symbol"]
    quote = ok(client.get(f"/api/markets/quote?symbol={sym}&range=1M", headers=h))
    assert quote["points"]

    ok(client.get("/api/auto/stocks/model", headers=h))
    started = ok(client.post("/api/auto/stocks/start", headers=h,
                             json={"settings": {"allocation": 20000, "risk_level": "moderate", "max_positions": 5}}), 200, 201)
    trader_id = started["id"]
    assert ok(client.get("/api/auto", headers=h))

    compiled = ok(client.post("/api/practice/compile", headers=h,
                              json={"instructions": "Buy $2000 of AAPL and sell if it drops 10%", "asset_class": "stocks"}))
    assert compiled["program"]["legs"][0]["symbol"] == "AAPL"
    strat = ok(client.post("/api/practice", headers=h, json={"instructions": "Buy $2000 of AAPL and sell if it drops 10%",
                                                             "asset_class": "stocks", "program": compiled["program"]}), 201)
    ok(client.post(f"/api/practice/{strat['id']}/backtest", headers=h, json={"years": 1}))
    ok(client.post(f"/api/practice/{strat['id']}/start", headers=h))

    chat = ok(client.post(f"/api/strategy-chat/practice/{strat['id']}/messages", headers=h, json={"content": "stop loss 5%"}))
    if chat.get("proposal"):
        ok(client.post(f"/api/strategy-chat/proposals/{chat['proposal']['id']}/apply", headers=h))
    ok(client.post(f"/api/strategy-chat/auto/{trader_id}/messages", headers=h, json={"content": "exclude TSLA"}))

    summary = ok(client.get("/api/portfolio/summary", headers=h))
    assert "equity" in summary and "positions" in summary
    ok(client.get("/api/portfolio/history?range=1D", headers=h))
    ok(client.get("/api/portfolio/activity", headers=h))

    ok(client.get("/api/options/scan", headers=h))
    ok(client.get("/api/options/outlook?symbol=SPY", headers=h))

    out = ok(client.post("/api/portfolio/cash-out", headers=h, json={"confirm": True}))
    assert "orders" in out
    after = ok(client.get(f"/api/auto/traders/{trader_id}", headers=h))
    assert after["status"] != "active"
    json.dumps(after)
