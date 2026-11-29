from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from central_trading.api.app import create_app
from central_trading.brokers.base import Account, OrderRequest, Position
from central_trading.engine_client import EngineClient
from central_trading.risk import RiskLimits, check_orders
from central_trading.trading.strategy import StrategySpec, engine_config, parse_with_rules

engine_built = pytest.mark.skipif(not EngineClient().available, reason="C++ engine not built")


def test_keyword_parser_understands_common_prompts():
    spec = parse_with_rules("Conservative trend following on big tech, hold for months, react to news")
    assert spec.style == "trend" and spec.risk_level == "conservative" and spec.horizon == "months"
    assert "AAPL" in spec.symbols and spec.use_sentiment and not spec.allow_short
    crypto = parse_with_rules("aggressive bitcoin and ethereum momentum")
    assert set(crypto.symbols) >= {"BTC/USD", "ETH/USD"} and crypto.risk_level == "aggressive"


def test_spec_validation_and_engine_mapping():
    spec = StrategySpec(name="x", summary="y", symbols=["aapl", "btcusd", "not a ticker!"], style="sentiment")
    assert spec.symbols == ["AAPL", "BTC/USD"]
    cfg = engine_config(spec)
    assert cfg.rules[0] == "sentiment@2" and cfg.long_only and cfg.slippage_bps == 15.0
    assert engine_config(StrategySpec(name="c", summary="", symbols=["BTC/USD"])).periods_per_year == 365


ACCOUNT = Account(equity=100_000, cash=100_000, buying_power=100_000)


def test_risk_kill_switch_and_live_gate():
    order = [OrderRequest("AAPL", 10, "buy")]
    assert not check_orders(order, ACCOUNT, [], {"AAPL": 100}, RiskLimits(kill_switch=True), broker_is_paper=True)[0].approved
    live = check_orders(order, ACCOUNT, [], {"AAPL": 100}, RiskLimits(), broker_is_paper=False)[0]
    assert not live.approved and "Live" in live.reason


def test_risk_blocks_shorts_and_clips_oversized_buys():
    no_short = check_orders([OrderRequest("AAPL", 5, "sell")], ACCOUNT, [], {"AAPL": 100}, RiskLimits(), broker_is_paper=True)
    assert not no_short[0].approved
    big = check_orders([OrderRequest("AAPL", 900, "buy")], ACCOUNT, [], {"AAPL": 100},
                       RiskLimits(max_position_pct=0.25), broker_is_paper=True)[0]
    assert big.approved and big.order.qty == pytest.approx(250)  # clipped to 25% of equity


def test_daily_loss_limit_only_allows_risk_reduction():
    held = [Position("AAPL", 100, 100, 10_000, 0)]
    limits = RiskLimits(max_daily_loss_pct=0.05)
    buy, sell = OrderRequest("AAPL", 10, "buy"), OrderRequest("AAPL", 10, "sell")
    out = check_orders([buy, sell], ACCOUNT, held, {"AAPL": 100}, limits, broker_is_paper=True, day_pnl_pct=-0.06)
    assert [d.approved for d in out] == [False, True]


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def _token(client, email):
    return client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]


def test_free_tier_strategy_limit(client):
    h = {"Authorization": f"Bearer {_token(client, 'limit@example.com')}"}
    assert client.post("/api/trading/strategies", json={"prompt": "trend on SPY"}, headers=h).status_code == 201
    second = client.post("/api/trading/strategies", json={"prompt": "momentum on QQQ"}, headers=h)
    assert second.status_code == 403 and "upgrade" in second.json()["detail"]


@engine_built
def test_backtest_rebalance_and_bank_deposit(client):
    h = {"Authorization": f"Bearer {_token(client, 'trader@example.com')}"}
    s = client.post("/api/trading/strategies", json={"prompt": "moderate trend following on AAPL and MSFT using news"},
                    headers=h).json()
    assert s["parser"] == "rules" and s["spec"]["symbols"] == ["AAPL", "MSFT"]

    bt = client.post(f"/api/trading/strategies/{s['id']}/backtest", json={"years": 2}, headers=h).json()
    assert {"metrics", "benchmark", "equity_curve", "deflated_sharpe"} <= bt.keys()
    assert bt["trials"] == 1 and bt["equity_curve"][0]["date"]
    assert client.get(f"/api/trading/backtests/{bt['id']}", headers=h).status_code == 200

    rb = client.post(f"/api/trading/strategies/{s['id']}/rebalance", headers=h).json()
    acct = client.get("/api/trading/account", headers=h).json()
    assert acct["broker"] == "paper" and acct["is_paper"]
    filled = [o for o in rb["orders"] if o["status"] == "filled"]
    assert len(acct["positions"]) == len({o["symbol"] for o in filled if o["side"] == "buy"})

    token = client.post("/api/banking/link-token", headers=h).json()["link_token"]
    link = client.post("/api/banking/links", json={"public_token": token}, headers=h).json()
    before = acct["account"]["cash"]
    client.post("/api/banking/transfers", json={"bank_link_id": link["id"], "direction": "deposit", "amount": 5000}, headers=h)
    after = client.get("/api/trading/account", headers=h).json()["account"]["cash"]
    assert after == pytest.approx(before + 5000)
    assert client.get("/api/trading/fees", headers=h).json()["enabled"] is False


def test_predictions_are_gated_by_plan(client):
    free = {"Authorization": f"Bearer {_token(client, 'free-pred@example.com')}"}
    assert client.get("/api/trading/predictions?symbols=AAPL", headers=free).status_code == 403
    owner = client.post("/api/auth/login", json={"email": "owner@example.com", "password": "correct-horse-1"})
    if owner.status_code != 200:
        owner = client.post("/api/auth/signup", json={"email": "owner@example.com", "password": "correct-horse-1"})
    h = {"Authorization": f"Bearer {owner.json()['token']}"}
    body = client.get("/api/trading/predictions?symbols=PREDA,PREDB", headers=h).json()
    assert [p["symbol"] for p in body["predictions"]] == ["PREDA", "PREDB"]
    assert "accuracy" in body["overall"] and body["predictions"][0]["drivers"]


def test_prediction_first_defaults():
    spec = parse_with_rules("trade big tech for me")
    assert spec.style == "prediction" and spec.use_ml and spec.long_bias and spec.stop_loss_atr == 0
    cfg = engine_config(spec)
    assert cfg.rules[0] == "external@3" and "hold@1" in cfg.rules
    assert cfg.stop_atr_multiple == 0 and cfg.halt_bars == 21 and cfg.max_drawdown == 0.20
    live = engine_config(spec, live=True)
    assert live.max_drawdown == 0 and live.halt_bars == 0  # live kill switch is account-based
    dips = parse_with_rules("buy the dip in consumer stocks")
    assert dips.style == "mean_reversion" and dips.stop_loss_atr == 3.0 and "hold@1" not in engine_config(dips).rules
    crypto = parse_with_rules("bitcoin and ethereum predictions")
    assert "hold@1" not in engine_config(crypto).rules  # no long bias for crypto-only


@engine_built
def test_live_kill_switch_pauses_strategy_on_account_drawdown(client):
    from central_trading.db import session_scope
    from central_trading.trading.models import EquitySnapshot

    h = {"Authorization": f"Bearer {_token(client, 'drawdown@example.com')}"}
    me = client.get("/api/auth/me", headers=h).json()
    s = client.post("/api/trading/strategies", json={"prompt": "trend following on SPY"}, headers=h).json()
    with session_scope() as db:  # the account was once worth 200k; paper equity is now 100k: -50%
        db.add(EquitySnapshot(user_id=me["id"], equity=200_000, net_deposits=0))
    out = client.post(f"/api/trading/strategies/{s['id']}/rebalance", headers=h).json()
    assert out["halted"] and out["kill_switch"]["tripped"]
    assert all(o["side"] == "sell" for o in out["orders"])  # only risk-reducing orders
    assert client.get(f"/api/trading/strategies/{s['id']}", headers=h).json()["status"] == "paused"
