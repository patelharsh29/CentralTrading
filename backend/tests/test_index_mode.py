"""Index mode: when no model has shown skill, the auto-trader holds the benchmark.

The rule is fixed in advance (``choose_mode``): ML if it passes the skill
test, else the factor rules if *they* pass, else SPY/BTC. These tests pin
the rule, the sizing of the single-fund book, and that a real start/rebalance
buys only the benchmark with an honest order reason.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete

from central_trading.accounts.models import User
from central_trading.autotrader.models import ModelRun
from central_trading.autotrader.portfolio import build_portfolio
from central_trading.autotrader.schemas import VOL_TARGET, AutoTraderSettings
from central_trading.autotrader.service import AutoTraderService, ModelService, choose_mode
from central_trading.config import get_settings
from central_trading.db import session_scope
from central_trading.trading.models import OrderRecord


@pytest.mark.parametrize("ml,factor,bench,expected", [
    (True, True, True, "ml_ensemble"),
    (True, False, True, "ml_ensemble"),
    (False, True, True, "factor_rules"),
    (False, False, True, "index"),
    (False, False, False, "factor_rules"),  # no benchmark data: nothing better to hold
])
def test_choose_mode_truth_table(ml, factor, bench, expected):
    assert choose_mode(ml, factor, bench) == expected


def _index_pick(symbol="SPY"):
    return [{"symbol": symbol, "rank": 1, "percentile": 100.0, "is_index": True}]


@pytest.mark.parametrize("risk", ["conservative", "moderate", "aggressive"])
def test_index_book_is_vol_targeted_and_uncapped(risk):
    s = AutoTraderSettings(allocation=10_000, risk_level=risk, max_position_pct=0.15)
    plan = build_portfolio(_index_pick(), {"SPY": 0.16}, s, "stocks")
    expected = min(1.0, VOL_TARGET["stocks"][risk] / 0.16)
    assert len(plan.targets) == 1 and plan.targets[0].symbol == "SPY"
    # Not capped at max_position_pct (0.15): one diversified fund is the whole book.
    assert plan.targets[0].weight == pytest.approx(expected)
    assert plan.invested <= 1.0


def test_index_book_never_levers_in_calm_markets():
    s = AutoTraderSettings(allocation=10_000, risk_level="aggressive")
    plan = build_portfolio(_index_pick(), {"SPY": 0.05}, s, "stocks")
    assert plan.targets[0].weight == pytest.approx(1.0)


def test_crypto_index_respects_the_trend_regime():
    s = AutoTraderSettings(allocation=10_000)
    off = build_portfolio(_index_pick("BTC/USD"), {"BTC/USD": 0.5}, s, "crypto", regime={"exposure": 0.0})
    half = build_portfolio(_index_pick("BTC/USD"), {"BTC/USD": 0.5}, s, "crypto", regime={"exposure": 0.5})
    assert off.targets == []
    assert half.targets[0].weight == pytest.approx(min(1.0, VOL_TARGET["crypto"]["moderate"] * 0.5 / 0.5))


@pytest.fixture()
def index_run():
    """A stored picks run in index mode, newest by far, removed afterwards."""
    later = datetime.now(timezone.utc) + timedelta(days=3650)
    result = {"as_of": later.isoformat(), "model_used": "index", "skill": False, "ml_skill": False,
              "factor_skill": False, "index_symbol": "SPY", "index_name": "SPDR S&P 500 ETF",
              "universe_size": 2, "models": [], "track_record": {},
              "picks": [{"symbol": "AAPL", "rank": 1, "percentile": 100.0, "score": 1.0, "drivers": []},
                        {"symbol": "MSFT", "rank": 2, "percentile": 50.0, "score": 0.0, "drivers": []}]}
    with session_scope() as s:
        s.execute(delete(ModelRun).where(ModelRun.asset_class == "stocks"))
        run = ModelRun(asset_class="stocks", kind="picks", result=result, created_at=later)
        s.add(run)
        s.flush()
        run_id = run.id
    yield run_id
    with session_scope() as s:
        s.execute(delete(ModelRun).where(ModelRun.id == run_id))


def test_start_in_index_mode_buys_only_the_benchmark(index_run):
    with session_scope() as db:
        user = User(email="index-mode@example.com", password_hash="x", display_name="Index", tier="pro")
        db.add(user)
        db.commit()  # as in the app: the user exists before any trading (SQLite has one writer)
        svc = AutoTraderService(db, get_settings(), user, models=ModelService(get_settings()))
        trader = svc.start("stocks", AutoTraderSettings(allocation=20_000, max_position_pct=0.15))["trader"]
        assert set(trader.holdings) == {"SPY"}  # the ranked picks (AAPL, MSFT) are not traded
        orders = db.query(OrderRecord).filter(OrderRecord.user_id == user.id).all()
        assert orders and all(o.symbol == "SPY" for o in orders)
        assert "index mode" in orders[0].reason
        # Well above the 15% per-stock cap: the risk layer accepts the single-fund book.
        assert sum(o.notional for o in orders if o.status != "rejected") > 0.15 * 20_000
