"""AI auto-traders: portfolio construction math, backtest honesty, model runs, trading, API.

Everything runs offline: synthetic market data, the built-in paper broker,
and small model zoos (ridge) so the walk-forward finishes in seconds.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from central_trading.accounts.models import User
from central_trading.autotrader import service as svc_mod
from central_trading.autotrader.backtest import performance, simulate_autotrader
from central_trading.autotrader.models import AutoTrader, ModelRun
from central_trading.autotrader.portfolio import (
    MIN_PERCENTILE,
    build_portfolio,
    portfolio_vol,
    regime_exposure,
    vol_target_weights,
)
from central_trading.autotrader.schemas import VOL_TARGET, AutoTraderSettings
from central_trading.autotrader.service import (
    INDEX_ETFS,
    AutoTraderError,
    AutoTraderService,
    ModelService,
    floor_qty,
    holdings_qty,
    is_due,
    run_due_autotraders,
)
from central_trading.config import get_settings
from central_trading.db import session_scope
from central_trading.trading.models import OrderRecord, PaperAccount
from central_trading.universe.service import UniverseService

UTC = timezone.utc


# =============================================================================
# Portfolio construction (pure math)
# =============================================================================
def _cov_vol(w, s, rho):
    s = np.asarray(s)
    corr = np.full((len(s), len(s)), rho)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(s, s) * corr
    w = np.asarray(w)
    return float(np.sqrt(w @ cov @ w))


def test_portfolio_vol_matches_covariance_formula():
    w, s = [0.2, 0.3, 0.1, 0.25], [0.2, 0.35, 0.5, 0.15]
    for rho in (0.0, 0.5, 0.7, 1.0):
        assert portfolio_vol(w, s, rho) == pytest.approx(_cov_vol(w, s, rho), rel=1e-12)


def test_inverse_vol_weights_hit_the_target_exactly():
    vols = [0.20, 0.30, 0.40, 0.25, 0.60, 0.35, 0.45, 0.50]
    w = vol_target_weights(vols, target_vol=0.15, rho=0.5, cap=1.0)
    # Inverse-vol: every holding contributes the same stand-alone risk.
    contrib = [wi * si for wi, si in zip(w, vols)]
    assert max(contrib) == pytest.approx(min(contrib))
    assert portfolio_vol(w, vols, 0.5) == pytest.approx(0.15, rel=1e-9)
    assert sum(w) <= 1.0 + 1e-12


def test_caps_redistribute_risk_to_uncapped_names():
    vols = [0.05, 0.30, 0.30, 0.30]  # the low-vol name would get a huge weight uncapped
    w = vol_target_weights(vols, target_vol=0.15, rho=0.5, cap=0.25)
    assert max(w) <= 0.25 + 1e-12
    assert w[0] == pytest.approx(0.25)
    # Water-filling keeps the target reachable via the others, here without leverage.
    assert portfolio_vol(w, vols, 0.5) == pytest.approx(0.15, rel=1e-6) or sum(w) == pytest.approx(1.0)


def test_no_leverage_when_target_needs_more_than_100_percent():
    vols = [0.08, 0.09, 0.10]  # very calm names: 15% vol would need ~170% invested
    w = vol_target_weights(vols, target_vol=0.15, rho=0.5, cap=1.0)
    assert sum(w) == pytest.approx(1.0)
    assert portfolio_vol(w, vols, 0.5) < 0.15
    # Proportions are still inverse-vol.
    assert w[0] / w[2] == pytest.approx(0.10 / 0.08)


def test_weights_edge_cases():
    assert vol_target_weights([], 0.15, 0.5, 0.2) == []
    assert vol_target_weights([0.2, 0.3], 0.0, 0.5, 0.2) == [0.0, 0.0]
    with pytest.raises(ValueError):
        vol_target_weights([0.2, float("nan")], 0.15, 0.5, 0.2)
    with pytest.raises(ValueError):
        vol_target_weights([0.2, 0.0], 0.15, 0.5, 0.2)


def _picks(n, start_pct=100.0):
    return [{"symbol": f"S{i:02d}", "name": f"Stock {i}", "rank": i + 1, "score": float(n - i),
             "percentile": start_pct * (n - 1 - i) / (n - 1), "drivers": [{"factor": "mom_12_1", "value": 0.4,
                                                                           "effect": "+"}]}
            for i in range(n)]


def test_build_portfolio_selection_rules():
    picks = _picks(20)
    vols = {p["symbol"]: 0.3 for p in picks}
    vols["S02"] = None  # no forecast -> skipped
    s = AutoTraderSettings(allocation=10_000, max_positions=5, max_position_pct=0.3, exclude=["S00"])
    plan = build_portfolio(picks, vols, s, "stocks")
    assert [t.symbol for t in plan.targets] == ["S01", "S03", "S04", "S05", "S06"]
    assert plan.skipped["S00"] == "excluded by you"
    assert "volatility" in plan.skipped["S02"]
    assert plan.forecast_vol == pytest.approx(VOL_TARGET["stocks"]["moderate"], rel=1e-6)
    assert all(t.weight <= 0.3 + 1e-12 for t in plan.targets)
    assert plan.targets[0].drivers and plan.targets[0].rank == 2
    json.dumps(plan.to_dict())


def test_build_portfolio_never_holds_bottom_half_names():
    picks = _picks(10)
    vols = {p["symbol"]: 0.3 for p in picks}
    plan = build_portfolio(picks, vols, AutoTraderSettings(allocation=1000, max_positions=50), "stocks")
    assert all(p["percentile"] >= MIN_PERCENTILE for p in picks if p["symbol"] in plan.weights)
    assert len(plan.targets) == 5
    assert any("top half" in n for n in plan.notes)


def test_build_portfolio_skips_unpriced_symbols():
    picks = _picks(10)
    vols = {p["symbol"]: 0.3 for p in picks}
    prices = {p["symbol"]: 10.0 for p in picks}
    prices["S00"] = 0.0
    plan = build_portfolio(picks, vols, AutoTraderSettings(allocation=1000, max_positions=3), "stocks",
                           prices=prices)
    assert "S00" not in plan.weights and plan.skipped["S00"] == "no current price"


def test_crypto_regime_scales_positions_and_risk():
    picks = _picks(30)
    vols = {p["symbol"]: 0.8 for p in picks}
    s = AutoTraderSettings(allocation=5000, max_positions=10, max_position_pct=0.5)
    on = build_portfolio(picks, vols, s, "crypto", regime={"risk_on": True, "exposure": 1.0})
    mixed = build_portfolio(picks, vols, s, "crypto", regime={"risk_on": False, "exposure": 0.5})
    off = build_portfolio(picks, vols, s, "crypto", regime={"risk_on": False, "exposure": 0.0})
    assert len(on.targets) == 10 and len(mixed.targets) == 5 and off.targets == []
    assert on.forecast_vol == pytest.approx(VOL_TARGET["crypto"]["moderate"], rel=1e-6)
    assert mixed.target_vol == pytest.approx(VOL_TARGET["crypto"]["moderate"] * 0.5)
    assert mixed.forecast_vol == pytest.approx(mixed.target_vol, rel=1e-6)
    assert any("risk-off" in n for n in off.notes)
    # Stocks ignore any regime.
    st = build_portfolio(picks, {k: 0.3 for k in vols}, s, "stocks", regime={"exposure": 0.0})
    assert len(st.targets) == 10


def test_regime_exposure_parsing():
    assert regime_exposure(None) == 1.0
    assert regime_exposure({"risk_on": True}) == 1.0
    assert regime_exposure({"risk_on": False}) == 0.0
    assert regime_exposure({"exposure": 0.5}) == 0.5
    assert regime_exposure({"exposure": float("nan")}) == 0.0
    assert regime_exposure({"exposure": 3}) == 1.0


def test_risk_level_changes_size():
    picks = _picks(10)
    vols = {p["symbol"]: 0.4 for p in picks}
    inv = {lvl: build_portfolio(picks, vols, AutoTraderSettings(allocation=1, risk_level=lvl, max_positions=5,
                                                                max_position_pct=1.0), "stocks").invested
           for lvl in ("conservative", "moderate", "aggressive")}
    assert inv["conservative"] < inv["moderate"] < inv["aggressive"]


# =============================================================================
# Backtest
# =============================================================================
def _panel(n_sym=12, n_days=400, seed=0, crypto=False):
    rng = np.random.default_rng(seed)
    freq = "D" if crypto else "B"
    idx = pd.date_range("2020-01-01", periods=n_days, freq=freq, tz="UTC")
    panel = {}
    for i in range(n_sym):
        r = rng.normal(0.0003, 0.01 + 0.002 * i, n_days)
        close = 100 * np.exp(np.cumsum(r))
        panel[f"S{i:02d}"] = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                                           "close": close, "volume": 1e6}, index=idx)
    return panel


def _preds(panel, horizon=5, oracle=True, start=100, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    closes = pd.DataFrame({s: df["close"] for s, df in panel.items()})
    fwd = closes.shift(-horizon) / closes - 1
    for d in closes.index[start:]:
        for s in closes.columns:
            f = fwd.at[d, s]
            score = f if oracle else rng.normal()
            rows.append({"date": d, "symbol": s, "score": 0.0 if pd.isna(score) else score, "factor": rng.normal(),
                         "fwd": f})
    return pd.DataFrame(rows)


def _ewma(df):
    return df["close"].pct_change().rolling(20, min_periods=10).std() * math.sqrt(252)


def test_backtest_shape_and_metrics():
    panel = _panel()
    preds = _preds(panel)
    bench = panel["S00"]["close"]
    out = simulate_autotrader(preds, panel, "stocks", settings=AutoTraderSettings(allocation=1e5, max_positions=4),
                              benchmark=bench, benchmark_name="S00", vol_fn=_ewma, model_used="ml_ensemble")
    assert {"as_of", "curve", "metrics", "benchmark_metrics", "notes"} <= set(out)
    assert out["curve"][0].keys() >= {"date", "equity", "benchmark", "universe"}
    m = out["metrics"]
    assert m["rebalances"] > 10 and m["turnover_annual"] > 0 and m["cost_drag_annual"] > 0
    assert 0 < m["avg_invested"] <= 1.0 + 1e-9
    assert m["avg_positions"] <= 4
    # An oracle (scores = the actual next 5-day return) must beat the universe: sanity check of the plumbing.
    assert m["excess_cagr_vs_universe"] > 0
    json.dumps(out, allow_nan=False)


def test_backtest_costs_reduce_returns():
    panel = _panel(seed=3)
    preds = _preds(panel, oracle=False)
    kw = dict(settings=AutoTraderSettings(allocation=1e5, max_positions=4), vol_fn=_ewma)
    cheap = simulate_autotrader(preds, panel, "stocks", cost_bps=0.0, **kw)
    dear = simulate_autotrader(preds, panel, "stocks", cost_bps=50.0, **kw)
    assert dear["curve"][-1]["equity"] < cheap["curve"][-1]["equity"]
    assert dear["metrics"]["cost_drag_annual"] > cheap["metrics"]["cost_drag_annual"] == 0


def test_backtest_is_causal():
    """Changing prices after day T must not change the equity curve up to T."""
    panel = _panel(seed=5)
    preds = _preds(panel, oracle=False, seed=9)
    kw = dict(settings=AutoTraderSettings(allocation=1e5, max_positions=4), vol_fn=_ewma)
    base = simulate_autotrader(preds, panel, "stocks", **kw)
    cut = panel["S00"].index[300]
    shocked = {s: df.copy() for s, df in panel.items()}
    for df in shocked.values():
        df.loc[df.index > cut, ["open", "high", "low", "close"]] *= 3.0
    alt = simulate_autotrader(preds, shocked, "stocks", **kw)
    a = [p for p in base["curve"] if p["date"] <= cut.date().isoformat()]
    b = [p for p in alt["curve"] if p["date"] <= cut.date().isoformat()]
    assert a == b and len(a) > 100


def test_backtest_crypto_regime_off_holds_cash():
    panel = _panel(crypto=True, n_days=300)
    preds = _preds(panel, oracle=False)
    off = pd.Series(0.0, index=panel["S00"].index)
    out = simulate_autotrader(preds, panel, "crypto", exposure=off, vol_fn=_ewma,
                              settings=AutoTraderSettings(allocation=1e5))
    assert out["metrics"]["avg_invested"] == 0.0
    assert out["curve"][-1]["equity"] == pytest.approx(1e5)
    assert out["assumptions"]["cost_bps"] == 15.0


def test_backtest_without_predictions():
    out = simulate_autotrader(pd.DataFrame(columns=["date", "symbol", "score"]), _panel(), "stocks")
    assert out["curve"] == [] and out["notes"]


def test_performance_summary():
    eq = pd.Series([100, 110, 99, 120], dtype=float)
    p = performance(eq, 252)
    assert p["total_return"] == pytest.approx(0.2)
    assert p["max_drawdown"] == pytest.approx(99 / 110 - 1, abs=1e-4)


# =============================================================================
# Model runs (real ML stack on synthetic data, small)
# =============================================================================
def _small_settings(**kw):
    base = {"stock_model_universe": 25, "crypto_model_universe": 10, "model_history_years": 4}
    base.update(kw)
    return get_settings().model_copy(update=base)


@pytest.fixture(scope="module")
def stock_run():
    ms = ModelService(_small_settings(), models=["ridge"], allow_index=False)
    return ms.refresh("stocks")


@pytest.fixture(scope="module")
def crypto_run():
    ms = ModelService(_small_settings(model_history_years=3), models=["ridge"], allow_index=False)
    return ms.refresh("crypto")


def test_stock_model_run_contract(stock_run):
    r = stock_run.result
    json.dumps(r, allow_nan=False)
    assert r["model_used"] in ("ml_ensemble", "factor_rules")
    assert r["skill"] == (r["model_used"] == "ml_ensemble")
    assert {"as_of", "universe_size", "models", "track_record", "picks"} <= set(r)
    picks = r["picks"]
    assert len(picks) == r["universe_size"] > 10
    assert [p["rank"] for p in picks] == list(range(1, len(picks) + 1))
    assert not {p["symbol"] for p in picks} & INDEX_ETFS  # SPY etc. are the benchmark, not candidates
    for p in picks:
        assert {"symbol", "name", "score", "rank", "percentile", "expected_edge_annual", "drivers"} <= set(p)
        assert 0 <= p["percentile"] <= 100
    assert r["benchmark"] == "SPY" and "backtest_summary" in r


def test_stock_backtest_run_stored(stock_run):
    with session_scope() as db:
        bt = ModelService.latest_run("stocks", "backtest", db)
        assert bt is not None
        r = bt.result
    json.dumps(r, allow_nan=False)
    assert r["curve"] and {"date", "equity", "benchmark"} <= set(r["curve"][0])
    assert r["benchmark"] == "SPY"
    assert r["metrics"]["rebalances"] > 0
    assert set(r["comparison"]) == {"ml_ensemble", "factor_rules"}
    assert any("out-of-sample" in n for n in r["notes"])
    assert r["benchmark_metrics"].get("cagr") is not None


def test_crypto_model_run_contract(crypto_run):
    r = crypto_run.result
    json.dumps(r, allow_nan=False)
    assert r["regime"] and "exposure" in r["regime"]
    assert r["picks"] and all("/" in p["symbol"] for p in r["picks"])
    with session_scope() as db:
        bt = ModelService.latest_run("crypto", "backtest", db).result
    assert bt["assumptions"]["cost_bps"] == 15.0 and bt["benchmark"] == "BTC/USD"


def test_model_status_and_staleness(stock_run, monkeypatch):
    started = []
    monkeypatch.setattr(ModelService, "refresh_in_background", lambda self, c: started.append(c) or True)
    ms = ModelService(_small_settings())
    s = ms.status("stocks")
    assert s["run_id"] == stock_run.id and not s["stale"] and started == []
    later = datetime.now(UTC) + timedelta(days=2)
    assert ModelService.is_stale(stock_run, later)
    # Production default: the API never builds models; the worker does.
    assert ms.latest("stocks", now=later).id == stock_run.id
    assert started == []
    # Dev/tests opt-in: a stale run starts a background build from the API.
    api_builds = ModelService(_small_settings(model_refresh_in_api=True))
    assert api_builds.latest("stocks", now=later).id == stock_run.id
    assert started == ["stocks"]


def test_background_refresh_runs_once(monkeypatch):
    import threading

    gate, calls = threading.Event(), []

    def slow(self, cls, now=None):
        calls.append(cls)
        gate.wait(5)

    monkeypatch.setattr(ModelService, "refresh", slow)
    ms = ModelService(_small_settings())
    assert ms.refresh_in_background("crypto") and ms.refresh_in_background("crypto")
    assert ModelService.is_running("crypto")
    gate.set()
    ModelService.wait("crypto", 5)
    assert calls == ["crypto"] and not ModelService.is_running("crypto")


def test_background_refresh_records_errors(monkeypatch):
    def boom(self, cls, now=None):
        raise RuntimeError("data down")

    monkeypatch.setattr(ModelService, "refresh", boom)
    ms = ModelService(_small_settings())
    ms.refresh_in_background("crypto")
    ModelService.wait("crypto", 5)
    assert ModelService.last_error("crypto") == "data down"
    svc_mod._LAST_ERROR.pop("crypto", None)


# =============================================================================
# Trading with the paper broker
# =============================================================================
_N = [0]


def _user(db, tier="pro", master=False) -> User:
    _N[0] += 1
    u = User(email=f"auto{_N[0]}@example.com", display_name="t", tier=tier, is_master=master)
    db.add(u)
    # Commit, as the API does before a request's handler runs: the market data
    # cache writes through its own session, and SQLite allows one writer.
    db.commit()
    return u


def _svc(db, user, **kw):
    return AutoTraderService(db, get_settings(), user, models=ModelService(get_settings(), models=["ridge"], allow_index=False), **kw)


def _paper(db, user) -> PaperAccount:
    return db.get(PaperAccount, user.id)


def _check_holdings_match_broker(db, user, trader):
    acct = _paper(db, user)
    pos = {s: p["qty"] for s, p in (acct.positions or {}).items()}
    for s, q in trader.holdings.items():
        assert pos.get(s, 0.0) == pytest.approx(q, abs=1e-6)


def test_start_invests_with_vol_targeted_caps(stock_run):
    with session_scope() as db:
        user = _user(db)
        svc = _svc(db, user)
        s = AutoTraderSettings(allocation=20_000, max_positions=8, max_position_pct=0.2)
        out = svc.start("stocks", s)
        trader = out["trader"]
        orders = out["orders"]
        assert orders and all(o.strategy_id == trader.id for o in orders)
        assert all(o.side == "buy" and o.status == "filled" for o in orders)
        assert 0 < len(trader.holdings) <= 8
        _check_holdings_match_broker(db, user, trader)
        invested = sum(o.notional for o in orders)
        assert invested <= 20_000 * 1.001  # slippage only
        assert max(o.notional for o in orders) <= 0.2 * 20_000 * 1.001
        plan = out["plan"]
        assert plan["forecast_vol"] <= VOL_TARGET["stocks"]["moderate"] + 1e-6
        top = {p["symbol"] for p in stock_run.result["picks"][:8 + 10]}
        assert set(trader.holdings) <= top
        js = svc.trader_json(trader)
        json.dumps(js, default=str)
        assert js["started_value"] == 20_000 and js["value"] > 0
        assert js["pnl"] == pytest.approx(js["value"] - invested, abs=0.05)
        assert js["equity"] == pytest.approx(js["cash"] + js["value"], abs=0.05)
        assert all(h["rank"] is not None for h in js["holdings"])

        # Immediately rebalancing again changes nothing: drifts are inside the no-trade band.
        again = svc.rebalance(trader)
        assert again["orders"] == [] and again["message"].startswith("No trades")


def test_one_trader_per_class_and_allocation_check(stock_run):
    with session_scope() as db:
        user = _user(db)
        svc = _svc(db, user)
        with pytest.raises(AutoTraderError) as e:
            svc.start("stocks", AutoTraderSettings(allocation=10_000_000))
        assert e.value.status == 400
        svc.start("stocks", AutoTraderSettings(allocation=5_000))
        with pytest.raises(AutoTraderError) as e:
            svc.start("stocks", AutoTraderSettings(allocation=5_000))
        assert e.value.status == 409
        with pytest.raises(AutoTraderError) as e:
            svc.start("stocks", AutoTraderSettings(allocation=5_000, exclude=["BTC/USD"]))
        assert e.value.status in (400, 409)


def test_free_tier_cannot_start_but_master_can(stock_run):
    with session_scope() as db:
        free = _user(db, tier="free")
        with pytest.raises(AutoTraderError) as e:
            _svc(db, free).start("stocks", AutoTraderSettings(allocation=1000))
        assert e.value.status == 403
        master = _user(db, tier="free", master=True)
        out = _svc(db, master).start("stocks", AutoTraderSettings(allocation=1000, max_positions=3))
        assert out["trader"].status == "active"


def test_exclude_sells_and_manual_sale_is_reconciled(stock_run):
    with session_scope() as db:
        user = _user(db)
        svc = _svc(db, user)
        trader = svc.start("stocks", AutoTraderSettings(allocation=20_000, max_positions=6))["trader"]
        held = sorted(trader.holdings)
        victim, sold_by_hand = held[0], held[1]
        # The user sells one position themselves at the broker.
        acct = _paper(db, user)
        positions = dict(acct.positions)
        positions.pop(sold_by_hand)
        acct.positions = positions
        db.commit()
        new = AutoTraderSettings.model_validate({**trader.settings, "exclude": [victim]})
        svc.update_settings(trader, new)
        out = svc.rebalance(trader)
        sells = [o for o in out["orders"] if o.side == "sell"]
        assert [o.symbol for o in sells] == [victim]
        assert sells[0].reason == "auto-trader: excluded by you"
        assert victim not in trader.holdings
        assert any(sold_by_hand in n and "outside" in n for n in out["notes"])
        _check_holdings_match_broker(db, user, trader)


def test_kill_switch_rejects_and_records(stock_run, monkeypatch):
    with session_scope() as db:
        user = _user(db)
        settings = get_settings().model_copy(update={"trading_kill_switch": True})
        svc = AutoTraderService(db, settings, user, models=ModelService(settings, allow_index=False))
        out = svc.start("stocks", AutoTraderSettings(allocation=5_000, max_positions=3))
        assert out["orders"] and all(o.status == "rejected" for o in out["orders"])
        assert all("kill switch" in o.reason for o in out["orders"])
        assert out["trader"].holdings == {}


def test_stop_sells_only_its_own_holdings(stock_run):
    with session_scope() as db:
        user = _user(db)
        svc = _svc(db, user)
        trader = svc.start("stocks", AutoTraderSettings(allocation=10_000, max_positions=4))["trader"]
        sym = sorted(trader.holdings)[0]
        # The user also owns extra shares of the same stock by hand.
        acct = _paper(db, user)
        positions = {k: dict(v) for k, v in acct.positions.items()}
        positions[sym]["qty"] += 5
        acct.positions = positions
        db.commit()
        out = svc.stop(trader)
        assert trader.status == "stopped" and trader.holdings == {}
        assert all(o.side == "sell" and o.strategy_id == trader.id for o in out["orders"])
        left = _paper(db, user).positions
        assert set(left) == {sym} and left[sym]["qty"] == pytest.approx(5)
        with pytest.raises(AutoTraderError):
            svc.rebalance(trader)
        with pytest.raises(AutoTraderError):
            svc.stop(trader)


def test_pause_blocks_rebalance_and_resume_restores():
    with session_scope() as db:
        user = _user(db)
        svc = _svc(db, user)
        t = AutoTrader(user_id=user.id, asset_class="stocks", status="active",
                       settings=AutoTraderSettings(allocation=1000).model_dump(), holdings={}, started_value=1000)
        db.add(t)
        db.flush()
        svc.pause(t)
        with pytest.raises(AutoTraderError) as e:
            svc.rebalance(t)
        assert e.value.status == 409
        svc.resume(t)
        assert t.status == "active"


def test_crypto_risk_off_holds_nothing(crypto_run, monkeypatch):
    monkeypatch.setattr(AutoTraderService, "_live_regime",
                        lambda self, r, now: {"risk_on": False, "exposure": 0.0})
    with session_scope() as db:
        user = _user(db)
        out = _svc(db, user).start("crypto", AutoTraderSettings(allocation=5_000, max_positions=5))
        assert out["orders"] == [] and out["trader"].holdings == {}
        assert any("risk-off" in n for n in out["plan"]["notes"])


def test_crypto_trader_buys_fractional_coins(crypto_run, monkeypatch):
    monkeypatch.setattr(AutoTraderService, "_live_regime", lambda self, r, now: {"risk_on": True, "exposure": 1.0})
    with session_scope() as db:
        user = _user(db)
        out = _svc(db, user).start("crypto", AutoTraderSettings(allocation=3_000, max_positions=4,
                                                                max_position_pct=0.5))
        assert out["orders"] and all("/" in o.symbol for o in out["orders"])
        assert any(q != int(q) for q in out["trader"].holdings.values())


def test_start_without_model_waits(monkeypatch):
    monkeypatch.setattr(ModelService, "latest", lambda self, cls, **kw: None)
    with session_scope() as db:
        user = _user(db)
        out = _svc(db, user).start("stocks", AutoTraderSettings(allocation=1000))
        assert out["orders"] == [] and "first time" in out["message"]
        assert out["trader"].last_rebalanced_at is None  # the worker picks it up once the model exists


def test_strategy_chat_can_stop_through_this_service(stock_run):
    """Builder F's chat 'stop' action resolves AutoTraderService(...).stop by parameter name."""
    from central_trading.strategy_chat.service import StrategyChatService

    with session_scope() as db:
        user = _user(db)
        trader = _svc(db, user).start("stocks", AutoTraderSettings(allocation=3_000, max_positions=3))["trader"]
        stop = StrategyChatService(db, get_settings(), user)._autotrader_stop()
        assert stop is not None
        stop(trader)
        assert trader.status == "stopped" and trader.holdings == {}


# =============================================================================
# Scheduling
# =============================================================================
def _last_weekday_at(hour_utc: int) -> datetime:
    d = datetime.now(UTC) - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.replace(hour=hour_utc, minute=30, second=0, microsecond=0)


def test_is_due_rules():
    s = AutoTraderSettings(allocation=1000, rebalance_days=5).model_dump()
    t = AutoTrader(asset_class="stocks", settings=s, last_rebalanced_at=None)
    now = datetime(2026, 11, 30, 15, 0, tzinfo=UTC)  # Monday
    assert is_due(t, now)
    t.last_rebalanced_at = datetime(2026, 11, 23, 15, 0, tzinfo=UTC)  # previous Monday: 5 trading days
    assert is_due(t, now)
    t.last_rebalanced_at = datetime(2026, 11, 25, 15, 0, tzinfo=UTC)  # Wednesday: 3 trading days
    assert not is_due(t, now)
    c = AutoTrader(asset_class="crypto", settings=s, last_rebalanced_at=datetime(2026, 11, 25, 15, tzinfo=UTC))
    assert is_due(c, now)  # 5 calendar days
    c.last_rebalanced_at = datetime(2026, 11, 27, 15, tzinfo=UTC)
    assert not is_due(c, now)


def test_run_due_autotraders(stock_run, monkeypatch):
    monkeypatch.setattr(ModelService, "ensure_fresh", lambda self, cls, now=None, **kw: None)
    with session_scope() as db:
        # Pause everyone else's traders so the count below is ours alone.
        for t in db.scalars(select(AutoTrader).where(AutoTrader.status == "active")):
            t.status = "paused"
        user = _user(db)
        free = _user(db, tier="free")
        mk = lambda u: AutoTrader(user_id=u.id, asset_class="stocks", status="active",  # noqa: E731
                                  settings=AutoTraderSettings(allocation=2000, max_positions=3).model_dump(),
                                  holdings={}, started_value=2000)
        mine, downgraded = mk(user), mk(free)
        db.add_all([mine, downgraded])
        db.flush()
        ids = mine.id, downgraded.id
    open_now = _last_weekday_at(15)  # 10:30 or 11:30 New York
    assert run_due_autotraders(open_now) == 1
    with session_scope() as db:
        mine, downgraded = db.get(AutoTrader, ids[0]), db.get(AutoTrader, ids[1])
        assert mine.holdings and mine.last_rebalanced_at is not None
        assert downgraded.status == "paused"  # plan lost ML: paused, not traded
        n = len(list(db.scalars(select(OrderRecord).where(OrderRecord.strategy_id == ids[0]))))
    assert run_due_autotraders(open_now + timedelta(hours=1)) == 0  # not due again yet
    closed = open_now.replace(hour=23)  # 18:xx New York
    with session_scope() as db:
        db.get(AutoTrader, ids[0]).last_rebalanced_at = None
    assert run_due_autotraders(closed) == 0  # stocks only trade while the market is open
    with session_scope() as db:
        assert len(list(db.scalars(select(OrderRecord).where(OrderRecord.strategy_id == ids[0])))) == n


def test_helpers():
    assert floor_qty(1.23456789, "stocks") == 1.2345
    assert floor_qty(1.23456789, "crypto") == 1.234567
    assert floor_qty(-3, "stocks") == 0.0
    assert holdings_qty({"aapl": 2, "MSFT": {"qty": 1.5}, "X": "bad", "Z": 0}) == {"AAPL": 2.0, "MSFT": 1.5}


# =============================================================================
# API
# =============================================================================
@pytest.fixture(scope="module")
def client():
    from central_trading.api.app import create_app

    with TestClient(create_app()) as c:
        yield c


def _auth(client, email, tier="pro"):
    token = client.post("/api/auth/signup", json={"email": email, "password": "correct-horse-1"}).json()["token"]
    with session_scope() as db:
        db.scalars(select(User).where(User.email == email)).one().tier = tier
    return {"Authorization": f"Bearer {token}"}


def test_api_end_to_end(client, stock_run, crypto_run):
    h = _auth(client, "auto-api@example.com")
    m = client.get("/api/auto/stocks/model", headers=h)
    assert m.status_code == 200, m.text
    body = m.json()
    assert body["run_id"] and body["picks"] and body["running"] is False
    bt = client.get("/api/auto/crypto/backtest", headers=h).json()
    assert bt["curve"] and bt["benchmark"] == "BTC/USD"
    assert client.get("/api/auto/bonds/model", headers=h).status_code == 422

    r = client.post("/api/auto/stocks/start", json={"settings": {"allocation": 10_000, "max_positions": 5}},
                    headers=h)
    assert r.status_code == 201, r.text
    t = r.json()
    assert t["status"] == "active" and t["orders"] and t["holdings"]
    assert {"id", "asset_class", "status", "settings", "holdings", "value", "started_value", "pnl", "pnl_pct",
            "created_at", "last_rebalanced_at"} <= set(t)
    assert {"symbol", "qty", "price", "value", "weight", "pnl"} <= set(t["holdings"][0])
    assert client.post("/api/auto/stocks/start", json={"settings": {"allocation": 1000}},
                       headers=h).status_code == 409

    lst = client.get("/api/auto", headers=h).json()
    assert [x["id"] for x in lst] == [t["id"]]
    one = client.get(f"/api/auto/traders/{t['id']}", headers=h).json()
    assert len(one["orders"]) == len(t["orders"])

    p = client.patch(f"/api/auto/traders/{t['id']}", json={"settings": {"allocation": 10_000, "risk_level": "aggressive"}},
                     headers=h)
    assert p.status_code == 200 and p.json()["settings"]["risk_level"] == "aggressive"
    bad = client.patch(f"/api/auto/traders/{t['id']}", json={"settings": {"allocation": -5}}, headers=h)
    assert bad.status_code == 422

    assert client.post(f"/api/auto/traders/{t['id']}/pause", headers=h).json()["status"] == "paused"
    assert client.post(f"/api/auto/traders/{t['id']}/rebalance", headers=h).status_code == 409
    assert client.post(f"/api/auto/traders/{t['id']}/resume", headers=h).json()["status"] == "active"
    rb = client.post(f"/api/auto/traders/{t['id']}/rebalance", headers=h)
    assert rb.status_code == 200 and "plan" in rb.json()
    stop = client.post(f"/api/auto/traders/{t['id']}/stop", headers=h).json()
    assert stop["status"] == "stopped" and stop["holdings"] == [] and all(o["side"] == "sell" for o in stop["orders"])

    # Someone else's trader is invisible.
    other = _auth(client, "auto-api-2@example.com")
    assert client.get(f"/api/auto/traders/{t['id']}", headers=other).status_code == 404
    assert client.post(f"/api/auto/traders/{t['id']}/stop", headers=other).status_code == 404


def test_api_requires_ml_plan(client, stock_run):
    h = _auth(client, "auto-free@example.com", tier="free")
    assert client.get("/api/auto/stocks/model", headers=h).status_code == 403
    assert client.get("/api/auto/stocks/backtest", headers=h).status_code == 403
    assert client.post("/api/auto/stocks/start", json={"settings": {"allocation": 1000}}, headers=h).status_code == 403
    assert client.get("/api/auto", headers=h).json() == []
    assert client.get("/api/auto").status_code == 401


def test_api_model_pending_when_no_run(client, monkeypatch):
    monkeypatch.setattr(ModelService, "latest_run", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(ModelService, "refresh_in_background", lambda self, c: True)
    h = _auth(client, "auto-pending@example.com")
    body = client.get("/api/auto/stocks/model", headers=h).json()
    assert body["picks"] == [] and body["run_id"] is None and "first time" in body["message"]


def test_universe_markets_join_reads_our_picks(stock_run):
    """Builder A's markets page joins score/rank from the newest picks run we store."""
    picks = UniverseService(get_settings()).latest_picks("stocks")
    newest = ModelService.latest_run("stocks")
    assert set(picks) == {p["symbol"] for p in newest.result["picks"]}
