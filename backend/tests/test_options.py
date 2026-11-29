from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from central_trading.options.backtest import run_backtest
from central_trading.options.pricing import delta, implied_vol, occ_symbol, parse_occ, price, strike_for_delta
from central_trading.options.strategy import entry_decision, expiry_near, rules_for
from central_trading.options.surface import SkewModel
from central_trading.options.volatility import daily_variance, evaluate, forward_vol, walk_forward


def test_put_call_parity_and_implied_vol_round_trip():
    S, K, T, r, q, s = 500.0, 480.0, 45 / 365, 0.04, 0.013, 0.18
    c, p = price(S, K, T, r, q, s, "C"), price(S, K, T, r, q, s, "P")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-9)
    assert implied_vol(p, S, K, T, r, q, "P") == pytest.approx(s, abs=1e-5)
    h = 0.01  # delta matches a finite difference
    fd = (price(S + h, K, T, r, q, s, "P") - price(S - h, K, T, r, q, s, "P")) / (2 * h)
    assert delta(S, K, T, r, q, s, "P") == pytest.approx(fd, abs=1e-5)


def test_strike_for_delta_hits_target_with_skew():
    skew = SkewModel()
    S, T, r, q = 500.0, 45 / 365, 0.04, 0.013
    vol_at = lambda K: skew.iv(0.18, S, K, T)  # noqa: E731
    K = strike_for_delta(-0.20, S, T, r, q, vol_at, "P", step=0.01)
    assert delta(S, K, T, r, q, vol_at(K), "P") == pytest.approx(-0.20, abs=0.005)
    assert skew.iv(0.18, S, 450, T) > skew.iv(0.18, S, 500, T) > skew.iv(0.18, S, 540, T)  # index skew


def test_occ_symbols_round_trip():
    sym = occ_symbol("SPY", date(2026, 1, 16), "P", 500)
    assert sym == "SPY260116P00500000"
    assert parse_occ(sym) == ("SPY", date(2026, 1, 16), "P", 500.0)


def test_expiry_is_a_friday_far_enough_out():
    e = expiry_near(date(2026, 11, 30), 45, 28)
    assert e.weekday() == 4 and 38 <= (e - date(2026, 11, 30)).days <= 52


def test_entry_rules():
    rules = rules_for()
    assert entry_decision(0.20, 0.15, 0.18, 0.20, rules)[0]  # rich and calm: sell
    assert not entry_decision(0.16, 0.155, 0.18, 0.20, rules)[0]  # not rich enough
    assert not entry_decision(0.30, 0.20, 0.32, 0.28, rules)[0]  # inverted term structure: stand aside
    assert entry_decision(0.16, 0.155, 0.32, 0.28, rules_for(use_filters=False))[0]


def _garch_frame(n: int = 1500, seed: int = 3) -> pd.DataFrame:
    """Prices with volatility clustering (GARCH(1,1)) and a VIX-like index with a premium."""
    rng = np.random.default_rng(seed)
    var, px, rows = 1e-4, 400.0, []
    for _ in range(n):
        var = 2e-6 + 0.08 * (rng.normal() ** 2) * var + 0.90 * var
        ret = rng.normal(0, math.sqrt(var))
        o = px * math.exp(rng.normal(0, math.sqrt(var) / 4))
        c = o * math.exp(ret)
        rows.append((o, max(o, c) * (1 + abs(rng.normal(0, math.sqrt(var) / 2))), min(o, c) * (1 - abs(rng.normal(0, math.sqrt(var) / 2))), c, math.sqrt(var * 252)))
        px = c
    idx = pd.bdate_range("2016-01-04", periods=n)
    df = pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close", "true_vol"])
    df["iv"] = df["true_vol"] * 1.35  # index level; ATM ~0.9x that: a ~20% volatility premium
    df["vix"], df["vix3m"], df["rate"] = df["iv"], df["iv"] * 1.05, 0.02
    return df


def test_vol_model_is_out_of_sample_and_beats_naive_history():
    df = _garch_frame()
    wf = walk_forward(df, df["iv"])
    report = evaluate(wf)
    assert report["days"] > 500
    assert report["model"]["qlike"] < report["naive_last_month"]["qlike"]  # clustering is forecastable
    cut = walk_forward(df.iloc[:-200], df["iv"].iloc[:-200])  # appending future data can't change past forecasts
    pd.testing.assert_series_equal(wf["forecast"].iloc[:-221].dropna(), cut["forecast"].iloc[:-21].dropna(), check_names=False)
    assert forward_vol(daily_variance(df)).iloc[-1] != forward_vol(daily_variance(df)).iloc[-1]  # last target unknown (NaN)


def test_backtest_respects_defined_risk_and_filters():
    df = _garch_frame()
    forecast = walk_forward(df, df["iv"])["forecast"]
    res = run_backtest(df, forecast, rules_for(), "SPY", benchmark=df["close"])
    trades = res["trades"]
    assert trades and res["metrics"]["trades"] == len(trades)
    for t in trades:  # a defined-risk spread can never lose more than its max loss (+ exit costs)
        assert -t["pnl"] <= t["max_loss"] * 1.05 + 5
    unfiltered = run_backtest(df, forecast, rules_for(use_filters=False), "SPY")
    assert len(unfiltered["trades"]) >= len(trades)
    assert res["decomposition"]["interest"] > 0
    condor = run_backtest(df, forecast, rules_for("iron_condor"), "SPY")
    assert all(len(t["strikes"]) == 4 for t in condor["trades"])
