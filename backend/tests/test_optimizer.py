"""Mean-variance optimiser: constraints hold, correlation and costs change the answer as theory says."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from central_trading.risk.optimizer import grinold_alpha, mean_variance_weights, shrunk_covariance


def _cov(vols, corr):
    v = np.asarray(vols)
    return np.outer(v, v) * np.asarray(corr)


def test_constraints_hold():
    syms = list("ABCDE")
    cov = _cov([0.3] * 5, np.eye(5) * 0.7 + 0.3)
    res = mean_variance_weights(syms, [0.05, 0.04, 0.03, 0.02, 0.01], cov, target_vol=0.15, max_weight=0.3)
    w = np.array([res.weights.get(s, 0.0) for s in syms])
    assert res.status.startswith("optimal")
    assert (w >= -1e-9).all() and (w <= 0.3 + 1e-6).all() and w.sum() <= 1 + 1e-6
    assert res.expected_vol <= 0.15 + 1e-4


def test_correlated_assets_share_one_risk_budget():
    # A and B are near-duplicates; C is independent. Equal alphas, equal vols.
    corr = [[1, 0.95, 0], [0.95, 1, 0], [0, 0, 1]]
    res = mean_variance_weights(list("ABC"), [0.03, 0.03, 0.03], _cov([0.3] * 3, corr), target_vol=0.2,
                                max_weight=1.0)
    w = res.weights
    assert w["C"] > w.get("A", 0) and w["C"] > w.get("B", 0)  # diversifier gets the most


def test_costs_reduce_turnover():
    syms = list("ABCD")
    cov = _cov([0.3] * 4, np.eye(4) * 0.8 + 0.2)
    prev = {"A": 0.25, "B": 0.25}
    alpha = [0.010, 0.011, 0.012, 0.013]  # a mild preference for C, D
    free = mean_variance_weights(syms, alpha, cov, target_vol=0.2, max_weight=0.3, prev=prev, cost=0.0)
    costly = mean_variance_weights(syms, alpha, cov, target_vol=0.2, max_weight=0.3, prev=prev, cost=0.02)
    assert costly.turnover < free.turnover


def test_grinold_alpha_scales_with_ic_and_vol():
    a = grinold_alpha([1, 0, -1], [0.2, 0.2, 0.4], ic=0.05)
    assert a[0] > 0 > a[2] and abs(a[1]) < 1e-12
    assert np.allclose(grinold_alpha([1, 0, -1], [0.2] * 3, 0.0), 0.0)  # no skill, no alpha


def test_ledoit_wolf_shrinks_a_noisy_sample():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.normal(0, 0.02, (60, 30)))  # 30 assets, 60 days: badly conditioned
    cov, shrink = shrunk_covariance(rets, 252)
    sample = np.cov(rets.T) * 252
    assert 0 < shrink <= 1
    assert np.linalg.cond(cov) < np.linalg.cond(sample)


def test_backtest_runs_with_mean_variance():
    from central_trading.autotrader.backtest import simulate_autotrader
    from central_trading.autotrader.schemas import AutoTraderSettings

    rng = np.random.default_rng(1)
    days = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
    syms = [f"C{i}/USD" for i in range(8)]
    panel = {s: pd.DataFrame({"close": 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))}, index=days)
             for s in syms}
    preds = pd.DataFrame([{"date": d, "symbol": s, "score": rng.normal()} for d in days[200::7] for s in syms])
    settings = AutoTraderSettings(allocation=100_000, max_positions=4)
    iv = simulate_autotrader(preds, panel, "crypto", settings=settings, vols={s: pd.Series(0.5, index=days)
                                                                              for s in syms})
    mv = simulate_autotrader(preds, panel, "crypto", settings=settings, method="mean_variance",
                             vols={s: pd.Series(0.5, index=days) for s in syms})
    assert iv["metrics"] and mv["metrics"]
    assert mv["metrics"]["avg_invested"] > 0


@pytest.mark.parametrize("bad", [np.array([[1.0, 2.0], [2.0, 1.0]])])  # not PSD
def test_optimizer_survives_bad_covariance(bad):
    res = mean_variance_weights(["A", "B"], [0.01, 0.01], bad, target_vol=0.1, max_weight=1, prev={"A": 0.5})
    assert res.weights is not None  # either solved after regularisation or held previous weights
