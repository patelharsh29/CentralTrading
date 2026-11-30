"""Crypto prediction model: causality, purging, honest skill detection, picks format, regime.

Everything runs on small synthetic panels built here (no network, no DB).
Two kinds of panel matter:

* **signal**: each coin has a persistent hidden drift that flips every ~40
  days, so past 1-4 week returns genuinely predict the next week. The
  model must find this (positive IC, ``skill`` True).
* **noise**: returns are pure noise around a BTC factor. The model must
  *not* claim skill here; that is the guard against look-ahead and
  overfitting.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from central_trading.ml import crypto as C
from central_trading.ml.zoo import available_models, combine

DAYS = 900


def make_panel(n: int = 16, days: int = DAYS, signal: bool = True, seed: int = 1, btc: bool = True,
               start: str = "2022-01-01") -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days, freq="D", tz="UTC")
    market = rng.normal(0.0005, 0.03, days)
    out: dict[str, pd.DataFrame] = {}
    for i in range(n):
        sym = "BTC/USD" if (i == 0 and btc) else f"C{i}/USD"
        if sym == "BTC/USD":
            r = market
        else:
            drift = np.empty(days)
            d = rng.choice([-1.0, 1.0]) * 0.006
            for t in range(days):
                if rng.random() < 1 / 40:
                    d = rng.choice([-1.0, 1.0]) * 0.006
                drift[t] = d
            r = 1.2 * market + (drift if signal else 0.0) + rng.normal(0, 0.03, days)
        close = 100 * np.exp(np.cumsum(r))
        out[sym] = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                                 "volume": rng.lognormal(10, 0.3, days)}, index=idx)
    return out


def truncate(panel: dict[str, pd.DataFrame], end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    return {s: f[f.index <= end] for s, f in panel.items()}


@pytest.fixture(scope="module")
def signal_panel():
    return make_panel(signal=True)


@pytest.fixture(scope="module")
def noise_panel():
    return make_panel(signal=False, seed=5)


@pytest.fixture(scope="module")
def signal_wf(signal_panel):
    return C.walk_forward_crypto(signal_panel, models=["ridge", "gbm"])


@pytest.fixture(scope="module")
def noise_wf(noise_panel):
    return C.walk_forward_crypto(noise_panel, models=["ridge", "gbm"])


# ------------------------------------------------------------------------------------------ features

def test_feature_columns_and_index(signal_panel):
    feats = C.build_crypto_features(signal_panel)
    assert list(feats.columns) == C.FEATURE_COLUMNS
    assert feats.index.names == ["date", "symbol"]
    assert feats.notna().all().all(), "model inputs must be complete after median fill"
    dates = feats.index.get_level_values("date")
    assert str(dates.tz) == "UTC"


def test_features_are_causal(signal_panel):
    """Appending future bars must not change any past feature (raw or rank-normalised)."""
    full_raw = C.raw_crypto_features(signal_panel)
    full = C.build_crypto_features(signal_panel)
    cut = pd.Timestamp("2023-06-30", tz="UTC")
    part_raw = C.raw_crypto_features(truncate(signal_panel, cut))
    part = C.build_crypto_features(truncate(signal_panel, cut))
    assert part.index.get_level_values("date").max() == cut
    pd.testing.assert_frame_equal(part_raw, full_raw.loc[part_raw.index], check_exact=False, rtol=1e-10)
    pd.testing.assert_frame_equal(part, full.loc[part.index], check_exact=False, rtol=1e-10)


def test_raw_feature_values(signal_panel):
    raw = C.raw_crypto_features(signal_panel)
    sym = "C3/USD"
    close = signal_panel[sym]["close"]
    d = close.index[100]
    row = raw.loc[(d, sym)]
    lc = np.log(close)
    assert row["r_1"] == pytest.approx(lc.iloc[100] - lc.iloc[99])
    assert row["r_7"] == pytest.approx(lc.iloc[100] - lc.iloc[93])
    assert row["r_28"] == pytest.approx(lc.iloc[100] - lc.iloc[72])
    daily = lc.diff()
    assert row["vol_30"] == pytest.approx(daily.iloc[71:101].std() * np.sqrt(365))
    assert row["dist_high_30"] == pytest.approx(close.iloc[100] / close.iloc[71:101].max() - 1)
    btc = np.log(signal_panel["BTC/USD"]["close"])
    assert row["btc_r_28"] == pytest.approx(btc.iloc[100] - btc.iloc[72])
    # Market features are identical across coins on a date.
    assert raw.xs(d, level="date")["btc_r_7"].nunique() == 1


def test_btc_beta_recovers_true_exposure():
    panel = make_panel(n=6, signal=False, seed=3)
    raw = C.raw_crypto_features(panel)
    beta = raw["btc_beta_60"].dropna()
    assert beta.xs("BTC/USD", level="symbol").mean() == pytest.approx(1.0, abs=1e-6)
    # Simulated coins load 1.2 on the market factor.
    assert beta.xs("C2/USD", level="symbol").mean() == pytest.approx(1.2, abs=0.1)


def test_rank_normalisation_bounds(signal_panel):
    feats = C.build_crypto_features(signal_panel)
    cs = feats[C.CROSS_SECTIONAL_COLUMNS]
    assert cs.min().min() >= -0.5 and cs.max().max() <= 0.5
    day = feats.xs(feats.index.get_level_values("date")[-1], level="date")
    # With n coins and no ties, ranks are evenly spaced from -0.5 to 0.5.
    assert sorted(day["r_28"]) == pytest.approx(list(np.linspace(-0.5, 0.5, len(day))))
    # Market columns stay raw (not squeezed into [-0.5, 0.5] ranks).
    raw = C.raw_crypto_features(signal_panel)
    pd.testing.assert_series_equal(feats["btc_r_28"], raw["btc_r_28"].fillna(0.0))


def test_gaps_are_not_filled_and_new_listings_join():
    panel = make_panel(n=8, days=400, signal=False, seed=2)
    gap_day = panel["C2/USD"].index[200]
    panel["C2/USD"] = panel["C2/USD"].drop(gap_day)
    panel["NEW/USD"] = panel["C3/USD"].iloc[-45:].copy()  # listed 45 days ago
    raw = C.raw_crypto_features(panel)
    assert (gap_day, "C2/USD") not in raw.index, "no bar that day means no row, never a stale price"
    new_dates = raw.xs("NEW/USD", level="symbol").index
    assert new_dates.min() >= panel["NEW/USD"].index[28], "needs 28 days of history before being ranked"
    assert new_dates.max() == panel["NEW/USD"].index[-1]


def test_forward_returns(signal_panel):
    fwd = C.forward_returns(signal_panel, horizon=7)
    close = signal_panel["C1/USD"]["close"]
    d = close.index[50]
    assert fwd.loc[(d, "C1/USD")] == pytest.approx(close.iloc[57] / close.iloc[50] - 1)
    last7 = fwd.xs("C1/USD", level="symbol").iloc[-7:]
    assert last7.isna().all(), "the last week has no realised label yet"


def test_factor_scores_are_vol_scaled_momentum(signal_panel):
    raw = C.raw_crypto_features(signal_panel)
    f = C.factor_scores(raw)
    pd.testing.assert_series_equal(f, (raw["r_28"] / raw["vol_30"]).rename("factor"))


# ------------------------------------------------------------------------------------------ walk-forward

def test_walk_forward_purges_unrealised_labels(signal_wf):
    assert signal_wf["schedule"], "expected several retrains"
    for block in signal_wf["schedule"]:
        retrain = pd.Timestamp(block["retrain_date"])
        train_end = pd.Timestamp(block["train_end"])
        assert train_end + pd.Timedelta(days=7) <= retrain
        assert pd.Timestamp(block["train_start"]) > retrain - pd.Timedelta(days=7 + 730)
    pred = signal_wf["predictions"]
    first = pd.Timestamp(signal_wf["schedule"][0]["retrain_date"])
    assert pred["date"].min() >= first
    assert list(pred.columns) == ["date", "symbol", "score", "ridge", "gbm", "factor", "fwd"]


def test_predictions_do_not_depend_on_future_data(signal_panel):
    """The strongest look-ahead check: rerun on a truncated history and compare.

    Every out-of-sample score made on or before the cut must be identical,
    because each model only ever saw data that existed at its retrain date.
    """
    cut = pd.Timestamp("2023-08-15", tz="UTC")
    full = C.walk_forward_crypto(signal_panel, models=["ridge"])["predictions"]
    part = C.walk_forward_crypto(truncate(signal_panel, cut), models=["ridge"])["predictions"]
    assert not part.empty
    merged = part.merge(full, on=["date", "symbol"], suffixes=("_part", "_full"))
    assert len(merged) == len(part)
    np.testing.assert_allclose(merged["score_part"], merged["score_full"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(merged["ridge_part"], merged["ridge_full"], rtol=1e-8, atol=1e-10)


def test_detects_planted_momentum(signal_wf):
    tr = signal_wf["track_record"]
    assert tr["mean_ic"] > 0.1 and tr["t_stat"] > 3
    assert tr["periods"] >= 24
    assert tr["long_short_annual"] > 0 and tr["top_minus_universe_annual"] > 0
    assert tr["periods_per_year"] == 365 and tr["horizon_days"] == 7
    assert signal_wf["skill"] is True
    names = [m["name"] for m in signal_wf["models"]]
    assert names == ["ridge", "gbm"]
    assert all(m["mean_ic"] > 0.05 for m in signal_wf["models"])
    # The factor rule is scored on the very same out-of-sample rows.
    assert signal_wf["factor"]["track_record"]["periods"] == tr["periods"]


def test_noise_has_no_skill(noise_wf):
    tr = noise_wf["track_record"]
    assert abs(tr["mean_ic"]) < 0.06
    assert noise_wf["skill"] is False


def test_ensemble_is_combine_per_date(signal_wf):
    pred = signal_wf["predictions"]
    d = pred["date"].iloc[len(pred) // 2]
    day = pred[pred["date"] == d]
    expected = combine(day[["ridge", "gbm"]])
    np.testing.assert_allclose(day["score"], expected)


def test_every_zoo_model_runs():
    """Each installed ML library trains and predicts inside the walk-forward."""
    panel = make_panel(n=12, days=560, seed=9)
    models = available_models()
    wf = C.walk_forward_crypto(panel, models=models, retrain_every=56, min_train_days=300)
    pred = wf["predictions"]
    assert not pred.empty
    for name in models:
        assert pred[name].notna().all(), name
    assert [m["name"] for m in wf["models"]] == models
    assert all(m["mean_ic"] is not None for m in wf["models"])


def test_empty_and_short_panels():
    wf = C.walk_forward_crypto({}, models=["ridge"])
    assert wf["predictions"].empty and wf["skill"] is False
    assert wf["track_record"]["mean_ic"] is None
    latest = C.latest_crypto({}, models=["ridge"], wf=wf)
    assert latest["picks"] == [] and latest["model_used"] == "factor_rules"

    short = make_panel(n=6, days=120)
    wf = C.walk_forward_crypto(short, models=["ridge"])
    assert wf["predictions"].empty and wf["skill"] is False
    latest = C.latest_crypto(short, models=["ridge"], wf=wf)
    assert latest["model_used"] == "factor_rules"
    assert len(latest["picks"]) == 6


# ------------------------------------------------------------------------------------------ latest picks

PICK_KEYS = {"symbol", "name", "score", "rank", "percentile", "expected_edge_annual", "drivers"}


def _check_picks_format(result: dict, n: int) -> None:
    for key in ("as_of", "model_used", "skill", "universe_size", "models", "track_record", "picks", "regime"):
        assert key in result
    picks = result["picks"]
    assert result["universe_size"] == n == len(picks)
    assert [p["rank"] for p in picks] == list(range(1, n + 1))
    scores = [p["score"] for p in picks]
    assert scores == sorted(scores, reverse=True)
    assert picks[0]["percentile"] == 100.0 and picks[-1]["percentile"] == 0.0
    for p in picks:
        assert set(p) >= PICK_KEYS
        assert len(p["drivers"]) == 3
        for d in p["drivers"]:
            assert d["factor"] in C.CROSS_SECTIONAL_COLUMNS
            assert d["effect"] in {"+", "-"}
            assert -0.5 <= d["value"] <= 0.5
    json.dumps(result)  # must be storable as ModelRun JSON as-is


def test_latest_uses_ml_when_it_has_skill(signal_panel, signal_wf):
    result = C.latest_crypto(signal_panel, models=["ridge", "gbm"], wf=signal_wf)
    _check_picks_format(result, len(signal_panel))
    assert result["model_used"] == "ml_ensemble" and result["skill"] is True
    assert result["track_record"] == signal_wf["track_record"]
    assert result["as_of"] == signal_panel["BTC/USD"].index[-1].isoformat()
    by_symbol = {p["symbol"]: p for p in result["picks"]}
    assert by_symbol["BTC/USD"]["name"] == "Bitcoin"
    # Measured edges exist and the top bucket beat the bottom one out of sample.
    top, bottom = result["picks"][0]["expected_edge_annual"], result["picks"][-1]["expected_edge_annual"]
    assert top is not None and bottom is not None and top > bottom


def test_latest_falls_back_to_factor_rule_without_skill(noise_panel, noise_wf):
    result = C.latest_crypto(noise_panel, models=["ridge", "gbm"], wf=noise_wf, names={"C1/USD": "Coin One"})
    _check_picks_format(result, len(noise_panel))
    assert result["model_used"] == "factor_rules" and result["skill"] is False
    assert result["track_record"] == noise_wf["factor"]["track_record"]
    assert result["ml_track_record"] == noise_wf["track_record"]
    # No measured skill -> no expected-edge claims.
    assert all(p["expected_edge_annual"] is None for p in result["picks"])
    # Ranking follows vol-scaled 28-day momentum exactly.
    raw = C.raw_crypto_features(noise_panel)
    last = raw.index.get_level_values("date").max()
    factor = C.factor_scores(raw.xs(last, level="date")).sort_values(ascending=False)
    assert [p["symbol"] for p in result["picks"]] == list(factor.index)
    assert {p["symbol"]: p["name"] for p in result["picks"]}["C1/USD"] == "Coin One"


def test_latest_excludes_delisted_coins():
    panel = make_panel(n=8, days=300, signal=False, seed=4)
    panel["C5/USD"] = panel["C5/USD"].iloc[:-10]  # stopped trading 10 days ago
    wf = C.walk_forward_crypto(panel, models=["ridge"])
    result = C.latest_crypto(panel, models=["ridge"], wf=wf)
    assert "C5/USD" not in {p["symbol"] for p in result["picks"]}
    assert result["universe_size"] == 7


def test_latest_runs_walk_forward_when_not_given():
    panel = make_panel(n=10, days=500, seed=6)
    result = C.latest_crypto(panel, models=["ridge"])
    _check_picks_format(result, 10)
    assert result["models"][0]["name"] == "ridge"


def test_bucket_edges_monotone_on_signal(signal_wf):
    edges = C.bucket_edges(signal_wf["predictions"], "score")
    assert edges is not None and len(edges) == 5
    assert edges[-1] > 0 > edges[0]
    assert C.bucket_edges(signal_wf["predictions"].head(50), "score") is None  # too few periods


# ------------------------------------------------------------------------------------------ regime

def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC"))


def _panel_from_btc(close: pd.Series) -> dict[str, pd.DataFrame]:
    return {"BTC/USD": pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1e6})}


def test_regime_risk_on_off_and_mixed():
    up = _series(100 * 1.01 ** np.arange(120))
    r = C.regime(_panel_from_btc(up))
    assert r["risk_on"] is True and r["exposure"] == 1.0
    assert r["btc_28d"] == pytest.approx(1.01 ** 28 - 1, rel=1e-3)
    assert r["btc_vs_ma50"] > 0 and r["market"] == "BTC/USD"

    down = _series(100 * 0.99 ** np.arange(120))
    r = C.regime(_panel_from_btc(down))
    assert r["risk_on"] is False and r["exposure"] == 0.0

    # Steep fall, a flat month, then a small bounce: the 28-day return is
    # positive but price is still below its 50-day average -> half exposure.
    mixed = np.concatenate([np.linspace(300, 100, 70), np.full(20, 100.0), np.linspace(100.5, 105, 10)])
    rs = C.regime_series(_series(mixed)).iloc[-1]
    assert rs["btc_28d"] > 0 and rs["btc_vs_ma50"] < 0, "scenario must be mixed"
    assert rs["exposure"] == 0.5 and not rs["risk_on"]


def test_regime_is_causal_and_respects_as_of():
    close = _series(np.concatenate([100 * 1.01 ** np.arange(100), 100 * 1.01 ** 99 * 0.98 ** np.arange(1, 61)]))
    full = C.regime_series(close)
    part = C.regime_series(close.iloc[:110])
    pd.testing.assert_frame_equal(part, full.iloc[:110])
    as_of = close.index[95]
    r = C.regime(_panel_from_btc(close), as_of=as_of)
    assert r["as_of"] == as_of.isoformat() and r["risk_on"] is True
    assert C.regime(_panel_from_btc(close))["risk_on"] is False


def test_regime_without_enough_history_is_cautious():
    r = C.regime(_panel_from_btc(_series(np.linspace(100, 120, 30))))
    assert r["risk_on"] is False and r["exposure"] == 0.0 and r["btc_28d"] is None


def test_regime_track_record_cuts_crash_drawdown():
    rng = np.random.default_rng(0)
    rets = np.concatenate([rng.normal(0.004, 0.02, 300), rng.normal(-0.006, 0.03, 200), rng.normal(0.003, 0.02, 200)])
    close = _series(100 * np.exp(np.cumsum(rets)))
    tr = C.regime_track_record(close)
    for k in ("days", "risk_on_share", "filtered", "buy_hold", "fwd7_mean_risk_on", "fwd7_mean_risk_off", "rule"):
        assert k in tr
    assert tr["filtered"]["max_drawdown"] > tr["buy_hold"]["max_drawdown"]  # less negative
    assert tr["fwd7_mean_risk_on"] > tr["fwd7_mean_risk_off"]
    assert C.regime_track_record(close.iloc[:40]) == {"days": 0}


def test_missing_btc_falls_back_to_equal_weight_market():
    panel = make_panel(n=8, days=300, btc=False, seed=8)
    assert C.find_btc(panel) is None
    _, proxy = C.market_close(panel)
    assert proxy == "equal_weight"
    feats = C.build_crypto_features(panel)
    assert feats["btc_r_28"].abs().sum() > 0
    r = C.regime(panel)
    assert r["market"] == "equal_weight" and isinstance(r["risk_on"], bool)


def test_supplied_btc_series_is_used():
    panel = make_panel(n=6, days=300, btc=False, seed=8)
    btc = _series(100 * 1.01 ** np.arange(300))
    btc.index = panel["C1/USD"].index
    r = C.regime(panel, btc=btc)
    assert r["market"] == "BTC (supplied)" and r["risk_on"] is True
    raw = C.raw_crypto_features(panel, btc=btc)
    assert raw["btc_r_7"].dropna().iloc[-1] == pytest.approx(7 * np.log(1.01))
