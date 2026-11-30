"""Cross-sectional stock ranker: features, causality, walk-forward honesty, picks format.

All panels are generated here (no network, no DB). The "planted signal"
panel gives each stock a slowly drifting expected return, so momentum-type
features genuinely predict the next month and a correct pipeline must find
skill; the "noise" panel has no signal, so a correct pipeline must not.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from central_trading.ml.evaluation import rank_ic_by_date
from central_trading.ml.features import (
    STOCK_FEATURES, TRADING_DAYS, build_stock_features, cross_sectional_target, forward_returns, rank_normalize,
    raw_stock_features,
)
from central_trading.ml.stocks import (
    ensemble_by_date, factor_scores, fast_rank_ic, latest_rank, prepare_dataset, rank_stocks, walk_forward_rank,
)
from central_trading.ml.zoo import available_models, combine

FAST = ["ridge"]


def make_panel(n_sym: int = 40, years: float = 4.0, signal: float = 0.0, seed: int = 0,
               start: str = "2019-01-01") -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Daily bars: r = beta * market + drift + noise, drift an AR(1) with persistence 0.995."""
    rng = np.random.default_rng(seed)
    n = int(years * TRADING_DAYS)
    # Alpaca-style timestamps (04:00/05:00 UTC); features normalise to dates.
    idx = pd.bdate_range(start, periods=n, tz="UTC") + pd.Timedelta(hours=5)
    m = rng.normal(0.0003, 0.01, n)
    panel = {}
    for j in range(n_sym):
        shocks = rng.normal(0, 1, n) * signal
        drift = np.zeros(n)
        x = 0.0
        for t in range(n):
            x = 0.995 * x + shocks[t]
            drift[t] = x
        beta = rng.uniform(0.5, 1.5)
        r = beta * m + drift + rng.normal(0, 0.015, n)
        close = rng.uniform(20, 200) * np.exp(np.cumsum(r))
        volume = rng.lognormal(14, 0.3, n)
        panel[f"S{j:03d}"] = pd.DataFrame(
            {"open": close, "high": close * 1.01, "low": close * 0.99, "close": close, "volume": volume}, index=idx)
    market = pd.Series(400 * np.exp(np.cumsum(m)), index=idx)
    return panel, market


def truncate(panel: dict[str, pd.DataFrame], market: pd.Series, end) -> tuple[dict, pd.Series]:
    return {s: df[df.index <= end] for s, df in panel.items()}, market[market.index <= end]


@pytest.fixture(scope="module")
def signal_data():
    return make_panel(n_sym=40, years=4.0, signal=0.00015, seed=1)


@pytest.fixture(scope="module")
def noise_data():
    return make_panel(n_sym=40, years=4.0, signal=0.0, seed=2)


@pytest.fixture(scope="module")
def signal_eval(signal_data):
    panel, market = signal_data
    return walk_forward_rank(panel, market, models=["ridge", "gbm"])


# --------------------------------------------------------------------------- features

def test_features_shape_range_and_no_nans(signal_data):
    panel, market = signal_data
    f = build_stock_features(panel, market)
    assert list(f.columns) == STOCK_FEATURES
    assert f.index.names == ["date", "symbol"]
    assert not f.isna().any().any()
    assert f.min().min() >= -0.5 - 1e-12 and f.max().max() <= 0.5 + 1e-12
    # Ranks are uniform on [-0.5, 0.5] per date, so each date's mean is ~0.
    assert f.groupby(level="date").mean().abs().max().max() < 0.05
    # Dates are UTC midnights even though the bars were stamped at 05:00 UTC.
    dates = f.index.get_level_values("date")
    assert str(dates.tz) == "UTC" and (dates == dates.normalize()).all()
    # A stock needs ~150 days of history before it has 10 of 13 features.
    first = dates.min()
    assert 100 < (first - panel["S000"].index[0].normalize()).days < 300


def test_raw_features_match_definitions(signal_data):
    panel, market = signal_data
    raw = raw_stock_features(panel, market)
    sym = "S007"
    df = panel[sym]
    t = len(df) - 30  # an interior date with full history
    date = df.index[t].normalize()
    c = df["close"].to_numpy()
    v = df["volume"].to_numpy()
    r = np.diff(np.log(c))  # r[k] is the return into bar k+1
    m = np.diff(np.log(market.to_numpy()))
    got = {k: raw[k].loc[date, sym] for k in STOCK_FEATURES}

    assert got["mom_12_1"] == pytest.approx(np.log(c[t - 21] / c[t - 252]))
    assert got["mom_6_1"] == pytest.approx(np.log(c[t - 21] / c[t - 126]))
    assert got["rev_1m"] == pytest.approx(np.log(c[t] / c[t - 21]))
    assert got["rev_1w"] == pytest.approx(np.log(c[t] / c[t - 5]))
    assert got["high_52w"] == pytest.approx(c[t] / c[t - 251 : t + 1].max())
    r60, m60 = r[t - 60 : t], m[t - 60 : t]  # the 60 returns ending at bar t
    assert got["vol_60"] == pytest.approx(r60.std() * np.sqrt(252), rel=1e-6)
    slope, intercept = np.polyfit(m60, r60, 1)
    resid = r60 - (slope * m60 + intercept)
    assert got["idio_vol_60"] == pytest.approx(resid.std() * np.sqrt(252), rel=1e-5)
    r252, m252 = r[t - 252 : t], m[t - 252 : t]
    assert got["beta_252"] == pytest.approx(np.polyfit(m252, r252, 1)[0], rel=1e-6)
    assert got["max_ret_21"] == pytest.approx(np.expm1(r[t - 21 : t]).max())
    dv = c * v
    amihud = np.mean(np.abs(np.expm1(r[t - 21 : t])) / dv[t - 20 : t + 1]) * 1e6
    assert got["amihud_21"] == pytest.approx(amihud, rel=1e-9)
    assert got["log_dollar_vol_21"] == pytest.approx(np.log(dv[t - 20 : t + 1].mean()))
    assert got["dist_ma200"] == pytest.approx(c[t] / c[t - 199 : t + 1].mean() - 1)
    assert got["volume_trend"] == pytest.approx(np.log(v[t - 4 : t + 1].mean() / v[t - 59 : t + 1].mean()))


def test_features_are_causal(signal_data):
    """Features at dates <= D don't change when bars after D are removed."""
    panel, market = signal_data
    cut = panel["S000"].index[700]
    full = build_stock_features(panel, market)
    short = build_stock_features(*truncate(panel, market, cut))
    d = cut.normalize()
    a = full[full.index.get_level_values("date") <= d]
    pd.testing.assert_frame_equal(a, short.loc[a.index], check_exact=False, atol=1e-12)
    raw_full = build_stock_features(panel, market, normalize=False)
    raw_short = build_stock_features(*truncate(panel, market, cut), normalize=False)
    ra = raw_full[raw_full.index.get_level_values("date") <= d]
    pd.testing.assert_frame_equal(ra, raw_short.loc[ra.index], check_exact=False, atol=1e-12)


def test_market_none_uses_equal_weight_proxy(signal_data):
    panel, _ = signal_data
    raw = raw_stock_features(panel, None)
    betas = raw["beta_252"].iloc[-1]
    # Against an equal-weight average of themselves, betas average ~1.
    assert betas.notna().all() and betas.mean() == pytest.approx(1.0, abs=0.1)
    f = build_stock_features(panel, None)
    assert not f.isna().any().any() and len(f) > 0


def test_rank_normalize_edges():
    wide = pd.DataFrame({"a": [1.0, 5.0, np.nan], "b": [2.0, np.nan, np.nan], "c": [2.0, np.nan, 3.0]})
    out = rank_normalize(wide)
    assert out.loc[0].tolist() == [-0.5, 0.25, 0.25]  # ties share the average rank
    assert out.loc[1, "a"] == 0.0 and np.isnan(out.loc[1, "b"])  # single observation -> median
    assert out.loc[2, "c"] == 0.0 and np.isnan(out.loc[2, "a"])


def test_forward_returns_and_target(signal_data):
    panel, _ = signal_data
    fwd = forward_returns(panel, 21)
    c = panel["S003"]["close"].to_numpy()
    assert fwd["S003"].iloc[100] == pytest.approx(c[121] / c[100] - 1)
    assert fwd["S003"].iloc[-21:].isna().all() and fwd["S003"].iloc[-22:-21].notna().all()
    target = cross_sectional_target(fwd)
    row = target.iloc[100]
    assert row.min() == -0.5 and row.max() == 0.5
    # Monotone in the forward return within a date.
    order = fwd.iloc[100].sort_values().index
    assert target.iloc[100][order].is_monotonic_increasing


def test_missing_history_and_gaps():
    panel, market = make_panel(n_sym=20, years=2.0, seed=5)
    late = panel["S001"].iloc[300:]  # listed 300 days later
    gappy = panel["S002"].drop(panel["S002"].index[400:403])  # three missing days
    panel = {**panel, "S001": late, "S002": gappy}
    f = build_stock_features(panel, market)
    s1_first = f.xs("S001", level="symbol").index.min()
    assert (s1_first - late.index[0].normalize()).days > 100  # needs history first
    assert not f.isna().any().any()
    # The gap's dates have no row for S002 (it didn't trade), the rest do.
    s2 = f.xs("S002", level="symbol").index
    assert gappy.index[399].normalize() in s2 and panel["S000"].index[401].normalize() not in s2


# --------------------------------------------------------------------------- walk-forward

def test_walk_forward_purges_labels(signal_eval, signal_data):
    ds = prepare_dataset(*signal_data)
    cal = ds.calendar
    retrains = signal_eval["retrains"]
    assert len(retrains) >= 20
    first_feature_pos = cal.get_loc(ds.dates[0])
    for r in retrains:
        p = cal.get_loc(pd.Timestamp(r["date"]))
        # Newest training label is realised (t + horizon) no later than the retrain date.
        assert cal.get_loc(pd.Timestamp(r["train_end"])) + 21 <= p
        # Rolling 3-year window.
        assert cal.get_loc(pd.Timestamp(r["train_end"])) - cal.get_loc(pd.Timestamp(r["train_start"])) < 3 * 252
    assert cal.get_loc(pd.Timestamp(retrains[0]["date"])) >= first_feature_pos + 21 + 252
    gaps = np.diff([cal.get_loc(pd.Timestamp(r["date"])) for r in retrains])
    assert (gaps == 21).all()


def test_walk_forward_has_no_lookahead(signal_data):
    """Out-of-sample predictions up to D are identical when the data after D doesn't exist."""
    panel, market = signal_data
    cut = panel["S000"].index[800]
    kw = dict(models=FAST, retrain_every=21, max_train_rows=3000)
    full = walk_forward_rank(panel, market, **kw)["predictions"]
    short = walk_forward_rank(*truncate(panel, market, cut), **kw)["predictions"]
    d = cut.normalize()
    a = full[full["date"] <= d].reset_index(drop=True)
    b = short[short["date"] <= d].reset_index(drop=True)
    assert len(a) > 1000 and len(a) == len(b)
    pd.testing.assert_frame_equal(a[["date", "symbol", "score", "ridge", "factor"]],
                                  b[["date", "symbol", "score", "ridge", "factor"]], check_exact=False, atol=1e-9)
    # Only the label column may differ (it is the future), and it must be NaN when unrealised.
    assert b.loc[b["date"] > panel["S000"].index[800 - 21].normalize(), "fwd"].isna().all()


def test_planted_signal_is_found(signal_eval):
    ev = signal_eval
    tr = ev["track_record"]
    assert ev["skill"] is True and ev["recommended"] == "ml_ensemble"
    assert tr["mean_ic"] > 0.05 and tr["t_stat"] >= 2 and tr["periods"] >= 24
    assert tr["top_minus_universe_annual"] > 0 and tr["long_short_annual"] > 0
    assert tr["out_of_sample"] is True and tr["horizon_days"] == 21
    assert {m["name"] for m in ev["models"]} == {"ridge", "gbm"}
    assert all(m["mean_ic"] is not None for m in ev["models"])
    # Factor rules are scored on the same dates for comparison.
    assert ev["factor"]["track_record"]["periods"] == tr["periods"]
    # Momentum is the planted effect, so its feature IC must be positive.
    mom = next(f for f in ev["feature_ics"] if f["factor"] == "mom_6_1")
    assert mom["mean_ic"] > 0
    edges = ev["edge_by_decile"]["ml_ensemble"]
    assert len(edges) == 10 and edges[-1] > edges[0]
    pred = ev["predictions"]
    assert {"date", "symbol", "score", "ridge", "gbm", "factor", "fwd"} <= set(pred.columns)
    assert pred["date"].min() >= pd.Timestamp(tr["start"])
    json.dumps({k: v for k, v in ev.items() if k != "predictions"})


def test_noise_has_no_skill(noise_data):
    ev = walk_forward_rank(*noise_data, models=FAST)
    assert ev["skill"] is False and ev["recommended"] == "factor_rules"
    assert abs(ev["track_record"]["mean_ic"]) < 0.05


def test_ensemble_matches_zoo_combine():
    rng = np.random.default_rng(3)
    dates = np.repeat(pd.date_range("2024-01-01", periods=4, tz="UTC"), 25)
    preds = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100) * 5 + 2, "c": rng.normal(size=100)})
    got = ensemble_by_date(preds, dates)
    for d in np.unique(dates):
        mask = dates == d
        ref = combine(preds[mask])
        ref = (ref - ref.mean()) / ref.std(ddof=0)
        np.testing.assert_allclose(got[mask].to_numpy(), ref.to_numpy(), atol=1e-12)


def test_fast_rank_ic_matches_evaluation(signal_eval):
    pred = signal_eval["predictions"]
    fast = fast_rank_ic(pred, "score")
    ref = rank_ic_by_date(pred)
    pd.testing.assert_series_equal(fast, ref, check_names=False, check_index_type=False, atol=1e-10)


def test_factor_scores_definition(signal_data):
    panel, market = signal_data
    feats = build_stock_features(panel, market)
    last = feats.index.get_level_values("date").max()
    x = feats.xs(last, level="date", drop_level=False)
    got = factor_scores(x)
    raw = (x["mom_12_1"].rank() + x["high_52w"].rank() - x["vol_60"].rank())  # equal-weight of ranks
    ref = (raw - raw.mean()) / raw.std(ddof=0)
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), atol=1e-9)
    # Raw (un-normalised) features give the same scores.
    raw_feats = build_stock_features(panel, market, normalize=False).xs(last, level="date", drop_level=False)
    np.testing.assert_allclose(factor_scores(raw_feats).to_numpy(), got.to_numpy(), atol=1e-9)


def test_all_zoo_models_run():
    panel, market = make_panel(n_sym=30, years=3.2, signal=0.00015, seed=4)
    ev = walk_forward_rank(panel, market, retrain_every=126, max_train_rows=4000)
    names = {m["name"] for m in ev["models"]}
    assert names == set(available_models())
    for m in ev["models"]:
        assert m["mean_ic"] is not None
    assert set(available_models()) <= set(ev["predictions"].columns)


def test_empty_and_tiny_panels():
    ev = walk_forward_rank({}, None, models=FAST)
    assert ev["skill"] is False and ev["predictions"].empty and ev["retrains"] == []
    lr = latest_rank({}, None, models=FAST)
    assert lr["as_of"] is None and lr["picks"] == [] and lr["skill"] is False
    panel, market = make_panel(n_sym=8, years=0.5, seed=6)  # too short for any features
    assert walk_forward_rank(panel, market, models=FAST)["predictions"].empty


# --------------------------------------------------------------------------- latest picks

def _check_picks_format(res: dict, n: int):
    for key in ("as_of", "model_used", "skill", "universe_size", "models", "track_record", "picks"):
        assert key in res
    picks = res["picks"]
    assert res["universe_size"] == n == len(picks)
    assert [p["rank"] for p in picks] == list(range(1, n + 1))
    scores = [p["score"] for p in picks]
    assert scores == sorted(scores, reverse=True)
    assert picks[0]["percentile"] == 100.0 and picks[-1]["percentile"] == 0.0
    for p in picks:
        assert {"symbol", "name", "score", "rank", "percentile", "expected_edge_annual", "drivers"} <= set(p)
        assert 1 <= len(p["drivers"]) <= 3
        for d in p["drivers"]:
            assert d["factor"] in STOCK_FEATURES and d["effect"] in ("+", "-") and isinstance(d["value"], float)
    json.dumps(res)


def test_latest_rank_without_evaluation_uses_factor_rules(signal_data):
    panel, market = signal_data
    res = latest_rank(panel, market, models=FAST, names={"S000": "Synthetic Zero"})
    _check_picks_format(res, 40)
    assert res["model_used"] == "factor_rules" and res["skill"] is False and res["track_record"] == {}
    assert all(p["expected_edge_annual"] is None for p in res["picks"])
    assert next(p for p in res["picks"] if p["symbol"] == "S000")["name"] == "Synthetic Zero"
    # Factor-rule drivers are only the three factor inputs, with the documented signs.
    for p in res["picks"]:
        for d in p["drivers"]:
            assert d["factor"] in ("mom_12_1", "high_52w", "vol_60")
            sign = -1 if d["factor"] == "vol_60" else 1
            assert (d["effect"] == "+") == (d["value"] * sign > 0)
    assert all(p["ml_score"] is not None for p in res["picks"])
    assert res["as_of"] == panel["S000"].index[-1].normalize().isoformat()


def test_latest_rank_with_skilled_evaluation(signal_data, signal_eval):
    panel, market = signal_data
    res = latest_rank(panel, market, models=["ridge", "gbm"], evaluation=signal_eval)
    _check_picks_format(res, 40)
    assert res["model_used"] == "ml_ensemble" and res["skill"] is True
    assert res["track_record"]["mean_ic"] == signal_eval["track_record"]["mean_ic"]
    assert res["picks"][0]["expected_edge_annual"] is not None
    assert res["picks"][0]["expected_edge_annual"] > res["picks"][-1]["expected_edge_annual"]
    assert {m["name"] for m in res["models"]} == {"ridge", "gbm"}
    assert set(res["comparison"]) == {"ml_ensemble", "factor_rules"}
    # Top picks should be the strongest recent risers in a momentum world.
    top = [p["symbol"] for p in res["picks"][:8]]
    bottom = [p["symbol"] for p in res["picks"][-8:]]
    feats = build_stock_features(panel, market).xs(pd.Timestamp(res["as_of"]), level="date")
    assert feats.loc[top, "mom_6_1"].mean() > feats.loc[bottom, "mom_6_1"].mean()


def test_latest_rank_skips_partial_last_day(signal_data):
    panel, market = signal_data
    nxt = panel["S000"].index[-1] + pd.Timedelta(days=3)
    extra = {}
    for i, (s, df) in enumerate(panel.items()):
        if i < 3:  # only three stocks have today's bar so far
            row = df.iloc[[-1]].copy()
            row.index = [nxt]
            df = pd.concat([df, row])
        extra[s] = df
    res = latest_rank(extra, market, models=FAST, include_ml=False)
    assert res["as_of"] == panel["S000"].index[-1].normalize().isoformat()
    assert res["universe_size"] == 40 and all(p["ml_score"] is None for p in res["picks"])


def test_rank_stocks_wrapper(signal_data):
    panel, market = signal_data
    picks, ev = rank_stocks(panel, market, models=FAST, names={"S001": "One"}, retrain_every=63)
    assert picks["skill"] == ev["skill"]
    assert picks["model_used"] == ("ml_ensemble" if ev["skill"] else "factor_rules")
    _check_picks_format(picks, 40)
    assert "predictions" in ev and not ev["predictions"].empty


def test_invalid_model_arguments(signal_data):
    with pytest.raises(ValueError):
        walk_forward_rank(*signal_data, models=["nope"])
    with pytest.raises(ValueError):
        latest_rank(*signal_data, models=FAST, model_used="magic")
