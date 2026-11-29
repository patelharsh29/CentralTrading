from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ingestion.storage import bars_to_frame
from central_trading.signals.features import FEATURE_COLUMNS, build_features, ffd_weights
from central_trading.signals.labeling import average_uniqueness, cusum_events, triple_barrier_labels
from central_trading.signals.model import build_dataset, evaluate, walk_forward_signals
from central_trading.signals.validation import bet_size, deflated_sharpe, purged_kfold, walk_forward

END = datetime.now(timezone.utc)


def _bars(symbol="ML", days=1500):
    return bars_to_frame(SyntheticMarketData().get_bars(symbol, END - timedelta(days=days), END))


def test_triple_barrier_hits_the_right_barrier():
    idx = pd.date_range("2024-01-01", periods=8, freq="D")
    close = pd.Series([100, 101, 103, 106, 100, 99, 98, 97], index=idx, dtype=float)
    vol = pd.Series(0.01, index=idx)
    labels = triple_barrier_labels(close, idx[[0, 3]], vol, profit_take=2, stop_loss=2, max_holding=3)
    assert labels.loc[idx[0], "label"] == 1 and labels.loc[idx[0], "t1"] == idx[2]  # +3% >= 2 * 1%
    assert labels.loc[idx[3], "label"] == -1  # 106 -> 100 is a -5.7% stop


def test_uniqueness_penalises_overlap():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    t1 = pd.Series([idx[4], idx[4], idx[9]], index=[idx[0], idx[0] + pd.Timedelta(days=1), idx[7]])
    u = average_uniqueness(t1, idx)
    assert u.iloc[2] == 1.0  # never overlaps
    assert u.iloc[0] < 1.0 and u.iloc[1] < 1.0


def test_purged_kfold_has_no_label_overlap():
    idx = pd.date_range("2020-01-01", periods=300, freq="D")
    t0 = pd.Series(idx)
    t1 = pd.Series(idx + pd.Timedelta(days=10))
    for train, test in purged_kfold(t0, t1, n_splits=5, embargo_pct=0.02):
        test_start, test_end = t0.iloc[test].min(), t0.iloc[test].max()
        overlap = (t1.iloc[train] >= test_start) & (t0.iloc[train] <= test_end)
        assert not overlap.any()


def test_walk_forward_trains_only_on_resolved_labels():
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    t0, t1 = pd.Series(idx), pd.Series(idx + pd.Timedelta(days=10))
    for train, start, _ in walk_forward(t0, t1, min_train_dates=100, step=50):
        assert (t1.iloc[train] < start).all()


def test_features_are_backward_looking():
    bars = _bars(days=600)
    full = build_features(bars)
    truncated = build_features(bars.iloc[:-50])
    pd.testing.assert_frame_equal(full.iloc[:-50].dropna(), truncated.dropna(), check_exact=False)
    assert list(full.columns) == FEATURE_COLUMNS


def test_bet_size_properties():
    m = bet_size(np.array([0.5, 0.6, 0.9, 0.1]), step=0)
    assert m[0] == 0 and 0 < m[1] < m[2] <= 1 and m[3] < 0
    assert abs(ffd_weights(1.0, 1e-5).sum()) < 1e-9  # d=1 is plain differencing


def test_deflated_sharpe_falls_with_more_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 750))
    assert deflated_sharpe(r, 100) < deflated_sharpe(r, 1)


def test_cusum_and_model_pipeline_end_to_end():
    frames = {"ML1": _bars("ML1"), "ML2": _bars("ML2")}
    assert len(cusum_events(frames["ML1"]["close"], 0.02)) > 20
    ds, feats = build_dataset(frames)
    report = evaluate(ds, n_splits=4)
    assert report["samples"] > 100 and 0 <= report.get("auc", 0.5) <= 1
    signals, gate = walk_forward_signals(frames, min_auc=0.0, min_calls=50)  # gate forced open
    s = signals["ML1"].dropna()
    assert len(s) > 100 and s.between(-1, 1).all() and (s != 0).any()
    assert signals["ML1"].iloc[:200].isna().all()  # no prediction before the first trained block
    closed, status = walk_forward_signals(frames, min_auc=0.99)  # impossible bar: predictions never vote
    assert closed["ML1"].isna().all() and status["open"] is False


def test_market_features_are_backward_looking_and_optional():
    from central_trading.signals.features import MARKET_COLUMNS, market_features

    bars = _bars("MKT", days=500)
    assert (market_features(bars)[MARKET_COLUMNS] == 0).all().all()  # no SPY column: neutral zeros
    bars["mkt_close"] = _bars("SPYX", days=500)["close"].reindex(bars.index, method="ffill")
    full = market_features(bars)
    part = market_features(bars.iloc[:-30])
    pd.testing.assert_frame_equal(full.iloc[:-30].dropna(), part.dropna())


def test_scale_forecast_targets_average_half_without_lookahead():
    from central_trading.signals.model import scale_forecast

    rng = np.random.default_rng(1)
    bets = pd.Series(rng.normal(0, 0.05, 600)).clip(-1, 1)
    scaled = scale_forecast(bets)
    assert abs(scaled.iloc[100:].abs().mean() - 0.5) < 0.1  # small raw bets now matter
    assert scaled.between(-1, 1).all()
    pd.testing.assert_series_equal(scale_forecast(bets.iloc[:300]), scaled.iloc[:300])  # no look-ahead


def test_latest_predictions_and_track_record():
    from central_trading.signals.model import latest_predictions, track_record, walk_forward_probabilities

    spy = _bars("SPYX")["close"]
    frames = {}
    for sym in ("PR1", "PR2"):
        b = _bars(sym)
        b["mkt_close"] = spy.reindex(b.index, method="ffill")
        frames[sym] = b
    probs, ds = walk_forward_probabilities(frames)
    record = track_record(probs, ds)
    assert record["_all"]["calls"] > 50 and 0 <= record["_all"]["accuracy"] <= 1
    latest = latest_predictions(frames)
    p = latest["PR1"]
    assert 0 <= p["prob_up"] <= 1 and -1 <= p["bet_size"] <= 1
    assert {d["factor"] for d in p["drivers"]} >= {"News sentiment", "Market backdrop", "Medium-term trend"}
    assert p["horizon_days"] == 10 and p["move_pct"] > 0
