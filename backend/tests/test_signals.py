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
    signals = walk_forward_signals(frames)
    s = signals["ML1"]
    assert s.between(-1, 1).all() and (s != 0).any()
    assert (s.iloc[:200] == 0).all()  # no prediction before the first trained block
