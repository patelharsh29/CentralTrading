"""Research guards: lockbox purge, multiple-testing hurdles, and a tiny tuning run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ml.research import lockbox, stats
from central_trading.ml.stocks import prepare_dataset


@pytest.fixture(scope="module")
def dataset():
    from datetime import datetime, timedelta, timezone

    from central_trading.ingestion.storage import bars_to_frame

    md = SyntheticMarketData()
    end = datetime.now(timezone.utc)
    syms = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "JPM", "XOM", "KO", "WMT", "PFE", "DIS"]
    panel = {s: bars_to_frame(md.get_bars(s, end - timedelta(days=365 * 4), end)) for s in syms}
    return prepare_dataset(panel, None, horizon=21)


def test_lockbox_cut_has_no_rows_or_labels_inside(dataset):
    research, start = lockbox.cut(dataset, months=12)
    dates = pd.to_datetime(research.features.index.get_level_values("date"))
    assert dates.max() < start
    # Purge: any row whose 21-day label would be realised in the lockbox has no label.
    start_pos = dataset.calendar.searchsorted(start)
    pos = research.row_positions()
    leaky = pos + dataset.horizon >= start_pos
    assert leaky.any() and research.target[leaky].isna().all() and research.fwd[leaky].isna().all()
    assert research.target[~leaky].notna().any()
    assert len(research.calendar) == start_pos


def test_ledger_flags_repeat_openings(tmp_path):
    path = tmp_path / "ledger.json"
    first = lockbox.record_opening("stocks", "tuned lightgbm beats default", {"ic": 0.01}, path)
    second = lockbox.record_opening("stocks", "second idea", {"ic": 0.02}, path)
    other = lockbox.record_opening("crypto", "x", {}, path)
    assert first["clean"] and not second["clean"] and second["prior_openings"] == 1 and other["clean"]
    assert len(lockbox.ledger(path)) == 3


@pytest.mark.parametrize("n,expected", [(1, 1.96), (10, 2.81), (100, 3.48)])
def test_bonferroni_hurdle_grows_with_trials(n, expected):
    assert stats.bonferroni_t(n) == pytest.approx(expected, abs=0.01)


def test_haircut_and_verdict():
    assert stats.haircut_t(2.5, 1) == pytest.approx(2.5, abs=1e-6)
    assert stats.haircut_t(2.5, 30) < 1.0  # a lucky 2.5 among 30 tries is nothing
    assert not stats.verdict(2.6, 30)["passes"]
    assert stats.verdict(4.0, 30)["passes"]
    assert stats.holm([0.001, 0.04, 0.03], alpha=0.05) == [True, False, False]


def test_tiny_tuning_run(dataset, monkeypatch, tmp_path):
    from central_trading.ml.research import tune as tune_mod

    monkeypatch.setattr(tune_mod, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(tune_mod.tracking, "_mlflow", lambda: None)  # no files from tests
    res = tune_mod.tune("ridge", trials=3, retrain_every=126, dataset=dataset)
    assert len(res["trials"]) == 3 and res["verdict"]["trials"] == 3
    assert res["lockbox_start"] and np.isfinite(res["best"]["mean_ic"] or 0.0)
    assert (tmp_path / res["path"].split("/")[-1]).exists()
