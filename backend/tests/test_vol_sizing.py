"""HAR-RV / EWMA volatility forecasts for sizing, and their path into the engine.

All data is synthetic (the repo's SyntheticMarketData or processes built
here with known volatility); nothing touches the network.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from central_trading.config import get_settings
from central_trading.engine_client import EngineClient, EngineConfig
from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ingestion.storage import bars_to_frame
from central_trading.risk.vol_sizing import (
    VOL_BOUNDS, ewma_vol_series, forecast_track_record, forward_close_vol, har_forecast_only, har_vol_series,
    infer_periods_per_year, latest_vol, panel_vols, realized_variance, vol_series,
)

END = datetime.now(timezone.utc)
engine_built = pytest.mark.skipif(not EngineClient().available, reason="C++ engine not built")


def _synthetic(symbol: str = "AAA", years: int = 6) -> pd.DataFrame:
    md = SyntheticMarketData()
    return bars_to_frame(md.get_bars(symbol, END - timedelta(days=365 * years), END))


def _bars_from_vol(daily_vol: np.ndarray, seed: int = 7, weekends: bool = False) -> pd.DataFrame:
    """OHLC bars whose true daily vol is ``daily_vol`` (intraday range consistent with it)."""
    rng = np.random.default_rng(seed)
    n = len(daily_vol)
    freq = "D" if weekends else "B"
    index = pd.date_range("2015-01-02", periods=n, freq=freq, tz="UTC")
    close = np.empty(n)
    open_ = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)
    price = 100.0
    for i, sigma in enumerate(daily_vol):
        o = price * math.exp(rng.normal(0, sigma * 0.3))  # overnight gap
        c = o * math.exp(rng.normal(0, sigma * math.sqrt(1 - 0.09)))
        wick = abs(rng.normal(0, sigma * 0.5))
        open_[i], close[i] = o, c
        high[i] = max(o, c) * math.exp(wick)
        low[i] = min(o, c) * math.exp(-wick)
        price = c
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1e6}, index=index)


def _log_ar_vol(n: int, seed: int = 3) -> np.ndarray:
    """Persistent, mean-reverting log-vol process (stochastic vol, roughly what markets do)."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.985 * x[i - 1] + rng.normal(0, 0.12)
    return 0.012 * np.exp(x)


# ---------------------------------------------------------------------------
# EWMA: must match the engine's own estimator
# ---------------------------------------------------------------------------
def test_ewma_matches_engine_recursion():
    bars = _synthetic(years=2)
    got = ewma_vol_series(bars, periods_per_year=252)
    ret = (bars.close / bars.close.shift(1) - 1).iloc[1:].to_numpy()
    alpha, var, expected = 2 / 26, 0.0, []
    for k, r in enumerate(ret, start=1):  # ct::EwmaVol::update, line for line
        var = var + (r * r - var) / k if k <= 20 else var + alpha * (r * r - var)
        expected.append(math.sqrt(var * 252) if k >= 20 else np.nan)
    np.testing.assert_allclose(got.iloc[1:].to_numpy(), np.array(expected), rtol=1e-10, equal_nan=True)
    assert got.iloc[:20].isna().all() and got.iloc[20:].notna().all()


def test_ewma_short_history_is_nan():
    bars = _synthetic(years=1).iloc[:10]
    assert ewma_vol_series(bars).isna().all()


# ---------------------------------------------------------------------------
# HAR: causality, fallback, units
# ---------------------------------------------------------------------------
def test_har_is_causal_truncation_and_future_shock():
    bars = _synthetic(years=5)
    full = har_vol_series(bars)
    k = 900
    head = har_vol_series(bars.iloc[:k])
    pd.testing.assert_series_equal(full.iloc[:k], head)  # later bars never change earlier forecasts
    shocked = bars.copy()
    shocked.iloc[k:, :4] *= np.linspace(1.0, 3.0, len(bars) - k)[:, None]  # wild future
    pd.testing.assert_series_equal(har_vol_series(shocked).iloc[:k], full.iloc[:k])


def test_har_falls_back_to_ewma_before_min_train():
    bars = _synthetic(years=4)
    har_only = har_forecast_only(bars)
    assert har_only.iloc[:504].isna().all() and har_only.iloc[504:].notna().mean() > 0.99
    blended = har_vol_series(bars)
    ewma = ewma_vol_series(bars)
    pd.testing.assert_series_equal(blended.iloc[:504], ewma.iloc[:504], check_names=False)
    assert not np.allclose(blended.iloc[504:], ewma.iloc[504:])  # HAR genuinely takes over
    assert har_vol_series(bars, fallback=False).iloc[:504].isna().all()


def test_har_needs_enough_realised_samples():
    bars = _synthetic(years=4)
    # min_train passed but too few samples with realised targets -> no HAR fit.
    assert har_forecast_only(bars, min_train=200, min_samples=10_000).isna().all()


def test_periods_per_year_inferred_and_scaled():
    vol = np.full(900, 0.02)
    stocks = _bars_from_vol(vol)
    crypto = _bars_from_vol(vol, weekends=True)
    assert infer_periods_per_year(stocks.index) == 252.0
    assert infer_periods_per_year(crypto.index) == 365.0
    # Same bars, different annualisation: forecasts scale by exactly sqrt(365/252).
    a = har_forecast_only(crypto, periods_per_year=252)
    b = har_forecast_only(crypto, periods_per_year=365)
    ok = a.notna()
    np.testing.assert_allclose(b[ok] / a[ok], math.sqrt(365 / 252), rtol=1e-9)
    # A 2%/day process should come out near 2% * sqrt(252) ~ 32%/yr (stocks units).
    assert har_vol_series(stocks).iloc[-100:].median() == pytest.approx(0.02 * math.sqrt(252), rel=0.15)


def test_har_tracks_a_volatility_regime_change():
    vol = np.r_[np.full(800, 0.01), np.full(300, 0.03)]
    f = har_vol_series(_bars_from_vol(vol))
    calm, storm = f.iloc[700:795].median(), f.iloc[900:1100].median()
    assert calm == pytest.approx(0.01 * math.sqrt(252), rel=0.25)
    assert storm == pytest.approx(0.03 * math.sqrt(252), rel=0.25)


def test_har_beats_ewma_on_persistent_stochastic_vol():
    bars = _bars_from_vol(_log_ar_vol(2500))
    record = forecast_track_record(bars)
    assert record["days"] > 1500
    assert record["better"] == "har"
    assert record["har"]["qlike"] < record["ewma"]["qlike"]
    assert record["har"]["mae_vol_pts"] < record["ewma"]["mae_vol_pts"]
    assert 0.8 < record["har"]["bias"] < 1.25


def test_close_target_calibrates_the_level_range_target_matches_options_model(monkeypatch):
    # These bars' wicks make the range proxy read high relative to return vol.
    # Fitted to the range proxy, HAR inherits that bias (positions too small);
    # fitted to forward close-to-close vol, the intercept absorbs it.
    bars = _bars_from_vol(_log_ar_vol(2500, seed=4), seed=4)
    close, rng = forecast_track_record(bars), forecast_track_record(bars, target="range")
    assert abs(close["har"]["bias"] - 1) < abs(rng["har"]["bias"] - 1)
    assert abs(close["har"]["bias"] - 1) < 0.08
    # The "range" target is the options model's walk-forward, refit for refit
    # (compared without our zero-range floor, which the options model lacks).
    from central_trading.options import volatility
    from central_trading.risk import vol_sizing

    monkeypatch.setattr(vol_sizing, "realized_variance", volatility.daily_variance)
    wf = volatility.walk_forward(bars, None)["forecast"]
    ours = har_forecast_only(bars, target="range")
    both = wf.notna() & ours.notna()
    assert both.sum() > 1500
    np.testing.assert_allclose(ours[both], wf[both], rtol=1e-8)
    with pytest.raises(ValueError):
        har_forecast_only(bars, target="vix")  # type: ignore[arg-type]


def test_rolling_window_adapts_to_a_falling_vol_level():
    # Vol halves for good after year three: a rolling fit catches up, an
    # expanding fit keeps some memory of the old level. Both stay causal.
    vol = np.r_[np.full(900, 0.04), np.full(1100, 0.02)]
    bars = _bars_from_vol(vol, weekends=True)
    true = 0.02 * math.sqrt(365)
    late = slice(1700, 1950)
    expanding = har_forecast_only(bars).iloc[late].median()
    rolling = har_forecast_only(bars, train_window=504).iloc[late].median()
    assert abs(rolling / true - 1) <= abs(expanding / true - 1) + 1e-9
    assert rolling == pytest.approx(true, rel=0.15)
    k = 1500
    pd.testing.assert_series_equal(har_vol_series(bars.iloc[:k], train_window=504),
                                   har_vol_series(bars, train_window=504).iloc[:k])


def test_track_record_reports_insufficient_data():
    assert forecast_track_record(_synthetic(years=1)) == {"days": 0}


def test_zero_range_bars_do_not_break_the_forecast():
    bars = _bars_from_vol(np.full(1000, 0.015))
    broken = bars.copy()
    stale = broken.index[600:640]
    broken.loc[stale, ["open", "high", "low"]] = broken.loc[stale, "close"].to_numpy()[:, None]  # flat prints
    var = realized_variance(broken)
    assert (var.loc[stale] > 0.01 * var.iloc[:600].median()).all()  # floored, not ~1e-10
    f = har_vol_series(broken)
    lo, hi = VOL_BOUNDS
    assert f.iloc[30:].between(lo, hi).all()
    assert f.iloc[640:700].median() > 0.5 * 0.015 * math.sqrt(252)


def test_data_gap_jump_is_not_treated_as_daily_risk():
    # A pair that vanishes for over a year and comes back re-quoted 7x higher
    # (this happened to SOL/USD in the dev database).
    a = _bars_from_vol(np.full(700, 0.03), seed=1, weekends=True)
    b = _bars_from_vol(np.full(700, 0.03), seed=2, weekends=True)
    b[["open", "high", "low", "close"]] *= 7 * a["close"].iloc[-1] / b["open"].iloc[0]
    b.index = b.index + (a.index[-1] - b.index[0]) + pd.Timedelta(days=417)
    bars = pd.concat([a, b])
    var = realized_variance(bars)
    assert var.iloc[700] < 20 * var.iloc[600:700].median()  # no 680% "overnight" move
    fwd = forward_close_vol(bars, 21)
    assert fwd.iloc[679:700].isna().all()  # windows spanning the gap are unknown, not huge
    f = har_vol_series(bars)
    assert f.iloc[700:760].max() < 2 * 0.03 * math.sqrt(365)
    close_only = realized_variance(bars[["close"]])
    assert close_only.iloc[700] < 20 * close_only.iloc[600:700].median()


def test_close_only_bars_are_supported():
    bars = _bars_from_vol(np.full(900, 0.02))[["close"]]
    f = har_vol_series(bars)
    assert f.iloc[-50:].notna().all()
    assert f.iloc[-50:].median() == pytest.approx(0.02 * math.sqrt(252), rel=0.25)


def test_dispatch_latest_and_panel():
    bars = _synthetic(years=3)
    assert latest_vol(bars, "har") == pytest.approx(har_vol_series(bars).iloc[-1])
    assert latest_vol(bars, "ewma") == pytest.approx(ewma_vol_series(bars).iloc[-1])
    assert latest_vol(bars.iloc[:5]) is None
    with pytest.raises(ValueError):
        vol_series(bars, "garch")  # type: ignore[arg-type]
    vols = panel_vols({"AAA": bars, "EMPTY": bars.iloc[:0]})
    assert set(vols) == {"AAA"}


def test_forward_close_vol_is_forward_looking():
    bars = _bars_from_vol(np.r_[np.full(100, 0.01), np.full(100, 0.04)])
    fwd = forward_close_vol(bars, horizon=21)
    assert fwd.iloc[78] == pytest.approx(0.01 * math.sqrt(252), rel=0.5)  # window 79..99: calm
    assert fwd.iloc[100] > 2 * fwd.iloc[70]  # window 101..121: storm
    assert fwd.iloc[-21:].isna().all()  # future not yet known


def test_fast_enough_for_a_full_universe():
    bars = _synthetic(years=8)
    t0 = time.perf_counter()
    for _ in range(10):
        har_vol_series(bars)
    per_symbol = (time.perf_counter() - t0) / 10
    assert per_symbol < 0.25  # 500 symbols in about two minutes at worst


# ---------------------------------------------------------------------------
# Engine client: the vol column
# ---------------------------------------------------------------------------
def test_to_csv_sends_vol_only_when_present_and_sanitises():
    bars = _synthetic(years=1).iloc[:5]
    plain = EngineClient.to_csv({"AAA": bars})
    assert "vol" not in plain.splitlines()[0].split(",")
    with_vol = bars.copy()
    with_vol["vol"] = [0.3, np.nan, -1.0, np.inf, 0.25]
    lines = EngineClient.to_csv({"AAA": with_vol, "BBB": bars}).splitlines()
    header = lines[0].split(",")
    col = header.index("vol")
    rows = [ln.split(",") for ln in lines[1:]]
    a_vals = [r[col] for r in rows if r[1] == "AAA"]
    assert a_vals == ["0.3", "", "", "", "0.25"]  # bad forecasts -> empty (engine uses EWMA)
    assert all(r[col] == "" for r in rows if r[1] == "BBB")


@engine_built
def test_engine_sizes_with_the_supplied_forecast():
    bars = _synthetic(years=2)
    cfg = EngineConfig(rules=["hold"], buffer=0.0, max_position_weight=5.0, max_leverage=5.0,
                       stop_atr_multiple=0, max_drawdown=0)
    client = EngineClient()
    low, high = bars.copy(), bars.copy()
    low["vol"], high["vol"] = 0.20, 0.40
    a = client.backtest({"AAA": low}, cfg)["targets"][0]
    b = client.backtest({"AAA": high}, cfg)["targets"][0]
    assert a["daily_vol"] == pytest.approx(0.20 / math.sqrt(252))
    assert a["weight"] == pytest.approx(0.15 / 0.20, rel=1e-6)
    assert b["weight"] == pytest.approx(a["weight"] / 2, rel=1e-6)
    ewma = client.backtest({"AAA": bars}, cfg)["targets"][0]
    assert ewma["daily_vol"] == pytest.approx(ewma_vol_series(bars).iloc[-1] / math.sqrt(252), rel=1e-6)


@engine_built
def test_engine_with_har_series_end_to_end():
    bars = _synthetic(years=4)
    framed = bars.copy()
    framed["vol"] = har_vol_series(bars)
    cfg = EngineConfig(rules=["hold"], buffer=0.0, max_position_weight=5.0, max_leverage=5.0,
                       stop_atr_multiple=0, max_drawdown=0)
    t = EngineClient().backtest({"AAA": framed}, cfg)["targets"][0]
    assert t["daily_vol"] == pytest.approx(framed["vol"].iloc[-1] / math.sqrt(252), rel=1e-6)


# ---------------------------------------------------------------------------
# TradingService._frames
# ---------------------------------------------------------------------------
def _service(vol_model: str):
    from central_trading.signals.service import SignalService
    from central_trading.trading.service import TradingService

    settings = get_settings().model_copy(update={"vol_model": vol_model})
    return TradingService(None, settings, None, signals=SignalService(settings))  # type: ignore[arg-type]


def _spec(*symbols: str):
    from central_trading.trading.strategy import StrategySpec

    return StrategySpec(name="t", summary="t", symbols=list(symbols), use_ml=False, use_sentiment=False)


def test_frames_add_har_vol_from_longer_history():
    svc = _service("har")
    start = END - timedelta(days=200)  # far less than HAR's 504-bar minimum on its own
    frames = svc._frames(_spec("AAPL", "MSFT"), start, END)
    for symbol, frame in frames.items():
        assert "vol" in frame
        assert frame["vol"].notna().all()  # longer history -> HAR from the first bar
        md = SyntheticMarketData()
        history = bars_to_frame(md.get_bars(symbol, start - timedelta(days=3 * 365), END))
        expected = har_vol_series(history, fallback=False).reindex(frame.index)
        np.testing.assert_allclose(frame["vol"].to_numpy(), expected.to_numpy(), rtol=1e-9)


def test_frames_crypto_only_annualise_with_365():
    frames = _service("har")._frames(_spec("BTC/USD"), END - timedelta(days=120), END)
    md = SyntheticMarketData()
    history = bars_to_frame(md.get_bars("BTC/USD", END - timedelta(days=120 + 3 * 365), END))
    expected = har_vol_series(history, periods_per_year=365).reindex(frames["BTC/USD"].index)
    np.testing.assert_allclose(frames["BTC/USD"]["vol"].to_numpy(), expected.to_numpy(), rtol=1e-9)


def test_frames_ewma_model_leaves_sizing_to_the_engine():
    frames = _service("ewma")._frames(_spec("AAPL"), END - timedelta(days=200), END)
    assert "vol" not in frames["AAPL"]
