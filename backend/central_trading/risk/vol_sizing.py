"""Volatility forecasts for position sizing: HAR-RV (default) and EWMA.

Why this module exists (the options research's "option 1"): our options
work found no tradable edge in option *prices*, but it did produce a
volatility model that forecasts next-month volatility markedly better than
the naive alternatives. Better volatility forecasts reliably help in one
place: **sizing**. Volatility-targeted portfolios hold

    position = capital x target_vol / forecast_vol

so a forecast that is too low after a quiet spell over-sizes a position
right before turbulence, and one that is too high after a shock keeps the
book under-invested long after the storm has passed. Moreira & Muir (2017,
"Volatility-Managed Portfolios") and Harvey et al. (2018, "The Impact of
Volatility Targeting") show the risk-adjusted benefit of vol targeting
comes from volatility being *forecastable*; the better the forecast, the
closer realised risk lands to the target.

Two forecasters, same output (an annualised vol per bar, using data up to
and including that bar's close, never later):

* ``ewma_vol_series`` RiskMetrics-style exponentially weighted vol of
  close-to-close returns (J.P. Morgan 1996). Bit-for-bit the estimator the
  C++ engine uses on its own (``ct::EwmaVol``: span 25, seeded with the plain
  mean over the first 20 squared returns), so "ewma" here means exactly
  "what the engine would do without a forecast". Its weakness: it only
  extrapolates the last few weeks and has no notion of a long-run level.

* ``har_vol_series`` HAR-RV (Corsi 2009, "A Simple Approximate Long-Memory
  Model of Realized Volatility"): next month's volatility as a linear blend
  of the last day's, week's and month's realised volatility, fitted in logs
  (vol is roughly log-normal; Andersen, Bollerslev, Diebold & Labys 2003)
  with the log-normal bias correction. The three horizons stand in for
  traders with different holding periods and reproduce volatility's long
  memory with plain OLS. Realised variance per day is the Garman-Klass
  (1980) range estimator plus the squared overnight gap, about 7x more
  efficient than squared close-to-close returns (Yang & Zhang 2000), so
  each month of data says much more about the vol level. The target is
  realised vol over the *next* ``horizon`` days, which is the period a
  position sized today will actually be held.

The HAR pieces (``daily_variance``, ``har_features``, ``forward_vol``,
``HarModel``) are reused from ``options.volatility``, where the model was
built and validated against VIX and naive forecasts. This module adds:
walk-forward fitting with block-vectorised prediction (fast enough for a
500-stock universe), a causal floor against zero-range bars, per-asset
annualisation (252 trading days for stocks, 365 for crypto), and an EWMA
fallback before there is enough history to fit HAR.

No look-ahead: a training sample at day i has a target covering days
i+1..i+h, which is only known after day i+h. The model refit at day t uses
samples i < t - h only (the same purge as ``options.volatility.walk_forward``),
and the forecast at day t uses features built from data up to day t.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..options.volatility import HarModel, daily_variance, forward_vol, har_features

VolModel = Literal["har", "ewma"]
HarTarget = Literal["close", "range"]

#: The unit ``options.volatility`` annualises in. Results are rescaled to the
#: asset's own ``periods_per_year`` afterwards (see ``_rescale``).
_HAR_UNITS = 252.0

#: Engine EWMA defaults (``ct::Config::vol_span`` / ``min_vol_obs``).
EWMA_SPAN = 25
EWMA_MIN_OBS = 20

#: Minimum number of realised training samples before HAR is trusted. Four
#: OLS coefficients need far fewer, but a year of samples covers at least one
#: change of volatility regime, which is what the model must learn.
HAR_MIN_SAMPLES = 250

#: Sanity bounds on an annualised forecast. Outside these the data is broken
#: (bad prints, stale bars), and a sizing model must never act on broken data.
VOL_BOUNDS = (0.01, 5.0)

#: How much history to fetch *before* a backtest/live window so HAR is fitted
#: from the first decision day: ``min_train`` (504 bars, about two trading
#: years) plus slack for holidays and listing gaps. Stocks have 252 bars a
#: calendar year, so three calendar years is ~756 bars.
HISTORY_DAYS = 3 * 365


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def infer_periods_per_year(index: pd.Index) -> float:
    """365 if the bars include weekends (crypto trades every day), else 252.

    Annualisation must match the venue's calendar: a crypto series has 365
    bars a year, so sqrt(252) would understate its annual vol by ~17%.
    """
    if len(index) < 10 or not isinstance(index, pd.DatetimeIndex):
        return 252.0
    weekend = np.asarray(index.dayofweek >= 5)
    return 365.0 if weekend.mean() > 0.1 else 252.0


def _rescale(vol_252: pd.Series, periods_per_year: float) -> pd.Series:
    """Re-annualise a vol computed in 252-day units to ``periods_per_year``.

    The per-bar variance is the same either way; only the annualisation
    constant differs. HAR is fitted in logs with an intercept, so scaling
    every feature and the target by the same constant shifts the intercept
    and scales the forecast exactly by that constant: rescaling afterwards
    is equivalent to fitting in the other unit.
    """
    return vol_252 * math.sqrt(periods_per_year / _HAR_UNITS)


#: A bar more than this many calendar days after the previous one starts a
#: new segment (delisting/relisting, a data outage, a re-quoted pair): its
#: overnight "return" spans months and says nothing about daily volatility.
MAX_GAP_DAYS = 7


def _after_gap(index: pd.Index) -> np.ndarray:
    """True for bars that follow a gap longer than ``MAX_GAP_DAYS``."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return np.zeros(len(index), dtype=bool)
    # Epoch seconds whatever the index's storage unit (ns/us/ms).
    gaps = np.r_[0.0, np.diff(index.as_unit("s").asi8) / 86_400.0]
    return gaps > MAX_GAP_DAYS


def _has_ohlc(bars: pd.DataFrame) -> bool:
    return all(k in bars for k in ("open", "high", "low", "close"))


def realized_variance(bars: pd.DataFrame) -> pd.Series:
    """Per-bar variance proxy with a causal floor.

    With open/high/low/close: Garman-Klass + overnight gap
    (``options.volatility.daily_variance``). With closes only: squared log
    return (the classic close-to-close proxy, noisier but unbiased).

    Gaps: a bar that follows more than ``MAX_GAP_DAYS`` without data keeps
    its intraday range but not its overnight term (or, close-only, is
    treated as unknown), so one re-listing jump can't dominate a year of fits.

    Floor: a bar with no range (halted stock, stale crypto print, missing
    data) yields variance ~0 and log-vol near -11, an outlier that would
    distort the log-linear HAR fit and the next few forecasts. Each day is
    floored at 5% of the median variance of the trailing 63 bars (inclusive,
    so still causal). Genuine quiet days are almost never that far below
    the recent median; broken bars are.
    """
    gap = _after_gap(bars.index)
    if _has_ohlc(bars) and bars[["open", "high", "low"]].notna().all().all():
        var = daily_variance(bars)
        if gap.any():  # drop the multi-month "overnight" jump, keep the intraday range
            o, h, l, c = (np.log(bars.loc[gap, k]) for k in ("open", "high", "low", "close"))
            var[gap] = (0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2).clip(lower=1e-10)
    else:
        close = bars["close"].astype(float)
        var = (np.log(close).diff() ** 2).fillna(0.0).clip(lower=1e-10)
        var[gap] = np.nan  # unknown: replaced by the recent median below (a neutral value)
    median = var.rolling(63, min_periods=5).median()  # trailing, so causal
    floor = 0.05 * median
    var = var.where(var.isna() | floor.isna() | (var >= floor), floor)
    return var.fillna(median).fillna(1e-10).clip(lower=1e-10)


# ---------------------------------------------------------------------------
# EWMA (the engine's own estimator)
# ---------------------------------------------------------------------------
def ewma_vol_series(bars: pd.DataFrame, span: int = EWMA_SPAN, min_obs: int = EWMA_MIN_OBS,
                    periods_per_year: float | None = None) -> pd.Series:
    """Annualised EWMA vol of simple close-to-close returns, per bar (NaN while warming up).

    Mirrors ``ct::EwmaVol``: the first ``min_obs`` squared returns are
    averaged plainly (so one early day can't dominate), after which
    ``var <- var + alpha (r^2 - var)`` with ``alpha = 2 / (span + 1)``.
    The value at bar t includes bar t's return.
    """
    ppy = periods_per_year or infer_periods_per_year(bars.index)
    close = bars["close"].astype(float)
    ret = (close / close.shift(1) - 1.0).iloc[1:]
    out = pd.Series(np.nan, index=bars.index, dtype=float)
    sq = np.nan_to_num(ret.to_numpy() ** 2, nan=0.0)
    if len(sq) < min_obs:
        return out
    var = np.empty(len(sq))
    var[:min_obs] = np.cumsum(sq[:min_obs]) / np.arange(1, min_obs + 1)  # plain mean seed
    if len(sq) > min_obs:
        alpha = 2.0 / (span + 1.0)
        # y[n] = (1 - alpha) y[n-1] + alpha x[n], started from the seed.
        var[min_obs:], _ = lfilter([alpha], [1.0, -(1.0 - alpha)], sq[min_obs:], zi=[(1.0 - alpha) * var[min_obs - 1]])
    vol = np.sqrt(var * ppy)
    vol[: min_obs - 1] = np.nan  # the engine trades only once min_obs returns are in
    out.iloc[1:] = vol
    return out


# ---------------------------------------------------------------------------
# HAR-RV
# ---------------------------------------------------------------------------
def har_forecast_only(bars: pd.DataFrame, horizon: int = 21, min_train: int = 504, refit_every: int = 21,
                      periods_per_year: float | None = None, min_samples: int = HAR_MIN_SAMPLES,
                      target: HarTarget = "close", train_window: int | None = None) -> pd.Series:
    """Walk-forward HAR-RV forecasts per bar; NaN where HAR isn't available yet.

    Refit every ``refit_every`` bars from bar ``min_train`` on (expanding
    window: volatility dynamics are stable enough that more data beats
    recency here; Corsi 2009 fits on the full sample). Between refits the
    model's coefficients are frozen and the whole block is predicted in one
    matrix product, which is what makes 500 symbols x 6 years take seconds.

    ``target`` is what the model is fitted to predict; the *regressors* are
    always the efficient range-based realised vols:

    * ``"close"`` (default, for sizing): realised close-to-close vol over the
      next ``horizon`` bars, the risk a position's P&L actually carries.
      Range estimators measure a slightly different quantity (Garman-Klass
      assumes continuous driftless trading and misses some of the
      overnight/close dynamics), so a model fitted to the range proxy can be
      systematically above or below return volatility, which would make
      every position systematically too small or too large. Fitting to the
      return-based target lets the intercept absorb that gap, while the
      range-based features keep their much lower noise.
    * ``"range"``: the Garman-Klass + overnight proxy itself, i.e. exactly
      the options model (``options.volatility.walk_forward``), kept for
      comparison and for option-pricing use.

    ``train_window`` (bars) switches from an expanding to a rolling fit. On
    the dev data, expanding was more accurate for every stock tested, while a
    ~504-bar window helped crypto, whose volatility level fell steadily
    after 2021 (an expanding fit kept forecasting the 2021 level; see
    ``vol_sizing_results.md``). Default: expanding.
    """
    if target not in ("close", "range"):
        raise ValueError(f"unknown HAR target {target!r}")
    ppy = periods_per_year or infer_periods_per_year(bars.index)
    n = len(bars)
    out = np.full(n, np.nan)
    if n <= min_train or "close" not in bars:
        return pd.Series(out, index=bars.index)
    var = realized_variance(bars)
    X = har_features(var, None)
    # Targets in 252-day units like the features; rescaled to ``ppy`` at the end.
    y = forward_close_vol(bars, horizon, _HAR_UNITS) if target == "close" else forward_vol(var, horizon)
    valid = X.notna().all(axis=1).to_numpy() & np.isfinite(X.to_numpy()).all(axis=1)
    has_target = (y.notna() & np.isfinite(y) & (y > 0)).to_numpy()  # log(0) is undefined
    positions = np.arange(n)
    Xv = X.to_numpy()
    model: HarModel | None = None
    for t in range(min_train, n, refit_every):
        # Samples whose target window (i+1..i+h) closed before day t.
        train = valid & has_target & (positions < t - horizon)
        if train_window is not None:
            train &= positions >= t - horizon - train_window
        if train.sum() >= min_samples:
            model = HarModel.fit(X[train], y[train])
        if model is None:
            continue
        block = slice(t, min(t + refit_every, n))
        rows = valid[block]
        if rows.any():
            A = np.column_stack([np.ones(rows.sum()), Xv[block][rows]])
            pred = np.exp(A @ model.coef + 0.5 * model.resid_var)  # log-normal bias correction
            seg = out[block]
            seg[rows] = pred
            out[block] = seg
    vol = _rescale(pd.Series(out, index=bars.index), ppy)
    lo, hi = VOL_BOUNDS
    return vol.where(np.isfinite(vol) & (vol >= lo) & (vol <= hi))


def har_vol_series(bars: pd.DataFrame, horizon: int = 21, min_train: int = 504, refit_every: int = 21,
                   periods_per_year: float | None = None, fallback: bool = True,
                   target: HarTarget = "close", train_window: int | None = None) -> pd.Series:
    """Causal annualised vol forecast per bar: HAR-RV, with EWMA before HAR is ready.

    Parameters mirror ``options.volatility.walk_forward``: ``horizon`` is the
    forecast window (21 bars ~ one month, a typical holding period between
    rebalances), ``min_train`` the history needed before the first fit.
    ``periods_per_year`` defaults to 365 for bars that include weekends
    (crypto), else 252; it must match the engine's ``periods_per_year``
    because the engine de-annualises with it.

    With ``fallback`` (default), bars before HAR is available (or where its
    forecast is out of bounds) get the EWMA estimate, so callers always
    get a usable number once ~20 returns exist. Without it they stay NaN.
    ``target`` and ``train_window`` are explained in ``har_forecast_only``.
    """
    ppy = periods_per_year or infer_periods_per_year(bars.index)
    har = har_forecast_only(bars, horizon, min_train, refit_every, ppy, target=target, train_window=train_window)
    if not fallback:
        return har.rename("vol")
    return har.fillna(ewma_vol_series(bars, periods_per_year=ppy)).rename("vol")


def vol_series(bars: pd.DataFrame, model: VolModel = "har", periods_per_year: float | None = None) -> pd.Series:
    """Dispatch on ``settings.vol_model``."""
    if model == "har":
        return har_vol_series(bars, periods_per_year=periods_per_year)
    if model == "ewma":
        return ewma_vol_series(bars, periods_per_year=periods_per_year).rename("vol")
    raise ValueError(f"unknown vol model {model!r}")


def latest_vol(bars: pd.DataFrame, model: VolModel = "har", periods_per_year: float | None = None) -> float | None:
    """Most recent finite forecast (what a live rebalance sizes with), or None."""
    s = vol_series(bars, model, periods_per_year).dropna()
    return float(s.iloc[-1]) if len(s) else None


def panel_vols(panel: dict[str, pd.DataFrame], model: VolModel = "har",
               periods_per_year: float | None = None) -> dict[str, pd.Series]:
    """``vol_series`` for every symbol of a panel; empty frames are skipped."""
    return {s: vol_series(df, model, periods_per_year) for s, df in panel.items() if not df.empty}


# ---------------------------------------------------------------------------
# Honest scoring: does HAR actually forecast better than EWMA here?
# ---------------------------------------------------------------------------
def forward_close_vol(bars: pd.DataFrame, horizon: int = 21, periods_per_year: float | None = None) -> pd.Series:
    """Realised annualised close-to-close vol over the *next* ``horizon`` bars.

    This, not the range-based proxy, is the risk a position's P&L actually
    experiences, so it is the fair yardstick for a sizing forecast. Zero-mean
    (sum of squared returns), like the EWMA estimator and RiskMetrics.
    """
    ppy = periods_per_year or infer_periods_per_year(bars.index)
    close = bars["close"].astype(float)
    sq = (close / close.shift(1) - 1.0) ** 2
    sq[_after_gap(bars.index)] = np.nan  # a return spanning a data gap is not daily risk
    # Mean of the next `horizon` squared returns (a window touching a gap is unknown).
    fwd = sq[::-1].rolling(horizon).mean()[::-1].shift(-1)
    return np.sqrt(ppy * fwd)


def forecast_track_record(bars: pd.DataFrame, horizon: int = 21, periods_per_year: float | None = None,
                          target: HarTarget = "close") -> dict:
    """Out-of-sample accuracy of HAR vs EWMA vs realised next-``horizon``-day vol.

    Scored only on days where both forecasts exist and the outcome is
    known. Reports mean absolute error in vol points, QLIKE (Patton 2011,
    the loss that ranks variance forecasts correctly under noisy proxies),
    and bias (mean forecast / realised; >1 = over-forecasts, which means
    under-investing).
    """
    ppy = periods_per_year or infer_periods_per_year(bars.index)
    d = pd.DataFrame({
        "har": har_forecast_only(bars, horizon, periods_per_year=ppy, target=target),
        "ewma": ewma_vol_series(bars, periods_per_year=ppy),
        "actual": forward_close_vol(bars, horizon, ppy),
    }).dropna()
    d = d[(d > 0).all(axis=1)]
    if len(d) < 50:
        return {"days": int(len(d))}

    def score(col: str) -> dict:
        f, a = d[col].to_numpy(), d["actual"].to_numpy()
        ratio = (a / f) ** 2
        return {"mae_vol_pts": round(float(np.mean(np.abs(f - a)) * 100), 2),
                "qlike": round(float(np.mean(ratio - np.log(ratio) - 1.0)), 4),
                "bias": round(float(np.mean(f) / np.mean(a)), 3)}

    har, ewma = score("har"), score("ewma")
    return {"days": int(len(d)), "har": har, "ewma": ewma,
            "better": "har" if har["qlike"] < ewma["qlike"] else "ewma"}


__all__ = [
    "HISTORY_DAYS", "MAX_GAP_DAYS", "VOL_BOUNDS", "HarTarget", "VolModel", "ewma_vol_series", "forecast_track_record", "forward_close_vol",
    "har_forecast_only", "har_vol_series", "infer_periods_per_year", "latest_vol", "panel_vols",
    "realized_variance", "vol_series",
]
