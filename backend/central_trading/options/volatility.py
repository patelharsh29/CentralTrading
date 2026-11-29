"""Volatility forecasting: the model the options strategy relies on.

Why volatility, not price direction: daily returns are close to
unpredictable, but volatility clusters. Calm follows calm, turbulence
follows turbulence (Mandelbrot 1963; Engle 1982). Options are priced on
expected volatility, so a better-than-market volatility forecast is the
edge that matters for options. Unlike direction, it can be measured
honestly and is usually substantial.

Model: HAR-IV.

* **HAR-RV** (Corsi 2009, "A Simple Approximate Long-Memory Model of
  Realized Volatility"): tomorrow's volatility is a linear blend of
  yesterday's, last week's and last month's realized volatility. These are
  three horizons of traders, which mimics long memory with plain OLS.
* **+ implied volatility** (Busch, Christensen & Nielsen 2011, "The role of
  implied volatility in forecasting future realized volatility"): adding
  the options market's own forecast (VIX-type index) improves HAR forecasts.
* Fit in logs (volatility is roughly log-normal), with the log-normal
  bias correction when converting back.

Realized volatility comes from daily OHLC with the Garman-Klass (1980)
range estimator plus the overnight gap, which is about 7x more efficient
than close-to-close squared returns (Garman & Klass; Yang & Zhang 2000).

Accuracy is scored only out-of-sample (walk-forward; the model never sees
the period it forecasts) against two naive benchmarks: last month's
realized volatility, and implied volatility itself. Losses are vol-point
error and QLIKE (Patton 2011), the loss that ranks volatility forecasts
correctly even with noisy proxies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
HORIZON = 21  # ~30 calendar days: matches VIX's 30-day horizon


def daily_variance(bars: pd.DataFrame) -> pd.Series:
    """Per-day variance: overnight gap^2 + Garman-Klass intraday variance."""
    o, h, l, c = (np.log(bars[k]) for k in ("open", "high", "low", "close"))
    overnight = (o - c.shift(1)) ** 2
    gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return (overnight.fillna(0.0) + gk).clip(lower=1e-10)


def forward_vol(var: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Realized annualized vol over the *next* ``horizon`` days (the target)."""
    fwd_mean = var[::-1].rolling(horizon).mean()[::-1].shift(-1)
    return np.sqrt(TRADING_DAYS * fwd_mean)


def har_features(var: pd.Series, implied: pd.Series | None) -> pd.DataFrame:
    """Log-volatility features at three horizons, plus log implied vol when available."""
    ann = lambda v: np.sqrt(TRADING_DAYS * v)  # noqa: E731
    f = pd.DataFrame({
        "rv_d": np.log(ann(var)),
        "rv_w": np.log(ann(var.rolling(5).mean())),
        "rv_m": np.log(ann(var.rolling(22).mean())),
    })
    if implied is not None:
        f["iv"] = np.log(implied.reindex(var.index).ffill())
    return f


@dataclass
class HarModel:
    coef: np.ndarray
    resid_var: float

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series) -> "HarModel":
        A = np.column_stack([np.ones(len(X)), X.to_numpy()])
        coef, *_ = np.linalg.lstsq(A, np.log(y.to_numpy()), rcond=None)
        resid = np.log(y.to_numpy()) - A @ coef
        return cls(coef, float(resid.var()))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        A = np.column_stack([np.ones(len(X)), X.to_numpy()])
        return np.exp(A @ self.coef + 0.5 * self.resid_var)  # log-normal bias correction


def walk_forward(bars: pd.DataFrame, implied: pd.Series | None, horizon: int = HORIZON,
                 min_train: int = 504, refit_every: int = 21) -> pd.DataFrame:
    """Out-of-sample forecasts for every day after ``min_train`` days.

    A training sample at day i has target vol over days i+1..i+h, which is
    only known after day i+h. So the model refit on day t uses samples
    i <= t - h - 1. Nothing from the forecast period leaks in.
    """
    var = daily_variance(bars)
    X = har_features(var, implied)
    y = forward_vol(var, horizon)
    valid = X.notna().all(axis=1)
    out = pd.DataFrame(index=bars.index, data={"forecast": np.nan, "actual": y})
    model = None
    for t in range(min_train, len(bars)):
        if model is None or (t - min_train) % refit_every == 0:
            train = valid & y.notna()
            train.iloc[max(0, t - horizon):] = False  # targets not yet realized at day t
            if train.sum() >= 250:
                model = HarModel.fit(X[train], y[train])
        if model is not None and valid.iloc[t]:
            out.iloc[t, 0] = float(model.predict(X.iloc[[t]])[0])
    out["naive_hist"] = np.sqrt(TRADING_DAYS * var.rolling(22).mean())
    if implied is not None:
        out["naive_iv"] = implied.reindex(bars.index).ffill()
    return out


def latest_forecast(bars: pd.DataFrame, implied: pd.Series | None, horizon: int = HORIZON) -> float:
    """Forecast for the next ``horizon`` days using every realized target to date."""
    var = daily_variance(bars)
    X = har_features(var, implied)
    y = forward_vol(var, horizon)
    train = X.notna().all(axis=1) & y.notna()
    model = HarModel.fit(X[train], y[train])
    return float(model.predict(X.iloc[[-1]])[0])


def qlike(forecast: np.ndarray, actual: np.ndarray) -> float:
    """Patton (2011) QLIKE on variances: robust to noisy volatility proxies."""
    f, a = forecast**2, actual**2
    return float(np.mean(a / f - np.log(a / f) - 1.0))


def evaluate(wf: pd.DataFrame) -> dict:
    """Score the model against the naive forecasts on the same out-of-sample days."""
    cols = ["forecast", "actual", "naive_hist"] + (["naive_iv"] if "naive_iv" in wf else [])
    d = wf[cols].dropna()
    if len(d) < 50:
        return {"days": int(len(d))}

    def score(col: str) -> dict:
        err = (d[col] - d["actual"]).abs() * 100
        logf, loga = np.log(d[col]), np.log(d["actual"])
        r2 = 1 - ((loga - logf) ** 2).sum() / ((loga - loga.mean()) ** 2).sum()
        return {"mae_vol_pts": round(float(err.mean()), 2), "qlike": round(qlike(d[col].to_numpy(), d["actual"].to_numpy()), 4),
                "r2_log": round(float(r2), 3)}

    out = {"days": int(len(d)), "model": score("forecast"), "naive_last_month": score("naive_hist")}
    if "naive_iv" in d:
        out["naive_implied"] = score("naive_iv")
    return out
