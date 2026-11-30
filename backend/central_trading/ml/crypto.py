"""Crypto prediction model: a cross-sectional coin ranker plus a BTC trend regime.

Two questions, answered separately because the research answers them
separately:

1. **Which coins?** (cross-section). Liu, Tsyvinski & Wu (2022, "Common
   Risk Factors in Cryptocurrency", *Journal of Finance*) find that three
   factors price the cross-section of coin returns: the crypto market,
   **size**, and **momentum** (past 1-4 week winners keep winning for 1-4
   weeks). Liu & Tsyvinski (2021, "Risks and Returns of Cryptocurrency",
   *Review of Financial Studies*) add **investor attention** (search and
   trading-volume spikes predict returns) and strong short-horizon
   **time-series momentum**. We feed those characteristics to the same
   model zoo the stock ranker uses (Gu, Kelly & Xiu 2020 style: rank-
   normalised characteristics -> ensemble of trees, linear and neural
   models) and predict each coin's *rank* over the next 7 days.

2. **Whether to hold coins at all?** (time series). Moskowitz, Ooi &
   Pedersen (2012, "Time Series Momentum", *JFE*) and Hurst, Ooi & Pedersen
   (2017, "A Century of Evidence on Trend-Following Investing") show that an
   asset's own past 1-12 month return predicts its next month, and that
   simply stepping aside when the trend is down cuts the worst drawdowns.
   Crypto is dominated by one common factor (BTC; LTW 2022 find the crypto
   market factor explains most coin variation), so a single BTC trend
   filter decides how much the auto-trader holds: *risk on* when BTC's
   28-day return is positive **and** BTC is above its 50-day average. The
   rule has no fitted parameters (both lookbacks come from the literature),
   so its whole history is effectively out-of-sample; we still report its
   measured record so nobody has to take it on faith.

Why 7-day horizon: LTW (2022) momentum is strongest at 1-4 weeks, and
crypto trades every day (365 periods a year), so a week is a natural
rebalance interval that keeps turnover costs modest.

Honesty rules (shared with the stock model):

* Every feature at date *t* uses closes up to and including *t* only.
  ``test_ml_crypto`` appends future bars and checks past features don't move.
* The target is the forward 7-day return; walk-forward training at a
  retrain date *R* only uses rows whose 7-day label was fully realised by
  *R* (``date + horizon <= R``), so no label overlaps the future.
* The output always carries the out-of-sample track record. If the ML
  ensemble shows no statistically reliable skill (``has_skill``), the
  picks fall back to the documented factor rule (vol-scaled 28-day
  momentum) and say so.

Data shape: ``panel`` maps a pair (``"BTC/USD"``) to daily OHLCV bars
indexed by tz-aware UTC timestamps, the same shape ``bars_to_frame`` and
``UniverseService.daily_panel`` return.
"""

from __future__ import annotations

import logging
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .evaluation import decile_spread, has_skill, ic_summary, non_overlapping, rank_ic_by_date
from .zoo import available_models, combine, fit_model

log = logging.getLogger(__name__)

HORIZON = 7  # days; LTW (2022) momentum horizon is 1-4 weeks
PERIODS_PER_YEAR = 365  # crypto never closes
ANNUALISE = float(np.sqrt(PERIODS_PER_YEAR))

# Cross-sectional characteristics: rank-normalised per date (GKX 2020), so
# a model sees "this coin is in the top 10% for 28-day momentum today",
# which is comparable across calm and wild markets.
CROSS_SECTIONAL_COLUMNS = [
    "r_1",              # yesterday's return: 1-day reversal (microstructure)
    "r_7",              # 1-week momentum (LTW 2022)
    "r_14",             # 2-week momentum (LTW 2022)
    "r_28",             # 4-week momentum (LTW 2022; MOP 2012 time-series)
    "vol_14",           # annualised realised vol, 2 weeks
    "vol_30",           # annualised realised vol, 1 month
    "volume_z_7",       # attention: 7-day dollar volume vs its 60-day norm (Liu & Tsyvinski 2021)
    "dist_high_30",     # distance from the 30-day high (anchoring; George & Hwang 2004 analogue)
    "btc_beta_60",      # exposure to the crypto market factor (LTW 2022 CMKT)
    "log_dollar_vol_30",  # size/liquidity proxy (LTW 2022 size; market caps aren't in our data)
]
# Market (BTC) state: identical for every coin on a date, so kept raw. They
# can't rank coins by themselves, but trees can learn interactions such as
# "momentum works better when BTC is trending up".
MARKET_COLUMNS = ["btc_r_7", "btc_r_28"]
FEATURE_COLUMNS = CROSS_SECTIONAL_COLUMNS + MARKET_COLUMNS

FEATURE_LABELS: dict[str, str] = {
    "r_1": "Yesterday's move",
    "r_7": "1-week momentum",
    "r_14": "2-week momentum",
    "r_28": "4-week momentum",
    "vol_14": "2-week volatility",
    "vol_30": "1-month volatility",
    "volume_z_7": "Trading-volume spike (attention)",
    "dist_high_30": "Distance from 30-day high",
    "btc_beta_60": "Sensitivity to Bitcoin",
    "log_dollar_vol_30": "Size / liquidity",
    "btc_r_7": "Bitcoin 1-week return",
    "btc_r_28": "Bitcoin 4-week return",
}

# A coin needs at least this much to be ranked at all; the other
# characteristics are filled with the cross-sectional median (0 after rank
# normalisation) when missing, the GKX (2020) convention, so a coin listed
# 40 days ago isn't dropped just because its 60-day beta isn't ready.
REQUIRED_COLUMNS = ["r_28", "vol_30"]

# Regime rule constants (Moskowitz, Ooi & Pedersen 2012; Faber 2007 moving-
# average filter). Lookbacks are literature values, not fitted.
REGIME_RETURN_DAYS = 28
REGIME_MA_DAYS = 50
REGIME_RULE_TEXT = ("Risk on when Bitcoin's 28-day return is positive and Bitcoin is above its 50-day average; "
                    "half exposure when only one holds; no new coins when neither holds.")

BTC_ALIASES = ("BTC/USD", "BTC/USDT", "BTC/USDC", "BTCUSD", "BTC-USD")

# Friendly names for common pairs; anything else shows its ticker. The
# universe service can pass real names from the broker's asset list.
KNOWN_NAMES: dict[str, str] = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "DOGE": "Dogecoin", "LTC": "Litecoin",
    "AVAX": "Avalanche", "LINK": "Chainlink", "UNI": "Uniswap", "AAVE": "Aave", "BCH": "Bitcoin Cash",
    "DOT": "Polkadot", "XRP": "XRP", "SHIB": "Shiba Inu", "ADA": "Cardano", "MATIC": "Polygon",
    "XTZ": "Tezos", "SUSHI": "SushiSwap", "MKR": "Maker", "CRV": "Curve", "GRT": "The Graph",
    "BAT": "Basic Attention Token", "YFI": "yearn.finance", "PEPE": "Pepe", "TRUMP": "Official Trump",
}


# --------------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------------

def _wide(panel: Mapping[str, pd.DataFrame], column: str) -> pd.DataFrame:
    """dates x pairs for one OHLCV column on a complete daily calendar.

    Bars are floored to the UTC day (Alpaca crypto daily bars open at
    00:00 or 05:00 UTC depending on the endpoint; flooring makes pairs line
    up). Crypto trades every day, so reindexing to a full calendar makes
    "``shift(7)``" mean exactly seven days. Gaps stay NaN (never filled
    forward: a stale price would fake a zero return).
    """
    cols: dict[str, pd.Series] = {}
    for symbol, bars in panel.items():
        if bars is None or len(bars) == 0 or column not in bars:
            continue
        s = pd.Series(bars[column].to_numpy(dtype=float), index=pd.DatetimeIndex(bars.index))
        idx = s.index.tz_localize("UTC") if s.index.tz is None else s.index.tz_convert("UTC")
        s.index = idx.floor("D")
        cols[symbol] = s[~s.index.duplicated(keep="last")].sort_index()
    if not cols:
        return pd.DataFrame()
    wide = pd.DataFrame(cols)
    calendar = pd.date_range(wide.index.min(), wide.index.max(), freq="D", tz="UTC", name="date")
    return wide.reindex(calendar)


def _closes(panel: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    close = _wide(panel, "close")
    return close.where(close > 0)


def find_btc(symbols: Iterable[str]) -> str | None:
    """The panel's Bitcoin pair, if it has one."""
    symbols = list(symbols)
    for alias in BTC_ALIASES:
        if alias in symbols:
            return alias
    return None


def market_close(panel: Mapping[str, pd.DataFrame], btc: pd.Series | None = None) -> tuple[pd.Series, str]:
    """The crypto market series and what it is.

    BTC is the market factor: in LTW (2022) the value-weighted crypto market
    is dominated by Bitcoin. If the caller passes ``btc`` closes we use them;
    otherwise we look for a BTC pair in the panel. A panel without BTC falls
    back to an equal-weighted index of its own coins (a weaker proxy, and
    reported as such).
    """
    close = _closes(panel)
    if btc is not None:
        s = btc.copy()
        idx = pd.DatetimeIndex(s.index)
        s.index = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).floor("D")
        s = s[~s.index.duplicated(keep="last")].sort_index().astype(float)
        if not close.empty:
            s = s.reindex(close.index)
        return s, "BTC (supplied)"
    if close.empty:
        raise ValueError("empty crypto panel")
    pair = find_btc(close.columns)
    if pair is not None:
        return close[pair], pair
    # Equal-weighted index: average daily log return of available coins.
    daily = np.log(close).diff().mean(axis=1, skipna=True).fillna(0.0)
    return pd.Series(np.exp(daily.cumsum()), index=close.index), "equal_weight"


# --------------------------------------------------------------------------------------------
# Features and target
# --------------------------------------------------------------------------------------------

def _rolling_beta(r: pd.DataFrame, m: pd.Series, window: int = 60, min_periods: int = 40) -> pd.DataFrame:
    """Rolling OLS beta of each coin's daily log return on the market's.

    Market returns are masked wherever the coin has no return, so both
    moments come from exactly the same days (a plain ``rolling.cov``
    against an unmasked series would mix windows for newly-listed coins).
    """
    mw = pd.DataFrame({c: m for c in r.columns}, index=r.index).where(r.notna())
    roll = lambda x: x.rolling(window, min_periods=min_periods).mean()  # noqa: E731
    cov = roll(r * mw) - roll(r) * roll(mw)
    var = roll(mw * mw) - roll(mw) ** 2
    return cov / var.where(var > 1e-12)


def raw_crypto_features(panel: Mapping[str, pd.DataFrame], btc: pd.Series | None = None) -> pd.DataFrame:
    """Un-normalised features, MultiIndex (date, symbol), all strictly causal.

    Every rolling window ends at row *t*; nothing uses ``shift(-k)``.
    Rows lacking ``REQUIRED_COLUMNS`` (too little history, or no bar that
    day) are dropped.
    """
    close = _closes(panel)
    if close.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]))
    volume = _wide(panel, "volume").reindex(index=close.index, columns=close.columns)
    mkt, _ = market_close(panel, btc)
    mkt = mkt.reindex(close.index)

    logc = np.log(close)
    r = logc.diff()
    mr = np.log(mkt).diff()
    dollar_vol = np.log((close * volume.clip(lower=0)).where(lambda x: x > 0))

    f: dict[str, pd.DataFrame] = {}
    f["r_1"] = r
    for n in (7, 14, 28):
        f[f"r_{n}"] = logc.diff(n)
    f["vol_14"] = r.rolling(14, min_periods=10).std() * ANNUALISE
    f["vol_30"] = r.rolling(30, min_periods=20).std() * ANNUALISE
    # Attention (Liu & Tsyvinski 2021 use Google searches; trading-volume
    # spikes are the standard market-data proxy): how unusual this week's
    # dollar volume is relative to the last two months.
    lv_mean60, lv_sd60 = dollar_vol.rolling(60, min_periods=30).mean(), dollar_vol.rolling(60, min_periods=30).std()
    f["volume_z_7"] = (dollar_vol.rolling(7, min_periods=5).mean() - lv_mean60) / lv_sd60.where(lv_sd60 > 1e-9)
    f["dist_high_30"] = close / close.rolling(30, min_periods=20).max() - 1.0
    f["btc_beta_60"] = _rolling_beta(r, mr)
    f["log_dollar_vol_30"] = dollar_vol.rolling(30, min_periods=20).mean()
    m7, m28 = np.log(mkt).diff(7), np.log(mkt).diff(28)
    f["btc_r_7"] = pd.DataFrame({c: m7 for c in close.columns}, index=close.index)
    f["btc_r_28"] = pd.DataFrame({c: m28 for c in close.columns}, index=close.index)

    # pandas >= 3 ``stack`` keeps NaNs, so every frame stacks to the same index.
    long = pd.concat({k: v.stack() for k, v in f.items()}, axis=1)
    long.index.names = ["date", "symbol"]
    long = long.replace([np.inf, -np.inf], np.nan)
    long = long.dropna(subset=REQUIRED_COLUMNS)
    return long[FEATURE_COLUMNS].sort_index()


def rank_normalise(raw: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Per-date cross-sectional rank mapped to [-0.5, 0.5] (GKX 2020).

    Ranks are robust to crypto's huge outliers (a coin up 300% in a week
    would dominate any z-score). Missing values become 0, the cross-
    sectional median. Market columns are left raw.
    """
    columns = CROSS_SECTIONAL_COLUMNS if columns is None else columns
    out = raw.copy()
    g = raw[columns].groupby(level="date")
    ranks = g.rank(method="average")
    counts = g.transform("count")
    norm = (ranks - 1.0) / (counts - 1.0).where(counts > 1) - 0.5
    out[columns] = norm.where(counts > 1, 0.0).fillna(0.0)
    return out


def build_crypto_features(panel: Mapping[str, pd.DataFrame], btc: pd.Series | None = None) -> pd.DataFrame:
    """Model inputs: rank-normalised characteristics + raw BTC state, MultiIndex (date, symbol)."""
    raw = raw_crypto_features(panel, btc)
    if raw.empty:
        return raw
    out = rank_normalise(raw)
    out[MARKET_COLUMNS] = out[MARKET_COLUMNS].fillna(0.0)
    return out


def forward_returns(panel: Mapping[str, pd.DataFrame], horizon: int = HORIZON) -> pd.Series:
    """Simple return from close *t* to close *t + horizon* days: the target.

    NaN when the later close doesn't exist yet (the last ``horizon`` days) or
    the coin has a gap there.
    """
    close = _closes(panel)
    if close.empty:
        return pd.Series(dtype=float, name="fwd")
    fwd = close.shift(-horizon) / close - 1.0
    s = fwd.stack()
    s.index.names = ["date", "symbol"]
    return s.rename("fwd")


def _cross_sectional_target(fwd: pd.Series) -> pd.Series:
    """Forward return -> per-date percentile - 0.5 (GKX-style rank target).

    Ranking the target removes the common crypto-market move (which the
    regime filter handles) and stops a single 10x coin from dominating the
    loss.
    """
    return fwd.groupby(level="date").rank(pct=True) - 0.5


def factor_scores(raw_features: pd.DataFrame) -> pd.Series:
    """Documented fallback: vol-scaled 28-day momentum.

    ``r_28 / vol_30`` is a 4-week return measured in units of the coin's own
    volatility: the Moskowitz, Ooi & Pedersen (2012) ex-ante volatility
    scaling applied to the LTW (2022) momentum factor. Scaling stops the
    wildest small coins from always topping the list just because they move
    most. Needs **raw** (un-normalised) features from
    ``raw_crypto_features``; higher = better.
    """
    vol = raw_features["vol_30"].where(raw_features["vol_30"] > 1e-6)
    return (raw_features["r_28"] / vol).rename("factor")


# --------------------------------------------------------------------------------------------
# Walk-forward evaluation
# --------------------------------------------------------------------------------------------

def _date_weights(dates: pd.Series) -> np.ndarray:
    """Equal total weight per date: each day's cross-section counts once,
    however many coins traded that day (the universe grows over time)."""
    n = dates.map(dates.value_counts())
    w = 1.0 / n.to_numpy(dtype=float)
    return w / w.mean()


def _fit_predict(models: list[str], train: pd.DataFrame, predict_X: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Fit every model on ``train`` and predict ``predict_X``; a model that fails is skipped (NaN)."""
    X, y = train[FEATURE_COLUMNS], train["target"].to_numpy(dtype=float)
    w = _date_weights(train["date"])
    out = pd.DataFrame(index=predict_X.index)
    for name in models:
        try:
            model = fit_model(name, X, y, sample_weight=w, seed=seed)
            out[name] = np.asarray(model.predict(predict_X[FEATURE_COLUMNS]), dtype=float)
        except Exception as exc:  # one library misbehaving must not sink the run
            log.warning("crypto model %s failed: %s", name, exc)
            out[name] = np.nan
    return out


def _ensemble_by_date(preds: pd.DataFrame, dates: pd.Series, models: list[str]) -> pd.Series:
    """``zoo.combine`` applied separately to each date's cross-section."""
    parts = [combine(preds.loc[idx, models]) for _, idx in preds.groupby(dates.to_numpy()).groups.items()]
    return pd.concat(parts).reindex(preds.index) if parts else pd.Series(dtype=float)


def _score_record(pred: pd.DataFrame, col: str, horizon: int, spread_q: float) -> dict:
    """IC summary + top/bottom spread for one score column, on out-of-sample rows."""
    df = pred[["date", "symbol", col, "fwd"]].rename(columns={col: "score"}).dropna(subset=["score"])
    if df.empty or df["fwd"].notna().sum() == 0:
        ic = pd.Series(dtype=float)
    else:
        ic = rank_ic_by_date(df)
    summary = ic_summary(ic, horizon)
    spread = decile_spread(df, horizon, q=spread_q, periods_per_year=PERIODS_PER_YEAR) if not df.empty else {"periods": 0}
    spread_periods = spread.pop("periods", 0)
    record = {**summary, **spread, "spread_periods": spread_periods, "horizon_days": horizon,
              "periods_per_year": PERIODS_PER_YEAR, "spread_quantile": spread_q}
    return {k: _plain(v) for k, v in record.items()}


def _plain(v):
    """numpy scalar -> Python scalar, so results store cleanly as JSON."""
    return v.item() if isinstance(v, np.generic) else v


def walk_forward_crypto(panel: Mapping[str, pd.DataFrame], horizon: int = HORIZON, train_days: int | None = 730,
                        min_train_days: int = 365, retrain_every: int = 28, sample_every: int = 2,
                        models: list[str] | None = None, btc: pd.Series | None = None, seed: int = 7,
                        spread_q: float = 0.2) -> dict:
    """Out-of-sample predictions for every date after the first year, and their track record.

    Schedule: retrain every ``retrain_every`` days at date *R*; the model
    trains on rows with ``date + horizon <= R`` (label fully realised, the
    purge) within the last ``train_days`` (rolling; ``None`` = expanding),
    and predicts every date in ``[R, R + retrain_every)``. Training rows are
    taken every ``sample_every`` days: neighbouring days' 7-day labels overlap
    by 6/7, so dense sampling adds little information but a lot of time.

    ``spread_q`` defaults to 0.2 (quintiles) instead of deciles: with ~30
    coins a decile is three coins, too few for a stable average.

    Returns ``{"predictions": DataFrame[date, symbol, score, <models>, factor, fwd],
    "track_record", "models": [{name, mean_ic, t_stat, hit_rate, periods}], "skill",
    "factor": {"track_record", "skill"}, "schedule", ...}``.
    """
    models = list(models) if models is not None else available_models()
    raw = raw_crypto_features(panel, btc)
    feats = build_crypto_features(panel, btc)
    try:
        _, proxy = market_close(panel, btc)
    except ValueError:
        proxy = "none"
    base_cols = ["date", "symbol", "score", *models, "factor", "fwd"]
    result = {
        "predictions": pd.DataFrame(columns=base_cols),
        "horizon": horizon, "periods_per_year": PERIODS_PER_YEAR, "market_proxy": proxy,
        "feature_columns": FEATURE_COLUMNS, "schedule": [],
    }
    if feats.empty:
        return _finish(result, models, horizon, spread_q)

    df = feats.join(forward_returns(panel, horizon), how="left")
    df["target"] = _cross_sectional_target(df["fwd"])
    df["factor"] = factor_scores(raw).reindex(df.index)
    df = df.reset_index()
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    h = pd.Timedelta(days=horizon)

    # Training rows are sampled on a fixed grid of dates so every retrain
    # sees the same days (reproducible) and the purge is easy to audit.
    sampled = set(dates[:: max(1, sample_every)])
    labelled = df[df["fwd"].notna() & df["date"].isin(sampled)]

    first = dates[0] + pd.Timedelta(days=min_train_days) + h
    retrains = pd.date_range(first, dates[-1], freq=f"{max(1, retrain_every)}D", tz="UTC") if first <= dates[-1] else []
    blocks: list[pd.DataFrame] = []
    for R in retrains:
        lo = R - h - pd.Timedelta(days=train_days) if train_days else pd.Timestamp.min.tz_localize("UTC")
        train = labelled[(labelled["date"] + h <= R) & (labelled["date"] > lo)]
        block = df[(df["date"] >= R) & (df["date"] < R + pd.Timedelta(days=max(1, retrain_every)))]
        if block.empty or train["date"].nunique() < 30 or len(train) < 200:
            continue
        preds = _fit_predict(models, train, block, seed)
        out = block[["date", "symbol", "factor", "fwd"]].copy()
        for name in models:
            out[name] = preds[name]
        out["score"] = _ensemble_by_date(preds, block["date"], models)
        blocks.append(out)
        result["schedule"].append({
            "retrain_date": R.isoformat(), "train_start": train["date"].min().isoformat(),
            "train_end": train["date"].max().isoformat(), "train_rows": int(len(train)),
            "predict_until": block["date"].max().isoformat(),
        })
    if blocks:
        result["predictions"] = pd.concat(blocks, ignore_index=True)[base_cols]
    return _finish(result, models, horizon, spread_q)


def _finish(result: dict, models: list[str], horizon: int, spread_q: float) -> dict:
    pred = result["predictions"]
    result["track_record"] = _score_record(pred, "score", horizon, spread_q)
    result["models"] = []
    for name in models:
        rec = _score_record(pred, name, horizon, spread_q) if name in pred else ic_summary(pd.Series(dtype=float), horizon)
        result["models"].append({"name": name, **{k: rec.get(k) for k in ("mean_ic", "t_stat", "hit_rate", "periods")}})
    result["skill"] = bool(has_skill(result["track_record"]))
    factor = _score_record(pred, "factor", horizon, spread_q)
    result["factor"] = {"track_record": factor, "skill": bool(has_skill(factor))}
    return result


# --------------------------------------------------------------------------------------------
# Regime overlay (time-series momentum on BTC)
# --------------------------------------------------------------------------------------------

def regime_series(close: pd.Series) -> pd.DataFrame:
    """Causal daily regime from market closes: btc_28d, btc_vs_ma50, risk_on, exposure.

    ``exposure`` is graded so the auto-trader holds fewer coins rather than
    flipping all-in/all-out on a borderline day: 1.0 when both trend tests
    pass (risk on), 0.5 when exactly one does, 0.0 when neither.
    """
    close = close.astype(float)
    r28 = close / close.shift(REGIME_RETURN_DAYS) - 1.0
    ma = close.rolling(REGIME_MA_DAYS, min_periods=REGIME_MA_DAYS).mean()
    vs_ma = close / ma - 1.0
    up, above = (r28 > 0), (vs_ma > 0)
    ready = r28.notna() & vs_ma.notna()
    exposure = (up.astype(float) + above.astype(float)) / 2.0
    return pd.DataFrame({
        "btc_28d": r28, "btc_vs_ma50": vs_ma,
        "risk_on": (up & above).where(ready, False).astype(bool),
        "exposure": exposure.where(ready, np.nan),
    })


def _max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1.0).min()) if len(equity) else 0.0


def regime_track_record(close: pd.Series, cost_bps: float = 15.0) -> dict:
    """What the filter would have done: hold BTC scaled by ``exposure`` vs buy-and-hold.

    The decision at close *t* earns the return from *t* to *t+1* (no
    look-ahead), and each change in exposure pays ``cost_bps``. Also reports
    BTC's average next-7-day return in risk-on vs risk-off states, which is
    the direct test of whether the signal separates good weeks from bad.
    """
    reg = regime_series(close).dropna(subset=["exposure"])
    if len(reg) < 60:
        return {"days": int(len(reg))}
    c = close.reindex(reg.index).astype(float)
    daily = c.pct_change().shift(-1).fillna(0.0)  # return earned by holding from t to t+1
    expo = reg["exposure"]
    costs = expo.diff().abs().fillna(expo.iloc[0]) * cost_bps / 1e4
    filt = (1 + expo * daily - costs).cumprod()
    hold = (1 + daily).cumprod()
    years = len(reg) / PERIODS_PER_YEAR
    fwd7 = c.shift(-HORIZON) / c - 1.0

    def stats(eq: pd.Series, rets: pd.Series) -> dict:
        vol = float(rets.std(ddof=1) * ANNUALISE)
        return {"cagr": round(float(eq.iloc[-1] ** (1 / years) - 1), 4), "vol": round(vol, 4),
                "sharpe": round(float(rets.mean() * PERIODS_PER_YEAR / vol), 2) if vol > 0 else None,
                "max_drawdown": round(_max_drawdown(eq), 4)}

    on, off = reg["risk_on"], reg["exposure"] == 0
    return {
        "days": int(len(reg)),
        "risk_on_share": round(float(on.mean()), 3),
        "filtered": stats(filt, expo * daily - costs),
        "buy_hold": stats(hold, daily),
        "fwd7_mean_risk_on": round(float(fwd7[on].mean()), 4) if fwd7[on].notna().any() else None,
        "fwd7_mean_risk_off": round(float(fwd7[off].mean()), 4) if fwd7[off].notna().any() else None,
        "rule": REGIME_RULE_TEXT,
    }


def regime(panel: Mapping[str, pd.DataFrame], btc: pd.Series | None = None, as_of: pd.Timestamp | None = None) -> dict:
    """Today's (or ``as_of``'s) regime: ``{"risk_on", "btc_28d", "btc_vs_ma50", "exposure", ...}``."""
    close, proxy = market_close(panel, btc)
    close = close.dropna()
    if as_of is not None:
        ts = pd.Timestamp(as_of)
        ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
        close = close[close.index <= ts]
    reg = regime_series(close).dropna(subset=["exposure"])
    if reg.empty:
        # Not enough history to judge the trend: be cautious, don't buy.
        return {"risk_on": False, "btc_28d": None, "btc_vs_ma50": None, "exposure": 0.0, "as_of": None,
                "market": proxy, "rule": REGIME_RULE_TEXT, "reason": "not enough Bitcoin history"}
    last = reg.iloc[-1]
    return {
        "risk_on": bool(last["risk_on"]),
        "btc_28d": round(float(last["btc_28d"]), 4),
        "btc_vs_ma50": round(float(last["btc_vs_ma50"]), 4),
        "exposure": float(last["exposure"]),
        "as_of": reg.index[-1].isoformat(),
        "market": proxy,
        "rule": REGIME_RULE_TEXT,
    }


# --------------------------------------------------------------------------------------------
# Latest picks (ModelRun "picks" format)
# --------------------------------------------------------------------------------------------

def _zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return ((s - s.mean()) / sd).fillna(0.0) if sd and np.isfinite(sd) and sd > 0 else s * 0.0


def bucket_edges(pred: pd.DataFrame, col: str, horizon: int = HORIZON, buckets: int = 5,
                 min_periods: int = 24) -> list[float] | None:
    """Measured annualised excess return (vs that day's average coin) for each score bucket.

    Computed on non-overlapping out-of-sample dates, bucket 0 = lowest
    scores. This is what lets a pick say "coins ranked like this beat the
    average coin by X%/yr out of sample", instead of a made-up number.
    """
    df = pred[["date", col, "fwd"]].dropna()
    df = df[df["date"].isin(non_overlapping(pd.Index(df["date"].unique()), horizon))]
    if df["date"].nunique() < min_periods:
        return None
    pct = df.groupby("date")[col].rank(pct=True)
    b = np.minimum((pct * buckets).apply(np.ceil).astype(int) - 1, buckets - 1).clip(lower=0)
    excess = df["fwd"] - df.groupby("date")["fwd"].transform("mean")
    means = excess.groupby(b).mean().reindex(range(buckets))
    scale = PERIODS_PER_YEAR / horizon
    return [None if pd.isna(v) else round(float(v * scale), 4) for v in means]


def _drivers(X: pd.DataFrame, score: pd.Series, top: int = 3) -> dict[str, list[dict]]:
    """Top features behind each coin's score.

    Association = Spearman correlation between each characteristic and the
    final score across today's coins (for the factor rule it recovers
    momentum/volatility; for the ensemble it summarises what the models
    leaned on today). A coin's driver strength is its rank-normalised value
    times that association; "+" means the feature pushed it up the ranking.
    """
    cols = CROSS_SECTIONAL_COLUMNS
    assoc = X[cols].rank().corrwith(score.rank()).fillna(0.0)
    contrib = X[cols] * assoc
    out: dict[str, list[dict]] = {}
    for sym in X.index:
        row = contrib.loc[sym]
        best = row.abs().sort_values(ascending=False).index[:top]
        out[sym] = [{"factor": f, "label": FEATURE_LABELS[f], "value": round(float(X.at[sym, f]), 3),
                     "effect": "+" if row[f] >= 0 else "-"} for f in best]
    return out


def _display_name(symbol: str, names: Mapping[str, str] | None) -> str:
    if names and names.get(symbol):
        return names[symbol]
    return KNOWN_NAMES.get(symbol.split("/")[0], symbol)


def latest_crypto(panel: Mapping[str, pd.DataFrame], models: list[str] | None = None, *, wf: dict | None = None,
                  horizon: int = HORIZON, train_days: int | None = 730, sample_every: int = 2,
                  btc: pd.Series | None = None, names: Mapping[str, str] | None = None, seed: int = 7,
                  spread_q: float = 0.2) -> dict:
    """Rank every coin on the latest date, in the ModelRun "picks" format, plus "regime".

    ``wf`` is a ``walk_forward_crypto`` result for the same panel (pass it to
    avoid recomputing; otherwise it's run here). Its out-of-sample record
    decides the method: the ML ensemble only if ``has_skill``, else the
    vol-scaled momentum rule. Both records are returned so the UI can show
    which approach is better and why the active one was chosen.
    """
    models = list(models) if models is not None else available_models()
    if wf is None:
        wf = walk_forward_crypto(panel, horizon=horizon, train_days=train_days, sample_every=sample_every,
                                 models=models, btc=btc, seed=seed, spread_q=spread_q)
    raw = raw_crypto_features(panel, btc)
    feats = build_crypto_features(panel, btc)
    try:
        reg = regime(panel, btc)
        reg["track_record"] = regime_track_record(market_close(panel, btc)[0].dropna())
    except ValueError:  # empty panel
        reg = {"risk_on": False, "btc_28d": None, "btc_vs_ma50": None, "exposure": 0.0, "as_of": None,
               "rule": REGIME_RULE_TEXT, "reason": "no data", "track_record": {}}
    base = {
        "horizon_days": horizon, "periods_per_year": PERIODS_PER_YEAR, "regime": reg,
        "models": wf["models"], "ml_track_record": wf["track_record"], "ml_skill": wf["skill"],
        "factor_track_record": wf["factor"]["track_record"], "factor_skill": wf["factor"]["skill"],
        "factor_rule": "Vol-scaled 4-week momentum: 28-day return divided by 30-day volatility.",
        "market_proxy": wf.get("market_proxy"),
    }
    if feats.empty:
        return {"as_of": None, "model_used": "factor_rules", "skill": False, "universe_size": 0,
                "track_record": wf["factor"]["track_record"], "picks": [], **base}

    last = feats.index.get_level_values("date").max()
    X = feats.xs(last, level="date")
    use_ml = bool(wf["skill"])
    if use_ml:
        df = feats.join(forward_returns(panel, horizon), how="left")
        df["target"] = _cross_sectional_target(df["fwd"])
        df = df.reset_index()
        h = pd.Timedelta(days=horizon)
        grid = set(pd.DatetimeIndex(sorted(df["date"].unique()))[:: max(1, sample_every)])
        lo = last - h - pd.Timedelta(days=train_days) if train_days else pd.Timestamp.min.tz_localize("UTC")
        train = df[df["fwd"].notna() & df["date"].isin(grid) & (df["date"] + h <= last) & (df["date"] > lo)]
        preds = _fit_predict(models, train, X, seed)
        raw_score = combine(preds[models])
        track, score_col = wf["track_record"], "score"
    else:
        raw_score = factor_scores(raw.xs(last, level="date")).reindex(X.index)
        raw_score = raw_score.fillna(raw_score.median() if raw_score.notna().any() else 0.0)
        track, score_col = wf["factor"]["track_record"], "factor"

    score = _zscore(raw_score.astype(float))
    order = score.sort_values(ascending=False, kind="stable")
    n = len(order)
    edges = bucket_edges(wf["predictions"], score_col, horizon) if has_skill(track) and len(wf["predictions"]) else None
    drivers = _drivers(X, score)
    picks = []
    for i, (sym, val) in enumerate(order.items(), start=1):
        pct = 100.0 if n == 1 else 100.0 * (n - i) / (n - 1)
        edge = None
        if edges is not None:
            b = min(int(np.ceil(max((n - i + 1) / n, 1e-9) * len(edges))) - 1, len(edges) - 1)
            edge = edges[max(b, 0)]
        picks.append({"symbol": sym, "name": _display_name(sym, names), "score": round(float(val), 4), "rank": i,
                      "percentile": round(pct, 1), "expected_edge_annual": edge, "drivers": drivers[sym]})
    return {
        "as_of": last.isoformat(), "model_used": "ml_ensemble" if use_ml else "factor_rules",
        "skill": use_ml, "universe_size": n, "track_record": track, "picks": picks, **base,
    }
