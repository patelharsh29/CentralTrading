"""Cross-sectional stock features: published return predictors, causally computed.

Each feature is one of the stock characteristics with the longest record in
the empirical asset-pricing literature. Gu, Kelly & Xiu (2020, "Empirical
Asset Pricing via Machine Learning", *RFS*) found that the most important
predictors for ML models of the cross-section are price-based: momentum,
short-term reversal, volatility, liquidity and size. Those only need daily
bars, which is all this app has for 500 stocks, so that is what we build:

    feature            definition (daily bars)                     source, expected sign
    mom_12_1           log return t-252 .. t-21 (skip last month)  Jegadeesh & Titman (1993) +
    mom_6_1            log return t-126 .. t-21                    Jegadeesh & Titman (1993) +
    rev_1m             log return t-21 .. t                        Jegadeesh (1990) - (reversal)
    rev_1w             log return t-5 .. t                         Jegadeesh (1990), Lehmann (1990) -
    high_52w           close / 252-day max close                   George & Hwang (2004) +
    vol_60             annualised stdev of 60 daily returns        Ang, Hodrick, Xing & Zhang (2006) -
    idio_vol_60        annualised residual vol vs the market       Ang, Hodrick, Xing & Zhang (2006) -
    beta_252           OLS market beta, 252 days                   Frazzini & Pedersen (2014) -
    max_ret_21         largest daily return in the last month      Bali, Cakici & Whitelaw (2011) -
    amihud_21          mean |return| / dollar volume, 21 days      Amihud (2002) + (illiquidity premium)
    log_dollar_vol_21  log mean dollar volume, 21 days             size/liquidity proxy (Fama & French 1992) -
    dist_ma200         close / 200-day average - 1                 Faber (2007); Moskowitz, Ooi & Pedersen (2012) +
    volume_trend       log(5-day / 60-day mean volume)             Gervais, Kaniel & Mingelgrin (2001) ?

The "expected sign" is what the literature found; the ML models are free to
learn otherwise (and in large caps several of these anomalies have weakened
since publication: McLean & Pontiff 2016). The signs are used only for the
documented factor fallback and to explain picks in plain words.

Normalisation (GKX section 2): on each date every feature is converted to
its cross-sectional rank and mapped linearly to [-0.5, 0.5]; missing values
are set to 0, the cross-sectional median. Why ranks: raw characteristics
have fat tails and drift over time (volatility in 2020 vs 2017), and the
question the model answers is "which stocks will beat the others", which
only depends on each stock's position in today's cross-section. Ranks make
the models robust to outliers and stationary across regimes.

Causality: every feature at date t uses bars up to and including t only
(rolling windows and backward shifts; no centred windows, no full-sample
statistics). ``tests/test_ml_stocks.py`` checks this by truncating the
panel and comparing. The forward return used as a target is the one place
that looks ahead, by design, and it lives in its own function.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 252

STOCK_FEATURES: list[str] = [
    "mom_12_1", "mom_6_1", "rev_1m", "rev_1w", "high_52w", "vol_60", "idio_vol_60", "beta_252",
    "max_ret_21", "amihud_21", "log_dollar_vol_21", "dist_ma200", "volume_trend",
]

# Sign of the association the published research found (+1: higher value,
# higher future return). 0 = mixed evidence.
EXPECTED_SIGN: dict[str, int] = {
    "mom_12_1": 1, "mom_6_1": 1, "rev_1m": -1, "rev_1w": -1, "high_52w": 1, "vol_60": -1,
    "idio_vol_60": -1, "beta_252": -1, "max_ret_21": -1, "amihud_21": 1, "log_dollar_vol_21": -1,
    "dist_ma200": 1, "volume_trend": 0,
}

# Plain-English names for the UI ("why was this picked").
FEATURE_LABELS: dict[str, str] = {
    "mom_12_1": "12-month momentum",
    "mom_6_1": "6-month momentum",
    "rev_1m": "Last month's move",
    "rev_1w": "Last week's move",
    "high_52w": "Closeness to 52-week high",
    "vol_60": "Volatility",
    "idio_vol_60": "Stock-specific volatility",
    "beta_252": "Market sensitivity (beta)",
    "max_ret_21": "Biggest one-day jump this month",
    "amihud_21": "Illiquidity",
    "log_dollar_vol_21": "Trading volume in dollars",
    "dist_ma200": "Distance above 200-day average",
    "volume_trend": "Recent volume vs normal",
}

# A row is usable when at least this many of the 13 raw features exist. The
# 252-day features need a year of history, but most are available after
# ~150 days; GKX-style median imputation (0 after ranking) covers the rest,
# so recently listed stocks aren't excluded for a whole year.
MIN_FEATURES = 10
# Ranking needs a cross-section; with fewer names a percentile is meaningless.
MIN_CROSS_SECTION = 5
# Gaps of up to a week (halts, missing feed days) are bridged for level-based
# features (momentum, 52-week high, moving average). Daily returns are never
# filled, so a gap can't masquerade as a zero-return day.
FFILL_LIMIT = 5


# --------------------------------------------------------------------------- helpers

def daily_index(index: pd.Index) -> pd.DatetimeIndex:
    """UTC-midnight dates for a bar index (tz-aware or naive).

    Alpaca stamps daily equity bars at 04:00/05:00 UTC (midnight New York)
    while the synthetic provider uses 00:00 UTC; normalising to the UTC date
    lines up stocks and the market series regardless of the source.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return idx.normalize()


def _daily(frame_or_series: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    out = frame_or_series.copy()
    out.index = daily_index(out.index)
    return out[~out.index.duplicated(keep="last")].sort_index()


def to_wide(panel: Mapping[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """dates x symbols frame of one OHLCV field (union calendar, columns sorted)."""
    cols = {sym: _daily(df[field].astype(float)) for sym, df in panel.items()
            if df is not None and len(df) and field in df}
    if not cols:
        return pd.DataFrame()
    wide = pd.concat(cols, axis=1).sort_index()
    return wide[sorted(wide.columns)]


def rank_normalize(wide: pd.DataFrame) -> pd.DataFrame:
    """Per-row (date) rank mapped linearly to [-0.5, 0.5]; NaN stays NaN (GKX 2020).

    Ties get their average rank, so a feature with no dispersion maps to 0.
    """
    ranks = wide.rank(axis=1, method="average")
    n = ranks.notna().sum(axis=1)
    out = (ranks - 1).div((n - 1).where(n > 1), axis=0) - 0.5
    # A date with a single observation has no cross-section: call it the median.
    return out.mask(ranks.notna() & (n == 1).to_numpy()[:, None], 0.0)


def market_returns(close: pd.DataFrame, market: pd.Series | None) -> pd.Series:
    """Daily log market return on the panel calendar.

    Uses the supplied market close series (SPY) when it covers most of the
    calendar; otherwise an equal-weight average of the panel's own returns,
    a standard market proxy (CRSP EW index) that needs no extra data.
    """
    if market is not None and len(market):
        m = np.log(_daily(market.astype(float)).reindex(close.index).ffill(limit=FFILL_LIMIT)).diff()
        if m.notna().mean() >= 0.5:
            return m
    return np.log(close).diff().mean(axis=1, skipna=True)


def _rolling_moments(r: pd.DataFrame, m: pd.Series, window: int, min_periods: int) -> tuple[pd.DataFrame, ...]:
    """Rolling var(r), var(m), cov(r, m) over the SAME observations per stock.

    The market return is masked wherever the stock's return is missing, so
    all three moments are computed on identical days (a stock that was halted
    for a week shouldn't have its beta estimated against a different sample).
    Population (ddof=0) moments; the OLS identities below hold exactly.
    """
    M = pd.DataFrame(np.broadcast_to(m.to_numpy()[:, None], r.shape), index=r.index, columns=r.columns)
    M = M.where(r.notna())
    r = r.where(M.notna())
    roll = dict(window=window, min_periods=min_periods)
    mr, mm = r.rolling(**roll).mean(), M.rolling(**roll).mean()
    var_r = (r * r).rolling(**roll).mean() - mr * mr
    var_m = (M * M).rolling(**roll).mean() - mm * mm
    cov = (r * M).rolling(**roll).mean() - mr * mm
    return var_r.clip(lower=0), var_m.where(var_m > 1e-12), cov


# --------------------------------------------------------------------------- features

def raw_stock_features(panel: Mapping[str, pd.DataFrame], market: pd.Series | None = None) -> dict[str, pd.DataFrame]:
    """Raw (un-normalised) features as dates x symbols frames, plus ``_close``.

    Everything is a backward-looking rolling window or a backward shift, so
    the value at date t depends only on bars up to t.
    """
    close = to_wide(panel, "close")
    if close.empty:
        return {}
    volume = to_wide(panel, "volume").reindex_like(close).clip(lower=0)
    c = close.ffill(limit=FFILL_LIMIT)  # for level/lookback features only
    lc = np.log(c)
    r = np.log(close).diff()  # actual daily log returns; never filled
    m = market_returns(close, market)
    f: dict[str, pd.DataFrame] = {}

    # Momentum (Jegadeesh & Titman 1993): past winners keep winning for 3-12
    # months. The most recent month is skipped because it reverses
    # (Jegadeesh 1990), which would otherwise contaminate the signal.
    f["mom_12_1"] = lc.shift(21) - lc.shift(252)
    f["mom_6_1"] = lc.shift(21) - lc.shift(126)
    # Short-term reversal (Jegadeesh 1990; Lehmann 1990): last month's and
    # last week's losers tend to bounce (liquidity provision / overreaction).
    f["rev_1m"] = lc - lc.shift(21)
    f["rev_1w"] = lc - lc.shift(5)
    # 52-week high (George & Hwang 2004): investors anchor on the high and
    # under-react to news that pushes a stock towards it; nearness to the high
    # predicts returns better than past returns themselves.
    f["high_52w"] = c / c.rolling(TRADING_DAYS, min_periods=126).max()
    # Volatility puzzle (Ang, Hodrick, Xing & Zhang 2006): high-volatility and
    # especially high idiosyncratic-volatility stocks earn LOWER returns.
    var_r60, var_m60, cov60 = _rolling_moments(r, m, 60, 40)
    f["vol_60"] = np.sqrt(var_r60 * TRADING_DAYS)
    resid_var = (var_r60 - cov60 ** 2 / var_m60).clip(lower=0)  # OLS: var(e) = var(r) - cov^2/var(m)
    f["idio_vol_60"] = np.sqrt(resid_var * TRADING_DAYS)
    # Betting against beta (Frazzini & Pedersen 2014): leverage-constrained
    # investors bid up high-beta stocks, so low beta earns more per unit risk.
    # FP shrink betas towards 1 (0.6*b + 0.4); shrinkage is monotone, so after
    # rank-normalisation it would change nothing and is omitted.
    _, var_m252, cov252 = _rolling_moments(r, m, TRADING_DAYS, 126)
    f["beta_252"] = cov252 / var_m252
    # Lottery demand (Bali, Cakici & Whitelaw 2011): stocks with an extreme
    # one-day jump last month are overpriced by lottery-seeking investors.
    f["max_ret_21"] = np.expm1(r).rolling(21, min_periods=15).max()
    # Illiquidity (Amihud 2002): price impact per dollar traded; illiquid
    # stocks earn a premium. Scaled to "% move per $1M traded" for display.
    dollar_vol = close * volume
    simple_abs = np.expm1(r).abs()
    f["amihud_21"] = (simple_abs / dollar_vol.where(dollar_vol > 0)).rolling(21, min_periods=15).mean() * 1e6
    # Size/liquidity: dollar volume is a robust proxy when market cap isn't
    # available from bars alone (small, thinly traded firms behave differently).
    f["log_dollar_vol_21"] = np.log(dollar_vol.rolling(21, min_periods=15).mean().where(lambda x: x > 0))
    # Trend (Faber 2007 10-month MA rule; Moskowitz, Ooi & Pedersen 2012 time-
    # series momentum): price above its long average tends to stay there.
    f["dist_ma200"] = c / c.rolling(200, min_periods=150).mean() - 1
    # Volume shocks (Gervais, Kaniel & Mingelgrin 2001 "high-volume return
    # premium"; Lee & Swaminathan 2000 find the opposite at longer horizons):
    # evidence is mixed, so it's a model input only, not a factor-rule input.
    f["volume_trend"] = np.log(volume.rolling(5, min_periods=3).mean()
                               / volume.rolling(60, min_periods=40).mean()).where(lambda x: np.isfinite(x))

    out = {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}
    out["_close"] = close
    return out


def eligibility(raw: Mapping[str, pd.DataFrame], min_features: int = MIN_FEATURES,
                min_cross_section: int = MIN_CROSS_SECTION) -> pd.DataFrame:
    """Boolean dates x symbols: the stock traded that day and has enough features."""
    close = raw["_close"]
    valid = sum(raw[k].notna().astype(int) for k in STOCK_FEATURES)
    ok = close.notna() & (valid >= min_features)
    return ok & (ok.sum(axis=1) >= min_cross_section).to_numpy()[:, None]


def _stack(wides: Mapping[str, pd.DataFrame], mask: pd.DataFrame) -> pd.DataFrame:
    """Long (date, symbol) frame of the masked cells. Row-major: date, then symbol."""
    rows, cols = np.nonzero(mask.to_numpy())
    index = pd.MultiIndex.from_arrays([mask.index[rows], mask.columns[cols]], names=["date", "symbol"])
    return pd.DataFrame({k: w.reindex_like(mask).to_numpy()[rows, cols] for k, w in wides.items()}, index=index)


def build_stock_features(panel: Mapping[str, pd.DataFrame], market: pd.Series | None = None,
                         normalize: bool = True, min_features: int = MIN_FEATURES) -> pd.DataFrame:
    """Features for every (date, symbol) with enough history.

    Returns a frame indexed by MultiIndex (date, symbol) with columns
    ``STOCK_FEATURES``. With ``normalize`` (the default, what the models
    use) each feature is ranked within its date and mapped to [-0.5, 0.5],
    missing values set to 0 (the cross-sectional median, GKX 2020). With
    ``normalize=False`` the raw values are returned (NaN where missing),
    which the UI uses to show e.g. "12-month momentum +35%".
    """
    raw = raw_stock_features(panel, market)
    if not raw:
        return pd.DataFrame(columns=STOCK_FEATURES, index=pd.MultiIndex.from_arrays([[], []], names=["date", "symbol"]))
    return features_from_raw(raw, eligibility(raw, min_features), normalize)


def features_from_raw(raw: Mapping[str, pd.DataFrame], mask: pd.DataFrame, normalize: bool = True) -> pd.DataFrame:
    """Long (date, symbol) features from ``raw_stock_features`` output and an eligibility mask."""
    if normalize:
        # Rank among eligible stocks only: the cross-section is the investable
        # universe on that date, not stocks that lack the history to be scored.
        wides = {k: rank_normalize(raw[k].where(mask)).fillna(0.0) for k in STOCK_FEATURES}
    else:
        wides = {k: raw[k] for k in STOCK_FEATURES}
    return _stack(wides, mask)[STOCK_FEATURES]


# --------------------------------------------------------------------------- targets

def forward_returns(panel: Mapping[str, pd.DataFrame], horizon: int = 21) -> pd.DataFrame:
    """Simple return from close t to close t+horizon (trading days), dates x symbols.

    THE look-ahead quantity: it's the label, realised at date t+horizon. The
    walk-forward trainer only uses a label once that date has passed. A stock
    with no price ``horizon`` days later (delisted) gets NaN and is dropped
    from training/scoring, a mild survivorship bias noted in the track record.
    """
    return forward_returns_from_close(to_wide(panel, "close"), horizon)


def forward_returns_from_close(close: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """``forward_returns`` on an already-wide close frame (dates x symbols)."""
    if close.empty:
        return close
    future = close.ffill(limit=FFILL_LIMIT).shift(-horizon)
    return future / close - 1


def cross_sectional_target(fwd: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Forward return converted to its percentile within the date, minus 0.5.

    GKX predict raw returns; ranking the target as well (as in many
    practitioner implementations) removes the market's common move, which is
    unforecastable noise for a cross-sectional ranker, and caps outliers.
    """
    if mask is not None:
        fwd = fwd.where(mask.reindex_like(fwd).fillna(False).astype(bool))
    return rank_normalize(fwd)
