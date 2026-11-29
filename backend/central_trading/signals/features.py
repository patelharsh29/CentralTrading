"""Feature engineering: technical + sentiment, all strictly backward-looking.

Every feature at row *t* uses data up to and including bar *t* only; the
engine then trades at *t+1*'s open. ``test_signals`` checks this by
asserting features don't change when future bars are appended.

``ffd_logprice`` is AFML ch. 5's fixed-width-window fractional
differentiation. Integer differencing (returns) makes a series stationary
but throws away its memory (levels, trends). Differencing by a fraction
d in (0, 1) keeps most of the memory while still achieving stationarity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sentiment.features import FEATURE_COLUMNS as SENTIMENT_COLUMNS

TECHNICAL_COLUMNS = [
    "ret_1", "ret_5", "ret_21", "ret_63", "vol_21", "vol_ratio", "zscore_20", "rsi_14",
    "ewmac_16_64", "dist_high_252", "volume_z", "ffd_logprice",
]
# Market context (from SPY): a stock's next move depends heavily on the
# market's regime, and relative strength vs the market is one of the most
# persistent cross-sectional effects (Jegadeesh & Titman 1993).
MARKET_COLUMNS = ["mkt_ret_21", "mkt_vol_21", "rel_strength_63"]
FEATURE_COLUMNS = TECHNICAL_COLUMNS + MARKET_COLUMNS + SENTIMENT_COLUMNS

# Human-readable groups, used to explain what drove a prediction.
FEATURE_GROUPS: dict[str, list[str]] = {
    "News sentiment": ["sent_score", "sent_novelty"],
    "News volume": ["sent_attention", "news_count"],
    "Medium-term trend": ["ret_21", "ret_63", "ewmac_16_64", "dist_high_252", "ffd_logprice"],
    "Short-term moves": ["ret_1", "ret_5", "zscore_20", "rsi_14"],
    "Volatility": ["vol_21", "vol_ratio"],
    "Trading volume": ["volume_z"],
    "Market backdrop": ["mkt_ret_21", "mkt_vol_21", "rel_strength_63"],
}


def ffd_weights(d: float, threshold: float = 1e-4, max_len: int = 500) -> np.ndarray:
    """Weights of (1 - B)^d, truncated once |w_k| < threshold (AFML snippet 5.3)."""
    w = [1.0]
    for k in range(1, max_len):
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < threshold:
            break
        w.append(nxt)
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float = 0.4, threshold: float = 1e-4) -> pd.Series:
    w = ffd_weights(d, threshold)
    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    width = len(w)
    for i in range(width - 1, len(values)):
        out[i] = w @ values[i - width + 1 : i + 1]
    return pd.Series(out, index=series.index)


def _wilder_rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna())


def technical_features(bars: pd.DataFrame) -> pd.DataFrame:
    close, volume = bars["close"], bars["volume"].clip(lower=1)
    log_close = np.log(close)
    r = log_close.diff()
    f = pd.DataFrame(index=bars.index)
    for n in (1, 5, 21, 63):
        f[f"ret_{n}"] = log_close.diff(n)
    f["vol_21"] = r.rolling(21).std()
    f["vol_ratio"] = r.rolling(5).std() / r.rolling(63).std()
    ma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    f["zscore_20"] = (close - ma20) / sd20
    f["rsi_14"] = _wilder_rsi(close) / 100.0
    price_vol = close * r.ewm(span=25).std()
    f["ewmac_16_64"] = (close.ewm(span=16).mean() - close.ewm(span=64).mean()) / price_vol
    f["dist_high_252"] = close / close.rolling(252, min_periods=63).max() - 1
    lv = np.log(volume)
    f["volume_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    f["ffd_logprice"] = frac_diff_ffd(log_close, d=0.4)
    return f.replace([np.inf, -np.inf], np.nan)


def market_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Uses the ``mkt_close`` column (SPY) when the frame has it, else zeros."""
    f = pd.DataFrame(0.0, index=bars.index, columns=MARKET_COLUMNS)
    if "mkt_close" not in bars or not bars["mkt_close"].notna().any():
        return f
    m = np.log(bars["mkt_close"].ffill())
    f["mkt_ret_21"] = m.diff(21)
    f["mkt_vol_21"] = m.diff().rolling(21).std()
    f["rel_strength_63"] = np.log(bars["close"]).diff(63) - m.diff(63)
    return f


def build_features(bars: pd.DataFrame, sentiment: pd.DataFrame | None = None) -> pd.DataFrame:
    f = technical_features(bars).join(market_features(bars))
    sent = sentiment.reindex(bars.index) if sentiment is not None else None
    for col in SENTIMENT_COLUMNS:
        f[col] = sent[col].fillna(0.0) if sent is not None and col in sent else 0.0
    return f[FEATURE_COLUMNS]
