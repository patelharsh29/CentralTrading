"""Event sampling, labeling, and sample weights.

All three follow Marcos Lopez de Prado, "Advances in Financial Machine
Learning" (AFML, 2018):

* ``cusum_events`` - symmetric CUSUM filter (AFML 2.5.2). Rather than
  labelling every day (consecutive days are near-duplicates), sample an
  event only when cumulative returns drift more than ``h`` from their last
  reset. Training sets get less redundant and more informative.
* ``triple_barrier_labels`` - AFML ch. 3. Each event gets an upper
  (profit-take) barrier, a lower (stop-loss) barrier, both scaled by
  current volatility, and a vertical (time) barrier. The label is which
  barrier is touched first. Unlike fixed-horizon labels, this matches how a
  trade with a stop and a target actually resolves, and it adapts to volatility.
* ``average_uniqueness`` - AFML ch. 4. Overlapping labels share
  information, so they are not IID. Weighting each sample by the average of
  1/concurrency over its life stops the model from over-counting periods
  where many labels overlap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_volatility(close: pd.Series, span: int = 50) -> pd.Series:
    """EWM std of daily returns (AFML snippet 3.1). Sets barrier widths."""
    return close.pct_change().ewm(span=span, min_periods=max(10, span // 2)).std()


def cusum_events(close: pd.Series, threshold: pd.Series | float) -> pd.DatetimeIndex:
    log_ret = np.log(close).diff().dropna()
    h = threshold.reindex(log_ret.index) if isinstance(threshold, pd.Series) else pd.Series(threshold, index=log_ret.index)
    events, s_pos, s_neg = [], 0.0, 0.0
    for t, r in log_ret.items():
        level = h.get(t, np.nan)
        if not np.isfinite(level) or level <= 0:
            continue
        s_pos, s_neg = max(0.0, s_pos + r), min(0.0, s_neg + r)
        if s_pos > level:
            s_pos = 0.0
            events.append(t)
        elif s_neg < -level:
            s_neg = 0.0
            events.append(t)
    return pd.DatetimeIndex(events)


def triple_barrier_labels(
    close: pd.Series, events: pd.DatetimeIndex, vol: pd.Series,
    profit_take: float = 2.0, stop_loss: float = 2.0, max_holding: int = 10,
) -> pd.DataFrame:
    """Return DataFrame(index=t0, columns=[t1, ret, label]) with label in {-1, +1}."""
    prices = close.to_numpy()
    index = close.index
    positions = index.get_indexer(events)
    rows = []
    for t0, p in zip(events, positions):
        width = vol.iloc[p] if p >= 0 else np.nan
        end = min(p + max_holding, len(prices) - 1)
        if p < 0 or end <= p or not np.isfinite(width) or width <= 0:
            continue
        path = prices[p + 1 : end + 1] / prices[p] - 1.0
        up = np.flatnonzero(path >= profit_take * width)
        dn = np.flatnonzero(path <= -stop_loss * width)
        first_up = up[0] if up.size else np.inf
        first_dn = dn[0] if dn.size else np.inf
        hit = int(min(first_up, first_dn, len(path) - 1))
        ret = path[hit]
        if first_up <= first_dn and np.isfinite(first_up):
            label = 1
        elif np.isfinite(first_dn):
            label = -1
        else:  # vertical barrier: sign of the return (AFML 3.4)
            label = 1 if ret > 0 else -1
        rows.append((t0, index[p + 1 + hit], ret, label))
    out = pd.DataFrame(rows, columns=["t0", "t1", "ret", "label"]).set_index("t0")
    return out


def average_uniqueness(t1: pd.Series, bar_index: pd.DatetimeIndex) -> pd.Series:
    """Mean of 1/concurrency over each label's [t0, t1] (AFML snippets 4.1-4.2)."""
    if t1.empty:
        return pd.Series(dtype=float)
    pos0 = bar_index.get_indexer(t1.index)
    pos1 = bar_index.get_indexer(pd.DatetimeIndex(t1.to_numpy()))
    concurrency = np.zeros(len(bar_index))
    for a, b in zip(pos0, pos1):
        concurrency[a : b + 1] += 1
    inv = np.divide(1.0, concurrency, out=np.zeros_like(concurrency), where=concurrency > 0)
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    uniq = [(csum[b + 1] - csum[a]) / (b - a + 1) for a, b in zip(pos0, pos1)]
    return pd.Series(uniq, index=t1.index)
