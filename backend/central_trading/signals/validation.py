"""Leakage-free validation and overfitting statistics.

``purged_kfold`` (AFML ch. 7): ordinary k-fold leaks because a training
label whose [t0, t1] window overlaps the test fold "sees" test-period
prices. We *purge* every training sample whose label interval overlaps the
test interval, and *embargo* a band after it (serial correlation).

``walk_forward`` builds the out-of-sample signal used in backtests: the
prediction for any date comes from a model trained only on labels that
resolved strictly before that block began. That is what live trading looks like.

``deflated_sharpe`` (Bailey & Lopez de Prado 2014): if you try N strategy
variants and report the best, its Sharpe is inflated by selection. DSR is
the probability the true Sharpe beats the *expected maximum* Sharpe of N
skill-less trials. The product tracks how many backtests a user has run on a
strategy and reports DSR with that N.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def purged_kfold(t0: pd.Series, t1: pd.Series, n_splits: int = 5, embargo_pct: float = 0.01) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) over rows ordered by t0. Rows = observations (may span symbols)."""
    order = np.argsort(t0.to_numpy(), kind="stable")
    times0, times1 = t0.to_numpy()[order], t1.to_numpy()[order]
    dates = np.unique(times0)
    embargo = int(len(dates) * embargo_pct)
    for fold in np.array_split(np.arange(len(dates)), n_splits):
        if fold.size == 0:
            continue
        start, end = dates[fold[0]], dates[fold[-1]]
        embargo_end = dates[min(fold[-1] + embargo, len(dates) - 1)]
        test = (times0 >= start) & (times0 <= end)
        # Purge: training labels must end before the test starts, or start after the embargo.
        train = (times1 < start) | (times0 > embargo_end)
        yield order[train], order[test]


def walk_forward(t0: pd.Series, t1: pd.Series, min_train_dates: int = 252, step: int = 63) -> Iterator[tuple[np.ndarray, pd.Timestamp, pd.Timestamp]]:
    """Yield (train_idx, block_start, block_end); predict every date in the block."""
    dates = np.unique(t0.to_numpy())
    times1 = t1.to_numpy()
    for i in range(min_train_dates, len(dates), step):
        start = dates[i]
        end = dates[min(i + step, len(dates)) - 1]
        train = np.flatnonzero(times1 < start)  # only labels already resolved
        if train.size:
            yield train, pd.Timestamp(start), pd.Timestamp(end)


def bet_size(prob: np.ndarray, step: float = 0.05) -> np.ndarray:
    """AFML ch. 10: map P(up) to a bet in [-1, 1] via a z-test against 0.5.

    z = (p - 1/2) / sqrt(p (1 - p)),  m = 2 * Phi(z) - 1

    then discretise to ``step`` so tiny probability wiggles don't churn positions.
    """
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    z = (p - 0.5) / np.sqrt(p * (1 - p))
    m = 2 * norm.cdf(z) - 1
    return np.round(m / step) * step if step > 0 else m


def probabilistic_sharpe(sr: float, sr_star: float, n: int, skew: float, kurtosis: float) -> float:
    """PSR with per-period Sharpe ``sr`` and *non-excess* kurtosis."""
    if n < 2:
        return 0.5
    denom = max(1e-12, 1 - skew * sr + (kurtosis - 1) / 4 * sr * sr)
    return float(norm.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """E[max SR] of n skill-less trials (False Strategy Theorem)."""
    if n_trials <= 1:
        return 0.0
    return math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * norm.ppf(1 - 1 / (n_trials * math.e))
    )


def deflated_sharpe(returns: pd.Series, n_trials: int, sr_variance: float | None = None) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 3 or r.std() == 0:
        return 0.0
    sr = r.mean() / r.std()
    variance = sr_variance if sr_variance is not None else 1.0 / len(r)
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, variance), len(r), float(r.skew()), float(r.kurt() + 3))
