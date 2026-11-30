"""Mean-variance portfolio optimisation with shrunk covariance and trading costs.

The auto-trader's default sizing (``autotrader.portfolio``) is inverse
volatility with an assumed constant correlation: robust, but it ignores two
things a quant desk would not:

1. **Correlations differ.** Five coins that all move with Bitcoin are one bet,
   not five. A real covariance matrix sees that.
2. **Scores differ in strength.** The #1 pick and the #8 pick get the same
   risk budget under inverse-vol.

The textbook fix is mean-variance (Markowitz 1952), made usable by three
standard ingredients:

* **Alphas from scores** (Grinold & Kahn, *Active Portfolio Management*,
  2000, ch. 10: "alpha = IC x volatility x score"). A model with IC 0.05 has
  little information, so its alphas are small and the optimiser stays close
  to a diversified book instead of betting the farm on noise.
* **Ledoit-Wolf shrinkage** (Ledoit & Wolf 2004, "Honey, I Shrunk the Sample
  Covariance Matrix"). A sample covariance of 30 assets from 126 days is
  mostly estimation error; shrinking it toward a structured target gives a
  better-conditioned matrix and far more stable weights.
* **Costs in the objective** (Garleanu & Pedersen 2013): a linear penalty on
  turnover makes the optimiser trade only when the expected gain beats the
  spread, instead of churning every rebalance.

The problem is convex (a quadratic risk constraint, linear costs), so cvxpy
solves it exactly and fast:

    maximise    alpha' w  -  cost' |w - w_prev|
    subject to  w' Sigma w <= target_vol^2     (risk budget)
                0 <= w_i <= max_weight           (long only, position cap)
                sum(w) <= 1                      (no leverage)
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def shrunk_covariance(returns: pd.DataFrame, periods_per_year: int) -> tuple[np.ndarray, float]:
    """Annualised Ledoit-Wolf covariance of ``returns`` (rows = days) and the shrinkage used."""
    from sklearn.covariance import LedoitWolf

    clean = returns.dropna(how="all").fillna(0.0)
    lw = LedoitWolf().fit(clean.to_numpy())
    return lw.covariance_ * periods_per_year, float(lw.shrinkage_)


def grinold_alpha(scores: Sequence[float], vols: Sequence[float], ic: float) -> np.ndarray:
    """alpha_i = IC x sigma_i x z_i, with z the cross-sectionally standardised score."""
    s = np.asarray(scores, dtype=float)
    z = (s - s.mean()) / (s.std() + 1e-12) if len(s) > 1 else np.zeros_like(s)
    return ic * np.asarray(vols, dtype=float) * z


@dataclass
class OptimizerResult:
    weights: dict[str, float]
    status: str
    expected_vol: float
    expected_alpha: float
    turnover: float
    shrinkage: float


def mean_variance_weights(symbols: Sequence[str], alpha: Sequence[float], cov: np.ndarray, *, target_vol: float,
                          max_weight: float, prev: Mapping[str, float] | None = None, cost: float = 0.0015,
                          shrinkage: float = float("nan")) -> OptimizerResult:
    """Solve the problem in the module docstring. Falls back to no trade if the solver fails."""
    import cvxpy as cp

    n = len(symbols)
    prev_w = np.array([float((prev or {}).get(s, 0.0)) for s in symbols])
    if n == 0:
        return OptimizerResult({}, "empty", 0.0, 0.0, 0.0, shrinkage)
    cov = 0.5 * (cov + cov.T) + 1e-10 * np.eye(n)  # symmetric, strictly positive definite
    w = cp.Variable(n)
    a = np.asarray(alpha, dtype=float)
    objective = cp.Maximize(a @ w - cost * cp.norm1(w - prev_w))
    constraints = [cp.quad_form(w, cp.psd_wrap(cov)) <= target_vol ** 2, w >= 0, w <= max_weight, cp.sum(w) <= 1]
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except Exception as exc:  # numerical trouble: keep what we have rather than guess
        log.warning("optimizer failed (%s); holding previous weights", exc)
        return OptimizerResult(dict(zip(symbols, prev_w, strict=True)), "failed", float("nan"), 0.0, 0.0, shrinkage)
    if w.value is None or problem.status not in ("optimal", "optimal_inaccurate"):
        return OptimizerResult(dict(zip(symbols, prev_w, strict=True)), str(problem.status), float("nan"), 0.0, 0.0,
                               shrinkage)
    x = np.clip(np.asarray(w.value, dtype=float), 0.0, max_weight)
    x[x < 1e-4] = 0.0
    return OptimizerResult(
        weights={s: float(v) for s, v in zip(symbols, x, strict=True) if v > 0},
        status=str(problem.status), expected_vol=float(np.sqrt(max(x @ cov @ x, 0.0))),
        expected_alpha=float(a @ x), turnover=float(np.abs(x - prev_w).sum()), shrinkage=shrinkage)


__all__ = ["OptimizerResult", "grinold_alpha", "mean_variance_weights", "shrunk_covariance"]
