"""Multiple-testing corrections for research results.

If you test N independent ideas at the 5% level, you expect 0.05 x N of
them to "work" by luck. The fixes below raise the bar with N.

* **Bonferroni**: require p < alpha / N. Conservative (it assumes the trials
  are independent; hyperparameter trials are correlated, so the true number
  of *effective* trials is smaller), but simple and safe.
* **Holm (1979)**: step-down version of Bonferroni, uniformly more powerful,
  for a list of results.
* **Harvey, Liu & Zhu (2016)**: given the history of factor mining, a new
  factor needs t > 3.0, not 2.0. We report both.
"""

from __future__ import annotations

from collections.abc import Sequence

from scipy.stats import norm

HLZ_T = 3.0


def p_from_t(t: float) -> float:
    """Two-sided p-value of a t-stat (normal approximation: dozens of periods)."""
    return float(2 * norm.sf(abs(t)))


def t_from_p(p: float) -> float:
    return float(norm.isf(min(max(p, 1e-300), 1.0) / 2))


def bonferroni_t(n_trials: int, alpha: float = 0.05) -> float:
    """The t-stat the best of ``n_trials`` must beat to be significant at ``alpha``."""
    return t_from_p(alpha / max(1, n_trials))


def haircut_t(t: float, n_trials: int) -> float:
    """The best trial's t-stat after the Bonferroni haircut (HLZ 2016, sec. 4)."""
    return t_from_p(min(1.0, p_from_t(t) * max(1, n_trials))) * (1 if t >= 0 else -1)


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down: which of ``pvalues`` are significant, controlling family-wise error."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    out = [False] * len(pvalues)
    m = len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (m - rank):
            out[i] = True
        else:
            break
    return out


def verdict(best_t: float, n_trials: int, alpha: float = 0.05) -> dict:
    """Plain-English summary used by the tuner and the docs."""
    hurdle = max(bonferroni_t(n_trials, alpha), 2.0)
    adj = haircut_t(best_t, n_trials)
    passes = best_t >= hurdle and best_t >= HLZ_T
    return {
        "best_t": round(best_t, 2), "trials": n_trials, "bonferroni_hurdle_t": round(hurdle, 2),
        "haircut_t": round(adj, 2), "hlz_hurdle_t": HLZ_T, "passes": passes,
        "summary": (f"Best of {n_trials} trials has t = {best_t:.2f}; after correcting for {n_trials} tries "
                    f"it is t = {adj:.2f}. " + ("That clears both hurdles: worth one lockbox test."
                                                 if passes else
                                                 f"Not significant (needs t >= {max(hurdle, HLZ_T):.2f}): "
                                                 "likely luck, don't ship it.")),
    }


__all__ = ["HLZ_T", "bonferroni_t", "haircut_t", "holm", "p_from_t", "t_from_p", "verdict"]


if __name__ == "__main__":  # pragma: no cover - quick table for the docs
    for n in (1, 10, 30, 100, 1000):
        print(f"{n:>5} trials -> need t >= {bonferroni_t(n):.2f}  (one lucky t=2.5 becomes {haircut_t(2.5, n):.2f})")
