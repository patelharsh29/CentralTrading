"""Honest scoring for cross-sectional prediction models.

The standard measures from the cross-sectional return literature
(Grinold & Kahn, *Active Portfolio Management*; Gu, Kelly & Xiu 2020):

* **Rank IC**: Spearman correlation, on each date, between the model's
  scores and the returns that followed. Good stock-ranking models in
  published research show ICs of about 0.02-0.05. A model is only useful if
  its IC is reliably above zero, not occasionally.
* **t-statistic** of the mean IC over *non-overlapping* dates. Overlapping
  forward windows would inflate it.
* **Decile spread**: next-period return of the top 10% of picks minus the
  bottom 10%, annualised. This is what a long-short portfolio would earn
  before costs.
* **Top vs universe**: return of the top picks minus the average stock,
  which is the edge a long-only portfolio would actually capture.

``has_skill`` is the gate: the auto-traders only trade on a model's
predictions when its out-of-sample IC is positive with t >= 2 over enough
independent periods. Otherwise they fall back to well-documented factor
rules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_ic_by_date(pred: pd.DataFrame, score: str = "score", target: str = "fwd") -> pd.Series:
    """``pred`` has columns date, symbol, score, fwd. Returns IC per date."""
    def ic(g: pd.DataFrame) -> float:
        g = g[[score, target]].dropna()
        if len(g) < 5 or g[score].nunique() < 2 or g[target].nunique() < 2:
            return np.nan
        return float(g[score].rank().corr(g[target].rank()))

    return pred.groupby("date", sort=True).apply(ic).dropna()


def non_overlapping(dates: pd.Index, horizon: int) -> pd.Index:
    """Every ``horizon``-th date, so forward windows don't overlap."""
    ordered = pd.Index(sorted(dates))
    return ordered[::max(1, horizon)]


def ic_summary(ic: pd.Series, horizon: int) -> dict:
    sample = ic.loc[ic.index.isin(non_overlapping(ic.index, horizon))]
    n = int(len(sample))
    if n < 3:
        return {"mean_ic": None, "t_stat": None, "hit_rate": None, "periods": n}
    mean, sd = float(sample.mean()), float(sample.std(ddof=1))
    return {
        "mean_ic": round(mean, 4),
        "t_stat": round(mean / sd * np.sqrt(n), 2) if sd > 0 else None,
        "hit_rate": round(float((sample > 0).mean()), 3),
        "periods": n,
    }


def decile_spread(pred: pd.DataFrame, horizon: int, q: float = 0.1, score: str = "score",
                  target: str = "fwd", periods_per_year: float = 252.0) -> dict:
    """Average forward return of top / bottom ``q`` and the universe, on non-overlapping dates."""
    keep = pred[pred["date"].isin(non_overlapping(pd.Index(pred["date"].unique()), horizon))].dropna(subset=[score, target])
    tops, bottoms, alls = [], [], []
    for _, g in keep.groupby("date"):
        if len(g) < 10:
            continue
        hi, lo = g[score].quantile(1 - q), g[score].quantile(q)
        tops.append(g.loc[g[score] >= hi, target].mean())
        bottoms.append(g.loc[g[score] <= lo, target].mean())
        alls.append(g[target].mean())
    if not tops:
        return {"periods": 0}
    scale = periods_per_year / horizon
    top, bottom, universe = float(np.mean(tops)), float(np.mean(bottoms)), float(np.mean(alls))
    return {
        "periods": len(tops),
        "top_return_annual": round(top * scale, 4),
        "bottom_return_annual": round(bottom * scale, 4),
        "universe_return_annual": round(universe * scale, 4),
        "long_short_annual": round((top - bottom) * scale, 4),
        "top_minus_universe_annual": round((top - universe) * scale, 4),
        "top_beat_universe_rate": round(float(np.mean(np.array(tops) > np.array(alls))), 3),
    }


def has_skill(summary: dict, min_t: float = 2.0, min_periods: int = 24) -> bool:
    return (summary.get("mean_ic") is not None and summary["mean_ic"] > 0
            and (summary.get("t_stat") or 0) >= min_t and summary.get("periods", 0) >= min_periods)
