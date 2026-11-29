"""Time-decayed daily sentiment features.

This is where "news" becomes a number the engine and models can use. For
each trading day *t* we take every scored article published **before that
day's information cutoff** (the close for equities, the bar's end for crypto)
and compute:

``sent_score``
    Decay-weighted average sentiment::

        w_i = relevance_i * magnitude_i * 0.5 ** (age_i / half_life(event_i))
        sent_score_t = sum(w_i * s_i) / (sum(w_i) + k)

    The ``k`` in the denominator is a shrinkage prior: one low-weight story
    pulls the score only slightly away from neutral, while many relevant,
    recent stories can push it toward +/-1. This is the same reasoning as a
    Bayesian average with a prior mean of zero.

``sent_attention``
    ``log1p(sum(w_i))``: decayed news volume. Attention-grabbing stocks
    behave differently from neglected ones (Barber & Odean 2008; Da,
    Engelberg & Gao 2011).

``sent_novelty``
    The mean sentiment of the day's *new* stories minus yesterday's
    ``sent_score``. Prices react to surprises, not to levels (Tetlock 2007).

``news_count``
    Number of new stories that day.

Look-ahead bias is the main risk here. A story published after the close
must not affect that day's signal, because the engine trades at the next
open. The cutoff logic below exists for exactly that reason.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .events import HALF_LIFE_DAYS
from .types import ArticleScore

FEATURE_COLUMNS = ["sent_score", "sent_attention", "sent_novelty", "news_count"]

# Alpaca daily equity bars are stamped at midnight US/Eastern, so the close
# (16:00 ET) is bar_ts + 16h in both EST and EDT. Crypto bars cover 24h.
EQUITY_CUTOFF = timedelta(hours=16)
CRYPTO_CUTOFF = timedelta(hours=24)


def daily_sentiment_features(
    index: pd.DatetimeIndex,
    scores: Sequence[ArticleScore],
    published_at: dict[str, datetime],
    *,
    cutoff_offset: timedelta = EQUITY_CUTOFF,
    shrinkage: float = 0.25,
    max_age_days: float = 90.0,
) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=index, columns=FEATURE_COLUMNS)
    if len(index) == 0 or not scores:
        return out

    to_days = lambda ts: ts.astype("datetime64[s]").astype(np.int64) / 86_400.0  # noqa: E731
    cutoffs = to_days((index + cutoff_offset).values)
    pub = to_days(np.array([np.datetime64(published_at[s.article_id].replace(tzinfo=None)) for s in scores]))
    sent = np.array([s.sentiment for s in scores])
    base_w = np.array([s.relevance * s.magnitude for s in scores])
    half_life = np.array([HALF_LIFE_DAYS[s.event_type] for s in scores])

    # (days x articles) age matrix. Daily bars x a few thousand stories is a
    # few million cells: vectorising beats a Python loop by ~100x here.
    age = cutoffs[:, None] - pub[None, :]
    visible = (age >= 0) & (age <= max_age_days)
    w = np.where(visible, base_w[None, :] * np.power(0.5, np.clip(age, 0, None) / half_life[None, :]), 0.0)
    total = w.sum(axis=1)
    out["sent_score"] = (w @ sent) / (total + shrinkage)
    out["sent_attention"] = np.log1p(total)

    # New stories: published in (previous cutoff, this cutoff].
    prev_cutoffs = np.concatenate([[-np.inf], cutoffs[:-1]])
    new = (pub[None, :] <= cutoffs[:, None]) & (pub[None, :] > prev_cutoffs[:, None])
    counts = new.sum(axis=1)
    new_mean = np.divide(new @ sent, counts, out=np.zeros(len(index)), where=counts > 0)
    prev_score = np.concatenate([[0.0], out["sent_score"].to_numpy()[:-1]])
    out["sent_novelty"] = np.where(counts > 0, new_mean - prev_score, 0.0)
    out["news_count"] = counts.astype(float)
    return out
