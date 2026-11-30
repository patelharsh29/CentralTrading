"""Cross-sectional stock ranker: which stocks will beat the others next month.

The approach is Gu, Kelly & Xiu (2020, "Empirical Asset Pricing via Machine
Learning", *RFS*): predict each stock's next-month return *relative to the
cross-section* from its characteristics, with several model families, and
judge the models only out of sample. Asness, Moskowitz & Pedersen (2013,
"Value and Momentum Everywhere") and the papers listed in ``features.py``
supply the characteristics.

Pipeline
--------
1. ``prepare_dataset``: causal features (``ml/features.py``), rank-normalised
   per date, and the target: the stock's forward 21-trading-day return
   converted to its percentile in that date's cross-section, minus 0.5.
2. ``walk_forward_rank``: every ``retrain_every`` trading days, train every
   zoo model on (feature, target) pairs whose targets were *fully realised*
   before the retrain date (purge = horizon, Lopez de Prado 2018, AFML
   ch. 7), using a rolling ``train_years`` window (expanding until that
   length is reached). The models then score each day's cross-section until
   the next retrain. Training rows are sampled every ``sample_every`` days:
   consecutive days' 21-day targets overlap ~95%, so daily sampling adds
   cost, not information.
3. The ensemble is the equal-weight average of per-date standardised model
   predictions (``ml.zoo.combine``; Timmermann 2006 on forecast combination).
4. The track record (``ml.evaluation``) is computed on those out-of-sample
   predictions only: rank IC with t-stat on non-overlapping months, decile
   spread, top-decile vs universe.
5. ``factor_scores``: the documented fallback, equal-weight 12-1 momentum,
   52-week-high nearness and low volatility, three of the most replicated
   anomalies (Jegadeesh & Titman 1993; George & Hwang 2004; Ang et al. 2006;
   see also Frazzini & Pedersen 2014). It's scored on exactly the same
   out-of-sample dates so the app can show which approach actually did
   better, rather than assuming ML wins.
6. ``latest_rank``: ranks today's whole universe in the ModelRun "picks"
   format, with the top three drivers of each score in plain words.

Honesty rules: the app trades the ML ranking only if its out-of-sample IC
passes ``has_skill`` (positive, t >= 2, >= 24 independent months); otherwise
it uses the factor rules, and every number shown is measured, never assumed.
Per-pick "expected edge" is reported only when the chosen model has measured
skill, since a decile's average excess return from a skill-less model is noise.

Known limitations (stated, not hidden): the universe is today's liquid
stocks, so the history has survivorship bias (stocks that died aren't in
it); stocks without a price 21 days later are dropped from labels; costs
are not subtracted here (the auto-trader backtest does that).

Speed: ~500 stocks x 6 years with all seven zoo models runs in a few
minutes on a laptop: features are fully vectorised over a dates x symbols
grid, and training rows are capped by sampling (``sample_every``,
``max_train_rows``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .evaluation import decile_spread, has_skill, ic_summary, non_overlapping
from .features import (
    EXPECTED_SIGN, FEATURE_LABELS, STOCK_FEATURES, TRADING_DAYS, _stack, build_stock_features,
    cross_sectional_target, eligibility, features_from_raw, forward_returns_from_close, rank_normalize,
    raw_stock_features,
)
from .zoo import available_models, fit_model

log = logging.getLogger(__name__)

__all__ = [
    "FACTOR_WEIGHTS", "StockDataset", "build_stock_features", "factor_scores", "latest_rank", "prepare_dataset",
    "rank_stocks", "walk_forward_rank",
]

# The fallback factor model: +momentum, +nearness to 52-week high, -volatility.
FACTOR_WEIGHTS: dict[str, float] = {"mom_12_1": 1.0, "high_52w": 1.0, "vol_60": -1.0}
# Training rows per fit. ~500 stocks x 3 years sampled weekly is ~75k rows;
# the cap keeps the slowest members (random forest, MLPs) to seconds per fit
# with negligible loss: the extra rows are near-duplicates (overlapping targets).
DEFAULT_MAX_TRAIN_ROWS = 25_000
N_DRIVERS = 3
# Threads per model fit (see ``_fit_predict``).
FIT_THREADS = 2


# --------------------------------------------------------------------------- dataset

@dataclass
class StockDataset:
    """Everything the trainer needs, computed once and shared by walk-forward and latest ranking."""

    features: pd.DataFrame  # (date, symbol) x STOCK_FEATURES, rank-normalised to [-0.5, 0.5]
    fwd: pd.Series  # raw forward simple return (NaN until realised), aligned to ``features``
    target: pd.Series  # cross-sectional percentile of fwd minus 0.5
    calendar: pd.DatetimeIndex  # union trading calendar of the panel
    horizon: int
    raw_tail: dict[str, pd.DataFrame] = field(default_factory=dict)  # raw features, last few dates (for display)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.features.index.get_level_values("date").unique()).sort_values()

    def row_positions(self) -> np.ndarray:
        """Calendar position (trading-day number) of every feature row."""
        return self.calendar.get_indexer(self.features.index.get_level_values("date"))


def prepare_dataset(panel: Mapping[str, pd.DataFrame], market: pd.Series | None = None,
                    horizon: int = 21, membership: pd.DataFrame | None = None,
                    extra: Mapping[str, pd.DataFrame] | None = None) -> StockDataset:
    """Features, forward returns and targets for a panel of daily bars.

    ``panel`` maps symbol -> OHLCV frame indexed by timestamp (``bars_to_frame``
    layout). ``market`` is the benchmark close series (SPY) or None, in which
    case an equal-weight average of the panel stands in for the market.

    ``membership`` (dates x symbols, bool) restricts each date to the stocks
    that were actually in the universe *on that date*, e.g. historical S&P 500
    constituents. Without it a long backtest ranks only today's survivors,
    which flatters every strategy that buys past winners.

    ``extra`` adds research features (dates x symbols each, e.g. point-in-time
    fundamentals from ``ingestion.history.sec``), rank-normalised among
    eligible stocks like the price features. Missing values become 0, the
    cross-sectional median, so years before a data source existed carry no
    signal rather than a fake one.
    """
    raw = raw_stock_features(panel, market)
    if not raw:
        empty = pd.MultiIndex.from_arrays([pd.DatetimeIndex([], tz="UTC"), []], names=["date", "symbol"])
        return StockDataset(pd.DataFrame(columns=STOCK_FEATURES, index=empty, dtype=float),
                            pd.Series(dtype=float, index=empty), pd.Series(dtype=float, index=empty),
                            pd.DatetimeIndex([], tz="UTC"), horizon)
    close = raw["_close"]
    mask = eligibility(raw)
    if membership is not None:
        # Membership is stored on change dates only: carry each state forward
        # across the trading calendar, then align to the feature grid.
        m = membership.reindex(columns=mask.columns).sort_index().astype(float)
        member = m.reindex(m.index.union(mask.index)).ffill().reindex(mask.index).fillna(0.0).astype(bool)
        mask = mask & member
    features = features_from_raw(raw, mask)
    if extra:
        wides = {}
        for name, wide in extra.items():
            w = wide.reindex(columns=mask.columns)
            w = w.reindex(w.index.union(mask.index)).ffill().reindex(mask.index)  # point-in-time carry-forward
            wides[name] = rank_normalize(w.where(mask)).fillna(0.0)
        features = pd.concat([features, _stack(wides, mask)], axis=1)
    fwd_wide = forward_returns_from_close(close, horizon)
    target_wide = cross_sectional_target(fwd_wide, mask)
    labels = _stack({"fwd": fwd_wide, "target": target_wide}, mask)  # same rows, same order as ``features``
    tail = {k: raw[k].iloc[-15:] for k in STOCK_FEATURES}
    return StockDataset(features, labels["fwd"].astype(float), labels["target"].astype(float),
                        pd.DatetimeIndex(close.index), horizon, tail)


# --------------------------------------------------------------------------- helpers

def _resolve_models(models: Sequence[str] | None) -> list[str]:
    avail = available_models()
    if models is None:
        return avail
    unknown = [m for m in models if m not in avail]
    if unknown:
        raise ValueError(f"models not available: {unknown} (available: {avail})")
    return list(models)


def _standardize_by_date(values: pd.Series | pd.DataFrame, dates: np.ndarray) -> pd.Series | pd.DataFrame:
    """Per-date z-score (population sd). Constant cross-sections become NaN."""
    g = values.groupby(dates)
    sd = g.transform("std", ddof=0)
    return (values - g.transform("mean")) / sd.where(sd > 0)


def ensemble_by_date(preds: pd.DataFrame, dates: np.ndarray) -> pd.Series:
    """``ml.zoo.combine`` applied within each date, vectorised.

    Each model's predictions are z-scored across that date's stocks and the
    z-scores averaged (models that failed for a block are skipped). The
    result is re-standardised so ``score`` reads as a z-score.
    """
    z = _standardize_by_date(preds, dates)
    avg = z.mean(axis=1, skipna=True).fillna(0.0)
    return _standardize_by_date(avg, dates).fillna(0.0)


def factor_scores(features: pd.DataFrame) -> pd.Series:
    """Documented fallback: equal-weight of 12-1 momentum, 52-week high, and low volatility.

    ``features`` is indexed by (date, symbol). Each input is re-ranked within
    its date (so raw or already-normalised features give the same answer),
    missing values count as the median, and the average is z-scored per date.
    """
    if features.empty:
        return pd.Series(dtype=float, index=features.index, name="factor")
    dates = features.index.get_level_values("date")
    total = pd.Series(0.0, index=features.index)
    for col, w in FACTOR_WEIGHTS.items():
        wide = features[col].unstack("symbol")
        ranked = rank_normalize(wide).stack().reindex(features.index).fillna(0.0)
        total += w * ranked
    total /= len(FACTOR_WEIGHTS)
    return _standardize_by_date(total, np.asarray(dates)).fillna(0.0).rename("factor")


def fast_rank_ic(pred: pd.DataFrame, col: str, target: str = "fwd") -> pd.Series:
    """Per-date Spearman IC of ``col`` vs ``target``; same definition as
    ``evaluation.rank_ic_by_date`` (>= 5 pairs, both sides non-constant) but
    vectorised, so scoring a dozen columns over 1,000+ dates takes milliseconds."""
    d = pred[["date", col, target]].dropna()
    if d.empty:
        return pd.Series(dtype=float)
    g = d.groupby("date")
    rx = g[col].rank()
    ry = g[target].rank()
    key = d["date"]
    df = pd.DataFrame({"x": rx, "y": ry, "xy": rx * ry, "xx": rx * rx, "yy": ry * ry, "date": key})
    m = df.groupby("date").agg(n=("x", "size"), x=("x", "mean"), y=("y", "mean"), xy=("xy", "mean"),
                               xx=("xx", "mean"), yy=("yy", "mean"))
    vx, vy = m["xx"] - m["x"] ** 2, m["yy"] - m["y"] ** 2
    ok = (m["n"] >= 5) & (vx > 1e-12) & (vy > 1e-12)
    ic = (m["xy"] - m["x"] * m["y"]) / np.sqrt(vx * vy)
    return ic[ok].sort_index().astype(float)


def _num(x, nd: int = 4) -> float | None:
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if np.isfinite(x) else None


def _clean(obj):
    """Recursively turn numpy scalars into plain Python numbers (and NaN/inf into None) for JSON."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _track_record(pred: pd.DataFrame, col: str, horizon: int) -> dict:
    """ic_summary + decile_spread for one score column (merged; spread's period count renamed)."""
    summary = ic_summary(fast_rank_ic(pred, col), horizon)
    spread = decile_spread(pred.rename(columns={col: "_s"}), horizon, score="_s")
    out = dict(summary)
    for k, v in spread.items():
        out["spread_periods" if k == "periods" else k] = v
    return out


def _edge_by_decile(pred: pd.DataFrame, col: str, horizon: int) -> list[float | None]:
    """Average annualised excess return (vs that date's universe) of each score decile, 1 = lowest.

    Non-overlapping dates only, so each month counts once.
    """
    keep = pred[pred["date"].isin(non_overlapping(pd.Index(pred["date"].unique()), horizon))].dropna(subset=[col, "fwd"])
    if keep.empty:
        return [None] * 10
    pct = keep.groupby("date")[col].rank(pct=True)
    decile = np.minimum((pct * 10).apply(np.ceil).astype(int), 10).clip(lower=1)
    excess = keep["fwd"] - keep.groupby("date")["fwd"].transform("mean")
    by = excess.groupby(decile).mean() * (TRADING_DAYS / horizon)
    return [_num(by.get(d)) for d in range(1, 11)]


def _fit_predict(names: Sequence[str], X_train: pd.DataFrame, y_train: np.ndarray, X_pred: pd.DataFrame,
                 seed: int, model_params: Mapping[str, dict] | None = None) -> dict[str, np.ndarray]:
    """Fit each model and predict; a model that errors is skipped (logged), never fatal."""
    out: dict[str, np.ndarray] = {}
    # LightGBM, XGBoost, scikit-learn and PyTorch each bundle their own OpenMP
    # runtime. Left alone, each spins up one thread per core and the idle
    # threads of one library busy-wait while the next one runs, which made
    # scikit-learn's boosting ~15x slower in this process. A small fixed
    # thread budget is faster for these small, regularised models.
    with threadpool_limits(limits=FIT_THREADS):
        for name in names:
            try:
                model = fit_model(name, X_train, y_train, seed=seed, params=(model_params or {}).get(name))
                out[name] = np.asarray(model.predict(X_pred), dtype=float)
            except Exception as exc:  # one library failing must not take down the ranking
                log.warning("model %s failed: %s", name, exc)
    return out


def _training_rows(ds: StockDataset, row_pos: np.ndarray, sample_mask: np.ndarray, at_pos: int,
                   window: int | None, max_rows: int | None, rng: np.random.Generator) -> np.ndarray:
    """Indices of rows usable for a model trained at calendar position ``at_pos``.

    Purge: a row dated at position p has its label realised at p + horizon,
    so it's usable only if p + horizon <= at_pos. Rolling window: p must also
    be within ``window`` trading days of the last usable label date.
    """
    last = at_pos - ds.horizon
    ok = sample_mask & (row_pos <= last)
    if window is not None:
        ok &= row_pos > last - window
    idx = np.flatnonzero(ok)
    if max_rows is not None and len(idx) > max_rows:
        idx = np.sort(rng.choice(idx, size=max_rows, replace=False))
    return idx


# --------------------------------------------------------------------------- walk-forward

def walk_forward_rank(panel: Mapping[str, pd.DataFrame] | None, market: pd.Series | None = None, horizon: int = 21,
                      train_years: float | None = 3, retrain_every: int = 21, sample_every: int = 5,
                      models: Sequence[str] | None = None, *, min_train_years: float = 1.0,
                      max_train_rows: int | None = DEFAULT_MAX_TRAIN_ROWS, seed: int = 7,
                      dataset: StockDataset | None = None, model_params: Mapping[str, dict] | None = None) -> dict:
    """Out-of-sample predictions for every date after the first year of training.

    Returns::

        {"predictions": DataFrame[date, symbol, score, <model>..., factor, fwd],
         "track_record": {...ensemble...}, "models": [{"name", "mean_ic", "t_stat", "hit_rate", "periods"}],
         "skill": bool, "factor": {"track_record", "skill"}, "feature_ics": [...],
         "edge_by_decile": {"ml_ensemble": [10], "factor_rules": [10]}, "retrains": [...],
         "recommended": "ml_ensemble" | "factor_rules", "horizon": int, "universe_size": int}

    ``train_years=None`` trains on an expanding window. Predictions start once
    ``min_train_years`` of realised labels exist (expanding until the rolling
    window is full), so 6 years of history yields ~4 years of out-of-sample
    months: enough for ``has_skill``'s 24-period minimum.
    """
    ds = dataset if dataset is not None else prepare_dataset(panel or {}, market, horizon)
    if ds.horizon != horizon:
        raise ValueError(f"dataset horizon {ds.horizon} != {horizon}")
    names = _resolve_models(models)
    feats = ds.features
    row_pos = ds.row_positions()
    dates = ds.dates
    rng = np.random.default_rng(seed)

    labeled = (ds.target.notna() & ds.fwd.notna()).to_numpy()
    sample_dates = dates[:: max(1, sample_every)]
    sample_mask = labeled & feats.index.get_level_values("date").isin(sample_dates)
    window = int(round(train_years * TRADING_DAYS)) if train_years else None

    date_pos = ds.calendar.get_indexer(dates)
    retrains: list[int] = []
    if len(dates):
        first_ok = date_pos[0] + horizon + int(round(min_train_years * TRADING_DAYS))
        candidates = date_pos[date_pos >= first_ok]
        retrains = list(candidates[:: max(1, retrain_every)])

    pred_cols: dict[str, np.ndarray] = {n: np.full(len(feats), np.nan) for n in names}
    in_oos = np.zeros(len(feats), dtype=bool)
    retrain_log: list[dict] = []
    for i, p in enumerate(retrains):
        end = retrains[i + 1] if i + 1 < len(retrains) else np.iinfo(np.int64).max
        block = np.flatnonzero((row_pos >= p) & (row_pos < end))
        train = _training_rows(ds, row_pos, sample_mask, p, window, max_train_rows, rng)
        if len(block) == 0 or len(train) < 200:
            continue
        preds = _fit_predict(names, feats.iloc[train], ds.target.to_numpy()[train], feats.iloc[block], seed,
                             model_params)
        for name, values in preds.items():
            pred_cols[name][block] = values
        in_oos[block] = True
        retrain_log.append({
            "date": ds.calendar[p].isoformat(),
            "train_start": ds.calendar[row_pos[train].min()].isoformat(),
            "train_end": ds.calendar[row_pos[train].max()].isoformat(),
            "rows": int(len(train)),
            "models_ok": sorted(preds),
        })

    working = [n for n in names if np.isfinite(pred_cols[n][in_oos]).any()]
    oos = feats.iloc[np.flatnonzero(in_oos)]
    pred = oos.index.to_frame(index=False)
    model_frame = pd.DataFrame({n: pred_cols[n][in_oos] for n in working}, index=oos.index)
    oos_dates = np.asarray(oos.index.get_level_values("date"))
    pred["score"] = (ensemble_by_date(model_frame, oos_dates).to_numpy()
                     if working else np.zeros(len(oos)))
    for n in working:
        pred[n] = model_frame[n].to_numpy()
    pred["factor"] = factor_scores(oos).to_numpy() if len(oos) else np.zeros(0)
    pred["fwd"] = ds.fwd.to_numpy()[in_oos]

    track = _track_record(pred, "score", horizon) if working else ic_summary(pd.Series(dtype=float), horizon)
    factor_track = _track_record(pred, "factor", horizon)
    skill = bool(working) and has_skill(track)
    model_stats = []
    for n in working:
        s = ic_summary(fast_rank_ic(pred, n), horizon)
        model_stats.append({"name": n, "mean_ic": s["mean_ic"], "t_stat": s["t_stat"],
                            "hit_rate": s["hit_rate"], "periods": s["periods"]})
    feature_ics = []
    feat_pred = pd.concat([pred[["date", "fwd"]], oos.reset_index(drop=True)], axis=1)
    for col in STOCK_FEATURES:
        s = ic_summary(fast_rank_ic(feat_pred, col), horizon)
        feature_ics.append({"factor": col, "label": FEATURE_LABELS[col], "expected_sign": EXPECTED_SIGN[col],
                            "mean_ic": s["mean_ic"], "t_stat": s["t_stat"]})

    realised = pred.dropna(subset=["fwd"])
    track.update({
        "horizon_days": horizon,
        "start": pd.Timestamp(pred["date"].min()).isoformat() if len(pred) else None,
        "end": pd.Timestamp(realised["date"].max()).isoformat() if len(realised) else None,
        "out_of_sample": True,
    })
    return {
        "predictions": pred,
        **_clean({
            "track_record": track,
            "models": model_stats,
            "skill": skill,
            "factor": {"track_record": factor_track, "skill": has_skill(factor_track)},
            "feature_ics": feature_ics,
            "edge_by_decile": {"ml_ensemble": _edge_by_decile(pred, "score", horizon) if working else [None] * 10,
                               "factor_rules": _edge_by_decile(pred, "factor", horizon)},
            "retrains": retrain_log,
            "recommended": "ml_ensemble" if skill else "factor_rules",
            "horizon": horizon,
            "universe_size": int(feats.index.get_level_values("symbol").nunique()),
        }),
    }


# --------------------------------------------------------------------------- latest ranking

def _as_of_date(ds: StockDataset) -> pd.Timestamp | None:
    """The latest date with a (nearly) complete cross-section.

    Data vendors sometimes deliver today's bar for only part of the universe;
    ranking 40 stocks of 500 would be misleading, so take the most recent of
    the last 10 dates whose cross-section is >= 90% of the largest among them.
    """
    if ds.features.empty:
        return None
    counts = ds.features.groupby(level="date").size().sort_index().iloc[-10:]
    ok = counts[counts >= 0.9 * counts.max()]
    return pd.Timestamp(ok.index[-1])


def _drivers(values: pd.Series, assoc: Mapping[str, float], raw: Mapping[str, float]) -> list[dict]:
    """Top features pushing one stock's score up or down.

    contribution = (rank-normalised value) x (association of the feature with
    the score in today's cross-section); a linear read-out of a non-linear
    ensemble, good enough to say "ranked high mainly because of momentum".
    """
    contrib = {k: float(values[k]) * a for k, a in assoc.items() if a and np.isfinite(values[k])}
    top = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:N_DRIVERS]
    return [{"factor": k, "label": FEATURE_LABELS[k], "value": round(float(values[k]), 3),
             "raw": _num(raw.get(k)), "effect": "+" if c > 0 else "-"} for k, c in top if c != 0]


def latest_rank(panel: Mapping[str, pd.DataFrame] | None, market: pd.Series | None = None,
                models: Sequence[str] | None = None, *, evaluation: dict | None = None,
                names: Mapping[str, str] | None = None, model_used: str | None = None, include_ml: bool = True,
                horizon: int = 21, train_years: float | None = 3, sample_every: int = 5,
                max_train_rows: int | None = DEFAULT_MAX_TRAIN_ROWS, seed: int = 7,
                dataset: StockDataset | None = None) -> dict:
    """Rank the whole current universe in the ModelRun "picks" format.

    ``evaluation`` is the ``walk_forward_rank`` result for the same panel; it
    supplies the track record and decides the model: the ML ensemble if it
    has measured skill, else the factor rules. Without an evaluation nothing
    has been measured, so the factor rules are used (``model_used`` overrides).
    ML scores are still computed and attached (``ml_score``) when
    ``include_ml``, so the UI can show both; set it False to skip training.
    """
    ds = dataset if dataset is not None else prepare_dataset(panel or {}, market, horizon)
    names = dict(names or {})
    if model_used is None:
        model_used = "ml_ensemble" if evaluation and evaluation.get("skill") else "factor_rules"
    if model_used not in ("ml_ensemble", "factor_rules"):
        raise ValueError("model_used must be 'ml_ensemble' or 'factor_rules'")
    as_of = _as_of_date(ds)
    result: dict = {"as_of": as_of.isoformat() if as_of is not None else None, "model_used": model_used,
                    "skill": False, "universe_size": 0, "models": [], "track_record": {}, "picks": [],
                    "horizon_days": horizon}
    if as_of is None:
        return result

    X_now = ds.features.xs(as_of, level="date", drop_level=False)
    symbols = list(X_now.index.get_level_values("symbol"))
    factor = factor_scores(X_now).to_numpy()

    ml: np.ndarray | None = None
    model_names: list[str] = []
    if include_ml or model_used == "ml_ensemble":
        model_names = _resolve_models(models)
        row_pos = ds.row_positions()
        labeled = (ds.target.notna() & ds.fwd.notna()).to_numpy()
        sample_mask = labeled & ds.features.index.get_level_values("date").isin(ds.dates[:: max(1, sample_every)])
        window = int(round(train_years * TRADING_DAYS)) if train_years else None
        at_pos = int(ds.calendar.get_loc(as_of))
        train = _training_rows(ds, row_pos, sample_mask, at_pos, window, max_train_rows, np.random.default_rng(seed))
        if len(train) >= 200:
            preds = _fit_predict(model_names, ds.features.iloc[train], ds.target.to_numpy()[train], X_now, seed)
            if preds:
                frame = pd.DataFrame(preds, index=X_now.index)
                ml = ensemble_by_date(frame, np.asarray(X_now.index.get_level_values("date"))).to_numpy()
                model_names = list(preds)
    if model_used == "ml_ensemble" and ml is None:
        log.warning("ML ensemble unavailable (not enough training data or all models failed); using factor rules")
        model_used = result["model_used"] = "factor_rules"

    score = ml if model_used == "ml_ensemble" else factor
    norm = X_now.droplevel("date")
    if model_used == "ml_ensemble":
        # Spearman association of each (rank-normalised) feature with the score.
        s = pd.Series(score, index=norm.index).rank()
        assoc = {k: float(norm[k].rank().corr(s)) if norm[k].nunique() > 1 else 0.0 for k in STOCK_FEATURES}
        assoc = {k: (v if np.isfinite(v) else 0.0) for k, v in assoc.items()}
    else:
        assoc = {k: w / len(FACTOR_WEIGHTS) for k, w in FACTOR_WEIGHTS.items()}
    raw_now = {k: ds.raw_tail[k].loc[as_of] if k in ds.raw_tail and as_of in ds.raw_tail[k].index else pd.Series(dtype=float)
               for k in STOCK_FEATURES}

    # Measured context from the walk-forward evaluation.
    skill = False
    edges: list[float | None] = [None] * 10
    if evaluation:
        if model_used == "ml_ensemble":
            result["track_record"] = evaluation.get("track_record", {})
            skill = bool(evaluation.get("skill"))
        else:
            result["track_record"] = evaluation.get("factor", {}).get("track_record", {})
            skill = bool(evaluation.get("factor", {}).get("skill"))
        if skill:
            edges = evaluation.get("edge_by_decile", {}).get(model_used, edges)
        result["models"] = [{"name": m["name"], "mean_ic": m.get("mean_ic"), "t_stat": m.get("t_stat")}
                            for m in evaluation.get("models", [])]
        result["comparison"] = {
            "ml_ensemble": {"track_record": evaluation.get("track_record", {}), "skill": bool(evaluation.get("skill"))},
            "factor_rules": evaluation.get("factor", {}),
        }
    else:
        result["models"] = [{"name": m, "mean_ic": None, "t_stat": None} for m in model_names]
    result["skill"] = skill

    order = sorted(range(len(symbols)), key=lambda i: (-float(score[i]), symbols[i]))
    n = len(symbols)
    picks = []
    for rank, i in enumerate(order, start=1):
        sym = symbols[i]
        pct = 100.0 * (n - rank) / (n - 1) if n > 1 else 50.0
        decile = min(10, max(1, int(np.ceil(pct / 10)))) if pct > 0 else 1
        raw = {k: raw_now[k].get(sym) for k in STOCK_FEATURES}
        picks.append({
            "symbol": sym,
            "name": names.get(sym, sym),
            "score": round(float(score[i]), 4),
            "rank": rank,
            "percentile": round(pct, 1),
            "expected_edge_annual": edges[decile - 1] if skill else None,
            "drivers": _drivers(norm.loc[sym], assoc, raw),
            "ml_score": round(float(ml[i]), 4) if ml is not None else None,
            "factor_score": round(float(factor[i]), 4),
        })
    result["picks"] = picks
    result["universe_size"] = n
    return _clean(result)


def rank_stocks(panel: Mapping[str, pd.DataFrame], market: pd.Series | None = None,
                models: Sequence[str] | None = None, names: Mapping[str, str] | None = None,
                horizon: int = 21, **walk_kwargs) -> tuple[dict, dict]:
    """Walk-forward evaluation + today's picks on one shared dataset.

    Returns ``(picks_result, evaluation)``: the first is the ModelRun "picks"
    JSON; the second keeps the out-of-sample predictions (for the auto-trader
    backtest) and diagnostics.
    """
    ds = prepare_dataset(panel, market, horizon)
    evaluation = walk_forward_rank(None, None, horizon=horizon, models=models, dataset=ds, **walk_kwargs)
    keep = {k: walk_kwargs[k] for k in ("train_years", "sample_every", "max_train_rows", "seed") if k in walk_kwargs}
    picks = latest_rank(None, None, models, evaluation=evaluation, names=names, horizon=horizon, dataset=ds, **keep)
    return picks, evaluation
