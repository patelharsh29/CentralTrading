"""Signal model: gradient boosting on technical + sentiment features.

Why gradient-boosted trees: tabular, heterogeneous features (returns,
oscillators, sentiment) with non-linear interactions ("negative news only
matters after a big run-up") are where boosted trees are strongest, and
they need no feature scaling. Hyperparameters are deliberately
conservative (shallow trees, strong leaf minimums, L2): financial labels
are mostly noise, and the biggest risk is overfitting, not underfitting.

Pipeline per AFML: CUSUM-sampled events -> triple-barrier labels ->
uniqueness weights -> purged k-fold for evaluation -> walk-forward for the
out-of-sample signal that backtests consume.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from .features import FEATURE_COLUMNS, FEATURE_GROUPS, build_features
from .labeling import average_uniqueness, cusum_events, daily_volatility, triple_barrier_labels
from .validation import bet_size, purged_kfold, walk_forward


@dataclass
class LabelConfig:
    profit_take: float = 2.0  # barrier widths in units of daily vol
    stop_loss: float = 2.0
    max_holding: int = 10  # vertical barrier, bars
    vol_span: int = 50


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray  # 1 = upper barrier first (or positive at expiry)
    t0: pd.Series
    t1: pd.Series
    weight: np.ndarray
    symbol: pd.Series


def build_dataset(frames: dict[str, pd.DataFrame], cfg: LabelConfig | None = None) -> tuple[Dataset, dict[str, pd.DataFrame]]:
    """frames: symbol -> bars (+ sentiment columns). Returns (training set, all-date features)."""
    cfg = cfg or LabelConfig()
    parts, all_features = [], {}
    for symbol, bars in frames.items():
        feats = build_features(bars, bars)
        all_features[symbol] = feats
        close = bars["close"]
        vol = daily_volatility(close, cfg.vol_span)
        events = cusum_events(close, vol)
        labels = triple_barrier_labels(close, events, vol, cfg.profit_take, cfg.stop_loss, cfg.max_holding)
        if labels.empty:
            continue
        labels["weight"] = average_uniqueness(labels["t1"], close.index)
        labels = labels.join(feats, how="inner").dropna(subset=FEATURE_COLUMNS)
        labels["symbol"] = symbol
        parts.append(labels)
    if not parts:
        raise ValueError("not enough history to build a training set")
    df = pd.concat(parts).reset_index(names="t0").sort_values("t0", kind="stable").reset_index(drop=True)
    w = df["weight"].to_numpy()
    return Dataset(
        X=df[FEATURE_COLUMNS], y=(df["label"] > 0).astype(int).to_numpy(),
        t0=df["t0"], t1=df["t1"], weight=w / w.mean(), symbol=df["symbol"],
    ), all_features


def make_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
        l2_regularization=1.0, random_state=7,
    )


def evaluate(ds: Dataset, n_splits: int = 5, embargo_pct: float = 0.01) -> dict:
    """Purged k-fold scores; compare AUC to 0.5 and accuracy to the base rate."""
    probs = np.full(len(ds.y), np.nan)
    for train, test in purged_kfold(ds.t0, ds.t1, n_splits, embargo_pct):
        if len(np.unique(ds.y[train])) < 2 or test.size == 0:
            continue
        clf = make_classifier().fit(ds.X.iloc[train], ds.y[train], sample_weight=ds.weight[train])
        probs[test] = clf.predict_proba(ds.X.iloc[test])[:, 1]
    mask = np.isfinite(probs)
    y, p = ds.y[mask], probs[mask]
    if mask.sum() < 10 or len(np.unique(y)) < 2:
        return {"samples": int(len(ds.y)), "evaluated": int(mask.sum())}
    base = max(y.mean(), 1 - y.mean())
    return {
        "samples": int(len(ds.y)),
        "evaluated": int(mask.sum()),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, p > 0.5)), 4),
        "base_rate": round(float(base), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
    }


def walk_forward_probabilities(frames: dict[str, pd.DataFrame], cfg: LabelConfig | None = None,
                               min_train_dates: int = 252, step: int = 63) -> tuple[dict[str, pd.Series], Dataset]:
    """Out-of-sample P(up) for every date, per symbol (NaN before the first trained block).

    Each block's model is trained only on labels that resolved before the
    block started, then predicts every date in the block.
    """
    ds, all_features = build_dataset(frames, cfg)
    out = {s: pd.Series(np.nan, index=f.index) for s, f in all_features.items()}
    for train, start, end in walk_forward(ds.t0, ds.t1, min_train_dates, step):
        if len(np.unique(ds.y[train])) < 2:
            continue
        clf = make_classifier().fit(ds.X.iloc[train], ds.y[train], sample_weight=ds.weight[train])
        for symbol, feats in all_features.items():
            block = feats.loc[(feats.index >= start) & (feats.index <= end)].dropna()
            if not block.empty:
                out[symbol].loc[block.index] = clf.predict_proba(block)[:, 1]
    return out, ds


def scale_forecast(bets: pd.Series, min_obs: int = 20) -> pd.Series:
    """Rescale bet sizes so their average |value| is 0.5 (engine forecast ~10).

    Carver's rule: every forecast must share one scale before forecasts are
    combined, or the weights are meaningless. Raw bet sizes from a cautious
    classifier hover near zero, so a 60% weight would barely move positions.
    The scale uses an *expanding* mean of |bet| (only past values), so there
    is no look-ahead. Values are clipped to [-1, 1] (engine forecast +/-20).
    """
    scale = bets.abs().replace(0.0, np.nan).expanding(min_periods=min_obs).mean()
    return (0.5 * bets / scale).clip(-1.0, 1.0).fillna(0.0)


def gate_signals(probs: dict[str, pd.Series], ds: Dataset, min_auc: float = 0.52, min_calls: int = 200,
                 step: int = 63) -> tuple[dict[str, pd.Series], dict]:
    """Keep predictions only where the model had *already* proven skill.

    Every ``step`` trading days we score the model's past out-of-sample
    calls whose outcomes were already known (label resolved before that
    date). The next block's predictions are passed to the engine only if,
    over at least ``min_calls`` calls, (1) their AUC is at least ``min_auc``
    *and* (2) their accuracy is at least that of always guessing the more
    common outcome. Otherwise they are NaN and the engine leaves the
    prediction rule out of the blend. Only past performance decides, so
    the gate adds no look-ahead. ``min_auc <= 0`` disables the gate.
    """
    raw = {s: scale_forecast(pd.Series(bet_size(p.fillna(0.5).to_numpy()), index=p.index)).where(p.notna())
           for s, p in probs.items()}
    calls = pd.DataFrame({"symbol": ds.symbol.to_numpy(), "t0": ds.t0.to_numpy(), "t1": ds.t1.to_numpy(), "y": ds.y})
    calls["p"] = [probs[s].get(t, np.nan) if s in probs else np.nan for s, t in zip(calls.symbol, calls.t0)]
    calls = calls.dropna(subset=["p"])
    dates = sorted(set().union(*(p.index for p in probs.values()))) if probs else []
    out = {s: pd.Series(np.nan, index=p.index) for s, p in probs.items()}
    status = {"open": False, "auc": None, "calls": 0, "share_open": 0.0}
    open_days = total_days = 0
    for i in range(0, len(dates), step):
        start = dates[i]
        end = dates[min(i + step, len(dates)) - 1]
        known = calls[calls.t1 < start]
        auc = float(roc_auc_score(known.y, known.p)) if len(known) >= min_calls and known.y.nunique() == 2 else None
        beats_guessing = len(known) > 0 and ((known.p > 0.5) == (known.y == 1)).mean() >= max(known.y.mean(), 1 - known.y.mean())
        is_open = min_auc <= 0 or (auc is not None and auc >= min_auc and beats_guessing)
        for s, series in raw.items():
            block = series.loc[(series.index >= start) & (series.index <= end)]
            total_days += int(block.notna().sum())
            if is_open:
                out[s].loc[block.index] = block
                open_days += int(block.notna().sum())
        status = {"open": is_open, "auc": round(auc, 4) if auc is not None else None, "calls": int(len(known))}
    status["share_open"] = round(open_days / total_days, 4) if total_days else 0.0
    return out, status


def walk_forward_signals(frames: dict[str, pd.DataFrame], cfg: LabelConfig | None = None, min_train_dates: int = 252,
                         step: int = 63, min_auc: float = 0.52, min_calls: int = 200) -> tuple[dict[str, pd.Series], dict]:
    """Out-of-sample, forecast-scaled, skill-gated bet sizes per symbol (NaN = no vote) + gate status."""
    probs, ds = walk_forward_probabilities(frames, cfg, min_train_dates, step)
    return gate_signals(probs, ds, min_auc, min_calls, step)


def track_record(probs: dict[str, pd.Series], ds: Dataset, confident: float = 0.1) -> dict[str, dict]:
    """How the walk-forward predictions did against what actually happened.

    Every labelled event with an out-of-sample probability is a past call.
    ``accuracy`` is compared with ``base_rate``, the accuracy of always
    guessing the more common outcome. Beating that, not 50%, is the bar.
    """
    rows = pd.DataFrame({"symbol": ds.symbol.to_numpy(), "t0": ds.t0.to_numpy(), "y": ds.y})
    rows["p"] = [probs[s].get(t, np.nan) if s in probs else np.nan for s, t in zip(rows.symbol, rows.t0)]
    rows = rows.dropna(subset=["p"])

    def summarize(df: pd.DataFrame) -> dict:
        if len(df) < 5:
            return {"calls": int(len(df))}
        up_rate = float(df.y.mean())
        sure = df[(df.p - 0.5).abs() >= confident]
        out = {
            "calls": int(len(df)),
            "accuracy": round(float(((df.p > 0.5) == (df.y == 1)).mean()), 4),
            "base_rate": round(max(up_rate, 1 - up_rate), 4),
            "confident_calls": int(len(sure)),
            "confident_accuracy": round(float(((sure.p > 0.5) == (sure.y == 1)).mean()), 4) if len(sure) else None,
        }
        if df.y.nunique() == 2:
            out["auc"] = round(float(roc_auc_score(df.y, df.p)), 4)
        return out

    record = {sym: summarize(g) for sym, g in rows.groupby("symbol")}
    record["_all"] = summarize(rows)
    return record


def latest_predictions(frames: dict[str, pd.DataFrame], cfg: LabelConfig | None = None) -> dict[str, dict]:
    """Today's prediction per symbol from a model trained on every resolved label.

    ``drivers`` estimate what moved each prediction: each feature group is
    reset to its typical (median) value and we measure how far P(up) moves.
    That's a local sensitivity, an approximation rather than an exact
    attribution, but it shows which inputs the model leaned on for *this* call.
    """
    cfg = cfg or LabelConfig()
    ds, all_features = build_dataset(frames, cfg)
    last = max(f.index.max() for f in all_features.values())
    train = np.flatnonzero((pd.to_datetime(ds.t1) < last).to_numpy())  # only labels resolved by today
    if len(np.unique(ds.y[train])) < 2:
        raise ValueError("not enough resolved history to train a prediction model")
    clf = make_classifier().fit(ds.X.iloc[train], ds.y[train], sample_weight=ds.weight[train])
    medians = ds.X.iloc[train].median()
    out: dict[str, dict] = {}
    for symbol, feats in all_features.items():
        rows = feats.dropna()
        if rows.empty:
            continue
        row = rows.iloc[[-1]]
        prob = float(clf.predict_proba(row)[0, 1])
        drivers = []
        for group, cols in FEATURE_GROUPS.items():
            neutral = row.copy()
            neutral[cols] = medians[cols].to_numpy()
            drivers.append({"factor": group, "effect": round(prob - float(clf.predict_proba(neutral)[0, 1]), 4)})
        drivers.sort(key=lambda d: abs(d["effect"]), reverse=True)
        vol = float(daily_volatility(frames[symbol]["close"], cfg.vol_span).iloc[-1])
        r = row.iloc[0]
        out[symbol] = {
            "as_of": row.index[0].isoformat(),
            "prob_up": round(prob, 4),
            "bet_size": float(bet_size(np.array([prob]))[0]),
            "horizon_days": cfg.max_holding,
            "move_pct": round(cfg.profit_take * vol, 4),
            "drivers": drivers,
            "snapshot": {
                "return_1m": round(float(np.expm1(r["ret_21"])), 4),
                "return_3m": round(float(np.expm1(r["ret_63"])), 4),
                "rsi": round(float(r["rsi_14"] * 100), 1),
                "volatility_annual": round(float(r["vol_21"] * np.sqrt(252)), 4),
                "news_sentiment": round(float(r["sent_score"]), 3),
                "news_last_week": int(frames[symbol].get("news_count", pd.Series(0.0)).tail(5).sum()),
                "market_return_1m": round(float(np.expm1(r["mkt_ret_21"])), 4),
            },
        }
    return out
