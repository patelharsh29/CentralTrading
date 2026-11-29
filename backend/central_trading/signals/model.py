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

from .features import FEATURE_COLUMNS, build_features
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


def walk_forward_signals(frames: dict[str, pd.DataFrame], cfg: LabelConfig | None = None,
                         min_train_dates: int = 252, step: int = 63) -> dict[str, pd.Series]:
    """Out-of-sample bet sizes in [-1, 1] for every date, per symbol.

    Each block's model is trained only on labels that resolved before the
    block started, then predicts every date in the block.
    """
    ds, all_features = build_dataset(frames, cfg)
    out = {s: pd.Series(0.0, index=f.index) for s, f in all_features.items()}
    for train, start, end in walk_forward(ds.t0, ds.t1, min_train_dates, step):
        if len(np.unique(ds.y[train])) < 2:
            continue
        clf = make_classifier().fit(ds.X.iloc[train], ds.y[train], sample_weight=ds.weight[train])
        for symbol, feats in all_features.items():
            block = feats.loc[(feats.index >= start) & (feats.index <= end)].dropna()
            if not block.empty:
                out[symbol].loc[block.index] = bet_size(clf.predict_proba(block)[:, 1])
    return out
