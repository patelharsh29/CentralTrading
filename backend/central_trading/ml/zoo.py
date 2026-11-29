"""Model zoo: one interface over several ML libraries.

Why an ensemble of different model families: each family makes different
mistakes. Gu, Kelly & Xiu (2020, "Empirical Asset Pricing via Machine
Learning", *Review of Financial Studies*) found trees and neural networks
beat linear models at predicting the cross-section of stock returns, and
combinations were more stable than any single model. Forecast-combination
research (Timmermann 2006) shows simple averages are hard to beat, so the
ensemble is an equal-weight average of standardized predictions.

Members (each optional; anything that fails to import is skipped):

    gbm            scikit-learn HistGradientBoosting
    lightgbm       LightGBM gradient boosting (Ke et al. 2017)
    xgboost        XGBoost gradient boosting (Chen & Guestrin 2016)
    random_forest  scikit-learn random forest (Breiman 2001)
    ridge          ridge regression: the linear baseline
    mlp            scikit-learn multi-layer perceptron
    torch_mlp      PyTorch feed-forward network (GKX-style, 3 layers)

All are deliberately small and heavily regularised: financial targets are
mostly noise, and overfitting is the main danger.
"""

from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np
import pandas as pd

# macOS wheels of LightGBM/XGBoost/PyTorch each ship their own OpenMP runtime;
# allow them to coexist in one process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

log = logging.getLogger(__name__)
MODEL_NAMES = ["gbm", "lightgbm", "xgboost", "random_forest", "ridge", "mlp", "torch_mlp"]


def _importable(module: str) -> bool:
    if importlib.util.find_spec(module) is None:
        return False
    try:
        importlib.import_module(module)
        return True
    except Exception as exc:  # e.g. missing native runtime
        log.warning("%s unavailable: %s", module, exc)
        return False


def available_models() -> list[str]:
    out = ["gbm", "random_forest", "ridge", "mlp"]
    if _importable("lightgbm"):
        out.append("lightgbm")
    if _importable("xgboost"):
        out.append("xgboost")
    if _importable("torch"):
        out.append("torch_mlp")
    return [m for m in MODEL_NAMES if m in out]


class TorchMLP:
    """Small feed-forward regressor: 32-16-8 ReLU, Adam, L2, fixed epochs."""

    def __init__(self, seed: int = 7, epochs: int = 40, lr: float = 1e-3, weight_decay: float = 1e-4) -> None:
        self.seed, self.epochs, self.lr, self.weight_decay = seed, epochs, lr, weight_decay

    def fit(self, X, y, sample_weight=None):
        import torch

        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        xt = torch.from_numpy((X - self.mu) / self.sd)
        yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(1)
        wt = torch.ones_like(yt) if sample_weight is None else torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)).unsqueeze(1)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(),
            torch.nn.Linear(16, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        n, batch = len(xt), 512
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                opt.zero_grad()
                loss = (wt[idx] * (self.net(xt[idx]) - yt[idx]) ** 2).mean()
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        import torch

        with torch.no_grad():
            xt = torch.from_numpy(((np.asarray(X, dtype=np.float32) - self.mu) / self.sd).astype(np.float32))
            return self.net(xt).squeeze(1).numpy().astype(float)


def make_model(name: str, seed: int = 7):
    """Regressor with ``fit(X, y, sample_weight=None)`` and ``predict(X)``."""
    if name == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100,
                                             l2_regularization=1.0, random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=seed, verbose=-1)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=50,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=2)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=100, max_features=0.5,
                                     n_jobs=2, random_state=seed)
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3,
                                                            max_iter=200, early_stopping=True, random_state=seed))
    if name == "torch_mlp":
        return TorchMLP(seed=seed)
    raise ValueError(f"unknown model '{name}'")


def fit_model(name: str, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None, seed: int = 7):
    model = make_model(name, seed)
    if name in ("ridge", "mlp"):  # sklearn pipelines route weights to the final step
        step = model.steps[-1][0]
        kwargs = {f"{step}__sample_weight": sample_weight} if sample_weight is not None and name == "ridge" else {}
        return model.fit(X, y, **kwargs)
    return model.fit(X, y, sample_weight=sample_weight) if sample_weight is not None else model.fit(X, y)


def combine(predictions: pd.DataFrame) -> pd.Series:
    """Equal-weight average of each model's standardized predictions (rows = items)."""
    z = (predictions - predictions.mean()) / predictions.std(ddof=0).replace(0, np.nan)
    return z.mean(axis=1).fillna(0.0)
