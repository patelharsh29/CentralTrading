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


def torch_device(preferred: str | None = None) -> str:
    """Best available accelerator: CUDA (NVIDIA) > MPS (Apple/AMD GPUs on macOS) > CPU.

    ``TORCH_DEVICE`` (env) or ``preferred`` overrides, e.g. to force "cpu" for
    reproducibility or to benchmark one device against another.
    """
    import torch

    want = preferred or os.environ.get("TORCH_DEVICE")
    if want:
        return want
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TorchMLP:
    """Small feed-forward regressor (GKX-style 32-16-8 ReLU), Adam + L2, fixed epochs.

    GPU notes, because they are the whole game on bigger data:

    * **Device.** Runs on ``torch_device()``. The data is moved to the device
      *once* and mini-batches are sliced there; shipping each batch over PCIe
      (or the macOS unified-memory boundary) would dominate a model this small.
    * **Mixed precision** (``amp=True``): forward/backward in float16 (bfloat16
      on CUDA when supported) with the weights kept in float32. Tensor cores
      make half precision several times faster on modern GPUs; on CPU it buys
      nothing, so it's only used on accelerators. A ``GradScaler`` prevents
      float16 gradients underflowing to zero (CUDA only: MPS doesn't need it).
    * **Batch size.** GPUs need big batches to be busy; 512 rows of 13
      features is a tiny kernel launch, so on an accelerator the default
      batch is 4096 (with the learning rate scaled up to match).
    * **torch.compile** (``compile=True``): fuses the layers into fewer
      kernels. Worth it for long training runs; for a few seconds of training
      the compile time costs more than it saves, so it's off by default.

    For this project's data (a few hundred thousand rows x 13 features) the
    CPU is usually just as fast: the network is too small to keep a GPU busy.
    ``scripts/bench_gpu.py`` measures exactly that.
    """

    def __init__(self, seed: int = 7, epochs: int = 40, lr: float = 1e-3, weight_decay: float = 1e-4,
                 hidden: tuple[int, ...] = (32, 16, 8), batch: int | None = None, device: str | None = None,
                 amp: bool = True, compile: bool = False) -> None:
        self.seed, self.epochs, self.lr, self.weight_decay = seed, epochs, lr, weight_decay
        self.hidden, self.batch, self.device_pref, self.amp, self.compile = tuple(hidden), batch, device, amp, compile

    def _net(self, n_in: int):
        import torch

        layers, width = [], n_in
        for h in self.hidden:
            layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
            width = h
        return torch.nn.Sequential(*layers, torch.nn.Linear(width, 1))

    def fit(self, X, y, sample_weight=None):
        import torch

        torch.manual_seed(self.seed)
        self.device = torch_device(self.device_pref)
        on_gpu = self.device != "cpu"
        X = np.asarray(X, dtype=np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        dev = torch.device(self.device)
        xt = torch.from_numpy((X - self.mu) / self.sd).to(dev)
        yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(1).to(dev)
        wt = (torch.ones_like(yt) if sample_weight is None
              else torch.from_numpy(np.asarray(sample_weight, dtype=np.float32)).unsqueeze(1).to(dev))
        self.net = self._net(X.shape[1]).to(dev)
        batch = self.batch or (4096 if on_gpu else 512)
        lr = self.lr * (batch / 512) ** 0.5  # sqrt scaling keeps big-batch training comparable
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=self.weight_decay)
        model = torch.compile(self.net) if self.compile else self.net
        use_amp = self.amp and on_gpu
        amp_dtype = (torch.bfloat16 if self.device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and self.device == "cuda" and amp_dtype == torch.float16)
        n = len(xt)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device, dtype=amp_dtype, enabled=use_amp):
                    loss = (wt[idx] * (model(xt[idx]).float() - yt[idx]) ** 2).mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        self.net.eval()
        return self

    def predict(self, X):
        import torch

        with torch.no_grad():
            xt = torch.from_numpy(((np.asarray(X, dtype=np.float32) - self.mu) / self.sd).astype(np.float32))
            return self.net(xt.to(self.device)).squeeze(1).float().cpu().numpy().astype(float)


# Default hyperparameters per family: small and heavily regularised. Research
# (``ml.research.tune``) can override any of them; the production defaults
# only change after a tuned setting survives the lockbox (see ml/research).
DEFAULT_PARAMS: dict[str, dict] = {
    "gbm": {"max_depth": 3, "learning_rate": 0.05, "max_iter": 150, "min_samples_leaf": 100,
            "l2_regularization": 1.0},
    "lightgbm": {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100,
                 "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "xgboost": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 50,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "random_forest": {"n_estimators": 120, "max_depth": 6, "min_samples_leaf": 100, "max_features": 0.5},
    "ridge": {"alpha": 10.0},
    "mlp": {"hidden_layer_sizes": (32, 16), "alpha": 1e-3},
    "torch_mlp": {},
}


def make_model(name: str, seed: int = 7, params: dict | None = None):
    """Regressor with ``fit(X, y, sample_weight=None)`` and ``predict(X)``.

    ``params`` overrides that family's ``DEFAULT_PARAMS`` (used by tuning).
    """
    if name not in DEFAULT_PARAMS:
        raise ValueError(f"unknown model '{name}'")
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(**p, random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**p, random_state=seed, verbose=-1)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**p, random_state=seed, n_jobs=2)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**p, n_jobs=2, random_state=seed)
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), Ridge(**p))
    if name == "mlp":
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), MLPRegressor(**p, max_iter=200, early_stopping=True, random_state=seed))
    return TorchMLP(seed=seed, **p)


def fit_model(name: str, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None, seed: int = 7,
              params: dict | None = None):
    model = make_model(name, seed, params)
    if name in ("ridge", "mlp"):  # sklearn pipelines route weights to the final step
        step = model.steps[-1][0]
        kwargs = {f"{step}__sample_weight": sample_weight} if sample_weight is not None and name == "ridge" else {}
        return model.fit(X, y, **kwargs)
    return model.fit(X, y, sample_weight=sample_weight) if sample_weight is not None else model.fit(X, y)


def combine(predictions: pd.DataFrame) -> pd.Series:
    """Equal-weight average of each model's standardized predictions (rows = items)."""
    z = (predictions - predictions.mean()) / predictions.std(ddof=0).replace(0, np.nan)
    return z.mean(axis=1).fillna(0.0)
