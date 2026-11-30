"""Hyperparameter tuning with Optuna, scored only on the research window.

Optuna's default sampler (TPE, Bergstra et al. 2011) models which regions of
the search space scored well and samples more there, so it finds good
settings in far fewer trials than a grid. The objective is the walk-forward
mean rank IC of one model family on the *research* dataset (lockbox cut
out), so every score is out of sample with respect to its own training data.

What tuning cannot do is make the winner trustworthy on its own: the best of
30 trials is biased upwards. So the result is passed through
``stats.verdict`` (Bonferroni / HLZ hurdles), and only a setting that clears
it earns one look in the lockbox (``open_lockbox``).
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from ...config import DATA_DIR, get_settings
from ..stocks import StockDataset, prepare_dataset, walk_forward_rank
from . import lockbox, stats, tracking

log = logging.getLogger(__name__)
RESULTS_DIR = DATA_DIR / "research"


def search_space(family: str, trial) -> dict:
    """Ranges centred on the production defaults, all strongly regularised."""
    if family == "lightgbm":
        return {"num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 50, 400, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100, log=True)}
    if family == "xgboost":
        return {"max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 50, 400, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 500, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100, log=True)}
    if family == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-2, 1e4, log=True)}
    if family == "random_forest":
        return {"max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 1000, log=True),
                "max_features": trial.suggest_float("max_features", 0.2, 1.0)}
    if family == "torch_mlp":
        width = trial.suggest_categorical("width", [16, 32, 64])
        return {"hidden": (width, width // 2, width // 4),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "epochs": trial.suggest_int("epochs", 10, 60)}
    raise ValueError(f"no search space for {family!r}")


def load_stock_dataset(universe: int = 200, years: float = 6, horizon: int = 21) -> StockDataset:
    """The ranked stock universe's daily bars (cached in the DB) as a feature dataset."""
    from ...autotrader.service import BENCHMARK, ModelService

    settings = get_settings().model_copy(update={"stock_model_universe": universe})
    ms = ModelService(settings)
    symbols = ms.universe_symbols("stocks")
    now = datetime.now(timezone.utc)
    panel = ms.universe.daily_panel([*symbols, BENCHMARK["stocks"]], now - timedelta(days=round(365.25 * years)), now)
    bench = panel.pop(BENCHMARK["stocks"], None)
    market = bench["close"] if bench is not None and not bench.empty else None
    return prepare_dataset(panel, market, horizon)


def _score(ds: StockDataset, family: str, params: dict, retrain_every: int, seed: int) -> dict:
    wf = walk_forward_rank(None, None, horizon=ds.horizon, models=[family], dataset=ds,
                           model_params={family: params}, retrain_every=retrain_every, seed=seed)
    tr = wf["track_record"]
    return {"mean_ic": tr.get("mean_ic"), "t_stat": tr.get("t_stat"), "hit_rate": tr.get("hit_rate"),
            "periods": tr.get("periods"), "top_minus_universe_annual": tr.get("top_minus_universe_annual")}


def tune(family: str = "lightgbm", trials: int = 30, universe: int = 200, years: float = 6,
         retrain_every: int = 63, seed: int = 7, dataset: StockDataset | None = None) -> dict:
    import optuna

    ds = dataset if dataset is not None else load_stock_dataset(universe, years)
    research, start = lockbox.cut(ds)
    log.info("research window ends %s (lockbox: %d months held out)", start.date(), lockbox.LOCKBOX_MONTHS)
    experiment = f"stocks-{family}"
    history: list[dict] = []

    with tracking.run(experiment, f"study-{datetime.now(timezone.utc):%Y%m%d-%H%M}",
                      params={"family": family, "trials": trials, "universe": universe, "years": years,
                              "retrain_every": retrain_every, "lockbox_start": start.date()}) as study_run:
        baseline = _score(research, family, {}, retrain_every, seed)
        study_run.metrics({f"baseline_{k}": v for k, v in baseline.items() if isinstance(v, (int, float))})

        def objective(trial) -> float:
            params = search_space(family, trial)
            t0 = time.monotonic()
            res = _score(research, family, params, retrain_every, seed)
            with tracking.run(experiment, f"trial-{trial.number}", params=params, nested=True) as tr:
                tr.metrics({**{k: v for k, v in res.items() if isinstance(v, (int, float))},
                            "seconds": time.monotonic() - t0})
            history.append({"trial": trial.number, "params": params, **res})
            return res["mean_ic"] if res["mean_ic"] is not None else -1.0

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=trials)
        best = max(history, key=lambda h: h["mean_ic"] if h["mean_ic"] is not None else -1)
        verdict = stats.verdict(best.get("t_stat") or 0.0, trials)
        study_run.metrics({"best_mean_ic": best["mean_ic"], "best_t": best["t_stat"],
                           "haircut_t": verdict["haircut_t"]})
        result = {"family": family, "lockbox_start": str(start.date()), "baseline": baseline, "best": best,
                  "verdict": verdict, "trials": history,
                  "importance": _importance(study)}
        study_run.artifact_text(json.dumps(result, indent=1, default=str), "result.json")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"tune_stocks_{family}_{datetime.now(timezone.utc):%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(result, indent=1, default=str))
    result["path"] = str(out)
    return result


def _importance(study) -> dict:
    """Which hyperparameters mattered (fANOVA-style importance), if computable."""
    try:
        import optuna

        return {k: round(v, 3) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:
        return {}


def open_lockbox(family: str, params: dict, hypothesis: str, universe: int = 200, years: float = 6,
                 retrain_every: int = 63, seed: int = 7, dataset: StockDataset | None = None) -> dict:
    """Score ``params`` vs the defaults on the lockbox months only, and record the opening."""
    ds = dataset if dataset is not None else load_stock_dataset(universe, years)
    start = lockbox.lockbox_start(ds.calendar)

    def lockbox_ic(p: dict) -> dict:
        wf = walk_forward_rank(None, None, horizon=ds.horizon, models=[family], dataset=ds,
                               model_params={family: p}, retrain_every=retrain_every, seed=seed)
        pred = wf["predictions"]
        pred = pred[pd.to_datetime(pred["date"]) >= start]
        from ..evaluation import ic_summary, rank_ic_by_date

        return ic_summary(rank_ic_by_date(pred.dropna(subset=["fwd"]), score=family), ds.horizon)

    result = {"tuned": lockbox_ic(params), "default": lockbox_ic({}), "params": params,
              "lockbox_start": str(start.date())}
    entry = lockbox.record_opening("stocks", hypothesis, result)
    if not entry["clean"]:
        log.warning("lockbox for stocks has been opened %d time(s) before: this is no longer a clean holdout",
                    entry["prior_openings"])
    return entry


__all__ = ["load_stock_dataset", "open_lockbox", "search_space", "tune"]
