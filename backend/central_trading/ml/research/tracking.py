"""Experiment tracking with MLflow (local files, free), or a silent no-op without it.

Why bother: the multiple-testing correction needs the number of things you
tried, and memory is a bad record. Every tuning trial becomes an MLflow run
(parameters, metrics, tags) in ``<data>/mlflow.db`` (SQLite: MLflow 3's
plain-folder store is deprecated); browse them with

    mlflow ui --backend-store-uri sqlite:///.data/mlflow.db

MLflow is an optional research dependency (``pip install -e .[research]``);
production never imports it.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator, Mapping

from ...config import DATA_DIR

log = logging.getLogger(__name__)
TRACKING_URI = f"sqlite:///{DATA_DIR / 'mlflow.db'}"


def _mlflow():
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        mlflow.set_tracking_uri(TRACKING_URI)
        return mlflow
    except Exception:  # not installed: tracking is optional
        return None


@contextlib.contextmanager
def run(experiment: str, name: str, params: Mapping | None = None, tags: Mapping | None = None,
        nested: bool = False) -> Iterator["Tracker"]:
    mlflow = _mlflow()
    try:
        if mlflow is None:
            raise RuntimeError("mlflow not installed")
        if mlflow.get_experiment_by_name(experiment) is None:
            # Pin artifacts under the data dir; the default is ./mlruns in whatever
            # directory you ran from, which ends up inside the repo.
            mlflow.create_experiment(experiment, artifact_location=(DATA_DIR / "mlruns" / experiment).as_uri())
        mlflow.set_experiment(experiment)
        active = mlflow.start_run(run_name=name, nested=nested, tags=dict(tags or {}))
    except Exception as exc:  # tracking must never take down a research run
        log.info("experiment tracking off: %s", exc)
        yield Tracker(None)
        return
    with active:
        if params:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        yield Tracker(mlflow)


class Tracker:
    def __init__(self, mlflow) -> None:
        self._m = mlflow

    def metrics(self, values: Mapping[str, float | None], step: int | None = None) -> None:
        if self._m is None:
            return
        clean = {k: float(v) for k, v in values.items() if v is not None and v == v}
        if clean:
            self._m.log_metrics(clean, step=step)

    def artifact_text(self, text: str, name: str) -> None:
        if self._m is not None:
            self._m.log_text(text, name)


__all__ = ["TRACKING_URI", "Tracker", "run"]
