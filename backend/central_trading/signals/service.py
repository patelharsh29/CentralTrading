"""Signal service: load data, train/evaluate models, and serve signals.

    svc = SignalService()
    report = svc.train(["AAPL", "MSFT", "NVDA"], years=5)   # saved to MODEL_DIR
    frames = svc.frames(["AAPL"], start, end)                # bars + sentiment
    signals = svc.walk_forward(frames)                       # OOS bet sizes for backtests
    svc.latest_signal("AAPL")                                # live bet size from the saved model
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..ingestion.service import IngestionService
from ..ingestion.storage import bars_to_frame
from ..sentiment.pipeline import SentimentPipeline
from .features import FEATURE_COLUMNS, build_features
from .model import LabelConfig, build_dataset, evaluate, make_classifier, walk_forward_signals
from .validation import bet_size

log = logging.getLogger(__name__)


class SignalService:
    def __init__(self, settings: Settings | None = None, ingestion: IngestionService | None = None,
                 sentiment: SentimentPipeline | None = None) -> None:
        self.settings = settings or get_settings()
        self.ingestion = ingestion or IngestionService(self.settings)
        self.sentiment = sentiment or SentimentPipeline(self.settings, self.ingestion)

    def frames(self, symbols: list[str], start: datetime, end: datetime, with_sentiment: bool = True) -> dict[str, pd.DataFrame]:
        out = {}
        for symbol in symbols:
            bars = bars_to_frame(self.ingestion.get_bars(symbol, start, end))
            if bars.empty:
                log.warning("no bars for %s", symbol)
                continue
            if with_sentiment:
                try:
                    bars = bars.join(self.sentiment.daily_features(symbol, bars.index))
                except Exception as exc:  # news is an enhancement; never block a backtest on it
                    log.warning("sentiment unavailable for %s: %s", symbol, exc)
            out[symbol] = bars
        return out

    def walk_forward(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
        return walk_forward_signals(frames)

    def _path(self, name: str) -> Path:
        path = Path(self.settings.model_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{name}.joblib"

    def train(self, symbols: list[str], years: int = 5, name: str = "default") -> dict:
        end = datetime.now(timezone.utc)
        frames = self.frames(symbols, end - timedelta(days=365 * years), end)
        ds, _ = build_dataset(frames, LabelConfig())
        report = {"symbols": sorted(frames), "trained_at": end.isoformat(), "cv": evaluate(ds)}
        model = make_classifier().fit(ds.X, ds.y, sample_weight=ds.weight)
        joblib.dump({"model": model, "features": FEATURE_COLUMNS, "report": report}, self._path(name))
        return report

    def latest_signal(self, symbol: str, name: str = "default") -> float | None:
        path = self._path(name)
        if not path.exists():
            return None
        artifact = joblib.load(path)
        end = datetime.now(timezone.utc)
        frame = self.frames([symbol], end - timedelta(days=500), end).get(symbol)
        if frame is None:
            return None
        feats = build_features(frame, frame).dropna()
        if feats.empty:
            return None
        prob = artifact["model"].predict_proba(feats.iloc[[-1]][artifact["features"]])[:, 1]
        return float(np.asarray(bet_size(prob))[0])

    def model_report(self, name: str = "default") -> dict | None:
        path = self._path(name)
        return joblib.load(path)["report"] if path.exists() else None
