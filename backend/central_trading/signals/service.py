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
from .model import (LabelConfig, build_dataset, evaluate, latest_predictions, make_classifier, track_record,
                    walk_forward_probabilities, walk_forward_signals)
from .validation import bet_size

log = logging.getLogger(__name__)
_PREDICTION_CACHE: dict = {}


class SignalService:
    def __init__(self, settings: Settings | None = None, ingestion: IngestionService | None = None,
                 sentiment: SentimentPipeline | None = None) -> None:
        self.settings = settings or get_settings()
        self.ingestion = ingestion or IngestionService(self.settings)
        self.sentiment = sentiment or SentimentPipeline(self.settings, self.ingestion)

    MARKET_SYMBOL = "SPY"

    def frames(self, symbols: list[str], start: datetime, end: datetime, with_sentiment: bool = True) -> dict[str, pd.DataFrame]:
        out = {}
        try:
            market = bars_to_frame(self.ingestion.get_bars(self.MARKET_SYMBOL, start, end))["close"]
        except Exception as exc:  # market context is an enhancement
            log.warning("no market (SPY) data: %s", exc)
            market = None
        for symbol in symbols:
            bars = bars_to_frame(self.ingestion.get_bars(symbol, start, end))
            if bars.empty:
                log.warning("no bars for %s", symbol)
                continue
            if market is not None and not market.empty:
                # Latest market close at or before each bar: never a future value.
                bars["mkt_close"] = market.reindex(bars.index, method="ffill")
            if with_sentiment:
                try:
                    bars = bars.join(self.sentiment.daily_features(symbol, bars.index))
                except Exception as exc:  # news is an enhancement; never block a backtest on it
                    log.warning("sentiment unavailable for %s: %s", symbol, exc)
            out[symbol] = bars
        return out

    def walk_forward(self, frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.Series], dict]:
        """Skill-gated walk-forward signals for the engine, plus the gate's status."""
        return walk_forward_signals(frames, min_auc=self.settings.prediction_min_auc,
                                    min_calls=self.settings.prediction_min_calls)

    def predictions(self, symbols: list[str], years: int = 8) -> dict:
        """Today's prediction per symbol plus the model's out-of-sample track record.

        Cached for 30 minutes per symbol set: training is seconds, not free.
        """
        key = (tuple(sorted(symbols)), datetime.now(timezone.utc).strftime("%Y-%m-%d %H"), datetime.now(timezone.utc).minute // 30)
        if key in _PREDICTION_CACHE:
            return _PREDICTION_CACHE[key]
        end = datetime.now(timezone.utc)
        frames = self.frames(symbols, end - timedelta(days=365 * years + 420), end)
        if not frames:
            raise ValueError("No market data for these symbols")
        probs, ds = walk_forward_probabilities(frames)
        record = track_record(probs, ds)
        latest = latest_predictions(frames)
        news_since = {}
        for s, f in frames.items():
            days = f.index[f.get("news_count", pd.Series(0.0, index=f.index)) > 0]
            news_since[s] = days.min().date().isoformat() if len(days) else None
        overall = record.get("_all", {})
        trusted = self.settings.prediction_min_auc <= 0 or (
            overall.get("auc") is not None and overall.get("calls", 0) >= self.settings.prediction_min_calls
            and overall["auc"] >= self.settings.prediction_min_auc
            and overall.get("accuracy", 0) >= overall.get("base_rate", 1))  # must beat always-guessing too
        result = {
            "predictions": [{"symbol": s, **latest[s], "track_record": record.get(s, {}), "news_since": news_since.get(s)}
                            for s in symbols if s in latest],
            "overall": overall,
            # Whether these predictions currently get a vote in trades (the skill gate).
            "trading_on_predictions": trusted,
            "gate": {"min_auc": self.settings.prediction_min_auc, "min_calls": self.settings.prediction_min_calls},
            "trained_on": sorted(frames),
            "history_start": min(f.index.min() for f in frames.values()).date().isoformat(),
        }
        _PREDICTION_CACHE.clear()  # keep one entry: bounded memory
        _PREDICTION_CACHE[key] = result
        return result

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
