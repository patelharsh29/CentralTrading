"""Bridge from Python to the C++ engine.

Transport today is a subprocess speaking CSV-in / JSON-out (``ct_engine
backtest --bars -``). It's simple, debuggable (you can replay any request
from a shell), and the engine stays dependency-free. Keeping all engine
access behind ``EngineClient`` means a long-running gRPC engine service can
replace the subprocess later without touching callers.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..config import get_settings


class EngineError(RuntimeError):
    pass


class EngineNotBuiltError(EngineError):
    def __init__(self, path: str) -> None:
        super().__init__(
            f"C++ engine not found at {path}. Build it with: "
            "cmake -S engine -B engine/build && cmake --build engine/build"
        )


@dataclass
class EngineConfig:
    """Mirror of ``ct::Config``; field names are the engine's setting keys."""

    rules: list[str] = field(default_factory=lambda: ["ewmac:16:64", "ewmac:32:128", "tsmom:252", "sentiment"])
    capital: float = 100_000.0
    vol_target: float = 0.15
    periods_per_year: float = 252.0
    long_only: bool = True
    fractional: bool = True
    max_leverage: float = 1.0
    max_position_weight: float = 0.25
    buffer: float = 0.10
    slippage_bps: float = 5.0
    commission_per_unit: float = 0.0
    impact_coeff: float = 0.5
    stop_atr_multiple: float = 3.0
    stop_cooldown: int = 5
    max_drawdown: float = 0.25
    halt_bars: int = 0  # 0 = halt for good after a kill-switch trip; >0 = pause, then resume
    sentiment_scalar: float = 25.0
    external_scalar: float = 20.0
    risk_free: float = 0.0

    def to_args(self) -> list[str]:
        args: list[str] = []
        for key, value in asdict(self).items():
            if key == "rules":
                value = ",".join(value)
            elif isinstance(value, bool):
                value = "1" if value else "0"
            args += ["--set", f"{key}={value}"]
        return args


def _column(df: pd.DataFrame, *names: str, missing: float = 0.0):
    for name in names:
        if name in df:
            return df[name].fillna(missing).to_numpy()
    return missing


def _vol_forecast(df: pd.DataFrame):
    """Annualised vol forecast for sizing (``risk.vol_sizing``); NaN = let the engine use EWMA.

    Non-finite or non-positive values become NaN (an empty CSV field) rather
    than reaching the engine, which rejects negative forecasts outright.
    """
    vol = pd.to_numeric(df["vol"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(vol) & (vol > 0), vol, np.nan)


def _sentiment(df: pd.DataFrame):
    if "sent_score" in df:
        score = df["sent_score"]
        if "sent_attention" in df:
            score = score.where(df["sent_attention"] > 1e-6)
        return score.to_numpy()
    return _column(df, "sentiment", missing=float("nan"))


class EngineClient:
    def __init__(self, binary: str | None = None, timeout: float = 120.0) -> None:
        self.binary = binary or get_settings().engine_binary
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return os.path.isfile(self.binary) and os.access(self.binary, os.X_OK)

    @staticmethod
    def to_csv(frames: dict[str, pd.DataFrame]) -> str:
        """Long-format CSV: one row per (timestamp, symbol)."""
        parts = []
        for symbol, df in frames.items():
            if df.empty:
                continue
            part = pd.DataFrame({
                # Epoch seconds regardless of the index's storage unit (ns/us/ms).
                "ts": pd.DatetimeIndex(df.index).as_unit("s").asi8,
                "symbol": symbol,
                "open": df["open"].to_numpy(), "high": df["high"].to_numpy(),
                "low": df["low"].to_numpy(), "close": df["close"].to_numpy(),
                "volume": df["volume"].to_numpy(),
                # Decayed news sentiment; empty (NaN) when there was no recent news,
                # so quiet periods don't dilute the other rules with a zero vote.
                "sentiment": _sentiment(df),
                # NaN (written as an empty field) = no trusted prediction: the
                # engine leaves the external rule out of the blend for that bar.
                "signal": _column(df, "signal", missing=float("nan")),
            })
            if "vol" in df:
                # Optional per-bar volatility forecast (HAR-RV by default). Only
                # sent when present, so EWMA-sized requests are byte-identical to
                # before. Frames without it get NaN after concat -> engine EWMA.
                part["vol"] = _vol_forecast(df)
            parts.append(part)
        if not parts:
            raise EngineError("no bars to backtest")
        buf = io.StringIO()
        pd.concat(parts).sort_values(["ts", "symbol"]).to_csv(buf, index=False, float_format="%.10g")
        return buf.getvalue()

    def backtest(self, frames: dict[str, pd.DataFrame], config: EngineConfig | None = None) -> dict:
        if not self.available:
            raise EngineNotBuiltError(self.binary)
        config = config or EngineConfig()
        proc = subprocess.run(
            [self.binary, "backtest", "--bars", "-", *config.to_args()],
            input=self.to_csv(frames), capture_output=True, text=True, timeout=self.timeout, check=False,
        )
        if proc.returncode != 0:
            raise EngineError(proc.stderr.strip() or f"engine exited with {proc.returncode}")
        return json.loads(proc.stdout)


__all__ = ["EngineClient", "EngineConfig", "EngineError", "EngineNotBuiltError"]
