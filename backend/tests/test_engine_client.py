from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from central_trading.engine_client import EngineClient, EngineConfig, EngineError
from central_trading.ingestion.market_data.synthetic import SyntheticMarketData
from central_trading.ingestion.storage import bars_to_frame

client = EngineClient()
pytestmark = pytest.mark.skipif(not client.available, reason="C++ engine not built")

END = datetime.now(timezone.utc)


def _frames(*symbols: str, days: int = 900):
    md = SyntheticMarketData()
    return {s: bars_to_frame(md.get_bars(s, END - timedelta(days=days), END)) for s in symbols}


def test_portfolio_backtest_round_trip():
    result = client.backtest(_frames("AAA", "BBB"), EngineConfig(rules=["ewmac:16:64", "tsmom:120"]))
    assert {"metrics", "benchmark", "equity_curve", "trades", "targets"} <= result.keys()
    assert {t["symbol"] for t in result["targets"]} == {"AAA", "BBB"}
    assert result["fills"] > 0
    assert -1 < result["metrics"]["max_drawdown"] <= 1


def test_engine_rejects_unknown_rules():
    with pytest.raises(EngineError, match="unknown rule"):
        client.backtest(_frames("AAA", days=200), EngineConfig(rules=["astrology"]))


def test_external_signal_column_is_used():
    frames = _frames("SIG", days=300)
    frames["SIG"]["signal"] = 1.0  # maximal long conviction from the "model"
    result = client.backtest(frames, EngineConfig(rules=["external"], stop_atr_multiple=0, max_drawdown=0))
    assert result["targets"][0]["units"] > 0


def test_pipeline_sentiment_column_reaches_the_engine():
    frames = _frames("NEWS", days=10)
    frames["NEWS"]["sent_score"] = 0.5
    assert ",0.5," in EngineClient.to_csv(frames).splitlines()[1]
