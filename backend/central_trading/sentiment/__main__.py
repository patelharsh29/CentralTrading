"""Sentiment CLI.

    python -m central_trading.sentiment snapshot --symbol NVDA
    python -m central_trading.sentiment features --symbol AAPL --days 120
    python -m central_trading.sentiment worker        # score news as it arrives
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone

from ..db import init_db
from ..ingestion.service import IngestionService
from ..ingestion.storage import bars_to_frame
from .pipeline import SentimentPipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="central_trading.sentiment")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--symbol", required=True)
    feats = sub.add_parser("features")
    feats.add_argument("--symbol", required=True)
    feats.add_argument("--days", type=int, default=120)
    sub.add_parser("worker")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    init_db()
    pipeline = SentimentPipeline()
    print(f"scorer: {pipeline.scorer.name}")
    if args.command == "snapshot":
        print(json.dumps(pipeline.latest_snapshot(args.symbol), indent=2))
    elif args.command == "features":
        end = datetime.now(timezone.utc)
        bars = IngestionService().get_bars(args.symbol, end - timedelta(days=args.days), end)
        frame = pipeline.daily_features(args.symbol, bars_to_frame(bars).index)
        print(frame.tail(15).round(3).to_string())
    else:
        pipeline.run_worker()


if __name__ == "__main__":
    main()
