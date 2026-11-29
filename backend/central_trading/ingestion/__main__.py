"""Ingestion CLI.

    python -m central_trading.ingestion bars --symbols AAPL,MSFT,BTC/USD --days 730
    python -m central_trading.ingestion news --symbols AAPL,NVDA --days 30
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone

from ..db import init_db
from .service import IngestionService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="central_trading.ingestion")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("bars", "backfill daily bars"), ("news", "ingest news articles")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--symbols", required=True, help="comma-separated, e.g. AAPL,MSFT,BTC/USD")
        p.add_argument("--days", type=int, default=365)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    init_db()
    symbols = [s for s in args.symbols.split(",") if s.strip()]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    service = IngestionService()

    if args.command == "bars":
        for symbol, count in service.backfill_bars(symbols, start, end).items():
            print(f"{symbol:>10}: {count} bars")
    elif args.command == "news":
        for symbol, count in service.ingest_news(symbols, start, end).items():
            print(f"{symbol:>10}: {count} articles")


if __name__ == "__main__":
    main()
