"""Signal model CLI.

    python -m central_trading.signals train --symbols AAPL,MSFT,NVDA,AMZN --years 5
    python -m central_trading.signals signal --symbol AAPL
"""

from __future__ import annotations

import argparse
import json
import logging

from ..db import init_db
from .service import SignalService


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="central_trading.signals")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--symbols", required=True)
    train.add_argument("--years", type=int, default=5)
    train.add_argument("--name", default="default")
    sig = sub.add_parser("signal")
    sig.add_argument("--symbol", required=True)
    sig.add_argument("--name", default="default")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    init_db()
    svc = SignalService()
    if args.command == "train":
        report = svc.train([s for s in args.symbols.split(",") if s], args.years, args.name)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps({"symbol": args.symbol, "bet_size": svc.latest_signal(args.symbol, args.name)}))


if __name__ == "__main__":
    main()
