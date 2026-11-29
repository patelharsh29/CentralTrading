"""Options CLI.

    python -m central_trading.options calibrate              # fit skew to real SPY options
    python -m central_trading.options forecast --symbol SPY  # vol model accuracy + today's forecast
"""

from __future__ import annotations

import argparse
import json
import logging

from ..db import init_db


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="central_trading.options")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("calibrate")
    fc = sub.add_parser("forecast")
    fc.add_argument("--symbol", default="SPY")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    init_db()
    if args.command == "calibrate":
        from .calibrate import collect_samples, fit

        df = collect_samples()
        skew, report = fit(df)
        print(json.dumps({"fitted": skew.__dict__, "error": report}, indent=2))
    else:
        from .data import options_frame
        from .volatility import evaluate, latest_forecast, walk_forward

        frame = options_frame(args.symbol)
        wf = walk_forward(frame, frame["iv"])
        print(json.dumps({"accuracy": evaluate(wf), "forecast_next_30d": round(latest_forecast(frame, frame["iv"]), 4),
                          "implied_now": round(float(frame["iv"].iloc[-1]), 4)}, indent=2))


if __name__ == "__main__":
    main()
