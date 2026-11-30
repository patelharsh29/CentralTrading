"""Download the long research history:  python -m central_trading.ingestion.history download | sec

Fetches point-in-time S&P 500 membership, then the full daily history of
every stock that has ever been a member since 1996, plus SPY and the S&P 500
index (^GSPC, which covers the years before SPY existed). Re-running only
refreshes stale symbols. Prints the coverage at the end.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

from .sp500 import membership
from .yahoo import YahooHistory

BENCHMARKS = ["SPY", "^GSPC"]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m central_trading.ingestion.history")
    ap.add_argument("cmd", choices=["download", "coverage", "sec"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N symbols (testing)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    members = list(membership().columns)
    if args.cmd == "sec":
        from .sec import SecClient

        client = SecClient()
        ciks = client.ticker_map()
        found = [(s, ciks[s]) for s in members if s in ciks]
        t0, ok = time.monotonic(), 0
        for i, (sym, cik) in enumerate(found, 1):
            try:
                ok += client.facts(cik) is not None
            except Exception as exc:
                logging.warning("%s (CIK %s) failed: %s", sym, cik, exc)
            if i % 100 == 0 or i == len(found):
                logging.info("%d/%d companies %.0fs", i, len(found), time.monotonic() - t0)
        print(json.dumps({"members": len(members), "with_cik": len(found), "facts": ok,
                          "no_cik_examples": [s for s in members if s not in ciks][:25]}, indent=1))
        return
    symbols = BENCHMARKS + members[: args.limit] if args.limit else BENCHMARKS + members
    yh = YahooHistory()
    if args.cmd == "download":
        t0 = time.monotonic()
        for i, s in enumerate(symbols, 1):
            try:
                n = len(yh.daily(s))
            except Exception as exc:  # one bad symbol never stops the batch
                logging.warning("%s failed: %s", s, exc)
                continue
            if i % 50 == 0 or i == len(symbols):
                logging.info("%d/%d symbols (%s: %d bars) %.0fs", i, len(symbols), s, n, time.monotonic() - t0)
    print(json.dumps(yh.coverage(symbols), indent=1))


if __name__ == "__main__":
    main()
