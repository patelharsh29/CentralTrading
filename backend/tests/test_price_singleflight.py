"""Single-flight price fetching: a cache miss shared by many threads costs one request.

When the price cache expires, every open live-portfolio screen misses at the
same moment. These tests pin that N concurrent callers produce exactly one
provider round-trip, that a failed fetch doesn't strand the waiters, and that
callers asking for *different* symbols don't serialise behind each other.
"""

from __future__ import annotations

import threading
import time

from central_trading.universe.service import UniverseCache, UniverseService


class SlowSnapshots:
    """A fake snapshot client that takes ``delay`` seconds and counts calls."""

    def __init__(self, delay: float = 0.2, fail: bool = False) -> None:
        self.delay, self.fail = delay, fail
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()

    def snapshots(self, asset_class, symbols):
        with self.lock:
            self.calls.append(list(symbols))
        time.sleep(self.delay)
        if self.fail:
            from central_trading.ingestion.market_data.base import MarketDataError
            raise MarketDataError("rate limited")
        return {s: {"latestTrade": {"p": 100.0 + i}, "dailyBar": {"c": 100.0, "v": 1},
                    "prevDailyBar": {"c": 99.0}} for i, s in enumerate(symbols)}


def _svc(client) -> UniverseService:
    svc = UniverseService(cache=UniverseCache(), data_client=client)
    return svc


def _hammer(svc, symbols, n=20):
    results, start = [], threading.Barrier(n)

    def call():
        start.wait()  # release all threads at once: the worst case
        results.append(svc.latest_prices(symbols))

    threads = [threading.Thread(target=call) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    return results


def test_twenty_concurrent_misses_make_one_request():
    client = SlowSnapshots()
    results = _hammer(_svc(client), ["AAPL", "MSFT", "NVDA"])
    assert len(client.calls) == 1, client.calls
    assert len(results) == 20 and all(r == results[0] and len(r) == 3 for r in results)


def test_failed_fetch_releases_waiters_quickly():
    client = SlowSnapshots(fail=True)
    t0 = time.monotonic()
    results = _hammer(_svc(client), ["AAPL"], n=8)
    assert time.monotonic() - t0 < 5  # nobody waited out the 10 s timeout
    assert len(client.calls) == 1 and all(r == {} for r in results)


def test_disjoint_symbols_fetch_in_parallel():
    client = SlowSnapshots(delay=0.5)
    svc = _svc(client)
    t0 = time.monotonic()
    a = threading.Thread(target=svc.latest_prices, args=(["AAPL"],))
    b = threading.Thread(target=svc.latest_prices, args=(["MSFT"],))
    a.start(); b.start(); a.join(); b.join()  # noqa: E702
    assert time.monotonic() - t0 < 0.9  # ~0.5 s, not 1.0 s: no global lock around the fetch
    assert sorted(c[0] for c in client.calls) == ["AAPL", "MSFT"]
