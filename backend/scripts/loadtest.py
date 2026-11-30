"""Load test: many users watching their live portfolio at once.

    python scripts/loadtest.py --users 200 --seconds 60 --base http://localhost:8000

Each simulated user signs up (or logs in), opens ``GET /api/portfolio/stream``
and reads ticks for ``--seconds``. The interesting numbers:

* **tick gap p50/p95/max**: the stream promises a tick every ~3 s. When the
  server is saturated (thread pool exhausted, DB contention, slow prices) the
  gaps stretch, long before anything errors.
* **first-tick latency**: time from connect to the first tick, which is what
  a user perceives as "the page is loading".
* **errors**: HTTP failures and dropped streams.

Why asyncio: 200 users are 200 long-lived connections that are idle 99% of
the time. One event loop holds them all in a single thread; 200 OS threads
would measure the load generator, not the server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx


async def get_token(client: httpx.AsyncClient, i: int) -> str:
    body = {"email": f"load-{i}@example.com", "password": "load-test-password"}
    r = await client.post("/api/auth/login", json=body)
    if r.status_code != 200:
        r = await client.post("/api/auth/signup", json=body)
    r.raise_for_status()
    return r.json()["token"]


async def watch(client: httpx.AsyncClient, token: str, seconds: float, stats: dict) -> None:
    gaps, first, last = [], None, None
    t0 = time.monotonic()
    try:
        async with client.stream("GET", "/api/portfolio/stream", headers={"Authorization": f"Bearer {token}"},
                                 timeout=httpx.Timeout(10.0, read=30.0)) as r:
            if r.status_code != 200:
                stats["errors"].append(f"HTTP {r.status_code}")
                return
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                now = time.monotonic()
                if event.get("type") == "tick":
                    if first is None:
                        first = now - t0
                    elif last is not None:
                        gaps.append(now - last)
                    last = now
                elif event.get("type") == "error":
                    stats["errors"].append(event.get("message", "error"))
                if now - t0 >= seconds:
                    break
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        stats["errors"].append(type(exc).__name__)
    if first is not None:
        stats["first"].append(first)
    stats["gaps"].extend(gaps)


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--base", default="http://localhost:8000")
    args = ap.parse_args()

    limits = httpx.Limits(max_connections=args.users + 20, max_keepalive_connections=args.users + 20)
    async with httpx.AsyncClient(base_url=args.base, limits=limits, timeout=30) as client:
        sem = asyncio.Semaphore(20)  # don't DoS the signup endpoint (password hashing is CPU-heavy)

        async def token(i: int) -> str:
            async with sem:
                return await get_token(client, i)

        t0 = time.monotonic()
        tokens = await asyncio.gather(*(token(i) for i in range(args.users)))
        print(f"{args.users} users authenticated in {time.monotonic() - t0:.1f}s")

        stats: dict = {"gaps": [], "first": [], "errors": []}
        t0 = time.monotonic()
        await asyncio.gather(*(watch(client, tk, args.seconds, stats) for tk in tokens))
        wall = time.monotonic() - t0

    g, f = stats["gaps"], stats["first"]
    print(f"streams: {len(f)}/{args.users} got a first tick; wall {wall:.1f}s")
    print(f"first tick   p50 {pct(f, .5):.2f}s  p95 {pct(f, .95):.2f}s  max {max(f, default=float('nan')):.2f}s")
    print(f"tick gap     p50 {pct(g, .5):.2f}s  p95 {pct(g, .95):.2f}s  max {max(g, default=float('nan')):.2f}s"
          f"  (target ~3s; {len(g)} gaps)")
    if g:
        print(f"ticks/s delivered: {len(g) / wall:.1f}  (ideal {args.users / 3:.1f})  mean gap {statistics.mean(g):.2f}s")
    print(f"errors: {len(stats['errors'])} {sorted(set(stats['errors']))[:5]}")


if __name__ == "__main__":
    asyncio.run(main())
