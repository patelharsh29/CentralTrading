"""Background worker: builds the AI models and runs everything that trades on a schedule.

    python -m central_trading.worker            # loop forever
    python -m central_trading.worker --once     # one pass (cron / Kubernetes CronJob)

Two loops, on two threads, because their timescales differ by 100x:

* **Trading loop** (every ``--interval`` seconds, default 5 min): classic
  strategies, AI auto-traders and practice plans. Each user runs in its own
  transaction, so one failure can't affect anyone else.
* **Model loop** (every ``--model-interval`` seconds, default 10 min): checks
  whether each market's model run is older than a day and, if so, rebuilds it
  (minutes of CPU for 500 stocks). Running it on its own thread means a model
  build never delays a stop-loss check by minutes. The two loops share the
  database (SQLite: one writer, 30 s busy timeout; bulk writes commit per
  symbol) and a per-market build lock, so a model is never built twice.

The API never trains models in production (``MODEL_REFRESH_IN_API=false``);
it shows the build state the model loop records in the database.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from .accounts.models import User
from .config import get_settings
from .db import init_db, session_scope
from .ingestion.types import AssetClass
from .trading.models import Strategy
from .trading.service import TradingService
from .trading.strategy import StrategySpec

log = logging.getLogger("central_trading.worker")
REBALANCE_EVERY = timedelta(hours=20)


def run_once() -> int:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    done = 0
    with session_scope() as db:
        due = [s.id for s in db.scalars(select(Strategy).where(Strategy.status == "active"))
               if s.last_rebalanced_at is None or now - s.last_rebalanced_at.replace(tzinfo=timezone.utc) > REBALANCE_EVERY]
    for strategy_id in due:
        try:
            with session_scope() as db:
                strategy = db.get(Strategy, strategy_id)
                spec = StrategySpec(**strategy.spec)
                if now.weekday() >= 5 and AssetClass.CRYPTO not in spec.asset_classes:
                    continue  # equity markets closed
                user = db.get(User, strategy.user_id)
                result = TradingService(db, settings, user).rebalance(strategy)
                log.info("rebalanced %s for %s: %d orders", strategy.name, user.email, len(result["orders"]))
                done += 1
        except Exception:
            log.exception("rebalance failed for strategy %s", strategy_id)
    return done



def run_all() -> dict:
    """One pass over everything that trades on a schedule. Each job is isolated:
    a failure in one (e.g. a model refresh) never stops the others."""
    from .autotrader.service import run_due_autotraders
    from .practice.live import run_due_practice

    results = {}
    for name, job in (("strategies", run_once), ("auto_traders", run_due_autotraders), ("practice", run_due_practice)):
        try:
            results[name] = job()
        except Exception:
            log.exception("%s pass failed", name)
            results[name] = "error"
    return results


def refresh_models() -> dict:
    """Rebuild each market's model run if it is stale (no-op when fresh)."""
    from .autotrader.service import ModelService

    settings = get_settings()
    classes = ["stocks"] + (["crypto"] if settings.flag_crypto_trading else [])
    out = {}
    for cls in classes:
        try:
            run = ModelService(settings).ensure_fresh(cls)
            out[cls] = run.id if run else None
        except Exception:
            log.exception("model build failed for %s", cls)
            out[cls] = "error"
    return out


def _model_loop(interval: float, stop: threading.Event) -> None:
    while not stop.is_set():
        log.info("model pass: %s", refresh_models())
        stop.wait(interval)  # wakes early on shutdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=300, help="seconds between trading passes")
    parser.add_argument("--model-interval", type=int, default=600, help="seconds between model freshness checks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    if args.once:
        log.info("model pass: %s", refresh_models())
        log.info("worker pass: %s", run_all())
        return
    stop = threading.Event()
    models = threading.Thread(target=_model_loop, args=(args.model_interval, stop), name="model-loop", daemon=True)
    models.start()
    try:
        while True:
            log.info("worker pass: %s", run_all())
            time.sleep(args.interval)
    finally:
        stop.set()


if __name__ == "__main__":
    main()
