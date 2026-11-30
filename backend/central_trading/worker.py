"""Background worker: runs active strategies on schedule.

    python -m central_trading.worker            # loop forever
    python -m central_trading.worker --once     # one pass (cron / Kubernetes CronJob)

Each pass rebalances every *active* strategy whose last rebalance is older
than ``REBALANCE_EVERY``. Equities are only traded on weekdays; crypto
trades every day. Each user is processed in its own transaction, so one
failure can't affect anyone else.
"""

from __future__ import annotations

import argparse
import logging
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=300, help="seconds between passes")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    while True:
        log.info("worker pass: %s", run_all())
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
