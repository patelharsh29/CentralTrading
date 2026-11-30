"""Run practice strategies live: the same rules as the backtest, on the latest price.

Each leg is a small state machine stored in ``PracticeStrategy.state``::

    waiting --entry met--> holding --any exit--> sold        (repeat = False)
                                             \\-> waiting     (repeat = True, from the next day)

Every check (``practice_check_minutes``, default 5):

1. **Data first.** For each leg: daily bars (cached in our DB) plus the
   latest trade price, turned into one frame whose last row is a
   *provisional* bar closing at the latest price. Indicators are computed
   with ``practice.simulator.build_frame`` and rules with the same
   ``entry_met``/``first_exit`` the backtest uses. "Today's RSI" therefore
   means "RSI if the market closed at this price", the standard way daily
   rules are evaluated intraday. (Data is fetched before any broker or DB
   writes, so SQLite never sees two writers at once.)
2. **Decide.** Waiting legs buy when every entry trigger holds; holding
   legs sell everything when any exit fires. The highest price since
   buying is the max of every price we observed and every daily close
   since the buy, so a missed check can't hide a high.
3. **Risk and broker.** Orders (sells first, so they free cash) go through
   ``risk.check_orders`` and ``brokers.broker_for_user``, exactly like
   every other order in the product, and each one gets an ``OrderRecord``
   with ``strategy_id`` set. The plan's sizes are the user's explicit
   choice, so the per-position cap is lifted to 100% of equity, but
   every other check still applies (kill switches, live-trading gate,
   no leverage, daily loss limit, order notional cap).

Differences from the backtest, kept small on purpose and stated to users:

* Live, exits are checked from the next check after a buy (the backtest,
  which only has daily closes, checks from the next day). A stop is never
  delayed overnight just because the data is daily.
* A repeating leg never buys again on the same day it sold, like the
  backtest.
* Dates: stock plans use the New York date (the exchange's), crypto plans
  the UTC date (crypto daily bars are UTC days).

Repeated identical rejections (e.g. the kill switch is on) are recorded
once and then only noted in the leg's state, so the activity feed isn't
flooded with a copy every five minutes.
"""

from __future__ import annotations

import copy
import logging
import math
from datetime import date, datetime, time, timedelta, timezone
from typing import Protocol
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.tiers import get_tier
from ..brokers import BrokerError, BrokerProvider, OrderRequest, broker_for_user
from ..config import Settings, get_settings
from ..db import session_scope
from ..ingestion.service import IngestionService
from ..ingestion.storage import bars_to_frame
from ..ingestion.types import Bar
from ..risk import RiskLimits, check_orders
from ..trading.models import EquitySnapshot, OrderRecord
from .models import PracticeStrategy
from .program import Leg, Program
from .simulator import Frame, Holding, build_frame, entry_met, entry_reason, first_exit, floor_qty, lookback_days

log = logging.getLogger(__name__)
NEW_YORK = ZoneInfo("America/New_York")
MARKET_OPEN, MARKET_CLOSE = time(9, 30), time(16, 0)
MIN_ORDER = 1.0  # dollars; risk.check_orders rejects smaller orders anyway


class _LatestPrice(Protocol):
    def get_latest_price(self, symbol: str) -> float: ...


class LiveSource(Protocol):
    """The parts of ``IngestionService`` live trading uses (tests pass fakes)."""

    @property
    def market_data(self) -> _LatestPrice: ...

    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day") -> list[Bar]: ...


def market_open(asset_class: str, now: datetime) -> bool:
    """Crypto trades around the clock; US stocks weekdays 9:30-16:00 New York time.

    Exchange holidays aren't modelled: on those days a paper order fills at
    the last price and a real broker queues it for the next session.
    """
    if asset_class == "crypto":
        return True
    et = now.astimezone(NEW_YORK)
    return et.weekday() < 5 and MARKET_OPEN <= et.time() < MARKET_CLOSE


def trading_date(asset_class: str, now: datetime) -> date:
    return now.astimezone(NEW_YORK).date() if asset_class == "stocks" else now.astimezone(timezone.utc).date()


def new_leg_state(symbol: str) -> dict:
    return {"symbol": symbol, "status": "waiting", "qty": 0.0, "trades": 0, "realized_pnl": 0.0}


def _live_frame(bars: list[Bar], price: float, today: date, leg: Leg) -> Frame:
    """Daily bars + a provisional bar for ``today`` that closes at the latest price."""
    df = bars_to_frame(bars)
    if len(df) and df.index[-1].tz_convert("UTC").date() == today:
        ts = df.index[-1]
        df.loc[ts, "close"] = price
        df.loc[ts, "high"] = max(float(df.loc[ts, "high"]), price)
        df.loc[ts, "low"] = min(float(df.loc[ts, "low"]), price)
    else:
        ts = pd.Timestamp(datetime.combine(today, time(0), tzinfo=timezone.utc))
        row = pd.DataFrame({"open": [price], "high": [price], "low": [price], "close": [price], "volume": [0.0]},
                           index=pd.DatetimeIndex([ts], name="ts"))
        df = pd.concat([df, row]) if len(df) else row
    return build_frame(df, [leg])


def _day_pnl_pct(db: Session, user_id: str, equity: float) -> float:
    """Today's account P&L vs the last snapshot before midnight UTC (same rule as TradingService)."""
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    prior = db.scalar(select(EquitySnapshot).where(EquitySnapshot.user_id == user_id,
                                                   EquitySnapshot.created_at < midnight)
                      .order_by(EquitySnapshot.created_at.desc()))
    return equity / prior.equity - 1.0 if prior and prior.equity > 0 else 0.0


def run_practice(db: Session, settings: Settings, user: User, strategy: PracticeStrategy, *,
                 ingestion: LiveSource | None = None, broker: BrokerProvider | None = None,
                 now: datetime | None = None) -> list[OrderRecord]:
    """One live check of ``strategy``. Returns the OrderRecords it created (approved or rejected)."""
    program = Program.model_validate(strategy.program)
    asset_class = program.asset_class
    now = now or datetime.now(timezone.utc)
    today = trading_date(asset_class, now)
    source: LiveSource = ingestion or IngestionService(settings)
    state: dict = copy.deepcopy(strategy.state or {})
    for leg in program.legs:
        state.setdefault(leg.symbol, new_leg_state(leg.symbol))

    # 1. Data (no DB writes on this session yet).
    frames: dict[str, Frame] = {}
    prices: dict[str, float] = {}
    for leg in program.legs:
        st = state[leg.symbol]
        if st["status"] == "sold":
            continue
        try:
            price = float(source.market_data.get_latest_price(leg.symbol))
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"bad price {price}")
            bars = source.get_bars(leg.symbol, now - timedelta(days=lookback_days(program)), now, "1Day")
            frames[leg.symbol] = _live_frame(bars, price, today, leg)
            prices[leg.symbol] = price
            st["last_price"], st["last_checked_at"] = round(price, 6), now.isoformat()
        except Exception as exc:  # one bad symbol mustn't stop the other legs
            log.warning("practice %s: no data for %s: %s", strategy.id, leg.symbol, exc)
            st["last_error"] = f"Market data unavailable: {exc}"

    # 2. Decide.
    broker = broker or broker_for_user(db, user, settings)
    account, positions = broker.get_account(), broker.get_positions()
    held = {p.symbol: p.qty for p in positions}
    orders: list[OrderRequest] = []
    why: dict[tuple[str, str], str] = {}
    for leg in program.legs:
        st, f = state[leg.symbol], frames.get(leg.symbol)
        if f is None:
            continue
        i, price = len(f) - 1, prices[leg.symbol]
        if st["status"] == "holding":
            entry_day = date.fromisoformat(st["entry_date"])
            since = [float(f.close[j]) for j in range(len(f)) if f.dates[j] >= entry_day]
            high = max([float(st.get("high_since_entry") or st["entry_price"]), price, *since])
            st["high_since_entry"] = round(high, 6)
            # Legs reach "holding" only after a buy in an earlier check, so exits start at the next check.
            pos = Holding(entry_price=float(st["entry_price"]), entry_date=entry_day, high_since_entry=high)
            reason = first_exit(leg, f, i, pos, today)
            if not reason:
                continue
            qty = min(float(st["qty"]), held.get(leg.symbol, 0.0))
            if qty <= 1e-9:
                # The user sold it themselves (or the broker never filled the buy): nothing to sell.
                _close_leg(st, leg, price, today, now, f"{reason} (position was no longer held at the broker)", qty=0)
                continue
            orders.append(OrderRequest(leg.symbol, qty, "sell"))
            why[(leg.symbol, "sell")] = reason
        elif st["status"] == "waiting":
            if st.get("last_exit_date") == today.isoformat():
                continue  # re-entry starts the next day, as in the backtest
            if not entry_met(leg, f, i, today):
                continue
            qty = _buy_qty(leg, price, account.cash, asset_class)
            if qty * price < MIN_ORDER:
                st["last_error"] = f"Amount too small to buy {leg.symbol} at ${price:,.2f}"
                continue
            orders.append(OrderRequest(leg.symbol, qty, "buy"))
            why[(leg.symbol, "buy")] = entry_reason(leg)

    # 3. Risk, broker, records.
    records: list[OrderRecord] = []
    if orders:
        tier = get_tier(user.tier)
        limits = RiskLimits(
            max_position_pct=1.0, allow_short=False, crypto_enabled=settings.flag_crypto_trading,
            live_trading_allowed=settings.flag_live_trading and (tier.live_trading or user.is_master),
            kill_switch=settings.trading_kill_switch, user_halted=user.trading_halted,
        )
        orders.sort(key=lambda o: o.side != "sell")
        decisions = check_orders(orders, account, positions, prices, limits, broker_is_paper=broker.is_paper,
                                 day_pnl_pct=_day_pnl_pct(db, user.id, account.equity))
        for d in decisions:
            o, st = d.order, state[d.order.symbol]
            leg = next(lg for lg in program.legs if lg.symbol == o.symbol)
            price = prices[o.symbol]
            rec = OrderRecord(user_id=user.id, strategy_id=strategy.id, broker=broker.name, symbol=o.symbol,
                              side=o.side, qty=o.qty, notional=o.qty * price, status="rejected",
                              reason=why[(o.symbol, o.side)])
            if not d.approved:
                rec.reason = f"{why[(o.symbol, o.side)]}; rejected: {d.reason}"
                st["last_error"] = f"Order rejected: {d.reason}"
                if st.get("last_rejection") == d.reason:
                    continue  # already recorded this exact rejection; don't spam the activity feed
                st["last_rejection"] = d.reason
                db.add(rec)
                records.append(rec)
                continue
            try:
                res = broker.submit_order(o)
            except BrokerError as exc:
                rec.status, rec.reason = "error", f"{why[(o.symbol, o.side)]}; broker error: {exc}"
                st["last_error"] = f"Broker error: {exc}"
                db.add(rec)
                records.append(rec)
                continue
            rec.status, rec.broker_order_id = res.status, res.id
            # Real brokers may report a market order as accepted before it fills; assume it fills
            # at about the latest price. Sells are capped by the broker's actual holding, which
            # reconciles any difference.
            fill_qty = res.filled_qty or o.qty
            fill_price = res.filled_avg_price or price
            rec.qty, rec.notional = fill_qty, fill_qty * fill_price
            db.add(rec)
            records.append(rec)
            st.pop("last_rejection", None)
            st.pop("last_error", None)
            if o.side == "buy":
                st.update(status="holding", qty=fill_qty, entry_price=round(fill_price, 6), entry_date=today.isoformat(),
                          entry_at=now.isoformat(), high_since_entry=round(price, 6), entry_order_id=rec.id)
                for k in ("exit_price", "exit_date", "exit_reason"):
                    st.pop(k, None)
            else:
                _close_leg(st, leg, fill_price, today, now, why[(o.symbol, "sell")], qty=fill_qty)

    strategy.state = state  # reassign so SQLAlchemy sees the JSON change
    strategy.last_run_at = strategy.updated_at = now
    if all(state[leg.symbol]["status"] == "sold" for leg in program.legs):
        strategy.status = "finished"
    db.flush()
    return records


def _buy_qty(leg: Leg, price: float, cash: float, asset_class: str) -> float:
    match leg.size.type:
        case "dollars":
            return floor_qty(float(leg.size.value) / price, asset_class)
        case "shares":
            return floor_qty(float(leg.size.value), asset_class)
        case "percent_of_cash":
            return floor_qty(max(cash, 0.0) * float(leg.size.value) / 100 / price, asset_class)
    raise ValueError(leg.size.type)  # pragma: no cover


def _close_leg(st: dict, leg: Leg, price: float, today: date, now: datetime, reason: str, qty: float) -> None:
    entry = float(st.get("entry_price") or price)
    st["realized_pnl"] = round(float(st.get("realized_pnl") or 0.0) + qty * (price - entry), 2)
    st["trades"] = int(st.get("trades") or 0) + 1
    st.update(status="waiting" if leg.repeat else "sold", qty=0.0, exit_price=round(price, 6),
              exit_date=today.isoformat(), exit_at=now.isoformat(), exit_reason=reason,
              last_exit_date=today.isoformat())


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def run_due_practice(now: datetime | None = None, settings: Settings | None = None) -> int:
    """Worker entry point: check every active practice strategy that is due. Returns how many ran.

    Due = never run, or last run at least ``practice_check_minutes`` ago (with a few
    seconds' slack so a loop that wakes every N minutes doesn't skip every other pass).
    Stock plans only run while the US market is open. Each strategy runs in its own
    transaction, so one failure can't affect another user.
    """
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    every = timedelta(minutes=settings.practice_check_minutes) - timedelta(seconds=10)
    with session_scope() as db:
        due = [s.id for s in db.scalars(select(PracticeStrategy).where(PracticeStrategy.status == "active"))
               if market_open(s.asset_class, now) and (s.last_run_at is None or now - _aware(s.last_run_at) >= every)]
    done = 0
    for strategy_id in due:
        try:
            with session_scope() as db:
                strategy = db.get(PracticeStrategy, strategy_id)
                if strategy is None or strategy.status != "active":
                    continue
                user = db.get(User, strategy.user_id)
                records = run_practice(db, settings, user, strategy, now=now)
                log.info("practice %s (%s): %d orders", strategy.name, strategy.id, len(records))
                done += 1
        except Exception:
            log.exception("practice run failed for %s", strategy_id)
    return done
