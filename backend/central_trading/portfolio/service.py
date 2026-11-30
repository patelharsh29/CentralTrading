"""Live portfolio: what the user owns right now, who is managing it, and a way out.

This is the screen a user watches while the auto-traders and their practice
strategies run, so it answers four questions in real time:

1. **How much is my account worth, and how did it do today?**
   (``summary``: equity, cash, buying power, day change.)
2. **What do I own, and who bought it?** Every position is attributed to the
   auto-trader, practice strategy or (legacy) strategy that holds it, or to
   nobody ("yours"), so the user can tell the AI's trades from their own.
3. **What just happened?** (``activity`` + the live ``stream``: every order
   any strategy places shows up as it happens.)
4. **Get me out.** (``cash_out``: pause everything, sell everything.)

Design notes
------------
* **The broker is the source of truth for holdings.** Strategy tables only
  say *who* owns a share (``AutoTrader.holdings``, ``PracticeStrategy.state``,
  and, for the original prompt strategies, their order history); quantities
  and values always come from the broker, so attribution can never invent a
  position that isn't really there. A manager's claim is capped at what the
  broker actually holds.
* **Equity history is recorded by us** (``EquitySnapshot``, at most once a
  minute while someone is looking) for the built-in paper broker, and read
  from Alpaca's own ``/v2/account/portfolio/history`` for a connected Alpaca
  account, which knows the account's full history including times we
  weren't watching.
* **Day change is net of deposits.** A $1,000 deposit is not a $1,000 gain;
  the baseline is adjusted by money moved in or out since, the same
  convention the high-water-mark fee code uses (``trading.service.record_equity``).
* **Cash-out deliberately bypasses ``risk.check_orders``.** Every check there
  exists to stop the system from *adding* risk (position caps, exposure caps,
  daily loss limit, live-trading gate). Liquidating is pure risk reduction,
  and a user who wants their money back must never be told "order too small"
  or "live trading is not enabled" for their own account. The one thing it
  still respects is the operator's kill switches (global and per-user), which
  mean "send no orders at all" (see ``cash_out``).

Units: every ``*_pct`` field in this module is a **percentage** (1.5 means
1.5%), every money field is in account currency (USD), rounded to cents.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Any, Literal
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ..accounts.models import User, utcnow
from ..autotrader.models import AutoTrader
from ..brokers import AlpacaBroker, BrokerError, BrokerProvider, OrderRequest, PaperBroker, broker_for_user
from ..brokers.alpaca import _from_alpaca_symbol
from ..brokers.base import Account, Position
from ..config import Settings
from ..db import session_scope
from ..ingestion.types import AssetClass, asset_class_for, normalize_symbol
from ..practice.models import PracticeStrategy
from ..trading.models import EquitySnapshot, OrderRecord, Strategy, Transfer

log = logging.getLogger(__name__)

ManagerType = Literal["auto", "practice", "strategy"]

ET = ZoneInfo("America/New_York")
CASH_OUT_REASON = "cash out"
# Record an equity point at most this often. Once a minute gives a smooth
# intraday chart without writing a row on every 3-second tick.
SNAPSHOT_EVERY = timedelta(minutes=1)
# Minute-level points are only interesting recently. Older ones are thinned
# to one per hour (keeping each hour's last *and* highest point, so the
# high-water mark and the drawdown kill switch still see every peak).
THIN_AFTER = timedelta(days=7)
STREAM_INTERVAL_SECONDS = 3.0
OPTION_MULTIPLIER = 100  # one US equity option contract = 100 shares

# Order statuses that never became a position (anything else, including
# Alpaca's accepted/new/partially_filled, is counted as live).
_DEAD_STATUSES = {"rejected", "error", "canceled", "cancelled", "expired", "failed"}

# OCC option symbol: root (1-6 letters), YYMMDD expiry, C/P, strike x 1000
# in 8 digits, e.g. SPY260116P00550000 (the format Alpaca uses for us_option).
_OCC_SYMBOL = re.compile(r"^[A-Z]{1,6}\d{6}[CP]\d{8}$")

# History ranges: how far back, and the bucket used to downsample our own
# minute snapshots to at most a few hundred chart points.
_RANGE_SPAN: dict[str, timedelta | None] = {
    "1D": timedelta(days=1), "1W": timedelta(days=7), "1M": timedelta(days=30),
    "3M": timedelta(days=91), "1Y": timedelta(days=365), "ALL": None,
}
_RANGE_BUCKET_SECONDS = {"1D": 300, "1W": 1800, "1M": 7200, "3M": 21600, "1Y": 86400, "ALL": 86400}
# Alpaca portfolio-history parameters per range. Alpaca only allows
# intraday timeframes for periods up to 30 days, and "continuous" intraday
# reporting so crypto's 24/7 moves show up outside stock market hours.
# https://docs.alpaca.markets/reference/getaccountportfoliohistory-1
_ALPACA_HISTORY: dict[str, dict[str, str]] = {
    "1D": {"period": "1D", "timeframe": "5Min", "intraday_reporting": "continuous"},
    "1W": {"period": "1W", "timeframe": "1H", "intraday_reporting": "continuous"},
    "1M": {"period": "1M", "timeframe": "1D"},
    "3M": {"period": "3M", "timeframe": "1D"},
    "1Y": {"period": "1A", "timeframe": "1D"},
    "ALL": {"period": "5A", "timeframe": "1D"},
}

# Indirection so tests can make the live stream run without real waiting.
_sleep: Callable[[float], Any] = asyncio.sleep


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _aware(dt: datetime) -> datetime:
    """SQLite drops tzinfo on read; every timestamp in the system is UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return _aware(dt).isoformat()


def _money(x: float) -> float:
    return round(float(x), 2)


def _pct(numerator: float, denominator: float) -> float:
    return round(100.0 * numerator / denominator, 4) if denominator else 0.0


def position_asset_class(symbol: str) -> str:
    """``stocks`` | ``crypto`` | ``options`` (the three trading areas of the app)."""
    if _OCC_SYMBOL.match(symbol):
        return "options"
    return "crypto" if asset_class_for(symbol) is AssetClass.CRYPTO else "stocks"


def us_market_open(now: datetime | None = None) -> bool:
    """Regular US equity session, Mon-Fri 9:30-16:00 New York time.

    Exchange holidays are not modelled; this only drives the wording of
    messages ("stock orders fill at the next open"), never whether we trade.
    """
    local = _aware(now or utcnow()).astimezone(ET)
    return local.weekday() < 5 and time(9, 30) <= local.time() < time(16, 0)


def _et_midnight_utc(now: datetime) -> datetime:
    local = _aware(now).astimezone(ET)
    return datetime.combine(local.date(), time(0, 0), tzinfo=ET).astimezone(timezone.utc)


def sse(event: dict) -> str:
    """Server-Sent Events framing, identical to the chat stream's."""
    return f"data: {json.dumps(event, default=str)}\n\n"


@dataclass(frozen=True)
class Manager:
    """Who holds (part of) a position on the user's behalf."""

    type: ManagerType
    id: str
    name: str
    qty: float = 0.0

    def ref(self) -> dict:
        return {"type": self.type, "id": self.id, "name": self.name}


def auto_trader_name(trader: AutoTrader) -> str:
    return f"{'Crypto' if trader.asset_class == 'crypto' else 'Stocks'} AI auto-trader"


class _MemoPrices:
    """Fetch each symbol's latest price once per snapshot.

    ``PaperBroker.get_account`` calls ``get_positions`` internally, so without
    this every tick would price each holding twice (two HTTP calls per symbol
    against a live market-data provider, every 3 seconds, per open screen).
    """

    def __init__(self, price_of: Callable[[str], float], prefill: dict[str, float] | None = None) -> None:
        self._price_of = price_of
        self._cache: dict[str, float] = {k: float(v) for k, v in (prefill or {}).items() if v and v > 0}

    def __call__(self, symbol: str) -> float:
        if symbol not in self._cache:
            self._cache[symbol] = float(self._price_of(symbol))
        return self._cache[symbol]


# --------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------
class PortfolioService:
    """Read model + cash-out for one user's brokerage account.

    ``broker`` can be injected (tests use an ``AlpacaBroker`` on an
    ``httpx.MockTransport``); otherwise it is resolved exactly like the
    trading code does, via ``brokers.broker_for_user``, so this screen always
    shows the same account the strategies trade in.
    """

    def __init__(self, db: Session, settings: Settings, user: User, broker: BrokerProvider | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self._broker = broker

    @property
    def broker(self) -> BrokerProvider:
        if self._broker is None:
            self._broker = broker_for_user(self.db, self.user, self.settings)
        return self._broker

    # -- account state ---------------------------------------------------------
    def _read_account(self) -> tuple[Account, list[Position], float | None]:
        """(account, positions, previous-close equity if the broker reports it)."""
        broker = self.broker
        if isinstance(broker, AlpacaBroker):
            # One raw call instead of ``get_account()`` because Alpaca's
            # ``last_equity`` (equity at the previous session's close) is the
            # broker's own day-change baseline and the Account dataclass
            # doesn't carry it. Same fields and parsing as AlpacaBroker.
            raw = broker._get("/v2/account")
            account = Account(float(raw["equity"]), float(raw["cash"]), float(raw["buying_power"]),
                              raw.get("currency", "USD"), raw.get("status", ""))
            last = raw.get("last_equity")
            return account, broker.get_positions(), float(last) if last not in (None, "") else None
        if isinstance(broker, PaperBroker):
            broker.price_of = _MemoPrices(broker.price_of, self._prefetch_prices(broker))
        positions = broker.get_positions()
        return broker.get_account(), positions, None

    def _prefetch_prices(self, broker: PaperBroker) -> dict[str, float]:
        """Batch-price the paper holdings with the market scanner when it exists.

        ``universe.service.UniverseService.latest_prices`` fetches many symbols
        per request (Builder A). It's optional: any failure, or the module not
        existing yet, falls back to per-symbol prices from the market data
        provider, which is what the paper broker uses anyway.
        """
        try:
            from ..trading.models import PaperAccount

            acct = self.db.get(PaperAccount, broker.user_id)
            symbols = sorted((acct.positions or {}).keys()) if acct else []
            if len(symbols) < 2:
                return {}
            from ..universe.service import UniverseService  # type: ignore[import-not-found]

            return dict(UniverseService(self.settings).latest_prices(symbols))
        except Exception:  # noqa: BLE001 - an optimisation only, never fatal
            return {}

    def net_deposits(self) -> float:
        """Completed deposits minus withdrawals (same rule as ``TradingService.record_equity``)."""
        rows = self.db.execute(
            select(Transfer.direction, func.coalesce(func.sum(Transfer.amount), 0.0))
            .where(Transfer.user_id == self.user.id, Transfer.status == "completed")
            .group_by(Transfer.direction)
        ).all()
        totals = {direction: float(total) for direction, total in rows}
        return totals.get("deposit", 0.0) - totals.get("withdraw", 0.0)

    def _day_baseline(self, now: datetime) -> EquitySnapshot | None:
        """Last snapshot before midnight New York time, else today's first one.

        Using the US session's calendar day (not UTC's) means "today" flips at
        the same moment for stocks and crypto, and matches what Alpaca reports.
        """
        midnight = _et_midnight_utc(now)
        base = select(EquitySnapshot).where(EquitySnapshot.user_id == self.user.id)
        prior = self.db.scalar(base.where(EquitySnapshot.created_at < midnight)
                               .order_by(EquitySnapshot.created_at.desc()).limit(1))
        if prior is not None:
            return prior
        return self.db.scalar(base.where(EquitySnapshot.created_at >= midnight)
                              .order_by(EquitySnapshot.created_at.asc()).limit(1))

    def _day_change(self, equity: float, last_equity: float | None, now: datetime) -> tuple[float, float]:
        if last_equity is not None and last_equity > 0:
            return equity - last_equity, _pct(equity - last_equity, last_equity)
        snap = self._day_baseline(now)
        if snap is None or snap.equity <= 0:
            return 0.0, 0.0
        # Shift the baseline by any money moved in/out since it was taken,
        # so deposits and withdrawals don't show up as gains or losses.
        baseline = snap.equity + (self.net_deposits() - snap.net_deposits)
        if baseline <= 0:
            return 0.0, 0.0
        return equity - baseline, _pct(equity - baseline, baseline)

    # -- attribution -------------------------------------------------------------
    def _last_cash_out_at(self) -> datetime | None:
        ts = self.db.scalar(select(func.max(OrderRecord.created_at)).where(
            OrderRecord.user_id == self.user.id, OrderRecord.reason == CASH_OUT_REASON))
        return _aware(ts) if ts is not None else None

    def managers_by_symbol(self) -> dict[str, list[Manager]]:
        """Every strategy's *claim* on each symbol (before capping to the broker).

        * Auto-traders keep an explicit ``holdings`` map ({symbol: qty}).
        * Practice strategies keep per-leg ``state``; a leg in ``holding`` owns
          its ``qty``.
        * The original prompt strategies have no holdings table, so their
          share is the net of their own non-failed orders since the user's
          last cash-out (which sold everything, so earlier orders no longer
          describe anything that's held).
        """
        claims: dict[str, list[Manager]] = {}

        def add(symbol: str, manager: Manager) -> None:
            if manager.qty > 1e-9:
                claims.setdefault(normalize_symbol(symbol), []).append(manager)

        for trader in self.db.scalars(select(AutoTrader).where(AutoTrader.user_id == self.user.id)):
            for symbol, qty in (trader.holdings or {}).items():
                add(symbol, Manager("auto", trader.id, auto_trader_name(trader), float(qty or 0.0)))

        for strat in self.db.scalars(select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id)):
            for symbol, leg in (strat.state or {}).items():
                if isinstance(leg, dict) and leg.get("status") == "holding":
                    add(symbol, Manager("practice", strat.id, strat.name, float(leg.get("qty") or 0.0)))

        legacy = {s.id: s.name for s in self.db.scalars(select(Strategy).where(Strategy.user_id == self.user.id))}
        if legacy:
            q = (select(OrderRecord.strategy_id, OrderRecord.symbol, OrderRecord.side, func.sum(OrderRecord.qty))
                 .where(OrderRecord.user_id == self.user.id, OrderRecord.strategy_id.in_(list(legacy)),
                        OrderRecord.status.not_in(sorted(_DEAD_STATUSES)))
                 .group_by(OrderRecord.strategy_id, OrderRecord.symbol, OrderRecord.side))
            cutoff = self._last_cash_out_at()
            if cutoff is not None:
                q = q.where(OrderRecord.created_at > cutoff)
            net: dict[tuple[str, str], float] = {}
            for sid, symbol, side, qty in self.db.execute(q):
                net[(sid, symbol)] = net.get((sid, symbol), 0.0) + (qty if side == "buy" else -qty)
            for (sid, symbol), qty in net.items():
                add(symbol, Manager("strategy", sid, legacy[sid], qty))
        return claims

    @staticmethod
    def _attribute(position_qty: float, claims: list[Manager]) -> list[Manager]:
        """Cap claims to what the broker really holds, biggest claim first.

        Ties go auto > practice > strategy (the newest, most precise records
        first). Claims on a short or flat position are dropped: no strategy
        here can short.
        """
        order = {"auto": 0, "practice": 1, "strategy": 2}
        remaining = max(position_qty, 0.0)
        out: list[Manager] = []
        for m in sorted(claims, key=lambda m: (-m.qty, order[m.type])):
            take = min(m.qty, remaining)
            if take > 1e-9:
                out.append(Manager(m.type, m.id, m.name, take))
                remaining -= take
        return out

    def strategy_names(self) -> dict[str, dict]:
        """strategy_id -> {type, id, name} for everything that can place orders."""
        names: dict[str, dict] = {}
        for t in self.db.scalars(select(AutoTrader).where(AutoTrader.user_id == self.user.id)):
            names[t.id] = {"type": "auto", "id": t.id, "name": auto_trader_name(t)}
        for p in self.db.scalars(select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id)):
            names[p.id] = {"type": "practice", "id": p.id, "name": p.name}
        for s in self.db.scalars(select(Strategy).where(Strategy.user_id == self.user.id)):
            names[s.id] = {"type": "strategy", "id": s.id, "name": s.name}
        return names

    def running(self) -> list[dict]:
        """Every auto-trader / practice strategy / legacy strategy that is active right now."""
        out: list[dict] = []
        for t in self.db.scalars(select(AutoTrader).where(AutoTrader.user_id == self.user.id,
                                                          AutoTrader.status == "active")):
            out.append({"type": "auto", "id": t.id, "name": auto_trader_name(t), "asset_class": t.asset_class})
        for p in self.db.scalars(select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id,
                                                                PracticeStrategy.status == "active")):
            out.append({"type": "practice", "id": p.id, "name": p.name, "asset_class": p.asset_class})
        for s in self.db.scalars(select(Strategy).where(Strategy.user_id == self.user.id, Strategy.status == "active")):
            out.append({"type": "strategy", "id": s.id, "name": s.name, "asset_class": None})
        return out

    # -- summary -------------------------------------------------------------------
    @staticmethod
    def _position_out(p: Position, managers: list[Manager]) -> dict:
        asset_class = position_asset_class(p.symbol)
        multiplier = OPTION_MULTIPLIER if asset_class == "options" else 1
        price = p.market_value / (p.qty * multiplier) if p.qty else 0.0
        cost = abs(p.qty) * p.avg_price * multiplier
        managed_qty = sum(m.qty for m in managers)
        return {
            "symbol": p.symbol, "asset_class": asset_class, "qty": round(p.qty, 6),
            "avg_price": round(p.avg_price, 6), "price": round(price, 6),
            "market_value": _money(p.market_value), "unrealized_pl": _money(p.unrealized_pl),
            "unrealized_pl_pct": _pct(p.unrealized_pl, cost),
            # The biggest holder; ``managers`` lists every holder and its share
            # (e.g. 10 shares by the auto-trader, 5 bought by the user).
            "managed_by": managers[0].ref() if managers else None,
            "managers": [{**m.ref(), "qty": round(m.qty, 6)} for m in managers],
            "unmanaged_qty": round(max(p.qty - managed_qty, 0.0), 6) if p.qty > 0 else round(p.qty, 6),
        }

    def summary(self, record_snapshot: bool = True, now: datetime | None = None) -> dict:
        """Account totals plus every position, attributed to its strategy.

        Also records an equity point (at most once a minute) so the history
        chart fills in while the user is looking at their portfolio.
        """
        now = _aware(now or utcnow())
        account, positions, last_equity = self._read_account()
        claims = self.managers_by_symbol()
        rows = [self._position_out(p, self._attribute(p.qty, claims.get(normalize_symbol(p.symbol), [])))
                for p in positions]
        rows.sort(key=lambda r: -abs(r["market_value"]))
        day_change, day_change_pct = self._day_change(account.equity, last_equity, now)
        if record_snapshot:
            self.maybe_record_snapshot(account.equity, now)
        running = self.running()
        broker = self.broker
        return {
            "broker": broker.name, "is_paper": broker.is_paper, "as_of": now.isoformat(),
            "equity": _money(account.equity), "cash": _money(account.cash),
            "buying_power": _money(account.buying_power),
            "invested": _money(sum(p.market_value for p in positions)),
            "unrealized_pl": _money(sum(p.unrealized_pl for p in positions)),
            "day_change": _money(day_change), "day_change_pct": day_change_pct,
            "positions": rows,
            "strategies_running": len(running), "running": running,
            "market_open": us_market_open(now),
        }

    # -- equity snapshots & history -----------------------------------------------
    def maybe_record_snapshot(self, equity: float, now: datetime | None = None) -> bool:
        """Write an ``EquitySnapshot`` unless one was written in the last minute."""
        now = _aware(now or utcnow())
        last = self.db.scalar(select(func.max(EquitySnapshot.created_at)).where(EquitySnapshot.user_id == self.user.id))
        if last is not None and now - _aware(last) < SNAPSHOT_EVERY:
            return False
        self.db.add(EquitySnapshot(user_id=self.user.id, equity=float(equity), net_deposits=self.net_deposits(),
                                   created_at=now))
        # Thin old minute points roughly once an hour (first point of a new hour).
        if last is None or _aware(last).replace(minute=0, second=0, microsecond=0) != now.replace(
                minute=0, second=0, microsecond=0):
            self._thin_snapshots(now)
        self.db.flush()
        return True

    def _thin_snapshots(self, now: datetime) -> int:
        """Keep one point per hour (its last and its highest) once a day is a week old.

        Bounded work: only the one-day slice that just crossed the 7-day line
        (at most ~1,440 rows) is examined each time.
        """
        hi, lo = now - THIN_AFTER, now - THIN_AFTER - timedelta(days=1)
        snaps = list(self.db.scalars(select(EquitySnapshot).where(
            EquitySnapshot.user_id == self.user.id, EquitySnapshot.created_at >= lo,
            EquitySnapshot.created_at < hi).order_by(EquitySnapshot.created_at)))
        by_hour: dict[datetime, list[EquitySnapshot]] = {}
        for s in snaps:
            by_hour.setdefault(_aware(s.created_at).replace(minute=0, second=0, microsecond=0), []).append(s)
        doomed: list[str] = []
        for group in by_hour.values():
            keep = {group[-1].id, max(group, key=lambda s: s.equity).id}
            doomed.extend(s.id for s in group if s.id not in keep)
        if doomed:
            self.db.execute(delete(EquitySnapshot).where(EquitySnapshot.id.in_(doomed)))
        return len(doomed)

    def history(self, range_: str = "1D", now: datetime | None = None) -> dict:
        """Equity over time for the chart: Alpaca's own history, else our snapshots."""
        if range_ not in _RANGE_SPAN:
            raise ValueError(f"range must be one of {', '.join(_RANGE_SPAN)}")
        now = _aware(now or utcnow())
        if isinstance(self.broker, AlpacaBroker):
            try:
                return self._alpaca_history(range_)
            except (BrokerError, KeyError, TypeError, ValueError) as exc:
                log.warning("alpaca portfolio history failed, using snapshots: %s", exc)
        return self._snapshot_history(range_, now)

    def _snapshot_history(self, range_: str, now: datetime) -> dict:
        q = select(EquitySnapshot).where(EquitySnapshot.user_id == self.user.id)
        span = _RANGE_SPAN[range_]
        if span is not None:
            q = q.where(EquitySnapshot.created_at >= now - span)
        bucket = _RANGE_BUCKET_SECONDS[range_]
        # Last snapshot per time bucket: a few hundred points regardless of
        # how many minute-level rows exist.
        last_in_bucket: dict[int, EquitySnapshot] = {}
        for s in self.db.scalars(q.order_by(EquitySnapshot.created_at)):
            last_in_bucket[int(_aware(s.created_at).timestamp()) // bucket] = s
        snaps = [last_in_bucket[k] for k in sorted(last_in_bucket)]
        points = [{"t": _iso(s.created_at), "equity": _money(s.equity)} for s in snaps]
        if not snaps:
            return {"range": range_, "source": "snapshots", "points": [], "start_equity": None, "end_equity": None,
                    "change": 0.0, "change_pct": 0.0}
        first, last = snaps[0], snaps[-1]
        # Net of deposits/withdrawals made inside the range.
        start = first.equity + (last.net_deposits - first.net_deposits)
        change = last.equity - start
        return {"range": range_, "source": "snapshots", "points": points, "start_equity": _money(first.equity),
                "end_equity": _money(last.equity), "change": _money(change), "change_pct": _pct(change, start)}

    def _alpaca_history(self, range_: str) -> dict:
        broker = self.broker
        assert isinstance(broker, AlpacaBroker)
        raw = broker._get(f"/v2/account/portfolio/history?{urlencode(_ALPACA_HISTORY[range_])}")
        points = []
        for ts, eq in zip(raw.get("timestamp") or [], raw.get("equity") or [], strict=False):
            # Alpaca pads periods before the account existed with null/0.
            if eq is None or (not points and float(eq) <= 0):
                continue
            points.append({"t": datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(), "equity": _money(eq)})
        if not points:
            return {"range": range_, "source": "alpaca", "points": [], "start_equity": None, "end_equity": None,
                    "change": 0.0, "change_pct": 0.0}
        start, end = points[0]["equity"], points[-1]["equity"]
        return {"range": range_, "source": "alpaca", "points": points, "start_equity": start, "end_equity": end,
                "change": _money(end - start), "change_pct": _pct(end - start, start)}

    # -- activity ----------------------------------------------------------------------
    @staticmethod
    def order_out(o: OrderRecord, names: dict[str, dict]) -> dict:
        asset_class = position_asset_class(o.symbol)
        multiplier = OPTION_MULTIPLIER if asset_class == "options" else 1
        return {
            "id": o.id, "symbol": o.symbol, "asset_class": asset_class, "side": o.side, "qty": round(o.qty, 6),
            "notional": _money(o.notional), "price": round(o.notional / (o.qty * multiplier), 6) if o.qty else None,
            "status": o.status, "reason": o.reason, "broker": o.broker, "broker_order_id": o.broker_order_id,
            "created_at": _iso(o.created_at),
            "strategy": names.get(o.strategy_id) if o.strategy_id else None,
            "cash_out": o.reason == CASH_OUT_REASON,
        }

    def activity(self, limit: int = 50) -> list[dict]:
        """The user's orders, newest first, each labelled with the strategy that placed it."""
        rows = self.db.scalars(select(OrderRecord).where(OrderRecord.user_id == self.user.id)
                               .order_by(OrderRecord.created_at.desc(), OrderRecord.id.desc()).limit(limit))
        names = self.strategy_names()
        return [self.order_out(o, names) for o in rows]

    def orders_since(self, since: datetime, exclude: Iterable[str] = ()) -> list[OrderRecord]:
        """Orders created at/after ``since`` (oldest first), minus ones already sent."""
        skip = set(exclude)
        rows = self.db.scalars(select(OrderRecord).where(OrderRecord.user_id == self.user.id,
                                                         OrderRecord.created_at >= _aware(since))
                               .order_by(OrderRecord.created_at, OrderRecord.id))
        return [o for o in rows if o.id not in skip]

    # -- cash out ----------------------------------------------------------------------
    def _pause_everything(self) -> dict[str, int]:
        """Stop every strategy from trading before selling, so none buys back in."""
        paused = {"auto": 0, "practice": 0, "strategy": 0}
        now = utcnow()
        for t in self.db.scalars(select(AutoTrader).where(AutoTrader.user_id == self.user.id,
                                                          AutoTrader.status == "active")):
            t.status = "paused"
            paused["auto"] += 1
        for p in self.db.scalars(select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id,
                                                                PracticeStrategy.status == "active")):
            p.status, p.updated_at = "paused", now
            paused["practice"] += 1
        for s in self.db.scalars(select(Strategy).where(Strategy.user_id == self.user.id, Strategy.status == "active")):
            s.status = "paused"
            paused["strategy"] += 1
        self.db.flush()
        return paused

    def _release_holdings(self, sold: dict[str, float]) -> None:
        """Strategies no longer own what cash-out sold (symbol -> sell price).

        Without this a resumed auto-trader would think it still held the
        shares and diff against phantom holdings, and a practice leg would
        still be "holding". Practice legs record the exit like any other sell,
        with ``exit_reason = "cash out"``.
        """
        if not sold:
            return
        today = utcnow().date().isoformat()
        for t in self.db.scalars(select(AutoTrader).where(AutoTrader.user_id == self.user.id)):
            holdings = {s: q for s, q in (t.holdings or {}).items() if normalize_symbol(s) not in sold}
            if holdings != (t.holdings or {}):
                t.holdings = holdings  # reassign: SQLAlchemy only sees JSON changes on assignment
        for p in self.db.scalars(select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id)):
            state = dict(p.state or {})
            changed = False
            for symbol, leg in state.items():
                key = normalize_symbol(symbol)
                if isinstance(leg, dict) and leg.get("status") == "holding" and key in sold:
                    state[symbol] = {**leg, "status": "sold", "exit_price": sold[key], "exit_date": today,
                                     "exit_reason": CASH_OUT_REASON}
                    changed = True
            if changed:
                p.state, p.updated_at = state, utcnow()

    def _record(self, symbol: str, side: str, qty: float, price: float, status: str,
                broker_order_id: str | None = None, error: str | None = None) -> OrderRecord:
        multiplier = OPTION_MULTIPLIER if position_asset_class(symbol) == "options" else 1
        rec = OrderRecord(user_id=self.user.id, strategy_id=None, broker=self.broker.name, symbol=symbol, side=side,
                          qty=abs(qty), notional=abs(qty) * price * multiplier, status=status,
                          reason=CASH_OUT_REASON if error is None else f"{CASH_OUT_REASON} failed: {error}",
                          broker_order_id=broker_order_id)
        self.db.add(rec)
        return rec

    def _liquidate_generic(self, positions: list[Position]) -> list[OrderRecord]:
        """One market order per position: sells first (frees cash), then buy-to-cover shorts."""
        records: list[OrderRecord] = []
        for p in sorted((p for p in positions if abs(p.qty) > 1e-12), key=lambda p: p.qty < 0):
            side = "sell" if p.qty > 0 else "buy"
            multiplier = OPTION_MULTIPLIER if position_asset_class(p.symbol) == "options" else 1
            price = abs(p.market_value / (p.qty * multiplier))
            try:
                res = self.broker.submit_order(OrderRequest(p.symbol, abs(p.qty), side))
                records.append(self._record(p.symbol, side, p.qty, res.filled_avg_price or price, res.status, res.id))
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the rest
                log.warning("cash out: %s %s failed: %s", side, p.symbol, exc)
                records.append(self._record(p.symbol, side, p.qty, price, "error", error=str(exc)))
        return records

    def _liquidate_alpaca(self, positions: list[Position]) -> list[OrderRecord]:
        """Alpaca's own "close all positions" endpoint.

        ``DELETE /v2/positions?cancel_orders=true`` cancels open orders first
        (so a pending buy can't fill after we've sold) and closes every
        position, including option spreads, in the order Alpaca needs to keep
        the account within its options level, which leg-by-leg orders from
        us can't guarantee. https://docs.alpaca.markets/reference/deleteallopenpositions-1
        """
        broker = self.broker
        assert isinstance(broker, AlpacaBroker)
        prices = {}
        for p in positions:
            mult = OPTION_MULTIPLIER if position_asset_class(p.symbol) == "options" else 1
            prices[p.symbol] = abs(p.market_value / (p.qty * mult)) if p.qty else 0.0
        resp = broker._client.request("DELETE", "/v2/positions", params={"cancel_orders": "true"})
        if resp.status_code >= 400:
            raise BrokerError(f"Alpaca {resp.status_code}: {resp.text[:200]}")
        records: list[OrderRecord] = []
        for item in resp.json() or []:
            symbol = _from_alpaca_symbol(str(item.get("symbol", "")))
            body = item.get("body") or {}
            held = next((p for p in positions if p.symbol == symbol), None)
            qty = float(body.get("qty") or (abs(held.qty) if held else 0.0))
            side = body.get("side") or ("buy" if held and held.qty < 0 else "sell")
            price = float(body.get("filled_avg_price") or prices.get(symbol, 0.0))
            if int(item.get("status", 500)) < 300 and body.get("id"):
                records.append(self._record(symbol, side, qty, price, str(body.get("status", "accepted")), body["id"]))
            else:
                records.append(self._record(symbol, side, qty, price, "error",
                                            error=str(body.get("message") or item.get("status"))))
        return records

    def cash_out(self, now: datetime | None = None) -> dict:
        """Pause every strategy, then sell every position at market.

        Returns ``{orders, message, paused, cash, equity, blocked}``. Money then
        sits as cash in the brokerage account; moving it to a bank is the
        separate ``/banking/transfers`` step (we never custody funds).

        Kill switches: the operator's global ``TRADING_KILL_SWITCH`` and an
        admin's per-user halt mean "send no orders at all", typically because
        prices or a broker are misbehaving, and a market order into a broken
        feed is exactly the wrong thing. They're the only checks honoured;
        strategies are still paused so nothing trades once the halt lifts.
        """
        now = _aware(now or utcnow())
        paused = self._pause_everything()
        n_paused = sum(paused.values())
        account, positions, _ = self._read_account()
        names = self.strategy_names()
        open_positions = [p for p in positions if abs(p.qty) > 1e-12]

        if self.settings.trading_kill_switch or self.user.trading_halted:
            why = ("trading is halted platform-wide" if self.settings.trading_kill_switch
                   else "trading is halted on this account")
            return {"orders": [], "blocked": True, "paused": paused, "cash": _money(account.cash),
                    "equity": _money(account.equity),
                    "message": (f"Paused {n_paused} strateg{'y' if n_paused == 1 else 'ies'}, but no orders were sent "
                                f"because {why}. Nothing will trade until it's lifted; you can also sell directly "
                                f"at your broker.")}

        if not open_positions:
            records: list[OrderRecord] = []
        elif isinstance(self.broker, AlpacaBroker):
            records = self._liquidate_alpaca(open_positions)
        else:
            records = self._liquidate_generic(open_positions)
        self.db.flush()

        ok = [r for r in records if r.status not in _DEAD_STATUSES]
        self._release_holdings({normalize_symbol(r.symbol): (r.notional / r.qty if r.qty else 0.0) for r in ok})
        self.db.flush()

        after, _, _ = self._read_account()
        self.maybe_record_snapshot(after.equity, now)
        failed = len(records) - len(ok)
        where = "paper account" if self.broker.is_paper else "brokerage account"
        parts = [f"Paused {n_paused} strateg{'y' if n_paused == 1 else 'ies'}."]
        if not open_positions:
            parts.append("You had no open positions, so there was nothing to sell.")
        else:
            parts.append(f"Placed {len(ok)} market order{'s' if len(ok) != 1 else ''} to close every position.")
            # The built-in paper broker fills instantly at any hour; a real
            # broker (Alpaca paper included) queues stock/option market
            # orders until the session opens.
            stock_orders = any(position_asset_class(r.symbol) != "crypto" for r in ok)
            if stock_orders and not isinstance(self.broker, PaperBroker) and not us_market_open(now):
                parts.append("The US stock market is closed, so stock and option orders fill at the next open.")
        if failed:
            parts.append(f"{failed} order{'s' if failed != 1 else ''} failed - see the activity list and sell those "
                         f"at your broker.")
        parts.append(f"Cash in your {where}: ${after.cash:,.2f}. To move money to your bank, use Transfers.")
        return {"orders": [self.order_out(r, names) for r in records], "blocked": False, "paused": paused,
                "cash": _money(after.cash), "equity": _money(after.equity), "message": " ".join(parts)}


# --------------------------------------------------------------------------
# Live stream
# --------------------------------------------------------------------------
BrokerFactory = Callable[[Session, User, Settings], BrokerProvider]


@dataclass
class StreamCursor:
    """What the stream has already told this client about."""

    since: datetime
    seen: dict[str, datetime]

    def advance(self, orders: list[OrderRecord]) -> None:
        for o in orders:
            self.seen[o.id] = _aware(o.created_at)
        if self.seen:
            # Keep a small overlap window (orders committed slightly out of
            # timestamp order still get sent once), and forget older ids so
            # the set doesn't grow for the life of a long-open screen.
            self.since = max(self.since, max(self.seen.values()) - timedelta(seconds=10))
            self.seen = {k: v for k, v in self.seen.items() if v >= self.since}


def tick_events(settings: Settings, user_id: str, cursor: StreamCursor,
                broker_factory: BrokerFactory | None = None, now: datetime | None = None) -> list[dict]:
    """One stream step in its own DB session: new orders, then a fresh tick.

    Activity comes first so a client sees "bought 3 AAPL" just before the
    tick in which AAPL appears in the positions list.
    """
    with session_scope() as db:
        user = db.get(User, user_id)
        if user is None:
            return [{"type": "error", "message": "Account no longer exists", "fatal": True}]
        broker = broker_factory(db, user, settings) if broker_factory else None
        svc = PortfolioService(db, settings, user, broker=broker)
        events: list[dict] = []
        new = svc.orders_since(cursor.since, cursor.seen)
        if new:
            names = svc.strategy_names()
            events.extend({"type": "activity", "order": svc.order_out(o, names)} for o in new)
            cursor.advance(new)
        try:
            summary = svc.summary(record_snapshot=True, now=now)
            events.append({"type": "tick", "ts": summary["as_of"], **summary})
        except Exception as exc:  # noqa: BLE001 - a broker hiccup shouldn't end the stream
            log.warning("portfolio tick failed for %s: %s", user_id, exc)
            events.append({"type": "error", "message": f"Couldn't reach your broker: {exc}", "fatal": False})
        return events


async def stream_events(settings: Settings, user_id: str, interval: float = STREAM_INTERVAL_SECONDS,
                        max_ticks: int | None = None, broker_factory: BrokerFactory | None = None,
                        since: datetime | None = None) -> AsyncIterator[str]:
    """SSE body for ``GET /portfolio/stream``: a tick every ``interval`` seconds.

    Each step runs in a worker thread (broker and DB calls are blocking), so
    many open screens don't stall the event loop. Starlette cancels this
    generator when the client disconnects. ``max_ticks`` bounds the stream
    (tests, and clients that prefer to reconnect periodically).
    """
    cursor = StreamCursor(since=_aware(since or utcnow()), seen={})
    ticks = 0
    while True:
        events = await asyncio.to_thread(tick_events, settings, user_id, cursor, broker_factory)
        for event in events:
            yield sse(event)
        ticks += 1
        if any(e.get("fatal") for e in events) or (max_ticks is not None and ticks >= max_ticks):
            return
        await _sleep(interval)
