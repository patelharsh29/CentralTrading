"""Practice strategies: create, backtest, run and edit the user's own plans.

The flow a user sees:

    describe the plan --compile--> readback (+ what couldn't be done, + assumptions)
        --create--> draft --backtest--> "how it would have played out"
        --start--> active (checked every few minutes) --pause/edit--> ... --> finished

Everything that can run goes through ``compiler.finalize_program`` first
(validation, explicit defaults, symbol check, code-written readback), and
execution goes through ``live.run_practice`` (risk checks, broker,
OrderRecords). This module is the thin glue the router and other services
(strategy chat, portfolio) use.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.service import AccountError
from ..accounts.tiers import get_tier
from ..config import Settings
from ..ingestion.service import IngestionService
from ..trading.models import OrderRecord
from .compiler import compile_detailed, finalize_program
from .live import LiveSource, market_open, run_practice
from .models import PracticeStrategy
from .program import Program
from .program_schema import program_from_llm
from .simulator import simulate

log = logging.getLogger(__name__)
MAX_ORDERS_SHOWN = 100


def strategy_json(s: PracticeStrategy) -> dict:
    """The strategy object every client reads (see the v2 spec)."""
    return {"id": s.id, "name": s.name, "asset_class": s.asset_class, "instructions": s.instructions,
            "program": s.program, "status": s.status, "state": s.state or {}, "backtest": s.backtest,
            "created_at": s.created_at, "last_run_at": s.last_run_at}


def order_json(o: OrderRecord) -> dict:
    return {"id": o.id, "symbol": o.symbol, "side": o.side, "qty": o.qty, "notional": round(o.notional, 2),
            "status": o.status, "reason": o.reason, "broker": o.broker, "created_at": o.created_at}


def reconcile_state(state: dict | None, program: Program) -> tuple[dict, list[str]]:
    """Keep live state for symbols still in the program; report positions the plan stops managing.

    Used when a program is edited (here and by strategy chat). A leg already
    holding keeps its entry price and high-water mark, so its new exits apply
    to the position it already has.
    """
    keep = {leg.symbol for leg in program.legs}
    out, notes = {}, []
    for symbol, st in (state or {}).items():
        if symbol in keep:
            out[symbol] = st
        elif st.get("status") == "holding":
            notes.append(f"{symbol} is still in your account; this plan no longer manages it.")
    return out, notes


def program_from_user(raw: dict, asset_class: str, ingestion: LiveSource | None) -> Program:
    """A program sent by a client (edited readback screen, chat proposal), fully re-validated."""
    if not isinstance(raw, dict):
        raise ValueError("program must be an object")
    data = {k: v for k, v in raw.items() if k != "asset_class"}
    try:
        program = program_from_llm(data, asset_class)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        raise ValueError(f"Invalid program: {exc}") from None
    return finalize_program(program, ingestion=ingestion)


class PracticeService:
    def __init__(self, db: Session, settings: Settings, user: User, ingestion: LiveSource | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self._ingestion = ingestion

    @property
    def ingestion(self) -> LiveSource:
        if self._ingestion is None:
            self._ingestion = IngestionService(self.settings)
        return self._ingestion

    def _check_asset_class(self, asset_class: str) -> None:
        if asset_class == "crypto" and not self.settings.flag_crypto_trading:
            raise AccountError("Crypto trading is coming soon", 403)

    # -- compile / create -----------------------------------------------------
    def compile(self, instructions: str, asset_class: str) -> dict:
        self._check_asset_class(asset_class)
        result = compile_detailed(instructions, asset_class, self.settings, self.ingestion)
        p = result.program
        return {"program": p.model_dump(), "readback": p.readback, "unsupported": p.unsupported,
                "assumptions": p.assumptions, "compiler": result.compiler}

    def create(self, instructions: str, asset_class: str, name: str | None = None,
               program: dict | None = None) -> PracticeStrategy:
        self._check_asset_class(asset_class)
        tier = get_tier(self.user.tier)
        count = self.db.scalar(select(func.count()).select_from(PracticeStrategy)
                               .where(PracticeStrategy.user_id == self.user.id)) or 0
        if tier.max_strategies is not None and count >= tier.max_strategies and not self.user.is_master:
            raise AccountError(f"The {tier.name} plan includes {tier.max_strategies} practice strateg"
                               f"{'y' if tier.max_strategies == 1 else 'ies'} - upgrade for more", 403)
        # A program the user already reviewed (from /compile, maybe edited) is used as is,
        # after re-validation; otherwise compile the words now.
        if program is not None:
            prog = program_from_user(program, asset_class, self.ingestion)
        else:
            prog = compile_detailed(instructions, asset_class, self.settings, self.ingestion).program
        symbols = [leg.symbol for leg in prog.legs]
        default_name = ", ".join(symbols[:3]) + (f" +{len(symbols) - 3}" if len(symbols) > 3 else "") + " plan"
        s = PracticeStrategy(user_id=self.user.id, asset_class=asset_class, name=(name or default_name)[:120],
                             instructions=instructions, program=prog.model_dump(), status="draft", state={})
        self.db.add(s)
        self.db.flush()
        return s

    # -- read ---------------------------------------------------------------
    def get(self, strategy_id: str) -> PracticeStrategy:
        s = self.db.get(PracticeStrategy, strategy_id)
        if s is None or s.user_id != self.user.id:
            raise LookupError("Practice strategy not found")
        return s

    def list(self, asset_class: str | None = None) -> list[PracticeStrategy]:
        q = select(PracticeStrategy).where(PracticeStrategy.user_id == self.user.id)
        if asset_class:
            q = q.where(PracticeStrategy.asset_class == asset_class)
        return list(self.db.scalars(q.order_by(PracticeStrategy.created_at.desc())))

    def orders(self, s: PracticeStrategy) -> list[OrderRecord]:
        return list(self.db.scalars(select(OrderRecord).where(OrderRecord.strategy_id == s.id)
                                    .order_by(OrderRecord.created_at.desc()).limit(MAX_ORDERS_SHOWN)))

    def detail(self, s: PracticeStrategy) -> dict:
        """Strategy + its orders + a live view of each leg (price, value, P&L) for the UI."""
        legs, invested, value, realized = [], 0.0, 0.0, 0.0
        for symbol, st in (s.state or {}).items():
            realized += float(st.get("realized_pnl") or 0.0)
            row = {"symbol": symbol, "status": st.get("status"), "qty": st.get("qty", 0.0),
                   "entry_price": st.get("entry_price"), "realized_pnl": st.get("realized_pnl", 0.0),
                   "exit_reason": st.get("exit_reason"), "last_error": st.get("last_error")}
            if st.get("status") == "holding" and st.get("qty"):
                try:
                    price = float(self.ingestion.market_data.get_latest_price(symbol))
                except Exception:  # show the last price we saw rather than failing the page
                    price = float(st.get("last_price") or st["entry_price"])
                cost, now_value = st["qty"] * st["entry_price"], st["qty"] * price
                invested, value = invested + cost, value + now_value
                row.update(price=round(price, 6), value=round(now_value, 2), unrealized_pnl=round(now_value - cost, 2),
                           unrealized_pnl_pct=round((price / st["entry_price"] - 1) * 100, 2))
            legs.append(row)
        return {**strategy_json(s), "orders": [order_json(o) for o in self.orders(s)], "legs": legs,
                "totals": {"invested": round(invested, 2), "value": round(value, 2),
                           "unrealized_pnl": round(value - invested, 2), "realized_pnl": round(realized, 2)}}

    # -- actions ----------------------------------------------------------------
    def backtest(self, s: PracticeStrategy, years: int = 3) -> dict:
        if not 1 <= years <= 5:
            raise ValueError("years must be between 1 and 5")
        end = datetime.now(timezone.utc)
        result = simulate(Program.model_validate(s.program), end - timedelta(days=round(365.25 * years)), end,
                          self.ingestion)
        result["years"] = years
        s.backtest = result
        s.updated_at = end
        return result

    def start(self, s: PracticeStrategy) -> tuple[list[OrderRecord], str]:
        """Activate and, if the market is open, run the first check right away."""
        self._check_asset_class(s.asset_class)
        if s.status == "finished":
            s.state = {}  # starting a finished plan runs it again from the beginning
        s.status = "active"
        now = datetime.now(timezone.utc)
        if not market_open(s.asset_class, now):
            self.db.flush()
            return [], "The US stock market is closed. Your plan is active and will be checked as soon as it opens."
        records = run_practice(self.db, self.settings, self.user, s, ingestion=self.ingestion, now=now)
        if records:
            msg = f"Plan started: {len(records)} order(s) placed on the first check."
        else:
            msg = "Plan started. Nothing to do yet; it is checked every few minutes and acts when its rules are met."
        if s.status == "finished":
            msg += " All legs are done, so the plan is finished."
        return records, msg

    def pause(self, s: PracticeStrategy) -> PracticeStrategy:
        if s.status == "active":
            s.status = "paused"
        return s

    def update_program(self, s: PracticeStrategy, raw: dict) -> tuple[PracticeStrategy, list[str]]:
        program = program_from_user(raw, s.asset_class, self.ingestion)
        state, notes = reconcile_state(s.state, program)
        s.program, s.state = program.model_dump(), state
        s.backtest = None  # the old backtest described the old rules
        s.updated_at = datetime.now(timezone.utc)
        if s.status == "finished":
            s.status = "paused"  # edited plans can be started again
        return s, notes

    def delete(self, s: PracticeStrategy) -> None:
        self.db.delete(s)
