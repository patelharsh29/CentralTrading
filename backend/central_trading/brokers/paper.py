"""Built-in paper broker: a simulated account per user, stored in our DB.

Fills market orders immediately at the latest price plus slippage, so a
brand-new user can deploy a strategy and watch positions move without
opening a brokerage account first.
"""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy.orm import Session

from ..trading.models import PaperAccount
from .base import Account, BrokerError, BrokerProvider, OrderRequest, OrderResult, Position

SLIPPAGE = 0.0005  # 5 bps


class PaperBroker(BrokerProvider):
    name = "paper"
    is_paper = True

    def __init__(self, db: Session, user_id: str, price_of: Callable[[str], float]) -> None:
        self.db, self.user_id, self.price_of = db, user_id, price_of

    def _account(self) -> PaperAccount:
        acct = self.db.get(PaperAccount, self.user_id)
        if acct is None:
            # A new user's first page load fires several requests at once (summary,
            # live stream, activity), and each may get here. A plain INSERT lets the
            # second one fail on the unique user_id; ON CONFLICT DO NOTHING makes
            # creation idempotent, then everyone reads the single row.
            dialect = self.db.get_bind().dialect.name
            if dialect == "postgresql":
                from sqlalchemy.dialects.postgresql import insert
            else:
                from sqlalchemy.dialects.sqlite import insert
            self.db.execute(insert(PaperAccount)
                            .values(user_id=self.user_id, cash=100_000.0, positions={})
                            .on_conflict_do_nothing(index_elements=["user_id"]))
            acct = self.db.get(PaperAccount, self.user_id)
        return acct

    def get_positions(self) -> list[Position]:
        out = []
        for symbol, p in (self._account().positions or {}).items():
            price = self.price_of(symbol)
            out.append(Position(symbol, p["qty"], p["avg_price"], p["qty"] * price, p["qty"] * (price - p["avg_price"])))
        return out

    def get_account(self) -> Account:
        acct = self._account()
        equity = acct.cash + sum(p.market_value for p in self.get_positions())
        return Account(equity=equity, cash=acct.cash, buying_power=max(acct.cash, 0.0))

    def adjust_cash(self, amount: float) -> None:
        """Deposits/withdrawals into the simulated brokerage account."""
        acct = self._account()
        if acct.cash + amount < 0:
            raise BrokerError("Insufficient cash for withdrawal")
        acct.cash += amount

    def submit_order(self, order: OrderRequest) -> OrderResult:
        acct = self._account()
        price = self.price_of(order.symbol) * (1 + SLIPPAGE if order.side == "buy" else 1 - SLIPPAGE)
        positions = dict(acct.positions or {})
        held = positions.get(order.symbol, {"qty": 0.0, "avg_price": 0.0})
        signed = order.qty if order.side == "buy" else -order.qty
        if order.side == "buy" and order.qty * price > acct.cash + 1e-6:
            raise BrokerError("Insufficient buying power")
        if order.side == "sell" and order.qty > held["qty"] + 1e-9:
            raise BrokerError("Paper accounts can't short")
        new_qty = held["qty"] + signed
        if order.side == "buy":
            held["avg_price"] = (held["avg_price"] * held["qty"] + price * order.qty) / new_qty
        held["qty"] = new_qty
        if abs(new_qty) < 1e-9:
            positions.pop(order.symbol, None)
        else:
            positions[order.symbol] = held
        acct.positions = positions  # reassign so SQLAlchemy sees the JSON change
        acct.cash -= signed * price
        return OrderResult(f"paper-{order.symbol}-{order.side}", "filled", order.qty, price)
