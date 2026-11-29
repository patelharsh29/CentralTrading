"""Broker interface (non-custodial).

Users keep their money at their own broker. We hold scoped API
credentials (encrypted) and send orders on their behalf. That is very
different, legally and operationally, from pooling client funds, and it is
the posture the platform starts from.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class BrokerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Account:
    equity: float
    cash: float
    buying_power: float
    currency: str = "USD"
    status: str = "ACTIVE"


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: float
    avg_price: float
    market_value: float
    unrealized_pl: float


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    qty: float  # always positive; side says direction
    side: str  # buy | sell


@dataclass(frozen=True)
class OrderResult:
    id: str
    status: str
    filled_qty: float = 0.0
    filled_avg_price: float | None = None


class BrokerProvider(ABC):
    name = "base"
    is_paper = True

    @abstractmethod
    def get_account(self) -> Account: ...

    @abstractmethod
    def get_positions(self) -> list[Position]: ...

    @abstractmethod
    def submit_order(self, order: OrderRequest) -> OrderResult: ...
