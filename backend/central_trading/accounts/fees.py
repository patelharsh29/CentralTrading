"""Performance fees with a high-water mark.

How it works (standard in hedge funds and managed accounts): a fee is
charged only on *new* profit above the highest net value previously
reached, so a client never pays twice for recovering the same losses.
Deposits and withdrawals are not profit, so we track equity *net of
cumulative flows*:

    adjusted_t = equity_t - net_deposits_t
    fee_t      = rate * max(0, adjusted_t - hwm)
    hwm        = max(hwm, adjusted_t)

The rate is 5% by default. The master user can set a lower custom rate for
VIP accounts, and the master's own account pays nothing.

**This is legally gated.** Charging other people a share of trading profits
is regulated activity (OSC/CIRO in Canada, SEC/FINRA in the US), and US
performance fees are generally restricted to "qualified clients". The
calculation runs and is shown as a *preview*. Nothing is charged unless
``FLAG_PERFORMANCE_FEE`` is on, and that flag should stay off until
securities counsel signs off.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..config import Settings
from .models import User


def effective_fee_pct(user: User, settings: Settings) -> float:
    if user.is_master:
        return 0.0
    if user.fee_override_pct is not None:
        return float(user.fee_override_pct)
    return settings.default_performance_fee_pct


@dataclass(frozen=True)
class FeeResult:
    fee: float
    profit_above_hwm: float
    new_hwm: float


def performance_fee(equity_series: Sequence[tuple[float, float]], rate_pct: float, hwm: float | None = None) -> FeeResult:
    """equity_series: [(equity, cumulative_net_deposits), ...] in time order."""
    total_fee = total_profit = 0.0
    for equity, net_deposits in equity_series:
        adjusted = equity - net_deposits
        if hwm is None:
            hwm = adjusted  # first observation sets the mark; no fee on initial capital
            continue
        if adjusted > hwm:
            profit = adjusted - hwm
            total_profit += profit
            total_fee += profit * rate_pct / 100.0
            hwm = adjusted
    return FeeResult(round(total_fee, 2), round(total_profit, 2), hwm if hwm is not None else 0.0)
