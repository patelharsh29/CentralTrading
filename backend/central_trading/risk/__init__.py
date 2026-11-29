"""Pre-trade risk checks: simple, deterministic code that overrides everything.

The LLM interprets prompts and the models produce signals, but every order
passes through this module before it reaches a broker, and nothing here
depends on a model. Checks run in order; the first failure rejects the
order with a human-readable reason that is stored and shown to the user.

    1. Global kill switch (TRADING_KILL_SWITCH) and per-user halt
    2. Real-money orders blocked unless FLAG_LIVE_TRADING *and* the tier allows it
    3. Asset class enabled (crypto behind FLAG_CRYPTO_TRADING)
    4. No shorting unless the strategy allows it and the broker isn't paper
    5. Daily loss limit: after -X% today only risk-reducing orders pass
    6. Per-order notional cap
    7. Post-trade position weight cap (oversized buys are clipped, not rejected)
    8. Post-trade gross exposure cap
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..brokers.base import Account, OrderRequest, Position
from ..ingestion.types import AssetClass, asset_class_for


@dataclass(frozen=True)
class RiskLimits:
    max_position_pct: float = 0.35
    max_gross_exposure: float = 1.0
    max_order_notional: float = 250_000.0
    max_daily_loss_pct: float = 0.05
    min_order_notional: float = 1.0
    allow_short: bool = False
    crypto_enabled: bool = True
    live_trading_allowed: bool = False
    kill_switch: bool = False
    user_halted: bool = False


@dataclass(frozen=True)
class OrderDecision:
    order: OrderRequest
    approved: bool
    reason: str = ""


def check_orders(orders: list[OrderRequest], account: Account, positions: list[Position], prices: dict[str, float],
                 limits: RiskLimits, *, broker_is_paper: bool, day_pnl_pct: float = 0.0) -> list[OrderDecision]:
    held = {p.symbol: p.qty for p in positions}
    gross = sum(abs(p.market_value) for p in positions)
    equity = max(account.equity, 1e-9)
    decisions: list[OrderDecision] = []

    for order in orders:
        price = prices.get(order.symbol, 0.0)
        current = held.get(order.symbol, 0.0)
        signed = order.qty if order.side == "buy" else -order.qty
        after = current + signed
        reduces_risk = abs(after) < abs(current)

        def reject(reason: str) -> None:
            decisions.append(OrderDecision(order, False, reason))

        if limits.kill_switch:
            reject("Global kill switch is on")
            continue
        if limits.user_halted:
            reject("Trading is halted for this account")
            continue
        if not broker_is_paper and not limits.live_trading_allowed:
            reject("Live (real-money) trading is not enabled")
            continue
        if asset_class_for(order.symbol) is AssetClass.CRYPTO and not limits.crypto_enabled:
            reject("Crypto trading is not enabled yet")
            continue
        if price <= 0:
            reject("No reliable price for this symbol")
            continue
        if after < -1e-9 and not limits.allow_short:
            reject("Short selling is not allowed for this strategy")
            continue
        if day_pnl_pct <= -limits.max_daily_loss_pct and not reduces_risk:
            reject(f"Daily loss limit ({limits.max_daily_loss_pct:.0%}) reached; only risk-reducing orders allowed")
            continue
        notional = order.qty * price
        if notional < limits.min_order_notional:
            reject("Order too small")
            continue
        if notional > limits.max_order_notional:
            reject(f"Order notional ${notional:,.0f} exceeds the ${limits.max_order_notional:,.0f} cap")
            continue
        if not reduces_risk:
            max_units = limits.max_position_pct * equity / price
            if abs(after) > max_units:  # clip the buy to the cap instead of rejecting outright
                allowed = max(0.0, max_units - abs(current))
                if allowed * price < limits.min_order_notional:
                    reject(f"Position would exceed {limits.max_position_pct:.0%} of equity")
                    continue
                order = replace(order, qty=allowed)
                notional = allowed * price
            if gross + notional > limits.max_gross_exposure * equity + 1e-6:
                reject(f"Gross exposure would exceed {limits.max_gross_exposure:.1f}x equity")
                continue
            gross += notional
        else:
            gross -= min(abs(signed), abs(current)) * price
        held[order.symbol] = current + (order.qty if order.side == "buy" else -order.qty)
        decisions.append(OrderDecision(order, True))
    return decisions
