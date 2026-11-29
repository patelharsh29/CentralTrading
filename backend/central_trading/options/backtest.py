"""Daily backtester for defined-risk option-selling strategies.

Each day, in order:

1. Cash earns the 3-month T-bill rate. Collateral sits in cash, as in
   CBOE's PUT index methodology, so a fair comparison includes it.
2. Every open spread is priced (Black-Scholes-Merton + skew off the
   volatility index) and closed if it hits the profit target, the stop,
   the time exit, or expiry. At expiry it settles at intrinsic value.
3. If the entry rule says sell (volatility forecast vs implied, term
   structure), a new spread is opened at the target deltas, sized so its
   *maximum possible loss* is a fixed fraction of equity.

Costs on every leg, both ways: half the bid/ask spread (a percentage of
the option price, at least $0.01) plus regulatory fees. Alpaca charges no
commission on options.

Limits, stated plainly: prices are modeled, not historical quotes (the
skew model is fitted to real SPY option prices; see calibrate.py), fills
happen at the close, and early assignment is ignored (rare for managed
OTM spreads, but possible).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..signals.validation import probabilistic_sharpe
from .pricing import price, strike_for_delta
from .strategy import SpreadRules, entry_decision, expiry_near
from .surface import SkewModel

DIVIDEND_YIELD = {"SPY": 0.013, "QQQ": 0.006, "IWM": 0.012}
HALF_SPREAD = {"SPY": 0.015, "QQQ": 0.02, "IWM": 0.025}  # fraction of option price, per side
FEE_PER_CONTRACT = 0.02  # regulatory fees, $ per contract per leg


@dataclass
class Leg:
    kind: str  # "P" or "C"
    strike: float
    sign: int  # -1 short, +1 long


@dataclass
class OpenSpread:
    expiry: date
    legs: list[Leg]
    contracts: int
    credit: float  # per share, net of entry costs
    width: float  # per share, widest side
    opened: date
    reasons: list[str] = field(default_factory=list)

    @property
    def max_loss(self) -> float:
        return self.width - self.credit


def leg_cost(p: float, symbol: str) -> float:
    """Per-share cost of trading one leg once: half-spread + fees."""
    return max(0.01, HALF_SPREAD.get(symbol, 0.025) * p) + FEE_PER_CONTRACT / 100.0


def spread_close_cost(legs: list[Leg], S: float, T: float, r: float, q: float, index_vol: float, skew: SkewModel) -> tuple[float, list[float]]:
    """Mid cost to buy the spread back (>= 0 for a credit spread) and each leg's price."""
    prices = [price(S, l.strike, T, r, q, skew.iv(index_vol, S, l.strike, T), l.kind) for l in legs]
    return sum(-l.sign * p for l, p in zip(legs, prices)), prices


def build_spread(day: date, S: float, r: float, q: float, index_vol: float, rules: SpreadRules, skew: SkewModel,
                 step: float = 1.0) -> tuple[date, list[Leg]]:
    expiry = expiry_near(day, rules.dte_target, rules.exit_dte + 7)
    T = (expiry - day).days / 365.0
    vol_at = lambda K: skew.iv(index_vol, S, K, T)  # noqa: E731
    if rules.structure == "cash_secured_put":  # at-the-money, no wing (PUT index)
        return expiry, [Leg("P", round(S / step) * step, -1)]
    short_p = strike_for_delta(-rules.short_delta, S, T, r, q, vol_at, "P", step)
    long_p = min(strike_for_delta(-rules.long_delta, S, T, r, q, vol_at, "P", step), short_p - step)
    legs = [Leg("P", short_p, -1), Leg("P", long_p, +1)]
    if rules.structure == "iron_condor":
        short_c = strike_for_delta(rules.call_short_delta, S, T, r, q, vol_at, "C", step)
        long_c = max(strike_for_delta(rules.call_long_delta, S, T, r, q, vol_at, "C", step), short_c + step)
        legs += [Leg("C", short_c, -1), Leg("C", long_c, +1)]
    return expiry, legs


def spread_width(legs: list[Leg]) -> float:
    if len(legs) == 1:  # cash-secured put: the stock can (in theory) go to zero
        return legs[0].strike
    puts = [l.strike for l in legs if l.kind == "P"]
    calls = [l.strike for l in legs if l.kind == "C"]
    widths = [max(puts) - min(puts)] if len(puts) == 2 else []
    widths += [max(calls) - min(calls)] if len(calls) == 2 else []
    return max(widths)  # only one side of a condor can finish in the money


def run_backtest(frame: pd.DataFrame, forecast: pd.Series, rules: SpreadRules, symbol: str = "SPY",
                 skew: SkewModel | None = None, capital: float = 100_000.0,
                 benchmark: pd.Series | None = None, costs: bool = True) -> dict:
    """``frame``: daily open/high/low/close/iv/vix/vix3m/rate (date index).
    ``forecast``: out-of-sample volatility forecast per day (NaN = no model yet)."""
    skew = skew or SkewModel()
    q = DIVIDEND_YIELD.get(symbol, 0.01)
    days = [d for d in frame.index if np.isfinite(forecast.get(d, np.nan))]
    if len(days) < 60:
        raise ValueError("not enough history with a volatility forecast to backtest")
    cash, open_spreads, last_entry = capital, [], None
    curve, trades = [], []
    interest_total = options_pnl = 0.0
    prev = None
    for day in days:
        row = frame.loc[day]
        S, r, ivx = float(row.close), float(row.rate), float(row.iv)
        d = day.date() if hasattr(day, "date") else day
        if prev is not None:
            growth = math.exp(r * (d - prev).days / 365.0) - 1.0
            interest_total += cash * growth
            cash *= 1.0 + growth
        prev = d

        liabilities = 0.0
        for sp in list(open_spreads):
            dte = (sp.expiry - d).days
            T = max(dte, 0) / 365.0
            mid, prices = spread_close_cost(sp.legs, S, T, r, q, ivx, skew)
            mid = min(max(mid, 0.0), sp.width)
            reason = None
            if dte <= 0:
                reason = "expired"
            elif rules.profit_take is not None and mid <= sp.credit * (1 - rules.profit_take):
                reason = "profit target"
            elif rules.stop_multiple is not None and mid - sp.credit >= rules.stop_multiple * sp.credit:
                reason = "stop loss"
            elif dte <= rules.exit_dte:
                reason = "time exit"
            if reason is None:
                liabilities += mid * 100 * sp.contracts
                continue
            exit_cost = mid if dte <= 0 or not costs else mid + sum(leg_cost(p, symbol) for p in prices)
            cash -= exit_cost * 100 * sp.contracts
            pnl = (sp.credit - exit_cost) * 100 * sp.contracts
            options_pnl += pnl
            trades.append({
                "opened": sp.opened.isoformat(), "closed": d.isoformat(), "expiry": sp.expiry.isoformat(),
                "strikes": [f"{'-' if l.sign < 0 else '+'}{l.strike:g}{l.kind}" for l in sp.legs],
                "contracts": sp.contracts, "credit": round(sp.credit, 2), "exit_cost": round(exit_cost, 2),
                "pnl": round(pnl, 2), "max_loss": round(sp.max_loss * 100 * sp.contracts, 2), "reason": reason,
            })
            open_spreads.remove(sp)

        equity = cash - liabilities
        can_enter = len(open_spreads) < rules.max_open and (
            last_entry is None or (d - last_entry).days >= rules.min_days_between_entries)
        if can_enter and equity > 0:
            vix3m = float(row.vix3m) if "vix3m" in row and np.isfinite(row.vix3m) else None
            go, reasons = entry_decision(skew.atm_ratio * ivx, float(forecast[day]), float(row.vix), vix3m, rules)
            if go:
                expiry, legs = build_spread(d, S, r, q, ivx, rules, skew)
                T = (expiry - d).days / 365.0
                mid, prices = spread_close_cost(legs, S, T, r, q, ivx, skew)
                credit = mid - (sum(leg_cost(p, symbol) for p in prices) if costs else 0.0)  # premium at mid, net of costs
                width = spread_width(legs)
                if credit >= rules.min_credit_ratio * width:
                    contracts = int(rules.risk_per_trade * equity // ((width - credit) * 100))
                    if contracts >= 1:
                        cash += credit * 100 * contracts
                        liabilities += mid * 100 * contracts
                        open_spreads.append(OpenSpread(expiry, legs, contracts, credit, width, d, reasons))
                        last_entry = d
        equity = cash - liabilities
        curve.append({"date": d.isoformat(), "equity": round(equity, 2), "open": len(open_spreads)})

    result = {
        "curve": curve, "trades": trades,
        "metrics": _metrics(pd.Series([c["equity"] for c in curve], index=pd.DatetimeIndex([c["date"] for c in curve])),
                            frame["rate"].reindex(pd.DatetimeIndex([c["date"] for c in curve])), trades),
        "decomposition": {"options_pnl": round(options_pnl, 2), "interest": round(interest_total, 2)},
        "time_in_market": round(float(np.mean([c["open"] > 0 for c in curve])), 4),
    }
    if benchmark is not None:
        bench = benchmark.reindex(pd.DatetimeIndex([c["date"] for c in curve])).ffill().dropna()
        bench = capital * bench / bench.iloc[0]
        result["benchmark_curve"] = [round(float(v), 2) for v in bench.reindex(pd.DatetimeIndex([c["date"] for c in curve])).ffill().bfill()]
        result["benchmark"] = _metrics(bench, frame["rate"].reindex(bench.index), [])
        strat = pd.Series([c["equity"] for c in curve], index=pd.DatetimeIndex([c["date"] for c in curve])).reindex(bench.index)
        active = (strat.pct_change() - bench.pct_change()).dropna()
        if len(active) > 10 and active.std() > 0:
            result["chance_beats_benchmark"] = round(probabilistic_sharpe(
                active.mean() / active.std(), 0.0, len(active), float(active.skew()), float(active.kurt() + 3)), 4)
    return result


def _metrics(equity: pd.Series, rate: pd.Series, trades: list[dict]) -> dict:
    """Return, risk, and trade statistics. Sharpe is on returns *in excess of T-bills*."""
    r = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    rf = (rate.reindex(r.index).ffill().fillna(0.0) / 252.0)
    excess = r - rf
    peak = equity.cummax()
    pnl = [t["pnl"] for t in trades]
    wins, losses = [p for p in pnl if p > 0], [p for p in pnl if p <= 0]
    return {
        "cagr": round(float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1), 4),
        "ann_vol": round(float(r.std() * np.sqrt(252)), 4),
        "sharpe": round(float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0, 3),
        "max_drawdown": round(float((1 - equity / peak).max()), 4),
        "worst_month": round(float(equity.resample("ME").last().pct_change().min()), 4) if len(equity) > 40 else None,
        "trades": len(pnl),
        "win_rate": round(len(wins) / len(pnl), 4) if pnl else None,
        "avg_win": round(float(np.mean(wins)), 2) if wins else None,
        "avg_loss": round(float(np.mean(losses)), 2) if losses else None,
        "worst_trade": round(float(min(pnl)), 2) if pnl else None,
    }
