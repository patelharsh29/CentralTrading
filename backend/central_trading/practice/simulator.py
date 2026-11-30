"""Backtest a practice ``Program`` on daily bars, and the rule evaluator live trading shares.

Why one evaluator for both: the user approves a plan after seeing how it
would have played out. If live execution used different code from the
backtest, "what you saw" and "what runs" could quietly drift apart. So
every indicator and every Trigger/Exit lives here, in plain functions over
arrays, and ``practice.live`` calls the same functions on the same kind of
frame (daily bars plus a provisional bar at the latest price).

Conventions (all mirrored live, all stated in the plan's readback):

* Conditions are evaluated on each daily close and fill at that close
  (plus a small cost, below). There is no intraday path in daily data, so
  claiming a stop filled exactly at its level would flatter the result.
* A leg's exits are checked from the bar *after* it was bought, and after
  a sale a repeating leg can buy again from the next bar on. Same-bar
  round trips would be artefacts of daily data, not decisions.
* When several exits fire on the same bar, the first one in the plan's
  order is reported as the reason (the sale is the same either way).
* An indicator without enough history is "not ready" and its condition is
  treated as not met. A rule never fires on a half-computed indicator.
* Trading costs: 5 bps per side for stocks (the paper broker's slippage)
  and 15 bps for crypto (the engine's crypto slippage, reflecting wider
  spreads). Buy-and-hold pays the same entry cost, so the comparison is fair.

Indicators follow their original definitions:

* RSI and ATR use **Wilder's smoothing** (J. Welles Wilder, *New Concepts
  in Technical Trading Systems*, 1978): seeded with the simple average of
  the first n values, then ``avg = (avg * (n-1) + x) / n``. This matches
  the C++ engine's ``WilderRsi``/``WilderAtr`` exactly, so a rule means
  the same thing everywhere in the product.
* "Moving average" in a user's plan means the simple moving average (the
  common meaning on every retail chart); the 10-day average inside
  ``sell_at_peak`` is an EMA, as defined in ``program.py``.
* ``sell_at_peak`` is the chandelier exit (Chuck LeBeau, popularised in
  Elder, *Come Into My Trading Room*, 2002) or a momentum rollover, exactly
  as documented in ``program.py`` and with its constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Protocol

import numpy as np
import pandas as pd

from ..ingestion.storage import bars_to_frame
from ..ingestion.types import Bar
from .program import (
    PEAK_ATR_MULTIPLE,
    PEAK_EMA,
    PEAK_MIN_GAIN,
    PEAK_RSI,
    PEAK_RSI_LOOKBACK,
    Exit,
    Leg,
    Program,
    Trigger,
)

DEFAULT_WINDOW = 20  # program.py: "window defaults to 20 days where it applies"
RSI_PERIOD = 14  # Wilder's original period
ATR_PERIOD = 14
NOTIONAL = 10_000.0  # percent_of_cash legs are sized against this in backtests (the spec's notional)
COST_BPS = {"stocks": 5.0, "crypto": 15.0}
QTY_DIGITS = {"stocks": 4, "crypto": 6}  # fractional quantities the brokers accept
MAX_TRADES_RETURNED = 500

# Which trigger/exit types use ``window`` and what it means for each.
_MA_TYPES = {"above_moving_average", "below_moving_average"}
_RSI_TYPES = {"rsi_below", "rsi_above"}
_HIGH_LOW_TYPES = {"drop_from_recent_high_pct", "rise_from_recent_low_pct"}


class BarSource(Protocol):
    """What the simulator and live runner need from ``IngestionService`` (tests pass fakes)."""

    def get_bars(self, symbol: str, start: datetime, end: datetime, timeframe: str = "1Day") -> list[Bar]: ...


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def sma(close: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(close).rolling(n, min_periods=n).mean().to_numpy()


def ema(close: np.ndarray, n: int) -> np.ndarray:
    """Standard EMA, alpha = 2/(n+1), seeded with the first close; NaN until n bars exist."""
    # copy=True: under pandas copy-on-write, to_numpy() can hand back a read-only view.
    out = pd.Series(close).ewm(span=n, adjust=False).mean().to_numpy(copy=True)
    out[: n - 1] = np.nan
    return out


def wilder_rsi(close: np.ndarray, n: int = RSI_PERIOD) -> np.ndarray:
    """Wilder's RSI, matching ``engine/include/ct/indicators.hpp::WilderRsi``.

    Ready after n price changes (index n). If there were no losses in the
    smoothing window RSI is 100 (or 50 if nothing moved at all).
    """
    out = np.full(len(close), np.nan)
    avg_gain = avg_loss = 0.0
    for i in range(1, len(close)):
        change = close[i] - close[i - 1]
        gain, loss = max(change, 0.0), max(-change, 0.0)
        if i <= n:
            avg_gain += gain / n
            avg_loss += loss / n
        else:
            avg_gain = (avg_gain * (n - 1) + gain) / n
            avg_loss = (avg_loss * (n - 1) + loss) / n
        if i >= n:
            if avg_loss == 0.0:
                out[i] = 50.0 if avg_gain == 0.0 else 100.0
            else:
                out[i] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def wilder_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = ATR_PERIOD) -> np.ndarray:
    """Wilder's ATR, matching the engine's ``WilderAtr``: running mean of the first n true ranges, then smoothing."""
    out = np.full(len(close), np.nan)
    atr = 0.0
    for i in range(len(close)):
        if i == 0:
            tr = high[i] - low[i]
        else:
            tr = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        count = i + 1
        atr = atr + (tr - atr) / count if count <= n else (atr * (n - 1) + tr) / n
        if count >= n:
            out[i] = atr
    return out


def rule_window(rule: Trigger | Exit) -> int:
    if rule.window:
        return int(rule.window)
    return RSI_PERIOD if rule.type in _RSI_TYPES else DEFAULT_WINDOW


def lookback_days(program: Program) -> int:
    """Calendar days of history to load before the first evaluated bar so every indicator is ready.

    Wilder smoothing keeps converging for a few multiples of its period, so
    we load about 3x the longest window (in trading days, ~1.45 calendar
    days each) plus a margin. Cheap: daily bars are cached in our DB.
    """
    longest = max([ATR_PERIOD, RSI_PERIOD, PEAK_EMA, PEAK_RSI_LOOKBACK, DEFAULT_WINDOW]
                  + [rule_window(r) for leg in program.legs for r in [*leg.entry, *leg.exits] if r.window])
    return int(longest * 3 * 1.45) + 30


@dataclass
class Frame:
    """One symbol's bars as arrays, plus every indicator the plan's rules need."""

    dates: list[date]
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    cols: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.close)

    def at(self, name: str, i: int) -> float:
        return float(self.cols[name][i])


def build_frame(bars: pd.DataFrame, legs: list[Leg]) -> Frame:
    """Compute indicators on the *whole* history (warm-up included), causally: row i uses rows <= i only."""
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    cols: dict[str, np.ndarray] = {}
    # Always available: what sell_at_peak needs.
    cols[f"atr_{ATR_PERIOD}"] = wilder_atr(high, low, close, ATR_PERIOD)
    cols[f"ema_{PEAK_EMA}"] = ema(close, PEAK_EMA)
    rsi14 = cols[f"rsi_{RSI_PERIOD}"] = wilder_rsi(close, RSI_PERIOD)
    # Highest RSI over the last PEAK_RSI_LOOKBACK bars; NaN if any of them isn't ready yet.
    cols["rsi_peak_lookback"] = pd.Series(rsi14).rolling(PEAK_RSI_LOOKBACK, min_periods=PEAK_RSI_LOOKBACK).max().to_numpy()
    for leg in legs:
        for rule in [*leg.entry, *leg.exits]:
            w = rule_window(rule)
            if rule.type in _MA_TYPES and f"sma_{w}" not in cols:
                cols[f"sma_{w}"] = sma(close, w)
            elif rule.type in _RSI_TYPES and f"rsi_{w}" not in cols:
                cols[f"rsi_{w}"] = wilder_rsi(close, w)
            elif rule.type in _HIGH_LOW_TYPES:
                # Window includes today's close: "down 10% from its 20-day high" compares today with
                # the highest of the last 20 closes (today included), like every charting package.
                s = pd.Series(close)
                cols.setdefault(f"hi_{w}", s.rolling(w, min_periods=w).max().to_numpy())
                cols.setdefault(f"lo_{w}", s.rolling(w, min_periods=w).min().to_numpy())
    dates = [ts.date() for ts in pd.DatetimeIndex(bars.index).tz_convert("UTC")] if len(bars) else []
    return Frame(dates, close, high, low, cols)


# ---------------------------------------------------------------------------
# Rule evaluation (shared with live trading)
# ---------------------------------------------------------------------------

def _ok(x: float) -> bool:
    return x is not None and not math.isnan(x)


def _parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None


def trigger_met(t: Trigger, f: Frame, i: int, today: date | None = None) -> bool:
    """Is entry trigger ``t`` true on row ``i``? ``today`` overrides the row's date (live)."""
    px, day = float(f.close[i]), today or f.dates[i]
    match t.type:
        case "now":
            return True
        case "price_at_or_below":
            return px <= float(t.value)
        case "price_at_or_above":
            return px >= float(t.value)
        case "drop_from_recent_high_pct":
            hi = f.at(f"hi_{rule_window(t)}", i)
            return _ok(hi) and px <= hi * (1 - float(t.value) / 100)
        case "rise_from_recent_low_pct":
            lo = f.at(f"lo_{rule_window(t)}", i)
            return _ok(lo) and px >= lo * (1 + float(t.value) / 100)
        case "on_or_after_date":
            return day >= _parse_date(t.date)
        case "above_moving_average":
            ma = f.at(f"sma_{rule_window(t)}", i)
            return _ok(ma) and px > ma
        case "below_moving_average":
            ma = f.at(f"sma_{rule_window(t)}", i)
            return _ok(ma) and px < ma
        case "rsi_below":
            r = f.at(f"rsi_{rule_window(t)}", i)
            return _ok(r) and r < float(t.value)
        case "rsi_above":
            r = f.at(f"rsi_{rule_window(t)}", i)
            return _ok(r) and r > float(t.value)
    raise ValueError(f"unknown trigger {t.type}")  # pragma: no cover - Literal guards this


def entry_met(leg: Leg, f: Frame, i: int, today: date | None = None) -> bool:
    """All entry triggers must hold; no triggers means buy immediately (program.py)."""
    return all(trigger_met(t, f, i, today) for t in leg.entry)


@dataclass
class Holding:
    entry_price: float  # the fill price (what the user actually paid)
    entry_date: date
    high_since_entry: float  # highest close (live: highest observed price) since buying, today included


def peak_signal(f: Frame, i: int, pos: Holding, sensitivity: str | None) -> str | None:
    """``sell_at_peak`` exactly as defined in program.py. Returns which half fired, or None.

    1. Chandelier exit: close <= highest close since entry - k x ATR(14).
       A pullback bigger than the stock's normal daily noise.
    2. Momentum rollover: still up >= 5% on the buy price, RSI(14) reached
       70 within the last 10 bars, and the close is below its 10-day EMA.
    """
    px = float(f.close[i])
    k = PEAK_ATR_MULTIPLE[sensitivity or "normal"]
    atr = f.at(f"atr_{ATR_PERIOD}", i)
    if _ok(atr) and px <= pos.high_since_entry - k * atr:
        return f"sold near the peak: fell {k:g}x ATR below its high since buying"
    rsi_max, ema10 = f.at("rsi_peak_lookback", i), f.at(f"ema_{PEAK_EMA}", i)
    if (px >= pos.entry_price * (1 + PEAK_MIN_GAIN) and _ok(rsi_max) and rsi_max >= PEAK_RSI
            and _ok(ema10) and px < ema10):
        return f"sold near the peak: overbought rally fell below its {PEAK_EMA}-day average"
    return None


def exit_reason(e: Exit, f: Frame, i: int, pos: Holding, today: date | None = None) -> str | None:
    """Reason text if exit ``e`` fires on row ``i`` for an open position, else None."""
    px, day = float(f.close[i]), today or f.dates[i]
    v = float(e.value) if e.value is not None else math.nan
    match e.type:
        case "take_profit_pct":
            return f"take profit: up {v:g}% from the buy price" if px >= pos.entry_price * (1 + v / 100) else None
        case "stop_loss_pct":
            return f"stop loss: down {v:g}% from the buy price" if px <= pos.entry_price * (1 - v / 100) else None
        case "trailing_stop_pct":
            hit = px <= pos.high_since_entry * (1 - v / 100)
            return f"trailing stop: down {v:g}% from its high since buying" if hit else None
        case "sell_at_peak":
            return peak_signal(f, i, pos, e.sensitivity)
        case "price_at_or_above":
            return f"price reached ${v:,.2f}" if px >= v else None
        case "price_at_or_below":
            return f"price fell to ${v:,.2f}" if px <= v else None
        case "after_days":
            return f"held {v:g} days" if (day - pos.entry_date).days >= v else None
        case "on_or_after_date":
            return f"sell date {e.date} reached" if day >= _parse_date(e.date) else None
        case "below_moving_average":
            w = rule_window(e)
            ma = f.at(f"sma_{w}", i)
            return f"closed below its {w}-day average" if _ok(ma) and px < ma else None
        case "rsi_above":
            w = rule_window(e)
            r = f.at(f"rsi_{w}", i)
            return f"RSI({w}) rose above {v:g}" if _ok(r) and r > v else None
    raise ValueError(f"unknown exit {e.type}")  # pragma: no cover


def first_exit(leg: Leg, f: Frame, i: int, pos: Holding, today: date | None = None) -> str | None:
    """Any exit fires the sale; the first in the plan's order names the reason."""
    for e in leg.exits:
        reason = exit_reason(e, f, i, pos, today)
        if reason:
            return reason
    return None


def entry_reason(leg: Leg) -> str:
    if not leg.entry or all(t.type == "now" for t in leg.entry):
        return "bought at the start of the plan"
    return "buy conditions met"


def floor_qty(qty: float, asset_class: str) -> float:
    """Round *down* to the broker's precision so we never spend more than the budget."""
    scale = 10 ** QTY_DIGITS[asset_class]
    return math.floor(qty * scale + 1e-9) / scale


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def leg_budget(leg: Leg, first_close: float) -> float:
    """Dollar value a leg starts with in a backtest.

    dollars: the amount. percent_of_cash: that share of a $10k notional
    (the backtest has no real account). shares: the cost of those shares at
    the first bar's close, an estimate; if the buy happens later at a
    higher price the leg's cash goes negative, which honestly shows that
    the plan needed more money.
    """
    match leg.size.type:
        case "dollars":
            return float(leg.size.value)
        case "percent_of_cash":
            return NOTIONAL * float(leg.size.value) / 100
        case "shares":
            return float(leg.size.value) * first_close
    raise ValueError(leg.size.type)  # pragma: no cover


def _buy_qty(leg: Leg, price: float, budget: float, asset_class: str) -> float:
    if leg.size.type == "shares":
        return floor_qty(float(leg.size.value), asset_class)
    # dollars / percent_of_cash buy the same dollar amount every time (like live trading would).
    return floor_qty(budget / price, asset_class)


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = 1.0 - equity / np.where(peak > 0, peak, np.nan)
    return float(np.nanmax(dd)) if np.isfinite(dd).any() else 0.0


def _simulate_leg(leg: Leg, f: Frame, start_i: int, budget: float, asset_class: str, cost: float) -> dict:
    """Run one leg's state machine (waiting -> holding -> sold [-> waiting if repeat]) bar by bar."""
    cash, qty = budget, 0.0
    status = "waiting"
    pos: Holding | None = None
    entry_i = exit_i = -1
    trades: list[dict] = []
    realized = 0.0
    equity = np.empty(len(f) - start_i)
    for k, i in enumerate(range(start_i, len(f))):
        px = float(f.close[i])
        if status == "holding" and i > entry_i:
            pos.high_since_entry = max(pos.high_since_entry, px)
            reason = first_exit(leg, f, i, pos)
            if reason:
                fill = px * (1 - cost)
                cash += qty * fill
                realized += qty * (fill - pos.entry_price)
                trades.append({"symbol": leg.symbol, "side": "sell", "date": f.dates[i].isoformat(),
                               "price": round(fill, 6), "qty": qty, "reason": reason})
                qty, pos, exit_i = 0.0, None, i
                status = "waiting" if leg.repeat else "sold"
        elif status == "waiting" and i > exit_i and entry_met(leg, f, i):
            fill = px * (1 + cost)
            q = _buy_qty(leg, fill, budget, asset_class)
            if q > 0:
                cash -= q * fill
                qty, entry_i, status = q, i, "holding"
                pos = Holding(entry_price=fill, entry_date=f.dates[i], high_since_entry=px)
                trades.append({"symbol": leg.symbol, "side": "buy", "date": f.dates[i].isoformat(),
                               "price": round(fill, 6), "qty": q, "reason": entry_reason(leg)})
        equity[k] = cash + qty * px
    last_px = float(f.close[-1])
    return {
        "equity": equity, "trades": trades, "status": status, "qty": qty,
        "unrealized": qty * (last_px - pos.entry_price) if pos else 0.0, "realized": realized,
    }


def simulate(program: Program, start: datetime, end: datetime, ingestion: BarSource,
             cost_bps: float | None = None) -> dict:
    """Backtest the plan from ``start`` to ``end`` on daily bars.

    Returns ``{"curve": [{date, equity, buy_hold}], "trades": [...], "summary": {...}, ...}``.
    ``summary.max_drawdown`` is a fraction (0.18 = an 18% fall from a high), like the engine's
    metrics; ``return_pct`` values are percentages.
    """
    asset_class = program.asset_class
    cost = (COST_BPS[asset_class] if cost_bps is None else cost_bps) / 10_000
    start, end = _utc(start), _utc(end)
    load_from = start - timedelta(days=lookback_days(program))

    leg_curves: list[pd.Series] = []
    bh_curves: list[pd.Series] = []
    trades: list[dict] = []
    per_leg: list[dict] = []
    start_value = 0.0
    for leg in program.legs:
        bars = bars_to_frame(ingestion.get_bars(leg.symbol, load_from, end, "1Day"))
        f = build_frame(bars, [leg])
        start_d = start.date()
        start_i = next((i for i, d in enumerate(f.dates) if d >= start_d), None)
        if start_i is None:
            raise ValueError(f"No price history for {leg.symbol} in this period")
        first_close = float(f.close[start_i])
        budget = leg_budget(leg, first_close)
        start_value += budget
        res = _simulate_leg(leg, f, start_i, budget, asset_class, cost)
        idx = pd.Index(f.dates[start_i:])
        leg_curves.append(pd.Series(res["equity"], index=idx))
        # Buy-and-hold the same budget from the first bar, paying the same entry cost.
        bh_qty = budget / (first_close * (1 + cost))
        bh_curves.append(pd.Series(bh_qty * f.close[start_i:], index=idx))
        trades += res["trades"]
        end_value = float(res["equity"][-1])
        per_leg.append({
            "symbol": leg.symbol, "budget": round(budget, 2), "end_value": round(end_value, 2),
            "return_pct": round((end_value / budget - 1) * 100, 2) if budget > 0 else None,
            "buy_hold_return_pct": round((bh_curves[-1].iloc[-1] / budget - 1) * 100, 2) if budget > 0 else None,
            "trades": len(res["trades"]), "final_status": res["status"], "open_qty": res["qty"],
            "realized_pnl": round(res["realized"], 2), "unrealized_pnl": round(res["unrealized"], 2),
        })

    # Legs can have different calendars (rare within one asset class); align on the union of
    # dates, carrying each leg's value forward over days it didn't trade.
    def total(curves: list[pd.Series]) -> pd.Series:
        df = pd.concat(curves, axis=1).sort_index().ffill()
        return df.bfill().sum(axis=1)  # bfill only fills a leg that started a day later with its first value

    eq, bh = total(leg_curves), total(bh_curves)
    curve = [{"date": d.isoformat(), "equity": round(float(e), 2), "buy_hold": round(float(b), 2)}
             for d, e, b in zip(eq.index, eq.to_numpy(), bh.to_numpy(), strict=True)]
    trades.sort(key=lambda t: (t["date"], t["side"] != "sell"))
    end_value, bh_end = float(eq.iloc[-1]), float(bh.iloc[-1])
    summary = {
        "start_value": round(start_value, 2),
        "end_value": round(end_value, 2),
        "return_pct": round((end_value / start_value - 1) * 100, 2) if start_value > 0 else 0.0,
        "buy_hold_return_pct": round((bh_end / start_value - 1) * 100, 2) if start_value > 0 else 0.0,
        "max_drawdown": round(_max_drawdown(eq.to_numpy()), 4),
        "buy_hold_max_drawdown": round(_max_drawdown(bh.to_numpy()), 4),
        "trades": len(trades),
    }
    notes = [
        "Rules are checked on each day's closing price and orders fill at that close.",
        f"Each trade pays {cost * 10_000:g} bps for spread and slippage; buy-and-hold pays the same to enter.",
        "Positions still open at the end are valued at the last close, not sold.",
        "A backtest shows how the plan would have behaved on past prices. It does not predict future returns.",
    ]
    if any(leg.size.type == "percent_of_cash" for leg in program.legs):
        notes.append(f"'% of cash' amounts are applied to a ${NOTIONAL:,.0f} example account.")
    if any(leg.size.type == "shares" for leg in program.legs):
        notes.append("Share-count legs start with the cost of those shares at the first day's price.")
    return {
        "as_of": datetime.now(timezone.utc).isoformat(),
        "period": {"start": curve[0]["date"], "end": curve[-1]["date"]},
        "curve": curve,
        "trades": trades[-MAX_TRADES_RETURNED:],
        "summary": summary,
        "legs": per_leg,
        "notes": notes,
    }


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
