"""Options page: volatility scanner, outlook, trade ideas, manual trades, research.

What the page is for, and what it deliberately is not:

* **It is a volatility desk.** Options are priced on expected volatility,
  and volatility (unlike price direction) is forecastable (Engle 1982;
  Corsi 2009). Every number here compares the market's implied volatility
  with our HAR forecast, the comparison the options literature and the
  practitioner books build on (Natenberg, *Option Volatility and Pricing*;
  Sinclair, *Volatility Trading* and *Positional Option Trading*; Bennett,
  *Trading Volatility*; Carr & Wu 2009; Goyal & Saretto 2009).
* **Trade ideas are defined-risk only.** The candidate is a put credit
  spread at ~20/10 delta, ~45 days out, managed at 50% profit / 2x credit
  stop / 21 days to expiry, risking <= 2% of the account (Sinclair 2020;
  Taleb, *Dynamic Hedging*, on why short options need a wing). Manual
  orders must also be defined-risk: every short option is covered by a
  long option of the same type and expiry (credit or debit spreads).
* **There is no options auto-trader.** We built and validated the backtest
  (it reproduces CBOE's PUT index within 0.1%/yr), and nothing we tested
  beat simply holding the ETF after costs. Every response says so in
  ``auto_trader``, so no screen can imply otherwise.

Orders go to the user's own Alpaca account (paper unless live trading is
enabled), through ``brokers.broker_for_user`` and ``risk.check_orders``, and
every leg is stored as an ``OrderRecord``. The built-in paper broker only
simulates stocks and crypto; options need Alpaca (a free paper account works).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import gcd

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..accounts.models import User
from ..accounts.service import AccountError
from ..accounts.tiers import get_tier
from ..brokers import AlpacaBroker, BrokerError, OrderRequest, Position, broker_for_user
from ..config import Settings
from ..risk import RiskLimits, check_orders
from ..trading.models import EquitySnapshot, OrderRecord
from .alpaca import (AlpacaOptionsClient, OptionQuote, OptionsAPIError, OrderLeg, today_new_york,
                     with_model_greeks)
from .backtest import HALF_SPREAD, build_spread, run_backtest
from .data import UNDERLYING_INDEX, options_frame
from .pricing import greeks, occ_symbol, parse_occ, price
from .scan import (HALF_SPREAD_DEFAULT, INDEX_ETFS, OptionsScanner, TTLCache, VolInputs, daily_frame,
                   dividend_yield, load_vol_inputs, market_client)
from .strategy import PUT_INDEX_RULES, SpreadRules, entry_decision, rules_for
from .surface import SkewModel
from .volatility import evaluate, walk_forward

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# What we tell the user about automation, verbatim, on every response.
NO_AUTO_TRADER = {
    "available": False,
    "reason": ("There is no options auto-trader, by design. We built an options backtester that reproduces CBOE's "
               "published PUT index (7.9%/yr simulated vs 8.0%/yr actual, 2016-2026) and tested model-timed put "
               "spreads, iron condors and put-writing on SPY, QQQ and IWM. After realistic costs none beat simply "
               "holding the ETF (SPY 2018-2026: put spreads 2.5%/yr, put-writing 7.2%/yr with a 30% worst drop, "
               "buy & hold 13.4%/yr). Use this page to research volatility and place your own defined-risk trades, "
               "paper by default."),
}

# Results on real data (CBOE indexes, FRED T-bills, Alpaca prices), from
# docs/architecture/10-options.md. Shown alongside any live recomputation so
# the vetted numbers are always visible, even in synthetic/offline mode.
DOCUMENTED_RESULTS: dict[str, dict] = {
    "SPY": {
        "period": "2018-2026", "out_of_sample_days": 2217,
        "strategies": [
            {"name": "Put spreads, model on", "cagr": 0.025, "sharpe": -0.36, "max_drawdown": 0.018, "trades": 30},
            {"name": "Put spreads, model off", "cagr": 0.021, "sharpe": -0.27, "max_drawdown": 0.050, "trades": 385},
            {"name": "Iron condors, model on", "cagr": 0.023, "sharpe": -0.34, "max_drawdown": 0.029, "trades": 28},
            {"name": "ATM put-write (PUT index style)", "cagr": 0.072, "sharpe": 0.38, "max_drawdown": 0.299, "trades": 115},
            {"name": "ATM put-write, model-filtered", "cagr": 0.027, "sharpe": 0.02, "max_drawdown": 0.093, "trades": 12},
            {"name": "Buy & hold SPY", "cagr": 0.134, "sharpe": 0.62, "max_drawdown": 0.338, "trades": None},
        ],
        "vol_model_error_vol_pts": {"model": 4.5, "last_month": 5.7, "implied": 6.0},
        "vol_model_r2_log": {"model": 0.34, "last_month": 0.08, "implied": 0.08},
    },
    "QQQ": {
        "period": "2018-2026", "out_of_sample_days": 2217,
        "strategies": [
            {"name": "Put spreads, model on", "cagr": 0.026, "sharpe": None, "max_drawdown": 0.016, "trades": None},
            {"name": "ATM put-write (PUT index style)", "cagr": 0.075, "sharpe": None, "max_drawdown": 0.246, "trades": None},
            {"name": "Buy & hold QQQ", "cagr": 0.179, "sharpe": None, "max_drawdown": 0.350, "trades": None},
        ],
        "vol_model_error_vol_pts": {"model": 5.1, "last_month": 6.4, "implied": 6.2},
        "vol_model_r2_log": {"model": 0.31, "last_month": 0.02, "implied": 0.18},
    },
    "IWM": {
        "period": "2018-2026", "out_of_sample_days": 2217,
        "strategies": [
            {"name": "Put spreads, model on", "cagr": 0.027, "sharpe": None, "max_drawdown": 0.005, "trades": 8},
            {"name": "ATM put-write (PUT index style)", "cagr": 0.045, "sharpe": None, "max_drawdown": 0.396, "trades": None},
            {"name": "Buy & hold IWM", "cagr": 0.080, "sharpe": None, "max_drawdown": 0.413, "trades": None},
        ],
        "vol_model_error_vol_pts": {"model": 4.8, "last_month": 6.4, "implied": 5.8},
        "vol_model_r2_log": {"model": 0.39, "last_month": 0.13, "implied": 0.30},
    },
}

# How we know the simulator and pricing are honest (same doc, "Checks").
VALIDATION = {
    "put_index": {
        "what": "CBOE PUT index (sell a 1-month at-the-money SPY put monthly, T-bill collateral)",
        "period": "2016-2026",
        "simulated": {"cagr": 0.079, "max_drawdown": 0.298},
        "actual": {"cagr": 0.080, "max_drawdown": 0.289},
        "monthly_return_correlation": 0.88,
    },
    "pricing": {
        "what": "Skew model vs real SPY option closing prices (Alpaca historical option bars)",
        "observations": 4520, "contracts": 170, "period": "2024-2026",
        "median_iv_error_vol_pts": 0.72, "p90_iv_error_vol_pts": 2.35, "median_price_error_pct": 11.0,
    },
}

CONCLUSION = [
    "No options strategy we tested beat buy & hold after costs.",
    "Defined-risk spreads earned close to nothing: the protective wing is expensive (skew) and four legs of bid/ask "
    "eat a thin edge. Almost all of their ~2.5%/yr was T-bill interest.",
    "Put-writing earns a real premium (~7%/yr) but falls as hard as the stock market, and still earned less than "
    "holding it (Israelov & Nielsen 2015: much of it is equity exposure).",
    "The volatility model is genuinely accurate (it beats last month's volatility and implied volatility on error), "
    "but after costs the premium it detects was too small to trade.",
]

SOURCES = [
    "Hull, Options, Futures, and Other Derivatives", "Natenberg, Option Volatility and Pricing",
    "Sinclair, Volatility Trading; Positional Option Trading", "Bennett, Trading Volatility",
    "Taleb, Dynamic Hedging", "Gatheral, The Volatility Surface",
    "Corsi (2009) HAR-RV", "Busch, Christensen & Nielsen (2011) implied vol in HAR",
    "Carr & Wu (2009) variance risk premiums", "Goyal & Saretto (2009) option returns and volatility",
    "Coval & Shumway (2001) expected option returns", "Simon & Campasano (2014) VIX term structure",
    "Bryzgalova, Pavlova & Sikorskaya (2023) retail option trading", "Israelov & Nielsen (2015) covered calls/put-writes",
    "Patton (2011) QLIKE",
]

# Single-stock skews are flatter than index skews: index puts carry the
# market-crash premium, individual names much less of it (Bakshi, Kapadia
# & Madan 2003, "Stock Return Characteristics, Skew Laws, and the
# Differential Pricing of Individual Equity Options"). Modeled single-name
# chains therefore use about half the put slope fitted to SPY, with
# atm_ratio=1 because there is no variance-swap index to scale from.
SINGLE_NAME_SKEW = SkewModel(atm_ratio=1.0, put_slope=0.14, call_slope=0.05)

MAX_LOSS_PCT = 0.10  # platform cap: one manual options trade may risk at most 10% of equity
RESEARCH_TTL = 24 * 3600.0
ACCURACY_TTL = 24 * 3600.0
_RESEARCH_CACHE = TTLCache(RESEARCH_TTL)
_ACCURACY_CACHE = TTLCache(ACCURACY_TTL)


def clear_caches() -> None:
    from .scan import clear_caches as clear_scan

    clear_scan()
    _RESEARCH_CACHE.clear()
    _ACCURACY_CACHE.clear()


# ---------------------------------------------------------------------------
# Modeled chains (synthetic mode, or live mode without quotes)
def strike_step(spot: float, symbol: str = "") -> float:
    """Listed strike spacing, roughly as exchanges list them near the money."""
    if symbol in INDEX_ETFS:
        return 1.0
    if spot < 25:
        return 0.5
    if spot < 200:
        return 1.0
    return 5.0


def half_spread(symbol: str) -> float:
    return HALF_SPREAD.get(symbol, HALF_SPREAD_DEFAULT)


def skew_for(symbol: str) -> SkewModel:
    return SkewModel() if symbol in INDEX_ETFS else SINGLE_NAME_SKEW


def modeled_quote(symbol: str, spot: float, expiry: date, kind: str, strike: float, today: date, rate: float,
                  atm_iv: float) -> OptionQuote:
    """Black-Scholes-Merton price + skew, with a modeled bid/ask around it."""
    skew = skew_for(symbol)
    index_vol = atm_iv / skew.atm_ratio  # invert ATM = atm_ratio * index
    T = max((expiry - today).days, 0) / 365.0
    q = dividend_yield(symbol)
    iv = skew.iv(index_vol, spot, strike, T)
    mid = price(spot, strike, T, rate, q, iv, kind)
    half = max(0.01, half_spread(symbol) * mid)
    g = greeks(spot, strike, T, rate, q, iv, kind)
    return OptionQuote(symbol=occ_symbol(symbol, expiry, kind, strike), underlying=symbol, expiry=expiry, kind=kind,
                       strike=strike, bid=round(max(0.0, mid - half), 2), ask=round(mid + half, 2), last=None, iv=iv,
                       delta=g["delta"], gamma=g["gamma"], theta=g["theta"], vega=g["vega"], greeks_source="model")


# Fixed-date US market holidays. When one falls on a Friday, that week's
# options expire on the Thursday before (OCC rule). Floating holidays (Good
# Friday) are ignored: this only shapes the *modeled* chain.
_FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (12, 25)}


def _expiry_day(friday: date) -> date:
    return friday - timedelta(days=1) if (friday.month, friday.day) in _FIXED_HOLIDAYS else friday


def modeled_expiries(today: date, horizon_days: int = 120) -> list[date]:
    """Weekly Fridays for the next 8 weeks plus monthly third Fridays out to ``horizon_days``."""
    out: set[date] = set()
    friday = today + timedelta(days=(4 - today.weekday()) % 7)
    if friday <= today:
        friday += timedelta(days=7)
    for i in range(8):
        out.add(friday + timedelta(days=7 * i))
    y, m = today.year, today.month
    for _ in range(6):
        first = date(y, m, 15)
        third = first + timedelta(days=(4 - first.weekday()) % 7)
        if today < third <= today + timedelta(days=horizon_days):
            out.add(third)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return sorted({_expiry_day(d) for d in out})


# ---------------------------------------------------------------------------
# Candidate trade: a defined-risk put credit spread
def put_spread_from_chain(quotes: list[OptionQuote], spot: float, today: date, rate: float, q: float,
                          rules: SpreadRules) -> tuple[OptionQuote, OptionQuote] | None:
    """Pick the short (~20 delta) and long (~10 delta) puts from a live chain.

    The expiry is the one closest to ``dte_target`` (45 days) that still
    leaves time to exit at 21 days; the strikes are found by delta, not
    distance, so the trade adapts to the stock's own volatility.
    """
    min_dte = rules.exit_dte + 7
    puts = [qt for qt in quotes if qt.kind == "P" and min_dte <= qt.dte(today) <= 75 and qt.mid]
    for expiry in sorted({qt.expiry for qt in puts}, key=lambda e: abs((e - today).days - rules.dte_target)):
        legs = [with_model_greeks(qt, spot, rate, q, today) for qt in puts if qt.expiry == expiry]
        shorts = [l for l in legs if l.delta is not None and l.bid and l.strike < spot]
        if not shorts:
            continue
        short = min(shorts, key=lambda l: abs(l.delta + rules.short_delta))  # type: ignore[operator]
        longs = [l for l in legs if l.strike < short.strike and l.ask and l.delta is not None]
        if not longs:
            continue
        long = min(longs, key=lambda l: abs(l.delta + rules.long_delta))  # type: ignore[operator]
        return short, long
    return None


def modeled_put_spread(symbol: str, spot: float, today: date, rate: float, atm_iv: float,
                       rules: SpreadRules) -> tuple[OptionQuote, OptionQuote]:
    """The same 20/10-delta spread the backtester trades, priced with the skew model."""
    skew = skew_for(symbol)
    expiry, legs = build_spread(today, spot, rate, dividend_yield(symbol), atm_iv / skew.atm_ratio, rules, skew,
                                strike_step(spot, symbol))
    short_leg = next(l for l in legs if l.sign < 0)
    long_leg = next(l for l in legs if l.sign > 0)
    return (modeled_quote(symbol, spot, expiry, "P", short_leg.strike, today, rate, atm_iv),
            modeled_quote(symbol, spot, expiry, "P", long_leg.strike, today, rate, atm_iv))


def describe_put_spread(short: OptionQuote, long: OptionQuote, today: date, source: str,
                        rules: SpreadRules) -> dict | None:
    """Everything a person needs to judge the spread, in dollars per contract."""
    width = short.strike - long.strike
    if width <= 0 or short.mid is None or long.mid is None:
        return None
    credit = short.mid - long.mid
    if credit <= 0:
        return None
    natural = (short.bid or 0.0) - (long.ask if long.ask is not None else long.mid)
    max_loss, max_profit = (width - credit) * 100.0, credit * 100.0
    short_delta = abs(short.delta) if short.delta is not None else None
    limit = round(credit, 2)
    contracts_per_100k = int(rules.risk_per_trade * 100_000 // max_loss) if max_loss > 0 else 0
    exit_by = short.expiry - timedelta(days=rules.exit_dte)
    leg = lambda qt, side, intent: {**qt.to_dict(today), "side": side, "ratio_qty": 1, "position_intent": intent}  # noqa: E731
    return {
        "structure": "put credit spread (bull put)",
        "source": source,
        "underlying": short.underlying, "expiry": short.expiry.isoformat(), "dte": short.dte(today),
        "legs": [leg(short, "sell", "sell_to_open"), leg(long, "buy", "buy_to_open")],
        "width": round(width, 2),
        "credit_mid": round(credit, 2), "credit_natural": round(natural, 2),
        "credit_to_width": round(credit / width, 4),
        "max_profit": round(max_profit, 2), "max_loss": round(max_loss, 2),
        "reward_to_risk": round(max_profit / max_loss, 4) if max_loss > 0 else None,
        "breakeven": round(short.strike - credit, 2),
        # 1 - |delta of the short put| ~ risk-neutral chance it expires worthless.
        # A slight understatement of the chance of *profit* (the credit moves
        # breakeven below the strike), and risk-neutral, not real-world, odds.
        "chance_of_profit": None if short_delta is None else round(1.0 - short_delta, 4),
        "meets_min_credit": credit >= rules.min_credit_ratio * width,
        "management": {
            "take_profit_debit": round(credit * (1 - (rules.profit_take or 0)), 2),
            "stop_loss_debit": round(credit * (1 + (rules.stop_multiple or 0)), 2),
            "exit_by": exit_by.isoformat(),
            "text": (f"Buy it back at ${credit * 0.5:.2f} (half the credit kept), or at ${credit * 3:.2f} to cap the "
                     f"loss at 2x the credit, and close by {exit_by:%b %d} (21 days to expiry) either way."),
        },
        "sizing": {"risk_per_trade": rules.risk_per_trade, "contracts_per_100k": contracts_per_100k,
                   "text": f"Risk at most {rules.risk_per_trade:.0%} of the account per trade: "
                           f"{contracts_per_100k} contract(s) per $100k."},
        "order": {"symbol": short.underlying, "intent": "open", "qty": 1, "limit_price": -limit,
                  "legs": [{"symbol": short.symbol, "side": "sell", "ratio_qty": 1},
                           {"symbol": long.symbol, "side": "buy", "ratio_qty": 1}]},
        "explanation": [
            f"Sell the {short.strike:g} put and buy the {long.strike:g} put, both expiring {short.expiry:%b %d, %Y}.",
            f"You collect about ${max_profit:,.0f} per contract up front; that is the most you can make.",
            f"The most you can lose is ${max_loss:,.0f} per contract, if {short.underlying} closes below "
            f"{long.strike:g} at expiry.",
            f"You profit at expiry if {short.underlying} stays above {short.strike - credit:,.2f}.",
        ],
    }


# ---------------------------------------------------------------------------
# Manual orders: parsing, defined-risk validation, payoff
@dataclass(frozen=True)
class ParsedLeg:
    symbol: str
    underlying: str
    expiry: date
    kind: str
    strike: float
    side: str  # buy | sell
    ratio: int

    @property
    def sign(self) -> int:
        return 1 if self.side == "buy" else -1


def parse_legs(symbol: str, legs: list[dict], today: date) -> list[ParsedLeg]:
    symbol = symbol.upper().strip()
    if not 1 <= len(legs) <= 4:
        raise ValueError("An options order has 1 to 4 legs")
    out: list[ParsedLeg] = []
    for raw in legs:
        occ = str(raw.get("symbol", "")).upper().strip()
        try:
            root, expiry, kind, strike = parse_occ(occ)
        except ValueError:
            raise ValueError(f"'{occ}' is not an option contract symbol (OCC format, e.g. SPY260116P00500000)") from None
        if root != symbol:
            raise ValueError(f"Leg {occ} is on {root}, not {symbol}")
        if expiry < today:
            raise ValueError(f"Leg {occ} has already expired")
        side = raw.get("side")
        if side not in ("buy", "sell"):
            raise ValueError("Each leg's side must be 'buy' or 'sell'")
        ratio = int(raw.get("ratio_qty", 1))
        if not 1 <= ratio <= 10:
            raise ValueError("ratio_qty must be between 1 and 10")
        out.append(ParsedLeg(occ, root, expiry, kind, strike, side, ratio))
    if len({l.symbol for l in out}) != len(out):
        raise ValueError("Each contract may appear in only one leg")
    ratios = [l.ratio for l in out]
    g = ratios[0]
    for r in ratios[1:]:
        g = gcd(g, r)
    if g != 1:  # Alpaca requires leg ratios in simplest form; quantity goes in qty
        raise ValueError("Leg ratios must be in simplest form (e.g. 1:1, not 2:2); use qty for size")
    return out


def uncovered_short(units: list[tuple[str, date, float, float]]) -> str | None:
    """First short option not covered by a long one, or None if all are covered.

    ``units`` are (kind, expiry, strike, signed quantity). A short option is
    covered by a long option of the same type and expiry at *any* strike:

    * further out of the money (a credit spread: short 480 put, long 475 put)
      the pair's worst case is the strike width minus the credit;
    * closer to the money (a debit spread: long 485 put, short 480 put) the
      long is always worth at least the short, so the worst case is the
      debit paid.

    Either way the loss is capped whatever the stock does, which is what
    "defined risk" means (Natenberg ch. 11; Hull ch. 12 on spreads). So per
    (type, expiry) group the test is simply: long contracts >= short
    contracts. A different expiry does not cover (after the near leg
    expires the other is naked), and a call never covers a put.
    """
    groups: dict[tuple[str, date], list[tuple[float, float]]] = {}
    for kind, expiry, strike, qty in units:
        if abs(qty) > 1e-9:
            groups.setdefault((kind, expiry), []).append((strike, qty))
    for (kind, expiry), items in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        longs = sum(q for _, q in items if q > 0)
        shorts = sorted([(k, -q) for k, q in items if q < 0], key=lambda x: x[0])
        if sum(q for _, q in shorts) > longs + 1e-9:
            # Name the short a reader would expect to be the uncovered one: the
            # riskiest put (highest strike) or call (lowest strike).
            strike = shorts[-1][0] if kind == "P" else shorts[0][0]
            name = "put" if kind == "P" else "call"
            return (f"The short {strike:g} {name} expiring {expiry.isoformat()} is not covered. Defined risk means "
                    f"every short {name} is paired with a long {name} of the same expiry (a spread), so the most "
                    f"you can lose is capped.")
    return None


def payoff(legs: list[ParsedLeg], net_price: float) -> dict:
    """Expiry payoff per contract set (x100): max profit, max loss, breakevens.

    ``net_price`` per share: positive = debit paid, negative = credit received.
    The payoff is piecewise linear in the stock price with kinks at the
    strikes, so its extremes are at a strike, at zero, or out in the tails.
    """
    strikes = sorted({l.strike for l in legs})
    call_slope = sum(l.sign * l.ratio for l in legs if l.kind == "C")  # slope beyond the top strike

    def pnl(S: float) -> float:
        value = sum(l.sign * l.ratio * (max(0.0, S - l.strike) if l.kind == "C" else max(0.0, l.strike - S))
                    for l in legs)
        return (value - net_price) * 100.0

    points = [0.0, *strikes, strikes[-1] * 2.0 + 1.0]
    values = [pnl(S) for S in points]
    max_loss = max(0.0, -min(values)) if call_slope >= 0 else math.inf
    max_profit = math.inf if call_slope > 0 else max(values)
    breakevens = []
    for (s0, v0), (s1, v1) in zip(zip(points, values), zip(points[1:], values[1:])):
        if v0 == 0:
            breakevens.append(s0)
        elif v0 * v1 < 0:
            breakevens.append(s0 + (s1 - s0) * (-v0) / (v1 - v0))
    return {"max_loss": max_loss, "max_profit": max_profit,
            "breakevens": sorted({round(b, 2) for b in breakevens if 0 < b < points[-1]})}


def structure_name(legs: list[ParsedLeg]) -> str:
    puts = sorted([l for l in legs if l.kind == "P"], key=lambda l: l.strike)
    calls = sorted([l for l in legs if l.kind == "C"], key=lambda l: l.strike)
    if len(legs) == 1:
        l = legs[0]
        return f"{'long' if l.sign > 0 else 'short'} {'call' if l.kind == 'C' else 'put'}"
    if len(legs) == 2 and len(puts) == 2 and puts[0].expiry == puts[1].expiry:
        return "put credit spread (bull put)" if puts[1].sign < 0 else "put debit spread (bear put)"
    if len(legs) == 2 and len(calls) == 2 and calls[0].expiry == calls[1].expiry:
        return "call credit spread (bear call)" if calls[0].sign < 0 else "call debit spread (bull call)"
    if len(puts) == 2 and len(calls) == 2 and puts[1].sign < 0 and calls[0].sign < 0:
        return "iron butterfly" if puts[1].strike == calls[0].strike else "iron condor"
    return "custom defined-risk"


# ---------------------------------------------------------------------------
def _downsample(points: list[dict], every: int = 5) -> list[dict]:
    if len(points) <= 2:
        return points
    out = points[::every]
    return out if out[-1] is points[-1] else [*out, points[-1]]


def _clean(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, 4) if math.isfinite(v) else None


class OptionsService:
    def __init__(self, db: Session, settings: Settings, user: User, *, scanner: OptionsScanner | None = None,
                 chain_client: AlpacaOptionsClient | None = None) -> None:
        self.db, self.settings, self.user = db, settings, user
        self.live = settings.market_data_provider != "synthetic"
        self._chain_client = chain_client
        self.scanner = scanner or OptionsScanner(settings, client=chain_client)
        self.rules = rules_for("put_spread", "moderate")

    # -- data clients ------------------------------------------------------
    def chain_client(self) -> AlpacaOptionsClient | None:
        """Platform keys first (read-only data); else the user's own Alpaca keys; else none (modeled)."""
        if self._chain_client is not None or not self.live:
            return self._chain_client
        try:
            self._chain_client = market_client(self.settings)
        except Exception:  # noqa: BLE001
            self._chain_client = None
        if self._chain_client is None:
            broker = broker_for_user(self.db, self.user, self.settings)
            if isinstance(broker, AlpacaBroker):
                self._chain_client = AlpacaOptionsClient.for_broker(broker, self.settings.alpaca_data_url)
        return self._chain_client

    def _trading_client(self) -> tuple[AlpacaBroker, AlpacaOptionsClient]:
        broker = broker_for_user(self.db, self.user, self.settings)
        if not isinstance(broker, AlpacaBroker):
            raise AccountError(
                "Options trading needs a connected Alpaca account (a free Alpaca paper account works). The built-in "
                "paper account simulates stocks and crypto only. Connect one under Settings > Brokers.", 409)
        return broker, AlpacaOptionsClient.for_broker(broker, self.settings.alpaca_data_url)

    # -- scanner -------------------------------------------------------------
    def scan(self, refresh: bool = False, signal: str | None = None, limit: int = 200) -> dict:
        result = dict(self.scanner.scan(refresh=refresh))
        rows = result["rows"]
        if signal:
            rows = [r for r in rows if r["signal"] == signal]
        result["rows"] = rows[:limit]
        result["auto_trader"] = NO_AUTO_TRADER
        return result

    # -- outlook -------------------------------------------------------------
    def outlook(self, symbol: str) -> dict:
        symbol = symbol.upper().strip()
        today = today_new_york()
        inputs = load_vol_inputs(symbol, self.settings)
        spot = inputs.spot
        chain: list[OptionQuote] = []
        client = self.chain_client()
        if client is not None:
            try:  # one request covers the ATM vol (25-50 DTE) and the spread's puts (28-75 DTE)
                chain = client.chain(symbol, expiration_gte=today + timedelta(days=21),
                                     expiration_lte=today + timedelta(days=75),
                                     strike_gte=spot * 0.70, strike_lte=spot * 1.07)
            except OptionsAPIError as exc:
                log.info("no live chain for %s: %s", symbol, exc)
        vol = self.scanner.row(inputs, chain, today)

        decision = None
        if vol["atm_iv"] and vol["forecast_vol"]:
            vix = inputs.vix if inputs.vix is not None else vol["atm_iv"]
            go, reasons = entry_decision(vol["atm_iv"], vol["forecast_vol"], vix, inputs.vix3m, self.rules)
            decision = {"sell_premium": go, "reasons": reasons,
                        "rule": "Sell defined-risk premium only when implied vol is >= 10% above our forecast and "
                                "VIX is at or below 3-month VIX (Goyal & Saretto 2009; Simon & Campasano 2014)."}

        candidate, candidate_note = self._candidate(symbol, chain, spot, today, inputs, vol)
        return {
            "symbol": symbol, "as_of": datetime.now(timezone.utc).isoformat(),
            "data_source": "live" if self.live else "synthetic",
            "price": round(spot, 2),
            "volatility": vol,
            "term_structure": self._term_structure(inputs),
            "decision": decision,
            "candidate": candidate, "candidate_note": candidate_note,
            "accuracy": self.accuracy(symbol),
            "research_note": ("Model-timed put spreads on SPY earned 2.5%/yr after costs (2018-2026) vs 13.4%/yr for "
                              "holding SPY. A good-looking setup is not an edge by itself."),
            "auto_trader": NO_AUTO_TRADER,
        }

    def _term_structure(self, inputs: VolInputs) -> dict:
        vix, vix3m = inputs.vix, inputs.vix3m
        index = UNDERLYING_INDEX.get(inputs.symbol)
        out = {"vix": _clean(vix), "vix3m": _clean(vix3m), "state": None, "index": index or "^VIX",
               "scope": f"{inputs.symbol}'s own volatility index" if index else "market-wide (S&P 500)"}
        if index and inputs.implied is not None:
            out["index_level"] = _clean(inputs.implied.dropna().iloc[-1])
        if vix is not None and vix3m is not None:
            calm = vix <= vix3m
            out["state"] = "contango" if calm else "inverted"
            out["text"] = (f"VIX {vix:.1%} vs 3-month VIX {vix3m:.1%}: "
                           + ("calm. Near-term fear is below longer-term, the normal state."
                              if calm else "stressed. Near-term fear exceeds longer-term; short-volatility trades "
                                           "do worst here (Simon & Campasano 2014)."))
        return out

    def _candidate(self, symbol: str, chain: list[OptionQuote], spot: float, today: date, inputs: VolInputs,
                   vol: dict) -> tuple[dict | None, str | None]:
        q = dividend_yield(symbol)
        picked = put_spread_from_chain(chain, spot, today, inputs.rate, q, self.rules) if chain else None
        source = "live chain"
        if picked is None:
            if self.live and not vol["atm_iv"]:
                return None, "No option quotes available for this symbol right now."
            if not vol["atm_iv"]:
                return None, "Not enough data to model this symbol's options."
            picked = modeled_put_spread(symbol, spot, today, inputs.rate, vol["atm_iv"], self.rules)
            source = "modeled (synthetic data)" if not self.live else "modeled from implied vol (no live quotes)"
        desc = describe_put_spread(*picked, today, source, self.rules)
        if desc is None:
            return None, "The options available don't form a sensible put spread (no credit for the width)."
        note = None
        if not desc["meets_min_credit"]:
            note = "The credit is under 5% of the width: costs would likely eat it. Not worth trading."
        return desc, note

    # -- volatility model accuracy -------------------------------------------
    def accuracy(self, symbol: str) -> dict:
        """Out-of-sample accuracy of the forecast for this symbol, vs naive forecasts (cached a day)."""
        def compute() -> dict:
            try:
                inputs = load_vol_inputs(symbol, self.settings, years=6)
                wf = walk_forward(inputs.bars, inputs.implied)
            except Exception as exc:  # noqa: BLE001 - accuracy is context; the outlook still works without it
                return {"days": 0, "error": str(exc)[:200]}
            report = evaluate(wf)
            skew = skew_for(symbol)
            tail = wf.iloc[-252:]
            history = [{
                "date": d.date().isoformat() if hasattr(d, "date") else str(d),
                "forecast": _clean(row.forecast), "realized": _clean(row.actual),
                "implied": _clean(skew.atm_ratio * row.naive_iv) if "naive_iv" in wf else None,
            } for d, row in tail.iterrows()]
            if "model" in report:
                m, n = report["model"], report["naive_last_month"]
                report["beats_naive"] = m["mae_vol_pts"] < n["mae_vol_pts"]
                report["summary"] = (
                    f"Out of sample over {report['days']} days, the forecast missed the volatility that followed by "
                    f"{m['mae_vol_pts']:.1f} vol points on average, vs {n['mae_vol_pts']:.1f} for simply using last "
                    f"month's volatility.")
            report["model_name"] = "HAR-IV (Corsi 2009 + implied vol)" if inputs.implied is not None else "HAR-RV (Corsi 2009)"
            report["history"] = _downsample(history)
            report["history_note"] = "'realized' is the volatility over the 21 trading days after each date."
            return report

        key = (symbol, self.settings.market_data_provider, today_new_york().isoformat())
        return _ACCURACY_CACHE.get_or_compute(key, compute)  # type: ignore[return-value]

    # -- chain ---------------------------------------------------------------
    def chain(self, symbol: str, expiry: date | None = None, width_pct: float = 0.15) -> dict:
        """Calls and puts for one expiry, near the money, for building a manual trade."""
        symbol = symbol.upper().strip()
        today = today_new_york()
        inputs = load_vol_inputs(symbol, self.settings)
        spot, r, q = inputs.spot, inputs.rate, dividend_yield(symbol)
        client = self.chain_client()
        quotes: list[OptionQuote] = []
        expirations: list[date] = []
        source = "live chain"
        if client is not None:
            try:
                contracts = client.contracts(symbol, expiration_gte=today, expiration_lte=today + timedelta(days=120),
                                             strike_gte=spot * (1 - width_pct), strike_lte=spot * (1 + width_pct))
                expirations = sorted({c["expiry"] for c in contracts})
                if expirations:
                    expiry = self._pick_expiry(expirations, expiry, today)
                    quotes = client.chain(symbol, expiration_gte=expiry, expiration_lte=expiry,
                                          strike_gte=spot * (1 - width_pct), strike_lte=spot * (1 + width_pct))
                    quotes = [with_model_greeks(qt, spot, r, q, today) for qt in quotes]
            except OptionsAPIError as exc:
                log.info("chain unavailable for %s: %s", symbol, exc)
                quotes, expirations = [], []
        if not quotes:
            if self.live and client is not None and expirations:
                raise AccountError(f"No quotes for {symbol} options right now", 503)
            atm = self.scanner.row(inputs, None, today)["atm_iv"]
            if atm is None:
                raise AccountError(f"No option data for {symbol}", 404)
            source = "modeled (synthetic data)" if not self.live else "modeled from implied vol (no live quotes)"
            expirations = modeled_expiries(today)
            expiry = self._pick_expiry(expirations, expiry, today)
            step = strike_step(spot, symbol)
            lo, hi = math.ceil(spot * (1 - width_pct) / step), math.floor(spot * (1 + width_pct) / step)
            strikes = [round(i * step, 2) for i in range(lo, hi + 1)]
            quotes = [modeled_quote(symbol, spot, expiry, kind, k, today, r, atm) for k in strikes for kind in ("C", "P")]
        rows = sorted(quotes, key=lambda qt: qt.strike)
        return {
            "symbol": symbol, "price": round(spot, 2), "as_of": datetime.now(timezone.utc).isoformat(),
            "source": source, "expirations": [e.isoformat() for e in expirations],
            "expiry": expiry.isoformat(), "dte": (expiry - today).days,
            "calls": [qt.to_dict(today) for qt in rows if qt.kind == "C"],
            "puts": [qt.to_dict(today) for qt in rows if qt.kind == "P"],
            "price_convention": "Net limit price per share: positive = you pay (debit), negative = you receive (credit).",
            "auto_trader": NO_AUTO_TRADER,
        }

    @staticmethod
    def _pick_expiry(expirations: list[date], wanted: date | None, today: date) -> date:
        if wanted is not None:
            if wanted not in expirations:
                raise ValueError(f"No {wanted.isoformat()} expiry; available: "
                                 + ", ".join(e.isoformat() for e in expirations[:12]))
            return wanted
        # Default to ~45 days: the trade-idea horizon (Sinclair; tastytrade-style studies).
        return min(expirations, key=lambda e: abs((e - today).days - 45))

    # -- research ------------------------------------------------------------
    def research(self, symbol: str = "SPY") -> dict:
        symbol = symbol.upper().strip()
        if symbol not in UNDERLYING_INDEX:
            raise ValueError(f"Research backtests cover {', '.join(UNDERLYING_INDEX)}: the ETFs with a CBOE "
                             "volatility index and the free history to test honestly")
        key = (symbol, self.settings.market_data_provider)
        computed = _RESEARCH_CACHE.get_or_compute(key, lambda: self._run_research(symbol))
        return {
            "symbol": symbol, **computed,  # type: ignore[dict-item]
            "documented_results": DOCUMENTED_RESULTS[symbol],
            "validation": VALIDATION,
            "conclusion": CONCLUSION, "sources": SOURCES,
            "auto_trader": NO_AUTO_TRADER,
        }

    def _run_research(self, symbol: str, years: int = 10) -> dict:
        """Recompute the backtests on the data we have now (out-of-sample vol forecasts, realistic costs)."""
        frame = options_frame(symbol, years=years, settings=self.settings)
        forecast = walk_forward(frame, frame["iv"])["forecast"]
        try:
            adjusted = daily_frame(symbol, self.settings, years)["close"]  # total-return benchmark
        except Exception:  # noqa: BLE001
            adjusted = frame["close"]
        variants = [
            ("put_spread", "Put spreads, model on", "Sell 20/10-delta put spreads only when options look rich and "
             "the VIX curve is calm.", rules_for("put_spread")),
            ("put_spread_unfiltered", "Put spreads, model off", "Same spreads, sold on every opportunity.",
             rules_for("put_spread", use_filters=False)),
            ("iron_condor", "Iron condors, model on", "Put spread plus a 15/7-delta call spread.", rules_for("iron_condor")),
            ("put_write", "ATM put-write (PUT index style)", "Sell a 1-month at-the-money put each month, fully "
             "collateralised in T-bills (CBOE PUT methodology).", PUT_INDEX_RULES),
        ]
        strategies, benchmark = [], None
        for sid, name, description, rules in variants:
            try:
                res = run_backtest(frame, forecast, rules, symbol, benchmark=adjusted)
            except ValueError as exc:
                strategies.append({"id": sid, "name": name, "description": description, "error": str(exc)})
                continue
            strategies.append({
                "id": sid, "name": name, "description": description, "metrics": res["metrics"],
                "options_pnl": res["decomposition"]["options_pnl"], "interest": res["decomposition"]["interest"],
                "time_in_market": res["time_in_market"], "chance_beats_benchmark": res.get("chance_beats_benchmark"),
                "curve": _downsample([{"date": c["date"], "equity": c["equity"]} for c in res["curve"]]),
                "recent_trades": res["trades"][-10:],
            })
            if benchmark is None and "benchmark" in res:
                dates = [c["date"] for c in res["curve"]]
                benchmark = {"name": f"Buy & hold {symbol}", "metrics": res["benchmark"],
                             "curve": _downsample([{"date": d, "equity": e} for d, e in zip(dates, res["benchmark_curve"])])}
        curve_dates = [s["curve"] for s in strategies if s.get("curve")]
        return {
            "as_of": datetime.now(timezone.utc).isoformat(),
            "data_source": "live" if self.live else "synthetic",
            "period": {"start": curve_dates[0][0]["date"], "end": curve_dates[0][-1]["date"]} if curve_dates else None,
            "strategies": strategies, "benchmark": benchmark,
            "notes": ["Recomputed on current data with walk-forward (out-of-sample) volatility forecasts, half the "
                      "bid/ask plus fees on every leg, and T-bill interest on cash.",
                      *(["Synthetic market data: these recomputed numbers only exercise the code. The real-data "
                         "results are in documented_results."] if not self.live else [])],
        }

    # -- account / positions -----------------------------------------------
    def positions(self) -> dict:
        broker = broker_for_user(self.db, self.user, self.settings)
        if not isinstance(broker, AlpacaBroker):
            return {"connected": False, "broker": broker.name, "is_paper": broker.is_paper, "account": None,
                    "positions": [], "groups": [],
                    "message": "Connect an Alpaca account (paper is free) to trade options. The built-in paper "
                               "account simulates stocks and crypto only.",
                    "auto_trader": NO_AUTO_TRADER}
        client = AlpacaOptionsClient.for_broker(broker, self.settings.alpaca_data_url)
        today = today_new_york()
        account = client.account()
        rows = []
        for p in client.positions():
            rows.append({**p, "expiry": p["expiry"].isoformat(), "dte": (p["expiry"] - today).days,
                         "side": "long" if p["qty"] > 0 else "short"})
        groups: dict[tuple[str, str], dict] = {}
        for p in rows:  # spreads show up as legs; group them so the UI can show one line per trade
            g = groups.setdefault((p["underlying"], p["expiry"]), {
                "underlying": p["underlying"], "expiry": p["expiry"], "dte": p["dte"], "legs": [],
                "market_value": 0.0, "unrealized_pl": 0.0})
            g["legs"].append(p["symbol"])
            g["market_value"] = round(g["market_value"] + p["market_value"], 2)
            g["unrealized_pl"] = round(g["unrealized_pl"] + p["unrealized_pl"], 2)
        return {"connected": True, "broker": broker.name, "is_paper": broker.is_paper,
                "account": {**account, "can_trade_spreads": account["options_level"] >= 3},
                "positions": rows, "groups": list(groups.values()), "auto_trader": NO_AUTO_TRADER}

    # -- manual trades -------------------------------------------------------
    def trade(self, symbol: str, legs: list[dict], qty: int, limit_price: float, intent: str = "open") -> dict:
        """Validate, risk-check, and send one manual options order (paper unless live is enabled)."""
        symbol = symbol.upper().strip()
        if intent not in ("open", "close"):
            raise ValueError("intent must be 'open' or 'close'")
        if not 1 <= qty <= 100:
            raise ValueError("qty must be between 1 and 100 contracts")
        if not math.isfinite(limit_price) or limit_price == 0:
            raise ValueError("A non-zero limit price is required (options are only traded with limit orders)")
        today = today_new_york()
        parsed = parse_legs(symbol, legs, today)
        if len(parsed) > 1 and len({l.expiry for l in parsed}) > 1:
            raise ValueError("All legs must share one expiry (calendar spreads aren't supported)")
        if len(parsed) == 1 and limit_price < 0:
            raise ValueError("A single-leg order's limit price is the positive price per share")

        structure = structure_name(parsed)
        profile = None
        if intent == "open":
            problem = uncovered_short([(l.kind, l.expiry, l.strike, l.sign * l.ratio) for l in parsed])
            if problem:
                raise ValueError(problem)
            net = limit_price if len(parsed) > 1 else abs(limit_price) * parsed[0].sign
            profile = payoff(parsed, net)
            if not math.isfinite(profile["max_loss"]):
                raise ValueError("This order has unlimited risk; only defined-risk trades are allowed")
            if profile["max_loss"] <= 0:
                raise ValueError("That limit price would lock in a riskless profit, so it can't fill. Check the sign: "
                                 "negative = credit received, positive = debit paid.")
            if profile["max_profit"] <= 0:
                raise ValueError("At that price the trade can't make money at expiry. Check the limit price.")

        broker, client = self._trading_client()
        account_info = client.account()
        if intent == "open":
            needed = 3 if any(l.sign < 0 for l in parsed) else 2
            if account_info["options_level"] < needed:
                raise AccountError(
                    f"Your Alpaca account has options level {account_info['options_level']}; this trade needs level "
                    f"{needed} ({'spreads' if needed == 3 else 'buying calls and puts'}). Request it in Alpaca's "
                    "dashboard (paper accounts can enable it instantly).", 403)
        option_positions = client.positions()
        if intent == "close":
            self._check_close(parsed, qty, option_positions)

        # Risk check: the whole order is one "position" whose size is what it can lose.
        # For a defined-risk trade the capital at risk is the max loss, so the
        # usual per-position and gross-exposure caps apply to that number; the
        # kill switch, user halt, live-money gate and daily-loss rule apply as-is.
        label = f"{symbol} {structure}"[:24]
        if intent == "open":
            per_contract = profile["max_loss"]  # type: ignore[index]
            held: list = []
            order = OrderRequest(label, float(qty), "buy")
        else:
            per_contract = max(abs(limit_price) * 100.0, 1.0)
            held = [Position(label, float(qty), per_contract, per_contract * qty, 0.0)]
            order = OrderRequest(label, float(qty), "sell")
        account = broker.get_account()
        positions = [p for p in broker.get_positions()] + held
        tier = get_tier(self.user.tier)
        limits = RiskLimits(
            max_position_pct=MAX_LOSS_PCT, crypto_enabled=True,
            live_trading_allowed=self.settings.flag_live_trading and (tier.live_trading or self.user.is_master),
            kill_switch=self.settings.trading_kill_switch, user_halted=self.user.trading_halted,
        )
        decision = check_orders([order], account, positions, {label: per_contract}, limits,
                                broker_is_paper=broker.is_paper, day_pnl_pct=self._day_pnl_pct(account.equity))[0]
        approved_qty = int(math.floor(decision.order.qty + 1e-9)) if decision.approved else 0
        reason = decision.reason
        if decision.approved and approved_qty < 1:
            reason = f"One contract would risk more than {MAX_LOSS_PCT:.0%} of the account's equity"
        notes = []
        if decision.approved and 1 <= approved_qty < qty:
            notes.append(f"Reduced from {qty} to {approved_qty} contracts: one trade may risk at most "
                         f"{MAX_LOSS_PCT:.0%} of equity.")

        quotes: dict[str, OptionQuote] = {}
        try:
            quotes = client.snapshots([l.symbol for l in parsed])
        except OptionsAPIError:
            pass  # notional is informational; the order itself doesn't depend on it

        intent_word = {("open", "buy"): "buy_to_open", ("open", "sell"): "sell_to_open",
                       ("close", "buy"): "buy_to_close", ("close", "sell"): "sell_to_close"}
        order_legs = [OrderLeg(l.symbol, l.side, l.ratio, intent_word[(intent, l.side)]) for l in parsed]  # type: ignore[arg-type]
        net_text = (f"net {'credit' if limit_price < 0 else 'debit'} ${abs(limit_price):.2f}/share"
                    if len(parsed) > 1 else f"limit ${abs(limit_price):.2f}/share")
        status, broker_order = "rejected", None
        if decision.approved and approved_qty >= 1:
            try:
                broker_order = client.submit_order(order_legs, approved_qty, limit_price)
                status = broker_order["status"]
                reason = ""
            except (OptionsAPIError, BrokerError) as exc:
                status, reason = "error", str(exc)

        records = []
        for leg in order_legs:
            q = quotes.get(leg.symbol)
            mid = q.mid if q else None
            n = (approved_qty or qty) * leg.ratio_qty
            rec = OrderRecord(
                user_id=self.user.id, strategy_id=None, broker=broker.name, symbol=leg.symbol, side=leg.side,
                qty=float(n), notional=round((mid or 0.0) * 100.0 * n, 2), status=status,
                reason=reason or f"Manual options trade: {structure}, {net_text} ({leg.position_intent.replace('_', ' ')})",
                broker_order_id=broker_order["id"] if broker_order else None,
            )
            self.db.add(rec)
            records.append(rec)
        self.db.flush()

        qty_out = approved_qty or qty
        summary = None
        if profile is not None:
            summary = {"max_loss": round(profile["max_loss"] * qty_out, 2),
                       "max_profit": None if not math.isfinite(profile["max_profit"]) else round(profile["max_profit"] * qty_out, 2),
                       "breakevens": profile["breakevens"]}
        return {
            "status": status, "reason": reason or None, "structure": structure, "intent": intent,
            "symbol": symbol, "qty": qty_out, "requested_qty": qty, "limit_price": limit_price,
            "is_paper": broker.is_paper, "broker": broker.name,
            "order": broker_order, "risk": summary, "notes": notes,
            "records": [{"id": r.id, "symbol": r.symbol, "side": r.side, "qty": r.qty, "notional": r.notional,
                         "status": r.status, "reason": r.reason, "broker_order_id": r.broker_order_id}
                        for r in records],
            "auto_trader": NO_AUTO_TRADER,
        }

    @staticmethod
    def _check_close(parsed: list[ParsedLeg], qty: int, positions: list[dict]) -> None:
        """A close must reduce real positions, and must not leave a naked short behind."""
        held = {p["symbol"]: p["qty"] for p in positions}
        for l in parsed:
            have = held.get(l.symbol, 0.0)
            # Selling to close needs a long position; buying to close needs a short one.
            if (l.side == "sell" and have <= 0) or (l.side == "buy" and have >= 0):
                raise ValueError(f"You have no {'long' if l.side == 'sell' else 'short'} position in {l.symbol} to close")
            if l.ratio * qty > abs(have) + 1e-9:
                raise ValueError(f"You only hold {abs(have):g} of {l.symbol}")
        after = dict(held)
        for l in parsed:
            after[l.symbol] = after[l.symbol] + l.sign * l.ratio * qty
        units = []
        for sym, q in after.items():
            try:
                _, expiry, kind, strike = parse_occ(sym)
            except ValueError:
                continue
            units.append((kind, expiry, strike, q))
        problem = uncovered_short(units)
        if problem:
            raise ValueError("Closing these legs would leave an uncovered short option. Close the short leg too "
                             "(or close the whole spread). " + problem)

    def _day_pnl_pct(self, equity: float) -> float:
        """Today's P&L vs the last equity snapshot before midnight UTC (same rule as TradingService)."""
        midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        prior = self.db.scalar(select(EquitySnapshot).where(
            EquitySnapshot.user_id == self.user.id, EquitySnapshot.created_at < midnight
        ).order_by(EquitySnapshot.created_at.desc()))
        return equity / prior.equity - 1.0 if prior and prior.equity > 0 else 0.0


__all__ = ["NO_AUTO_TRADER", "OptionsService", "clear_caches", "describe_put_spread", "modeled_put_spread",
           "parse_legs", "payoff", "put_spread_from_chain", "structure_name", "uncovered_short"]
