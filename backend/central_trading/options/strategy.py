"""Rules for the volatility-premium options strategy.

What the evidence supports, and where each rule comes from:

* **Sell options, don't buy them.** Implied volatility exceeds subsequently
  realized volatility on average (the variance risk premium: Carr & Wu 2009;
  Bakshi & Kapadia 2003; Bollerslev, Tauchen & Zhou 2009). Option *buyers*
  lose on average (Coval & Shumway 2001), and retail directional option
  buying loses the most (Bryzgalova, Pavlova & Sikorskaya 2023).
* **Always defined risk.** Short-volatility returns are negatively skewed,
  with rare, violent losses (Taleb, *Dynamic Hedging*; Feb 2018 and Mar 2020).
  Every short option is paired with a further-OTM long option, so the worst
  case per trade is known before entry.
* **Only when options look expensive.** Enter when implied vol exceeds the
  model's forecast of realized vol by a margin. This is the IV-minus-forecast
  spread that predicts option returns (Goyal & Saretto 2009) and is
  Sinclair's core rule (*Volatility Trading*; *Positional Option Trading*).
* **Not in stressed markets.** When VIX trades above VIX3M (an inverted
  term structure), short-vol returns are poor and crashes cluster
  (Simon & Campasano 2014). Stand aside.
* **Manage winners and time.** Take profit at 50% of the credit and exit by
  21 days to expiry, before gamma risk accelerates. Stop out at a loss of
  2x the credit. These are standard practitioner rules (Sinclair 2020 tests
  variants). They trade a little expected return for a lot less variance.
* **Size by maximum loss.** Each position risks a fixed small fraction of
  equity, with a cap on positions open at once and entries staggered.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Literal

Structure = Literal["put_spread", "iron_condor", "cash_secured_put"]


@dataclass(frozen=True)
class SpreadRules:
    structure: Structure = "put_spread"
    short_delta: float = 0.20  # short put ~20 delta (~1 std dev OTM)
    long_delta: float = 0.10  # long put wing: near enough that credit/width stays worthwhile
    call_short_delta: float = 0.15  # iron condor call side
    call_long_delta: float = 0.07
    dte_target: int = 45
    exit_dte: int = 21
    profit_take: float | None = 0.50  # close when half the credit is captured (None = hold)
    stop_multiple: float | None = 2.0  # close when the loss reaches 2x the credit (None = no stop)
    risk_per_trade: float = 0.02  # max loss per position, fraction of equity
    max_open: int = 3
    min_days_between_entries: int = 7
    min_credit_ratio: float = 0.05  # sanity floor against degenerate trades (credit >= 5% of width)
    vrp_margin: float = 0.10  # implied vol must exceed forecast vol by >= 10%
    require_contango: bool = True
    use_filters: bool = True  # False = sell on every opportunity (the "no model" baseline)


RISK_LEVELS: dict[str, dict] = {
    "conservative": {"risk_per_trade": 0.01, "max_open": 3},
    "moderate": {"risk_per_trade": 0.02, "max_open": 3},
    "aggressive": {"risk_per_trade": 0.04, "max_open": 4},
}


def rules_for(structure: Structure = "put_spread", risk_level: str = "moderate", use_filters: bool = True) -> SpreadRules:
    return replace(SpreadRules(structure=structure, use_filters=use_filters), **RISK_LEVELS[risk_level])


# CBOE PUT index methodology (sell a 1-month at-the-money put, hold to
# expiry, fully collateralised in T-bills). Used to check the simulator
# against a real, published index. Not offered as a product: it has the
# full downside of owning the market.
PUT_INDEX_RULES = SpreadRules(structure="cash_secured_put", dte_target=30, exit_dte=0, profit_take=None,
                              stop_multiple=None, risk_per_trade=1.0, max_open=1, min_days_between_entries=25,
                              min_credit_ratio=0.0, use_filters=False)


def entry_decision(atm_iv: float, forecast_vol: float, vix: float, vix3m: float | None, rules: SpreadRules) -> tuple[bool, list[str]]:
    """Should we sell premium today? Returns (decision, human-readable reasons)."""
    reasons = []
    rich = atm_iv >= forecast_vol * (1 + rules.vrp_margin)
    premium = atm_iv / forecast_vol - 1 if forecast_vol > 0 else 0.0
    reasons.append(
        f"Options price {atm_iv:.1%} volatility vs our forecast of {forecast_vol:.1%} "
        f"({premium:+.0%}): {'expensive enough to sell' if rich else 'not expensive enough'}"
    )
    calm = vix3m is None or vix <= vix3m
    if vix3m is not None:
        reasons.append(f"VIX {vix:.1%} vs 3-month VIX {vix3m:.1%}: {'calm (contango)' if calm else 'stressed (inverted) - stand aside'}")
    if not rules.use_filters:
        return True, reasons + ["Filters off: selling regardless"]
    return rich and (calm or not rules.require_contango), reasons


def expiry_near(today: date, dte_target: int, min_dte: int) -> date:
    """The Friday closest to ``today + dte_target`` days, at least ``min_dte`` away."""
    target = today + timedelta(days=dte_target)
    friday = target + timedelta(days=(4 - target.weekday()) % 7)
    if (friday - target).days > 3:
        friday -= timedelta(days=7)
    while (friday - today).days < min_dte:
        friday += timedelta(days=7)
    return friday
