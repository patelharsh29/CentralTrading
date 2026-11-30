"""Portfolio construction: model picks -> volatility-targeted, capped, long-only weights.

This module is pure (no DB, no broker, no network) so the live auto-trader
and the historical backtest build portfolios with *exactly* the same code:
a backtest that sized positions differently from the live trader would be
measuring a different strategy.

The recipe
----------
1. **Select.** Walk the model's picks in rank order, skip excluded symbols,
   symbols without a usable volatility forecast or price, and anything in
   the bottom half of the ranking (``MIN_PERCENTILE``): a long-only book
   should only hold names the model expects to *beat* the average, even if
   the user asked for more positions than that. Take the first
   ``max_positions``.

   Crypto also respects the trend regime (``ml.crypto.regime``; Moskowitz,
   Ooi & Pedersen 2012 time-series momentum, applied to Bitcoin as the
   market): with graded ``exposure`` e in {0, 0.5, 1} the trader holds
   ``ceil(e * max_positions)`` coins *and* targets ``e x`` the volatility,
   so a risk-off market means a smaller book, not the same risk packed into
   fewer coins. ``e = 0`` means hold nothing.

2. **Inverse-vol weights.** ``w_i proportional to 1 / sigma_i`` with
   ``sigma_i`` the annualised HAR-RV forecast (``risk.vol_sizing``; Corsi
   2009). Each holding then contributes the same *stand-alone* risk, the
   "naive risk parity" of Maillard, Roncalli & Teiletche (2010), which is
   robust because it needs no correlation or return estimates (DeMiguel,
   Garlappi & Uppal 2009 show estimated mean-variance weights rarely beat
   simple rules out of sample).

3. **Scale to the volatility target.** With a constant average pairwise
   correlation rho (``ASSUMED_CORRELATION``: 0.5 for US stocks, 0.7 for
   crypto, roughly the long-run averages, and higher for crypto because
   coins move with Bitcoin), the forecast portfolio variance of weights w is

       sigma_p^2 = sum_i (w_i s_i)^2 + rho * sum_{i != j} (w_i s_i)(w_j s_j)
                 = (1 - rho) * sum_i a_i^2 + rho * (sum_i a_i)^2,   a_i = w_i s_i

   Weights are scaled by k so that sigma_p = target
   (``VOL_TARGET[asset_class][risk_level]``; Moreira & Muir 2017 and
   Harvey et al. 2018 on volatility targeting). Because a = f + k g is
   linear in k, the condition is a quadratic in k, solved exactly.

4. **Caps (water-filling).** No holding may exceed ``max_position_pct`` of
   the allocation: capped names are fixed at the cap and k is re-solved for
   the rest, so the freed risk budget goes to the uncapped names, repeating
   until no weight breaks the cap.

5. **No leverage.** If the weights sum to more than 1 (low-vol markets can
   ask for >100% to reach the target) they are scaled down proportionally,
   and the shortfall versus the target is reported, not hidden. Whatever is
   not invested stays in cash.

Weights are fractions of the auto-trader's *allocation* (its dollar budget),
not of the whole account.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

from .schemas import VOL_TARGET, AutoTraderSettings

#: Average pairwise correlation assumed when forecasting portfolio vol.
#: Large-cap US stocks average roughly 0.3-0.5 in normal times and spike
#: towards 0.7+ in sell-offs; 0.5 errs on the side of more diversification
#: being *illusory*. Crypto majors correlate ~0.6-0.8 with each other
#: (Liu, Tsyvinski & Wu 2022 find a single market factor explains most of
#: the cross-section), hence 0.7.
ASSUMED_CORRELATION: dict[str, float] = {"stocks": 0.5, "crypto": 0.7}

#: Only names ranked in the top half of the universe are eligible. A pick at
#: the 40th percentile is a name the model expects to *lag* the average.
MIN_PERCENTILE = 50.0

#: Weights below this fraction of the allocation are dropped: they cost a
#: commission/spread on every rebalance and contribute nothing measurable.
MIN_WEIGHT = 0.002


@dataclass(frozen=True)
class Target:
    symbol: str
    weight: float  # fraction of the allocation
    vol: float  # annualised forecast used for sizing
    rank: int | None = None
    score: float | None = None
    name: str | None = None
    drivers: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["weight"] = round(self.weight, 6)
        d["vol"] = round(self.vol, 4)
        return d


@dataclass(frozen=True)
class PortfolioPlan:
    targets: list[Target]
    target_vol: float  # the requested annual vol (after any regime scaling)
    forecast_vol: float  # forecast annual vol of the final weights
    invested: float  # sum of weights (<= 1)
    correlation: float
    exposure: float  # regime exposure applied (1.0 for stocks)
    notes: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # symbol -> why it wasn't held

    @property
    def weights(self) -> dict[str, float]:
        return {t.symbol: t.weight for t in self.targets}

    def to_dict(self) -> dict:
        return {
            "targets": [t.to_dict() for t in self.targets],
            "target_vol": round(self.target_vol, 4),
            "forecast_vol": round(self.forecast_vol, 4),
            "invested": round(self.invested, 4),
            "correlation": self.correlation,
            "exposure": self.exposure,
            "notes": list(self.notes),
            "skipped": dict(self.skipped),
        }


# ---------------------------------------------------------------------------
# The vol algebra
# ---------------------------------------------------------------------------
def portfolio_vol(weights: Sequence[float], vols: Sequence[float], rho: float) -> float:
    """Forecast annual vol of long-only weights under constant correlation ``rho``."""
    a = [w * s for w, s in zip(weights, vols, strict=True)]
    var = (1.0 - rho) * sum(x * x for x in a) + rho * sum(a) ** 2
    return math.sqrt(max(var, 0.0))


def _solve_scale(fixed: Sequence[float], free: Sequence[float], target: float, rho: float) -> float:
    """Largest k >= 0 with vol(fixed names, k x free names) == target.

    ``fixed`` and ``free`` are the risk contributions (weight x vol) of two
    *disjoint* groups of holdings, so the elementwise cross term
    sum_i f_i g_i of the general formula is zero and only the correlation
    term rho * (sum f)(sum g) links them. Returns 0 when the fixed part alone
    already reaches the target, and inf when the free part carries no risk.
    """
    sg, sf = sum(free), sum(fixed)
    A = (1 - rho) * sum(g * g for g in free) + rho * sg * sg
    B = 2 * rho * sf * sg
    C = (1 - rho) * sum(f * f for f in fixed) + rho * sf * sf - target * target
    if A <= 0:
        return math.inf
    if C >= 0:
        return 0.0
    disc = B * B - 4 * A * C  # > 0 because A > 0 and C < 0
    return (-B + math.sqrt(disc)) / (2 * A)


def vol_target_weights(vols: Sequence[float], target_vol: float, rho: float, cap: float,
                       max_total: float = 1.0) -> list[float]:
    """Inverse-vol weights scaled to ``target_vol``, each <= ``cap``, sum <= ``max_total``.

    See the module docstring (steps 2-5). Inputs must be positive and finite.
    """
    n = len(vols)
    if n == 0 or target_vol <= 0:
        return [0.0] * n
    if any(not (math.isfinite(s) and s > 0) for s in vols):
        raise ValueError("vols must be positive and finite")
    capped: set[int] = set()
    w = [0.0] * n
    # Each pass caps at least one more name, so n passes always suffice.
    for _ in range(n + 1):
        free_idx = [i for i in range(n) if i not in capped]
        if not free_idx:
            break
        fixed = [cap * vols[i] for i in capped]
        # Inverse-vol base weights => every free name has unit risk contribution.
        k = _solve_scale(fixed, [1.0] * len(free_idx), target_vol, rho)
        for i in capped:
            w[i] = cap
        for i in free_idx:
            w[i] = (k / vols[i]) if math.isfinite(k) else cap
        over = [i for i in free_idx if w[i] > cap + 1e-12]
        if not over:
            break
        capped.update(over)
    w = [min(x, cap) for x in w]
    total = sum(w)
    if total > max_total > 0:
        w = [x * max_total / total for x in w]
    return w


# ---------------------------------------------------------------------------
# Picks -> plan
# ---------------------------------------------------------------------------
def regime_exposure(regime: Mapping | None) -> float:
    """Graded exposure from a crypto regime dict (falls back to risk_on as 1/0)."""
    if not regime:
        return 1.0
    e = regime.get("exposure")
    if e is None:
        return 1.0 if regime.get("risk_on") else 0.0
    try:
        e = float(e)
    except (TypeError, ValueError):
        return 0.0
    return min(max(e, 0.0), 1.0) if math.isfinite(e) else 0.0


def build_portfolio(picks: Iterable[Mapping], vols: Mapping[str, float | None], settings: AutoTraderSettings,
                    asset_class: str, *, regime: Mapping | None = None,
                    prices: Mapping[str, float] | None = None) -> PortfolioPlan:
    """Turn ranked ``picks`` (ModelRun "picks" entries) into target weights.

    ``vols`` holds the annualised forecast per symbol (HAR by default);
    ``prices``, when given, also excludes symbols that can't be priced
    right now (an order without a price would be rejected anyway).
    ``regime`` (crypto) is the ``ml.crypto.regime`` dict.
    """
    if asset_class not in VOL_TARGET:
        raise ValueError(f"unknown asset class {asset_class!r}")
    rho = ASSUMED_CORRELATION[asset_class]
    exposure = regime_exposure(regime) if asset_class == "crypto" else 1.0
    base_target = VOL_TARGET[asset_class][settings.risk_level]
    target_vol = base_target * exposure
    excluded = set(settings.exclude)
    notes: list[str] = []
    skipped: dict[str, str] = {}

    n_max = settings.max_positions
    if asset_class == "crypto" and exposure < 1.0:
        n_max = math.ceil(settings.max_positions * exposure)
        if exposure <= 0:
            notes.append("Crypto trend is risk-off (Bitcoin below its 50-day average and down over 28 days): "
                         "holding no coins.")
        else:
            notes.append(f"Crypto trend is mixed: holding at most {n_max} coins at {exposure:.0%} of the usual risk.")

    ordered = sorted((p for p in picks if p.get("symbol")),
                     key=lambda p: (p.get("rank") if p.get("rank") is not None else 10**9, str(p["symbol"])))
    chosen: list[Mapping] = []
    for p in ordered:
        if len(chosen) >= n_max:
            break
        sym = str(p["symbol"])
        pct = p.get("percentile")
        if sym in excluded:
            skipped[sym] = "excluded by you"
            continue
        if pct is not None and float(pct) < MIN_PERCENTILE:
            break  # ranked list: everything after this is below the median too
        v = vols.get(sym)
        if v is None or not math.isfinite(float(v)) or float(v) <= 0:
            skipped[sym] = "no volatility forecast (not enough price history)"
            continue
        if prices is not None and not (prices.get(sym) or 0) > 0:
            skipped[sym] = "no current price"
            continue
        chosen.append(p)

    if not chosen:
        if exposure > 0:
            notes.append("No eligible picks to hold right now.")
        return PortfolioPlan([], target_vol, 0.0, 0.0, rho, exposure, notes, skipped)
    if len(chosen) < n_max and exposure > 0:
        notes.append(f"Only {len(chosen)} names are in the top half of the ranking with a usable forecast "
                     f"(you allowed {n_max}).")

    sig = [float(vols[str(p["symbol"])]) for p in chosen]
    if len(chosen) == 1 and chosen[0].get("is_index"):
        # Index mode (no model has shown skill): one diversified fund, so the
        # per-holding cap (meant to stop one *stock* dominating) doesn't apply.
        # Size it by the vol target alone, never above 100% (no leverage).
        w = [min(1.0, target_vol / sig[0])]
    else:
        w = vol_target_weights(sig, target_vol, rho, settings.max_position_pct)
    targets = [Target(symbol=str(p["symbol"]), weight=wi, vol=si, rank=p.get("rank"), score=p.get("score"),
                      name=p.get("name"), drivers=list(p.get("drivers") or []))
               for p, wi, si in zip(chosen, w, sig, strict=True) if wi >= MIN_WEIGHT]
    final_w = [t.weight for t in targets]
    final_s = [t.vol for t in targets]
    fvol = portfolio_vol(final_w, final_s, rho) if targets else 0.0
    invested = sum(final_w)
    if target_vol > 0 and fvol < target_vol * 0.98:
        why = "fully invested" if invested >= 0.999 else f"each holding is capped at {settings.max_position_pct:.0%}"
        notes.append(f"Forecast risk {fvol:.1%} is below the {target_vol:.1%} target because the book is {why} "
                     "(no leverage is used).")
    return PortfolioPlan(targets, target_vol, fvol, invested, rho, exposure, notes, skipped)


__all__ = [
    "ASSUMED_CORRELATION", "MIN_PERCENTILE", "MIN_WEIGHT", "PortfolioPlan", "Target", "build_portfolio",
    "portfolio_vol", "regime_exposure", "vol_target_weights",
]
