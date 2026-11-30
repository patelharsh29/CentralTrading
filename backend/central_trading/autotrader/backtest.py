"""Historical simulation of an auto-trader, from out-of-sample model scores only.

What it answers: "if this auto-trader had been running, with these settings,
over the years the model was *not* trained on, what would it have earned
after costs, and was that better than just buying the market?"

How (and why it can be trusted):

* **Only out-of-sample scores.** The scores come from the walk-forward
  predictions of ``ml.stocks.walk_forward_rank`` / ``ml.crypto.
  walk_forward_crypto``: every score on date t was produced by a model
  trained only on labels fully realised before t (purged walk-forward,
  Lopez de Prado 2018, *AFML* ch. 7). Feeding in-sample scores to a
  backtest is the classic way to manufacture a great-looking equity curve.
* **The live construction code.** Each rebalance calls
  ``autotrader.portfolio.build_portfolio``, the function the live trader
  uses: same selection, inverse-vol weights, vol target, caps, crypto
  regime, no leverage. Volatility forecasts are the causal HAR-RV series
  (``risk.vol_sizing``), so the size taken on day t uses data up to t only.
* **Costs.** Every dollar traded pays ``cost_bps`` (5 bps stocks, 15 bps
  crypto: roughly half-spread + impact for liquid large caps and for
  top-30 coins on a major venue; Frazzini, Israel & Moskowitz 2018 measure
  ~10-20 bps *round-trip* for large institutional equity trades).
* **Benchmarks.** Buy-and-hold SPY (stocks) or BTC (crypto), and the
  equal-weight universe (the average stock/coin the model chose from,
  rebalanced daily). Beating SPY with a factor tilt can just be a small-cap
  or beta bet; beating the *universe* isolates the model's selection skill.

Stated limitations (also returned in ``notes``): the universe is today's
liquid names, so history has survivorship bias, which flatters every line
including the universe benchmark; decisions and fills both use the same
daily close (no intraday slippage beyond ``cost_bps``); uninvested cash
earns nothing; Sharpe uses a zero risk-free rate. The backtest compounds
(positions are sized off current equity), whereas the live trader manages
a fixed dollar allocation.

Output is the ModelRun "backtest" format:
``{"as_of", "curve": [{"date", "equity", "benchmark", "universe"}], "metrics", "benchmark_metrics",
"universe_metrics", "notes", ...}``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .portfolio import build_portfolio
from .schemas import VOL_TARGET, AutoTraderSettings

#: One-way trading cost per dollar traded (spec: 5 bps stocks, 15 bps crypto).
COST_BPS: dict[str, float] = {"stocks": 5.0, "crypto": 15.0}
PERIODS_PER_YEAR: dict[str, int] = {"stocks": 252, "crypto": 365}
#: Rebalance every 5 bars (one trading week for stocks, five days for crypto).
REBALANCE_EVERY = 5
#: Candidates considered per rebalance beyond ``max_positions`` (exclusions,
#: names without a forecast). Keeps vol forecasts to the names that matter.
CANDIDATE_BUFFER = 10
#: Curve points are thinned to at most this many for the JSON payload (the
#: metrics are always computed on the full daily series).
MAX_CURVE_POINTS = 800

VolFn = Callable[[pd.DataFrame], pd.Series]


def _day_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Tz-aware UTC midnight timestamps, so panels and predictions line up exactly."""
    ts = pd.DatetimeIndex(idx)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    return ts.floor("D")


def _daily(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = _day_index(out.index)
    return out[~out.index.duplicated(keep="last")].sort_index()


def performance(equity: pd.Series, periods_per_year: int) -> dict:
    """Standard summary of a daily equity curve (zero risk-free rate)."""
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return {"days": int(len(equity))}
    rets = equity.pct_change().dropna()
    years = len(rets) / periods_per_year
    total = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else None
    vol = float(rets.std(ddof=1) * math.sqrt(periods_per_year)) if len(rets) > 2 else None
    sharpe = float(rets.mean() / rets.std(ddof=1) * math.sqrt(periods_per_year)) \
        if len(rets) > 2 and rets.std(ddof=1) > 0 else None
    dd = float((equity / equity.cummax() - 1.0).min())
    return {
        "days": int(len(equity)),
        "years": round(years, 2),
        "total_return": round(total, 4),
        "cagr": round(cagr, 4) if cagr is not None else None,
        "vol": round(vol, 4) if vol is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "max_drawdown": round(dd, 4),
    }


def _thin(points: list[dict], limit: int = MAX_CURVE_POINTS) -> list[dict]:
    if len(points) <= limit:
        return points
    step = math.ceil(len(points) / limit)
    kept = points[::step]
    if kept[-1] is not points[-1]:
        kept.append(points[-1])
    return kept


class _LazyVols:
    """Vol forecast series per symbol, computed on first use (only for names that get considered)."""

    def __init__(self, panel: Mapping[str, pd.DataFrame], vol_fn: VolFn,
                 precomputed: Mapping[str, pd.Series] | None = None) -> None:
        self.panel, self.vol_fn = panel, vol_fn
        self.cache: dict[str, pd.Series] = {}
        for s, v in (precomputed or {}).items():
            self.cache[s] = pd.Series(v.to_numpy(), index=_day_index(v.index))

    def at(self, symbol: str, day: pd.Timestamp) -> float | None:
        if symbol not in self.cache:
            df = self.panel.get(symbol)
            if df is None or df.empty:
                self.cache[symbol] = pd.Series(dtype=float)
            else:
                v = self.vol_fn(df)
                self.cache[symbol] = pd.Series(v.to_numpy(), index=_day_index(v.index))
        s = self.cache[symbol]
        if s.empty:
            return None
        # Latest forecast at or before ``day`` (asof is causal by construction).
        val = s.loc[:day].dropna()
        return float(val.iloc[-1]) if len(val) else None


def _mv_target(cands, vols, recent_rets, settings, target_vol, prev, ic, bps, ppy, equity) -> dict:
    """Dollar targets from the mean-variance optimiser over the candidate list."""
    from ..risk.optimizer import grinold_alpha, mean_variance_weights, shrunk_covariance

    usable = [p for p in cands[:settings.max_positions * 2]
              if vols.get(p["symbol"]) and np.isfinite(vols[p["symbol"]]) and p["symbol"] in recent_rets]
    if len(usable) < 2:
        return {}
    syms = [p["symbol"] for p in usable]
    rets = recent_rets[syms]
    if rets.notna().sum().min() < 40:  # too little history for a covariance
        return {}
    cov, shrink = shrunk_covariance(rets, ppy)
    alpha = grinold_alpha([p["score"] for p in usable], [vols[s] for s in syms], ic)
    res = mean_variance_weights(syms, alpha, cov, target_vol=target_vol, max_weight=settings.max_position_pct,
                                prev=prev, cost=bps / 1e4, shrinkage=shrink)
    return {s: w * equity for s, w in res.weights.items()}


def simulate_autotrader(predictions: pd.DataFrame, panel: Mapping[str, pd.DataFrame], asset_class: str, *,
                        score_col: str = "score", settings: AutoTraderSettings | None = None,
                        benchmark: pd.Series | None = None, benchmark_name: str | None = None,
                        exposure: pd.Series | None = None, vol_fn: VolFn | None = None,
                        vols: Mapping[str, pd.Series] | None = None, rebalance_every: int = REBALANCE_EVERY,
                        cost_bps: float | None = None, capital: float = 100_000.0,
                        model_used: str | None = None, method: str = "inverse_vol", ic: float = 0.05,
                        cov_window: int = 126) -> dict:
    """Simulate the auto-trader on out-of-sample ``predictions`` (see the module docstring).

    ``predictions`` has columns date, symbol and ``score_col`` (higher =
    better). ``panel`` holds daily OHLCV per symbol; ``benchmark`` is a
    close series (SPY or BTC); ``exposure`` the crypto regime exposure per
    day (``ml.crypto.regime_series(...)["exposure"]``). ``vol_fn`` maps a
    symbol's bars to its causal annualised vol series (default HAR).

    ``method``: "inverse_vol" (production sizing, ``build_portfolio``) or
    "mean_variance" (``risk.optimizer``: Grinold alphas with information
    coefficient ``ic``, Ledoit-Wolf covariance of the last ``cov_window``
    days, costs in the objective). Same predictions, same costs, so the two
    are directly comparable.
    """
    if asset_class not in VOL_TARGET:
        raise ValueError(f"unknown asset class {asset_class!r}")
    settings = settings or AutoTraderSettings(allocation=capital)
    ppy = PERIODS_PER_YEAR[asset_class]
    bps = COST_BPS[asset_class] if cost_bps is None else cost_bps
    if vol_fn is None:
        from ..risk.vol_sizing import har_vol_series

        def vol_fn(df: pd.DataFrame) -> pd.Series:
            return har_vol_series(df, periods_per_year=ppy, train_window=504 if asset_class == "crypto" else None)

    base: dict = {"as_of": datetime.now(timezone.utc).isoformat(), "asset_class": asset_class,
                  "model_used": model_used, "score": score_col, "curve": [], "metrics": {},
                  "benchmark_metrics": {}, "universe_metrics": {}, "benchmark": benchmark_name,
                  "settings": settings.model_dump(mode="json"),
                  "assumptions": {"cost_bps": bps, "rebalance_every": rebalance_every,
                                  "target_vol": VOL_TARGET[asset_class][settings.risk_level],
                                  "periods_per_year": ppy},
                  "notes": []}
    if predictions is None or len(predictions) == 0 or score_col not in predictions:
        base["notes"].append("No out-of-sample predictions yet, so there is nothing to backtest.")
        return base

    daily = {s: _daily(df) for s, df in panel.items() if df is not None and not df.empty and "close" in df}
    if not daily:
        base["notes"].append("No price history for the universe.")
        return base
    closes = pd.DataFrame({s: df["close"].astype(float) for s, df in daily.items()}).sort_index()
    preds = predictions[["date", "symbol", score_col]].dropna(subset=[score_col]).copy()
    preds["date"] = _day_index(preds["date"])
    preds = preds[preds["symbol"].isin(closes.columns)]
    pred_days = pd.DatetimeIndex(sorted(preds["date"].unique()))
    if len(pred_days) == 0:
        base["notes"].append("No out-of-sample predictions overlap the price history.")
        return base

    days = closes.index[(closes.index >= pred_days[0])]
    # Held positions are valued at their last known close through a missing
    # bar (a halted stock doesn't lose its value for a day); returns therefore
    # use forward-filled closes, which is causal.
    rets = closes.ffill().pct_change().reindex(days).fillna(0.0)
    all_rets = closes.pct_change(fill_method=None)  # full history: the optimiser's covariance looks back
    raw_rets = all_rets.reindex(days)
    pred_set = set(pred_days)
    reb_days = [d for d in days if d in pred_set][:: max(1, rebalance_every)]
    reb_set = set(reb_days)
    by_day = {d: g for d, g in preds.groupby("date", sort=False)}
    exp = None
    if exposure is not None and asset_class == "crypto":
        exp = pd.Series(exposure.to_numpy(dtype=float), index=_day_index(exposure.index))
    lazy = _LazyVols(daily, vol_fn, vols)
    n_cands = settings.max_positions + len(settings.exclude) + CANDIDATE_BUFFER

    cash, pos = capital, {}  # pos: symbol -> dollar value
    equity_path, turnover_total, cost_total = [], 0.0, 0.0
    n_held, invested_path, plan_vols = [], [], []
    for d in days:
        r = rets.loc[d]
        for s in list(pos):
            pos[s] *= 1.0 + float(r.get(s, 0.0))
        if d in reb_set and d in by_day:
            equity = cash + sum(pos.values())
            g = by_day[d].sort_values(score_col, ascending=False, kind="stable")
            n = len(g)
            ranked = []
            for i, (sym, sc) in enumerate(zip(g["symbol"], g[score_col], strict=True), start=1):
                ranked.append({"symbol": sym, "score": float(sc), "rank": i,
                               "percentile": 100.0 if n == 1 else 100.0 * (n - i) / (n - 1),
                               "is_index": model_used == "index"})
            cands = ranked[:n_cands]
            vols_d = {p["symbol"]: lazy.at(p["symbol"], d) for p in cands}
            reg = None
            if exp is not None:
                e = exp.loc[:d].dropna()
                reg = {"exposure": float(e.iloc[-1]) if len(e) else 0.0}
            plan = build_portfolio(cands, vols_d, settings, asset_class, regime=reg)
            target = {t.symbol: t.weight * equity for t in plan.targets}
            if method == "mean_variance" and plan.exposure > 0:
                target = _mv_target(cands, vols_d, all_rets.loc[:d].tail(cov_window), settings, plan.target_vol,
                                    {s: v / equity for s, v in pos.items()}, ic, bps, ppy, equity)
            traded = sum(abs(target.get(s, 0.0) - pos.get(s, 0.0)) for s in set(target) | set(pos))
            cost = traded * bps / 1e4
            turnover_total += traded / max(equity, 1e-9)
            cost_total += cost / max(equity, 1e-9)
            pos = {s: v for s, v in target.items() if v > 0}
            cash = equity - sum(pos.values()) - cost
            plan_vols.append(plan.target_vol)
        eq = cash + sum(pos.values())
        equity_path.append(eq)
        n_held.append(len(pos))
        invested_path.append(sum(pos.values()) / eq if eq > 0 else 0.0)

    equity = pd.Series(equity_path, index=days)
    universe_ret = raw_rets.mean(axis=1, skipna=True).fillna(0.0)
    universe = capital * (1.0 + universe_ret).cumprod()
    bench = None
    if benchmark is not None and len(benchmark.dropna()):
        b = pd.Series(benchmark.to_numpy(dtype=float), index=_day_index(benchmark.index))
        b = b[~b.index.duplicated(keep="last")].sort_index().reindex(days).ffill().bfill()
        if b.notna().all() and b.iloc[0] > 0:
            bench = capital * b / b.iloc[0]

    years = max(len(days) / ppy, 1e-9)
    metrics = performance(equity, ppy)
    metrics.update({
        "turnover_annual": round(turnover_total / years, 2),
        "cost_drag_annual": round(cost_total / years, 4),
        "avg_positions": round(float(np.mean(n_held)), 1) if n_held else 0.0,
        "avg_invested": round(float(np.mean(invested_path)), 3) if invested_path else 0.0,
        "target_vol": round(float(np.mean(plan_vols)), 4) if plan_vols else None,
        "rebalances": len(reb_days),
        "start": days[0].isoformat(), "end": days[-1].isoformat(),
    })
    bench_metrics = performance(bench, ppy) if bench is not None else {}
    uni_metrics = performance(universe, ppy)
    if bench_metrics.get("cagr") is not None and metrics.get("cagr") is not None:
        metrics["excess_cagr_vs_benchmark"] = round(metrics["cagr"] - bench_metrics["cagr"], 4)
    if uni_metrics.get("cagr") is not None and metrics.get("cagr") is not None:
        metrics["excess_cagr_vs_universe"] = round(metrics["cagr"] - uni_metrics["cagr"], 4)

    curve = [{"date": d.date().isoformat(), "equity": round(float(equity.loc[d]), 2),
              "benchmark": round(float(bench.loc[d]), 2) if bench is not None else None,
              "universe": round(float(universe.loc[d]), 2)} for d in days]
    notes = [
        "Scores are out-of-sample: each date's ranking came from a model trained only on earlier, fully "
        "realised returns.",
        f"Rebalanced every {rebalance_every} {'trading days' if asset_class == 'stocks' else 'days'} with the same "
        f"sizing code as the live auto-trader; {bps:g} bps cost on every dollar traded.",
        "Survivorship bias: the universe is today's most liquid names, which flatters all three lines.",
        "Decisions and fills use the same daily close; cash earns nothing; Sharpe uses a 0% risk-free rate.",
    ]
    if asset_class == "crypto" and exp is not None:
        notes.append("Coins held and risk taken shrink when the Bitcoin trend regime is mixed or risk-off.")
    if metrics.get("excess_cagr_vs_universe") is not None:
        verdict = "beat" if metrics["excess_cagr_vs_universe"] > 0 else "did not beat"
        notes.append(f"After costs the auto-trader {verdict} the equal-weight universe "
                     f"({metrics['excess_cagr_vs_universe']:+.1%} a year).")
    base.update(curve=_thin(curve), metrics=metrics, benchmark_metrics=bench_metrics,
                universe_metrics=uni_metrics, notes=notes)
    return base


__all__ = ["COST_BPS", "PERIODS_PER_YEAR", "REBALANCE_EVERY", "performance", "simulate_autotrader"]
