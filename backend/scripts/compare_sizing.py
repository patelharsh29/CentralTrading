"""Inverse-vol vs mean-variance sizing on the same out-of-sample crypto predictions.

    python scripts/compare_sizing.py [--ic 0.05]

Uses the dev database's daily bars for the 30 most liquid coins, runs the
production crypto walk-forward once, then backtests both sizing methods on
identical predictions, regime filter and costs. The only difference is how
the picks are weighted.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone

from central_trading.autotrader.backtest import simulate_autotrader
from central_trading.autotrader.schemas import AutoTraderSettings
from central_trading.autotrader.service import BENCHMARK, ModelService, vol_fn_for
from central_trading.config import get_settings
from central_trading.db import init_db
from central_trading.ml.crypto import market_close, regime_series, walk_forward_crypto


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ic", type=float, nargs="+", default=[0.02, 0.05, 0.10])
    args = ap.parse_args()
    init_db()
    settings = get_settings()
    ms = ModelService(settings)
    symbols = ms.universe_symbols("crypto")
    now = datetime.now(timezone.utc)
    panel = ms.universe.daily_panel([*symbols, BENCHMARK["crypto"]],
                                    now - timedelta(days=round(365.25 * settings.model_history_years)), now)
    ranked = {s: df for s, df in panel.items() if s in symbols}
    btc = panel[BENCHMARK["crypto"]]["close"]
    wf = walk_forward_crypto(ranked, models=ms.models, btc=None)
    exposure = regime_series(market_close(ranked, None)[0].dropna())["exposure"]
    base = dict(settings=AutoTraderSettings(allocation=100_000), benchmark=btc, benchmark_name="BTC/USD",
                exposure=exposure, vol_fn=vol_fn_for("crypto", settings.vol_model), capital=100_000)
    rows = {"inverse_vol": simulate_autotrader(wf["predictions"], ranked, "crypto", **base)["metrics"]}
    for ic in args.ic:
        rows[f"mean_variance_ic{ic}"] = simulate_autotrader(wf["predictions"], ranked, "crypto", method="mean_variance",
                                                            ic=ic, **base)["metrics"]
    keys = ["cagr", "vol", "sharpe", "max_drawdown", "turnover_annual", "cost_drag_annual", "avg_positions",
            "avg_invested"]
    print(f"{'method':<24}" + "".join(f"{k:>15}" for k in keys))
    for name, m in rows.items():
        print(f"{name:<24}" + "".join(f"{m.get(k, float('nan')):>15.3f}" for k in keys))
    print(json.dumps({"ml_track_record": wf["track_record"]}, default=str)[:400])


if __name__ == "__main__":
    main()
