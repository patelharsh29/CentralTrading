"""The stock model on 30 years of point-in-time S&P 500 data (research only).

    python -m central_trading.ml.research.long_history --models lightgbm ridge [--fundamentals]

Why: the live model has ~5 years of Alpaca history, i.e. ~50 independent
monthly predictions, too few to tell an IC of 0.02 from zero (its standard
error is ~0.14/sqrt(50) ~ 0.02). 1996-today gives ~350 months: the same
edge becomes detectable.

Data (see ``ingestion.history``):
* prices: Yahoo daily, adjusted; every stock that was ever in the S&P 500;
* universe: point-in-time S&P 500 membership, so each month ranks only that
  month's members (no survivor-only universe);
* market: SPY, with the S&P 500 index before SPY existed;
* ``--fundamentals``: SEC EDGAR point-in-time factors (from 2009-2011).

The last ``LOCKBOX_MONTHS`` are held out exactly as in ``tune`` (purged).
Results are logged to MLflow and written to ``<data>/research/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import pandas as pd

from ...config import DATA_DIR
from ..stocks import StockDataset, prepare_dataset, walk_forward_rank
from . import lockbox, stats, tracking

log = logging.getLogger(__name__)
START = "1995-01-01"  # a year of warm-up before membership begins (1996)


def load_panel(start: str = START) -> tuple[dict[str, pd.DataFrame], pd.Series, pd.DataFrame, pd.DataFrame]:
    """(panel, market close, membership, traded-price close) from the local history caches."""
    from ...ingestion.history.sp500 import membership
    from ...ingestion.history.yahoo import YahooHistory

    yh = YahooHistory()
    member = membership()
    t0 = pd.Timestamp(start, tz="UTC")
    panel, raw = {}, {}
    for sym in member.columns:
        df = yh.cached(sym)
        if df is None or df.empty:
            continue
        df = df[df.index >= t0]
        if len(df) > 260:
            panel[sym] = df[["open", "high", "low", "close", "volume"]]
            if "close_raw" in df:
                raw[sym] = df["close_raw"]
    spy, gspc = yh.cached("SPY"), yh.cached("^GSPC")
    market = gspc["close"] if spy is None else spy["close"]
    if spy is not None and gspc is not None:  # index before SPY's 1993 launch, rescaled to SPY after
        ratio = (spy["close"] / gspc["close"].reindex(spy.index)).dropna().iloc[0]
        market = pd.concat([gspc["close"][gspc.index < spy.index[0]] * ratio, spy["close"]])
    market = market[market.index >= t0]
    log.info("panel: %d of %d ever-members have prices", len(panel), len(member.columns))
    return panel, market, member, pd.DataFrame(raw)


def fundamentals(close_raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from ...ingestion.history.sec import SecClient, build_features, company_series

    client = SecClient()
    ciks = client.ticker_map()
    series = {}
    for sym in close_raw.columns:
        cik = ciks.get(sym)
        facts = client.facts(cik, max_age_days=365) if cik else None
        if facts:
            series[sym] = company_series(facts)
    log.info("fundamentals for %d of %d symbols", len(series), close_raw.shape[1])
    return build_features(series, close_raw)


def build_dataset(with_fundamentals: bool = False, horizon: int = 21) -> tuple[StockDataset, dict]:
    panel, market, member, close_raw = load_panel()
    extra = fundamentals(close_raw) if with_fundamentals else None
    ds = prepare_dataset(panel, market, horizon, membership=member, extra=extra)
    info = {"symbols_with_prices": len(panel), "ever_members": member.shape[1],
            "start": str(ds.dates.min().date()) if len(ds.dates) else None,
            "end": str(ds.dates.max().date()) if len(ds.dates) else None,
            "rows": len(ds.features), "features": list(ds.features.columns)}
    return ds, info


def run(models: list[str], with_fundamentals: bool, train_years: float | None, retrain_every: int,
        max_train_rows: int) -> dict:
    t0 = time.monotonic()
    ds, info = build_dataset(with_fundamentals)
    research, start = lockbox.cut(ds)
    log.info("dataset %s; research ends %s; built in %.0fs", info, start.date(), time.monotonic() - t0)
    params = {"models": ",".join(models), "fundamentals": with_fundamentals, "train_years": train_years,
              "retrain_every": retrain_every, "max_train_rows": max_train_rows, **{k: v for k, v in info.items()
                                                                                   if k != "features"}}
    with tracking.run("stocks-long-history", f"wf-{datetime.now(timezone.utc):%Y%m%d-%H%M}", params=params) as tr:
        wf = walk_forward_rank(None, None, horizon=ds.horizon, models=models, dataset=research,
                               train_years=train_years, retrain_every=retrain_every, max_train_rows=max_train_rows)
        track = wf["track_record"]
        per_model = {m["name"]: m for m in wf["models"]}
        tr.metrics({"mean_ic": track.get("mean_ic"), "t_stat": track.get("t_stat"),
                    "factor_mean_ic": wf["factor"]["track_record"].get("mean_ic"),
                    "factor_t": wf["factor"]["track_record"].get("t_stat"),
                    **{f"{k}_ic": v.get("mean_ic") for k, v in per_model.items()}})
    pred = wf["predictions"]
    by_era = {}
    for name, lo, hi in (("1997-2007", "1997", "2007-12-31"), ("2008-2015", "2008", "2015-12-31"),
                         ("2016-now", "2016", "2100")):
        p = pred[(pd.to_datetime(pred["date"]) >= pd.Timestamp(lo, tz="UTC")) &
                 (pd.to_datetime(pred["date"]) <= pd.Timestamp(hi, tz="UTC"))]
        from ..evaluation import ic_summary, rank_ic_by_date

        by_era[name] = {"ensemble": ic_summary(rank_ic_by_date(p.dropna(subset=["fwd"])), ds.horizon),
                        "factor": ic_summary(rank_ic_by_date(p.dropna(subset=["fwd"]), score="factor"), ds.horizon)}
    result = {"info": {**info, "lockbox_start": str(start.date())}, "track_record": track,
              "skill": wf["skill"], "models": wf["models"], "factor": wf["factor"], "by_era": by_era,
              "feature_ics": wf.get("feature_ics"), "seconds": round(time.monotonic() - t0),
              # One configuration, chosen before seeing results: no multiple-testing haircut needed,
              # but the hurdle is reported for context.
              "verdict": stats.verdict(track.get("t_stat") or 0.0, 1)}
    out = DATA_DIR / "research" / f"long_history_{'fund_' if with_fundamentals else ''}{datetime.now(timezone.utc):%Y%m%d_%H%M}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str))
    result["path"] = str(out)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m central_trading.ml.research.long_history")
    ap.add_argument("--models", nargs="+", default=["lightgbm", "ridge"])
    ap.add_argument("--fundamentals", action="store_true")
    ap.add_argument("--train-years", type=float, default=10)
    ap.add_argument("--retrain-every", type=int, default=63)
    ap.add_argument("--max-train-rows", type=int, default=200_000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    res = run(args.models, args.fundamentals, args.train_years, args.retrain_every, args.max_train_rows)
    print(json.dumps({k: res[k] for k in ("info", "track_record", "skill", "models", "by_era", "verdict", "path")},
                     indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
