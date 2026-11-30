"""CLI: ``python -m central_trading.ml.research {tune,lockbox,hurdles}`` (see package docstring)."""

from __future__ import annotations

import argparse
import json
import logging


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m central_trading.ml.research")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="Optuna study on the research window")
    t.add_argument("--family", default="lightgbm")
    t.add_argument("--trials", type=int, default=30)
    t.add_argument("--universe", type=int, default=200)
    t.add_argument("--years", type=float, default=6)
    t.add_argument("--retrain-every", type=int, default=63)
    lb = sub.add_parser("lockbox", help="open the lockbox once for a tuned setting (recorded)")
    lb.add_argument("--family", default="lightgbm")
    lb.add_argument("--params", required=True, help="JSON file with params (a tune result works)")
    lb.add_argument("--hypothesis", required=True, help="what you expect, written before looking")
    lb.add_argument("--universe", type=int, default=200)
    sub.add_parser("hurdles", help="print the t-stat hurdle for N trials")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.cmd == "hurdles":
        from .stats import bonferroni_t, haircut_t

        for n in (1, 10, 30, 100, 1000):
            print(f"{n:>5} trials -> best must have t >= {max(bonferroni_t(n), 2):.2f};"
                  f" a lucky t = 2.5 shrinks to {haircut_t(2.5, n):.2f}")
        return
    if args.cmd == "tune":
        from .tune import tune

        res = tune(args.family, args.trials, args.universe, args.years, args.retrain_every)
        print(json.dumps({k: res[k] for k in ("baseline", "best", "verdict", "importance", "path")}, indent=1,
                         default=str))
        return
    from .tune import open_lockbox

    with open(args.params) as f:
        raw = json.load(f)
    params = raw.get("best", {}).get("params", raw)
    print(json.dumps(open_lockbox(args.family, params, args.hypothesis, args.universe), indent=1, default=str))


if __name__ == "__main__":
    main()
