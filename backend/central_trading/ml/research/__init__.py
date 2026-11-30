"""Research tooling: how to try ideas without fooling yourself.

The production models are judged out of sample, but *research* has its own
trap: try 100 variants, keep the best, and its "out-of-sample" score is now
the maximum of 100 noisy draws. Bailey & López de Prado (2014) call this
backtest overfitting; Harvey, Liu & Zhu (2016, "...and the Cross-Section of
Expected Returns") show most published factors don't survive it.

Three guards, each a module here:

``lockbox``  The last ``LOCKBOX_MONTHS`` of data are cut out of every
             research run (with a purge so no label peeks into them). They
             are opened only on purpose, and every opening is written to a
             ledger: once you have looked, it is no longer a clean holdout.
``stats``    Multiple-testing corrections: after N trials, the best t-stat
             must clear a Bonferroni-adjusted hurdle (and HLZ's t >= 3).
``tracking`` Every trial is logged to MLflow (local, free) with its
             parameters and metrics, so "how many things did I try?" has a
             real answer, which the corrections need.

``tune`` puts them together: an Optuna study over one model family's
hyperparameters, scored by walk-forward rank IC on the research window only.

    python -m central_trading.ml.research tune --family lightgbm --trials 30
    python -m central_trading.ml.research lockbox --family lightgbm --params best.json
    mlflow ui --backend-store-uri .data/mlruns       # browse every trial
"""
