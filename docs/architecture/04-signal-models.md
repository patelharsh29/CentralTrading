# ML signal models

## What it does

Learns `P(price hits an upper volatility barrier before a lower one)` from
technical plus sentiment features. It converts that probability into a bet
size in [−1, 1] and feeds the bet size to the engine as the `external` rule.

Code: `backend/central_trading/signals/`.

## The pipeline, and why each step exists

Most of the methodology follows Marcos López de Prado, *Advances in Financial
Machine Learning* (AFML, 2018). The book's central claim is that most ML
backtests are wrong because of leakage and selection bias, not because the
model is weak.

1. **Features** (`features.py`) are strictly backward-looking. A test fails
   if any feature changes when future bars are appended. The technical
   features are multi-horizon returns, volatility regime, z-score, RSI,
   risk-normalised EWMAC, distance from the 52-week high, and volume z-score.
   One more is **fractionally differentiated log price** (AFML ch. 5): it is
   stationary like returns but keeps the memory that returns throw away. The
   step 2 sentiment features are appended to these.
2. **Event sampling with a symmetric CUSUM filter** (AFML 2.5): sample only
   when cumulative returns move by about one daily volatility. Consecutive
   days are near-duplicates and would bias the model toward calm periods.
3. **Triple-barrier labels** (AFML ch. 3): profit-take and stop-loss barriers
   at ±2σ, plus a 10-bar time barrier. The label says how the trade
   *actually resolves*, and it adapts to volatility, unlike fixed-horizon
   sign labels.
4. **Uniqueness weights** (AFML ch. 4): overlapping labels share information,
   so each sample is weighted by its average `1/concurrency`.
5. **Gradient-boosted trees** with conservative settings (depth 3, min leaf
   40, L2). They suit tabular, non-linear, interacting features, and they
   are tuned for financial labels being mostly noise.
6. **Purged, embargoed k-fold** (AFML ch. 7) for evaluation. Training
   samples whose label window overlaps the test fold are removed, and a gap
   is enforced after the fold. Reported as AUC and accuracy against the
   majority-class base rate.
7. **Walk-forward predictions** for backtests. Every date's signal comes from
   a model trained only on labels that had *already resolved* before that
   block started (quarterly retraining). This mirrors live trading exactly.
8. **Bet sizing** (AFML ch. 10): `z = (p − ½)/√(p(1−p))`,
   `m = 2Φ(z) − 1`, discretised in 0.05 steps so small probability
   wiggles don't cause churn.
9. **Deflated Sharpe Ratio** (Bailey & López de Prado 2014): try enough
   variants and one of them will look good by luck. The backend counts how
   many backtests a user has run on a strategy and reports DSR for that
   count, alongside the engine's PSR.

## Using it

```bash
python -m central_trading.signals train --symbols AAPL,MSFT,NVDA,AMZN --years 5
python -m central_trading.signals signal --symbol AAPL
```

In the product, a strategy whose parsed spec includes the ML model runs
walk-forward predictions at backtest time, so no pre-trained artifact is needed.

## Trade-offs and future improvements

- Pooling symbols into one model gives more data but assumes they share
  structure. Sector-specific models are a natural next step.
- Meta-labeling (AFML 3.6) on top of the trend rules: let ML decide *whether*
  to take a trend trade instead of picking the side itself.
- Mean-decrease-accuracy feature importance on purged folds (AFML ch. 8), to
  check that the sentiment features carry real weight.
- Tune the step 2 half-lives and the barrier widths with nested purged CV.
