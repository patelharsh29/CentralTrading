# Prediction-first strategies, and how we tested them

## What changed

| Change | Why |
|---|---|
| Default style `prediction`: the ML prediction gets 3 votes, trend 1, long bias 1, news 0.5 | Trades are driven mostly by predictions *when the predictions have earned it* |
| **Skill gate.** Predictions vote only while their past out-of-sample calls show AUC ≥ 0.52 **and** beat always-guessing the common outcome (≥ 200 resolved calls) | Trading on a model that can't predict is trading on noise. The gate uses only already-resolved past calls, so it adds no look-ahead |
| Forecast scaling of the ML signal (expanding mean of \|bet\|) | A cautious classifier's raw bets hover near zero. Without scaling, a "60% weight" barely moves positions (Carver) |
| Missing inputs cast **no vote** (NaN) instead of a zero vote | A rule with nothing to say shouldn't dilute the others |
| Long bias (`hold` rule) for stock strategies | Stocks earn a risk premium. Signals now adjust an invested core instead of starting from cash |
| Stop-loss off by default (kept for dip-buying) | 139 of 162 exits in the original backtest were stop-outs: the stop fought the trend rule |
| Kill switch: backtests pause about a month then resume; live trading uses the **real account's** drawdown and stays paused until the user re-activates | A permanent halt made backtests sit in cash for years; the engine's simulated drawdown says nothing about the real account |
| New statistics: chance it beats buy & hold (PSR of active returns), average % invested | "Probability Sharpe > 0" only says it beats cash |
| Market-context features (SPY return, volatility, relative strength) | Regime and relative strength are well-documented return drivers |
| **Bug fix:** news ingestion stopped after 1,000 articles but recorded the whole range as covered | Multi-year backtests were missing most of their news |

## The test

Fixed before any results were seen, to avoid tuning on the answer:

- **Stocks:** 12 not used in any design decision: NVDA, AMZN, META, JPM, XOM,
  KO, WMT, INTC, BA, DIS, PFE, VZ (winners *and* losers), traded as one portfolio.
- **Period:** about 8 years (Nov 2017 – Nov 2026), moderate risk.
- **Versions:** old defaults, new defaults, new defaults with predictions forced
  to always vote, and equal-weight buy & hold.

| Version | Return/yr | Sharpe | Worst drop | Avg invested | Chance it beats B&H |
|---|---|---|---|---|---|
| Old defaults | 3.2% | 0.50 | 12.7% | 45% | 1% |
| **New defaults** (gate closed throughout) | **6.3%** | **0.75** | 14.0% | 63% | 2% |
| New, predictions forced to vote | 3.0% | 0.40 | 18.3% | 54% | 1% |
| Buy & hold | 19.6% | 0.81 | 37.8% | 100% | n/a |

Risk-dial reference (same new defaults, aggressive setting): 9.1%/yr, Sharpe
0.80, worst drop 19.6%, 83% invested.

## What it means

- **The new defaults roughly double the old ones** on stocks they were never
  designed on, with a Sharpe ratio close to buy & hold and about a third of
  its worst crash.
- **Nothing tested beat buy & hold on raw return** in this strong market. The
  realistic achievement is buy-and-hold-like efficiency with much smaller
  crashes. The risk setting controls how much return you trade for drawdown.
- **The prediction model has no measurable skill on these stocks yet.** On
  7,987 out-of-sample calls it was right 51.0% of the time against 54.0% for
  always guessing "up" (AUC 0.48). Forcing it to trade made results worse
  (3.0%/yr). The gate kept it out automatically. On AAPL/MSFT/GOOGL it showed
  a sliver of ranking skill (AUC 0.53) but still lost to always-guess accuracy,
  so the stricter gate keeps it out there too.

## The news-data limitation

Alpaca's news API (this account) returns no articles before **2026-04-29**.
Alpha Vantage's news endpoint is premium-only on this key. So predictions can
use current news, but the model learns news effects from only about 7 months,
and news-driven trading can't be backtested over years yet. Options, any of
which plugs into the existing `NewsProvider` interface:

1. **Alpha Vantage premium.** The adapter already exists; history from roughly 2022.
2. **A paid news vendor with deep history** (e.g. Polygon/Massive, Benzinga). One new adapter.
3. **SEC EDGAR filings** (free, decades of 8-K events). SEC requires a contact
   email in the User-Agent, so this needs a project contact address.

## Controls

- `PREDICTION_MIN_AUC` (default 0.52) and `PREDICTION_MIN_CALLS` (default 200)
  set the gate. `PREDICTION_MIN_AUC=0` lets predictions trade regardless of
  their record. Not recommended while the measured skill is what it is above.
