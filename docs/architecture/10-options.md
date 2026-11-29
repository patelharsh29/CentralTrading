# Options: volatility model, pricing, and what the backtests show

Code: `backend/central_trading/options/`. Research tooling only: nothing here
places option orders.

## The idea, from the literature

- **Direction is the wrong thing to bet on with options.** Retail options
  traders lose in aggregate (Bryzgalova, Pavlova & Sikorskaya 2023; de Silva,
  Smith & So 2023), and option buyers lose on average (Coval & Shumway 2001).
  Our own price-direction model has no measurable skill (doc 09), and options
  would only add leverage to that.
- **Volatility is forecastable, and options are priced on it.** Volatility
  clusters (Engle 1982), and implied volatility tends to exceed realized
  volatility: the variance risk premium (Carr & Wu 2009; Bakshi & Kapadia
  2003; Bollerslev, Tauchen & Zhou 2009). The books (Natenberg; Sinclair,
  *Volatility Trading* and *Positional Option Trading*; Bennett, *Trading
  Volatility*; Taleb, *Dynamic Hedging*) all frame option trading as trading
  a volatility forecast against the market's.

So the system forecasts volatility, compares it with implied volatility, and
sells defined-risk premium only when options look expensive.

## Components

| Piece | Method | Source |
|---|---|---|
| Pricing, greeks, implied vol, strike-by-delta | Black-Scholes-Merton | Hull; Natenberg |
| Realized volatility | Garman-Klass range + overnight gap | Garman & Klass 1980; Yang & Zhang 2000 |
| Volatility forecast | HAR-RV plus implied volatility, in logs, walk-forward | Corsi 2009; Busch, Christensen & Nielsen 2011 |
| Forecast scoring | Volatility-point error, R², QLIKE vs naive forecasts | Patton 2011 |
| Implied-vol skew | Fitted to real SPY option prices | Gatheral 2006; Bennett 2014 |
| Entry rule | Implied vol at least 10% above the forecast, and VIX ≤ VIX3M | Goyal & Saretto 2009; Simon & Campasano 2014; Sinclair |
| Trade management | 50% profit take, 21-day exit, 2× credit stop, max-loss sizing | Sinclair 2020; practitioner standard |
| Data | CBOE VIX/VXN/RVX/VIX3M, FRED T-bills, Alpaca raw prices + option bars | — |

## Checks that the numbers are real

1. **The volatility model is accurate.** Out-of-sample over 2,217 days
   (2018–2026), measured as error in volatility points:

   | | Model | Last month's vol | Implied vol |
   |---|---|---|---|
   | SPY | **4.5** (R² 0.34) | 5.7 (R² 0.08) | 6.0 (R² 0.08) |
   | QQQ | **5.1** (R² 0.31) | 6.4 (R² 0.02) | 6.2 (R² 0.18) |
   | IWM | **4.8** (R² 0.39) | 6.4 (R² 0.13) | 5.8 (R² 0.30) |

   Implied vol still scores better on QLIKE, which punishes under-forecasting
   spikes; implied vol rarely under-forecasts because it carries the premium.
2. **Option prices match real ones.** Fitted on 4,520 daily prices of 170
   real SPY options (2024–2026): median implied-vol error 0.72 points
   (90th percentile 2.35), median price error 11% per option.
3. **The simulator reproduces a real, published index.** The CBOE PUT index
   (sell a 1-month at-the-money put monthly, T-bill collateral), 2016–2026:
   simulated **7.9%/yr**, worst drop 29.8%; real **8.0%/yr**, worst drop
   28.9%; monthly-return correlation 0.88.

## Results (2018–2026, out-of-sample forecasts, realistic costs)

| SPY | Return/yr | Sharpe (vs T-bills) | Worst drop | Trades | Options P&L |
|---|---|---|---|---|---|
| Put spreads, model on | 2.5% | −0.36 | 1.8% | 30 | −$1.9k |
| Put spreads, model off | 2.1% | −0.27 | 5.0% | 385 | −$5.0k |
| Iron condors, model on | 2.3% | −0.34 | 2.9% | 28 | −$3.0k |
| Spreads, no stop or profit-take | 2.3% | −0.39 | 3.4% | 28 | negative |
| ATM put-write (PUT-style) | 7.2% | 0.38 | 29.9% | 115 | positive |
| ATM put-write, model-filtered | 2.7% | 0.02 | 9.3% | 12 | ~0 |
| **Buy & hold SPY** | **13.4%** | **0.62** | 33.8% | — | — |

QQQ and IWM show the same pattern:

| Return/yr (worst drop) | Put spreads, model on | ATM put-write | Buy & hold |
|---|---|---|---|
| QQQ | 2.6% (1.6%) | 7.5% (24.6%) | **17.9%** (35.0%) |
| IWM | 2.7% (0.5%, 8 trades) | 4.5% (39.6%) | **8.0%** (41.3%) |

## Conclusions

- **No options strategy tested beat buy & hold**, and none is "quick money".
- **Defined-risk spreads earned nothing after costs.** The protective wing is
  itself expensive (skew), and four legs' worth of bid/ask eats a thin edge.
  Almost all of their ~2.5%/yr was T-bill interest.
- **The classic put-write earned a real premium (~7%/yr)**, but with
  stock-market-sized drawdowns and less return than simply holding the ETF.
  Much of its return is equity exposure (Israelov & Nielsen 2015).
- **The volatility model is genuinely accurate, but accuracy isn't profit
  here.** After realistic costs the premium it detects was too small to
  trade. Used as a filter, it mostly kept the strategy in cash.

## If options work continues

- Use the volatility forecast for **risk sizing** of the stock strategies
  (vol targeting already benefits from better vol forecasts), or for
  **protective puts and collars**, where options reduce risk rather than
  chase return.
- Real historical option quotes (OptionMetrics, ORATS, CBOE DataShop) would
  allow single-stock and earnings-event research. Index ETFs are where the
  free data exists today.
