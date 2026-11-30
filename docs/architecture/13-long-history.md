# Long history: 30 years of point-in-time data

The live stock model has about 5 years of Alpaca bars, so roughly 50
independent monthly predictions. That's too few to tell an IC of 0.02 from
zero: the standard error is about 0.14/√50 ≈ 0.02. This adds decades of free
data **for research and training only**. Live prices and orders stay on
Alpaca.

## Sources (all free)

| Data | Source | Coverage | Notes |
|---|---|---|---|
| Daily prices | Yahoo Finance chart endpoint (`ingestion/history/yahoo.py`) | 1980 onward for long-lived stocks; the S&P 500 index from 1970 | Split- and dividend-adjusted. Also stores `close_raw`, the price that actually traded, for market caps. Cached as gzipped CSV. Rate-limited to 2 requests/s. Sends a generic client name, no personal details. |
| Index membership | `fja05680/sp500` on GitHub (`ingestion/history/sp500.py`) | 1996 onward, point-in-time | Applied as a per-date universe mask in `prepare_dataset(membership=...)`. |
| Fundamentals | SEC EDGAR XBRL company facts (`ingestion/history/sec.py`) | 2009–2011 onward | Each value is used only from the day after its **filing** date, and expires 15 months after the last filing. Requires `SEC_CONTACT_EMAIL` in `.env`, which is sent only to sec.gov. |

Survivorship bias is reduced but not gone:

* **What's fixed.** Membership is point-in-time, so each month ranks only
  that month's members.
* **What isn't.** Yahoo has no prices for many companies that were later
  acquired or went bankrupt: 448 of 1,209 one-time members.
* **Share of members priced:** 56% in 1996, 61% in 2000, 72% in 2010,
  90% in 2020 and 100% today.
* **Effect.** Early-year returns are optimistic, because the missing names
  skew towards failures. Rank ICs are less affected than return levels.

We stop at 1996, not the 1980s. Prices exist for the 1980s, but there is no
free point-in-time membership, so a 1980s universe would be survivors only.

## Result: the price-only model on 1996–2025

Settings, fixed before running:

* models: LightGBM + ridge;
* 21-day horizon, trained on a rolling 10 years, retrained quarterly;
* up to 200,000 training rows;
* the last 12 months held out in the lockbox.

| Period | Ensemble IC | t | Months | Factor-rule IC |
|---|---|---|---|---|
| 1997–2025 (all) | **0.0145** | 1.63 | 345 | n/a |
| 1997–2007 | 0.028 | 1.95 | 131 | 0.002 |
| 2008–2015 | 0.008 | 0.50 | 96 | 0.010 |
| 2016–2025 | 0.001 | 0.05 | 118 | −0.008 |

* **Returns.** The top decile returned 19.1% a year against 13.4% for all
  members, +5.7 points. Both levels are inflated by survivorship.
* **Single models.** LightGBM alone reached IC 0.016 (t 2.21), ridge 0.009
  (t 1.00). Choosing LightGBM *after* seeing this is a selection among two,
  and it still misses the t ≥ 3 hurdle.
* **Verdict.** Not significant. The production model stays in index mode.

**Interpretation.** The price-based signals (momentum, reversal,
volatility, liquidity) had a real but small edge in 1997–2007, and it
decayed to zero after 2016. That matches the post-publication decay of
anomalies documented by McLean & Pontiff (2016, "Does Academic Research
Destroy Stock Return Predictability?"): once published and widely traded, a
pattern is arbitraged away. It also explains why five years of data showed
no skill: the edge isn't hidden in the recent data, it's gone. The next test
is information that is *not* in prices: point-in-time fundamentals, run with
`--fundamentals`.

## Reproduce

```
python -m central_trading.ingestion.history download      # ~10 min, prices + membership
python -m central_trading.ingestion.history sec           # needs SEC_CONTACT_EMAIL in .env
python -m central_trading.ml.research.long_history --models lightgbm ridge [--fundamentals]
```
