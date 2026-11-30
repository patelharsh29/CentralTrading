# Trading v2: markets, AI auto-traders, practice plans, live portfolio

v2 replaces the single "Trading" page with three markets and one home page:

| Page | What the user does there | Backend |
|---|---|---|
| **Portfolio** (home) | Watches total equity move live, sees every holding, every order, and can **Cash out** | `portfolio/`, `GET /portfolio/stream` (SSE) |
| **Stocks** | Browses the whole US market, sees the AI model's picks, starts or adjusts the stock auto-trader, writes practice plans | `universe/`, `ml/stocks.py`, `autotrader/`, `practice/` |
| **Crypto** | Same, for every Alpaca-tradable coin | `universe/`, `ml/crypto.py`, `autotrader/`, `practice/` |
| **Options** | Scans for volatility mispricing, reads the outlook for one symbol, paper-trades defined-risk spreads, reads the research | `options/` (research only, no auto-trader) |

Every auto-trader and practice plan has a **chat panel** (`strategy_chat/`):
the user asks for a change in plain English ("exclude TSLA", "stop loss
5%"), the assistant replies with a *proposal* showing exactly what will
change, and nothing changes until the user presses **Apply**.

## 1. The whole market (`universe/`)

* `assets.py` downloads Alpaca's full list of tradable assets (every
  US equity and every listed coin) into the `assets` table, once a
  day.
* `snapshots.py` fetches price, change and volume for the whole list with
  multi-symbol snapshot requests, cached for a few seconds, so the market
  table is the entire market, not a watchlist.
* `service.py` ranks by dollar volume (`liquid_symbols`), serves charts at
  1D/1W/1M/1Y/5Y, and bulk-ingests daily bars for the models. Bars are
  committed one symbol at a time, so a model refresh never holds SQLite's
  single write lock for long.

## 2. Prediction models (`ml/`)

All models are judged **only out of sample**, on walk-forward predictions
made with data that was available at the time. Training targets must be
fully realised before the retrain date (purge = horizon; López de Prado,
*AFML* ch. 7).

### Model zoo (`ml/zoo.py`)

Every model family that is installed is trained and the results are
combined with equal weights on per-date z-scores. This follows Timmermann
(2006) on forecast combination: equal weights are hard to beat, and they
cannot overfit the weights.

| Model | Library |
|---|---|
| Gradient-boosted trees | scikit-learn `HistGradientBoostingRegressor`, LightGBM, XGBoost |
| Random forest | scikit-learn |
| Ridge regression | scikit-learn |
| Neural networks | scikit-learn `MLPRegressor`, PyTorch MLP (optional `deep` extra) |

### Stock ranker (`ml/stocks.py`, `ml/features.py`)

This follows Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine
Learning". The model predicts each stock's next-21-day return *rank* in the
cross-section of the 500 most liquid stocks. Its features are the most
replicated anomalies in the asset-pricing literature:

* 12-1 and 6-1 momentum (Jegadeesh & Titman 1993)
* 1-month and 1-week reversal (Jegadeesh 1990)
* 52-week-high nearness (George & Hwang 2004)
* total and idiosyncratic volatility (Ang, Hodrick, Xing & Zhang 2006)
* beta (Frazzini & Pedersen 2014)
* MAX (Bali, Cakici & Whitelaw 2011)
* Amihud illiquidity (Amihud 2002)
* distance to the 200-day average (Faber 2007)
* volume trend (Gervais, Kaniel & Mingelgrin 2001)

The track record has three parts:

* rank IC, with a t-stat on non-overlapping months;
* the decile spread;
* top decile versus the universe.

If the models show no significant skill (`ml.evaluation.has_skill`), the
auto-trader falls back to an equal-weight factor score built from
momentum, 52-week high and low volatility, and the UI says so.

### Crypto (`ml/crypto.py`)

The model answers two questions separately:

* **Which coins to hold.** A cross-sectional ranker uses size, 1–4 week
  momentum and attention (volume spikes). Sources: Liu, Tsyvinski & Wu
  (2022), "Common Risk Factors in Cryptocurrency"; Liu & Tsyvinski
  (2021), "Risks and Returns of Cryptocurrency".
* **Whether to hold coins at all.** A BTC trend regime is "risk on" when
  BTC's 28-day return is positive and BTC is above its 50-day average.
  Sources: Moskowitz, Ooi & Pedersen (2012); Hurst, Ooi & Pedersen (2017).

The regime rule has no fitted parameters.

## 3. Sizing with the volatility model (`risk/vol_sizing.py`): "option 1"

The options research found no edge in option prices, but its HAR-RV
volatility forecast (Corsi 2009) is accurate. v2 uses it where a better
volatility forecast is known to matter, which is position sizing:
`position = capital × target_vol / forecast_vol`. Background: Moreira &
Muir (2017); Harvey et al. (2018).

* **Configuration.** `VOL_MODEL=har` (default) or `ewma`. The forecast is
  passed to the C++ engine per bar (`sizing_vol` in `ct::Bar`).
* **Forecast accuracy, measured.** HAR has a lower forecast error than EWMA
  on all 16 stocks tested (by 7–20%). It has a lower QLIKE on 13 of 16
  stocks and on 3 of 3 coins.
* **Portfolio impact, measured.** The portfolio difference is within noise.
  With the moderate setting, Sharpe was 0.772 against 0.754 and max
  drawdown 13.8% against 14.0%. After sudden shocks HAR mean-reverts too
  early, which can keep the book bigger into turbulence. The more accurate
  forecast does not by itself make more money.
* **Crypto window.** Crypto uses a rolling 504-day fit, because crypto
  volatility shifted down after 2021.

## 4. AI auto-traders (`autotrader/`)

One auto-trader per user per market. Settings:

* allocation (dollars)
* risk level, which maps to a volatility target
* maximum number of positions
* excluded symbols

It runs as follows:

* **Daily model run.** `ModelService` builds one model run per day per
  market. It runs in a background thread, and the API never blocks on it.
* **Book.** `autotrader/portfolio.py` turns picks into a target book. It
  takes the top-ranked names, sizes them by inverse volatility, scales them
  to the volatility target, caps each position, and never uses leverage.
* **Backtest.** `autotrader/backtest.py` replays exactly this book on the
  out-of-sample predictions, so the backtest shown is the strategy the user
  runs.
* **Trading.** The worker (`python -m central_trading.worker`, every 5
  minutes) rebalances due traders through the user's broker. Orders go
  through the same kill switches as everything else.

## 5. Practice plans (`practice/`)

The user's own strategies, written in plain English. They are for practice
and are not run by the AI model.

1. **Compile.** `compiler.py` turns the words into a typed `Program`
   (`program.py`). It uses Claude with a strict JSON schema
   (`program_schema.py`); when no LLM is configured it uses a keyword
   parser.
2. **Read back.** Every rule is read back in one sentence generated *from
   the program*, not from the model. The user therefore sees exactly what
   will run. Anything the compiler could not express is listed under
   "unsupported", and every default is listed under "assumptions".
3. **Backtest.** `simulator.py` backtests the program on real daily bars.
4. **Run live.** `live.py` checks running plans every
   `PRACTICE_CHECK_MINUTES` and places orders when a rule fires.

"Sell at the peak" cannot be known in advance. It is implemented as the
standard approximation: a chandelier exit (k × ATR below the highest close,
with k = 2, 3 or 4 by sensitivity) **or** a momentum rollover (gain ≥ 5%,
RSI ≥ 70 within 10 days, close below the 10-day EMA). Sources: Le Beau &
Lucas, *Technical Traders Guide to Computer Analysis of the Futures
Markets* (1992), for the chandelier exit; Wilder (1978) for RSI and ATR.

## 6. Live portfolio and cash-out (`portfolio/`)

* **Live updates.** `GET /portfolio/stream` is a server-sent event stream.
  Every few seconds it sends equity, cash, invested value, day P&L and
  positions, priced live from snapshots. The web and iOS charts append each
  tick, so the line moves in real time.
* **History and activity.** `history` serves the equity curve for
  1D/1W/1M/1Y/ALL. `activity` lists every order with the strategy that
  placed it.
* **Cash-out.** `POST /portfolio/cash-out` requires `{"confirm": true}`. It
  first pauses every auto-trader and practice plan so nothing buys again.
  Then it sells every position; on Alpaca this is
  `DELETE /v2/positions?cancel_orders=true`. Kill switches still apply to
  those sales.

## 7. Options (`options/`)

Research and paper trading only (see `10-options.md`). The scanner ranks
symbols by implied volatility against the HAR forecast. The outlook shows
the volatility term structure and a defined-risk candidate trade. Paper
orders go to Alpaca as multi-leg orders. Uncovered short legs are
rejected.

## 8. Measured results on real data (2026-11-30)

Every model run below used Alpaca daily bars and walk-forward predictions
only. Two caveats apply to both:

* **Survivorship bias.** The universe is *today's* most liquid names, so
  the "universe" returns are biased upwards.
* **Backtest costs.** The backtests include trading costs, but not taxes.

### Crypto: 30 coins, 7-day horizon, Feb 2022 – Nov 2026

| | Rank IC | t-stat | Hit rate | Top 20% vs universe (per year) |
|---|---|---|---|---|
| ML ensemble | 0.109 | 5.75 | 63% | +17.0 pts |
| Factor rules | −0.015 | −0.80 | 47% | +1.1 pts |

Each model separately:

| Model | Rank IC | t-stat |
|---|---|---|
| random forest | 0.123 | 6.5 |
| LightGBM | 0.104 | 5.8 |
| ridge | 0.102 | 5.1 |
| XGBoost | 0.097 | 5.3 |
| sklearn HistGB | 0.095 | 5.3 |
| PyTorch MLP | 0.092 | 5.1 |
| sklearn MLP | 0.064 | 3.9 |

The skill gate passes, so the crypto auto-trader uses the ML ensemble. The
auto-trader backtest, with the regime filter and volatility targeting:

| | CAGR | Vol | Sharpe | Max drawdown |
|---|---|---|---|---|
| Auto-trader | 17.2% | 28.5% | 0.70 | −35% |
| BTC | 8.2% | 50.2% | 0.41 | −67% |

The auto-trader was 37% invested on average. Most of the drawdown saving
comes from the BTC trend filter. The strongest drivers are low volatility
and size, which match Liu, Tsyvinski & Wu (2022).

### Stocks: 500 most liquid, 21-day horizon, Jul 2022 – Oct 2026 (52 months)

| | Rank IC | t-stat | Top 10% vs universe (per year) |
|---|---|---|---|
| ML ensemble | 0.003 | 0.13 | +6.3 pts (not significant) |
| Factor rules | −0.021 | −0.66 | −14.3 pts |

Every one of the 7 models has an IC within ±0.011 of zero. **No stock
model has out-of-sample skill in this period.**

The skill gate therefore falls back to factor rules: momentum, 52-week
high and low volatility. In 2022–2026 those factors lagged a market led by
high-volatility names. The fallback's backtest:

| | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Factor fallback | 4.8% | 0.44 | −17% |
| SPY | 17.4% | 1.06 | −19% |

Users see this record on the Stocks page before they start the trader.
