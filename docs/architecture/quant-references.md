# Quant references: what we implemented, from where

Every trading, signal, and risk technique in the codebase comes from a
published book or paper. This is the map from source to code.

## Books

| Book | What we took | Where |
|---|---|---|
| Robert Carver, *Systematic Trading* (2015) | Forecasts scaled to average \|10\| and capped at ±20; EWMAC with his published forecast scalars; forecast and instrument diversification multipliers; volatility-targeted position sizing; position buffering; vol targets at or below half-Kelly | `engine/src/rules.cpp`, `engine/src/backtester.cpp`, `backend/central_trading/trading/strategy.py` |
| Robert Carver, *Leveraged Trading* (2019) | Continuous Donchian breakout forecast | `engine/src/rules.cpp` (`breakout:N`) |
| Marcos López de Prado, *Advances in Financial Machine Learning* (2018) | Symmetric CUSUM event sampling (ch. 2); triple-barrier labels (ch. 3); average-uniqueness sample weights (ch. 4); fixed-width fractional differentiation (ch. 5); purged k-fold with embargo (ch. 7); probability-based bet sizing (ch. 10); backtest-overfitting statistics (ch. 14) | `backend/central_trading/signals/` |
| Ernest Chan, *Algorithmic Trading: Winning Strategies and Their Rationale* (2013) | Bollinger z-score linear mean reversion | `engine/src/rules.cpp` (`meanrev:N`) |
| Larry Connors & Cesar Alvarez, *Short Term Trading Strategies That Work* (2008) | RSI(2) pullback entries with a 200-day trend filter and a 5-day SMA exit | `engine/src/rules.cpp` (`rsi2`) |
| J. Welles Wilder, *New Concepts in Technical Trading Systems* (1978) | RSI and ATR with Wilder smoothing | `engine/include/ct/indicators.hpp`, `signals/features.py` |
| J.P. Morgan/Reuters, *RiskMetrics Technical Document* (1996) | EWMA volatility estimation | `engine/include/ct/indicators.hpp` (`EwmaVol`) |
| Jean-Philippe Bouchaud et al., *Trades, Quotes and Prices* (2018) | Square-root market-impact law | `engine/src/backtester.cpp` (`fill`) |

## Papers

| Paper | What we took | Where |
|---|---|---|
| Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum", *Journal of Financial Economics* | Volatility-scaled trailing-return trend signal | `engine/src/rules.cpp` (`tsmom:L`) |
| Loughran & McDonald (2011), "When Is a Liability Not a Liability?", *Journal of Finance* | Finance-specific sentiment word lists and the tone formula | `sentiment/lexicon.py` |
| Tetlock (2007), "Giving Content to Investor Sentiment", *Journal of Finance* | News tone predicts returns; react to surprises (`sent_novelty`) | `sentiment/features.py` |
| Ball & Brown (1968); Bernard & Thomas (1989) | Post-earnings-announcement drift, hence the long earnings half-life | `sentiment/events.py` |
| Womack (1996), "Do Brokerage Analysts' Recommendations Have Investment Value?", *Journal of Finance* | Analyst actions are absorbed quickly, hence a short half-life | `sentiment/events.py` |
| Barber & Odean (2008), "All That Glitters"; Da, Engelberg & Gao (2011), "In Search of Attention" | Attention as a feature (`sent_attention`) | `sentiment/features.py` |
| Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier" | Probabilistic Sharpe Ratio | `engine/src/metrics.cpp`, `signals/validation.py` |
| Bailey & López de Prado (2014), "The Deflated Sharpe Ratio" | Sharpe deflated by the number of backtest trials | `signals/validation.py`, `trading/service.py` |
| Almgren, Thum, Hauptmann & Li (2005), "Direct Estimation of Equity Market Impact" | Impact grows with the square root of participation | `engine/src/backtester.cpp` |
| Thorp (2006), "The Kelly Criterion in Blackjack, Sports Betting and the Stock Market" | Full Kelly is too aggressive under estimation error; cap risk at or below half-Kelly | volatility targets in `trading/strategy.py` |

## Options (see 10-options.md)

| Source | What we took | Where |
|---|---|---|
| Hull, *Options, Futures, and Other Derivatives*; Natenberg, *Option Volatility and Pricing* | Black-Scholes-Merton pricing, greeks, implied volatility | `options/pricing.py` |
| Sinclair, *Volatility Trading* (2013) and *Positional Option Trading* (2020); Bennett, *Trading Volatility* (2014) | Trade the volatility forecast against implied vol; trade management | `options/strategy.py` |
| Taleb, *Dynamic Hedging* (1997) | Short-vol tail risk, hence defined-risk structures only | `options/strategy.py` |
| Gatheral, *The Volatility Surface* (2006) | Skew model, fitted to real SPY option prices | `options/surface.py`, `options/calibrate.py` |
| Corsi (2009); Busch, Christensen & Nielsen (2011) | HAR-RV with implied volatility | `options/volatility.py` |
| Garman & Klass (1980); Yang & Zhang (2000); Patton (2011) | Range-based realized vol; QLIKE forecast scoring | `options/volatility.py` |
| Carr & Wu (2009); Bakshi & Kapadia (2003); Bollerslev, Tauchen & Zhou (2009); Goyal & Saretto (2009) | Variance risk premium; IV-minus-forecast entry rule | `options/strategy.py` |
| Simon & Campasano (2014) | Stand aside when VIX > VIX3M | `options/strategy.py` |
| Coval & Shumway (2001); Israelov & Nielsen (2015); Bryzgalova, Pavlova & Sikorskaya (2023) | Option buyers lose on average; put-write returns are mostly equity exposure; retail option losses | `docs/architecture/10-options.md` |
| CBOE PUT index methodology | Simulator validation against a real index | `options/strategy.py` (`PUT_INDEX_RULES`) |

## Trading v2 (see 11-trading-v2.md)

| Source | What we took | Where |
|---|---|---|
| Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning", *RFS* | Cross-sectional return-rank prediction with trees, linear models and neural nets, judged out of sample | `ml/stocks.py`, `ml/zoo.py` |
| Timmermann (2006), "Forecast Combinations", *Handbook of Economic Forecasting* | Equal-weight combination of model forecasts | `ml/zoo.py` (`combine`) |
| Jegadeesh & Titman (1993); Jegadeesh (1990); George & Hwang (2004); Ang, Hodrick, Xing & Zhang (2006); Frazzini & Pedersen (2014); Bali, Cakici & Whitelaw (2011); Amihud (2002); Faber (2007) | Stock characteristics: momentum, reversal, 52-week high, (idiosyncratic) volatility, beta, MAX, illiquidity, trend | `ml/features.py` |
| Asness, Moskowitz & Pedersen (2013), "Value and Momentum Everywhere" | Factor fallback when the ML models show no skill | `ml/stocks.py` (`factor_scores`) |
| Liu, Tsyvinski & Wu (2022), *JF*; Liu & Tsyvinski (2021), *RFS* | Crypto size, momentum and attention factors | `ml/crypto.py` |
| Hurst, Ooi & Pedersen (2017), "A Century of Evidence on Trend-Following Investing" | BTC trend regime filter | `ml/crypto.py` |
| Moreira & Muir (2017), "Volatility-Managed Portfolios"; Harvey et al. (2018), "The Impact of Volatility Targeting" | Sizing by forecast volatility | `risk/vol_sizing.py` |
| Le Beau & Lucas (1992), *Technical Traders Guide to Computer Analysis of the Futures Markets* | Chandelier exit for "sell at the peak" | `practice/program.py`, `practice/simulator.py` |

## Research and performance (see 12-research-and-performance.md)

| Source | What we took | Where |
|---|---|---|
| Grinold & Kahn, *Active Portfolio Management* (2000) | alpha = IC × volatility × score | `risk/optimizer.py` |
| Ledoit & Wolf (2004), "Honey, I Shrunk the Sample Covariance Matrix" | Shrunk covariance for the optimiser | `risk/optimizer.py` |
| Gârleanu & Pedersen (2013), "Dynamic Trading with Predictable Returns and Transaction Costs" | Trading costs inside the optimisation objective | `risk/optimizer.py` |
| Harvey, Liu & Zhu (2016); Holm (1979) | Multiple-testing hurdles (Bonferroni, Holm, t ≥ 3) | `ml/research/stats.py` |
| López de Prado, *AFML* ch. 7 | Purged lockbox holdout | `ml/research/lockbox.py` |
| Bergstra et al. (2011), "Algorithms for Hyper-Parameter Optimization" | TPE sampler (Optuna) | `ml/research/tune.py` |
| Araci (2019), "FinBERT" | Financial-news sentiment model | `sentiment/scorers.py` (`finbert`) |

## Suggested reading order

1. Carver, *Systematic Trading*: how to think about forecasts, sizing, and costs.
2. López de Prado, *Advances in Financial Machine Learning*, ch. 2–7 and 10–14:
   why naive ML backtests lie, and how to fix them.
3. Chan, *Algorithmic Trading*: practical mean reversion and momentum.
4. The Loughran & McDonald and Tetlock papers, for the news-sentiment side.
