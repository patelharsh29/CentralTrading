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

## Suggested reading order

1. Carver, *Systematic Trading*: how to think about forecasts, sizing, and costs.
2. López de Prado, *Advances in Financial Machine Learning*, ch. 2–7 and 10–14:
   why naive ML backtests lie, and how to fix them.
3. Chan, *Algorithmic Trading*: practical mean reversion and momentum.
4. The Loughran & McDonald and Tetlock papers, for the news-sentiment side.
