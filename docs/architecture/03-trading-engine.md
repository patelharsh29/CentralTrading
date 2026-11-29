# Trading engine (C++)

## What it does

An event-driven, multi-asset portfolio backtester. The same loop produces
the live target positions. Input is bars plus two upstream columns
(`sentiment` from the NLP pipeline, `signal` from the ML model). Output is
metrics, an equity curve, trades, risk events, and the **targets** the live
executor should hold after the latest bar.

Code: `engine/` (C++20, no third-party dependencies), driven from Python by
`backend/central_trading/engine_client/`.

## Design, and where each idea comes from

**One forecast scale for every idea.** Each rule outputs a forecast whose
average absolute value is about 10, capped at ±20 (Carver, *Systematic
Trading*, 2015). Trend, mean reversion, news sentiment, and an ML model can
therefore be blended with plain weights. The blend is multiplied by a
*forecast diversification multiplier*, `1/√(w'Hw)`, capped at 2.5, which
makes up for the fact that averaging imperfectly correlated forecasts
shrinks them.

| Rule | Source |
|---|---|
| `ewmac:F:S` | Carver (2015). EMA crossover divided by price volatility, using his published forecast scalars (10.6·√(2/F)) |
| `tsmom:L` | Moskowitz, Ooi & Pedersen (2012), *Time Series Momentum*. Volatility-scaled trailing return |
| `breakout:N` | Donchian channel breakout in Carver's continuous form (*Leveraged Trading*, 2019) |
| `meanrev:N` | Bollinger z-score linear mean reversion (Chan, *Algorithmic Trading*, 2013) |
| `rsi2` | Connors & Alvarez (2008). RSI(2) pullbacks with a 200-day trend filter |
| `sentiment` | Time-decayed news sentiment (step 2) |
| `external` | ML bet size (step 4, López de Prado's AFML ch. 10) |

**Volatility targeting decides position size, not conviction alone.** The
position at forecast +10 is sized so it risks `vol_target / √252` of capital
per day, split across instruments and scaled by the *instrument*
diversification multiplier (Carver, ch. 10–11). Volatility comes from a
RiskMetrics-style EWMA estimate with a floor, so quiet markets can't produce
huge positions. Default vol targets stay at or below half-Kelly for a
realistic Sharpe ratio, because full Kelly is far too aggressive given
estimation error (Thorp; Carver ch. 9).

**Position buffering** (Carver): trade only when the target moves more than
10% of an average position away, and then only to the edge of the buffer.
This cuts turnover sharply and costs very little expected return.

**Realistic fills.** Decisions are made on bar *t*'s close and filled at bar
*t+1*'s open. Fill cost is slippage plus square-root market impact,
`Y·σ·√(Q/V)` (Almgren et al. 2005; Bouchaud et al. 2018). A test fails if a
signal is ever traded on the bar that produced it.

**A deterministic risk overlay inside the engine.** Trailing ATR stops (a
chandelier-style exit, checked intrabar; a gap through the stop fills at the
open), a cooldown after a stop, per-instrument and gross leverage caps, and a
max-drawdown **kill switch** that flattens the book and halts it. The backend
runs its own independent risk checks on live orders as well (see backend doc).

**Statistics that resist self-deception.** Alongside Sharpe, Sortino,
drawdown, and Calmar, the engine reports the **Probabilistic Sharpe Ratio**
(Bailey & López de Prado 2012), which accounts for sample length, skew, and
fat tails, plus an equal-weight buy-and-hold benchmark over the same window.
Most active strategies lose to that benchmark, and the UI shows both side by
side.

## Why C++, and why a subprocess

The engine is the latency-sensitive core of any future live system and the
natural place to learn low-level performance work. It has no dependencies, so
it builds in seconds anywhere. The Python bridge pipes CSV in and reads JSON
out, which makes every request replayable from a shell. Moving to a
long-running gRPC service later only changes `EngineClient`.

## Future improvements

- Correlation-aware IDM/FDM estimated from data instead of an assumed ρ.
- Borrow costs for shorts; an intraday session calendar.
- pybind11 bindings for in-process calls during hyperparameter searches.
