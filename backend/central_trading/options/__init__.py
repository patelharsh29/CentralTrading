"""Options: volatility forecasting, pricing, defined-risk premium selling.

    pricing.py     Black-Scholes-Merton, greeks, implied vol, strike by delta
    volatility.py  HAR-IV volatility forecast + out-of-sample scoring
    surface.py     implied-vol skew model (fitted to real SPY option prices)
    data.py        CBOE vol indexes, FRED T-bill rate, raw ETF prices
    strategy.py    entry rules (volatility premium, term structure), exits, sizing
    backtest.py    daily options backtester with costs and T-bill interest
    calibrate.py   fit + error-check the skew model against real option prices
"""
