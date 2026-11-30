"""Long price history for research (1980s onward), separate from live market data.

Alpaca, the live provider, has daily bars only from 2016, which gave the
stock models about five years of out-of-sample months: too few to tell a
small edge from luck. These modules add decades of free data **for research
and model training only**. Production prices and orders stay on Alpaca.

``yahoo``   Daily OHLCV, split- and dividend-adjusted, from Yahoo Finance's
            chart endpoint (the one ``yfinance`` uses). Free, no account,
            back to 1980 for old listings. Cached on disk, fetched politely.
            Delisted companies are *not* available (see survivorship below).
``sp500``   Point-in-time S&P 500 membership since 1996 (the open
            fja05680/sp500 dataset, compiled from index change history).

Survivorship bias, honestly: membership is point-in-time, so on every date
the universe is the stocks that were actually in the index then. But Yahoo
has no prices for many companies that later went bankrupt or were acquired
under an old ticker, so some former members are missing. ``coverage()``
reports how many; results are labelled with it.
"""
