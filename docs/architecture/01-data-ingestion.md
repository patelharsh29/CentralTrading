# Data ingestion

## What it does

Pulls two kinds of data into our own database, tagged by symbol and time:

- **Market bars** (OHLCV, split/dividend adjusted) for equities and crypto.
- **News articles**, linked to every ticker they mention.

Code: `backend/central_trading/ingestion/`.

## Why it's built this way

**Our database is the system of record, not the provider.** Every consumer
(backtests, ML training, the live trading worker, the chat assistant) reads
through `IngestionService`. That service checks a *watermark* (the time
range we've already requested per symbol), fetches only the missing head or
tail, upserts it, and answers from the DB. Backtests are reproducible even if
a vendor later revises history, and each range costs one API call.

**Providers sit behind interfaces.** `MarketDataProvider` and `NewsProvider`
each have a registry. Alpaca, Alpha Vantage, and deterministic synthetic
adapters register under short names, and `.env` picks one
(`MARKET_DATA_PROVIDER=alpaca`). `NEWS_PROVIDER` accepts a comma-separated
list. The composite provider queries each feed, tolerates any one failing
(quota, plan limits, outage), and dedupes the same story by URL. Adding
Polygon or SEC EDGAR later means one adapter class plus one config value.

**Idempotent upserts on natural keys.** Bars are keyed on
`(symbol, timeframe, ts)` and articles on a hash of the URL. Re-running a
backfill, or receiving the same article from two feeds, never duplicates rows.
We use `INSERT ... ON CONFLICT` rather than read-then-write, because the
read-then-write version races when several workers ingest at once.

**TimescaleDB in production, SQLite locally.** On Postgres, `market_bars`
becomes a hypertable: the access pattern is always "one symbol, one time
range", which is what time-partitioned chunks are built for. Local dev needs
no services running at all.

**Events, not polling.** Each write publishes a small event (`market.bars`,
`news.articles`) on the event bus. The sentiment scorer and trading worker
subscribe to those events. The transport is in-process for dev, Redis Streams
by default in Docker, or Kafka (MSK) at scale, and all three are behind one
interface. Consumers are idempotent because every durable transport here is
at-least-once.

## Trade-offs and known limits

- Alpha Vantage's `NEWS_SENTIMENT` is a premium endpoint on some keys, and
  the free tier allows about 25 calls a day. Alpaca's news feed (Benzinga,
  history back to 2015) therefore comes first in the default list.
- Alpaca's free plan serves SIP (all-exchange) data only once it is at least
  15 minutes old. The adapter falls back to the IEX feed if SIP is refused.
- Daily bars only are exercised end to end today. Intraday timeframes are
  supported by the adapter but not yet by the engine's annualisation.

## Future improvements

- SEC EDGAR filings (8-K, 10-Q) as a news provider.
- Corporate-actions table, so raw prices can also be stored and adjusted on read.
- Data-quality checks: gaps, stale prices, outlier returns.
