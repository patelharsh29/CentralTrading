"""Central Trading backend.

Package layout (back to front, mirroring the build plan):

    ingestion/   market data + news providers and storage          (step 1)
    sentiment/   article scoring and time-decayed sentiment features (step 2)
    engine_client/ bridge to the C++ backtesting/execution engine   (step 3)
    signals/     ML signal models (AFML-style labeling, purged CV)  (step 4)
    api/, accounts/, billing/, llm/, brokers/, banking/, risk/,
    trading/     the product backend                                (step 5)

Every external integration lives behind an abstract interface plus a
``ProviderRegistry`` (see ``providers.py``), so swapping Alpaca for another
broker or Claude for another model is a config change, not a rewrite.
"""

__version__ = "0.1.0"
