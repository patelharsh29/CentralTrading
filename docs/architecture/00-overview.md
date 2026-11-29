# System overview

```
                 ┌──────────── clients ─────────────┐
                 │  web (React)        iOS (SwiftUI) │
                 └───────────────┬──────────────────┘
                                 │ HTTPS /api (JSON + SSE)
┌────────────────────────────────▼─────────────────────────────────┐
│ FastAPI backend (backend/central_trading)                        │
│  auth · billing · admin · chat · trading · brokers · banking     │
│  risk checks (deterministic)   LLM layer (Claude / OpenAI-compat) │
└───┬───────────────┬──────────────────┬────────────────┬──────────┘
    │               │                  │                │
    ▼               ▼                  ▼                ▼
 ingestion      sentiment          signals (ML)    engine_client ──► C++ engine
 (bars, news)   (scores, decay)    (AFML pipeline)                  (engine/)
    │               │                  │
    └──── Postgres/Timescale · Redis Streams/Kafka events ──────────┘
```

Built back to front. Each layer only depends on the layers beneath it:

| # | Layer | Doc |
|---|---|---|
| 1 | Data ingestion | [01-data-ingestion.md](01-data-ingestion.md) |
| 2 | News sentiment | [02-sentiment-pipeline.md](02-sentiment-pipeline.md) |
| 3 | C++ engine | [03-trading-engine.md](03-trading-engine.md) |
| 4 | ML signals | [04-signal-models.md](04-signal-models.md) |
| 5 | Backend API | [05-backend.md](05-backend.md) |
| 6 | Infrastructure | [06-infra.md](06-infra.md) |
| 7 | Web | [07-web.md](07-web.md) |
| 8 | iOS | [08-ios.md](08-ios.md) |
| + | Prediction-first strategies and their out-of-sample test | [09-predictions-and-validation.md](09-predictions-and-validation.md) |
| + | Options research: volatility model, pricing, backtests | [10-options.md](10-options.md) |

Sources for every quantitative technique: [quant-references.md](quant-references.md).

## Principles that run through every layer

1. **Every integration is swappable by config.** Each external service sits
   behind an interface plus a registry (`providers.py`). A bigger model, a
   different broker, or another data feed is one adapter and one env var.
2. **The LLM interprets; code decides.** Prompts become validated specs.
   Sizing, risk limits, and order placement are deterministic and tested.
3. **No look-ahead, no self-deception.** Strict news cutoffs, next-open
   fills, purged CV, walk-forward ML, PSR/DSR, and a buy-and-hold benchmark
   on every backtest.
4. **Non-custodial, legally cautious defaults.** Users' money stays at their
   broker. Performance fees and live trading are behind flags that start off.
5. **Everything runs offline.** Mock or synthetic providers let the whole
   product, including payments and banking, work before any third-party
   account exists.
