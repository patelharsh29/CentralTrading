1. Data ingestion infrastructure
Pull and store two distinct data types: (1) historical + real-time market data (prices, volume) via a feed like Polygon.io or Alpaca's data API, into a time-series DB (TimescaleDB); (2) financial news/articles via NewsAPI, Alpha Vantage News, or SEC EDGAR filings, into a document store, tagged by ticker and timestamp.

2. News & sentiment analysis pipeline
An NLP layer that scores each article: sentiment (positive/negative/neutral), relevance to a specific company, and an event category (earnings, lawsuit, product launch, etc). Use a fine-tuned transformer (e.g. FinBERT-style) or an LLM call for this scoring — output becomes a structured, time-decayed feature (a big surprise today matters more than one from three weeks ago), not a chat answer.

3. C++ trading engine core
The backtesting + execution engine. It ingests both technical features (price/volume patterns) AND the sentiment features from step 2 as inputs to its signal logic. This is where your quant/low-latency work lives — the engine itself doesn't care that sentiment came from an NLP model, it just treats it as another numeric input.

4. ML models for signal generation
Train models (PyTorch for the sentiment/embedding side, scikit-learn or gradient boosting for the combined feature set) that take technical + sentiment features and output trade signals or position sizing recommendations. This is where you rigorously backtest to catch overfitting before anything touches real logic.

5. Backend API & orchestration layer
The Go/Python service tying it together: auth, user accounts, subscription tiers + payment (Stripe), the VIP fee-override logic (flagged off), the LLM chat orchestration (general chat + prompt-to-strategy parsing), and calls out to the C++ engine via gRPC plus broker/crypto/bank (Plaid) integrations.

6. Database, caching, streaming, and cloud infra
Postgres for accounts/transactions, Redis for session/caching, Kafka for streaming live market data and news through the pipeline, Docker + Kubernetes for deployment, Terraform for infra-as-code. This is the layer that makes everything above it actually run reliably at scale.

7. Web frontend
The first user-facing surface. Signup flow asks for tier at account creation — free tier creates immediately, paid tier routes to Stripe checkout first, account is created on successful payment. Includes the chat UI, trading dashboard, and a tier-change page post-signup.

8. iOS app (rebuilt against the real backend)
Now that the backend contracts are final, rebuild the Sentio iOS app for real: real auth, real API calls replacing the mocks, the same signup-with-tier-selection and payment-first flow as web, plus the tier-upgrade screen. This is intentionally last, per your instinct.

