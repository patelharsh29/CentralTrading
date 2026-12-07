# Central Trading

A paper-trading platform with machine-learning auto-traders, plain-English
strategies, a live portfolio, and options research, on web and iOS.
**Paper money only.**

**Live demo:** https://35-211-93-206.sslip.io. It's a free beta: sign up
with any email and you get a $100,000 paper account.

![Portfolio](docs/screenshots/portfolio.png)

The project is also a learning lab for what quant and ML engineers do. Every
model is judged out of sample, and every claim in this README was measured;
the numbers are in [Measured results](#measured-results).

---

## What it does

| Page | What you can do |
|---|---|
| **Portfolio** | Watch your total value update live (Server-Sent Events), see every holding with the strategy that owns it, follow every order as it happens, and **Cash out** (pause everything, then sell everything) in one click. |
| **Stocks / Crypto** | Browse the whole market (13,000+ US stocks, every tradable coin). Start an **AI auto-trader** that ranks the market daily and sizes positions by forecast volatility; it shows its real out-of-sample track record before you start it. Write **practice strategies** in plain English. |
| **Practice strategies** | *"Buy $5,000 of AAPL and sell when it peaks"*. Claude compiles the words into exact rules and reads them back to you before anything runs. Each plan comes with a backtest against buy & hold and a chat to adjust it. Every change is shown as a proposal and applied only when you press Apply. |
| **Options** | A volatility scanner (implied vs forecast volatility), a per-symbol outlook, defined-risk paper spreads, and the research behind them. The **options auto-trader is "coming soon"**: it launches only when a strategy beats buy & hold after costs, on SPY, QQQ and IWM, and survives a 2020-style crash. |
| **Chat** | A general AI assistant that knows the markets. |

| | |
|---|---|
| ![Stocks](docs/screenshots/stocks.png) | ![Practice strategy](docs/screenshots/practice.png) |
| ![Auto-trader](docs/screenshots/autotrader.png) | ![Options](docs/screenshots/options.png) |
| ![Crypto](docs/screenshots/crypto.png) | ![Mobile](docs/screenshots/mobile.png) |

### How the AI auto-traders decide (honestly)

Each day the worker trains an ensemble of seven models on the most liquid
stocks or coins:

* scikit-learn gradient boosting, LightGBM, XGBoost, random forest, ridge,
  an MLP, and a PyTorch MLP.

It then follows a rule fixed **before** looking at any results:

1. trade the **ML ensemble** if its out-of-sample track record passes a
   significance test;
2. otherwise trade the **factor rules** (momentum, 52-week high, low
   volatility) if *they* pass;
3. otherwise **hold the index** (SPY or BTC) and say so on the page.

Today the crypto trader runs the ML ensemble, which has real tested skill.
The stock trader holds SPY, because no stock model has beaten the market
out of sample. Details are under [Measured results](#measured-results).

---

## Run it locally

Requirements: Python 3.12, Node 20+, CMake 3.20+ with a C++20 compiler.
Xcode 16+ is needed for iOS. Docker is optional.

```bash
git clone https://github.com/patelharsh29/CentralTrading.git && cd CentralTrading
cp .env.example .env     # every key is optional: missing providers fall back to offline mocks
make setup               # Python venv + backend deps, web deps, C++ engine build
make api                 # API   -> http://localhost:8000   (OpenAPI docs at /docs)
make worker              # models, auto-traders, practice plans (separate terminal)
make web                 # web   -> http://localhost:5173
```

The whole production-like stack (Postgres/TimescaleDB, Redis, API, worker,
web) runs in Docker:

```bash
docker compose up --build   # web on http://localhost:5173
```

**Useful `.env` keys** (all free tiers work):

| Key | What it enables |
|---|---|
| `ALPACA_API_KEY`, `ALPACA_API_SECRET` | Real market data (paper account keys are fine). Without them: synthetic prices. |
| `ANTHROPIC_API_KEY` | Claude for chat, strategy compiling and strategy chat. Without it: a rule-based compiler and a mock chat. |
| `FLAG_OPEN_BETA=true` | Every paper feature free for all sign-ups (the hosted beta uses this). |
| `LLM_DAILY_CALL_LIMIT` | A global daily cap on paid LLM calls. |
| `SEC_CONTACT_EMAIL` | Your email, which SEC EDGAR requires for the fundamentals research data. |

**iOS:** open `ios/CentralTrading.xcodeproj` in Xcode and run it on a
simulator while the API is running. Settings → Server points it at another
host.

**Tests:**

```bash
make test        # C++ engine tests + 349 backend tests
```

> **Intel Mac:** if LightGBM/XGBoost fail to import with a `libomp` error,
> copy `sklearn/.dylibs/libomp.dylib` next to each library's `.so`. Homebrew's
> libomp no longer supports Intel.

---

## Architecture

```
            web (React + TS) ─┐                 ┌─ Alpaca (market data, paper broker)
           iOS (SwiftUI) ─────┼── FastAPI ──────┼─ Anthropic Claude (chat, compiling)
                              │   (sync + SSE)  └─ SEC EDGAR, Yahoo (research history)
                              │
        worker: model loop ───┤ thread 1: rebuild the ML models daily (minutes of CPU)
                trading loop ─┘ thread 2: auto-traders + practice plans every 5 min
                              │
          Postgres / SQLite ──┴── C++20 backtest engine (subprocess, JSON over stdio)
```

| Path | What |
|---|---|
| `backend/central_trading/` | FastAPI app, worker, ML (`ml/`), risk and sizing (`risk/`), auto-traders, practice plans, strategy chat, portfolio, options, research tooling (`ml/research/`), long-history data (`ingestion/history/`) |
| `engine/` | C++20 backtester: Carver-style forecasts, vol targeting, realistic fills, parallel parameter sweeps. No third-party dependencies. |
| `web/` | React + TypeScript (Vite), black and red theme |
| `ios/` | SwiftUI app with the same features (local build) |
| `infra/` | Docker Compose, Kubernetes, Terraform, and the Hugging Face single-container deployment |
| `docs/architecture/` | Why each component is built the way it is, with the book and paper behind every algorithm |

Every external service sits behind a provider registry, so swapping
Alpaca, Claude or Stripe is a config change
([`docs/architecture/05-backend.md`](docs/architecture/05-backend.md)). The
quant sources are listed in
[`docs/architecture/quant-references.md`](docs/architecture/quant-references.md),
including:

* Carver, *Systematic Trading*;
* López de Prado, *Advances in Financial Machine Learning*;
* Gu, Kelly & Xiu (2020);
* Grinold & Kahn, *Active Portfolio Management*;
* Corsi (2009, the HAR volatility model).

---

## Measured results

All numbers are out of sample: walk-forward, with the purged final 12 months
held back in a lockbox. Rank IC is the correlation between the model's
ranking and what actually happened next; 0 means no skill.

### Prediction skill

| Model | Data | Rank IC | t-stat | Verdict |
|---|---|---|---|---|
| **Crypto ensemble** (30 coins, 7-day horizon) | Alpaca, 2022–2026, 251 weeks | **0.109** | **5.75** | Real skill, traded |
| Stock ensemble (500 stocks, 21-day) | Alpaca, 2022–2026, 52 months | 0.003 | 0.13 | No skill, so the trader holds SPY |
| Stock ensemble, price features | 30 years of point-in-time S&P 500 (1997–2025), 345 months | 0.0145 | 1.63 | Not significant |
| … plus SEC fundamentals | same, with fundamentals from 2010 onward | 0.0164 | 1.91 | Not significant |
| … split by era | 1997–2007 / 2008–15 / 2016–25 | 0.028 / 0.008 / 0.001 | 1.95 / 0.50 / 0.05 | Edge decayed after publication (McLean & Pontiff 2016) |
| 30 Optuna trials (LightGBM) | research window | best 0.006 | 0.19 → 0.00 after correcting for 30 tries | Tuning can't create skill |
| News sentiment: FinBERT vs word lists | 6,031 articles, 2026 | −0.03 / −0.04 | −1.2 / −1.9 | No predictive power yet |

Backtests (after costs):

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| Crypto auto-trader | 17.2% | 0.70 | −35% |
| BTC buy & hold | 8.2% | 0.41 | −67% |
| … with mean-variance sizing (research) | 25.7% | 0.92 | −32% |

The mean-variance improvement is within noise, so it isn't shipped.

### Engineering

| What | Result |
|---|---|
| Live-portfolio load test, 500 concurrent users | Every stream updates every ~3 s with 0 errors. Getting there fixed a stream that held a database connection for its lifetime, a thread-pool/connection-pool deadlock at 200 users, and a thundering herd on price fetches. |
| C++ parallel parameter sweep, 60 backtests | 234 ms on 1 thread, 30 ms on 12 threads (7.8×), with bit-identical results |
| GPU (Apple/AMD via MPS) vs CPU | FinBERT 3.4× faster on the GPU. The small MLP is *not*: at batch 512 the CPU wins; at 4096 they tie. |
| HAR vs EWMA volatility forecasts | HAR has lower error on 16 of 16 stocks; the portfolio effect is within noise |
| Options simulator validation | Reproduces the CBOE PUT index (7.9% vs 8.0% a year, correlation 0.88) |

The full write-ups are in `docs/architecture/`:

* [`09-predictions-and-validation.md`](docs/architecture/09-predictions-and-validation.md)
* [`10-options.md`](docs/architecture/10-options.md)
* [`11-trading-v2.md`](docs/architecture/11-trading-v2.md)
* [`12-research-and-performance.md`](docs/architecture/12-research-and-performance.md)
* [`13-long-history.md`](docs/architecture/13-long-history.md)

---

## Hosting

The public beta runs on **Google Cloud's Always Free tier**: one `e2-micro`
server (2 shared vCPUs, 1 GB RAM, 30 GB disk) in us-east1, always on, at no
cost ([`infra/gcp/`](infra/gcp/)):

* One container holds the web app (nginx), **FastAPI**, and the **worker**
  that retrains the models daily and runs the auto-traders and practice
  plans. The database is **SQLite** on a persistent volume, backed up nightly
  with 14 days kept. Postgres plus Redis would not fit in 1 GB.
* 2 GB of swap absorbs the model build's memory peak. Measured: about 535 MB
  in use when idle.
* **Caddy** handles HTTPS with automatic Let's Encrypt certificates. The
  hostname is `<ip>.sslip.io`, a free DNS name that points at the server, so
  no domain purchase is needed.
* The image is built for `linux/amd64` on the developer's machine and
  streamed to the server (`docker save | ssh docker load`): building on a
  1 GB server would be slow and risk running out of memory.
* **Cost guard rails.** Everything created is inside the free tier (standard
  disk, Standard network tier, ephemeral IP). A budget of 0.01 emails on any
  spend, and a kill switch on the server (`killswitch.py`, cron every 5
  minutes) reads the budget's Pub/Sub updates and unlinks billing from the
  project if the month's net cost goes above $0.00.
* The owner's account trades in the owner's Alpaca **paper** account
  (deploys refuse a non-paper Alpaca URL); everyone else uses the built-in
  paper broker. A global daily cap limits paid AI calls.

```bash
python infra/gcp/provision.py   # project, budget + kill switch, firewall, e2-micro (needs gcloud auth)
python infra/gcp/deploy.py      # build amd64 image, upload, write server secrets, compose up, health check
```

Alternatives tried or considered:

* **Oracle Cloud Always Free** (4 ARM cores, 24 GB) is far bigger and fully
  scripted in `infra/oracle/`, but its free ARM capacity in Toronto never
  opened up: 1,805 launch attempts over a week all got "Out of host capacity".
* **Hugging Face Spaces**, scripted in `infra/huggingface/` (the single
  container used here), now needs a $9/month PRO plan for Docker Spaces.
* **Render's free tier** has 512 MB RAM, sleeps when idle, and runs no free
  background workers, so the auto-traders wouldn't run.

The Kubernetes and Terraform setup in `infra/` is the scale-up path.

## Status and scope

* **Paper trading only.** Real-money trading and performance fees are
  built, but switched off by default (`FLAG_LIVE_TRADING`,
  `FLAG_PERFORMANCE_FEE`) until securities counsel approves.
* **iOS** is a local Xcode build, not on the App Store.
* **Next research:** less efficient markets (more crypto history, small
  caps) and longer holding periods. The stock model stays in index mode
  until something clears the t ≥ 3 bar in the lockbox.
