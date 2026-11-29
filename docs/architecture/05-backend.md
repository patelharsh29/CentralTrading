# Backend API and orchestration

## What it does

One FastAPI service (`backend/central_trading/api/`) that serves both the web
app and the iOS app:

| Area | Endpoints (all under `/api`) |
|---|---|
| Config | `GET /config`: feature flags and tier catalogue (clients render from this) |
| Auth | `POST /auth/signup`, `POST /auth/login`, `GET /auth/google/start`, `GET/PATCH /auth/me` |
| Billing | `POST /billing/change-tier`, `POST /billing/checkout/complete`, `GET /billing/return`, `POST /billing/webhook` |
| Admin (master only) | `GET /admin/users`, `PUT /admin/users/{id}/fee` (VIP rate), `PUT /admin/users/{id}/halt` |
| Chat | conversations CRUD, `POST /chat/conversations/{id}/messages` (SSE stream), `GET /chat/usage` |
| Trading | strategies CRUD, `/backtest`, `/rebalance`, `/status`, `GET /trading/account`, `/orders`, `/market`, `/fees` |
| Brokers | connect, list, and remove a user's own Alpaca keys (validated, then encrypted) |
| Banking | link token, bank links, deposits and withdrawals |

Interactive docs are served at `http://localhost:8000/docs` while the API runs.

## Key flows

**Signup with tier selection, paid tiers pay first.** A free signup creates
the account immediately. A paid signup stores a `PendingSignup` with the
password already hashed, opens hosted checkout, and returns `checkout_url`.
After payment the provider redirects to `/api/billing/return`, which sends
the browser to the web app or the iOS deep link
(`centraltrading://checkout?session_id=…`). The client then calls
`/billing/checkout/complete`. The server **verifies the payment with the
provider** (it never trusts the redirect alone) and creates the user on the
paid tier. The Stripe webhook runs the same idempotent function, so closing
the tab after paying still creates the account. Tier changes after signup
use the same machinery.

**Payments without a Stripe account.** `PAYMENT_PROVIDER=mock` serves a
red-and-black test checkout page from the API itself, so the full flow
works today on web and iOS. Switching to `stripe` is a config change.

**VIP fees.** Every user has an effective performance-fee rate: 0% for the
master account (the user whose email matches `MASTER_USER_EMAIL`), the VIP
override if the master has set one (capped at the default), or 5%. The
high-water-mark calculation runs and is shown as a **preview**. It is never
charged while `FLAG_PERFORMANCE_FEE=false`. Charging other people a share of
their profits is regulated investment-adviser activity, so the flag stays
off until a securities lawyer signs off.

**Trading pipeline.**

```
prompt ──LLM (JSON schema)──► StrategySpec ──code──► engine rules + risk config
bars + decayed sentiment (+ walk-forward ML) ──C++ engine──► metrics, targets
targets − broker positions ──► orders ──risk.check_orders──► broker
```

The LLM only interprets; validated, deterministic code decides everything
else. The same engine run produces both backtests and live targets, so live
trading can't drift from what was tested. Each backtest increments the
strategy's trial count, and the response includes the **Deflated Sharpe
Ratio** for that count.

**Pre-trade risk** (`risk/__init__.py`) is plain code with no model in the
loop: global kill switch, per-user halt, a live-trading gate (flag *and*
tier), crypto gate, no shorting unless allowed, daily loss limit (only
risk-reducing orders after −5%), order notional cap, position cap (oversized
buys are clipped), and gross exposure cap. Every rejection is stored with a
reason and shown to the user.

**Non-custodial by design.** Orders go to the user's *own* broker through
encrypted API keys. The master account can use the platform's Alpaca keys,
and everyone else gets a built-in paper account until they connect a broker.
Bank transfers move money between the user's bank and their brokerage, never
through us.

## Provider seams (config only)

| Capability | Env var | Options today |
|---|---|---|
| LLM | `LLM_PROVIDER`, `LLM_MODEL_*`, `LLM_EFFORT_*` | `anthropic`, `openai_compatible` (OpenAI, vLLM, Ollama...), `mock` |
| Market data | `MARKET_DATA_PROVIDER` | `alpaca`, `synthetic` |
| News | `NEWS_PROVIDER` (comma list) | `alpaca`, `alpha_vantage`, `synthetic` |
| Sentiment | `SENTIMENT_SCORER` | `hybrid`, `lexicon`, `provider`, `llm` |
| Payments | `PAYMENT_PROVIDER` | `mock`, `stripe` |
| Banking | `BANKING_PROVIDER` | `mock`, `plaid` |
| Brokers | per user, plus `BROKER_PROVIDER` | `alpaca` (paper/live), built-in `paper` |
| Event bus | `EVENT_BUS` | `memory`, `redis`, `kafka` |

## Claude API usage notes

The Claude adapter uses the official SDK. Thinking is adaptive by default,
and depth is set per tier with `output_config.effort`. Structured tasks use
`output_config.format` (JSON schema). Requests opt into server-side refusal
fallbacks (`fallbacks="default"`), and `stop_reason` is still checked. All
tiers default to `claude-opus-5-5` at different effort levels. Pointing the
free tier or news scoring at a cheaper model is a single env change
(`LLM_MODEL_FREE`, `LLM_MODEL_UTILITY`).
