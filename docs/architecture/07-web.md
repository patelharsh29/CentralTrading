# Web frontend

## What it does

The React + TypeScript single-page app (Vite) in `web/` is the first
user-facing surface:

- **Landing** with features and live pricing (from `GET /api/config`).
- **Signup in two steps**: pick a plan, then account details. A paid plan
  goes to hosted checkout and comes back to `/checkout/complete`, which asks
  the server to verify payment and create the account. Google sign-in goes
  through the server's OAuth flow and lands on `/auth/callback#token=…`.
- **Chat**: conversation list, streamed Markdown replies (SSE over `fetch`),
  and daily usage against the plan limit.
- **Trading**: describe a strategy in plain English, view the account and
  positions, look up a symbol (price chart, news sentiment, headlines), and
  see recent orders with rejection reasons.
- **Strategy detail**: parsed spec, backtest (equity versus buy-and-hold,
  drawdown, metrics including PSR and Deflated Sharpe, trades), *Rebalance
  now*, and activate/pause auto-trading.
- **Plans**: change tier after signup (upgrade through checkout, downgrade
  immediately).
- **Settings**: profile, connect your own Alpaca keys, link a bank,
  deposit/withdraw, and the fee preview.
- **Admin** (master only): every user, VIP fee rates, per-user trading halt.

## Why it's built this way

- **Server-driven features.** Flags and the tier catalogue come from the API,
  so "Coming soon" versus live is a server setting. Web and iOS can never
  disagree, and launching a feature doesn't require shipping a client.
- **Few dependencies.** React, React Router, and react-markdown only. The
  charts are a ~90-line SVG component: there's less to audit and update,
  and the bundle stays small.
- **Same-origin API.** In dev, Vite proxies `/api` to FastAPI. In production
  nginx does the same (`web/nginx.conf`, with buffering off so chat streams).
  There's no CORS to manage, and auth tokens never cross origins.
- **Black-and-red theme as tokens.** Every color is a CSS variable in
  `styles.css`. The iOS `Theme.swift` mirrors the same values.

## Run it

```bash
make api    # terminal 1: http://localhost:8000
make web    # terminal 2: http://localhost:5173
```
