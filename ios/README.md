# Central Trading: iOS (SwiftUI)

The native iPhone/iPad app. It talks to the same backend as the website
(`backend/`), so accounts, plans, strategies, and chats are shared.

## Run it

1. Start the backend from the repo root: `make api` (http://localhost:8000).
2. Open `ios/CentralTrading.xcodeproj` in Xcode and press Run (any iOS 17+ simulator).
   - Or from the terminal: `make ios` builds for the simulator.
3. On a physical iPhone, open **Settings → Server** in the app and enter your
   Mac's LAN address (for example `http://192.168.1.20:8000`). Also start the
   API with `HOST=0.0.0.0`, and set your Apple developer team under *Signing
   & Capabilities*.

## Structure

```
CentralTrading/
  CentralTradingApp.swift      app entry + RootView (signed-in vs signed-out)
  Theme/Theme.swift            black & red palette, button/card styles
  Models/APIModels.swift       Codable mirrors of the API (snake_case decoded)
  Services/
    APIClient.swift            URLSession client, SSE streaming for chat
    AuthStore.swift            session state, signup/login/Google, tier changes
    WebAuthenticator.swift     ASWebAuthenticationSession for checkout + Google
    KeychainStore.swift        session token in the Keychain
  Views/
    Auth/LoginView.swift       Welcome, Login, two-step Signup (plan → details), TierCard
    Chat/ChatView.swift        conversation list + streaming chat
    Trading/TradingView.swift  strategies, account, orders, backtest charts (Swift Charts)
    Plans/PlansView.swift      change plan after signup
    Settings/SettingsView.swift profile, broker keys, bank link, transfers, server URL
    Admin/AdminView.swift      master-only VIP fee rates and per-user halt
```

The Xcode project uses a file-system-synchronized group, so new Swift files
under `CentralTrading/` are picked up automatically with no project-file edits.

## How payment-first signup works on iOS

Choosing a paid plan calls `POST /api/auth/signup`. The server answers with
a checkout URL, which opens in a secure in-app browser sheet
(`ASWebAuthenticationSession`). When payment completes, the backend
redirects to `centraltrading://checkout?session_id=…`. The sheet catches
that URL and the app calls `/api/billing/checkout/complete`. The server
verifies the payment and creates the account on the paid tier. Google
sign-in uses the same sheet and returns `centraltrading://auth?token=…`.
No URL-scheme registration is needed.
