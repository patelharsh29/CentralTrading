# iOS app

## What it does

SwiftUI app with the same features as the website: tier-first signup with
payment before account creation, login, Google sign-in, streaming chat,
prompt-to-strategy, backtests with Swift Charts, rebalancing,
activate/pause, plan changes, broker connection, bank link and transfers,
and master-only admin. Code: `ios/`.

## Why it's built this way

- **Built last, against a finished API.** The early scaffold used mocks. The
  rebuild swaps those for `APIClient`, which calls the real endpoints. The
  scaffold's files were moved, not deleted, so their history carries over.
- **The server decides what's live.** Plans, prices, limits, and feature
  flags come from `GET /api/config`, replacing the old hardcoded
  `FeatureFlagService` and `SubscriptionTier`. Launching a feature or
  changing a price needs no App Store release.
- **Secure, SDK-free web flows.** Checkout and Google sign-in run in
  `ASWebAuthenticationSession`, Apple's secure browser sheet. It shares
  cookies with Safari and returns the app's deep link. There are no Stripe
  or Google SDKs, and the flow is the same one the web uses.
- **The session token lives in the Keychain**, never in UserDefaults.
- **Codable models with snake_case conversion.** The models mirror the API
  one-to-one and were checked by decoding live API responses.
- **Simple state management.** One `@MainActor` `AuthStore` holds the
  session. Screens own their own data and load it with `.task` and
  pull-to-refresh, which avoids a global store until the app needs one.

## App Store notes for later

- The app sells digital subscriptions. Apple's rules generally require
  In-App Purchase (StoreKit) for subscriptions bought inside iOS apps, with
  some reader-app and regional exceptions. Before submitting, either add a
  StoreKit payment provider (the backend's payment interface is built for
  another adapter) or keep purchasing web-only and link out where Apple allows it.
- Apps that trade securities generally need to be published by the
  registered entity (a company, not an individual developer account), and
  App Review asks for the relevant licensing or partner information.
