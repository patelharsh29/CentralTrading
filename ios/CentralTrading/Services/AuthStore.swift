import Foundation

/// App-wide session state: the signed-in user and server config (feature
/// flags + plans). Replaces the old mock AuthService with real calls.
///
/// Paid signup mirrors the website exactly:
///   signup(tier: "pro") -> server returns checkout_url -> hosted checkout
///   -> backend redirects to centraltrading://checkout?session_id=...
///   -> completeCheckout verifies payment server-side -> account created.
@MainActor
final class AuthStore: ObservableObject {
    @Published var user: User?
    @Published var config: AppConfig?
    @Published var isLoading = true

    private let api = APIClient.shared

    var flags: AppConfig.Flags? { config?.flags }
    var tiers: [Tier] { config?.tiers ?? [] }

    func bootstrap() async {
        isLoading = true
        config = try? await api.get("/config")
        if api.token != nil { await refreshUser() }
        isLoading = false
    }

    func refreshUser() async {
        do {
            user = try await api.get("/auth/me")
        } catch let error as APIError where error.status == 401 {
            signOut()
        } catch {
            // Offline or server down: keep the cached session; views show errors.
        }
    }

    func login(email: String, password: String) async throws {
        let result: AuthResult = try await api.send("POST", "/auth/login", body: ["email": email, "password": password])
        apply(result)
    }

    /// Free plans sign in immediately; paid plans open checkout first and the
    /// account is only created once the payment is confirmed.
    func signup(email: String, password: String, name: String, tier: String) async throws {
        let result: AuthResult = try await api.send("POST", "/auth/signup", body: [
            "email": email, "password": password, "display_name": name, "tier": tier, "client": "ios",
        ])
        try await handle(result)
    }

    func signInWithGoogle(tier: String = "free") async throws {
        guard let url = api.url("/auth/google/start?tier=\(tier)&client=ios") else { return }
        try await handleCallback(try await WebAuthenticator.shared.start(url))
    }

    /// Upgrade (via checkout) or downgrade (immediate) after signup.
    func changeTier(_ tier: String) async throws {
        let result: AuthResult = try await api.send("POST", "/billing/change-tier", body: ["tier": tier, "client": "ios"])
        try await handle(result)
    }

    func updateName(_ name: String) async throws {
        user = try await api.send("PATCH", "/auth/me", body: ["display_name": name])
    }

    func signOut() {
        api.token = nil
        user = nil
    }

    // MARK: - Internals

    private func handle(_ result: AuthResult) async throws {
        if result.status == "payment_required", let raw = result.checkoutUrl, let url = URL(string: raw) {
            try await handleCallback(try await WebAuthenticator.shared.start(url))
        } else {
            apply(result)
        }
    }

    private func handleCallback(_ callback: URL) async throws {
        if callback.queryValue("cancelled") != nil {
            throw APIError.http(0, "Checkout was cancelled. Nothing was charged.")
        }
        if let token = callback.queryValue("token") {  // Google sign-in
            api.token = token
            await refreshUser()
        } else if let sessionId = callback.queryValue("session_id") {  // checkout finished
            let result: AuthResult = try await api.send("POST", "/billing/checkout/complete", body: ["session_id": sessionId])
            apply(result)
        }
    }

    private func apply(_ result: AuthResult) {
        if let token = result.token { api.token = token }
        if let user = result.user { self.user = user }
    }
}
