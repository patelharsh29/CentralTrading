import Foundation

// Codable mirrors of the Central Trading API (backend/central_trading/api).
// JSON uses snake_case; the decoder converts to camelCase automatically.
// Timestamps are kept as ISO-8601 strings and formatted at display time.

struct AppConfig: Codable {
    struct Flags: Codable {
        let paidSubscriptions: Bool
        let performanceFee: Bool
        let cryptoTrading: Bool
        let bankLinking: Bool
        let liveTrading: Bool
        let googleAuth: Bool
        let tradingKillSwitch: Bool
    }
    struct Providers: Codable {
        let payments: String
        let banking: String
        let llm: String
    }
    let appName: String
    let flags: Flags
    let providers: Providers
    let tiers: [Tier]
    let defaultPerformanceFeePct: Double
}

/// A subscription plan. Served by the backend so prices and limits change
/// without an app update (replaces the old hardcoded SubscriptionTier).
struct Tier: Codable, Identifiable, Hashable {
    let id: String
    let name: String
    let priceUsd: Double
    let tagline: String
    let chatMessagesPerDay: Int?
    let maxStrategies: Int?
    let mlSignals: Bool
    let liveTrading: Bool
    let features: [String]
    let isPaid: Bool
}

struct User: Codable, Identifiable {
    let id: String
    var email: String
    var displayName: String
    var tier: String
    var isMaster: Bool
    var isVip: Bool
    /// Effective performance-fee rate: 0 for the master account, the VIP
    /// override if the master set one, otherwise the default (5%).
    var feePct: Double
    var hasPassword: Bool
    var googleLinked: Bool
    var tradingHalted: Bool
    var createdAt: String
}

struct AuthResult: Codable {
    let status: String  // active | updated | payment_required
    let token: String?
    let user: User?
    let checkoutUrl: String?
}

struct Conversation: Codable, Identifiable, Hashable {
    let id: String
    let title: String
    let updatedAt: String
}

struct ChatMessage: Codable, Identifiable, Equatable {
    let id: String
    let role: String  // user | assistant
    var content: String
    let createdAt: String
}

struct ChatUsage: Codable {
    let used: Int
    let limit: Int?
}

struct BrokerConnection: Codable, Identifiable {
    let id: String
    let provider: String
    let isPaper: Bool
    let label: String
}

struct BankLink: Codable, Identifiable {
    let id: String
    let institution: String
    let mask: String
}

struct LinkToken: Codable {
    let provider: String
    let linkToken: String
}

struct Transfer: Codable, Identifiable {
    let id: String
    let direction: String
    let amount: Double
    let status: String
    let createdAt: String
}

struct FeeInfo: Codable {
    let ratePct: Double
    let enabled: Bool
    let previewFee: Double
    let note: String
}
