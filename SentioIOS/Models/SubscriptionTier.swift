import Foundation

/// Defines a subscription tier. `isPubliclyAvailable = false` means the tier
/// is fully built and functional in the codebase, but the UI shows a
/// "Coming Soon" state instead of allowing purchase. Flip the flag when
/// ready to launch it — no code changes needed elsewhere.
struct SubscriptionTier: Identifiable, Codable {
    let id: String
    let name: String
    let priceUSDPerMonth: Double
    let modelDescription: String       // e.g. which LLM tier powers this plan
    let maxTradingStrategies: Int
    let isPubliclyAvailable: Bool

    static let allTiers: [SubscriptionTier] = [
        SubscriptionTier(
            id: "free",
            name: "Free",
            priceUSDPerMonth: 0,
            modelDescription: "Standard model, limited daily messages",
            maxTradingStrategies: 1,
            isPubliclyAvailable: true
        ),
        SubscriptionTier(
            id: "pro",
            name: "Pro",
            priceUSDPerMonth: 19.99,
            modelDescription: "Faster model, higher usage limits",
            maxTradingStrategies: 5,
            isPubliclyAvailable: false   // built, gated behind "Coming Soon"
        ),
        SubscriptionTier(
            id: "elite",
            name: "Elite",
            priceUSDPerMonth: 49.99,
            modelDescription: "Top-tier model, unlimited strategies",
            maxTradingStrategies: -1, // unlimited
            isPubliclyAvailable: false   // built, gated behind "Coming Soon"
        )
    ]
}
