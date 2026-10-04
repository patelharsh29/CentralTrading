import Foundation

/// Single source of truth for what's actually released to the public.
/// Keep ALL "not live yet" gating here rather than scattered through views,
/// so flipping a feature on later is a one-line change.
final class FeatureFlagService {
    static let shared = FeatureFlagService()

    // Master switches — flip these when a feature is ready for the public.
    let paidSubscriptionsEnabled = false     // Pro / Elite purchase flow
    let performanceFeeEnabled = false        // 5% cut / VIP custom-fee logic
    let cryptoTradingEnabled = false         // crypto execution
    let bankLinkingEnabled = false           // Plaid deposit/withdraw

    // Stocks + the free-tier LLM chat are the current public release.
    let stockTradingEnabled = true
    let freeTierChatEnabled = true

    func isTierPurchasable(_ tier: SubscriptionTier) -> Bool {
        return tier.isPubliclyAvailable && paidSubscriptionsEnabled
    }
}
