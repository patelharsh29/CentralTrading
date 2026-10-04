import Foundation

struct User: Identifiable, Codable {
    let id: String
    var email: String
    var displayName: String
    var subscriptionTierId: String
    var isMasterUser: Bool          // true only for the platform owner account
    var customFeeOverridePercent: Double?  // set by master user for VIP accounts; nil = default fee applies
}
