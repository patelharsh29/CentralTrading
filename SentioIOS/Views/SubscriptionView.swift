import SwiftUI

struct SubscriptionView: View {
    private let flags = FeatureFlagService.shared

    var body: some View {
        NavigationView {
            List(SubscriptionTier.allTiers) { tier in
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(tier.name).font(.headline)
                        Spacer()
                        Text(tier.priceUSDPerMonth == 0 ? "Free" : "$\(tier.priceUSDPerMonth, specifier: "%.2f")/mo")
                            .foregroundColor(.secondary)
                    }
                    Text(tier.modelDescription)
                        .font(.subheadline)
                        .foregroundColor(.secondary)

                    if flags.isTierPurchasable(tier) {
                        Button("Select Plan") { /* trigger purchase flow */ }
                            .buttonStyle(.borderedProminent)
                    } else if tier.priceUSDPerMonth == 0 {
                        Text("Current plan").font(.caption).foregroundColor(.green)
                    } else {
                        Label("Coming soon", systemImage: "lock.fill")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                }
                .padding(.vertical, 4)
            }
            .navigationTitle("Plans")
        }
    }
}

#Preview {
    SubscriptionView()
}
