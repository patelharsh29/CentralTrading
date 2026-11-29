import SwiftUI

/// Change plans after signup: upgrades go through checkout, downgrades apply immediately.
struct PlansView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var selected: String?
    @State private var busy = false
    @State private var error: String?
    @State private var message: String?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if let message { Text(message).foregroundStyle(Theme.gain).card() }
                    if let error { ErrorBanner(message: error) }
                    ForEach(auth.tiers) { tier in
                        let locked = tier.isPaid && !(auth.flags?.paidSubscriptions ?? false)
                        TierCard(tier: tier, selected: (selected ?? auth.user?.tier) == tier.id,
                                 current: auth.user?.tier == tier.id, locked: locked)
                            .onTapGesture { if !locked { selected = tier.id } }
                    }
                    if let target = auth.tiers.first(where: { $0.id == selected }), target.id != auth.user?.tier {
                        Button(busy ? "Working…" : (target.isPaid ? "Switch to \(target.name): checkout" : "Switch to \(target.name)")) {
                            Task { await apply(target) }
                        }
                        .buttonStyle(PrimaryButtonStyle(enabled: !busy))
                        .disabled(busy)
                    }
                    if let user = auth.user {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Performance fee").font(.headline).foregroundStyle(Theme.text)
                            Text("Your rate: \(Format.num(user.feePct, digits: 2))% of new profits above your high-water mark\(user.isVip ? " (VIP rate)" : "").")
                                .foregroundStyle(Theme.muted)
                            Text(auth.flags?.performanceFee == true ? "Fees are active." : "Fees are not active yet. Nothing is charged.")
                                .font(.caption).foregroundStyle(Theme.faint)
                        }
                        .card()
                    }
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle("Plans")
        }
    }

    private func apply(_ tier: Tier) async {
        busy = true
        error = nil
        message = nil
        do {
            try await auth.changeTier(tier.id)
            await auth.refreshUser()
            message = "You're on \(auth.user?.tier.capitalized ?? tier.name) now."
            selected = nil
        } catch {
            self.error = error.localizedDescription
        }
        busy = false
    }
}
