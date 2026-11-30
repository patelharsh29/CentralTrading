import SwiftUI

/// v2 navigation: Portfolio (home), Stocks, Crypto, Options, Chat, and More
/// (Plans, Settings, Admin for the master account).
struct MainTabView: View {
    var body: some View {
        TabView {
            PortfolioView()
                .tabItem { Label("Portfolio", systemImage: "chart.pie.fill") }
            MarketView(assetClass: "stocks")
                .tabItem { Label("Stocks", systemImage: "chart.line.uptrend.xyaxis") }
            MarketView(assetClass: "crypto")
                .tabItem { Label("Crypto", systemImage: "bitcoinsign.circle.fill") }
            OptionsView()
                .tabItem { Label("Options", systemImage: "slider.horizontal.3") }
            ChatListView()
                .tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right.fill") }
            MoreView()
                .tabItem { Label("More", systemImage: "ellipsis.circle.fill") }
        }
    }
}

/// Plans, Settings and (master only) Admin, each pushed onto this stack.
struct MoreView: View {
    @EnvironmentObject private var auth: AuthStore

    var body: some View {
        NavigationStack {
            List {
                Section {
                    NavigationLink { PlansView() } label: { Label("Plans", systemImage: "star.fill") }
                    NavigationLink { SettingsView() } label: { Label("Settings", systemImage: "gearshape.fill") }
                    if auth.user?.isMaster == true {
                        NavigationLink { AdminView() } label: { Label("Admin", systemImage: "person.badge.key.fill") }
                    }
                }
                if let user = auth.user {
                    Section {
                        LabeledContent("Signed in as", value: user.email)
                        LabeledContent("Plan", value: user.tier.capitalized)
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
            .navigationTitle("More")
        }
    }
}
