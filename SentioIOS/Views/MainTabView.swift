import SwiftUI

struct MainTabView: View {
    var body: some View {
        TabView {
            ChatView()
                .tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right") }

            TradingView()
                .tabItem { Label("Trading", systemImage: "chart.line.uptrend.xyaxis") }

            SubscriptionView()
                .tabItem { Label("Plans", systemImage: "star") }
        }
    }
}
