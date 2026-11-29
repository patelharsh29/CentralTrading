import SwiftUI

struct MainTabView: View {
    @EnvironmentObject private var auth: AuthStore

    var body: some View {
        TabView {
            ChatListView()
                .tabItem { Label("Chat", systemImage: "bubble.left.and.bubble.right.fill") }
            TradingView()
                .tabItem { Label("Trading", systemImage: "chart.line.uptrend.xyaxis") }
            PlansView()
                .tabItem { Label("Plans", systemImage: "star.fill") }
            SettingsView()
                .tabItem { Label("Settings", systemImage: "gearshape.fill") }
            if auth.user?.isMaster == true {
                AdminView()
                    .tabItem { Label("Admin", systemImage: "person.badge.key.fill") }
            }
        }
    }
}
