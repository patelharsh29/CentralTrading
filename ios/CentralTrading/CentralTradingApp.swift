import SwiftUI

@main
struct CentralTradingApp: App {
    @StateObject private var auth = AuthStore()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(auth)
                .preferredColorScheme(.dark)
                .tint(Theme.red)
                .task { await auth.bootstrap() }
        }
    }
}

/// Switches between the signed-out flow and the main app.
struct RootView: View {
    @EnvironmentObject private var auth: AuthStore

    var body: some View {
        ZStack {
            Theme.bg.ignoresSafeArea()
            if auth.isLoading {
                VStack(spacing: 16) {
                    LogoMark(size: 72)
                    ProgressView().tint(Theme.red)
                }
            } else if auth.user == nil {
                WelcomeView()
            } else {
                MainTabView()
            }
        }
    }
}
