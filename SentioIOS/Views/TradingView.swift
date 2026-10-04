import SwiftUI

struct TradingView: View {
    private let flags = FeatureFlagService.shared
    @State private var strategyPrompt = ""
    @State private var resultSummary: String?

    var body: some View {
        NavigationView {
            Form {
                Section("Describe your strategy") {
                    TextField("e.g. \"Buy dips on large-cap tech, hold 2 weeks\"", text: $strategyPrompt, axis: .vertical)
                        .lineLimit(3...6)

                    Button("Run / Backtest") {
                        submitStrategy()
                    }
                    .disabled(!flags.stockTradingEnabled || strategyPrompt.isEmpty)
                }

                if let resultSummary {
                    Section("Result") {
                        Text(resultSummary)
                    }
                }

                Section("Crypto trading") {
                    if flags.cryptoTradingEnabled {
                        Text("Crypto strategy controls go here.")
                    } else {
                        Label("Coming soon", systemImage: "lock.fill")
                            .foregroundColor(.secondary)
                    }
                }

                Section("Bank account") {
                    if flags.bankLinkingEnabled {
                        Button("Connect bank account") { /* Plaid Link flow */ }
                    } else {
                        Label("Deposits/withdrawals coming soon", systemImage: "lock.fill")
                            .foregroundColor(.secondary)
                    }
                }
            }
            .navigationTitle("Trading")
        }
    }

    private func submitStrategy() {
        let request = APIService.StrategyRequest(prompt: strategyPrompt)
        APIService.shared.submitTradingStrategy(request) { result in
            resultSummary = result.summary
        }
    }
}

#Preview {
    TradingView()
}
