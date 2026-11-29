import Charts
import SwiftUI

struct TradingView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var strategies: [Strategy] = []
    @State private var account: AccountSummary?
    @State private var orders: [Order] = []
    @State private var prompt = ""
    @State private var busy = false
    @State private var error: String?
    @State private var created: Strategy?

    /// Predict the stocks in the user's strategies, or a few large caps to start.
    private var predictionSymbols: [String] {
        let fromStrategies = Array(NSOrderedSet(array: strategies.flatMap(\.spec.symbols))) as? [String] ?? []
        return fromStrategies.isEmpty ? ["AAPL", "MSFT", "NVDA"] : Array(fromStrategies.prefix(6))
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if auth.flags?.tradingKillSwitch == true {
                        ErrorBanner(message: "Trading is paused platform-wide. No new orders will be placed.")
                    }
                    if let error { ErrorBanner(message: error) }

                    VStack(alignment: .leading, spacing: 10) {
                        Text("Describe a strategy").font(.headline).foregroundStyle(Theme.text)
                        TextField("e.g. Trade big AI chip stocks on multi-week trends, step aside when news turns bad",
                                  text: $prompt, axis: .vertical)
                            .lineLimit(3...6)
                            .fieldStyle()
                        Button(busy ? "Building…" : "Build strategy") { Task { await create() } }
                            .buttonStyle(PrimaryButtonStyle(enabled: !busy && prompt.count >= 3))
                            .disabled(busy || prompt.count < 3)
                    }
                    .card()

                    if let account {
                        HStack {
                            MetricTile(label: "Equity", value: Format.money(account.account.equity))
                            MetricTile(label: "Cash", value: Format.money(account.account.cash))
                        }
                        Text(account.isPaper ? "Paper account · \(account.broker)" : "LIVE account · \(account.broker)")
                            .font(.caption).foregroundStyle(account.isPaper ? Theme.muted : Theme.redBright)
                    }

                    Text("Your strategies").font(.headline).foregroundStyle(Theme.text)
                    if strategies.isEmpty {
                        Text("No strategies yet. Describe one above.").foregroundStyle(Theme.muted)
                    }
                    ForEach(strategies) { s in
                        NavigationLink(value: s) {
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(s.name).font(.headline).foregroundStyle(Theme.text)
                                    Spacer()
                                    Badge(text: s.status.uppercased(),
                                          color: s.status == "active" ? Theme.gain : Theme.muted,
                                          background: s.status == "active" ? Color(hex: 0x0D2A18) : Theme.surface2)
                                }
                                Text("\(s.spec.symbols.joined(separator: ", ")) · \(s.spec.style.replacingOccurrences(of: "_", with: " ")) · \(s.spec.riskLevel)")
                                    .font(.caption).foregroundStyle(Theme.muted)
                            }
                            .card()
                        }
                    }

                    PredictionsCard(symbols: predictionSymbols)

                    if let positions = account?.positions, !positions.isEmpty {
                        Text("Positions").font(.headline).foregroundStyle(Theme.text)
                        ForEach(positions) { p in
                            HStack {
                                Text(p.symbol).bold()
                                Spacer()
                                Text(Format.money(p.marketValue))
                                Text(Format.money(p.unrealizedPl)).foregroundStyle(p.unrealizedPl >= 0 ? Theme.gain : Theme.loss)
                            }
                            .font(.subheadline)
                            .card()
                        }
                    }

                    if !orders.isEmpty {
                        Text("Recent orders").font(.headline).foregroundStyle(Theme.text)
                        ForEach(orders.prefix(15)) { OrderRow(order: $0) }
                    }
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle("Trading")
            .navigationDestination(for: Strategy.self) { StrategyDetailView(strategy: $0) }
            .navigationDestination(item: $created) { StrategyDetailView(strategy: $0) }
            .task { await load() }
            .refreshable { await load() }
        }
    }

    private func load() async {
        strategies = (try? await APIClient.shared.get("/trading/strategies")) ?? strategies
        orders = (try? await APIClient.shared.get("/trading/orders")) ?? orders
        do { account = try await APIClient.shared.get("/trading/account") } catch { self.error = error.localizedDescription }
    }

    private func create() async {
        busy = true
        error = nil
        do {
            let s: Strategy = try await APIClient.shared.send("POST", "/trading/strategies", body: ["prompt": prompt])
            prompt = ""
            strategies.insert(s, at: 0)
            created = s
        } catch {
            self.error = error.localizedDescription
        }
        busy = false
    }
}

struct MetricTile: View {
    let label: String
    let value: String
    var sub: String?
    var color: Color = Theme.text

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(Theme.muted)
            Text(value).font(.title3.bold()).foregroundStyle(color).minimumScaleFactor(0.6).lineLimit(1)
            if let sub { Text(sub).font(.caption2).foregroundStyle(Theme.faint) }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.surface2)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct OrderRow: View {
    let order: Order
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(order.side.uppercased()).bold().foregroundStyle(order.side == "buy" ? Theme.gain : Theme.loss)
                Text(order.symbol).bold().foregroundStyle(Theme.text)
                Spacer()
                Text(Format.money(order.notional)).foregroundStyle(Theme.text)
                Text(order.status).foregroundStyle(Theme.muted)
            }
            if let reason = order.reason {
                Text(reason).font(.caption).foregroundStyle(Theme.faint)
            }
        }
        .font(.subheadline)
        .card()
    }
}

struct StrategyDetailView: View {
    @State var strategy: Strategy
    @Environment(\.dismiss) private var dismiss
    @State private var backtest: Backtest?
    @State private var years = 3
    @State private var busy: String?
    @State private var error: String?
    @State private var rebalance: RebalanceResult?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let error { ErrorBanner(message: error) }
                VStack(alignment: .leading, spacing: 10) {
                    Text(strategy.spec.summary).foregroundStyle(Theme.text)
                    Text("“\(strategy.prompt)”").font(.caption).foregroundStyle(Theme.faint)
                    FlowChips(items: strategy.spec.symbols + [strategy.spec.style.replacingOccurrences(of: "_", with: " "),
                                                               strategy.spec.riskLevel, strategy.spec.horizon,
                                                               "kill switch -\(Int(strategy.spec.maxDrawdownPct))%"]
                              + (strategy.spec.useSentiment ? ["news sentiment"] : [])
                              + (strategy.spec.useMl ? ["ML signal"] : []))
                }
                .card()

                VStack(spacing: 10) {
                    Picker("History", selection: $years) {
                        ForEach([1, 2, 3, 5, 8], id: \.self) { Text("\($0)y").tag($0) }
                    }
                    .pickerStyle(.segmented)
                    Button(busy == "backtest" ? "Running backtest…" : "Run backtest") { Task { await runBacktest() } }
                        .buttonStyle(PrimaryButtonStyle(enabled: busy == nil))
                        .disabled(busy != nil)
                    HStack {
                        Button(busy == "rebalance" ? "Rebalancing…" : "Rebalance now") { Task { await runRebalance() } }
                            .buttonStyle(SecondaryButtonStyle())
                        Button(strategy.status == "active" ? "Pause" : "Activate") { Task { await toggleStatus() } }
                            .buttonStyle(SecondaryButtonStyle())
                    }
                    .disabled(busy != nil)
                }
                .card()

                PredictionsCard(symbols: strategy.spec.symbols, usesPredictions: strategy.spec.useMl)

                if let rebalance {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Rebalance result").font(.headline).foregroundStyle(Theme.text)
                        if rebalance.orders.isEmpty {
                            Text("No trades needed: holdings already match the strategy.").foregroundStyle(Theme.muted)
                        }
                        ForEach(rebalance.orders) { OrderRow(order: $0) }
                    }
                }

                if let bt = backtest { BacktestSection(bt: bt) }
            }
            .padding()
        }
        .background(Theme.bg)
        .navigationTitle(strategy.name)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button(role: .destructive) { Task { await delete() } } label: { Image(systemName: "trash") }
            }
        }
        .task { await loadLatest() }
    }

    private func loadLatest() async {
        guard let runs: [BacktestSummary] = try? await APIClient.shared.get("/trading/strategies/\(strategy.id)/backtests"),
              let latest = runs.first else { return }
        backtest = try? await APIClient.shared.get("/trading/backtests/\(latest.id)")
    }

    private func run(_ label: String, _ action: () async throws -> Void) async {
        busy = label
        error = nil
        do { try await action() } catch { self.error = error.localizedDescription }
        busy = nil
    }

    private func runBacktest() async {
        await run("backtest") {
            backtest = try await APIClient.shared.send("POST", "/trading/strategies/\(strategy.id)/backtest", body: ["years": years])
        }
    }

    private func runRebalance() async {
        await run("rebalance") {
            rebalance = try await APIClient.shared.send("POST", "/trading/strategies/\(strategy.id)/rebalance")
        }
    }

    private func toggleStatus() async {
        await run("status") {
            strategy = try await APIClient.shared.send("POST", "/trading/strategies/\(strategy.id)/status",
                                                       body: ["status": strategy.status == "active" ? "paused" : "active"])
        }
    }

    private func delete() async {
        await run("delete") {
            try await APIClient.shared.perform("DELETE", "/trading/strategies/\(strategy.id)")
            dismiss()
        }
    }
}

struct BacktestSection: View {
    let bt: Backtest

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Backtest \(bt.period.start ?? "") → \(bt.period.end ?? "")").font(.headline).foregroundStyle(Theme.text)
            Chart {
                ForEach(Array(bt.equityCurve.enumerated()), id: \.offset) { i, p in
                    LineMark(x: .value("Day", i), y: .value("Equity", p.equity), series: .value("Series", "Strategy"))
                        .foregroundStyle(Theme.red)
                    LineMark(x: .value("Day", i), y: .value("Equity", p.benchmark), series: .value("Series", "Buy & hold"))
                        .foregroundStyle(Theme.faint)
                }
            }
            .chartXAxis(.hidden)
            .chartYScale(domain: .automatic(includesZero: false))
            .frame(height: 220)
            HStack(spacing: 14) {
                Label("Strategy", systemImage: "circle.fill").foregroundStyle(Theme.red)
                Label("Buy & hold", systemImage: "circle.fill").foregroundStyle(Theme.faint)
            }
            .font(.caption)

            let m = bt.metrics, b = bt.benchmark
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 10) {
                MetricTile(label: "CAGR", value: Format.pct(m.cagr), sub: "Buy & hold \(Format.pct(b.cagr))",
                           color: m.cagr >= 0 ? Theme.gain : Theme.loss)
                MetricTile(label: "Sharpe", value: Format.num(m.sharpe), sub: "Buy & hold \(Format.num(b.sharpe))")
                MetricTile(label: "Max drawdown", value: Format.pct(m.maxDrawdown), sub: "Buy & hold \(Format.pct(b.maxDrawdown))")
                MetricTile(label: "Volatility", value: Format.pct(m.annVol), sub: "Buy & hold \(Format.pct(b.annVol))")
                MetricTile(label: "Chance it beats cash", value: Format.pct(m.psr, digits: 0))
                if let rel = bt.relative {
                    MetricTile(label: "Chance it beats buy & hold", value: Format.pct(rel.psrVsBenchmark, digits: 0),
                               color: rel.psrVsBenchmark >= 0.5 ? Theme.gain : Theme.loss)
                }
                MetricTile(label: "Real skill (\(bt.trials) runs)", value: Format.pct(bt.deflatedSharpe, digits: 0))
                if let invested = m.avgInvested {
                    MetricTile(label: "Average invested", value: Format.pct(invested, digits: 0), sub: "Buy & hold 100%")
                }
                MetricTile(label: "Trades", value: "\(m.numTrades)", sub: "Win rate \(Format.pct(m.winRate, digits: 0))")
                MetricTile(label: "Costs paid", value: Format.money(bt.totalCosts))
            }
            if let gate = bt.predictionGate {
                Text("AI predictions voted on \(Format.pct(gate.shareOpen, digits: 0)) of days. They only vote once past calls show real skill (latest AUC \(gate.auc.map { Format.num($0, digits: 3) } ?? "n/a") over \(gate.calls) calls).")
                    .font(.caption).foregroundStyle(Theme.muted)
            }
            if let trips = bt.killSwitchTrips, trips > 0 {
                Text("The kill switch tripped \(trips) time(s): the strategy went to cash, paused about a month, then resumed. Live, it stays paused until you re-activate it.")
                    .font(.caption).foregroundStyle(Theme.muted)
            }
            Text("Next-day fills with slippage and impact. Hypothetical results, not a guarantee of future returns.")
                .font(.caption2).foregroundStyle(Theme.faint)
        }
        .card()
    }
}

/// Simple wrapping chip layout.
struct FlowChips: View {
    let items: [String]
    var body: some View {
        ViewThatFits {
            HStack { chips }
            VStack(alignment: .leading) {
                ForEach(Array(stride(from: 0, to: items.count, by: 3)), id: \.self) { start in
                    HStack { ForEach(items[start..<min(start + 3, items.count)], id: \.self) { Badge(text: $0.uppercased()) } }
                }
            }
        }
    }
    private var chips: some View { ForEach(items, id: \.self) { Badge(text: $0.uppercased()) } }
}
