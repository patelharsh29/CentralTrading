import SwiftUI

/// The AI auto-trader card at the top of Stocks / Crypto: explains the
/// model honestly and starts one, or shows the running trader live.
struct AutoTraderCard: View {
    let assetClass: String
    let model: ModelStatus?
    let gated: Bool
    let modelError: String?
    let reloadToken: Int

    @EnvironmentObject private var auth: AuthStore
    @State private var trader: AutoTrader?
    @State private var loaded = false
    @State private var busy = false
    @State private var error: String?
    @State private var chatOpen = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("AI Auto-Trader", systemImage: "cpu").font(.headline).foregroundStyle(Theme.text)
                Spacer()
                if let t = trader { StatusBadge(status: t.status) }
            }
            if assetClass == "crypto", let r = model?.regime { RegimeBanner(regime: r) }
            if gated {
                gatedView
            } else if !loaded {
                SkeletonRows(count: 2)
            } else if let t = trader {
                runningView(t)
            } else {
                AutoTraderIntro(assetClass: assetClass, model: model, modelError: modelError)
                AutoTraderStartForm(assetClass: assetClass) { started in trader = started }
            }
            if let error { ErrorBanner(message: error) }
        }
        .card(highlighted: trader?.status == "active")
        .task(id: reloadToken) { await load() }
        .sheet(isPresented: $chatOpen) {
            if let t = trader {
                StrategyChatSheet(title: "Talk to your auto-trader", targetType: "auto", targetId: t.id) { await load() }
            }
        }
    }

    private var gatedView: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(assetClass == "crypto"
                 ? "Ranks the liquid coins every day with machine-learning models plus a Bitcoin trend filter, and holds the best few."
                 : "Ranks every liquid US stock every day with 7 machine-learning models plus proven factors, buys the top N, and sizes each by its forecast volatility.")
                .font(.subheadline).foregroundStyle(Theme.muted)
            Text("The AI auto-trader is part of the Pro and Elite plans.").font(.subheadline.bold()).foregroundStyle(Theme.text)
            NavigationLink { PlansView() } label: {
                Text("Upgrade").font(.system(size: 16, weight: .semibold)).frame(maxWidth: .infinity).padding(.vertical, 14)
                    .background(Theme.red).foregroundStyle(.white).clipShape(RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private func runningView(_ t: AutoTrader) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(Format.money(t.equity ?? t.value)).font(.system(size: 30, weight: .bold)).monospacedDigit().foregroundStyle(Theme.text)
                Spacer()
                Text("\(Format.signedMoney(t.pnl)) (\(Format.pctPoints(t.pnlPct)))")
                    .font(.subheadline.bold()).monospacedDigit().foregroundStyle(pnlColor(t.pnl))
            }
            ForEach((t.holdings ?? []).prefix(6)) { h in
                HStack {
                    Text(h.symbol).font(.subheadline.bold()).foregroundStyle(Theme.text)
                    Text(Format.pctFrac(h.weight)).font(.caption).foregroundStyle(Theme.muted)
                    Spacer()
                    Text(Format.signedMoney(h.pnl)).font(.caption).foregroundStyle(pnlColor(h.pnl))
                }
                .monospacedDigit()
            }
            if (t.holdings ?? []).count > 6 {
                Text("+\((t.holdings ?? []).count - 6) more").font(.caption).foregroundStyle(Theme.faint)
            }
            Text("Last rebalance \(t.lastRebalancedAt.map { Format.dateTime($0) } ?? "never") · every \(t.settings.rebalanceDays ?? 5) \(assetClass == "crypto" ? "days" : "trading days")")
                .font(.caption).foregroundStyle(Theme.faint)
            HStack {
                Button(t.status == "active" ? "Pause" : "Resume") { act(t, t.status == "active" ? "pause" : "resume") }
                    .buttonStyle(SecondaryButtonStyle())
                Button("Stop") { act(t, "stop") }.buttonStyle(SecondaryButtonStyle())
            }
            .disabled(busy)
            HStack {
                Button { chatOpen = true } label: { Label("Talk to it", systemImage: "bubble.left.and.bubble.right") }
                    .buttonStyle(PrimaryButtonStyle())
                NavigationLink(value: AppRoute.autoTrader(t.id)) {
                    Text("Details").font(.system(size: 16, weight: .semibold)).frame(maxWidth: .infinity).padding(.vertical, 14)
                        .background(Theme.surface2).foregroundStyle(Theme.text).clipShape(RoundedRectangle(cornerRadius: 12))
                }
            }
        }
    }

    private func load() async {
        let list: [AutoTrader] = (try? await APIClient.shared.get("/auto")) ?? []
        trader = list.first { $0.assetClass == assetClass && $0.status != "stopped" }
        loaded = true
    }

    private func act(_ t: AutoTrader, _ action: String) {
        runAction($busy, $error) {
            let updated: AutoTrader = try await APIClient.shared.send("POST", "/auto/traders/\(t.id)/\(action)")
            trader = updated.status == "stopped" ? nil : updated
        }
    }
}

struct RegimeBanner: View {
    let regime: Regime
    var body: some View {
        let on = regime.riskOn == true
        VStack(alignment: .leading, spacing: 3) {
            Text(on ? "Risk-on: Bitcoin is trending up" : "Risk-off: Bitcoin is not trending up")
                .font(.subheadline.bold()).foregroundStyle(on ? Theme.gain : Theme.loss)
            Text("BTC 28-day \(Format.pctFrac(regime.btc28D, signed: true)) · vs 50-day avg \(Format.pctFrac(regime.btcVsMa50, signed: true))\(on ? "" : " · holding fewer or no coins")")
                .font(.caption).foregroundStyle(Theme.muted).monospacedDigit()
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(on ? Color(hex: 0x0D2A18) : Theme.redSoft)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

/// Explanation, model chip, honest track-record line, and a "How it works" expander.
private struct AutoTraderIntro: View {
    let assetClass: String
    let model: ModelStatus?
    let modelError: String?
    @State private var expanded = false
    @State private var backtest: AutoBacktest?

    private var unit: String { assetClass == "crypto" ? "coin" : "stock" }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(assetClass == "crypto"
                 ? "Ranks the liquid coins every day with machine-learning models plus proven momentum rules, holds the top few only while Bitcoin is trending up, and sizes each by its forecast volatility."
                 : "Ranks every liquid US stock every day with 7 machine-learning models plus proven factors, buys the top N, and sizes each by its forecast volatility.")
                .font(.subheadline).foregroundStyle(Theme.muted)
            if let m = model {
                if m.modelUsed == "ml_ensemble" {
                    Badge(text: "Using: ML ensemble", color: Theme.gain, background: Color(hex: 0x0D2A18))
                } else if m.modelUsed == "index" {
                    Badge(text: "Holding \(m.indexSymbol ?? "the index") — no model has beaten it yet",
                          color: Theme.muted, background: Theme.surface2)
                    Text((m.indexReason ?? "No model has beaten the market yet, so the auto-trader holds the index.")
                         + " It switches back to picking \(unit)s once a model proves itself out of sample.")
                        .font(.caption).foregroundStyle(Theme.text)
                } else if m.modelUsed != nil {
                    Badge(text: "Using: proven factor rules — ML hasn't shown skill yet", color: Theme.muted, background: Theme.surface2)
                }
                if m.running == true { Text("Updating the model…").font(.caption).foregroundStyle(Theme.faint) }
                if let line = trackLine(m.trackRecord) { Text(line).font(.caption).foregroundStyle(Theme.text) }
            } else if let modelError {
                Text(modelError).font(.caption).foregroundStyle(Theme.redBright)
            }
            DisclosureGroup("How it works", isExpanded: $expanded) {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(model?.models ?? []) { mi in
                        HStack {
                            Text(Labels.model(mi.name)).font(.caption)
                            Spacer()
                            Text("IC \(mi.meanIc.map { Format.num($0, digits: 3) } ?? "—")").font(.caption).monospacedDigit()
                        }
                        .foregroundStyle(Theme.muted)
                    }
                    Text("IC is how well a model's ranking matched what happened next, out of sample (0 = no skill).")
                        .font(.caption2).foregroundStyle(Theme.faint)
                    if let bt = backtest, let curve = bt.curve, curve.count > 1 {
                        LineChartView(series: [
                            .init(name: "Auto-trader", color: Theme.red, points: LineChartView.points(curve, date: \.date, value: \.equity)),
                            .init(name: bt.benchmark ?? (assetClass == "crypto" ? "BTC" : "SPY"), color: Theme.faint,
                                  points: LineChartView.points(curve, date: \.date, value: \.benchmark)),
                        ], height: 170)
                        HStack {
                            MetricTile(label: "Yearly return", value: Format.pctFrac(bt.metrics?.cagr),
                                       sub: "\(bt.benchmark ?? "Benchmark") \(Format.pctFrac(bt.benchmarkMetrics?.cagr))")
                            MetricTile(label: "Worst drop", value: Format.pctFrac(bt.metrics?.maxDrawdown),
                                       sub: "\(bt.benchmark ?? "Benchmark") \(Format.pctFrac(bt.benchmarkMetrics?.maxDrawdown))")
                        }
                        ForEach(bt.notes ?? [], id: \.self) { Text($0).font(.caption2).foregroundStyle(Theme.faint) }
                    } else if expanded && backtest == nil {
                        ProgressView().tint(Theme.muted)
                    }
                }
                .padding(.top, 6)
            }
            .tint(Theme.text)
            .font(.subheadline)
            .foregroundStyle(Theme.text)
            .onChange(of: expanded) { _, open in
                if open && backtest == nil { Task { backtest = try? await APIClient.shared.get("/auto/\(assetClass)/backtest") } }
            }
        }
    }

    /// "Past top picks beat the average stock in 58% of periods; +2.1%/yr edge".
    private func trackLine(_ t: ModelTrackRecord?) -> String? {
        guard let t else { return nil }
        var parts: [String] = []
        if let rate = t.topBeatUniverseRate {
            parts.append("Past top picks beat the average \(unit) in \(Format.pctFrac(rate, digits: 0)) of periods")
        }
        if let edge = t.topMinusUniverseAnnual {
            parts.append("\(Format.pctFrac(edge, signed: true))/yr edge")
        }
        guard !parts.isEmpty else { return nil }
        return parts.joined(separator: "; ") + (t.periods.map { " (\($0) periods, out of sample)" } ?? "")
    }
}

private struct AutoTraderStartForm: View {
    let assetClass: String
    let onStarted: (AutoTrader) -> Void
    @State private var amount = "10000"
    @State private var risk = "moderate"
    @State private var maxHoldings = 15.0
    @State private var exclude = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Divider().overlay(Theme.border)
            Text("Amount ($)").font(.caption).foregroundStyle(Theme.muted)
            TextField("Amount", text: $amount).keyboardType(.decimalPad).fieldStyle().accessibilityLabel("Amount in dollars")
            Text("Risk").font(.caption).foregroundStyle(Theme.muted)
            Picker("Risk", selection: $risk) {
                Text("Conservative").tag("conservative")
                Text("Moderate").tag("moderate")
                Text("Aggressive").tag("aggressive")
            }
            .pickerStyle(.segmented)
            HStack {
                Text("Max holdings").font(.caption).foregroundStyle(Theme.muted)
                Spacer()
                Text("\(Int(maxHoldings))").font(.caption.bold()).foregroundStyle(Theme.text)
            }
            Slider(value: $maxHoldings, in: 5...30, step: 1).accessibilityLabel("Max holdings")
            TextField("Exclude symbols (comma separated)", text: $exclude)
                .textInputAutocapitalization(.characters).autocorrectionDisabled().fieldStyle()
            if let error { ErrorBanner(message: error) }
            Button(busy ? "Starting…" : "Start auto-trader") { start() }
                .buttonStyle(PrimaryButtonStyle(enabled: !busy && (Double(amount) ?? 0) > 0))
                .disabled(busy || (Double(amount) ?? 0) <= 0)
            Text("Paper trading unless you connected a live account. Past results don't guarantee future returns.")
                .font(.caption2).foregroundStyle(Theme.faint)
        }
    }

    private func start() {
        guard let value = Double(amount), value > 0 else { return }
        let excluded = exclude.split(whereSeparator: { $0 == "," || $0 == " " }).map { String($0).uppercased() }
        let settings = AutoSettings(allocation: value, riskLevel: risk, maxPositions: Int(maxHoldings), maxPositionPct: nil,
                                    exclude: excluded, rebalanceDays: nil)
        runAction($busy, $error) {
            let t: AutoTrader = try await APIClient.shared.send("POST", "/auto/\(assetClass)/start", body: ["settings": settings.body])
            onStarted(t)
        }
    }
}

// MARK: - Detail

struct AutoTraderDetailView: View {
    let traderId: String
    @State private var trader: AutoTrader?
    @State private var draft: AutoSettings?
    @State private var excludeText = ""
    @State private var busy = false
    @State private var error: String?
    @State private var message: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let error { ErrorBanner(message: error) }
                if let message { Text(message).font(.subheadline).foregroundStyle(Theme.gain).card() }
                if let t = trader {
                    header(t)
                    holdings(t)
                    settingsEditor
                    actions(t)
                    StrategyChatView(targetType: "auto", targetId: t.id) { await load() }
                    if let orders = t.orders, !orders.isEmpty {
                        SectionTitle("Orders")
                        ForEach(orders.prefix(30)) { OrderRow(order: $0, showStrategy: false) }
                    }
                } else {
                    SkeletonRows(count: 4, height: 60)
                }
            }
            .padding()
        }
        .background(Theme.bg)
        .navigationTitle(trader.map { $0.assetClass == "crypto" ? "Crypto auto-trader" : "Stock auto-trader" } ?? "Auto-trader")
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
        .refreshable { await load() }
    }

    private func header(_ t: AutoTrader) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack { StatusBadge(status: t.status); Spacer() }
            Text(Format.money(t.equity ?? t.value)).font(.system(size: 34, weight: .bold)).monospacedDigit().foregroundStyle(Theme.text)
            Text("\(Format.signedMoney(t.pnl)) (\(Format.pctPoints(t.pnlPct))) since start")
                .font(.subheadline.bold()).monospacedDigit().foregroundStyle(pnlColor(t.pnl))
            HStack(spacing: 16) {
                Text("Invested \(Format.money(t.value))")
                Text("Cash \(Format.money(t.cash))")
                Text("Started \(Format.money(t.startedValue))")
            }
            .font(.caption).foregroundStyle(Theme.muted).monospacedDigit()
        }
        .card()
    }

    private func holdings(_ t: AutoTrader) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionTitle("Holdings", trailing: "\((t.holdings ?? []).count)")
            if (t.holdings ?? []).isEmpty { EmptyState(icon: "tray", text: "No holdings right now.") }
            ForEach(t.holdings ?? []) { h in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(h.symbol).font(.headline).foregroundStyle(Theme.text)
                        if let r = h.rank { Text("AI #\(r)").font(.caption2.bold()).foregroundStyle(Theme.redBright) }
                        Spacer()
                        Text(Format.pctFrac(h.weight)).font(.subheadline).foregroundStyle(Theme.muted)
                    }
                    HStack {
                        Text("\(Format.qty(h.qty)) @ \(Format.price(h.price))").font(.caption).foregroundStyle(Theme.muted)
                        Spacer()
                        Text(Format.money(h.value)).font(.caption).foregroundStyle(Theme.text)
                        Text(Format.signedMoney(h.pnl)).font(.caption).foregroundStyle(pnlColor(h.pnl))
                    }
                    .monospacedDigit()
                    if let d = h.drivers, !d.isEmpty { DriverChips(drivers: d) }
                }
                .card()
            }
        }
    }

    @ViewBuilder private var settingsEditor: some View {
        if let binding = Binding($draft) {
            VStack(alignment: .leading, spacing: 10) {
                SectionTitle("Settings")
                HStack {
                    Text("Amount ($)").font(.caption).foregroundStyle(Theme.muted)
                    Spacer()
                    TextField("Amount", value: binding.allocation, format: .number)
                        .keyboardType(.decimalPad).multilineTextAlignment(.trailing).frame(width: 120).fieldStyle()
                }
                Picker("Risk", selection: Binding(get: { binding.wrappedValue.riskLevel ?? "moderate" },
                                                  set: { binding.wrappedValue.riskLevel = $0 })) {
                    Text("Conservative").tag("conservative")
                    Text("Moderate").tag("moderate")
                    Text("Aggressive").tag("aggressive")
                }
                .pickerStyle(.segmented)
                Stepper("Max holdings: \(binding.wrappedValue.maxPositions ?? 15)",
                        value: Binding(get: { binding.wrappedValue.maxPositions ?? 15 }, set: { binding.wrappedValue.maxPositions = $0 }),
                        in: 5...30)
                    .font(.subheadline).foregroundStyle(Theme.text)
                Stepper("Rebalance every \(binding.wrappedValue.rebalanceDays ?? 5) days",
                        value: Binding(get: { binding.wrappedValue.rebalanceDays ?? 5 }, set: { binding.wrappedValue.rebalanceDays = $0 }),
                        in: 1...30)
                    .font(.subheadline).foregroundStyle(Theme.text)
                TextField("Exclude symbols (comma separated)", text: $excludeText)
                    .textInputAutocapitalization(.characters).autocorrectionDisabled().fieldStyle()
                Button(busy ? "Saving…" : "Save settings") { save() }
                    .buttonStyle(PrimaryButtonStyle(enabled: !busy))
                    .disabled(busy)
            }
            .card()
        }
    }

    private func actions(_ t: AutoTrader) -> some View {
        VStack(spacing: 10) {
            HStack {
                Button(t.status == "active" ? "Pause" : "Resume") { act(t.status == "active" ? "pause" : "resume") }
                    .buttonStyle(SecondaryButtonStyle())
                Button("Rebalance now") { act("rebalance") }.buttonStyle(SecondaryButtonStyle())
            }
            Button("Stop and sell its holdings") { act("stop") }
                .buttonStyle(SecondaryButtonStyle())
                .foregroundStyle(Theme.redBright)
        }
        .disabled(busy || t.status == "stopped")
    }

    private func load() async {
        do {
            let t: AutoTrader = try await APIClient.shared.get("/auto/traders/\(traderId)")
            trader = t
            if draft == nil {
                draft = t.settings
                excludeText = (t.settings.exclude ?? []).joined(separator: ", ")
            }
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func save() {
        guard var s = draft else { return }
        s.exclude = excludeText.split(whereSeparator: { $0 == "," || $0 == " " }).map { String($0).uppercased() }
        runAction($busy, $error) {
            let _: AutoTrader = try await APIClient.shared.send("PATCH", "/auto/traders/\(traderId)", body: ["settings": s.body])
            message = "Settings saved. They apply from the next rebalance."
            draft = nil
            await load()
        }
    }

    private func act(_ action: String) {
        runAction($busy, $error) {
            let t: AutoTrader = try await APIClient.shared.send("POST", "/auto/traders/\(traderId)/\(action)")
            message = t.message
            await load()
        }
    }
}
