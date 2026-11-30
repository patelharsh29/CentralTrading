import SwiftUI

/// Practice strategies: the user's own plan in plain words, compiled to
/// exact rules, read back for confirmation, then created and run exactly.
struct PracticeSection: View {
    let assetClass: String
    @Binding var prefill: String?
    let reloadToken: Int

    @State private var text = ""
    @State private var compiled: PracticeCompile?
    @State private var rawProgram: [String: Any]?
    @State private var busy = false
    @State private var error: String?
    @State private var strategies: [PracticeStrategy]?
    @FocusState private var focused: Bool

    private var examples: [String] {
        assetClass == "crypto"
            ? ["Buy $500 of BTC/USD and sell when it peaks", "Put $1,000 in ETH/USD, sell if it drops 15%",
               "Buy $300 of SOL/USD when RSI is below 30, take profit at 25%"]
            : ["Put $5,000 in Apple and sell when it peaks", "Buy $2,000 of NVDA, sell if it drops 8%",
               "Buy 10 shares of MSFT when it falls to $380, take profit at 20%"]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Practice strategies")
            Text("Tell the AI exactly what to do").font(.subheadline.bold()).foregroundStyle(Theme.text)
            TextField("e.g. \(examples[0])", text: $text, axis: .vertical)
                .lineLimit(3...6)
                .fieldStyle()
                .focused($focused)
                .accessibilityLabel("Describe your plan")
            ScrollView(.horizontal, showsIndicators: false) {
                HStack {
                    ForEach(examples, id: \.self) { ex in
                        Button(ex) { text = ex; compiled = nil }
                            .font(.caption)
                            .padding(.horizontal, 10).padding(.vertical, 6)
                            .background(Theme.surface2).foregroundStyle(Theme.text)
                            .clipShape(Capsule())
                    }
                }
            }
            if let error { ErrorBanner(message: error) }
            if let c = compiled {
                ReadbackCard(compile: c)
                HStack {
                    Button(busy ? "Creating…" : "Looks right — create") { create() }
                        .buttonStyle(PrimaryButtonStyle(enabled: !busy && rawProgram != nil))
                        .disabled(busy || rawProgram == nil)
                    Button("Edit") { compiled = nil; focused = true }.buttonStyle(SecondaryButtonStyle())
                }
            } else {
                Button(busy ? "Reading your plan…" : "Preview") { preview() }
                    .buttonStyle(PrimaryButtonStyle(enabled: !busy && text.count >= 3))
                    .disabled(busy || text.count < 3)
            }
            if let list = strategies {
                if list.isEmpty {
                    EmptyState(icon: "list.bullet.clipboard", text: "No practice strategies yet.")
                }
                ForEach(list) { s in
                    NavigationLink(value: AppRoute.practice(s.id)) { PracticeRow(strategy: s) }.buttonStyle(.plain)
                }
            } else {
                SkeletonRows(count: 2)
            }
        }
        .task(id: reloadToken) { await load() }
        .onChange(of: prefill) { _, value in
            if let value { text = value; compiled = nil; prefill = nil; focused = true }
        }
    }

    private func load() async {
        strategies = (try? await APIClient.shared.get("/practice?asset_class=\(assetClass)")) ?? strategies ?? []
    }

    private func preview() {
        runAction($busy, $error) {
            let (c, raw): (PracticeCompile, [String: Any]) = try await APIClient.shared.sendWithRaw(
                "POST", "/practice/compile", body: ["instructions": text, "asset_class": assetClass])
            compiled = c
            rawProgram = raw["program"] as? [String: Any]
        }
    }

    private func create() {
        guard let program = rawProgram else { return }
        runAction($busy, $error) {
            let s: PracticeStrategy = try await APIClient.shared.send(
                "POST", "/practice", body: ["instructions": text, "asset_class": assetClass, "program": program])
            strategies = [s] + (strategies ?? [])
            text = ""
            compiled = nil
            rawProgram = nil
        }
    }
}

/// "Here's exactly what I'll do:" numbered readback, assumptions muted, unsupported in red.
struct ReadbackCard: View {
    let readback: [String]
    let assumptions: [String]
    let unsupported: [String]
    var title = "Here's exactly what I'll do:"

    init(compile: PracticeCompile) {
        readback = compile.readback ?? compile.program?.readback ?? []
        assumptions = compile.assumptions ?? compile.program?.assumptions ?? []
        unsupported = compile.unsupported ?? compile.program?.unsupported ?? []
    }

    init(program: ProgramSummary?, title: String) {
        readback = program?.readback ?? []
        assumptions = program?.assumptions ?? []
        unsupported = program?.unsupported ?? []
        self.title = title
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.subheadline.bold()).foregroundStyle(Theme.text)
            ForEach(Array(readback.enumerated()), id: \.offset) { i, line in
                HStack(alignment: .top, spacing: 8) {
                    Text("\(i + 1).").font(.subheadline.bold()).foregroundStyle(Theme.redBright)
                    Text(line).font(.subheadline).foregroundStyle(Theme.text)
                }
            }
            if !assumptions.isEmpty {
                Text("Assumptions").font(.caption.bold()).foregroundStyle(Theme.muted).padding(.top, 4)
                ForEach(assumptions, id: \.self) { Text("• \($0)").font(.caption).foregroundStyle(Theme.muted) }
            }
            if !unsupported.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Can't do exactly").font(.caption.bold())
                    ForEach(unsupported, id: \.self) { Text("• \($0)").font(.caption) }
                }
                .foregroundStyle(Theme.redBright)
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Theme.redSoft)
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        .card()
    }
}

private struct PracticeRow: View {
    let strategy: PracticeStrategy
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(strategy.name).font(.headline).foregroundStyle(Theme.text).lineLimit(1)
                Spacer()
                StatusBadge(status: strategy.status)
            }
            let symbols = strategy.program?.legs?.map(\.symbol) ?? Array((strategy.state ?? [:]).keys).sorted()
            ForEach(symbols, id: \.self) { sym in
                Text(PracticeText.legLine(symbol: sym, state: strategy.state?[sym]))
                    .font(.caption).foregroundStyle(Theme.muted)
            }
        }
        .card()
    }
}

enum PracticeText {
    /// "Waiting for AAPL" / "Holding 12.5 sh since Nov 3 · +4.2%" / "Sold Nov 20 at peak · +11.8%".
    static func legLine(symbol: String, state: LegState?, livePrice: Double? = nil) -> String {
        guard let st = state, let status = st.status else { return "\(symbol): waiting for the plan to start" }
        switch status {
        case "holding":
            var s = "\(symbol): holding \(Format.qty(st.qty))\(symbol.contains("/") ? "" : " sh")"
            if let d = st.entryDate { s += " since \(Format.shortDate(d))" }
            if let entry = st.entryPrice, entry > 0, let p = livePrice ?? st.lastPrice {
                s += " · \(Format.pctPoints((p / entry - 1) * 100, digits: 1))"
            }
            return s
        case "sold":
            var s = "\(symbol): sold"
            if let d = st.exitDate { s += " \(Format.shortDate(d))" }
            if let price = st.exitPrice { s += " at \(Format.price(price))" }
            if let r = st.exitReason { s += " (\(r))" }
            if let entry = st.entryPrice, entry > 0, let exit = st.exitPrice {
                s += " · \(Format.pctPoints((exit / entry - 1) * 100, digits: 1))"
            } else if let pnl = st.realizedPnl, pnl != 0 {
                s += " · \(Format.signedMoney(pnl))"
            }
            return s
        default:
            return "\(symbol): waiting for its buy rule" + (st.lastError.map { " · \($0)" } ?? "")
        }
    }
}

// MARK: - Detail

struct PracticeDetailView: View {
    let strategyId: String
    @Environment(\.dismiss) private var dismiss
    @State private var strategy: PracticeStrategy?
    @State private var years = 3
    @State private var backtest: PracticeBacktest?
    @State private var busy = false
    @State private var error: String?
    @State private var message: String?
    @State private var confirmDelete = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let error { ErrorBanner(message: error) }
                if let message { Text(message).font(.subheadline).foregroundStyle(Theme.gain).card() }
                if let s = strategy {
                    header(s)
                    ReadbackCard(program: s.program, title: "Exactly what it does")
                    positions(s)
                    backtestSection
                    StrategyChatView(targetType: "practice", targetId: s.id) { await load() }
                    if let orders = s.orders, !orders.isEmpty {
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
        .navigationTitle(strategy?.name ?? "Practice strategy")
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
        .refreshable { await load() }
        .alert("Delete this strategy?", isPresented: $confirmDelete) {
            Button("Delete", role: .destructive) { delete() }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Anything it bought stays in your account.")
        }
    }

    private func header(_ s: PracticeStrategy) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                StatusBadge(status: s.status)
                Spacer()
                if let last = s.lastRunAt { Text("Checked \(Format.dateTime(last))").font(.caption2).foregroundStyle(Theme.faint) }
            }
            if let ins = s.instructions { Text("“\(ins)”").font(.subheadline).foregroundStyle(Theme.muted) }
            if let t = s.totals {
                HStack {
                    MetricTile(label: "Value", value: Format.money(t.value))
                    MetricTile(label: "P&L", value: Format.signedMoney((t.unrealizedPnl ?? 0) + (t.realizedPnl ?? 0)),
                               color: pnlColor((t.unrealizedPnl ?? 0) + (t.realizedPnl ?? 0)))
                }
            }
            HStack {
                if s.status == "active" {
                    Button("Pause") { act("pause") }.buttonStyle(SecondaryButtonStyle())
                } else {
                    Button(s.status == "finished" ? "Run again" : "Start") { act("start") }.buttonStyle(PrimaryButtonStyle(enabled: !busy))
                }
                Button("Delete") { confirmDelete = true }.buttonStyle(SecondaryButtonStyle()).foregroundStyle(Theme.redBright)
            }
            .disabled(busy)
        }
        .card()
    }

    @ViewBuilder private func positions(_ s: PracticeStrategy) -> some View {
        let legs = s.legs ?? []
        if !legs.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                SectionTitle("Live positions")
                ForEach(legs) { leg in
                    HStack(alignment: .top) {
                        Text(PracticeText.legLine(symbol: leg.symbol, state: s.state?[leg.symbol], livePrice: leg.price))
                            .font(.subheadline).foregroundStyle(Theme.text)
                        Spacer()
                        if let v = leg.value {
                            VStack(alignment: .trailing) {
                                Text(Format.money(v)).font(.subheadline)
                                Text(Format.signedMoney(leg.unrealizedPnl)).font(.caption).foregroundStyle(pnlColor(leg.unrealizedPnl))
                            }
                            .monospacedDigit()
                        }
                    }
                    if let e = leg.lastError { Text(e).font(.caption).foregroundStyle(Theme.redBright) }
                }
            }
            .card()
        }
    }

    private var backtestSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("How it would have done")
            Picker("Years", selection: $years) { ForEach(1...5, id: \.self) { Text("\($0)y").tag($0) } }
                .pickerStyle(.segmented)
            Button(busy ? "Running…" : "Run backtest") { runBacktest() }
                .buttonStyle(SecondaryButtonStyle())
                .disabled(busy)
            if let bt = backtest, let curve = bt.curve, curve.count > 1 {
                LineChartView(series: [
                    .init(name: "Your plan", color: Theme.red, points: LineChartView.points(curve, date: \.date, value: { $0.equity })),
                    .init(name: "Buy & hold", color: Theme.faint, points: LineChartView.points(curve, date: \.date, value: \.buyHold)),
                ], height: 190)
                let sm = bt.summary
                HStack {
                    MetricTile(label: "Return", value: Format.pctPoints(sm?.returnPct, digits: 1), color: pnlColor(sm?.returnPct))
                    MetricTile(label: "vs buy & hold",
                               value: Format.pctPoints(sm.flatMap { s in s.returnPct.flatMap { r in s.buyHoldReturnPct.map { r - $0 } } }, digits: 1),
                               sub: "B&H \(Format.pctPoints(sm?.buyHoldReturnPct, digits: 1))")
                    MetricTile(label: "Worst drop", value: Format.pctFrac(sm?.maxDrawdown.map { -$0 }))
                }
                DisclosureGroup("Details") {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(bt.notes ?? [], id: \.self) { Text("• \($0)").font(.caption2).foregroundStyle(Theme.faint) }
                    }
                }
                .font(.caption).tint(Theme.muted).foregroundStyle(Theme.muted)
            }
        }
        .card()
    }

    private func load() async {
        do {
            let s: PracticeStrategy = try await APIClient.shared.get("/practice/\(strategyId)")
            strategy = s
            if backtest == nil { backtest = s.backtest }
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func act(_ action: String) {
        runAction($busy, $error) {
            let s: PracticeStrategy = try await APIClient.shared.send("POST", "/practice/\(strategyId)/\(action)")
            message = s.message
            await load()
        }
    }

    private func runBacktest() {
        runAction($busy, $error) {
            backtest = try await APIClient.shared.send("POST", "/practice/\(strategyId)/backtest", body: ["years": years])
        }
    }

    private func delete() {
        runAction($busy, $error) {
            try await APIClient.shared.perform("DELETE", "/practice/\(strategyId)")
            dismiss()
        }
    }
}
