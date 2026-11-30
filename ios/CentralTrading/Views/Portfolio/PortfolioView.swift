import Charts
import SwiftUI

/// Screens a list can push onto its NavigationStack.
enum AppRoute: Hashable {
    case autoTrader(String)
    case practice(String)
}

/// Live portfolio state. The stream (`/portfolio/stream`, SSE over
/// `URLSession.bytes`) runs only while the Portfolio screen is visible: the
/// view's `.task` owns it, so leaving the screen cancels the request.
@MainActor
final class PortfolioModel: ObservableObject {
    @Published var summary: PortfolioSummary?
    @Published var live: [(Date, Double)] = []
    @Published var history: [String: [(Date, Double)]] = [:]
    @Published var activity: [TradeOrder] = []
    @Published var traders: [String: AutoTrader] = [:]
    @Published var practice: [String: PracticeStrategy] = [:]
    @Published var connected = false
    @Published var flash: Color?
    @Published var error: String?

    private let api = APIClient.shared
    private static let maxLivePoints = 1200  // ~1 hour of 3-second ticks

    func load() async {
        do {
            let s: PortfolioSummary = try await api.get("/portfolio/summary")
            apply(s)
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
        if let a: ActivityResponse = try? await api.get("/portfolio/activity?limit=50") { activity = a.orders }
        await loadRunning()
    }

    func loadRunning() async {
        if let list: [AutoTrader] = try? await api.get("/auto") {
            traders = Dictionary(list.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        }
        if let list: [PracticeStrategy] = try? await api.get("/practice") {
            practice = Dictionary(list.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        }
    }

    func loadHistory(_ range: String) async {
        guard let h: PortfolioHistory = try? await api.get("/portfolio/history?range=\(range)") else { return }
        history[range] = LineChartView.points(h.points, date: \.t, value: { $0.equity })
    }

    /// Reads the stream until cancelled, reconnecting with exponential backoff (1 s .. 30 s).
    func stream() async {
        var delay: UInt64 = 1
        while !Task.isCancelled {
            do {
                try await api.events("/portfolio/stream") { [weak self] data in self?.handle(data) }
                delay = 1  // the server closed a healthy stream; reconnect promptly
            } catch is CancellationError {
                break
            } catch {
                if Task.isCancelled { break }
                connected = false
            }
            connected = false
            try? await Task.sleep(nanoseconds: delay * 1_000_000_000)
            delay = min(delay * 2, 30)
        }
        connected = false
    }

    private func handle(_ data: Data) {
        guard let event = try? api.decode(PortfolioEvent.self, from: data) else { return }
        switch event.type {
        case "tick":
            if let s = try? api.decode(PortfolioSummary.self, from: data) {
                if let old = summary?.equity, s.equity != old { pulse(s.equity > old ? Theme.gain : Theme.loss) }
                apply(s)
                live.append((Dates.parse(event.ts) ?? Date(), s.equity))
                if live.count > Self.maxLivePoints { live.removeFirst(live.count - Self.maxLivePoints) }
            }
            connected = true
            error = nil
        case "activity":
            if let o = event.order, !activity.contains(where: { $0.id == o.id }) {
                withAnimation(.spring(duration: 0.35)) { activity.insert(o, at: 0) }
                Task { await loadRunning() }
            }
        case "error":
            error = event.message
        default:
            break
        }
    }

    private func apply(_ s: PortfolioSummary) {
        summary = s
        if live.isEmpty { live.append((Date(), s.equity)) }
    }

    private func pulse(_ color: Color) {
        flash = color
        Task {
            try? await Task.sleep(nanoseconds: 600_000_000)
            withAnimation(.easeOut(duration: 0.4)) { flash = nil }
        }
    }
}

struct PortfolioView: View {
    @StateObject private var model = PortfolioModel()
    @State private var range = "LIVE"
    @State private var quote: QuoteTarget?
    @State private var confirmCashOut = false
    @State private var cashingOut = false
    @State private var cashOutResult: CashOutResult?
    @State private var transfer: BankTransferSheet.Direction?
    @State private var actionError: String?

    private let ranges = ["LIVE", "1D", "1W", "1M", "3M", "1Y", "ALL"]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let e = model.error ?? actionError { ErrorBanner(message: e) }
                    hero
                    chart
                    actions
                    running
                    holdings
                    activity
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle("Portfolio")
            .navigationDestination(for: AppRoute.self) { route in
                switch route {
                case .autoTrader(let id): AutoTraderDetailView(traderId: id)
                case .practice(let id): PracticeDetailView(strategyId: id)
                }
            }
            .task { await model.load() }
            .task { await model.stream() }
            .refreshable { await model.load() }
            .onChange(of: range) { _, r in if r != "LIVE" { Task { await model.loadHistory(r) } } }
            .sheet(item: $quote) { QuoteSheet(target: $0) }
            .sheet(item: $transfer) { BankTransferSheet(direction: $0, prefill: model.summary?.cash) }
            .alert("Cash out everything?", isPresented: $confirmCashOut) {
                Button("Cash out", role: .destructive) { Task { await cashOut() } }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("This stops every auto-trader and strategy and sells everything at market. You'll have about \(Format.money(model.summary?.equity)) in cash.")
            }
            .alert("Cashed out", isPresented: Binding(get: { cashOutResult != nil }, set: { if !$0 { cashOutResult = nil } })) {
                Button("Withdraw to bank") { transfer = .withdraw }
                Button("Done", role: .cancel) {}
            } message: {
                Text(cashOutResult?.message ?? "Every position was sold.")
            }
        }
    }

    // MARK: Sections

    private var hero: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                LiveDot(on: model.connected)
                Text(model.connected ? "LIVE" : "Connecting…").font(.caption.bold()).foregroundStyle(model.connected ? Theme.redBright : Theme.faint)
                Spacer()
                if let s = model.summary {
                    Badge(text: (s.isPaper ?? true) ? "PAPER" : "LIVE ACCOUNT",
                          color: (s.isPaper ?? true) ? Theme.muted : Theme.redBright,
                          background: (s.isPaper ?? true) ? Theme.surface2 : Theme.redSoft)
                }
            }
            if let s = model.summary {
                Text(Format.money(s.equity))
                    .font(.system(size: 40, weight: .bold))
                    .monospacedDigit()
                    .foregroundStyle(model.flash ?? Theme.text)
                    .contentTransition(.numericText())
                    .animation(.easeOut(duration: 0.3), value: s.equity)
                HStack(spacing: 6) {
                    Text(Format.signedMoney(s.dayChange))
                    Text("(\(Format.pctPoints(s.dayChangePct)))")
                    Text("today").foregroundStyle(Theme.faint)
                }
                .font(.subheadline.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(pnlColor(s.dayChange))
                HStack(spacing: 16) {
                    Text("Cash \(Format.money(s.cash))")
                    Text("Invested \(Format.money(s.invested))")
                }
                .font(.caption).foregroundStyle(Theme.muted).monospacedDigit()
            } else {
                SkeletonRows(count: 1, height: 60)
            }
        }
        .card()
    }

    private var chartPoints: [(Date, Double)] { range == "LIVE" ? model.live : (model.history[range] ?? []) }

    private var chart: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("Range", selection: $range) {
                ForEach(ranges, id: \.self) { Text($0).tag($0) }
            }
            .pickerStyle(.segmented)
            if chartPoints.count < 2 {
                EmptyState(icon: "chart.xyaxis.line",
                           text: range == "LIVE" ? "The live line fills in as prices tick (every few seconds)." : "No history for this range yet.")
                    .frame(height: 180)
            } else {
                let up = (chartPoints.last?.1 ?? 0) >= (chartPoints.first?.1 ?? 0)
                LineChartView(series: [.init(name: "Equity", color: up ? Theme.gain : Theme.loss, points: chartPoints)], height: 200)
            }
        }
        .card()
    }

    private var actions: some View {
        VStack(spacing: 10) {
            Button {
                confirmCashOut = true
            } label: {
                Label(cashingOut ? "Cashing out…" : "Cash out", systemImage: "banknote")
            }
            .buttonStyle(PrimaryButtonStyle(enabled: !cashingOut && model.summary != nil))
            .disabled(cashingOut || model.summary == nil)
            HStack {
                Button("Deposit") { transfer = .deposit }.buttonStyle(SecondaryButtonStyle())
                Button("Withdraw") { transfer = .withdraw }.buttonStyle(SecondaryButtonStyle())
            }
        }
    }

    @ViewBuilder private var running: some View {
        let items = model.summary?.running ?? []
        if !items.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                SectionTitle("Running now", trailing: "\(items.count)")
                ForEach(items) { item in
                    RunningCard(item: item, trader: model.traders[item.id], practice: model.practice[item.id]) {
                        await model.load()
                    }
                }
            }
        }
    }

    private var holdings: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Holdings")
            if let positions = model.summary?.positions {
                if positions.isEmpty {
                    EmptyState(icon: "tray", text: "No holdings yet. Start an AI auto-trader or a practice strategy on the Stocks or Crypto tab.")
                }
                ForEach(positions) { p in
                    Button { quote = QuoteTarget(symbol: p.symbol, assetClass: p.assetClass == "crypto" ? "crypto" : "stocks") } label: {
                        HoldingRow(p: p)
                    }
                    .buttonStyle(.plain)
                }
            } else {
                SkeletonRows()
            }
        }
    }

    private var activity: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Activity")
            if model.activity.isEmpty {
                EmptyState(icon: "list.bullet.rectangle", text: "Orders appear here as they happen.")
            }
            ForEach(model.activity.prefix(30)) { o in
                OrderRow(order: o).transition(.move(edge: .top).combined(with: .opacity))
            }
        }
    }

    private func cashOut() async {
        cashingOut = true
        actionError = nil
        do {
            let r: CashOutResult = try await APIClient.shared.send("POST", "/portfolio/cash-out", body: ["confirm": true])
            if r.blocked == true {
                actionError = r.message ?? "Cash out was blocked."
            } else {
                cashOutResult = r
            }
            await model.load()
        } catch {
            actionError = error.localizedDescription
        }
        cashingOut = false
    }
}

struct LiveDot: View {
    let on: Bool
    @State private var pulse = false
    var body: some View {
        Circle()
            .fill(on ? Theme.red : Theme.faint)
            .frame(width: 8, height: 8)
            .overlay(Circle().stroke(Theme.red.opacity(on ? 0.6 : 0), lineWidth: 2).scaleEffect(pulse ? 2.2 : 1).opacity(pulse ? 0 : 1))
            .onAppear { withAnimation(.easeOut(duration: 1.2).repeatForever(autoreverses: false)) { pulse = true } }
            .accessibilityHidden(true)
    }
}

private struct HoldingRow: View {
    let p: PortfolioPosition
    var body: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 3) {
                Text(p.symbol).font(.headline).foregroundStyle(Theme.text)
                Text("\(Format.qty(p.qty)) @ \(Format.price(p.price))").font(.caption).foregroundStyle(Theme.muted)
                if let m = p.managedBy {
                    Badge(text: m.name ?? m.type, color: Theme.muted, background: Theme.surface2)
                }
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 3) {
                Text(Format.money(p.marketValue)).font(.subheadline.bold()).foregroundStyle(Theme.text)
                Text("\(Format.signedMoney(p.unrealizedPl)) · \(Format.pctPoints(p.unrealizedPlPct))")
                    .font(.caption).foregroundStyle(pnlColor(p.unrealizedPl))
            }
            .monospacedDigit()
        }
        .card()
    }
}

/// "Running now" card: an auto-trader or practice strategy with Pause/Resume and Open.
private struct RunningCard: View {
    let item: RunningItem
    let trader: AutoTrader?
    let practice: PracticeStrategy?
    let reload: () async -> Void
    @State private var busy = false
    @State private var error: String?

    private var status: String { trader?.status ?? practice?.status ?? "active" }
    private var route: AppRoute? {
        switch item.type {
        case "auto": .autoTrader(item.id)
        case "practice": .practice(item.id)
        default: nil
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(item.name ?? "Strategy").font(.headline).foregroundStyle(Theme.text)
                    Text(kindLabel).font(.caption).foregroundStyle(Theme.muted)
                }
                Spacer()
                StatusBadge(status: status)
            }
            if let t = trader {
                HStack {
                    Text(Format.money(t.equity ?? t.value)).font(.title3.bold()).foregroundStyle(Theme.text)
                    Spacer()
                    Text("\(Format.signedMoney(t.pnl)) (\(Format.pctPoints(t.pnlPct)))").foregroundStyle(pnlColor(t.pnl))
                }
                .monospacedDigit()
            }
            if let error { Text(error).font(.caption).foregroundStyle(Theme.redBright) }
            HStack {
                if item.type != "strategy" {
                    Button(status == "active" ? "Pause" : "Resume") { toggle() }
                        .buttonStyle(SecondaryButtonStyle())
                        .disabled(busy)
                }
                if let route {
                    NavigationLink(value: route) {
                        Text("Open").font(.system(size: 16, weight: .semibold)).frame(maxWidth: .infinity).padding(.vertical, 14)
                            .background(Theme.surface2).foregroundStyle(Theme.text).clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                }
            }
        }
        .card()
    }

    private var kindLabel: String {
        switch item.type {
        case "auto": "AI auto-trader · \(item.assetClass ?? "")"
        case "practice": "Practice strategy · \(item.assetClass ?? "")"
        default: "Strategy"
        }
    }

    private func toggle() {
        let pausing = status == "active"
        let path: String
        if item.type == "auto" {
            path = "/auto/traders/\(item.id)/\(pausing ? "pause" : "resume")"
        } else {
            path = "/practice/\(item.id)/\(pausing ? "pause" : "start")"
        }
        runAction($busy, $error) {
            try await APIClient.shared.perform("POST", path)
            await reload()
        }
    }
}

/// Deposit to / withdraw from the linked bank (`/banking/transfers`).
struct BankTransferSheet: View {
    enum Direction: String, Identifiable { case deposit, withdraw; var id: String { rawValue } }
    @State var direction: Direction
    var prefill: Double?
    @EnvironmentObject private var auth: AuthStore
    @Environment(\.dismiss) private var dismiss
    @State private var links: [BankLink]?
    @State private var amount = ""
    @State private var busy = false
    @State private var error: String?
    @State private var done: String?

    init(direction: Direction, prefill: Double? = nil) {
        _direction = State(initialValue: direction)
        self.prefill = prefill
    }

    var body: some View {
        NavigationStack {
            Form {
                if auth.flags?.bankLinking != true {
                    Text("Deposits and withdrawals are coming soon.").foregroundStyle(Theme.muted)
                } else if let links {
                    if let link = links.first {
                        Picker("Direction", selection: $direction) {
                            Text("Deposit").tag(Direction.deposit)
                            Text("Withdraw").tag(Direction.withdraw)
                        }
                        .pickerStyle(.segmented)
                        LabeledContent("Bank", value: "\(link.institution) ••••\(link.mask)")
                        TextField("Amount ($)", text: $amount).keyboardType(.decimalPad)
                        Button(busy ? "Working…" : (direction == .deposit ? "Deposit" : "Withdraw to bank")) { submit(link) }
                            .disabled(busy || Double(amount) == nil)
                    } else {
                        Text("Link a bank account in More › Settings first.").foregroundStyle(Theme.muted)
                    }
                } else {
                    ProgressView()
                }
                if let done { Text(done).foregroundStyle(Theme.gain) }
                if let error { Text(error).foregroundStyle(Theme.redBright) }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
            .navigationTitle(direction == .deposit ? "Deposit" : "Withdraw")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Close") { dismiss() } } }
            .task {
                links = (try? await APIClient.shared.get("/banking/links")) ?? []
                if direction == .withdraw, let prefill, prefill > 0 { amount = String(format: "%.2f", prefill) }
            }
        }
        .presentationDetents([.medium, .large])
    }

    private func submit(_ link: BankLink) {
        guard let value = Double(amount), value > 0 else { return }
        runAction($busy, $error) {
            try await APIClient.shared.perform("POST", "/banking/transfers",
                                               body: ["bank_link_id": link.id, "direction": direction.rawValue, "amount": value])
            done = "\(direction == .deposit ? "Deposit" : "Withdrawal") of \(Format.money(value)) complete."
        }
    }
}
