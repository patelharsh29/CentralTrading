import SwiftUI

/// The Stocks and Crypto tabs: one screen, parameterised by asset class.
/// Top to bottom: the AI auto-trader, today's AI picks, practice strategies,
/// and the whole market (searchable, sortable, paged on the server).
struct MarketView: View {
    let assetClass: String  // stocks | crypto

    @State private var model: ModelStatus?
    @State private var gated = false
    @State private var modelError: String?
    @State private var quote: QuoteTarget?
    @State private var practicePrefill: String?
    @State private var sortByRank = false
    @State private var reloadToken = 0

    private var title: String { assetClass == "crypto" ? "Crypto" : "Stocks" }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    AutoTraderCard(assetClass: assetClass, model: model, gated: gated, modelError: modelError,
                                   reloadToken: reloadToken)
                    if !gated {
                        PicksSection(assetClass: assetClass, model: model,
                                     onSelect: { quote = QuoteTarget(symbol: $0, assetClass: assetClass) },
                                     onShowAll: { sortByRank = true })
                    }
                    PracticeSection(assetClass: assetClass, prefill: $practicePrefill, reloadToken: reloadToken)
                    MarketTable(assetClass: assetClass, sortByRank: $sortByRank,
                                onSelect: { quote = QuoteTarget(symbol: $0, assetClass: assetClass) })
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle(title)
            .navigationDestination(for: AppRoute.self) { route in
                switch route {
                case .autoTrader(let id): AutoTraderDetailView(traderId: id)
                case .practice(let id): PracticeDetailView(strategyId: id)
                }
            }
            .task { await loadModel() }
            .refreshable {
                await loadModel()
                reloadToken += 1
            }
            .sheet(item: $quote) { target in
                QuoteSheet(target: target, onPractice: { text in practicePrefill = text })
            }
        }
    }

    private func loadModel() async {
        do {
            model = try await APIClient.shared.get("/auto/\(assetClass)/model")
            gated = false
            modelError = nil
        } catch let e as APIError where e.status == 403 {
            gated = true
        } catch {
            modelError = error.localizedDescription
        }
    }
}

struct QuoteTarget: Identifiable, Hashable {
    let symbol: String
    let assetClass: String
    var id: String { symbol }
}

/// Percent-encode a query value (symbols like "BTC/USD", free-text search).
func queryValue(_ s: String) -> String {
    var allowed = CharacterSet.alphanumerics
    allowed.insert(charactersIn: "-._~")
    return s.addingPercentEncoding(withAllowedCharacters: allowed) ?? s
}

// MARK: - Today's AI picks

private struct PicksSection: View {
    let assetClass: String
    let model: ModelStatus?
    let onSelect: (String) -> Void
    let onShowAll: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Today's AI picks", trailing: model?.asOf.map { "as of \(Format.shortDate($0))" })
            if let picks = model?.picks {
                if picks.isEmpty {
                    EmptyState(icon: "hourglass", text: model?.message ?? "The model hasn't ranked the market yet. Check back shortly.")
                }
                ForEach(picks.prefix(25)) { p in
                    Button { onSelect(p.symbol) } label: { PickRow(pick: p) }.buttonStyle(.plain)
                }
                if picks.count > 25 {
                    Button("Show all \(picks.count) ranked") { onShowAll() }
                        .font(.subheadline.weight(.semibold)).foregroundStyle(Theme.redBright)
                }
            } else {
                SkeletonRows(count: 4)
            }
        }
    }
}

private struct PickRow: View {
    let pick: Pick
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("#\(pick.rank ?? 0)").font(.caption.bold()).foregroundStyle(Theme.faint).frame(width: 34, alignment: .leading)
                VStack(alignment: .leading, spacing: 1) {
                    Text(pick.symbol).font(.headline).foregroundStyle(Theme.text)
                    if let n = pick.name { Text(n).font(.caption).foregroundStyle(Theme.muted).lineLimit(1) }
                }
                Spacer()
                ScoreBar(percentile: pick.percentile)
            }
            if let d = pick.drivers, !d.isEmpty { DriverChips(drivers: d) }
        }
        .card()
    }
}

struct ScoreBar: View {
    let percentile: Double?
    var body: some View {
        let p = max(0, min(1, (percentile ?? 0) / 100))
        VStack(alignment: .trailing, spacing: 2) {
            ZStack(alignment: .leading) {
                Capsule().fill(Theme.surface2).frame(width: 80, height: 6)
                Capsule().fill(Theme.red).frame(width: 80 * p, height: 6)
            }
            Text(percentile.map { "\(Int($0.rounded()))th pct" } ?? "—").font(.caption2).foregroundStyle(Theme.faint)
        }
        .accessibilityLabel("AI score percentile \(Int((percentile ?? 0).rounded()))")
    }
}

// MARK: - Whole market

private struct MarketTable: View {
    let assetClass: String
    @Binding var sortByRank: Bool
    let onSelect: (String) -> Void

    @State private var query = ""
    @State private var sort = "dollar_volume"
    @State private var descending = true
    @State private var page = 0
    @State private var data: MarketPage?
    @State private var loading = false
    @State private var error: String?

    private let pageSize = 100
    private let sorts: [(String, String)] = [("dollar_volume", "$ Volume"), ("change_pct", "Change %"), ("price", "Price"),
                                              ("volume", "Volume"), ("score", "AI rank"), ("symbol", "Symbol")]

    private var key: String { "\(query)|\(sort)|\(descending)|\(page)" }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Whole market",
                         trailing: data.map { "\($0.total.formatted()) \(assetClass == "crypto" ? "coins" : "stocks")" })
            TextField("Search symbol or name", text: $query)
                .textInputAutocapitalization(.characters)
                .autocorrectionDisabled()
                .fieldStyle()
                .accessibilityLabel("Search the market")
            HStack {
                Menu {
                    ForEach(sorts, id: \.0) { s in
                        Button(s.1) { sort = s.0; descending = s.0 != "symbol"; page = 0 }
                    }
                } label: {
                    Label("Sort: \(sorts.first { $0.0 == sort }?.1 ?? sort)", systemImage: "arrow.up.arrow.down")
                        .font(.subheadline)
                }
                Button { descending.toggle(); page = 0 } label: {
                    Image(systemName: descending ? "arrow.down" : "arrow.up")
                }
                .accessibilityLabel(descending ? "Descending" : "Ascending")
                Spacer()
                if loading { ProgressView().tint(Theme.muted) }
            }
            .foregroundStyle(Theme.text)
            if let error { ErrorBanner(message: error) }
            if let rows = data?.rows {
                if rows.isEmpty { EmptyState(icon: "magnifyingglass", text: "Nothing matches “\(query)”.") }
                LazyVStack(spacing: 0) {
                    ForEach(rows) { r in
                        Button { onSelect(r.symbol) } label: { MarketRowView(row: r) }.buttonStyle(.plain)
                        Divider().overlay(Theme.border)
                    }
                }
                .background(Theme.surface)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                pager
            } else if error == nil {
                SkeletonRows(count: 6, height: 36)
            }
        }
        .task(id: key) { await load() }
        .onChange(of: query) { _, _ in page = 0 }
        .onChange(of: sortByRank) { _, on in
            if on { sort = "score"; descending = true; page = 0; sortByRank = false }
        }
    }

    private var pager: some View {
        let total = data?.total ?? 0
        let pages = max(1, Int((Double(total) / Double(pageSize)).rounded(.up)))
        return HStack {
            Button("Previous") { page -= 1 }.disabled(page == 0)
            Spacer()
            Text("Page \(page + 1) of \(pages)").font(.caption).foregroundStyle(Theme.muted)
            Spacer()
            Button("Next") { page += 1 }.disabled(page + 1 >= pages)
        }
        .font(.subheadline.weight(.semibold))
        .foregroundStyle(Theme.redBright)
    }

    private func load() async {
        if !query.isEmpty { try? await Task.sleep(nanoseconds: 300_000_000) }  // debounce typing
        if Task.isCancelled { return }
        loading = true
        defer { loading = false }
        var path = "/markets/\(assetClass)?sort=\(sort)&dir=\(descending ? "desc" : "asc")&limit=\(pageSize)&offset=\(page * pageSize)"
        let q = query.trimmingCharacters(in: .whitespaces)
        if !q.isEmpty { path += "&q=\(queryValue(q))" }
        do {
            data = try await APIClient.shared.get(path)
            error = nil
        } catch is CancellationError {
        } catch let e as URLError where e.code == .cancelled {
        } catch {
            self.error = error.localizedDescription
        }
    }
}

private struct MarketRowView: View {
    let row: MarketRow
    var body: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(row.symbol).font(.subheadline.bold()).foregroundStyle(Theme.text)
                    if let r = row.rank { Text("AI #\(r)").font(.caption2.bold()).foregroundStyle(Theme.redBright) }
                }
                Text(row.name ?? "").font(.caption).foregroundStyle(Theme.muted).lineLimit(1)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text(Format.price(row.price)).font(.subheadline).foregroundStyle(Theme.text)
                Text(Format.pctPoints(row.changePct)).font(.caption).foregroundStyle(pnlColor(row.changePct))
            }
            .monospacedDigit()
            Text(Format.compact(row.dollarVolume))
                .font(.caption).foregroundStyle(Theme.faint).monospacedDigit()
                .frame(width: 52, alignment: .trailing)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .contentShape(Rectangle())
    }
}
