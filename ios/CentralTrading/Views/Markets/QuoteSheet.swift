import SwiftUI

/// Quote drawer: price chart with ranges, the AI's rank and drivers, and
/// "Practice with SYMBOL" (prefills the practice box on the market screen).
struct QuoteSheet: View {
    let target: QuoteTarget
    var onPractice: ((String) -> Void)?
    @Environment(\.dismiss) private var dismiss
    @State private var range = "1M"
    @State private var quote: Quote?
    @State private var error: String?

    private let ranges = ["1D", "1W", "1M", "1Y", "5Y"]

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let error { ErrorBanner(message: error) }
                    header
                    VStack(spacing: 10) {
                        Picker("Range", selection: $range) { ForEach(ranges, id: \.self) { Text($0).tag($0) } }
                            .pickerStyle(.segmented)
                        if let q = quote {
                            let pts = LineChartView.points(q.points, date: \.t, value: { $0.price })
                            if pts.count > 1 {
                                let up = (pts.last?.1 ?? 0) >= (pts.first?.1 ?? 0)
                                LineChartView(series: [.init(name: q.symbol, color: up ? Theme.gain : Theme.loss, points: pts)], height: 220)
                            } else {
                                EmptyState(icon: "chart.xyaxis.line", text: "No price history for this range.").frame(height: 220)
                            }
                        } else {
                            SkeletonRows(count: 1, height: 220)
                        }
                    }
                    .card()
                    aiSection
                    if let onPractice {
                        Button("Practice with \(target.symbol)") {
                            onPractice("Buy $1,000 of \(target.symbol) and ")
                            dismiss()
                        }
                        .buttonStyle(PrimaryButtonStyle())
                    }
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle(target.symbol)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
            .task(id: range) { await load() }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(quote?.name ?? target.symbol).font(.subheadline).foregroundStyle(Theme.muted)
            Text(Format.price(quote?.price)).font(.system(size: 32, weight: .bold)).monospacedDigit().foregroundStyle(Theme.text)
            Text("\(Format.pctPoints(quote?.changePct)) today").font(.subheadline.bold()).foregroundStyle(pnlColor(quote?.changePct))
        }
    }

    @ViewBuilder private var aiSection: some View {
        if let pick = quote?.pick {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("AI rank").font(.headline).foregroundStyle(Theme.text)
                    Spacer()
                    Text("#\(pick.rank ?? 0)").font(.title3.bold()).foregroundStyle(Theme.redBright)
                }
                ScoreBar(percentile: pick.percentile)
                if let d = pick.drivers, !d.isEmpty {
                    Text("What drives it").font(.caption).foregroundStyle(Theme.muted)
                    DriverChips(drivers: d)
                }
                Text("A ranking of what may do better than the rest over the next few weeks, not a guarantee.")
                    .font(.caption2).foregroundStyle(Theme.faint)
            }
            .card()
        } else if quote != nil {
            Text("The AI hasn't ranked \(target.symbol): it ranks only the most liquid \(target.assetClass == "crypto" ? "coins" : "stocks").")
                .font(.caption).foregroundStyle(Theme.muted)
        }
    }

    private func load() async {
        do {
            quote = try await APIClient.shared.get("/markets/quote?symbol=\(queryValue(target.symbol))&range=\(range)")
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }
}
