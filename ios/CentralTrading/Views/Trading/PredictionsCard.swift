import SwiftUI

/// The model's current call per stock, what drove it, and how often it has been right.
struct PredictionsCard: View {
    let symbols: [String]
    var usesPredictions = true
    @State private var data: PredictionsResponse?
    @State private var error: String?
    @State private var loading = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("AI predictions").font(.headline).foregroundStyle(Theme.text)
            if loading {
                HStack { ProgressView().tint(Theme.red); Text("Training and scoring past calls…").font(.caption).foregroundStyle(Theme.muted) }
            }
            if let error { Text(error).font(.footnote).foregroundStyle(Theme.muted) }
            if let data, !loading {
                Text(statusText(data))
                    .font(.footnote)
                    .foregroundStyle(data.tradingOnPredictions && usesPredictions ? Theme.text : Theme.redBright)
                    .padding(10)
                    .background(data.tradingOnPredictions && usesPredictions ? Theme.surface2 : Theme.redSoft)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                ForEach(data.predictions) { p in
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text(p.symbol).font(.headline).foregroundStyle(Theme.text)
                            Spacer()
                            Badge(text: "\(Format.pct(p.probUp, digits: 0)) CHANCE UP",
                                  color: p.probUp >= 0.5 ? Theme.gain : Theme.loss,
                                  background: p.probUp >= 0.5 ? Color(hex: 0x0D2A18) : Theme.redSoft)
                        }
                        ProgressView(value: p.probUp).tint(p.probUp >= 0.5 ? Theme.gain : Theme.loss)
                        Text("Chance it rises ~\(Format.pct(p.movePct)) before falling ~\(Format.pct(p.movePct)) within \(p.horizonDays) trading days.")
                            .font(.caption2).foregroundStyle(Theme.faint)
                        ForEach(p.drivers.prefix(3), id: \.factor) { d in
                            HStack {
                                Text(d.factor).foregroundStyle(Theme.muted)
                                Spacer()
                                Text("\(d.effect >= 0 ? "+" : "")\(Int((d.effect * 100).rounded())) pts")
                                    .foregroundStyle(d.effect >= 0 ? Theme.gain : Theme.loss)
                            }
                            .font(.caption)
                        }
                        if let acc = p.trackRecord.accuracy, let base = p.trackRecord.baseRate {
                            Text("Track record: right \(Format.pct(acc, digits: 0)) of \(p.trackRecord.calls) past calls (always-guess: \(Format.pct(base, digits: 0)))")
                                .font(.caption2).foregroundStyle(Theme.faint)
                        }
                    }
                    .padding(12)
                    .background(Theme.surface2)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                }
                Text("Past calls are out-of-sample (each made by a model trained only on earlier data). News history starts \(data.predictions.first?.newsSince ?? "n/a"). Predictions are probabilities, not guarantees.")
                    .font(.caption2).foregroundStyle(Theme.faint)
            }
        }
        .card()
        .task(id: symbols.joined(separator: ",")) { await load() }
    }

    private func statusText(_ data: PredictionsResponse) -> String {
        if !usesPredictions {
            return "This strategy doesn't use AI predictions (it was created before they became the default). Build a new strategy to trade on them."
        }
        if data.tradingOnPredictions {
            return "Predictions are trading: their past calls show real skill, so they drive most of each position."
        }
        let o = data.overall
        return "Predictions are NOT trading right now: right \(Format.pct(o.accuracy ?? 0, digits: 0)) of \(o.calls) past calls vs \(Format.pct(o.baseRate ?? 0, digits: 0)) by always guessing. Strategies use trend, news and a long bias until that changes."
    }

    private func load() async {
        guard !symbols.isEmpty else { return }
        loading = true
        error = nil
        do {
            let query = symbols.joined(separator: ",").addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? ""
            data = try await APIClient.shared.get("/trading/predictions?symbols=\(query)")
        } catch {
            self.error = error.localizedDescription
        }
        loading = false
    }
}
