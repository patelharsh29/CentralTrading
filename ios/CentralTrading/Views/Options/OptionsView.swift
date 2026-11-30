import SwiftUI

/// Options: research and hands-on practice only. There is deliberately no
/// options auto-trader (the research found no strategy beat holding the market).
struct OptionsView: View {
    @State private var scan: OptionsScan?
    @State private var gated = false
    @State private var error: String?
    @State private var sortKey = "premium"
    @State private var positions: OptionsPositions?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    banner
                    if gated {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Options tools are part of the Pro and Elite plans.").font(.subheadline.bold()).foregroundStyle(Theme.text)
                            NavigationLink { PlansView() } label: {
                                Text("See plans").font(.system(size: 16, weight: .semibold)).frame(maxWidth: .infinity).padding(.vertical, 14)
                                    .background(Theme.red).foregroundStyle(.white).clipShape(RoundedRectangle(cornerRadius: 12))
                            }
                        }
                        .card()
                    } else {
                        if let error { ErrorBanner(message: error) }
                        scanner
                        positionsSection
                    }
                }
                .padding()
            }
            .background(Theme.bg)
            .navigationTitle("Options")
            .navigationDestination(for: String.self) { OptionsOutlookView(symbol: $0) }
            .task { await load() }
            .refreshable { await load() }
        }
    }

    private var banner: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("AI options auto-trader").font(.headline).foregroundStyle(Theme.text)
                Spacer()
                Badge(text: "Coming soon", color: Theme.muted, background: Theme.surface2)
            }
            Text("It launches only when an options strategy, tested on data it never saw, (1) beats holding the market after costs, (2) does so on SPY, QQQ and IWM, and (3) survives a crash like March 2020. Until then, use the scanner and paper trades to learn.")
                .font(.subheadline).foregroundStyle(Theme.muted)
            NavigationLink { OptionsResearchView() } label: {
                Text("See the research").font(.subheadline.weight(.semibold)).foregroundStyle(Theme.redBright)
            }
        }
        .card(highlighted: true)
    }

    private var sortedRows: [VolRow] {
        let rows = scan?.rows ?? []
        switch sortKey {
        case "symbol": return rows.sorted { $0.symbol < $1.symbol }
        case "iv": return rows.sorted { ($0.atmIv ?? -1) > ($1.atmIv ?? -1) }
        default: return rows.sorted { ($0.premium ?? -9) > ($1.premium ?? -9) }
        }
    }

    private var scanner: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Volatility scanner", trailing: scan?.asOf.map { Format.dateTime($0) })
            Picker("Sort", selection: $sortKey) {
                Text("Premium").tag("premium")
                Text("Implied vol").tag("iv")
                Text("Symbol").tag("symbol")
            }
            .pickerStyle(.segmented)
            Text("Implied = what options price in. Forecast = our HAR volatility model. Premium = how much richer options are than the forecast.")
                .font(.caption2).foregroundStyle(Theme.faint)
            if scan == nil && error == nil { SkeletonRows(count: 6, height: 40) }
            LazyVStack(spacing: 0) {
                ForEach(sortedRows) { r in
                    NavigationLink(value: r.symbol) { VolRowView(row: r) }.buttonStyle(.plain)
                    Divider().overlay(Theme.border)
                }
            }
            .background(Theme.surface)
            .clipShape(RoundedRectangle(cornerRadius: 12))
        }
    }

    @ViewBuilder private var positionsSection: some View {
        if let p = positions {
            VStack(alignment: .leading, spacing: 8) {
                SectionTitle("Your options positions")
                if p.connected != true {
                    Text(p.message ?? "Connect an Alpaca account to trade options.").font(.caption).foregroundStyle(Theme.muted)
                } else if (p.groups ?? []).isEmpty {
                    EmptyState(icon: "tray", text: "No open options positions.")
                }
                ForEach(p.groups ?? []) { g in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("\(g.underlying) · \(Format.shortDate(g.expiry))").font(.subheadline.bold()).foregroundStyle(Theme.text)
                            Text("\(g.legs.count) leg(s)\(g.dte.map { " · \($0) days left" } ?? "")").font(.caption).foregroundStyle(Theme.muted)
                        }
                        Spacer()
                        VStack(alignment: .trailing, spacing: 2) {
                            Text(Format.money(g.marketValue)).font(.subheadline)
                            Text(Format.signedMoney(g.unrealizedPl)).font(.caption).foregroundStyle(pnlColor(g.unrealizedPl))
                        }
                        .monospacedDigit()
                    }
                    .card()
                }
            }
        }
    }

    private func load() async {
        do {
            scan = try await APIClient.shared.get("/options/scan")
            gated = false
            error = nil
        } catch let e as APIError where e.status == 403 {
            gated = true
            return
        } catch {
            self.error = error.localizedDescription
        }
        positions = try? await APIClient.shared.get("/options/positions")
    }
}

private struct VolRowView: View {
    let row: VolRow
    var body: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(row.symbol).font(.subheadline.bold()).foregroundStyle(Theme.text)
                Text(Format.price(row.price)).font(.caption).foregroundStyle(Theme.muted)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text("IV \(Format.pctFrac(row.atmIv)) · F \(Format.pctFrac(row.forecastVol))").font(.caption).foregroundStyle(Theme.muted)
                Text("Premium \(Format.pctFrac(row.premium, digits: 0, signed: true))").font(.caption.bold()).foregroundStyle(Theme.text)
            }
            .monospacedDigit()
            SignalChip(signal: row.signal)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .contentShape(Rectangle())
    }
}

struct SignalChip: View {
    let signal: String?
    var body: some View {
        switch signal {
        case "options rich": Badge(text: "RICH")
        case "options cheap": Badge(text: "CHEAP", color: Theme.gain, background: Color(hex: 0x0D2A18))
        case "fair": Badge(text: "FAIR", color: Theme.muted, background: Theme.surface2)
        default: Badge(text: "NO DATA", color: Theme.faint, background: Theme.surface2)
        }
    }
}

// MARK: - Outlook

struct OptionsOutlookView: View {
    let symbol: String
    @State private var outlook: OptionsOutlook?
    @State private var error: String?
    @State private var qty = 1
    @State private var busy = false
    @State private var result: OptionsTradeResult?
    @State private var confirm = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if let error { ErrorBanner(message: error) }
                if let o = outlook {
                    gauge(o)
                    decision(o)
                    candidate(o)
                    if let a = o.accuracy, let s = a.summary {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Model accuracy").font(.caption.bold()).foregroundStyle(Theme.muted)
                            Text(s).font(.caption).foregroundStyle(Theme.text)
                            if let n = a.modelName { Text(n).font(.caption2).foregroundStyle(Theme.faint) }
                        }
                        .card()
                    }
                    if let note = o.researchNote {
                        Text(note).font(.caption).foregroundStyle(Theme.muted)
                    }
                } else {
                    SkeletonRows(count: 4, height: 60)
                }
            }
            .padding()
        }
        .background(Theme.bg)
        .navigationTitle(symbol)
        .navigationBarTitleDisplayMode(.inline)
        .task { await load() }
        .alert("Place paper trade?", isPresented: $confirm) {
            Button("Place order") { place() }
            Button("Cancel", role: .cancel) {}
        } message: {
            if let c = outlook?.candidate {
                Text("\(qty) × \(c.structure ?? "spread") for a \(Format.money(c.creditMid.map { $0 * 100 * Double(qty) })) credit. Max loss \(Format.money(c.maxLoss.map { $0 * Double(qty) })).")
            }
        }
    }

    private func gauge(_ o: OptionsOutlook) -> some View {
        let v = o.volatility
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(Format.price(o.price)).font(.title2.bold()).foregroundStyle(Theme.text)
                Spacer()
                SignalChip(signal: v?.signal)
            }
            VolBar(label: "Implied (options)", value: v?.atmIv, color: Theme.red, scale: scale(v))
            VolBar(label: "Forecast (\(v?.forecastModel ?? "model"))", value: v?.forecastVol, color: Theme.muted, scale: scale(v))
            if let t = v?.signalText { Text(t).font(.caption).foregroundStyle(Theme.muted) }
            if let ts = o.termStructure, let vix = ts.vix {
                Text("\(ts.index ?? "VIX") \(Format.num(vix, digits: 1))\(ts.vix3m.map { " · 3-month \(Format.num($0, digits: 1))" } ?? "")\(ts.state.map { " · \($0)" } ?? "")")
                    .font(.caption2).foregroundStyle(Theme.faint)
            }
        }
        .card()
    }

    private func scale(_ v: VolRow?) -> Double { max(v?.atmIv ?? 0, v?.forecastVol ?? 0, 0.01) * 1.2 }

    @ViewBuilder private func decision(_ o: OptionsOutlook) -> some View {
        if let d = o.decision {
            VStack(alignment: .leading, spacing: 6) {
                Text(d.sellPremium == true ? "Conditions favour selling defined-risk premium" : "Conditions don't favour selling premium now")
                    .font(.subheadline.bold()).foregroundStyle(d.sellPremium == true ? Theme.gain : Theme.text)
                ForEach(d.reasons ?? [], id: \.self) { Text("• \($0)").font(.caption).foregroundStyle(Theme.muted) }
                if let r = d.rule {
                    DisclosureGroup("Rule") { Text(r).font(.caption2).foregroundStyle(Theme.faint) }
                        .font(.caption).tint(Theme.muted).foregroundStyle(Theme.muted)
                }
            }
            .card()
        }
    }

    @ViewBuilder private func candidate(_ o: OptionsOutlook) -> some View {
        if let c = o.candidate {
            VStack(alignment: .leading, spacing: 10) {
                SectionTitle("Candidate spread", trailing: c.source)
                Text("\(c.structure ?? "Spread") · \(Format.shortDate(c.expiry))\(c.dte.map { " (\($0) days)" } ?? "")")
                    .font(.subheadline).foregroundStyle(Theme.text)
                ForEach(c.legs ?? [], id: \.symbol) { leg in
                    HStack {
                        Text((leg.side ?? "").uppercased()).font(.caption.bold()).foregroundStyle(leg.side == "sell" ? Theme.loss : Theme.gain)
                        Text("\(leg.strike.map { Format.num($0, digits: 0) } ?? "") \(leg.kind == "C" ? "call" : "put")").font(.caption)
                        Spacer()
                        Text("mid \(Format.price(leg.mid))\(leg.delta.map { " · Δ \(Format.num($0, digits: 2))" } ?? "")")
                            .font(.caption).foregroundStyle(Theme.muted)
                    }
                    .monospacedDigit()
                }
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                    MetricTile(label: "Credit", value: Format.money(c.creditMid.map { $0 * 100 }), sub: "per spread")
                    MetricTile(label: "Max loss", value: Format.money(c.maxLoss))
                    MetricTile(label: "Breakeven", value: Format.price(c.breakeven))
                    MetricTile(label: "Chance of profit", value: Format.pctFrac(c.chanceOfProfit, digits: 0), sub: "≈ 1 − |Δ short|")
                }
                if let m = c.management?.text { Text(m).font(.caption).foregroundStyle(Theme.muted) }
                if let s = c.sizing?.text { Text(s).font(.caption).foregroundStyle(Theme.faint) }
                Stepper("Quantity: \(qty)", value: $qty, in: 1...20).font(.subheadline).foregroundStyle(Theme.text)
                Button(busy ? "Placing…" : "Place paper trade") { confirm = true }
                    .buttonStyle(PrimaryButtonStyle(enabled: !busy && c.order != nil))
                    .disabled(busy || c.order == nil)
                if let r = result { TradeResultView(result: r) }
            }
            .card()
        } else if let note = o.candidateNote {
            Text(note).font(.caption).foregroundStyle(Theme.muted).card()
        }
    }

    private func load() async {
        do {
            outlook = try await APIClient.shared.get("/options/outlook?symbol=\(queryValue(symbol))")
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func place() {
        guard let order = outlook?.candidate?.order else { return }
        let legs: [[String: Any]] = order.legs.map { ["symbol": $0.symbol, "side": $0.side, "ratio_qty": $0.ratioQty ?? 1] }
        let body: [String: Any] = ["symbol": order.symbol, "legs": legs, "qty": qty, "limit_price": order.limitPrice,
                                   "intent": order.intent ?? "open"]
        runAction($busy, $error) {
            result = try await APIClient.shared.send("POST", "/options/trade", body: body)
        }
    }
}

private struct VolBar: View {
    let label: String
    let value: Double?
    let color: Color
    let scale: Double
    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(label).font(.caption).foregroundStyle(Theme.muted)
                Spacer()
                Text(Format.pctFrac(value)).font(.caption.bold()).monospacedDigit().foregroundStyle(Theme.text)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Theme.surface2)
                    Capsule().fill(color).frame(width: geo.size.width * min(1, (value ?? 0) / scale))
                }
            }
            .frame(height: 8)
        }
    }
}

private struct TradeResultView: View {
    let result: OptionsTradeResult
    var body: some View {
        let ok = !["rejected", "blocked", "error", "not_eligible"].contains(result.status ?? "")
        VStack(alignment: .leading, spacing: 4) {
            Text(ok ? "Order \(result.status ?? "sent")\(result.isPaper == true ? " (paper)" : "")" : "Not placed")
                .font(.subheadline.bold()).foregroundStyle(ok ? Theme.gain : Theme.redBright)
            if let r = result.reason { Text(r).font(.caption).foregroundStyle(Theme.muted) }
            if let risk = result.risk {
                Text("Max loss \(Format.money(risk.maxLoss)) · max profit \(Format.money(risk.maxProfit))")
                    .font(.caption).foregroundStyle(Theme.muted)
            }
            ForEach(result.notes ?? [], id: \.self) { Text("• \($0)").font(.caption2).foregroundStyle(Theme.faint) }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(ok ? Color(hex: 0x0D2A18) : Theme.redSoft)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

// MARK: - Research

struct OptionsResearchView: View {
    @State private var symbol = "SPY"
    @State private var research: OptionsResearch?
    @State private var error: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Picker("Underlying", selection: $symbol) {
                    ForEach(["SPY", "QQQ", "IWM"], id: \.self) { Text($0).tag($0) }
                }
                .pickerStyle(.segmented)
                if let error { ErrorBanner(message: error) }
                if let r = research {
                    if let conclusion = r.conclusion, !conclusion.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("What we found").font(.headline).foregroundStyle(Theme.text)
                            ForEach(conclusion, id: \.self) { Text("• \($0)").font(.subheadline).foregroundStyle(Theme.muted) }
                        }
                        .card()
                    }
                    chart(r)
                    if let v = r.validation?.putIndex {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Simulator check").font(.caption.bold()).foregroundStyle(Theme.muted)
                            Text("\(v.what ?? "CBOE PUT index"), \(v.period ?? ""): simulated \(Format.pctFrac(v.simulated?.cagr))/yr vs actual \(Format.pctFrac(v.actual?.cagr))/yr\(v.monthlyReturnCorrelation.map { "; monthly correlation \(Format.num($0, digits: 2))" } ?? "").")
                                .font(.caption).foregroundStyle(Theme.text)
                        }
                        .card()
                    }
                    ForEach(r.notes ?? [], id: \.self) { Text($0).font(.caption2).foregroundStyle(Theme.faint) }
                } else if error == nil {
                    SkeletonRows(count: 3, height: 80)
                }
            }
            .padding()
        }
        .background(Theme.bg)
        .navigationTitle("Options research")
        .navigationBarTitleDisplayMode(.inline)
        .task(id: symbol) { await load() }
    }

    private func chart(_ r: OptionsResearch) -> some View {
        let palette: [Color] = [Theme.red, Theme.redBright.opacity(0.6), Color(hex: 0xF59E0B), Color(hex: 0x60A5FA)]
        var series: [LineChartView.Series] = []
        for (i, s) in (r.strategies ?? []).filter({ $0.curve != nil }).enumerated() {
            series.append(.init(name: s.name, color: palette[i % palette.count],
                                points: LineChartView.points(s.curve ?? [], date: \.date, value: { $0.equity })))
        }
        if let b = r.benchmark, let c = b.curve {
            series.append(.init(name: b.name ?? "Buy & hold", color: Theme.text,
                                points: LineChartView.points(c, date: \.date, value: { $0.equity })))
        }
        return VStack(alignment: .leading, spacing: 10) {
            if series.contains(where: { $0.points.count > 1 }) {
                LineChartView(series: series, height: 220, showLegend: false)
            }
            ForEach(r.strategies ?? []) { s in
                HStack {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(s.name).font(.subheadline).foregroundStyle(Theme.text)
                        if let e = s.error { Text(e).font(.caption2).foregroundStyle(Theme.redBright) }
                    }
                    Spacer()
                    Text("\(Format.pctFrac(s.metrics?.cagr))/yr · worst \(Format.pctFrac(s.metrics?.maxDrawdown.map { -$0 }))")
                        .font(.caption).monospacedDigit().foregroundStyle(Theme.muted)
                }
            }
            if let b = r.benchmark {
                HStack {
                    Text(b.name ?? "Buy & hold").font(.subheadline.bold()).foregroundStyle(Theme.text)
                    Spacer()
                    Text("\(Format.pctFrac(b.metrics?.cagr))/yr · worst \(Format.pctFrac(b.metrics?.maxDrawdown.map { -$0 }))")
                        .font(.caption).monospacedDigit().foregroundStyle(Theme.muted)
                }
            }
        }
        .card()
    }

    private func load() async {
        research = nil
        do {
            research = try await APIClient.shared.get("/options/research?symbol=\(symbol)")
            error = nil
        } catch {
            self.error = error.localizedDescription
        }
    }
}
