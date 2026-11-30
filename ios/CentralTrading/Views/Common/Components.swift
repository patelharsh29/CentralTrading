import Charts
import SwiftUI

// Small building blocks shared by the v2 screens.

extension Format {
    /// Percent from *percent points* (1.5 -> "+1.5%"), the unit the market/portfolio endpoints use.
    static func pctPoints(_ x: Double?, digits: Int = 2, signed: Bool = true) -> String {
        guard let x else { return "—" }
        let s = (x / 100).formatted(.percent.precision(.fractionLength(digits)))
        return signed && x > 0 ? "+" + s : s
    }

    /// Percent from a fraction (0.015 -> "+1.5%").
    static func pctFrac(_ x: Double?, digits: Int = 1, signed: Bool = false) -> String {
        guard let x else { return "—" }
        let s = x.formatted(.percent.precision(.fractionLength(digits)))
        return signed && x > 0 ? "+" + s : s
    }

    static func money(_ x: Double?) -> String { x.map { money($0) } ?? "—" }

    static func signedMoney(_ x: Double?) -> String {
        guard let x else { return "—" }
        return (x > 0 ? "+" : "") + money(x)
    }

    /// Price with more decimals for sub-dollar coins.
    static func price(_ x: Double?) -> String {
        guard let x else { return "—" }
        let digits = x >= 1 ? 2 : (x >= 0.01 ? 4 : 6)
        return x.formatted(.currency(code: "USD").precision(.fractionLength(digits)))
    }

    static func compact(_ x: Double?) -> String {
        guard let x else { return "—" }
        return x.formatted(.number.notation(.compactName).precision(.fractionLength(0...1)))
    }

    static func qty(_ x: Double?) -> String {
        guard let x else { return "—" }
        return x.formatted(.number.precision(.fractionLength(0...6)))
    }

    /// "Nov 3" style date from an ISO timestamp or date.
    static func shortDate(_ iso: String?) -> String {
        guard let d = Dates.parse(iso) else { return iso ?? "" }
        return d.formatted(.dateTime.month(.abbreviated).day())
    }

    static func dateTime(_ iso: String?) -> String {
        guard let d = Dates.parse(iso) else { return iso ?? "" }
        return d.formatted(.dateTime.month(.abbreviated).day().hour().minute())
    }
}

/// ISO-8601 parsing tolerant of fractional seconds, missing time zones and bare dates.
enum Dates {
    private static let fractional: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()
    private static let plain = ISO8601DateFormatter()
    private static let local: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(identifier: "UTC")
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        return f
    }()
    private static let day: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        // A date-only value is a calendar day: read it in the device's time zone,
        // or "2026-11-30" (midnight UTC) shows as Nov 29 in the Americas.
        f.timeZone = .current
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()

    static func parse(_ s: String?) -> Date? {
        guard let s, !s.isEmpty else { return nil }
        if let d = fractional.date(from: s) ?? plain.date(from: s) { return d }
        // Naive timestamps (no zone) are UTC on the backend; drop any fractional part.
        let base = String(s.prefix(19))
        if base.count == 19, let d = local.date(from: base) { return d }
        return day.date(from: String(s.prefix(10)))
    }
}

func pnlColor(_ x: Double?) -> Color {
    guard let x else { return Theme.muted }
    return x > 0 ? Theme.gain : (x < 0 ? Theme.loss : Theme.muted)
}

struct MetricTile: View {
    let label: String
    let value: String
    var sub: String?
    var color: Color = Theme.text

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(Theme.muted)
            Text(value).font(.title3.bold()).monospacedDigit().foregroundStyle(color).minimumScaleFactor(0.6).lineLimit(1)
            if let sub { Text(sub).font(.caption2).foregroundStyle(Theme.faint) }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.surface2)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct SectionTitle: View {
    let text: String
    var trailing: String?
    init(_ text: String, trailing: String? = nil) { self.text = text; self.trailing = trailing }
    var body: some View {
        HStack {
            Text(text).font(.headline).foregroundStyle(Theme.text)
            Spacer()
            if let trailing { Text(trailing).font(.caption).foregroundStyle(Theme.faint) }
        }
    }
}

struct StatusBadge: View {
    let status: String
    var body: some View {
        let active = ["active", "running", "holding"].contains(status)
        Badge(text: status.uppercased(),
              color: active ? Theme.gain : (status == "stopped" ? Theme.loss : Theme.muted),
              background: active ? Color(hex: 0x0D2A18) : Theme.surface2)
    }
}

struct EmptyState: View {
    let icon: String
    let text: String
    var body: some View {
        VStack(spacing: 8) {
            Image(systemName: icon).font(.title2).foregroundStyle(Theme.faint)
            Text(text).font(.subheadline).foregroundStyle(Theme.muted).multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 20)
    }
}

/// Grey placeholder blocks while a section loads.
struct SkeletonRows: View {
    var count = 3
    var height: CGFloat = 44
    @State private var dim = false
    var body: some View {
        VStack(spacing: 8) {
            ForEach(0..<count, id: \.self) { _ in
                RoundedRectangle(cornerRadius: 10).fill(Theme.surface2).frame(height: height)
            }
        }
        .opacity(dim ? 0.45 : 1)
        .onAppear { withAnimation(.easeInOut(duration: 0.9).repeatForever()) { dim = true } }
        .accessibilityLabel("Loading")
    }
}

/// Simple wrapping chip layout.
struct FlowChips: View {
    let items: [String]
    var body: some View {
        ViewThatFits {
            HStack { chips }
            VStack(alignment: .leading) {
                ForEach(Array(stride(from: 0, to: items.count, by: 2)), id: \.self) { start in
                    HStack { ForEach(items[start..<min(start + 2, items.count)], id: \.self) { Badge(text: $0) } }
                }
            }
        }
    }
    private var chips: some View { ForEach(items, id: \.self) { Badge(text: $0) } }
}

/// Model drivers as chips: "12-mo momentum +".
struct DriverChips: View {
    let drivers: [Driver]
    var body: some View {
        HStack(spacing: 6) {
            ForEach(drivers.prefix(3), id: \.self) { d in
                let up = d.effect != "-"
                Badge(text: "\(Labels.factor(d.factor)) \(up ? "+" : "−")",
                      color: up ? Theme.gain : Theme.loss,
                      background: up ? Color(hex: 0x0D2A18) : Theme.redSoft)
            }
        }
    }
}

enum Labels {
    /// Plain-English names for the model's features.
    static func factor(_ f: String) -> String {
        let map: [String: String] = [
            "mom_12_1": "12-mo momentum", "mom_6_1": "6-mo momentum", "rev_1m": "1-mo reversal", "rev_1w": "1-wk reversal",
            "high_52w": "near 52-wk high", "vol_60": "volatility", "idio_vol_60": "idiosyncratic vol", "beta_252": "beta",
            "max_ret_21": "lottery-like jumps", "amihud_21": "illiquidity", "log_dollar_vol_21": "trading volume",
            "dist_ma200": "vs 200-day avg", "volume_trend": "volume trend",
            "r_1": "1-day return", "r_7": "1-wk return", "r_14": "2-wk return", "r_28": "4-wk return",
            "vol_14": "2-wk vol", "vol_30": "30-day vol", "volume_z_7": "volume surge", "dist_high_30": "near 30-day high",
            "btc_beta_60": "BTC beta", "btc_r_7": "BTC 1-wk", "btc_r_28": "BTC 4-wk",
        ]
        return map[f] ?? f.replacingOccurrences(of: "_", with: " ")
    }

    static func model(_ name: String) -> String {
        let map = ["gbm": "Gradient boosting", "lightgbm": "LightGBM", "xgboost": "XGBoost", "random_forest": "Random forest",
                   "ridge": "Ridge regression", "mlp": "Neural net", "torch_mlp": "Neural net (PyTorch)", "ensemble": "Ensemble",
                   "factor_rules": "Factor rules", "ml_ensemble": "ML ensemble"]
        return map[name] ?? name
    }
}

/// A line chart over dated points; red line, no decoration.
struct LineChartView: View {
    struct Series: Identifiable {
        let name: String
        let color: Color
        let points: [(Date, Double)]
        var id: String { name }
    }
    let series: [Series]
    var height: CGFloat = 200
    var showLegend = true

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Chart {
                ForEach(series) { s in
                    ForEach(Array(s.points.enumerated()), id: \.offset) { _, p in
                        LineMark(x: .value("Time", p.0), y: .value("Value", p.1), series: .value("Series", s.name))
                            .foregroundStyle(s.color)
                            .interpolationMethod(.linear)
                    }
                }
            }
            .chartYScale(domain: .automatic(includesZero: false))
            .chartXAxis {
                AxisMarks(values: .automatic(desiredCount: 4)) { _ in
                    AxisValueLabel().foregroundStyle(Theme.faint)
                }
            }
            .chartYAxis {
                AxisMarks(position: .trailing, values: .automatic(desiredCount: 4)) { _ in
                    AxisGridLine().foregroundStyle(Theme.border)
                    AxisValueLabel().foregroundStyle(Theme.faint)
                }
            }
            .frame(height: height)
            if showLegend && series.count > 1 {
                HStack(spacing: 14) {
                    ForEach(series) { s in
                        Label(s.name, systemImage: "circle.fill").foregroundStyle(s.color)
                    }
                }
                .font(.caption)
            }
        }
    }

    static func points<T>(_ items: [T], date: (T) -> String, value: (T) -> Double?) -> [(Date, Double)] {
        items.compactMap { item in
            guard let d = Dates.parse(date(item)), let v = value(item), v.isFinite else { return nil }
            return (d, v)
        }
    }
}

/// One order in an activity list.
struct OrderRow: View {
    let order: TradeOrder
    var showStrategy = true

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(order.side.uppercased()).bold().foregroundStyle(order.side == "buy" ? Theme.gain : Theme.loss)
                Text(order.symbol).bold().foregroundStyle(Theme.text)
                if let q = order.qty { Text(Format.qty(q)).foregroundStyle(Theme.muted) }
                if let p = order.price { Text("@ \(Format.price(p))").foregroundStyle(Theme.muted) }
                Spacer()
                Text(order.status).font(.caption).foregroundStyle(order.status == "rejected" || order.status == "error" ? Theme.loss : Theme.muted)
            }
            .font(.subheadline)
            .monospacedDigit()
            HStack {
                if showStrategy, let s = order.strategy?.name { Badge(text: s, color: Theme.muted, background: Theme.surface2) }
                if let reason = order.reason {
                    Text(reason).font(.caption).foregroundStyle(Theme.faint).lineLimit(2)
                }
                Spacer()
                Text(Format.dateTime(order.createdAt)).font(.caption2).foregroundStyle(Theme.faint)
            }
        }
        .padding(12)
        .background(Theme.surface)
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

/// Small helper to run an async action with busy/error state.
@MainActor
func runAction(_ busy: Binding<Bool>, _ errorText: Binding<String?>, _ action: @escaping () async throws -> Void) {
    Task {
        busy.wrappedValue = true
        errorText.wrappedValue = nil
        do { try await action() } catch { errorText.wrappedValue = error.localizedDescription }
        busy.wrappedValue = false
    }
}
