import SwiftUI

/// Central Trading's black-and-red palette. Mirrors the CSS variables in
/// web/src/styles.css so both apps look like one product.
enum Theme {
    static let bg = Color(hex: 0x0A0A0B)
    static let surface = Color(hex: 0x131316)
    static let surface2 = Color(hex: 0x1B1B20)
    static let border = Color(hex: 0x2A2A30)
    static let text = Color(hex: 0xF4F4F5)
    static let muted = Color(hex: 0xA1A1AA)
    static let faint = Color(hex: 0x6B6B73)
    static let red = Color(hex: 0xE11D2E)
    static let redBright = Color(hex: 0xFF4D5E)
    static let redSoft = Color(hex: 0x2A0B10)
    static let gain = Color(hex: 0x22C55E)
    static let loss = Color(hex: 0xF87171)
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255)
    }
}

struct PrimaryButtonStyle: ButtonStyle {
    var enabled = true
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 16, weight: .semibold))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(configuration.isPressed ? Color(hex: 0xC81424) : Theme.red)
            .foregroundStyle(.white)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .opacity(enabled ? 1 : 0.5)
    }
}

struct SecondaryButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 16, weight: .semibold))
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(configuration.isPressed ? Theme.surface2 : Theme.surface)
            .foregroundStyle(Theme.text)
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))
            .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

struct CardModifier: ViewModifier {
    var highlighted = false
    func body(content: Content) -> some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.surface)
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(highlighted ? Theme.red : Theme.border, lineWidth: highlighted ? 2 : 1))
            .clipShape(RoundedRectangle(cornerRadius: 14))
    }
}

extension View {
    func card(highlighted: Bool = false) -> some View { modifier(CardModifier(highlighted: highlighted)) }

    /// Dark text-field styling used across forms.
    func fieldStyle() -> some View {
        self.padding(12)
            .background(Theme.bg)
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.border))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .foregroundStyle(Theme.text)
    }
}

struct Badge: View {
    let text: String
    var color: Color = Theme.redBright
    var background: Color = Theme.redSoft
    var body: some View {
        Text(text)
            .font(.system(size: 11, weight: .semibold))
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(background)
            .foregroundStyle(color)
            .clipShape(Capsule())
    }
}

struct ErrorBanner: View {
    let message: String
    var body: some View {
        Text(message)
            .font(.subheadline)
            .foregroundStyle(Theme.redBright)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.redSoft)
            .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct LogoMark: View {
    var size: CGFloat = 56
    var body: some View {
        Image(systemName: "chart.line.uptrend.xyaxis")
            .font(.system(size: size * 0.5, weight: .bold))
            .foregroundStyle(Theme.red)
            .frame(width: size, height: size)
            .background(Theme.surface2)
            .clipShape(RoundedRectangle(cornerRadius: size * 0.22))
    }
}

enum Format {
    static func money(_ x: Double) -> String { x.formatted(.currency(code: "USD").precision(.fractionLength(2))) }
    static func pct(_ x: Double, digits: Int = 1) -> String { (x).formatted(.percent.precision(.fractionLength(digits))) }
    static func num(_ x: Double, digits: Int = 2) -> String { x.formatted(.number.precision(.fractionLength(digits))) }
}
