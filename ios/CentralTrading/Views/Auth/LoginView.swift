import SwiftUI

struct WelcomeView: View {
    var body: some View {
        NavigationStack {
            VStack(spacing: 20) {
                Spacer()
                LogoMark(size: 84)
                Text("Central Trading")
                    .font(.system(size: 34, weight: .bold))
                    .foregroundStyle(Theme.text)
                Text("AI chat, news-aware strategies, and automatic risk limits. Start on paper, no money needed.")
                    .font(.subheadline)
                    .foregroundStyle(Theme.muted)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
                Spacer()
                NavigationLink("Create an account") { SignupView() }
                    .buttonStyle(PrimaryButtonStyle())
                NavigationLink("Sign in") { LoginView() }
                    .buttonStyle(SecondaryButtonStyle())
                Text("Trading involves risk. Backtests are hypothetical and not a guarantee of future results.")
                    .font(.caption2)
                    .foregroundStyle(Theme.faint)
                    .multilineTextAlignment(.center)
            }
            .padding(24)
            .background(Theme.bg)
        }
    }
}

struct LoginView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var email = ""
    @State private var password = ""
    @State private var error: String?
    @State private var busy = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Welcome back").font(.largeTitle.bold()).foregroundStyle(Theme.text)
                if let error { ErrorBanner(message: error) }
                TextField("Email", text: $email)
                    .keyboardType(.emailAddress)
                    .textContentType(.emailAddress)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .fieldStyle()
                SecureField("Password", text: $password)
                    .textContentType(.password)
                    .fieldStyle()
                Button(busy ? "Signing in…" : "Sign in") { Task { await submit() } }
                    .buttonStyle(PrimaryButtonStyle(enabled: !busy))
                    .disabled(busy || email.isEmpty || password.isEmpty)
                if auth.flags?.googleAuth == true {
                    Button("Continue with Google") {
                        Task { await run { try await auth.signInWithGoogle() } }
                    }
                    .buttonStyle(SecondaryButtonStyle())
                }
            }
            .padding(24)
        }
        .background(Theme.bg)
    }

    private func submit() async {
        await run { try await auth.login(email: email, password: password) }
    }

    private func run(_ action: () async throws -> Void) async {
        busy = true
        error = nil
        do { try await action() } catch { self.error = error.localizedDescription }
        busy = false
    }
}

/// Step 1: pick a plan. Step 2: account details. Paid plans pay first.
struct SignupView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var tier = "free"
    @State private var step = 1
    @State private var name = ""
    @State private var email = ""
    @State private var password = ""
    @State private var error: String?
    @State private var busy = false

    private var plan: Tier? { auth.tiers.first { $0.id == tier } }
    private var paidEnabled: Bool { auth.flags?.paidSubscriptions ?? false }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Text(step == 1 ? "Choose your plan" : "Create your account").font(.title.bold()).foregroundStyle(Theme.text)
                    Spacer()
                    Text("Step \(step) of 2").font(.caption).foregroundStyle(Theme.muted)
                }
                if let error { ErrorBanner(message: error) }
                if step == 1 {
                    ForEach(auth.tiers) { t in
                        TierCard(tier: t, selected: t.id == tier, locked: t.isPaid && !paidEnabled)
                            .onTapGesture { if !(t.isPaid && !paidEnabled) { tier = t.id } }
                    }
                    Button("Continue with \(plan?.name ?? "Free")") { step = 2 }
                        .buttonStyle(PrimaryButtonStyle())
                } else {
                    HStack {
                        Text("Plan: \(plan?.name ?? "") \(plan.map { $0.isPaid ? "· \(Format.money($0.priceUsd))/mo" : "· Free" } ?? "")")
                            .foregroundStyle(Theme.muted)
                        Spacer()
                        Button("Change") { step = 1 }.font(.subheadline)
                    }
                    .card()
                    TextField("Name", text: $name).textContentType(.name).fieldStyle()
                    TextField("Email", text: $email)
                        .keyboardType(.emailAddress).textContentType(.emailAddress)
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                        .fieldStyle()
                    SecureField("Password (8+ characters)", text: $password).textContentType(.newPassword).fieldStyle()
                    Button(busy ? "Working…" : (plan?.isPaid == true ? "Continue to payment" : "Create free account")) {
                        Task { await submit() }
                    }
                    .buttonStyle(PrimaryButtonStyle(enabled: !busy && password.count >= 8 && !email.isEmpty))
                    .disabled(busy || password.count < 8 || email.isEmpty)
                    if auth.flags?.googleAuth == true {
                        Button("Sign up with Google") { Task { await googleSignup() } }
                            .buttonStyle(SecondaryButtonStyle())
                    }
                    if plan?.isPaid == true {
                        Text("Your account is created as soon as payment succeeds. You can change plans anytime.")
                            .font(.caption).foregroundStyle(Theme.faint)
                    }
                }
            }
            .padding(20)
        }
        .background(Theme.bg)
    }

    private func submit() async {
        busy = true
        error = nil
        do {
            try await auth.signup(email: email, password: password, name: name, tier: tier)
        } catch {
            self.error = error.localizedDescription
        }
        busy = false
    }

    private func googleSignup() async {
        do { try await auth.signInWithGoogle(tier: tier) } catch { self.error = error.localizedDescription }
    }
}

struct TierCard: View {
    let tier: Tier
    var selected = false
    var current = false
    var locked = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(tier.name).font(.headline).foregroundStyle(Theme.text)
                Spacer()
                if current { Badge(text: "CURRENT", color: Theme.gain, background: Color(hex: 0x0D2A18)) }
                else if locked { Badge(text: "COMING SOON", color: Theme.muted, background: Theme.surface2) }
            }
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(tier.isPaid ? Format.money(tier.priceUsd) : "Free").font(.system(size: 28, weight: .bold)).foregroundStyle(Theme.text)
                if tier.isPaid { Text("/mo").foregroundStyle(Theme.muted) }
            }
            Text(tier.tagline).font(.subheadline).foregroundStyle(Theme.muted)
            ForEach(tier.features, id: \.self) { f in
                Label(f, systemImage: "checkmark").font(.footnote).foregroundStyle(Theme.muted)
            }
        }
        .card(highlighted: selected)
        .opacity(locked ? 0.6 : 1)
    }
}
