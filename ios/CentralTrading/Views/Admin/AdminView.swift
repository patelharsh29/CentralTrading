import SwiftUI

/// Master-only: set VIP performance-fee rates and halt trading per user.
struct AdminView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var users: [User] = []
    @State private var drafts: [String: String] = [:]
    @State private var error: String?

    private var defaultFee: Double { auth.config?.defaultPerformanceFeePct ?? 5 }

    var body: some View {
        NavigationStack {
            List {
                if let error { Text(error).foregroundStyle(Theme.redBright) }
                Section {
                    ForEach(users) { u in
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                VStack(alignment: .leading) {
                                    Text(u.displayName).font(.headline)
                                    Text(u.email).font(.caption).foregroundStyle(Theme.muted)
                                }
                                Spacer()
                                Badge(text: u.tier.uppercased())
                                if u.isVip { Badge(text: "VIP", color: Theme.gain, background: Color(hex: 0x0D2A18)) }
                            }
                            if !u.isMaster {
                                HStack {
                                    Text("Fee \(Format.num(u.feePct, digits: 2))%").font(.subheadline)
                                    TextField("VIP %", text: Binding(get: { drafts[u.id] ?? "" }, set: { drafts[u.id] = $0 }))
                                        .keyboardType(.decimalPad).frame(width: 70).textFieldStyle(.roundedBorder)
                                    Button("Set") { setFee(u, Double(drafts[u.id] ?? "")) }.buttonStyle(.borderless)
                                    if u.isVip { Button("Reset") { setFee(u, nil) }.buttonStyle(.borderless) }
                                    Spacer()
                                    Button(u.tradingHalted ? "Resume" : "Halt") { toggleHalt(u) }
                                        .buttonStyle(.borderless)
                                        .foregroundStyle(u.tradingHalted ? Theme.gain : Theme.redBright)
                                }
                            }
                        }
                        .padding(.vertical, 4)
                    }
                } header: {
                    Text("\(users.count) users · default fee \(Format.num(defaultFee, digits: 1))%")
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
            .navigationTitle("Admin")
            .task { await load() }
            .refreshable { await load() }
        }
    }

    private func load() async {
        do { users = try await APIClient.shared.get("/admin/users") } catch { self.error = error.localizedDescription }
    }

    private func setFee(_ user: User, _ value: Double?) {
        Task {
            do {
                let body: [String: Any] = ["fee_pct": value.map { $0 as Any } ?? NSNull()]
                let updated: User = try await APIClient.shared.send("PUT", "/admin/users/\(user.id)/fee", body: body)
                replace(updated)
                drafts[user.id] = nil
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func toggleHalt(_ user: User) {
        Task {
            do {
                let updated: User = try await APIClient.shared.send("PUT", "/admin/users/\(user.id)/halt?halted=\(!user.tradingHalted)")
                replace(updated)
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func replace(_ updated: User) {
        if let i = users.firstIndex(where: { $0.id == updated.id }) { users[i] = updated }
    }
}
