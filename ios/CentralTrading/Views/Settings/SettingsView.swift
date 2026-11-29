import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var auth: AuthStore
    @State private var name = ""
    @State private var server = APIClient.shared.baseURL
    @State private var connections: [BrokerConnection] = []
    @State private var apiKey = ""
    @State private var apiSecret = ""
    @State private var paperKeys = true
    @State private var links: [BankLink] = []
    @State private var transfers: [Transfer] = []
    @State private var amount = "1000"
    @State private var fees: FeeInfo?
    @State private var message: String?
    @State private var error: String?

    var body: some View {
        NavigationStack {
            Form {
                if let message { Text(message).foregroundStyle(Theme.gain) }
                if let error { Text(error).foregroundStyle(Theme.redBright) }

                Section("Profile") {
                    LabeledContent("Email", value: auth.user?.email ?? "")
                    TextField("Display name", text: $name)
                    Button("Save name") { act("Saved.") { try await auth.updateName(name) } }
                }

                Section {
                    ForEach(connections) { c in
                        HStack {
                            Text(c.label)
                            Spacer()
                            Button("Disconnect", role: .destructive) {
                                act("Disconnected.") { try await APIClient.shared.perform("DELETE", "/brokers/connections/\(c.id)") }
                            }
                        }
                    }
                    TextField("Alpaca API key", text: $apiKey).textInputAutocapitalization(.never).autocorrectionDisabled()
                    SecureField("Alpaca API secret", text: $apiSecret)
                    Toggle("Paper trading keys", isOn: $paperKeys)
                    Button("Connect broker") {
                        act("Broker connected.") {
                            try await APIClient.shared.perform("POST", "/brokers/connections",
                                                               body: ["provider": "alpaca", "api_key": apiKey, "api_secret": apiSecret, "paper": paperKeys])
                            apiKey = ""
                            apiSecret = ""
                        }
                    }
                    .disabled(apiKey.isEmpty || apiSecret.isEmpty)
                } header: {
                    Text("Brokerage account")
                } footer: {
                    Text("Central Trading never holds your money. Orders go to your own broker; without a connection you trade in a built-in paper account.")
                }

                Section("Bank account") {
                    if auth.flags?.bankLinking != true {
                        Text("Deposits and withdrawals are coming soon.").foregroundStyle(Theme.muted)
                    } else if links.isEmpty {
                        Button("Link a bank") {
                            act("Bank linked.") {
                                let token: LinkToken = try await APIClient.shared.send("POST", "/banking/link-token")
                                // With Plaid, present Plaid Link using this token and send back its public_token.
                                try await APIClient.shared.perform("POST", "/banking/links", body: ["public_token": token.linkToken])
                            }
                        }
                    } else {
                        Text("\(links[0].institution) ••••\(links[0].mask)")
                        TextField("Amount", text: $amount).keyboardType(.decimalPad)
                        HStack {
                            Button("Deposit") { transfer("deposit") }.buttonStyle(.borderless)
                            Spacer()
                            Button("Withdraw") { transfer("withdraw") }.buttonStyle(.borderless)
                        }
                        ForEach(transfers.prefix(5)) { t in
                            HStack {
                                Text(t.direction.capitalized)
                                Spacer()
                                Text(Format.money(t.amount))
                                Text(t.status).foregroundStyle(Theme.muted)
                            }
                            .font(.caption)
                        }
                    }
                }

                if let fees {
                    Section("Performance fee") {
                        LabeledContent("Rate", value: "\(Format.num(fees.ratePct, digits: 2))%")
                        LabeledContent("Preview", value: Format.money(fees.previewFee))
                        Text(fees.note).font(.caption).foregroundStyle(Theme.muted)
                    }
                }

                Section {
                    TextField("API server", text: $server)
                        .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                    Button("Save server") {
                        APIClient.shared.baseURL = server
                        Task { await auth.bootstrap() }
                    }
                } header: {
                    Text("Server")
                } footer: {
                    Text("Simulator: http://localhost:8000. On a real iPhone use your Mac's LAN address, e.g. http://192.168.1.20:8000.")
                }

                Section {
                    Button("Sign out", role: .destructive) { auth.signOut() }
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
            .navigationTitle("Settings")
            .task {
                name = auth.user?.displayName ?? ""
                await load()
            }
        }
    }

    private func load() async {
        connections = (try? await APIClient.shared.get("/brokers/connections")) ?? []
        links = (try? await APIClient.shared.get("/banking/links")) ?? []
        transfers = (try? await APIClient.shared.get("/banking/transfers")) ?? []
        fees = try? await APIClient.shared.get("/trading/fees")
    }

    private func transfer(_ direction: String) {
        guard let value = Double(amount), let link = links.first else { return }
        act("\(direction.capitalized) of \(Format.money(value)) complete.") {
            try await APIClient.shared.perform("POST", "/banking/transfers",
                                               body: ["bank_link_id": link.id, "direction": direction, "amount": value])
        }
    }

    private func act(_ success: String, _ action: @escaping () async throws -> Void) {
        Task {
            message = nil
            error = nil
            do {
                try await action()
                message = success
                await load()
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
