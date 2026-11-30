import SwiftUI

/// Talk to a running practice strategy or auto-trader. Replies may carry a
/// proposal; nothing changes until the user taps Apply (the backend only
/// changes a strategy in `/strategy-chat/proposals/{id}/apply`).
struct StrategyChatView: View {
    let targetType: String  // practice | auto
    let targetId: String
    /// Called after a proposal is applied so the parent screen reloads.
    var onApplied: () async -> Void = {}

    @State private var messages: [StrategyChatMessage] = []
    @State private var draft = ""
    @State private var sending = false
    @State private var loaded = false
    @State private var error: String?

    private let suggestions = ["Sell half if it drops 5%", "Pause until next week", "Why did you buy this?"]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionTitle("Strategy chat")
            Text("Ask a question or ask for a change. Changes are only made when you tap Apply.")
                .font(.caption).foregroundStyle(Theme.muted)
            if !loaded {
                SkeletonRows(count: 2)
            } else if messages.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(suggestions, id: \.self) { s in
                        Button(s) { Task { await send(s) } }
                            .font(.subheadline)
                            .padding(.horizontal, 12).padding(.vertical, 8)
                            .background(Theme.surface2)
                            .foregroundStyle(Theme.text)
                            .clipShape(Capsule())
                    }
                }
            }
            ForEach(messages) { m in
                VStack(alignment: .leading, spacing: 6) {
                    StrategyBubble(message: m)
                    if let p = m.proposal {
                        ProposalCard(proposal: p, onApply: { await apply(p) }, onDismiss: { await dismiss(p) })
                    }
                }
            }
            if sending { ProgressView().tint(Theme.muted) }
            if let error { ErrorBanner(message: error) }
            HStack(alignment: .bottom, spacing: 8) {
                TextField("Tell it what to change…", text: $draft, axis: .vertical)
                    .lineLimit(1...4)
                    .fieldStyle()
                    .accessibilityLabel("Message to this strategy")
                Button {
                    Task { await send(draft) }
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 16, weight: .bold))
                        .frame(width: 42, height: 42)
                        .background(Theme.red)
                        .foregroundStyle(.white)
                        .clipShape(Circle())
                }
                .accessibilityLabel("Send")
                .disabled(sending || draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .card()
        .task(id: targetId) { await load() }
    }

    private var base: String { "/strategy-chat/\(targetType)/\(targetId)/messages" }

    private func load() async {
        do {
            let h: StrategyChatHistory = try await APIClient.shared.get(base)
            messages = h.messages
        } catch {
            self.error = error.localizedDescription
        }
        loaded = true
    }

    private func send(_ text: String) async {
        let content = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty, !sending else { return }
        draft = ""
        error = nil
        sending = true
        defer { sending = false }
        do {
            let r: StrategyChatReply = try await APIClient.shared.send("POST", base, body: ["content": content])
            messages = r.messages
            // Older backends may not embed the proposal on the message; attach it to the last reply.
            if let p = r.proposal, !messages.contains(where: { $0.proposal?.id == p.id }),
               let i = messages.lastIndex(where: { $0.role == "assistant" }) {
                messages[i].proposal = p
            }
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func apply(_ p: ChatProposal) async {
        error = nil
        do {
            try await APIClient.shared.perform("POST", "/strategy-chat/proposals/\(p.id)/apply")
            await load()
            await onApplied()
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func dismiss(_ p: ChatProposal) async {
        error = nil
        do {
            try await APIClient.shared.perform("POST", "/strategy-chat/proposals/\(p.id)/dismiss")
            await load()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

private struct StrategyBubble: View {
    let message: StrategyChatMessage
    var body: some View {
        HStack {
            if message.role == "user" { Spacer(minLength: 30) }
            Text(message.content)
                .font(.subheadline)
                .foregroundStyle(Theme.text)
                .textSelection(.enabled)
                .padding(10)
                .background(message.role == "user" ? Theme.redSoft : Theme.surface2)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            if message.role != "user" { Spacer(minLength: 30) }
        }
    }
}

struct ProposalCard: View {
    let proposal: ChatProposal
    let onApply: () async -> Void
    let onDismiss: () async -> Void
    @State private var busy = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Proposed change").font(.caption.bold()).foregroundStyle(Theme.redBright)
                Spacer()
                if let s = proposal.status, s != "pending" { Badge(text: s.uppercased(), color: Theme.muted, background: Theme.surface2) }
            }
            if let s = proposal.summary { Text(s).font(.subheadline.bold()).foregroundStyle(Theme.text) }
            ForEach(proposal.changes ?? [], id: \.self) { c in
                Text("• \(c)").font(.caption).foregroundStyle(Theme.muted)
            }
            if (proposal.status ?? "pending") == "pending" {
                HStack {
                    Button("Apply") { Task { busy = true; await onApply(); busy = false } }
                        .buttonStyle(PrimaryButtonStyle(enabled: !busy))
                    Button("Dismiss") { Task { busy = true; await onDismiss(); busy = false } }
                        .buttonStyle(SecondaryButtonStyle())
                }
                .disabled(busy)
            }
        }
        .padding(12)
        .background(Theme.bg)
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.red.opacity(0.6)))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}

/// Sheet wrapper for "Talk to it".
struct StrategyChatSheet: View {
    let title: String
    let targetType: String
    let targetId: String
    var onApplied: () async -> Void = {}
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView {
                StrategyChatView(targetType: targetType, targetId: targetId, onApplied: onApplied).padding()
            }
            .background(Theme.bg)
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button("Done") { dismiss() } } }
        }
    }
}
