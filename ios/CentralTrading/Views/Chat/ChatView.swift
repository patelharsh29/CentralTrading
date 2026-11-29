import SwiftUI

struct ChatListView: View {
    @State private var conversations: [Conversation] = []
    @State private var usage: ChatUsage?
    @State private var path: [Conversation?] = []

    var body: some View {
        NavigationStack(path: $path) {
            List {
                Section {
                    Button {
                        path.append(nil)
                    } label: {
                        Label("New chat", systemImage: "square.and.pencil").foregroundStyle(Theme.red)
                    }
                }
                Section("Recent") {
                    ForEach(conversations) { c in
                        NavigationLink(value: Optional(c)) {
                            Text(c.title).lineLimit(1)
                        }
                    }
                    .onDelete { indexes in
                        let ids = indexes.map { conversations[$0].id }
                        conversations.remove(atOffsets: indexes)
                        Task { for id in ids { try? await APIClient.shared.perform("DELETE", "/chat/conversations/\(id)") } }
                    }
                }
                if let usage {
                    Text("\(usage.used)\(usage.limit.map { " / \($0)" } ?? "") messages today")
                        .font(.caption).foregroundStyle(Theme.faint)
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.bg)
            .navigationTitle("Chat")
            .navigationDestination(for: Conversation?.self) { conv in
                ChatView(conversation: conv)
            }
            .task { await load() }
            .refreshable { await load() }
            .onChange(of: path) { _, newValue in if newValue.isEmpty { Task { await load() } } }
        }
    }

    private func load() async {
        conversations = (try? await APIClient.shared.get("/chat/conversations")) ?? conversations
        usage = try? await APIClient.shared.get("/chat/usage")
    }
}

struct ChatView: View {
    let conversation: Conversation?
    @State private var conversationId: String?
    @State private var messages: [ChatMessage] = []
    @State private var draft = ""
    @State private var streaming = false
    @State private var error: String?

    private let suggestions = [
        "What's the news-driven picture for $NVDA this week?",
        "Explain volatility targeting simply",
        "Write a Swift function that computes max drawdown",
    ]

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 12) {
                        if messages.isEmpty {
                            VStack(spacing: 10) {
                                Text("How can I help?").font(.title2.bold()).foregroundStyle(Theme.text)
                                Text("Code, writing, research, or markets. Mention $AAPL or BTC/USD for live prices and news sentiment.")
                                    .font(.subheadline).foregroundStyle(Theme.muted).multilineTextAlignment(.center)
                                ForEach(suggestions, id: \.self) { s in
                                    Button(s) { Task { await send(s) } }
                                        .font(.subheadline).buttonStyle(SecondaryButtonStyle())
                                }
                            }
                            .padding(.top, 40)
                        }
                        ForEach(messages) { m in
                            MessageBubble(message: m).id(m.id)
                        }
                    }
                    .padding()
                }
                .onChange(of: messages) { _, newValue in
                    if let last = newValue.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
            if let error { ErrorBanner(message: error).padding(.horizontal) }
            HStack(alignment: .bottom, spacing: 10) {
                TextField("Message Central Trading…", text: $draft, axis: .vertical)
                    .lineLimit(1...6)
                    .fieldStyle()
                Button {
                    Task { await send(draft) }
                } label: {
                    Image(systemName: streaming ? "ellipsis" : "arrow.up")
                        .font(.system(size: 17, weight: .bold))
                        .frame(width: 44, height: 44)
                        .background(Theme.red)
                        .foregroundStyle(.white)
                        .clipShape(Circle())
                }
                .disabled(streaming || draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding()
            .background(Theme.surface)
        }
        .background(Theme.bg)
        .navigationTitle(conversation?.title ?? "New chat")
        .navigationBarTitleDisplayMode(.inline)
        .task {
            conversationId = conversation?.id
            if let id = conversation?.id {
                messages = (try? await APIClient.shared.get("/chat/conversations/\(id)")) ?? []
            }
        }
    }

    private func send(_ text: String) async {
        let content = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty, !streaming else { return }
        draft = ""
        error = nil
        streaming = true
        defer { streaming = false }
        do {
            if conversationId == nil {
                let conv: Conversation = try await APIClient.shared.send("POST", "/chat/conversations")
                conversationId = conv.id
            }
            let now = ISO8601DateFormatter().string(from: Date())
            messages.append(ChatMessage(id: "u-\(now)", role: "user", content: content, createdAt: now))
            messages.append(ChatMessage(id: "a-\(now)", role: "assistant", content: "", createdAt: now))
            try await APIClient.shared.stream("/chat/conversations/\(conversationId!)/messages", body: ["content": content]) { delta in
                messages[messages.count - 1].content += delta
            }
        } catch {
            self.error = error.localizedDescription
            if messages.last?.role == "assistant", messages.last?.content.isEmpty == true { messages.removeLast() }
        }
    }
}

struct MessageBubble: View {
    let message: ChatMessage

    var body: some View {
        HStack {
            if message.role == "user" { Spacer(minLength: 40) }
            Group {
                if message.content.isEmpty {
                    ProgressView().tint(Theme.muted)
                } else {
                    Text(markdown(message.content))
                        .textSelection(.enabled)
                }
            }
            .font(.body)
            .foregroundStyle(Theme.text)
            .padding(12)
            .background(message.role == "user" ? Theme.redSoft : Theme.surface2)
            .clipShape(RoundedRectangle(cornerRadius: 14))
            if message.role == "assistant" { Spacer(minLength: 40) }
        }
    }

    /// Inline Markdown (bold, italics, code, links) with line breaks preserved.
    private func markdown(_ text: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return (try? AttributedString(markdown: text, options: options)) ?? AttributedString(text)
    }
}
