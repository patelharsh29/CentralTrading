import SwiftUI

struct ChatView: View {
    @State private var messages: [ChatMessage] = [
        ChatMessage(role: .assistant, content: "Hey! Ask me anything — coding help, writing, or trading ideas.")
    ]
    @State private var draft = ""

    var body: some View {
        NavigationView {
            VStack {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(messages) { message in
                            HStack {
                                if message.role == .assistant { Spacer(minLength: 0) }
                                Text(message.content)
                                    .padding(10)
                                    .background(message.role == .user ? Color.blue.opacity(0.15) : Color.gray.opacity(0.15))
                                    .cornerRadius(10)
                                if message.role == .user { Spacer(minLength: 0) }
                            }
                        }
                    }
                    .padding()
                }

                HStack {
                    TextField("Message Central Trading...", text: $draft)
                        .textFieldStyle(.roundedBorder)
                    Button("Send") { sendMessage() }
                        .disabled(draft.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                .padding()
            }
            .navigationTitle("Chat")
        }
    }

    private func sendMessage() {
        let userMessage = ChatMessage(role: .user, content: draft)
        messages.append(userMessage)
        let sentText = draft
        draft = ""

        APIService.shared.sendChatMessage(sentText) { reply in
            messages.append(reply)
        }
    }
}

#Preview {
    ChatView()
}
