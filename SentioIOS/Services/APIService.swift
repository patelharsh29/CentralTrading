import Foundation

/// Stands in for the real backend (FastAPI/Go service talking to the LLM
/// and the C++ trading engine). Replace method bodies with real network
/// calls once the backend endpoints exist — signatures are designed to
/// match what those endpoints will return.
final class APIService {
    static let shared = APIService()

    func sendChatMessage(_ text: String, completion: @escaping (ChatMessage) -> Void) {
        // TODO: POST /chat  { "message": text }  -> { "reply": "..." }
        let mockReply = ChatMessage(
            role: .assistant,
            content: "(mock reply) You said: \"\(text)\". Backend not connected yet."
        )
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            completion(mockReply)
        }
    }

    struct StrategyRequest {
        let prompt: String   // natural-language strategy description from the user
    }

    struct StrategyResult {
        let summary: String
        let backtestReturnPercent: Double?
    }

    func submitTradingStrategy(_ request: StrategyRequest, completion: @escaping (StrategyResult) -> Void) {
        // TODO: POST /trading/strategy  -> backend parses prompt via LLM,
        // forwards structured params to the C++ engine, returns backtest result.
        let mockResult = StrategyResult(
            summary: "(mock) Parsed strategy from: \"\(request.prompt)\". Engine not connected yet.",
            backtestReturnPercent: nil
        )
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
            completion(mockResult)
        }
    }
}
