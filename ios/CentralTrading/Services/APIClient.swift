import Foundation

enum APIError: LocalizedError {
    case http(Int, String)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .http(_, let message): return message
        case .invalidResponse: return "Unexpected response from the server."
        }
    }

    var status: Int? {
        if case .http(let code, _) = self { return code }
        return nil
    }
}

/// Talks to the Central Trading API (the same backend the website uses).
/// Replaces the old mock APIService: same role, real network calls.
final class APIClient {
    static let shared = APIClient()

    /// Simulator: localhost works. Real device: set your Mac's LAN address
    /// (e.g. http://192.168.1.20:8000) in Settings > Server.
    static let defaultBaseURL = "http://localhost:8000"
    var baseURL: String {
        get { UserDefaults.standard.string(forKey: "apiBaseURL") ?? Self.defaultBaseURL }
        set { UserDefaults.standard.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines), forKey: "apiBaseURL") }
    }

    var token: String? {
        get { KeychainStore.read("token") }
        set { if let newValue { KeychainStore.save(newValue, for: "token") } else { KeychainStore.delete("token") } }
    }

    private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    func url(_ path: String) -> URL? { URL(string: "\(baseURL)/api\(path)") }

    private func makeRequest(_ method: String, _ path: String, body: [String: Any]?) throws -> URLRequest {
        guard let url = url(path) else { throw APIError.http(0, "Invalid server address: \(baseURL)") }
        var req = URLRequest(url: url, timeoutInterval: 180)
        req.httpMethod = method
        if let token { req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization") }
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        return req
    }

    private func check(_ data: Data, _ response: URLResponse) throws {
        guard let http = response as? HTTPURLResponse else { throw APIError.invalidResponse }
        guard (200..<300).contains(http.statusCode) else {
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            let detail: String
            if let text = json?["detail"] as? String {
                detail = text
            } else if let list = json?["detail"] as? [[String: Any]] {
                detail = list.compactMap { $0["msg"] as? String }.joined(separator: ", ")
            } else {
                detail = HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
            }
            throw APIError.http(http.statusCode, detail)
        }
    }

    func send<T: Decodable>(_ method: String, _ path: String, body: [String: Any]? = nil) async throws -> T {
        let (data, response) = try await URLSession.shared.data(for: makeRequest(method, path, body: body))
        try check(data, response)
        return try decoder.decode(T.self, from: data)
    }

    func get<T: Decodable>(_ path: String) async throws -> T { try await send("GET", path) }

    /// For endpoints that return no body (204) or where the body isn't needed.
    func perform(_ method: String, _ path: String, body: [String: Any]? = nil) async throws {
        let (data, response) = try await URLSession.shared.data(for: makeRequest(method, path, body: body))
        try check(data, response)
    }

    /// Decode a payload with the app's snake_case decoder (used for SSE events).
    func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try decoder.decode(T.self, from: data)
    }

    /// Like `send`, but also returns the raw JSON object. Used where a nested
    /// value (a practice `program`) must go back to the server byte-for-byte:
    /// the snake_case decoder would rewrite its keys if we round-tripped it.
    func sendWithRaw<T: Decodable>(_ method: String, _ path: String, body: [String: Any]? = nil) async throws -> (T, [String: Any]) {
        let (data, response) = try await URLSession.shared.data(for: makeRequest(method, path, body: body))
        try check(data, response)
        let raw = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        return (try decoder.decode(T.self, from: data), raw)
    }

    /// GET a Server-Sent Events stream (the live portfolio) and hand each
    /// `data:` payload to `onEvent` until the stream ends or the task is cancelled.
    func events(_ path: String, onEvent: @escaping @MainActor (Data) -> Void) async throws {
        var req = try makeRequest("GET", path, body: nil)
        req.timeoutInterval = 3600
        req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        let (bytes, response) = try await URLSession.shared.bytes(for: req)
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            var data = Data()
            for try await byte in bytes { data.append(byte) }
            try check(data, response)
        }
        for try await line in bytes.lines where line.hasPrefix("data: ") {
            try Task.checkCancellation()
            await onEvent(Data(line.dropFirst(6).utf8))
        }
    }

    /// POST and consume a Server-Sent Events stream (chat replies).
    func stream(_ path: String, body: [String: Any], onDelta: @escaping @MainActor (String) -> Void) async throws {
        let (bytes, response) = try await URLSession.shared.bytes(for: makeRequest("POST", path, body: body))
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            var data = Data()
            for try await byte in bytes { data.append(byte) }
            try check(data, response)
        }
        for try await line in bytes.lines where line.hasPrefix("data: ") {
            guard let json = try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any],
                  json["type"] as? String == "delta", let text = json["text"] as? String else { continue }
            await onDelta(text)
        }
    }
}
