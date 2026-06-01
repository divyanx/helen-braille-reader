import Foundation

struct ChatTurn: Codable {
    let role: String   // "user" | "assistant"
    let content: String
}

struct ChatService {
    var baseURL: URL { AppConfig.shared.backendURL }

    struct Cleaned { let corrected: String; let readable: Bool }

    /// Light LLM cleanup + comprehensibility judgement. Falls back to readable.
    func correct(_ text: String) async -> Cleaned {
        guard text.count > 1 else { return Cleaned(corrected: text, readable: false) }
        var request = URLRequest(url: baseURL.appendingPathComponent("correct"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 25
        struct Body: Encodable { let text: String }
        struct Reply: Decodable { let corrected: String; let readable: Bool }
        request.httpBody = try? JSONEncoder().encode(Body(text: text))
        guard let (data, _) = try? await URLSession.shared.data(for: request),
              let reply = try? JSONDecoder().decode(Reply.self, from: data) else {
            return Cleaned(corrected: text, readable: true)
        }
        return Cleaned(corrected: reply.corrected, readable: reply.readable)
    }

    func ask(question: String, docText: String, history: [ChatTurn]) async throws -> String {
        var request = URLRequest(url: baseURL.appendingPathComponent("chat"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 60

        struct Body: Encodable {
            let question: String
            let doc_text: String
            let history: [ChatTurn]
        }
        struct Reply: Decodable { let answer: String; let configured: Bool }

        request.httpBody = try JSONEncoder().encode(
            Body(question: question, doc_text: docText, history: history))

        let (data, _) = try await URLSession.shared.data(for: request)
        return try JSONDecoder().decode(Reply.self, from: data).answer
    }
}
