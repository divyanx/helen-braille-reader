import Foundation
import UIKit

struct Cell: Decodable, Hashable {
    let bbox: [Double]
    let dots: String
    let char: String
}

struct RecognizeResponse: Decodable, Hashable {
    let text: String
    let cells: [Cell]
    let lines: Int
    let engine: String
    let confidence: Double
    let orientation: Int?
    let corrected: String?
    let note: String?

    /// Best text to read aloud: the LLM-cleaned version if available, else raw.
    var bestText: String {
        if let c = corrected, !c.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return c
        }
        return text
    }
}

enum RecognitionError: LocalizedError {
    case encodingFailed
    case badStatus(Int, String)

    var errorDescription: String? {
        switch self {
        case .encodingFailed: return "Could not encode the image."
        case let .badStatus(code, body): return "Server error \(code): \(body)"
        }
    }
}

/// Talks to the shared FastAPI backend. Stateless: one image in, recognized text out.
struct RecognitionService {
    /// Always use the user-configured backend (Settings) so device + Simulator agree.
    var baseURL: URL { AppConfig.shared.backendURL }

    func recognize(_ image: UIImage) async throws -> RecognizeResponse {
        try await post(path: "recognize", field: "image", images: [image])
    }

    /// Multi-frame consensus recognition from a burst.
    func recognizeMulti(_ images: [UIImage]) async throws -> RecognizeResponse {
        guard images.count > 1 else { return try await recognize(images.first ?? UIImage()) }
        return try await post(path: "recognize_multi", field: "images", images: images)
    }

    private func post(path: String, field: String, images: [UIImage]) async throws -> RecognizeResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 90

        var body = Data()
        for (i, image) in images.enumerated() {
            guard let jpeg = image.jpegData(compressionQuality: 0.9) else {
                throw RecognitionError.encodingFailed
            }
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(field)\"; filename=\"f\(i).jpg\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
            body.append(jpeg)
            body.append("\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        request.httpBody = body

        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw RecognitionError.badStatus(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
        return try JSONDecoder().decode(RecognizeResponse.self, from: data)
    }
}
