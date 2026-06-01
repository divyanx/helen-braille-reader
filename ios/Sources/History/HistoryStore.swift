import SwiftUI

struct ScanRecord: Codable, Identifiable, Hashable {
    let id: UUID
    let date: Date
    let text: String          // best/cleaned text shown to the user
    let rawText: String
    let engine: String
    let confidence: Double
    let readable: Bool
    let imageData: Data?       // small thumbnail JPEG

    var image: UIImage? { imageData.flatMap(UIImage.init(data:)) }

    func hash(into hasher: inout Hasher) { hasher.combine(id) }
    static func == (lhs: ScanRecord, rhs: ScanRecord) -> Bool { lhs.id == rhs.id }
}

/// Persists scan history to a JSON file in the app's documents directory.
@MainActor
final class HistoryStore: ObservableObject {
    @Published private(set) var records: [ScanRecord] = []

    private let url: URL = {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return dir.appendingPathComponent("history.json")
    }()

    init() { load() }

    func add(text: String, rawText: String, engine: String, confidence: Double,
             readable: Bool, image: UIImage?) {
        let thumb = image?.thumbnail(maxDimension: 600)?.jpegData(compressionQuality: 0.6)
        let record = ScanRecord(id: UUID(), date: Date(), text: text, rawText: rawText,
                                engine: engine, confidence: confidence, readable: readable,
                                imageData: thumb)
        records.insert(record, at: 0)
        if records.count > 100 { records = Array(records.prefix(100)) }
        save()
    }

    func delete(_ record: ScanRecord) {
        records.removeAll { $0.id == record.id }
        save()
    }

    func clear() { records = []; save() }

    private func load() {
        guard let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([ScanRecord].self, from: data) else { return }
        records = decoded
    }

    private func save() {
        if let data = try? JSONEncoder().encode(records) {
            try? data.write(to: url, options: .atomic)
        }
    }
}

extension UIImage {
    func thumbnail(maxDimension: CGFloat) -> UIImage? {
        let scale = min(1, maxDimension / max(size.width, size.height))
        let newSize = CGSize(width: size.width * scale, height: size.height * scale)
        let renderer = UIGraphicsImageRenderer(size: newSize)
        return renderer.image { _ in draw(in: CGRect(origin: .zero, size: newSize)) }
    }
}
