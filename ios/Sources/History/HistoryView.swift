import SwiftUI

struct HistoryView: View {
    @EnvironmentObject private var history: HistoryStore
    @ObservedObject var speech: SpeechManager

    var body: some View {
        NavigationStack {
            Group {
                if history.records.isEmpty {
                    ContentUnavailableView("No scans yet",
                        systemImage: "clock.arrow.circlepath",
                        description: Text("Your recognized Braille scans will appear here."))
                } else {
                    List {
                        ForEach(history.records) { record in
                            NavigationLink(value: record) { row(record) }
                        }
                        .onDelete { idx in idx.map { history.records[$0] }.forEach(history.delete) }
                    }
                }
            }
            .navigationTitle("History")
            .navigationDestination(for: ScanRecord.self) { record in
                ResultView(result: record.asResponse, image: record.image,
                           fromHistory: true, speech: speech)
            }
            .toolbar {
                if !history.records.isEmpty {
                    Button(role: .destructive) { history.clear() } label: {
                        Image(systemName: "trash").accessibilityLabel("Clear history")
                    }
                }
            }
        }
    }

    private func row(_ record: ScanRecord) -> some View {
        HStack(spacing: 12) {
            if let img = record.image {
                Image(uiImage: img).resizable().scaledToFill()
                    .frame(width: 54, height: 54).clipShape(RoundedRectangle(cornerRadius: 8))
            } else {
                Image(systemName: "doc.text").frame(width: 54, height: 54)
                    .background(Color(.tertiarySystemFill)).clipShape(RoundedRectangle(cornerRadius: 8))
            }
            VStack(alignment: .leading, spacing: 4) {
                Text(record.readable ? record.text : "Not clearly readable")
                    .font(.subheadline).lineLimit(2)
                    .foregroundStyle(record.readable ? .primary : .secondary)
                Text(record.date.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(record.readable ? record.text : "Not clearly readable"), \(record.date.formatted())")
    }
}

extension ScanRecord {
    /// Adapt a stored record back into a RecognizeResponse for ResultView.
    var asResponse: RecognizeResponse {
        RecognizeResponse(text: readable ? text : rawText, cells: [], lines: 1,
                          engine: engine, confidence: confidence, orientation: 0,
                          corrected: readable ? text : nil, note: nil)
    }
}
