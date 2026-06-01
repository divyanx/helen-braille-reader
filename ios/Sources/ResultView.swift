import SwiftUI

struct ResultView: View {
    let result: RecognizeResponse
    var image: UIImage? = nil
    var fromHistory: Bool = false
    @ObservedObject var speech: SpeechManager
    @EnvironmentObject private var history: HistoryStore

    @StateObject private var voice = VoiceInput()
    @State private var displayText: String = ""
    @State private var isRefining = false
    @State private var readable = true
    @State private var conversation: [ChatTurn] = []
    @State private var thinking = false
    @State private var conversing = false
    @AccessibilityFocusState private var textFocused: Bool
    private let chat = ChatService()

    private var unreadableMessage: String {
        "The content isn't clearly readable. Try even side-lighting, hold steady, and fill the frame with the braille."
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let image, !result.cells.isEmpty {
                    BrailleOverlayView(image: image, cells: result.cells,
                                       orientation: result.orientation ?? 0)
                }
                recognizedCard
                if readable, !displayText.isEmpty { conversationCard; askButton }
            }
            .padding()
        }
        .navigationTitle("Result")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            voice.requestAuth()
            voice.onAutoSubmit = { text in askVoice(text) }
            start()
        }
        .onDisappear { endConversation() }
    }

    /// Narrate aloud only for blind/low-vision use (VoiceOver on, or guidance on).
    private var shouldNarrate: Bool {
        speech.voiceOverOn || AppConfig.shared.guidanceEnabled
    }

    private func start() {
        // Backend already gated obvious noise (empty text + note).
        guard !result.text.isEmpty else {
            readable = false
            displayText = ""
            if shouldNarrate { speech.say(result.note ?? unreadableMessage) }
            saveHistory(text: "", readable: false)
            return
        }
        displayText = result.text
        if fromHistory { return }            // don't re-process / re-speak old scans
        isRefining = true
        Task {
            let cleaned = await chat.correct(result.text)
            await MainActor.run {
                isRefining = false
                readable = cleaned.readable
                displayText = cleaned.corrected
                if cleaned.readable {
                    if speech.voiceOverOn { textFocused = true }
                    else if AppConfig.shared.guidanceEnabled { speech.say(cleaned.corrected) }
                } else if shouldNarrate {
                    speech.say(unreadableMessage)
                }
                saveHistory(text: cleaned.corrected, readable: cleaned.readable)
            }
        }
    }

    private func saveHistory(text: String, readable: Bool) {
        guard !fromHistory else { return }
        history.add(text: text, rawText: result.text, engine: result.engine,
                    confidence: result.confidence, readable: readable, image: image)
    }

    private var recognizedCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Recognized text").font(.headline)
                Spacer()
                if isRefining {
                    HStack(spacing: 6) { ProgressView().controlSize(.small); Text("Improving…").font(.caption) }
                        .foregroundStyle(.secondary).accessibilityLabel("Improving text")
                } else {
                    Text("\(result.cells.count) cells · \(Int(result.confidence * 100))%")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }

            if !readable {
                Label(unreadableMessage, systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline).foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel(unreadableMessage)
            }

            if readable, !displayText.isEmpty {
                Text(displayText)
                    .font(.title3).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel("Recognized text: \(displayText)")
                    .accessibilityFocused($textFocused)
            }

            if !result.text.isEmpty, displayText != result.text || !readable {
                Text("Raw: \(result.text)")
                    .font(.caption).foregroundStyle(.tertiary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel("Raw recognition: \(result.text)")
            }

            if readable, !displayText.isEmpty {
                HStack(spacing: 12) {
                    Button { speech.say(displayText) } label: {
                        Label("Speak", systemImage: "speaker.wave.2.fill")
                            .frame(maxWidth: .infinity, minHeight: 52)
                    }.buttonStyle(.bordered)
                    Button { speech.stop() } label: {
                        Label("Stop", systemImage: "stop.fill")
                            .frame(maxWidth: .infinity, minHeight: 52)
                    }.buttonStyle(.bordered)
                }
            }
        }
        .padding().background(Color(.secondarySystemBackground))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    @ViewBuilder private var conversationCard: some View {
        if !conversation.isEmpty || thinking {
            VStack(alignment: .leading, spacing: 12) {
                Text("Conversation").font(.headline)
                ForEach(Array(conversation.enumerated()), id: \.offset) { _, turn in
                    HStack(alignment: .top) {
                        Image(systemName: turn.role == "user" ? "person.fill" : "sparkles")
                            .foregroundStyle(turn.role == "user" ? .blue : .purple)
                        Text(turn.content).frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityLabel("\(turn.role == "user" ? "You" : "Assistant"): \(turn.content)")
                }
                if thinking { ProgressView().accessibilityLabel("Thinking") }
            }
            .padding().background(Color(.secondarySystemBackground))
            .clipShape(RoundedRectangle(cornerRadius: 16))
        }
    }

    private var statusLine: String {
        if thinking { return "Thinking…" }
        if voice.isListening { return voice.transcript.isEmpty ? "Listening… just speak, it sends when you pause" : voice.transcript }
        if conversing { return "Conversation active" }
        return "Ask anything about this page — it sends when you pause"
    }

    private var askButton: some View {
        VStack(spacing: 8) {
            Text(statusLine)
                .font(.subheadline).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity).multilineTextAlignment(.center)
                .accessibilityLabel(statusLine)
            Button {
                if conversing { endConversation() } else { startConversation() }
            } label: {
                Label(conversing ? (voice.isListening ? "Listening — Tap to End" : "End Conversation")
                                  : "Ask a Question",
                      systemImage: conversing ? "waveform" : "mic.fill")
                    .frame(maxWidth: .infinity, minHeight: 72).font(.title3.bold())
            }
            .buttonStyle(.borderedProminent)
            .tint(conversing ? .red : .accentColor)
            .accessibilityHint(conversing ? "Ends the voice conversation."
                                          : "Starts a voice conversation. Speak your question; it sends automatically when you pause.")
        }
    }

    private func startConversation() {
        conversing = true
        speech.stop()
        voice.start()
    }

    private func endConversation() {
        conversing = false
        voice.stop()
    }

    /// Auto-submitted when the user pauses. Answers, then re-listens for follow-ups.
    private func askVoice(_ q: String) {
        let question = q.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !question.isEmpty else { relisten(); return }
        conversation.append(ChatTurn(role: "user", content: question))
        thinking = true
        Task {
            let history = conversation
            let reply = (try? await chat.ask(question: question, docText: displayText, history: history))
                ?? "Sorry, I couldn't answer that."
            await MainActor.run {
                conversation.append(ChatTurn(role: "assistant", content: reply))
                thinking = false
                speech.say(reply) { relisten() }   // re-listen after speaking the answer
            }
        }
    }

    /// Continue the conversation hands-free (skip in VoiceOver mode).
    private func relisten() {
        guard conversing, !speech.voiceOverOn else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            if conversing { voice.start() }
        }
    }
}
