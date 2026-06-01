import Foundation
import Speech
import AVFoundation

/// Hold-to-talk speech recognition (on-device when available). Reliable, instant,
/// and a great accessible interaction for blind users (big talk button).
@MainActor
final class VoiceInput: ObservableObject {
    @Published var transcript = ""
    @Published var isListening = false
    @Published var authorized = false

    /// Called automatically when the user pauses (silence), with the final text.
    var onAutoSubmit: ((String) -> Void)?
    private let silenceSeconds: TimeInterval = 1.3
    private var silenceTimer: Timer?

    private let recognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
    private let audioEngine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    func requestAuth() {
        SFSpeechRecognizer.requestAuthorization { status in
            Task { @MainActor in self.authorized = (status == .authorized) }
        }
    }

    func start() {
        guard !isListening else { return }
        transcript = ""
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.record, mode: .measurement, options: .duckOthers)
        try? session.setActive(true, options: .notifyOthersOnDeactivation)

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer?.supportsOnDeviceRecognition == true {
            request.requiresOnDeviceRecognition = true
        }
        self.request = request

        let node = audioEngine.inputNode
        let format = node.outputFormat(forBus: 0)
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            self?.request?.append(buffer)
        }
        audioEngine.prepare()
        try? audioEngine.start()
        isListening = true

        task = recognizer?.recognitionTask(with: request) { [weak self] result, error in
            guard let self else { return }
            if let result {
                Task { @MainActor in
                    self.transcript = result.bestTranscription.formattedString
                    self.resetSilenceTimer()   // speech detected -> restart pause clock
                }
            }
            if error != nil || (result?.isFinal ?? false) {
                Task { @MainActor in self.finalize() }
            }
        }
    }

    /// Auto-send after a pause in speech.
    private func resetSilenceTimer() {
        silenceTimer?.invalidate()
        guard !transcript.isEmpty else { return }
        silenceTimer = Timer.scheduledTimer(withTimeInterval: silenceSeconds, repeats: false) { [weak self] _ in
            Task { @MainActor in self?.finalize() }
        }
    }

    private func finalize() {
        let text = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard isListening else { return }
        stop()
        if !text.isEmpty { onAutoSubmit?(text) }
    }

    func stop() {
        silenceTimer?.invalidate(); silenceTimer = nil
        guard isListening else { return }
        audioEngine.stop()
        audioEngine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        request = nil
        task = nil
        isListening = false
    }
}
