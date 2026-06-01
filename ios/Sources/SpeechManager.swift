import AVFoundation
import SwiftUI
import UIKit

/// Unified, VoiceOver-aware narration.
///
/// - VoiceOver OFF: self-voice with AVSpeechSynthesizer (works as a standalone
///   talking app, like Seeing AI).
/// - VoiceOver ON: route through UIAccessibility announcements so VoiceOver
///   speaks it (and forwards to Braille displays) at the user's settings — never
///   a second, competing voice.
@MainActor
final class SpeechManager: ObservableObject {
    @Published var isSpeaking = false

    private let synthesizer = AVSpeechSynthesizer()
    private let delegate = SpeechDelegate()

    var voiceOverOn: Bool { UIAccessibility.isVoiceOverRunning }

    init() {
        delegate.owner = self
        synthesizer.delegate = delegate
    }

    private var onDone: (() -> Void)?

    /// Speak supplementary content. `interrupt` = replace whatever's in flight.
    /// `onDone` fires when self-voiced speech finishes (not used in VoiceOver mode).
    func say(_ text: String, interrupt: Bool = true, onDone: (() -> Void)? = nil) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { onDone?(); return }
        if voiceOverOn {
            announce(trimmed, interrupt: interrupt)
            onDone?()   // can't know when VoiceOver finishes; fire immediately
        } else {
            self.onDone = onDone
            selfVoice(trimmed, interrupt: interrupt)
        }
    }

    /// Back-compat alias used across the app.
    func speak(_ text: String, rate: Float = AVSpeechUtteranceDefaultSpeechRate) {
        say(text, interrupt: true)
    }

    func stop() {
        onDone = nil
        synthesizer.stopSpeaking(at: .immediate)
        isSpeaking = false
    }

    /// Called by the delegate when an utterance ends.
    func finished(cancelled: Bool) {
        isSpeaking = false
        let done = onDone
        onDone = nil
        if !cancelled { done?() }
    }

    /// Ask VoiceOver to move focus to (and read) a view, e.g. the result text.
    func focusVoiceOver(on element: Any?) {
        guard voiceOverOn else { return }
        UIAccessibility.post(notification: .layoutChanged, argument: element)
    }

    // MARK: - private
    private func selfVoice(_ text: String, interrupt: Bool) {
        configureMixedPlayback()
        if interrupt, synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        // Map the 0…1 setting onto AVSpeech's usable rate range.
        let f = Float(AppConfig.shared.speechRate)
        utterance.rate = AVSpeechUtteranceMinimumSpeechRate
            + f * (AVSpeechUtteranceMaximumSpeechRate - AVSpeechUtteranceMinimumSpeechRate) * 0.6
        isSpeaking = true
        synthesizer.speak(utterance)
    }

    private func announce(_ text: String, interrupt: Bool) {
        if #available(iOS 17.0, *) {
            var s = AttributedString(text)
            s.accessibilitySpeechAnnouncementPriority = interrupt ? .high : .default
            UIAccessibility.post(notification: .announcement, argument: s)
        } else {
            UIAccessibility.post(notification: .announcement, argument: text)
        }
    }

    /// Mix with (not duck) other audio incl. VoiceOver and our earcons.
    private func configureMixedPlayback() {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .spokenAudio, options: [.mixWithOthers])
        try? session.setActive(true)
    }
}

private final class SpeechDelegate: NSObject, AVSpeechSynthesizerDelegate {
    weak var owner: SpeechManager?
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
        Task { @MainActor in self.owner?.finished(cancelled: false) }
    }
    func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) {
        Task { @MainActor in self.owner?.finished(cancelled: true) }
    }
}
