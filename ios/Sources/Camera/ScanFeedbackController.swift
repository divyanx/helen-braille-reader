import SwiftUI
import AVFoundation
import UIKit

/// Orchestrates framing feedback:
///  - continuous, non-speech channels (panned earcon + directional haptic) every tick
///  - SPEECH only when the cue changes and is stable (debounced) -> no spam,
///    and routed through SpeechManager so it cooperates with VoiceOver
///  - auto-capture after a run of good frames
@MainActor
final class ScanFeedbackController: ObservableObject {
    @Published var cueText: String = "Point at a Braille page"
    @Published var docBox: CGRect?            // Vision normalized (bottom-left) for outline
    @Published var isCapturing = false

    private let analyzer = FrameAnalyzer()
    private let earcon = Earcon()
    private let haptics = Haptics()
    private let speech: SpeechManager

    private var lastTick = Date.distantPast
    private var lastSpoken = Date.distantPast
    private var lastSpokenCue: FramingCue?
    private var candidateCue: FramingCue?
    private var candidateCount = 0
    private var goodStreak = 0

    private let tickInterval = 0.12          // analysis/feedback cadence
    private let goodFramesToCapture = 4
    private let stableFramesToSpeak = 3      // debounce before announcing a new cue
    private let resedaySameCue = 4.0         // re-announce same cue at most this often
    private var armed = false

    var onCapture: (() -> Void)?

    init(speech: SpeechManager) { self.speech = speech }

    func startGuiding() {
        armed = true
        isCapturing = false          // re-arm when returning to the scanner
        goodStreak = 0
        candidateCue = nil; candidateCount = 0
        lastSpokenCue = nil
        earcon.start(); haptics.prepare()
    }

    func stopGuiding() {
        armed = false
        earcon.stop()
    }

    nonisolated func handleFrame(_ pixelBuffer: CVPixelBuffer) {
        let assessment = analyzer.analyze(pixelBuffer)
        Task { @MainActor in self.apply(assessment) }
    }

    private func apply(_ a: FramingAssessment) {
        guard armed, !isCapturing else { return }
        let now = Date()
        guard now.timeIntervalSince(lastTick) >= tickInterval else { return }
        lastTick = now

        cueText = a.cue.spoken
        docBox = a.boundingBox

        // Sighted users can disable audio/haptic/spoken guidance entirely; the
        // visual cue text + auto-capture still work.
        let guide = AppConfig.shared.guidanceEnabled
        if guide {
            let proximity = proximityScore(a)
            earcon.blip(proximity: proximity, pan: a.cue.pan)
            haptics.directional(a.cue)
        }

        if a.isGood {
            goodStreak += 1
            if guide, goodStreak == 1 { speakCue(.good, at: now, force: true) }
            if goodStreak >= goodFramesToCapture { triggerCapture() }
            return
        }
        goodStreak = 0
        if guide { debounceSpeak(a.cue, at: now) }
    }

    /// Only speak after a cue is stable for a few frames, and rate-limit repeats.
    private func debounceSpeak(_ cue: FramingCue, at now: Date) {
        if cue == candidateCue { candidateCount += 1 }
        else { candidateCue = cue; candidateCount = 1 }

        let stable = candidateCount >= stableFramesToSpeak
        let isNew = cue != lastSpokenCue
        let stale = now.timeIntervalSince(lastSpoken) > resedaySameCue
        if stable && (isNew || stale) { speakCue(cue, at: now) }
    }

    private func speakCue(_ cue: FramingCue, at now: Date, force: Bool = false) {
        lastSpokenCue = cue
        lastSpoken = now
        speech.say(cue.spoken, interrupt: true)
    }

    private func triggerCapture() {
        isCapturing = true
        if AppConfig.shared.guidanceEnabled {
            haptics.captureConfirm()
            earcon.confirm()
            speech.say("Captured. Reading.", interrupt: true)
        }
        onCapture?()
    }

    private func proximityScore(_ a: FramingAssessment) -> Float {
        switch a.cue {
        case .good: return 1.0
        case .noDocument, .tooDark: return 0.1
        case .moveCloser: return Float(min(1, a.coverage / analyzer.minCoverage)) * 0.7
        case .moveAway: return 0.6
        case .holdSteady: return 0.85
        case .moveLeft, .moveRight, .moveUp, .moveDown:
            // closer to centered -> higher pitch
            let off = Float(max(abs(a.offset.dx), abs(a.offset.dy)))
            return max(0.2, 0.9 - off)
        }
    }
}
