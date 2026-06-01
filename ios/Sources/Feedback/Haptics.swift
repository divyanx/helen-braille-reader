import CoreHaptics

/// Core Haptics wrapper. Intensity encodes "how close to a good frame" you are.
/// No-ops gracefully where unsupported (Simulator, older devices).
final class Haptics {
    private var engine: CHHapticEngine?
    private let supported = CHHapticEngine.capabilitiesForHardware().supportsHaptics

    func prepare() {
        guard supported, engine == nil else { return }
        engine = try? CHHapticEngine()
        engine?.isAutoShutdownEnabled = true
        try? engine?.start()
    }

    /// A short tap whose strength/sharpness scales with proximity (0…1).
    func proximityTap(_ proximity: Float) {
        guard supported, engine != nil else { return }
        let p = max(0.1, min(1.0, proximity))
        play([tap(at: 0, intensity: p, sharpness: 0.3 + 0.6 * p)])
    }

    /// Distinct rhythmic patterns per direction so touch alone conveys which way:
    /// left = 1 tap, right = 2, up = 3 rising, down = 1 long soft, closer = fast triple.
    func directional(_ cue: FramingCue) {
        guard supported, engine != nil else { return }
        switch cue {
        case .moveLeft:
            play([tap(at: 0, intensity: 0.9, sharpness: 0.8)])
        case .moveRight:
            play([tap(at: 0, intensity: 0.9, sharpness: 0.8),
                  tap(at: 0.14, intensity: 0.9, sharpness: 0.8)])
        case .moveUp:
            play([tap(at: 0, intensity: 0.6, sharpness: 0.3),
                  tap(at: 0.1, intensity: 0.8, sharpness: 0.6),
                  tap(at: 0.2, intensity: 1.0, sharpness: 0.9)])
        case .moveDown:
            play([tap(at: 0, intensity: 1.0, sharpness: 0.9),
                  tap(at: 0.1, intensity: 0.8, sharpness: 0.6),
                  tap(at: 0.2, intensity: 0.6, sharpness: 0.3)])
        case .moveCloser:
            play([tap(at: 0, intensity: 0.8, sharpness: 0.7),
                  tap(at: 0.08, intensity: 0.8, sharpness: 0.7),
                  tap(at: 0.16, intensity: 0.8, sharpness: 0.7)])
        case .moveAway:
            play([tap(at: 0, intensity: 0.5, sharpness: 0.2)])
        default:
            proximityTap(0.6)
        }
    }

    private func tap(at t: TimeInterval, intensity: Float, sharpness: Float) -> CHHapticEvent {
        CHHapticEvent(eventType: .hapticTransient, parameters: [
            CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity),
            CHHapticEventParameter(parameterID: .hapticSharpness, value: sharpness),
        ], relativeTime: t)
    }

    /// Distinct double-buzz to confirm a capture.
    func captureConfirm() {
        guard supported, let engine else { return }
        let mk = { (t: TimeInterval) in
            CHHapticEvent(eventType: .hapticTransient, parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: 1.0),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.9),
            ], relativeTime: t)
        }
        play([mk(0), mk(0.12)])
        _ = engine
    }

    private func play(_ events: [CHHapticEvent]) {
        guard let engine, let pattern = try? CHHapticPattern(events: events, parameters: []),
              let player = try? engine.makePlayer(with: pattern) else { return }
        try? player.start(atTime: 0)
    }
}
