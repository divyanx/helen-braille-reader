import AVFoundation

/// Non-speech "warmer/colder" audio: pitch rises as framing improves.
/// Faster and less fatiguing than speech for continuous guidance.
final class Earcon {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let sampleRate = 44_100.0
    private var started = false

    func start() {
        guard !started else { return }
        configureSession()
        engine.attach(player)
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try? engine.start()
        player.play()
        started = true
    }

    func stop() {
        guard started else { return }
        player.stop()
        engine.stop()
        started = false
    }

    /// proximity 0…1 -> pitch 440…1320 Hz; `pan` -1 (left) … +1 (right) so the
    /// beep appears to come from the side the user should move toward.
    func blip(proximity: Float, pan: Float = 0) {
        guard started else { return }
        player.pan = max(-1, min(1, pan))
        let freq = 440.0 + Double(max(0, min(1, proximity))) * 880.0
        play(tone: freq, duration: 0.08)
    }

    /// Rising confirmation chord on capture.
    func confirm() {
        guard started else { return }
        play(tone: 880, duration: 0.1)
    }

    private func play(tone freq: Double, duration: Double) {
        let frames = AVAudioFrameCount(sampleRate * duration)
        guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else { return }
        buffer.frameLength = frames
        let ch = buffer.floatChannelData![0]
        let twoPiF = 2.0 * Double.pi * freq
        for i in 0..<Int(frames) {
            let t = Double(i) / sampleRate
            // fade envelope to avoid clicks
            let env = sin(Double.pi * Double(i) / Double(frames))
            ch[i] = Float(sin(twoPiF * t) * env * 0.25)
        }
        player.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
    }

    private func configureSession() {
        let session = AVAudioSession.sharedInstance()
        // Mix with VoiceOver and TTS WITHOUT ducking them (no volume fighting).
        try? session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
        try? session.setActive(true)
    }
}
