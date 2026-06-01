import Vision
import CoreVideo
import CoreImage

/// One actionable instruction at a time (the ASSETS lesson: never "edge detected").
enum FramingCue: Equatable {
    case noDocument
    case tooDark
    case holdSteady     // blurry / moving
    case moveCloser     // document too small
    case moveAway       // document too large / clipped
    case moveLeft, moveRight, moveUp, moveDown  // recenter
    case good

    var spoken: String {
        switch self {
        case .noDocument: return "Point at a Braille page"
        case .tooDark:    return "Too dark, add light"
        case .holdSteady: return "Hold steady"
        case .moveCloser: return "Move closer"
        case .moveAway:   return "Move back"
        case .moveLeft:   return "Move left"
        case .moveRight:  return "Move right"
        case .moveUp:     return "Move up"
        case .moveDown:   return "Move down"
        case .good:       return "Hold still, capturing"
        }
    }

    /// Horizontal pan for the earcon: -1 (left) … +1 (right), 0 = centered.
    var pan: Float {
        switch self {
        case .moveLeft: return -1
        case .moveRight: return 1
        default: return 0
        }
    }
}

struct FramingAssessment {
    var cue: FramingCue
    var boundingBox: CGRect?   // Vision normalized (bottom-left origin), for drawing
    var coverage: Double
    var sharpness: Double
    var brightness: Double
    var offset: CGVector       // doc center relative to frame center (-0.5…0.5)
    var isGood: Bool { cue == .good }
}

final class FrameAnalyzer {
    var minBrightness = 0.18
    var minSharpness = 110.0
    var minCoverage = 0.18
    var maxCoverage = 0.95
    var deadzone = 0.13        // how off-center is "centered enough"

    func analyze(_ pixelBuffer: CVPixelBuffer) -> FramingAssessment {
        let brightness = meanLuma(pixelBuffer)
        let sharpness = laplacianVariance(pixelBuffer)
        let rect = detectDocument(pixelBuffer)

        guard let rect else {
            // Document segmentation often fails when a Braille page fills the frame
            // (no contrasting background). Fall back to brightness/sharpness so the
            // user can still auto-capture; centering just isn't available here.
            let cue: FramingCue
            if brightness < minBrightness { cue = .tooDark }
            else if sharpness < minSharpness { cue = .holdSteady }
            else { cue = .good }
            return FramingAssessment(cue: cue, boundingBox: nil, coverage: 0,
                                     sharpness: sharpness, brightness: brightness,
                                     offset: .zero)
        }

        let bb = rect.boundingBox
        let coverage = Double(bb.width * bb.height)
        // Center offset in Vision space (origin bottom-left).
        let dx = Double(bb.midX) - 0.5
        let dy = Double(bb.midY) - 0.5
        let cue = decideCue(dx: dx, dy: dy, coverage: coverage,
                            brightness: brightness, sharpness: sharpness)
        return FramingAssessment(cue: cue, boundingBox: bb, coverage: coverage,
                                 sharpness: sharpness, brightness: brightness,
                                 offset: CGVector(dx: dx, dy: dy))
    }

    private func decideCue(dx: Double, dy: Double, coverage: Double,
                           brightness: Double, sharpness: Double) -> FramingCue {
        if brightness < minBrightness { return .tooDark }

        // 1) Recenter first — cue only the DOMINANT axis to avoid confusion.
        if abs(dx) > deadzone || abs(dy) > deadzone {
            if abs(dx) >= abs(dy) {
                return dx < 0 ? .moveLeft : .moveRight   // move toward the doc
            } else {
                // Vision y: +up. Doc above center -> move up.
                return dy > 0 ? .moveUp : .moveDown
            }
        }
        // 2) Distance.
        if coverage < minCoverage { return .moveCloser }
        if coverage > maxCoverage { return .moveAway }
        // 3) Focus.
        if sharpness < minSharpness { return .holdSteady }
        return .good
    }

    // MARK: - Vision document detection
    private let sequenceHandler = VNSequenceRequestHandler()
    private func detectDocument(_ pixelBuffer: CVPixelBuffer) -> VNRectangleObservation? {
        let request = VNDetectDocumentSegmentationRequest()
        try? sequenceHandler.perform([request], on: pixelBuffer)
        return request.results?.first
    }

    // MARK: - Luma metrics (Y plane; cheap, no conversion)
    private func meanLuma(_ pb: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return 0 }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0)
        let h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var sum = 0.0, count = 0, step = 8, y = 0
        while y < h {
            var x = 0; let row = y * stride
            while x < w { sum += Double(ptr[row + x]); count += 1; x += step }
            y += step
        }
        return count > 0 ? (sum / Double(count)) / 255.0 : 0
    }

    private func laplacianVariance(_ pb: CVPixelBuffer) -> Double {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return 0 }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0)
        let h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var sum = 0.0, sumSq = 0.0, n = 0.0, step = 4, y = 4
        while y < h - step {
            var x = step; let row = y * stride
            while x < w - step {
                let c = Int(ptr[row + x])
                let lap = 4 * c
                    - Int(ptr[row + x - step]) - Int(ptr[row + x + step])
                    - Int(ptr[(y - step) * stride + x]) - Int(ptr[(y + step) * stride + x])
                let v = Double(lap)
                sum += v; sumSq += v * v; n += 1; x += step
            }
            y += step
        }
        guard n > 0 else { return 0 }
        let mean = sum / n
        return sumSq / n - mean * mean
    }
}
