import SwiftUI
import AVFoundation

/// Live camera scanning with multi-channel framing guidance and auto-capture.
struct CameraScanView: View {
    @StateObject private var camera = CameraManager()
    @StateObject private var feedback: ScanFeedbackController
    let onCaptured: ([UIImage]) -> Void

    init(speech: SpeechManager, onCaptured: @escaping ([UIImage]) -> Void) {
        _feedback = StateObject(wrappedValue: ScanFeedbackController(speech: speech))
        self.onCaptured = onCaptured
    }

    var body: some View {
        ZStack {
            if CameraManager.isSimulator {
                simulatorFallback
            } else {
                CameraPreview(manager: camera, docBox: feedback.docBox)
                    .ignoresSafeArea()
                overlay
            }
        }
        .navigationTitle("Scan")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { setup() }
        .onDisappear { teardown() }
    }

    private var overlay: some View {
        VStack {
            HStack(spacing: 8) {
                Image(systemName: "viewfinder")
                Text("Scanning").fontWeight(.semibold)
            }
            .font(.subheadline).foregroundStyle(.white)
            .padding(.horizontal, 16).padding(.vertical, 9)
            .background(.ultraThinMaterial, in: Capsule())
            .environment(\.colorScheme, .dark)
            .padding(.top, 10)

            Spacer()

            // Cornered framing reticle
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .strokeBorder(.white.opacity(0.35), style: StrokeStyle(lineWidth: 2, dash: [10, 8]))
                .frame(maxWidth: .infinity).frame(height: 1).hidden()

            Spacer()

            HStack(spacing: 10) {
                Image(systemName: cueIcon).font(.title3.weight(.bold))
                Text(feedback.cueText).font(.title3.weight(.bold))
            }
            .foregroundStyle(.white)
            .padding(.horizontal, 22).padding(.vertical, 14)
            .background(.black.opacity(0.55), in: Capsule())
            .overlay(Capsule().stroke(.white.opacity(0.18), lineWidth: 1))
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.updatesFrequently)
            .padding(.bottom, 16)

            Button {
                camera.capture { onCaptured([$0]) }
            } label: {
                Label("Capture", systemImage: "camera.fill")
                    .frame(maxWidth: .infinity, minHeight: 58).font(.title3.bold())
            }
            .buttonStyle(.borderedProminent).tint(.white).foregroundStyle(.black)
            .clipShape(Capsule())
            .padding(.horizontal).padding(.bottom, 10)
            .accessibilityHint("Captures now instead of waiting for auto-capture.")
        }
    }

    private var cueIcon: String {
        switch feedback.cueText {
        case "Move left": return "arrow.left"
        case "Move right": return "arrow.right"
        case "Move up": return "arrow.up"
        case "Move down": return "arrow.down"
        case "Move closer": return "plus.magnifyingglass"
        case "Move back": return "minus.magnifyingglass"
        case "Too dark, add light": return "lightbulb.fill"
        case "Hold steady", "Hold still, capturing": return "hand.raised.fill"
        default: return "viewfinder"
        }
    }

    private var simulatorFallback: some View {
        VStack(spacing: 16) {
            Image(systemName: "camera.metering.unknown")
                .font(.system(size: 56)).foregroundStyle(.secondary)
            Text("Camera isn't available in the Simulator.")
                .font(.headline)
            Text("Run on a real iPhone to use live scanning with audio + haptic framing guidance. On the Simulator, use “Use a Photo” from the home screen.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .padding()
    }

    private func setup() {
        camera.onFrame = { [weak feedback] buffer in feedback?.handleFrame(buffer) }
        feedback.onCapture = {
            // Multi-frame burst for consensus recognition.
            camera.captureBurst(count: 3) { imgs in
                onCaptured(imgs.isEmpty ? [] : imgs)
            }
        }
        camera.requestAccessAndConfigure()
        camera.start()
        feedback.startGuiding()
    }

    private func teardown() {
        feedback.stopGuiding()
        camera.stop()
    }
}
