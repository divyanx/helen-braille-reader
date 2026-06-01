import SwiftUI
import PhotosUI

enum Route: Hashable {
    case camera
    case settings
    case result(RecognizeResponse)
}

struct ContentView: View {
    @StateObject private var speech = SpeechManager()
    @StateObject private var history = HistoryStore()

    var body: some View {
        TabView {
            ScanTab(speech: speech)
                .tabItem { Label("Scan", systemImage: "camera.viewfinder") }
            HistoryView(speech: speech)
                .tabItem { Label("History", systemImage: "clock.arrow.circlepath") }
            NavigationStack { SettingsView() }
                .tabItem { Label("Settings", systemImage: "gearshape") }
        }
        .environmentObject(history)
        .tint(.accentColor)
    }
}

struct ScanTab: View {
    @ObservedObject var speech: SpeechManager
    @ObservedObject private var config = AppConfig.shared
    @EnvironmentObject private var history: HistoryStore
    @State private var path: [Route] = []
    @State private var pickerItem: PhotosPickerItem?
    @State private var isWorking = false
    @State private var errorText: String?
    @State private var capturedImage: UIImage?
    private let service = RecognitionService()

    var body: some View {
        NavigationStack(path: $path) {
            ScrollView {
                VStack(spacing: 14) {
                    header

                    NavigationLink(value: Route.camera) {
                        ActionCard(title: "Scan with Camera",
                                   subtitle: "Live guidance with audio & haptic framing",
                                   systemImage: "camera.viewfinder", prominent: true)
                    }.buttonStyle(.plain)

                    PhotosPicker(selection: $pickerItem, matching: .images) {
                        ActionCard(title: "Use a Photo",
                                   subtitle: "Recognize braille from your library",
                                   systemImage: "photo.on.rectangle")
                    }.buttonStyle(.plain)

                    Button { Task { await recognizeSample() } } label: {
                        ActionCard(title: "Try the Sample Page",
                                   subtitle: "See how recognition works",
                                   systemImage: "doc.text.magnifyingglass")
                    }.buttonStyle(.plain)

                    Toggle(isOn: $config.guidanceEnabled) {
                        HStack(spacing: 12) {
                            Image(systemName: config.guidanceEnabled ? "speaker.wave.2.fill" : "speaker.slash.fill")
                                .font(.title3).frame(width: 28)
                                .foregroundStyle(LinearGradient.brand)
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Audio & haptic guidance").font(.subheadline.weight(.semibold))
                                Text(config.guidanceEnabled ? "On — speaks cues & reads results"
                                                            : "Off — silent, visual only")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                    .padding(16)
                    .background(RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .fill(Color(.secondarySystemBackground)))
                    .accessibilityHint("Turn off for a silent, visual-only experience if you are sighted.")

                    tip
                    if let errorText {
                        Text(errorText).font(.footnote).foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding()
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Helen")
            .navigationDestination(for: Route.self) { route in
                switch route {
                case .camera:
                    CameraScanView(speech: speech) { images in Task { await recognize(images) } }
                case .settings:
                    SettingsView()
                case .result(let response):
                    ResultView(result: response, image: capturedImage, speech: speech)
                }
            }
            .overlay { if isWorking { workingOverlay } }
        }
        .onChange(of: pickerItem) { _, item in Task { await loadAndRecognize(item) } }
    }

    private var header: some View {
        VStack(spacing: 12) {
            BrailleLogo(size: 76)
                .shadow(color: .black.opacity(0.12), radius: 10, y: 6)
            Text("Read physical Braille aloud,\nand ask questions about it.")
                .font(.subheadline).foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 8).padding(.bottom, 6)
    }

    private var tip: some View {
        Label("Best results: physical braille, even side-lighting, fill the frame.",
              systemImage: "lightbulb.fill")
            .font(.caption).foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 4).padding(.top, 6)
    }

    private var workingOverlay: some View {
        ZStack {
            Color.black.opacity(0.35).ignoresSafeArea()
            VStack(spacing: 12) { ProgressView().tint(.white); Text("Recognizing…").foregroundStyle(.white) }
                .padding(24).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        }.accessibilityLabel("Recognizing")
    }

    private func recognize(_ images: [UIImage]) async {
        guard let first = images.first else { speech.say("Couldn't capture. Try again."); return }
        isWorking = true; errorText = nil; capturedImage = first
        defer { isWorking = false }
        do {
            let result = images.count > 1 ? try await service.recognizeMulti(images)
                                          : try await service.recognize(first)
            path.append(.result(result))
        } catch {
            let reason = (error as? RecognitionError)?.errorDescription ?? error.localizedDescription
            errorText = reason
            speech.say("Recognition failed. \(reason)")
        }
    }

    private func loadAndRecognize(_ item: PhotosPickerItem?) async {
        guard let item, let data = try? await item.loadTransferable(type: Data.self),
              let image = UIImage(data: data) else { return }
        await recognize([image])
    }

    private func recognizeSample() async {
        guard let url = Bundle.main.url(forResource: "sample_braille", withExtension: "jpg"),
              let data = try? Data(contentsOf: url), let image = UIImage(data: data) else {
            errorText = "Sample image not found."; return
        }
        await recognize([image])
    }
}

#Preview { ContentView() }
