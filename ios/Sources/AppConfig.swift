import Foundation
import Combine

/// App-wide configuration. The backend URL is user-editable so the same build
/// works against localhost (Simulator), a LAN IP, or a public tunnel (iPhone).
final class AppConfig: ObservableObject {
    static let shared = AppConfig()

    @Published var backendURLString: String {
        didSet { UserDefaults.standard.set(backendURLString, forKey: "backendURL") }
    }

    /// Speech rate as a 0…1 fraction (mapped to AVSpeech's usable range).
    @Published var speechRate: Double {
        didSet { UserDefaults.standard.set(speechRate, forKey: "speechRate") }
    }

    /// Audio cues, haptics, spoken framing guidance & auto-narration. On for
    /// blind/low-vision users; a sighted user can turn it off for a silent,
    /// visual-only experience.
    @Published var guidanceEnabled: Bool {
        didSet { UserDefaults.standard.set(guidanceEnabled, forKey: "guidanceEnabled") }
    }

    private init() {
        // Defaults to the Mac's LAN IP so a physical iPhone on the same Wi-Fi works
        // out of the box. Override in Settings (e.g. localhost for Simulator, or a tunnel).
        backendURLString = UserDefaults.standard.string(forKey: "backendURL")
            ?? "http://192.168.1.21:8000"
        speechRate = (UserDefaults.standard.object(forKey: "speechRate") as? Double) ?? 0.45
        guidanceEnabled = (UserDefaults.standard.object(forKey: "guidanceEnabled") as? Bool) ?? true
    }

    var backendURL: URL {
        URL(string: backendURLString) ?? URL(string: "http://localhost:8000")!
    }
}
