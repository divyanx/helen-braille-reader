import SwiftUI

struct SettingsView: View {
    @ObservedObject private var config = AppConfig.shared
    @State private var draft = AppConfig.shared.backendURLString
    @State private var healthText = ""
    @StateObject private var speech = SpeechManager()

    var body: some View {
        Form {
            Section {
                Toggle(isOn: $config.guidanceEnabled) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Audio & haptic guidance")
                        Text("Spoken framing cues, earcons, haptics & auto read-aloud")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
                .accessibilityHint("Turn off for a silent, visual-only experience if you are sighted.")
            } header: {
                Text("Accessibility")
            } footer: {
                Text(config.guidanceEnabled
                     ? "On — built for blind & low-vision use: the camera speaks framing guidance and reads results aloud."
                     : "Off — sighted mode: visual scanner only. You can still tap Speak on any result.")
            }

            Section("Speech") {
                HStack {
                    Image(systemName: "tortoise").foregroundStyle(.secondary)
                    Slider(value: $config.speechRate, in: 0...1, step: 0.05) {
                        Text("Speech rate")
                    } minimumValueLabel: { Image(systemName: "tortoise.fill") }
                      maximumValueLabel: { Image(systemName: "hare.fill") }
                      .accessibilityValue("\(Int(config.speechRate * 100)) percent")
                }
                Button {
                    speech.say("This is the reading speed for Helen.")
                } label: { Label("Test voice", systemImage: "speaker.wave.2.fill") }
            }
            Section("Backend URL") {
                TextField("http://localhost:8000", text: $draft)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .keyboardType(.URL)
                Button("Save") { config.backendURLString = draft.trimmingCharacters(in: .whitespaces) }
                Button("Test connection") { Task { await testHealth() } }
                if !healthText.isEmpty {
                    Text(healthText).font(.footnote).foregroundStyle(.secondary)
                }
            }
            Section("Tips") {
                Text("• Simulator: use http://localhost:8000\n• iPhone on same Wi-Fi: use http://<your-mac-ip>:8000\n• Anywhere: use a public tunnel URL (e.g. cloudflared)")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Settings")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func testHealth() async {
        healthText = "Testing…"
        do {
            let (data, _) = try await URLSession.shared.data(
                from: config.backendURL.appendingPathComponent("health"))
            healthText = String(data: data, encoding: .utf8) ?? "No response"
        } catch {
            healthText = "Failed: \(error.localizedDescription)"
        }
    }
}
