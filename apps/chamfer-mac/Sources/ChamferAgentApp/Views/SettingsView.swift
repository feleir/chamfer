import AppKit
import SwiftUI
import ChamferAgentCore

struct SettingsView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Picker("Section", selection: $state.ui.settingsTab) {
                    Text("General & Models").tag(0)
                    Text("Safety & Activity").tag(1)
                    Text("Advanced").tag(2)
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 420)

                Spacer()

                Button {
                    Task { await state.saveConfig() }
                } label: {
                    if state.isSavingConfig {
                        ProgressView().controlSize(.small)
                    } else {
                        Label("Save Changes", systemImage: "checkmark.circle.fill")
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(state.isSavingConfig)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)

            Divider()

            Group {
                if state.ui.settingsTab == 0 {
                    generalAndModelsPane
                } else if state.ui.settingsTab == 1 {
                    safetyAndActivityPane
                } else {
                    advancedPane
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var generalAndModelsPane: some View {
        Form {
            Section("Startup & Appearance") {
                Picker("Open on launch", selection: $state.config.defaultExperience) {
                    Text("Ask every time").tag("picker")
                    Text("Personal Assistant").tag("assistant")
                    Text("Coding Workspace").tag("coder")
                }

                Picker("Text size (⌘+ / ⌘-)", selection: $state.ui.textSizeOffset) {
                    Text("Standard").tag(0.0)
                    Text("Large").tag(2.0)
                    Text("Extra Large").tag(4.0)
                }
            }

            Section("Personal Assistant Model") {
                Picker("Preset", selection: $state.config.model) {
                    ForEach(state.recommendedModels, id: \.self) { m in
                        Text("\(ChamferTheme.friendlyModelName(m)) (\(m))").tag(m)
                    }
                    if !state.recommendedModels.contains(state.config.model) {
                        Text(state.config.model).tag(state.config.model)
                    }
                }
                Text("4B Turbo + EAGLE-3: 2.2 GB · 53–68 tok/s · #1 accuracy (73.3% When2Call, 15/16 workflows) & 2.8× faster E2E | 4B v2: 2.2 GB Qwen3.5 | 9B v1: 4.7 GB | Neutrino-2: 4.8 GB")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextField("Custom model ID", text: $state.config.model)
                    .font(.caption.monospaced())
                Picker("Smart Escalation Model", selection: Binding(
                    get: { state.config.escalationModel ?? "" },
                    set: { state.config.escalationModel = $0.isEmpty ? nil : $0 }
                )) {
                    Text("Off (single model)").tag("")
                    Text("Assistant 9B v1 (co-resident with 4B Turbo in 6.8 GB)").tag("vllm/chamfer-assistant-9b-v1")
                    Text("Neutrino-2 26B (fermion/neutrino-2)").tag("fermion/neutrino-2")
                    Text("Gemini Flash (cloud fallback)").tag("gemini/gemini-flash-latest")
                }
                Toggle("Auto-escalate if primary model hits repeated schema errors", isOn: $state.config.autoEscalateOnError)
            }

            Section("Coding Workspace Model") {
                Picker("Preset", selection: $state.config.coderModel) {
                    ForEach(state.recommendedModels, id: \.self) { m in
                        Text("\(ChamferTheme.friendlyModelName(m)) (\(m))").tag(m)
                    }
                    if !state.recommendedModels.contains(state.config.coderModel) {
                        Text(state.config.coderModel).tag(state.config.coderModel)
                    }
                }
                TextField("Custom coder model ID", text: $state.config.coderModel)
                    .font(.caption.monospaced())
            }

            Section("Apple Silicon Runtime") {
                Toggle("Auto-start & swap local MLX model when switching modes", isOn: $state.config.autoStartMlx)
                Toggle("Offline Air-Gap Lock (block all cloud LLM endpoints)", isOn: $state.config.offline)
            }
        }
        .formStyle(.grouped)
    }

    private var safetyAndActivityPane: some View {
        VStack(spacing: 0) {
            Form {
                Section("Approval Guardrails") {
                    Toggle(
                        "Require approval for local writes (drafts, notes, reminders)",
                        isOn: $state.config.requireApprovalForLocalWrite
                    )
                    TextField(
                        "Blocked tools (comma-separated, e.g. gmail_archive)",
                        text: $state.deniedToolsInput
                    )
                    .font(.caption.monospaced())
                }
            }
            .formStyle(.grouped)
            .frame(maxHeight: 190)

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Security & Activity Log")
                    .font(.headline)
                    .padding(.horizontal, 18)
                    .padding(.top, 10)
                AuditLogView(state: state)
            }
        }
    }

    private var advancedPane: some View {
        Form {
            Section("Testing & Data") {
                Toggle("Sample Data Mode (use built-in demo Gmail, Slack & Calendar data)", isOn: $state.config.demoMode)
            }

            Section("Local Engine Files") {
                LabeledContent("Configuration") {
                    HStack(spacing: 8) {
                        Text(state.configPath)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Button("Reveal") {
                            let expanded = NSString(string: state.configPath).expandingTildeInPath
                            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: expanded)])
                        }
                        .controlSize(.small)
                    }
                }

                LabeledContent("Loopback Engine") {
                    Text(state.daemonURLString)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                }

                LabeledContent("Local Engine Logs") {
                    HStack(spacing: 8) {
                        Button("MLX Log") {
                            let url = URL(fileURLWithPath: "/tmp/chamfer-vllm-mlx-8000.log")
                            if FileManager.default.fileExists(atPath: url.path) {
                                NSWorkspace.shared.open(url)
                            } else {
                                state.showToast("No MLX log file found yet.")
                            }
                        }
                        .controlSize(.small)

                        Button("Fermion Log") {
                            let url = URL(fileURLWithPath: "/tmp/chamfer-fermion-8000.log")
                            if FileManager.default.fileExists(atPath: url.path) {
                                NSWorkspace.shared.open(url)
                            } else {
                                state.showToast("No Fermion log file found yet.")
                            }
                        }
                        .controlSize(.small)
                    }
                }

                LabeledContent("Secrets") {
                    Text("Stored strictly in macOS Keychain (never written to agent.toml)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }
}
