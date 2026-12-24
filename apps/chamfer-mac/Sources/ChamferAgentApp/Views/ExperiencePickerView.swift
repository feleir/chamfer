import AppKit
import SwiftUI
import ChamferAgentCore

struct ExperiencePickerView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(spacing: 28) {
            Spacer()

            VStack(spacing: 8) {
                if let appIcon = NSApp.applicationIconImage {
                    Image(nsImage: appIcon)
                        .resizable()
                        .interpolation(.high)
                        .frame(width: 72, height: 72)
                } else {
                    Image(systemName: "cube.transparent.fill")
                        .font(.system(size: 42, weight: .light))
                        .foregroundStyle(.tint)
                }
                Text("Welcome to Chamfer")
                    .font(.system(size: 30 + state.ui.fontDelta, weight: .semibold))
                Text("Private on-device AI for Apple Silicon. Switch workspaces anytime in the toolbar.")
                    .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 20) {
                // Card 1: Personal Assistant
                VStack(alignment: .leading, spacing: 14) {
                    Image(systemName: "sparkles")
                        .font(.title2.weight(.medium))
                        .foregroundStyle(.purple)
                        .frame(width: 42, height: 42)
                        .background(Color.purple.opacity(0.12))
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                    Text("Personal Assistant")
                        .font(ChamferTheme.titleFont(state.ui.fontDelta))

                    Text("Chat privately on your Mac. Search Gmail and Slack, check Calendar and Reminders, and review every reply before it sends.")
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                        .lineSpacing(4)
                        .fixedSize(horizontal: false, vertical: true)

                    Spacer()

                    Button {
                        Task { await state.selectExperience(.assistant) }
                    } label: {
                        Text("Start with Assistant")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                }
                .padding(22)
                .frame(width: 360, height: 270)
                .background(ChamferTheme.cardBackground)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(
                            state.ui.hoveredExperienceCard == .assistant
                                ? Color.accentColor.opacity(0.6)
                                : ChamferTheme.hairline,
                            lineWidth: state.ui.hoveredExperienceCard == .assistant ? 1.5 : 1
                        )
                )
                .onHover { over in
                    state.ui.hoveredExperienceCard = over ? .assistant : nil
                }

                // Card 2: Coding Workspace
                VStack(alignment: .leading, spacing: 14) {
                    Image(systemName: "chevron.left.forwardslash.chevron.right")
                        .font(.title2.weight(.medium))
                        .foregroundStyle(.blue)
                        .frame(width: 42, height: 42)
                        .background(Color.blue.opacity(0.12))
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

                    Text("Coding Workspace")
                        .font(ChamferTheme.titleFont(state.ui.fontDelta))

                    Text("Work on local repositories with instant code indexing, sandboxed test runs, and clear Git diffs — 100% on-device.")
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                        .lineSpacing(4)
                        .fixedSize(horizontal: false, vertical: true)

                    if !state.recentRepos.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                ForEach(state.recentRepos.prefix(3), id: \.self) { path in
                                    Button(URL(fileURLWithPath: path).lastPathComponent) {
                                        Task { await state.selectExperience(.coder, openRepoPath: path) }
                                    }
                                    .font(.caption)
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                }
                            }
                        }
                    }

                    Spacer()

                    HStack(spacing: 8) {
                        Button {
                            if let folder = pickProjectFolder() {
                                Task { await state.selectExperience(.coder, openRepoPath: folder) }
                            }
                        } label: {
                            Label("Open Project…", systemImage: "folder")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)

                        Button("Enter") {
                            Task { await state.selectExperience(.coder) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                    }
                }
                .padding(22)
                .frame(width: 360, height: 270)
                .background(ChamferTheme.cardBackground)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(
                            state.ui.hoveredExperienceCard == .coder
                                ? Color.accentColor.opacity(0.6)
                                : ChamferTheme.hairline,
                            lineWidth: state.ui.hoveredExperienceCard == .coder ? 1.5 : 1
                        )
                )
                .onHover { over in
                    state.ui.hoveredExperienceCard = over ? .coder : nil
                }
            }

            Toggle("Remember my choice next time", isOn: $state.ui.rememberExperienceChoice)
                .toggleStyle(.checkbox)
                .font(.callout)
                .foregroundStyle(.secondary)

            RuntimeStatusBanner(state: state)
                .frame(maxWidth: 740)

            Spacer()
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// Single non-stacking actionable banner shown ONLY for blocking states (`missing_runtime`,
/// first-run `downloading`, or `error`). Quick 6–10s warm Metal loads live calmly in the
/// toolbar status pill so launches never jitter or stack banners.
struct RuntimeStatusBanner: View {
    @Bindable var state: AgentAppState

    var body: some View {
        if let rt = state.runtimeStatus {
            if rt.state == "missing_runtime" {
                HStack(alignment: .center, spacing: 12) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                        .font(.title3)
                    VStack(alignment: .leading, spacing: 3) {
                        Text("Install local AI runtime to run on Apple Silicon")
                            .font(ChamferTheme.bodyFont(state.ui.fontDelta, weight: .semibold))
                        Text("Chamfer uses vllm-mlx to run models privately on your Mac. Run one command in Terminal, then click Check Again — or switch to Ollama / Gemini.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if let cmd = rt.installCommand {
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(cmd, forType: .string)
                            state.ui.copiedInstallCmd = true
                            Task {
                                try? await Task.sleep(for: .seconds(2.5))
                                state.ui.copiedInstallCmd = false
                            }
                        } label: {
                            Label(
                                state.ui.copiedInstallCmd ? "Copied!" : "Copy Command",
                                systemImage: state.ui.copiedInstallCmd ? "checkmark" : "doc.on.doc"
                            )
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(state.ui.copiedInstallCmd ? .green : .orange)
                        .controlSize(.small)
                    }
                    Button {
                        Task { await state.recheckRuntime() }
                    } label: {
                        if state.isRecheckingRuntime {
                            ProgressView().controlSize(.mini)
                        } else {
                            Text("Check Again")
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(state.isRecheckingRuntime)

                    Button("Use Ollama / Gemini") {
                        state.ui.settingsTab = 0
                        state.ui.showSettingsSheet = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
                .background(Color.orange.opacity(0.11))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color.orange.opacity(0.28), lineWidth: 1)
                )
            } else if rt.state == "starting" && !rt.modelCachedLocally && !state.ui.hideDownloadBanner {
                HStack(spacing: 12) {
                    ProgressView()
                        .controlSize(.small)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Downloading \(ChamferTheme.friendlyModelName(rt.targetModel)) (~7.46 GB, one-time)")
                            .font(ChamferTheme.bodyFont(state.ui.fontDelta, weight: .semibold))
                        Text("Saving locally to your Mac. Future launches load in ~8 seconds. You can connect Gmail or Slack while this finishes.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Hide") {
                        state.ui.hideDownloadBanner = true
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color.blue.opacity(0.09))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color.blue.opacity(0.22), lineWidth: 1)
                )
            } else if rt.state == "error" {
                HStack(spacing: 12) {
                    Image(systemName: "xmark.octagon.fill")
                        .foregroundStyle(.red)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Local model couldn't start")
                            .font(ChamferTheme.bodyFont(state.ui.fontDelta, weight: .semibold))
                        Text(rt.message)
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                    Spacer()
                    Button("Retry") {
                        Task { await state.recheckRuntime() }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    Button("View Log") {
                        let logUrl = URL(fileURLWithPath: "/tmp/chamfer-vllm-mlx-8000.log")
                        if FileManager.default.fileExists(atPath: logUrl.path) {
                            NSWorkspace.shared.open(logUrl)
                        } else {
                            state.showToast("No MLX server log found yet.")
                        }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    Button("Switch Model") {
                        state.ui.settingsTab = 0
                        state.ui.showSettingsSheet = true
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(Color.red.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color.red.opacity(0.24), lineWidth: 1)
                )
            }
        }
    }
}

struct LocalEnginePopover: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Local AI Runtime")
                    .font(.headline)
                Spacer()
                Text(state.isConnected ? "Online" : "Starting")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(state.isConnected ? .green : .orange)
            }

            Divider()

            VStack(alignment: .leading, spacing: 7) {
                HStack {
                    Text("Active Model")
                        .font(ChamferTheme.metaFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text(ChamferTheme.friendlyModelName(state.activeModelSlug))
                        .font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .semibold))
                }
                Text(state.activeModelSlug)
                    .font(ChamferTheme.monoFont(state.ui.fontDelta))
                    .foregroundStyle(.tertiary)
                    .textSelection(.enabled)

                if let rt = state.runtimeStatus {
                    HStack {
                        Text("Status")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(rt.state.replacingOccurrences(of: "_", with: " ").capitalized)
                            .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                    }
                    Text(rt.message)
                        .font(ChamferTheme.metaFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if let tps = state.ui.lastMeasuredTokPerSec, tps > 0 {
                    HStack {
                        Text("Last Speed")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(String(format: "%.1f tok/s", tps))
                            .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .semibold).monospacedDigit())
                            .foregroundStyle(.green)
                    }
                }

                if let h = state.health {
                    HStack {
                        Text("Tools Ready")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("\(h.connectors) connectors · \(h.tools) tools")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                    }
                }
            }

            Divider()

            HStack(spacing: 8) {
                Button("Recheck") {
                    Task { await state.recheckRuntime() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("Open Log") {
                    let logUrl = URL(fileURLWithPath: "/tmp/chamfer-vllm-mlx-8000.log")
                    if FileManager.default.fileExists(atPath: logUrl.path) {
                        NSWorkspace.shared.open(logUrl)
                    } else {
                        state.showToast("No MLX log created yet.")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Spacer()

                Button("Settings…") {
                    state.ui.showEnginePopover = false
                    state.ui.settingsTab = 0
                    state.ui.showSettingsSheet = true
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
            }
        }
        .padding(16)
        .frame(width: 320)
    }
}

@MainActor
func pickProjectFolder() -> String? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    panel.prompt = "Open Project"
    panel.message = "Choose a local repository or project folder for Chamfer Coder"
    return panel.runModal() == .OK ? panel.url?.path : nil
}
