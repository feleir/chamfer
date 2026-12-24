import AppKit
import SwiftUI
import ChamferAgentCore
import CChamferAgentd

final class ChamferAppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillTerminate(_ notification: Notification) {
        chamfer_agentd_stop_embedded()
    }
}

@main
struct ChamferAgentApp: App {
    @NSApplicationDelegateAdaptor(ChamferAppDelegate.self) private var appDelegate
    private let appState: AgentAppState

    init() {
        let state = AgentAppState()
        let args = CommandLine.arguments
        for idx in 0..<args.count {
            if args[idx] == "--mode", idx + 1 < args.count {
                let val = args[idx + 1].lowercased()
                if val == "coder" || val == "coding" {
                    state.launchModeOverride = .coder
                } else if val == "assistant" || val == "agent" {
                    state.launchModeOverride = .assistant
                }
            } else if args[idx] == "--repo", idx + 1 < args.count {
                state.launchRepoOverride = args[idx + 1]
            }
        }

        var boundPort: UInt16 = 7878
        let rc = chamfer_agentd_start_embedded(nil, &boundPort)
        if rc == 0 {
            state.daemonURLString = "http://127.0.0.1:\(boundPort)"
            state.statusMessage = "Embedded Chamfer engine ready on 127.0.0.1:\(boundPort)"
        }
        self.appState = state
    }

    var body: some Scene {
        WindowGroup("Chamfer") {
            RootExperienceView(state: appState)
                .frame(minWidth: 1000, minHeight: 700)
                .task {
                    appState.start()
                }
        }
        .defaultSize(width: 1180, height: 780)

        MenuBarExtra {
            MenuBarQuickView(state: appState)
                .frame(width: 360)
                .padding(12)
        } label: {
            let count = appState.pendingApprovals.count
            HStack(spacing: 4) {
                Image(systemName: count > 0 ? "shield.lefthalf.filled.badge.checkmark" : "cube.transparent")
                if count > 0 {
                    Text("\(count)")
                }
            }
        }
        .menuBarExtraStyle(.window)
    }
}

struct RootExperienceView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        Group {
            if state.experience == .picker {
                ExperiencePickerView(state: state)
            } else {
                UnifiedWorkspaceView(state: state)
            }
        }
    }
}

struct UnifiedWorkspaceView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(spacing: 0) {
            // Unified Top Experience Switcher Bar
            HStack(spacing: 12) {
                Button {
                    state.experience = .picker
                } label: {
                    Label("Home", systemImage: "square.grid.2x2")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Picker(
                    "Experience",
                    selection: Binding(
                        get: { state.experience },
                        set: { next in
                            Task { await state.selectExperience(next) }
                        }
                    )
                ) {
                    Label("Personal Assistant", systemImage: "sparkles").tag(AppExperience.assistant)
                    Label("Coding Workspace", systemImage: "chevron.left.forwardslash.chevron.right").tag(AppExperience.coder)
                }
                .pickerStyle(.segmented)
                .frame(width: 340)

                Spacer()

                if let h = state.health {
                    HStack(spacing: 6) {
                        Circle()
                            .fill(h.mlxRunning == true ? Color.green : Color.orange)
                            .frame(width: 7, height: 7)
                        Text(state.experience == .coder ? state.config.coderModel : state.config.model)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }

                Button {
                    state.experience = .assistant
                    state.selectedTab = .settings
                } label: {
                    Image(systemName: "gearshape")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Settings & Policy")
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(Color(nsColor: .windowBackgroundColor))

            Divider()

            if let err = state.errorMessage {
                HStack {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                    Text(err)
                        .font(.caption)
                    Spacer()
                    Button("Dismiss") { state.errorMessage = nil }
                        .buttonStyle(.borderless)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.red.opacity(0.10))
            } else if let msg = state.statusMessage {
                HStack {
                    Image(systemName: "info.circle.fill")
                        .foregroundStyle(.blue)
                    Text(msg)
                        .font(.caption)
                        .lineLimit(1)
                    Spacer()
                    Button("Clear") { state.statusMessage = nil }
                        .buttonStyle(.borderless)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 6)
                .background(Color.blue.opacity(0.08))
            }

            if state.experience == .coder {
                CoderWorkspaceView(state: state)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                AssistantSplitView(state: state)
            }
        }
    }
}

struct AssistantSplitView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        NavigationSplitView {
            List(AppTab.allCases, selection: $state.selectedTab) { tab in
                HStack {
                    Label(tab.rawValue, systemImage: tab.systemImage)
                    Spacer()
                    if tab == .approvals && !state.pendingApprovals.isEmpty {
                        Text("\(state.pendingApprovals.count)")
                            .font(.caption.bold())
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.orange.opacity(0.22))
                            .foregroundStyle(.orange)
                            .clipShape(Capsule())
                    }
                }
                .tag(tab)
            }
            .listStyle(.sidebar)
            .safeAreaInset(edge: .bottom) {
                VStack(alignment: .leading, spacing: 6) {
                    Divider()
                    HStack(spacing: 6) {
                        Circle()
                            .fill(state.isConnected ? Color.green : Color.red)
                            .frame(width: 8, height: 8)
                        Text(state.isConnected ? "Embedded Engine Ready" : "Starting Engine...")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        Button {
                            Task { await state.refreshAll() }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                        }
                        .buttonStyle(.borderless)
                        .help("Refresh engine state")
                    }
                    if let h = state.health {
                        Text("\(h.connectors) connectors · \(h.tools) tools")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(10)
            }
            .navigationTitle("Assistant")
        } detail: {
            Group {
                switch state.selectedTab {
                case .goals:
                    GoalsView(state: state)
                case .approvals:
                    ApprovalsView(state: state)
                case .connectors:
                    ConnectorsView(state: state)
                case .memory:
                    MemoryDreamView(state: state)
                case .audit:
                    AuditLogView(state: state)
                case .settings:
                    SettingsView(state: state)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

struct MenuBarQuickView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Chamfer")
                    .font(.headline)
                Spacer()
                Circle()
                    .fill(state.isConnected ? Color.green : Color.red)
                    .frame(width: 8, height: 8)
                Text(state.isConnected ? "Local" : "Starting")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 8) {
                Button {
                    Task { await state.selectExperience(.assistant) }
                    NSApp.activate(ignoringOtherApps: true)
                } label: {
                    Label("Assistant", systemImage: "sparkles").frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    Task { await state.selectExperience(.coder) }
                    NSApp.activate(ignoringOtherApps: true)
                } label: {
                    Label("Coder", systemImage: "chevron.left.forwardslash.chevron.right").frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }

            HStack(spacing: 6) {
                TextField("Quick Assistant Goal...", text: $state.quickPrompt)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { submit() }
                Button("Run") { submit() }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.isSubmittingGoal || state.quickPrompt.trimmingCharacters(in: .whitespaces).isEmpty)
            }

            if !state.pendingApprovals.isEmpty {
                Divider()
                Text("Pending Approvals (\(state.pendingApprovals.count))")
                    .font(.caption.bold())
                    .foregroundStyle(.orange)
                ForEach(state.pendingApprovals.prefix(3)) { appr in
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(appr.toolName)
                                .font(.caption.monospaced().bold())
                            Text(appr.reason)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Button("Review") {
                            state.experience = .assistant
                            state.selectedTab = .approvals
                            NSApp.activate(ignoringOtherApps: true)
                        }
                        .font(.caption)
                    }
                }
            }

            Divider()
            HStack {
                Button("Open Chamfer") {
                    NSApp.activate(ignoringOtherApps: true)
                }
                Spacer()
                Button("Quit") {
                    chamfer_agentd_stop_embedded()
                    NSApp.terminate(nil)
                }
            }
        }
    }

    private func submit() {
        let p = state.quickPrompt
        state.quickPrompt = ""
        Task { await state.submitGoal(p) }
    }
}
