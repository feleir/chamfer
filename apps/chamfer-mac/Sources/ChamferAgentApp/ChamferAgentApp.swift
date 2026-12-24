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
        var boundPort: UInt16 = 7878
        let rc = chamfer_agentd_start_embedded(nil, &boundPort)
        if rc == 0 {
            state.daemonURLString = "http://127.0.0.1:\(boundPort)"
            state.statusMessage = "Embedded Chamfer engine ready on 127.0.0.1:\(boundPort)"
        }
        self.appState = state
    }

    var body: some Scene {
        WindowGroup("Chamfer Agent") {
            MainContentView(state: appState)
                .frame(minWidth: 980, minHeight: 680)
                .task {
                    appState.start()
                }
        }
        .defaultSize(width: 1140, height: 760)

        MenuBarExtra {
            MenuBarQuickView(state: appState)
                .frame(width: 360)
                .padding(12)
        } label: {
            let count = appState.pendingApprovals.count
            HStack(spacing: 4) {
                Image(systemName: count > 0 ? "shield.lefthalf.filled.badge.checkmark" : "sparkles")
                if count > 0 {
                    Text("\(count)")
                }
            }
        }
        .menuBarExtraStyle(.window)
    }
}

struct MainContentView: View {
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
                        Text(h.model)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Text("\(h.connectors) connectors · \(h.tools) tools")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(10)
            }
            .navigationTitle("Chamfer Agent")
        } detail: {
            VStack(spacing: 0) {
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
}

struct MenuBarQuickView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Chamfer Agent")
                    .font(.headline)
                Spacer()
                Circle()
                    .fill(state.isConnected ? Color.green : Color.red)
                    .frame(width: 8, height: 8)
                Text(state.isConnected ? "Local" : "Starting")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 6) {
                TextField("Ask Chamfer Agent...", text: $state.quickPrompt)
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
                            state.selectedTab = .approvals
                            NSApp.activate(ignoringOtherApps: true)
                        }
                        .font(.caption)
                    }
                }
            }

            Divider()
            HStack {
                Button("Open Window") {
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
