import AppKit
import SwiftUI
import ChamferAgentCore
import CChamferAgentd

final class ChamferAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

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
        }
        self.appState = state
    }

    var body: some Scene {
        WindowGroup("Chamfer") {
            RootExperienceView(state: appState)
                .frame(minWidth: 960, minHeight: 680)
                .task {
                    appState.start()
                }
        }
        .windowStyle(.titleBar)
        .windowToolbarStyle(.unified(showsTitle: false))
        .defaultSize(width: 1180, height: 780)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Chat") {
                    appState.startNewChat()
                }
                .keyboardShortcut("n", modifiers: .command)

                Button("Open Project Folder…") {
                    if let folder = pickProjectFolder() {
                        Task { await appState.selectExperience(.coder, openRepoPath: folder) }
                    }
                }
                .keyboardShortcut("o", modifiers: .command)
            }
            CommandMenu("Workspace") {
                Button("Personal Assistant") {
                    Task { await appState.selectExperience(.assistant) }
                }
                .keyboardShortcut("1", modifiers: .command)

                Button("Coding Workspace") {
                    Task { await appState.selectExperience(.coder) }
                }
                .keyboardShortcut("2", modifiers: .command)

                Divider()

                Button("Settings…") {
                    appState.ui.showSettingsSheet = true
                }
                .keyboardShortcut(",", modifiers: .command)
            }
            CommandMenu("View") {
                Button("Larger Text") {
                    appState.ui.increaseTextSize()
                }
                .keyboardShortcut("+", modifiers: .command)

                Button("Smaller Text") {
                    appState.ui.decreaseTextSize()
                }
                .keyboardShortcut("-", modifiers: .command)

                Button("Reset Text Size") {
                    appState.ui.resetTextSize()
                }
                .keyboardShortcut("0", modifiers: .command)
            }
        }

        Settings {
            SettingsView(state: appState)
                .frame(width: 680, height: 540)
        }

        MenuBarExtra {
            MenuBarQuickView(state: appState)
                .frame(width: 340)
                .padding(14)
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
            } else if state.experience == .coder {
                CoderWorkspaceView(state: state)
                    .toolbar { unifiedToolbar }
            } else {
                AssistantSplitView(state: state)
                    .toolbar { unifiedToolbar }
            }
        }
        .overlay(alignment: .bottomTrailing) {
            ToastOverlay(ui: state.ui)
        }
        .sheet(isPresented: $state.ui.showSettingsSheet) {
            SettingsSheetContainer(state: state)
        }
    }

    @ToolbarContentBuilder
    private var unifiedToolbar: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            if state.experience == .assistant {
                Button {
                    state.startNewChat()
                } label: {
                    Label("New Chat", systemImage: "square.and.pencil")
                }
                .help("New Chat (⌘N)")
            } else {
                Button {
                    if let folder = pickProjectFolder() {
                        Task { await state.openRepoFolder(path: folder) }
                    }
                } label: {
                    Label("Open Folder", systemImage: "folder")
                }
                .help("Open Project Folder (⌘O)")
            }
        }

        ToolbarItem(placement: .principal) {
            Picker(
                "Workspace",
                selection: Binding(
                    get: { state.experience },
                    set: { next in
                        Task { await state.selectExperience(next) }
                    }
                )
            ) {
                Text("Assistant").tag(AppExperience.assistant)
                Text("Coder").tag(AppExperience.coder)
            }
            .pickerStyle(.segmented)
            .frame(width: 210)
        }

        ToolbarItemGroup(placement: .primaryAction) {
            ModelStatusPillButton(state: state)

            Button {
                state.ui.showSettingsSheet = true
            } label: {
                Image(systemName: "gearshape")
            }
            .help("Settings (⌘,)")
        }
    }
}

struct ModelStatusPillButton: View {
    @Bindable var state: AgentAppState

    private var pillMeta: (color: Color, label: String, spinning: Bool) {
        let friendly = ChamferTheme.friendlyModelName(state.activeModelSlug)
        guard let rt = state.runtimeStatus else {
            return (state.isConnected ? .green : .orange, state.isConnected ? friendly : "Starting…", !state.isConnected)
        }
        switch rt.state {
        case "missing_runtime":
            return (.orange, "Setup Needed", false)
        case "starting":
            if !rt.modelCachedLocally {
                return (.blue, "Downloading…", true)
            }
            return (.purple, "Loading \(friendly)…", true)
        case "error":
            return (.red, "Model Offline", false)
        case "ready":
            return (.green, friendly, false)
        default:
            return (state.health?.mlxRunning == true ? .green : .secondary, friendly, false)
        }
    }

    var body: some View {
        let meta = pillMeta
        Button {
            state.ui.showEnginePopover.toggle()
        } label: {
            HStack(spacing: 6) {
                if meta.spinning {
                    ProgressView()
                        .controlSize(.mini)
                        .scaleEffect(0.75)
                } else {
                    Circle()
                        .fill(meta.color)
                        .frame(width: 7, height: 7)
                }
                Text(meta.label)
                    .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                    .foregroundStyle(.primary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 4)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(Capsule())
            .overlay(
                Capsule()
                    .stroke(ChamferTheme.hairline, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .popover(isPresented: $state.ui.showEnginePopover, arrowEdge: .bottom) {
            LocalEnginePopover(state: state)
        }
        .help("Local AI runtime status")
    }
}

struct AssistantSplitView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        NavigationSplitView {
            List {
                // Primary New Chat button
                Section {
                    Button {
                        state.startNewChat()
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: "plus.circle.fill")
                                .foregroundStyle(.tint)
                            Text("New Chat")
                                .font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .medium))
                            Spacer()
                            Text("⌘N")
                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                .foregroundStyle(.tertiary)
                        }
                        .padding(.vertical, 3)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }

                // Conversations (ChatGPT / Claude Desktop thread list)
                if !state.goals.isEmpty {
                    Section("Recent") {
                        ForEach(state.goals) { goal in
                            let isSelected = state.selectedTab == .chat && state.ui.activeGoalId == goal.id
                            Button {
                                state.selectChatThread(goal.id)
                            } label: {
                                HStack(spacing: 8) {
                                    if goal.status == .waitingApproval {
                                        Circle()
                                            .fill(Color.orange)
                                            .frame(width: 7, height: 7)
                                    } else if goal.status == .running {
                                        ProgressView()
                                            .controlSize(.mini)
                                            .scaleEffect(0.65)
                                    }
                                    Text(goal.displayTitle)
                                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                                        .lineLimit(1)
                                        .foregroundStyle(isSelected ? .primary : .secondary)
                                    Spacer(minLength: 4)
                                    Text(ChamferTheme.relativeTime(goal.updatedAt))
                                        .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                        .foregroundStyle(.tertiary)
                                }
                                .padding(.vertical, 3)
                                .padding(.horizontal, 6)
                                .background(
                                    isSelected
                                        ? Color.accentColor.opacity(0.16)
                                        : Color.clear
                                )
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button(role: .destructive) {
                                    Task { await state.deleteGoal(goal.id) }
                                } label: {
                                    Label("Delete Conversation", systemImage: "trash")
                                }
                            }
                        }
                    }
                }

                // Workspace Sections (3 calm destinations)
                Section("Workspace") {
                    sidebarRow(
                        tab: .approvals,
                        title: "Approvals",
                        icon: "checkmark.shield",
                        badgeCount: state.pendingApprovals.count,
                        badgeColor: .orange
                    )
                    sidebarRow(
                        tab: .connectors,
                        title: "Connections",
                        icon: "cable.connector",
                        badgeCount: 0,
                        badgeColor: .secondary
                    )
                    sidebarRow(
                        tab: .memory,
                        title: "Memory",
                        icon: "brain.head.profile",
                        badgeCount: state.dreamStats?.undreamedPreferenceEpisodes ?? 0,
                        badgeColor: .purple
                    )
                }
            }
            .listStyle(.sidebar)
            .navigationSplitViewColumnWidth(min: 215, ideal: 245, max: 300)
        } detail: {
            VStack(spacing: 0) {
                RuntimeStatusBanner(state: state)
                    .padding(.horizontal, 20)
                    .padding(.top, 10)

                Group {
                    switch state.selectedTab {
                    case .chat:
                        GoalsView(state: state)
                    case .approvals:
                        ApprovalsView(state: state)
                    case .connectors:
                        ConnectorsView(state: state)
                    case .memory:
                        MemoryDreamView(state: state)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }

    @ViewBuilder
    private func sidebarRow(
        tab: AppTab,
        title: String,
        icon: String,
        badgeCount: Int,
        badgeColor: Color
    ) -> some View {
        let isSelected = state.selectedTab == tab
        Button {
            state.selectedTab = tab
        } label: {
            HStack(spacing: 8) {
                Label(title, systemImage: icon)
                    .font(ChamferTheme.uiFont(state.ui.fontDelta))
                    .foregroundStyle(isSelected ? .primary : .secondary)
                Spacer()
                if badgeCount > 0 {
                    Text("\(badgeCount)")
                        .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .semibold))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(badgeColor.opacity(0.18))
                        .foregroundStyle(badgeColor)
                        .clipShape(Capsule())
                }
            }
            .padding(.vertical, 3)
            .padding(.horizontal, 6)
            .background(isSelected ? Color.accentColor.opacity(0.16) : Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}

struct SettingsSheetContainer: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Settings")
                    .font(.headline)
                Spacer()
                Button("Done") {
                    state.ui.showSettingsSheet = false
                }
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            Divider()
            SettingsView(state: state)
        }
        .frame(width: 680, height: 560)
    }
}

struct MenuBarQuickView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Chamfer")
                    .font(.headline)
                Spacer()
                Circle()
                    .fill(state.isConnected ? Color.green : Color.orange)
                    .frame(width: 7, height: 7)
                Text(ChamferTheme.friendlyModelName(state.activeModelSlug))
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
                TextField("Ask Chamfer…", text: $state.quickPrompt)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { submit() }
                Button {
                    submit()
                } label: {
                    Image(systemName: "arrow.up")
                }
                .buttonStyle(.borderedProminent)
                .disabled(state.isSubmittingGoal || state.quickPrompt.trimmingCharacters(in: .whitespaces).isEmpty)
            }

            if !state.pendingApprovals.isEmpty {
                Divider()
                Text("Needs Approval (\(state.pendingApprovals.count))")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.orange)
                ForEach(state.pendingApprovals.prefix(3)) { appr in
                    let meta = ChamferTheme.actionMeta(for: appr.toolName)
                    HStack {
                        Image(systemName: meta.icon)
                            .foregroundStyle(meta.tint)
                            .font(.caption)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(meta.title)
                                .font(.caption.weight(.medium))
                            Text(appr.reason)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Spacer()
                        Button("Review") {
                            state.selectChatThread(appr.goalId)
                            NSApp.activate(ignoringOtherApps: true)
                        }
                        .font(.caption)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
            }

            Divider()
            HStack {
                Button("Open Chamfer") {
                    NSApp.activate(ignoringOtherApps: true)
                }
                .buttonStyle(.borderless)
                Spacer()
                Button("Quit") {
                    chamfer_agentd_stop_embedded()
                    NSApp.terminate(nil)
                }
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
            }
        }
    }

    private func submit() {
        let p = state.quickPrompt
        state.quickPrompt = ""
        NSApp.activate(ignoringOtherApps: true)
        Task { await state.submitGoal(p) }
    }
}
