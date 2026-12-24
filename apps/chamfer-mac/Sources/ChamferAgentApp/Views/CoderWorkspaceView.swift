import AppKit
import SwiftUI
import ChamferAgentCore

struct CoderWorkspaceView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        NavigationSplitView {
            List {
                // Active Repository Section
                Section("Active Project") {
                    if let repo = state.activeRepo {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 6) {
                                Image(systemName: "folder.fill")
                                    .foregroundStyle(.blue)
                                Text(repo.repoName)
                                    .font(ChamferTheme.headingFont(state.ui.fontDelta))
                                    .lineLimit(1)
                            }
                            HStack(spacing: 6) {
                                Label(repo.branch, systemImage: "arrow.triangle.branch")
                                    .font(ChamferTheme.monoFont(state.ui.fontDelta))
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(Color.blue.opacity(0.14))
                                    .foregroundStyle(.blue)
                                    .clipShape(Capsule())

                                if !repo.dirtyFiles.isEmpty {
                                    Text("\(repo.dirtyFiles.count) modified")
                                        .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                        .foregroundStyle(.orange)
                                }
                            }
                            Text("\(repo.indexedFiles) files · \(repo.totalSymbols) symbols")
                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 4)

                        Button {
                            if let folder = pickProjectFolder() {
                                Task { await state.openRepoFolder(path: folder) }
                            }
                        } label: {
                            Label("Switch Folder…", systemImage: "folder.badge.plus")
                        }
                        .buttonStyle(.borderless)
                        .font(.caption)
                    } else {
                        Button {
                            if let folder = pickProjectFolder() {
                                Task { await state.openRepoFolder(path: folder) }
                            }
                        } label: {
                            Label("Open Project Folder…", systemImage: "folder.badge.plus")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    }
                }

                // Recent Repositories
                if !state.recentRepos.isEmpty {
                    Section("Recent Projects") {
                        ForEach(state.recentRepos, id: \.self) { path in
                            let isCurrent = state.activeRepo?.repoPath == path
                            Button {
                                Task { await state.openRepoFolder(path: path) }
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: "folder")
                                        .font(.caption)
                                        .foregroundStyle(isCurrent ? Color.accentColor : Color.secondary)
                                    Text(URL(fileURLWithPath: path).lastPathComponent)
                                        .font(.callout)
                                        .lineLimit(1)
                                        .foregroundStyle(isCurrent ? .primary : .secondary)
                                    Spacer()
                                }
                                .padding(.vertical, 2)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(path)
                        }
                    }
                }

                // Repository Tools
                if state.activeRepo != nil {
                    Section("Tools") {
                        Button {
                            state.showRepoMapPreview.toggle()
                        } label: {
                            HStack {
                                Label("RepoMap Inspector", systemImage: "sidebar.right")
                                Spacer()
                                if state.showRepoMapPreview {
                                    Image(systemName: "checkmark")
                                        .font(.caption2)
                                        .foregroundStyle(.tint)
                                }
                            }
                        }
                        .buttonStyle(.plain)

                        Button {
                            Task { await state.runCodeDream() }
                        } label: {
                            HStack {
                                Label("Run Code Dream", systemImage: "moon.stars")
                                Spacer()
                                if state.isRunningCodeDream {
                                    ProgressView().controlSize(.mini)
                                }
                            }
                        }
                        .buttonStyle(.plain)
                        .disabled(state.isRunningCodeDream)

                        Button {
                            Task { await state.clearCoderChat() }
                        } label: {
                            Label("Clear Context", systemImage: "trash")
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .listStyle(.sidebar)
            .navigationSplitViewColumnWidth(min: 215, ideal: 245, max: 300)
        } detail: {
            VStack(spacing: 0) {
                RuntimeStatusBanner(state: state)
                    .padding(.horizontal, 20)
                    .padding(.top, 10)

                // Interactive Plan Preview Banner
                if let plan = state.coderPlanPreview, !plan.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Label("Proposed Execution Plan", systemImage: "list.bullet.indent")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(.blue)
                            Spacer()
                            Button("Dismiss") { state.coderPlanPreview = nil }
                                .buttonStyle(.borderless)
                                .font(.caption)
                            Button("Build Plan") {
                                state.coderPlanPreview = nil
                                state.coderForceSubagents = true
                                Task { await state.runCoderTask() }
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                        }
                        ScrollView {
                            Text(plan)
                                .font(.system(.caption, design: .monospaced))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(maxHeight: 140)
                    }
                    .padding(14)
                    .background(Color.blue.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .padding(.horizontal, 24)
                    .padding(.top, 12)
                }

                // Main Run History Canvas
                if state.activeRepo == nil {
                    ContentUnavailableView(
                        "Open a Local Repository",
                        systemImage: "folder.badge.plus",
                        description: Text("Click Open Project Folder in the sidebar (or run `chamfer app .` in Terminal) to start coding locally.")
                    )
                } else if state.coderRuns.isEmpty && !state.isRunningCoder {
                    ContentUnavailableView(
                        "Ready in \(state.activeRepo?.repoName ?? "Workspace")",
                        systemImage: "chevron.left.forwardslash.chevron.right",
                        description: Text("Describe a bug fix, feature, or question below. Chamfer runs inside an isolated Git worktree and shows every verified diff.")
                    )
                } else {
                    ScrollView {
                        LazyVStack(spacing: 16) {
                            ForEach(state.coderRuns.reversed()) { run in
                                CoderRunCard(
                                    state: state,
                                    run: run,
                                    showDiff: Binding(
                                        get: { state.expandedCoderRunIds.contains(run.id) },
                                        set: { open in
                                            if open {
                                                state.expandedCoderRunIds.insert(run.id)
                                            } else {
                                                state.expandedCoderRunIds.remove(run.id)
                                            }
                                        }
                                    )
                                )
                            }
                            if state.isRunningCoder {
                                HStack(spacing: 10) {
                                    ProgressView().controlSize(.small)
                                    Text("Running in kernel-sandboxed Git worktree…")
                                        .font(.callout)
                                        .foregroundStyle(.secondary)
                                    Spacer()
                                }
                                .padding(14)
                                .chamferCard()
                            }
                        }
                        .frame(maxWidth: 820)
                        .padding(24)
                        .frame(maxWidth: .infinity)
                    }
                }
            }
            .safeAreaInset(edge: .bottom) {
                CoderComposerBar(state: state)
            }
            .inspector(isPresented: $state.showRepoMapPreview) {
                RepoMapInspectorView(repo: state.activeRepo)
                    .inspectorColumnWidth(min: 260, ideal: 320, max: 440)
            }
        }
    }
}

private struct CoderComposerBar: View {
    @Bindable var state: AgentAppState

    private var canRun: Bool {
        state.activeRepo != nil
            && !state.isRunningCoder
            && !state.coderPromptText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(spacing: 6) {
            HStack(alignment: .bottom, spacing: 8) {
                TextField(
                    state.activeRepo == nil
                        ? "Open a project folder to begin…"
                        : "Ask about this repo, fix a bug, or implement a feature…",
                    text: $state.coderPromptText,
                    axis: .vertical
                )
                .textFieldStyle(.plain)
                .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                .lineLimit(1...5)
                .disabled(state.isRunningCoder || state.activeRepo == nil)
                .onSubmit {
                    if canRun { Task { await state.runCoderTask() } }
                }
                .padding(.vertical, 6)
                .padding(.leading, 6)

                Button {
                    state.ui.showCoderOptionsPopover.toggle()
                } label: {
                    Image(systemName: "slider.horizontal.3")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.plain)
                .popover(isPresented: $state.ui.showCoderOptionsPopover, arrowEdge: .top) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Execution Options")
                            .font(.headline)
                        Toggle("Auto-apply verified patches", isOn: $state.coderAutoApply)
                        Toggle("Run sandboxed unit tests", isOn: $state.coderVerify)
                        Toggle("Force parallel subagent waves", isOn: $state.coderForceSubagents)
                    }
                    .padding(14)
                    .frame(width: 250)
                }
                .help("Execution options")

                Button {
                    Task { await state.planCoderTask() }
                } label: {
                    if state.isPlanningCoder {
                        ProgressView().controlSize(.mini)
                    } else {
                        Text("Plan")
                            .font(.caption.weight(.medium))
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!canRun || state.isPlanningCoder)

                Button {
                    Task { await state.runCoderTask() }
                } label: {
                    Group {
                        if state.isRunningCoder {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: "arrow.up")
                                .font(.callout.weight(.semibold))
                                .foregroundStyle(.white)
                        }
                    }
                    .frame(width: 30, height: 30)
                    .background(canRun ? Color.accentColor : Color.secondary.opacity(0.3))
                    .clipShape(Circle())
                }
                .buttonStyle(.plain)
                .disabled(!canRun)
                .help("Run Coder (Return)")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(nsColor: .textBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: ChamferTheme.radiusComposer, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: ChamferTheme.radiusComposer, style: .continuous)
                    .stroke(ChamferTheme.hairline, lineWidth: 1)
            )
            .frame(maxWidth: 820)
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity)
        .background(.bar)
    }
}

private struct RepoMapInspectorView: View {
    let repo: RepoOverview?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("RepoMap Inspector")
                .font(.headline)
            if let repo {
                Text(repo.repoPath)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                HStack(spacing: 8) {
                    Label("\(repo.indexedFiles) files", systemImage: "doc.text")
                    Label("\(repo.totalSymbols) symbols", systemImage: "curlybraces")
                }
                .font(.caption)
                .foregroundStyle(.secondary)
                Divider()
                ScrollView {
                    Text(repo.repomapPreview.isEmpty ? "No source symbols indexed yet." : repo.repomapPreview)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                Text("Open a folder to inspect its Tree-sitter PageRank symbol index.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
            }
        }
        .padding(14)
    }
}

private struct CoderRunCard: View {
    @Bindable var state: AgentAppState
    let run: CoderRunRecord
    @Binding var showDiff: Bool

    private var badgeColor: Color {
        if run.verifiedOk == true { return .green }
        if run.verifiedOk == false { return .red }
        return .blue
    }

    private var badgeText: String {
        if run.verifiedOk == true { return "Verified (\(run.testsPassed) passed)" }
        if run.verifiedOk == false { return "Failed (\(run.testsFailed) failed)" }
        return run.status.capitalized
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 10) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(run.prompt)
                        .font(ChamferTheme.headingFont(state.ui.fontDelta))
                    HStack(spacing: 8) {
                        Text(run.executionMode.uppercased())
                            .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .semibold))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.secondary.opacity(0.14))
                            .clipShape(Capsule())
                        if run.tokensPerSec > 0 {
                            Label(
                                String(format: "%.1f tok/s", run.tokensPerSec),
                                systemImage: "gauge.with.dots.needle.67percent"
                            )
                            .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium).monospacedDigit())
                            .foregroundStyle(.blue)
                        }
                        Text("\(run.totalTokens) tok (\(run.outputTokens) out)")
                            .font(ChamferTheme.monoFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                        if run.durationMs > 0 {
                            Text(String(format: "%.1fs", Double(run.durationMs) / 1000.0))
                                .font(ChamferTheme.metaFont(state.ui.fontDelta).monospacedDigit())
                                .foregroundStyle(.tertiary)
                        }
                        if let tier = run.combineTier {
                            Text("merge: \(tier)")
                                .font(ChamferTheme.monoFont(state.ui.fontDelta))
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer()
                Text(badgeText)
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 3)
                    .background(badgeColor.opacity(0.16))
                    .foregroundStyle(badgeColor)
                    .clipShape(Capsule())
            }

            if !run.subagents.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(run.subagents) { sub in
                            Text("W\(sub.wave) \(sub.agentId): \(sub.filesChanged.joined(separator: ", "))")
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.purple.opacity(0.12))
                                .foregroundStyle(.purple)
                                .clipShape(Capsule())
                        }
                    }
                }
            }

            if let text = run.responseText, !text.isEmpty {
                Text(LocalizedStringKey(text))
                    .font(ChamferTheme.bodyFont(state.ui.fontDelta))
                    .lineSpacing(4)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if !run.unifiedDiff.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Button {
                            showDiff.toggle()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: showDiff ? "chevron.down" : "chevron.right")
                                    .font(.caption2)
                                Text("Diff · \(run.filesChanged.count) \(run.filesChanged.count == 1 ? "file" : "files") (\(run.filesChanged.joined(separator: ", ")))")
                                    .font(.caption.weight(.medium))
                                    .lineLimit(1)
                            }
                            .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)

                        Spacer()

                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(run.unifiedDiff, forType: .string)
                            state.ui.copiedDiffRunId = run.id
                            state.showToast("Copied unified diff.")
                        } label: {
                            Label(
                                state.ui.copiedDiffRunId == run.id ? "Copied" : "Copy Diff",
                                systemImage: state.ui.copiedDiffRunId == run.id ? "checkmark" : "doc.on.doc"
                            )
                            .font(.caption2)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }

                    if showDiff {
                        ScrollView([.horizontal, .vertical]) {
                            VStack(alignment: .leading, spacing: 1) {
                                ForEach(Array(run.unifiedDiff.components(separatedBy: "\n").enumerated()), id: \.offset) { _, line in
                                    Text(line.isEmpty ? " " : line)
                                        .font(ChamferTheme.monoFont(state.ui.fontDelta))
                                        .foregroundStyle(diffLineColor(line))
                                        .padding(.horizontal, 6)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(diffLineBg(line))
                                }
                            }
                            .padding(.vertical, 6)
                        }
                        .frame(maxHeight: 260)
                        .background(ChamferTheme.subtleBackground)
                        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(ChamferTheme.hairline, lineWidth: 1))
                    }
                }
            }

            if !run.verifyOutput.isEmpty {
                DisclosureGroup("Sandboxed Test Output") {
                    Text(run.verifyOutput)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .background(ChamferTheme.subtleBackground)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .chamferCard()
    }

    private func diffLineColor(_ line: String) -> Color {
        if line.hasPrefix("+") && !line.hasPrefix("+++") { return .green }
        if line.hasPrefix("-") && !line.hasPrefix("---") { return .red }
        if line.hasPrefix("@@") { return .blue }
        return .primary
    }

    private func diffLineBg(_ line: String) -> Color {
        if line.hasPrefix("+") && !line.hasPrefix("+++") { return Color.green.opacity(0.08) }
        if line.hasPrefix("-") && !line.hasPrefix("---") { return Color.red.opacity(0.08) }
        return .clear
    }
}
