import AppKit
import SwiftUI
import ChamferAgentCore

struct CoderWorkspaceView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            // Project Header Bar
            HStack(spacing: 10) {
                Button {
                    if let folder = pickProjectFolder() {
                        Task { await state.openRepoFolder(path: folder) }
                    }
                } label: {
                    Label(state.activeRepo?.repoName ?? "Open Project Folder...", systemImage: "folder.fill")
                }
                .buttonStyle(.borderedProminent)

                if !state.recentRepos.isEmpty {
                    Menu("Recent") {
                        ForEach(state.recentRepos, id: \.self) { path in
                            Button(path) {
                                Task { await state.openRepoFolder(path: path) }
                            }
                        }
                    }
                    .frame(maxWidth: 95)
                }

                if let repo = state.activeRepo {
                    HStack(spacing: 8) {
                        Label(repo.branch, systemImage: "arrow.triangle.branch")
                            .font(.caption.monospaced())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.blue.opacity(0.14))
                            .foregroundStyle(.blue)
                            .clipShape(Capsule())

                        Text("\(repo.indexedFiles) files · \(repo.totalSymbols) symbols")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                if state.activeRepo != nil {
                    Button {
                        state.showRepoMapPreview.toggle()
                    } label: {
                        Label("RepoMap", systemImage: "map")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        Task { await state.clearCoderChat() }
                    } label: {
                        Label("Clear Chat", systemImage: "trash")
                    }
                    .buttonStyle(.bordered)

                    Button {
                        Task { await state.runCodeDream() }
                    } label: {
                        if state.isRunningCodeDream {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Code Dream", systemImage: "moon.stars")
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(state.isRunningCodeDream)
                }
            }
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Optional Collapsible Tree-sitter RepoMap Preview
            if state.showRepoMapPreview, let repo = state.activeRepo {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("Tree-sitter + PageRank RepoMap (0 LLM Tokens) — \(repo.repoPath)")
                            .font(.caption.bold())
                        Spacer()
                        if !repo.dirtyFiles.isEmpty {
                            Text("\(repo.dirtyFiles.count) modified in git")
                                .font(.caption2.bold())
                                .foregroundStyle(.orange)
                        }
                    }
                    ScrollView {
                        Text(repo.repomapPreview.isEmpty ? "No source symbols indexed yet." : repo.repomapPreview)
                            .font(.system(.caption2, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 150)
                }
                .padding(12)
                .background(Color(nsColor: .textBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            // Coding Prompt & Controls
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    TextField("Ask about this repo, fix a bug, add a feature, or scaffold a full app...", text: $state.coderPromptText)
                        .textFieldStyle(.roundedBorder)
                        .disabled(state.isRunningCoder || state.activeRepo == nil)
                        .onSubmit {
                            Task { await state.runCoderTask() }
                        }

                    Button {
                        Task { await state.planCoderTask() }
                    } label: {
                        if state.isPlanningCoder {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Preview Plan", systemImage: "list.bullet.indent")
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(
                        state.activeRepo == nil ||
                        state.isPlanningCoder ||
                        state.isRunningCoder ||
                        state.coderPromptText.trimmingCharacters(in: .whitespaces).isEmpty
                    )

                    Button {
                        Task { await state.runCoderTask() }
                    } label: {
                        if state.isRunningCoder {
                            ProgressView().controlSize(.small).frame(width: 72)
                        } else {
                            Label("Run Coder", systemImage: "play.fill")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(
                        state.activeRepo == nil ||
                        state.isRunningCoder ||
                        state.coderPromptText.trimmingCharacters(in: .whitespaces).isEmpty
                    )
                }

                HStack(spacing: 16) {
                    Toggle("Auto-apply verified patches", isOn: $state.coderAutoApply)
                    Toggle("Kernel-sandboxed unit tests", isOn: $state.coderVerify)
                    Toggle("Force subagent waves", isOn: $state.coderForceSubagents)
                    Spacer()
                    Text(state.config.coderModel)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
                .font(.caption)
            }
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Interactive Plan Preview Banner
            if let plan = state.coderPlanPreview, !plan.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Label("Proposed Multi-Agent Execution Plan", systemImage: "list.bullet.indent")
                            .font(.caption.bold())
                            .foregroundStyle(.blue)
                        Spacer()
                        Button("Dismiss") { state.coderPlanPreview = nil }
                            .buttonStyle(.borderless)
                            .font(.caption)
                        Button("Build This Plan") {
                            state.coderPlanPreview = nil
                            state.coderForceSubagents = true
                            Task { await state.runCoderTask() }
                        }
                        .buttonStyle(.borderedProminent)
                        .font(.caption)
                    }
                    ScrollView {
                        Text(plan)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .frame(maxHeight: 140)
                }
                .padding(12)
                .background(Color.blue.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            // Coding Run History + Unified Diff Viewer
            if state.activeRepo == nil {
                ContentUnavailableView(
                    "Open a Local Project Folder",
                    systemImage: "folder.badge.plus",
                    description: Text("Click 'Open Folder...' above (or run `chamfer app .` from any terminal) to index the repository with Tree-sitter PageRank and start coding locally at $0.00.")
                )
            } else if state.coderRuns.isEmpty {
                ContentUnavailableView(
                    "Ready to Code in \(state.activeRepo?.repoName ?? "Workspace")",
                    systemImage: "chevron.left.forwardslash.chevron.right",
                    description: Text("Type a coding task or question above. Chamfer runs inside an isolated Git worktree + macOS Seatbelt kernel sandbox and shows every diff, test result, and token receipt.")
                )
            } else {
                ScrollView {
                    LazyVStack(spacing: 12) {
                        ForEach(state.coderRuns) { run in
                            CoderRunCard(
                                run: run,
                                showDiff: Binding(
                                    get: { state.expandedCoderRunIds.contains(run.id) || !run.unifiedDiff.isEmpty },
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
                    }
                }
            }
        }
        .padding()
    }
}

private struct CoderRunCard: View {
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
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(run.prompt)
                        .font(.headline)
                    HStack(spacing: 8) {
                        Text(run.executionMode.uppercased())
                            .font(.caption2.bold().monospaced())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.secondary.opacity(0.16))
                            .clipShape(Capsule())
                        Text("\(run.totalTokens) tok (\(run.inputTokens) in / \(run.outputTokens) out)")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        Text(String(format: "$%.4f", run.costUsd))
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                        if let tier = run.combineTier {
                            Text("merge: \(tier)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer()
                Text(badgeText)
                    .font(.caption.bold())
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(badgeColor.opacity(0.18))
                    .foregroundStyle(badgeColor)
                    .clipShape(Capsule())
            }

            if !run.subagents.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(run.subagents) { sub in
                            Text("W\(sub.wave) \(sub.agentId): \(sub.filesChanged.joined(separator: ", ")) (\(sub.status))")
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Color.purple.opacity(0.14))
                                .foregroundStyle(.purple)
                                .clipShape(Capsule())
                        }
                    }
                }
            }

            if let text = run.responseText, !text.isEmpty {
                Text(text)
                    .font(.callout)
                    .textSelection(.enabled)
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if !run.unifiedDiff.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Diff (\(run.filesChanged.joined(separator: ", ")))")
                        .font(.caption.bold())
                        .foregroundStyle(.secondary)
                    ScrollView {
                        VStack(alignment: .leading, spacing: 1) {
                            ForEach(Array(run.unifiedDiff.components(separatedBy: "\n").enumerated()), id: \.offset) { _, line in
                                Text(line.isEmpty ? " " : line)
                                    .font(.system(.caption2, design: .monospaced))
                                    .foregroundStyle(diffLineColor(line))
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(diffLineBg(line))
                            }
                        }
                        .padding(8)
                    }
                    .frame(maxHeight: 240)
                    .background(Color(nsColor: .textBackgroundColor))
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                }
            }

            if !run.verifyOutput.isEmpty {
                DisclosureGroup("Sandboxed Verification Output") {
                    Text(run.verifyOutput)
                        .font(.system(.caption2, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                }
                .font(.caption)
            }
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor))
        .clipShape(RoundedRectangle(cornerRadius: 10))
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
