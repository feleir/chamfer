import AppKit
import SwiftUI
import ChamferAgentCore

struct ExperiencePickerView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(spacing: 28) {
            Spacer()

            VStack(spacing: 8) {
                Image(systemName: "cube.transparent.fill")
                    .font(.system(size: 46))
                    .foregroundStyle(.tint)
                Text("Welcome to Chamfer")
                    .font(.largeTitle.bold())
                Text("100% local Apple Silicon AI · Choose your workspace — switch anytime in the toolbar.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 20) {
                // Card 1: Personal Assistant
                VStack(alignment: .leading, spacing: 14) {
                    HStack {
                        Image(systemName: "sparkles")
                            .font(.title)
                            .foregroundStyle(.purple)
                        Spacer()
                        Text("30B Assistant MoE")
                            .font(.caption.bold())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.purple.opacity(0.16))
                            .foregroundStyle(.purple)
                            .clipShape(Capsule())
                    }

                    Text("Personal Assistant")
                        .font(.title2.bold())
                    Text("Triage Gmail & Slack, manage macOS Calendar & Reminders, plug in 15-line TOML or Seatbelt MCP connectors, review every external action in the Approval Queue, and learn your style via Personal Dreaming.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    Text(state.config.model)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)

                    Spacer()

                    Button {
                        Task { await state.selectExperience(.assistant) }
                    } label: {
                        Text("Open Personal Assistant")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.purple)
                    .controlSize(.large)
                }
                .padding(22)
                .frame(width: 390, height: 310)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(Color.purple.opacity(0.25), lineWidth: 1)
                )

                // Card 2: Coding Workspace
                VStack(alignment: .leading, spacing: 14) {
                    HStack {
                        Image(systemName: "chevron.left.forwardslash.chevron.right")
                            .font(.title)
                            .foregroundStyle(.blue)
                        Spacer()
                        Text("30B Coder MoE")
                            .font(.caption.bold())
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.blue.opacity(0.16))
                            .foregroundStyle(.blue)
                            .clipShape(Capsule())
                    }

                    Text("Coding Workspace")
                        .font(.title2.bold())
                    Text("Low-token Rust coding engine with Tree-sitter PageRank RepoMap, OS kernel-sandboxed unit tests, autonomous multi-subagent waves, live Git diff review, and offline Code Dreaming.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)

                    Text(state.config.coderModel)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)

                    if !state.recentRepos.isEmpty {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                ForEach(state.recentRepos.prefix(3), id: \.self) { path in
                                    Button(URL(fileURLWithPath: path).lastPathComponent) {
                                        Task { await state.selectExperience(.coder, openRepoPath: path) }
                                    }
                                    .font(.caption)
                                    .buttonStyle(.bordered)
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
                            Label("Open Folder...", systemImage: "folder")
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
                .frame(width: 390, height: 310)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 14))
                .overlay(
                    RoundedRectangle(cornerRadius: 14)
                        .stroke(Color.blue.opacity(0.25), lineWidth: 1)
                )
            }

            HStack(spacing: 12) {
                Circle()
                    .fill(state.isConnected ? Color.green : Color.orange)
                    .frame(width: 8, height: 8)
                Text(state.isConnected ? "Embedded Rust Engine Ready · Single-Slot 16 GB MLX Auto-Swap" : "Booting Embedded Rust Engine...")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

@MainActor
func pickProjectFolder() -> String? {
    let panel = NSOpenPanel()
    panel.canChooseDirectories = true
    panel.canChooseFiles = false
    panel.allowsMultipleSelection = false
    panel.prompt = "Open Workspace"
    panel.message = "Choose a local repository or project folder for Chamfer Coder"
    return panel.runModal() == .OK ? panel.url?.path : nil
}
