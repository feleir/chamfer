import SwiftUI
import ChamferAgentCore

struct SettingsView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Settings & Policy")
                            .font(.title2.bold())
                        Text("Stored locally in \(state.configPath). Secrets never touch this file — credentials live strictly in macOS Keychain.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        Task { await state.saveConfig() }
                    } label: {
                        if state.isSavingConfig {
                            ProgressView().controlSize(.small)
                        } else {
                            Label("Save & Apply", systemImage: "checkmark.circle.fill")
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(state.isSavingConfig)
                }

                // Model & Runtime
                VStack(alignment: .leading, spacing: 10) {
                    Text("Experience & Local Models")
                        .font(.headline)

                    HStack {
                        Text("On Launch")
                            .frame(width: 150, alignment: .leading)
                        Picker("", selection: $state.config.defaultExperience) {
                            Text("Ask me (Experience Picker)").tag("picker")
                            Text("Personal Assistant").tag("assistant")
                            Text("Coding Workspace").tag("coder")
                        }
                        .labelsHidden()
                    }

                    HStack {
                        Text("Assistant Model")
                            .frame(width: 150, alignment: .leading)
                        TextField("vllm/chamfer-assistant-30b-k64-v1", text: $state.config.model)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                    }

                    HStack {
                        Text("Coder Model")
                            .frame(width: 150, alignment: .leading)
                        TextField("vllm/chamfer-qwen3-coder-30b-k64-v1", text: $state.config.coderModel)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                    }

                    HStack {
                        Text("Quick Preset")
                            .frame(width: 150, alignment: .leading)
                        Picker("", selection: $state.config.model) {
                            ForEach(state.recommendedModels, id: \.self) { m in
                                Text(m).tag(m)
                            }
                            if !state.recommendedModels.contains(state.config.model) {
                                Text(state.config.model).tag(state.config.model)
                            }
                        }
                        .labelsHidden()
                    }

                    Toggle("Auto-start & auto-swap single 16 GB Apple Silicon MLX slot", isOn: $state.config.autoStartMlx)
                    Toggle("Force Demo Sandbox Mode (ignore live Gmail/Slack/Calendar)", isOn: $state.config.demoMode)
                    Toggle("Offline Air-Gap Lock (block all cloud LLM endpoints)", isOn: $state.config.offline)
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                // Structural Safety & Policy
                VStack(alignment: .leading, spacing: 10) {
                    Text("Security Policy (Non-LLM Structural Guardrails)")
                        .font(.headline)

                    Toggle(
                        "Require manual Approval Queue confirmation even for clean Local Writes (drafts, notes, reminders)",
                        isOn: $state.config.requireApprovalForLocalWrite
                    )

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Disabled Tools (comma-separated blocklist, e.g. gmail_send, slack_post_message)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        TextField("None disabled", text: $state.deniedToolsInput)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                    }

                    VStack(alignment: .leading, spacing: 4) {
                        Text("Google OAuth Desktop Client ID (optional — enables 1-click Sign in with Google PKCE in Connectors)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        TextField("1234567890-xxxx.apps.googleusercontent.com", text: $state.gmailClientIdInput)
                            .textFieldStyle(.roundedBorder)
                            .font(.caption.monospaced())
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                // Seatbelt-Confined MCP stdio Servers
                VStack(alignment: .leading, spacing: 10) {
                    Text("Seatbelt-Confined MCP stdio Servers (\(state.config.mcpServers.count))")
                        .font(.headline)
                    Text("Configured MCP servers run inside macOS Seatbelt away from ~/.ssh, ~/.aws, and Keychains.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    ForEach(state.config.mcpServers) { srv in
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("\(srv.displayName) (\(srv.id))")
                                    .font(.callout.bold())
                                Text("\(srv.command) \(srv.args.joined(separator: " "))")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text(srv.allowNetwork ? "Network On" : "Network Denied")
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.secondary.opacity(0.15))
                                .clipShape(Capsule())
                        }
                        Divider()
                    }

                    HStack(spacing: 8) {
                        TextField("ID (e.g. notion)", text: $state.mcpIdInput)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 110)
                        TextField("Display Name", text: $state.mcpDisplayNameInput)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 140)
                        TextField("Command (e.g. npx)", text: $state.mcpCommandInput)
                            .textFieldStyle(.roundedBorder)
                            .frame(width: 120)
                        TextField("Args (space-separated)", text: $state.mcpArgsInput)
                            .textFieldStyle(.roundedBorder)
                    }

                    HStack {
                        Toggle("Allow outbound network in Seatbelt sandbox", isOn: $state.mcpAllowNetwork)
                        Spacer()
                        Button("Connect & Save MCP Server") {
                            Task { await state.addMcpServer() }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(
                            state.mcpIdInput.trimmingCharacters(in: .whitespaces).isEmpty ||
                            state.mcpCommandInput.trimmingCharacters(in: .whitespaces).isEmpty
                        )
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .padding()
        }
    }
}
