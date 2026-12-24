import AppKit
import SwiftUI
import ChamferAgentCore

struct ConnectorsView: View {
    @Bindable var state: AgentAppState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Connectors & macOS Keychain")
                            .font(.title2.bold())
                        Text("First-party Gmail & Slack + pluggable 15-line declarative TOML & MCP stdio connectors. All credentials live strictly in macOS Keychain.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        state.showAddTomlSheet = true
                    } label: {
                        Label("Add TOML Connector", systemImage: "plus")
                    }
                    .buttonStyle(.borderedProminent)
                }

                // Active Connectors Grid
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 270), spacing: 12)], spacing: 12) {
                    ForEach(state.connectors) { conn in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(conn.displayName)
                                    .font(.headline)
                                Spacer()
                                Text(conn.demoMode ? "Demo Sandbox" : (conn.configured ? "Live Keychain" : "Unconfigured"))
                                    .font(.caption2.bold())
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background((conn.configured ? Color.green : Color.orange).opacity(0.18))
                                    .foregroundStyle(conn.configured ? .green : .orange)
                                    .clipShape(Capsule())
                            }
                            Text("id: \(conn.id) · kind: \(conn.kind) · \(conn.toolCount) tools")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                            if let svc = conn.keychainService {
                                Text("Keychain: \(svc)")
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                            }
                            if !conn.allowedHosts.isEmpty {
                                Text("Allowed hosts: \(conn.allowedHosts.joined(separator: ", "))")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .padding(12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color(nsColor: .controlBackgroundColor))
                        .clipShape(RoundedRectangle(cornerRadius: 10))
                    }
                }

                // Native macOS Keychain Setup for Gmail + Slack
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text("Configure macOS Keychain Credentials")
                            .font(.headline)
                        Spacer()
                        Button {
                            Task {
                                if let url = await state.beginGmailOAuth() {
                                    NSWorkspace.shared.open(url)
                                }
                            }
                        } label: {
                            Label("Sign in with Google (OAuth PKCE)", systemImage: "person.badge.key.fill")
                        }
                        .buttonStyle(.bordered)
                    }

                    HStack(spacing: 8) {
                        SecureField("Gmail OAuth Access Token (saved to chamfer.gmail.token)", text: $state.gmailTokenInput)
                            .textFieldStyle(.roundedBorder)
                        Button("Save Gmail Token") {
                            let tok = state.gmailTokenInput
                            state.gmailTokenInput = ""
                            Task { await state.saveSecret(service: "chamfer.gmail.token", token: tok) }
                        }
                        .disabled(state.gmailTokenInput.trimmingCharacters(in: .whitespaces).isEmpty)
                    }

                    HStack(spacing: 8) {
                        SecureField("Slack Bot/User Token xoxb-... (saved to chamfer.slack.token)", text: $state.slackTokenInput)
                            .textFieldStyle(.roundedBorder)
                        Button("Save Slack Token") {
                            let tok = state.slackTokenInput
                            state.slackTokenInput = ""
                            Task { await state.saveSecret(service: "chamfer.slack.token", token: tok) }
                        }
                        .disabled(state.slackTokenInput.trimmingCharacters(in: .whitespaces).isEmpty)
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))

                // Registered Tools Table
                VStack(alignment: .leading, spacing: 8) {
                    Text("Registered Tools (\(state.tools.count))")
                        .font(.headline)
                    ForEach(state.tools) { tool in
                        HStack(alignment: .firstTextBaseline) {
                            Text(tool.name)
                                .font(.caption.monospaced().bold())
                                .frame(width: 190, alignment: .leading)
                            Text(tool.riskTier.displayLabel)
                                .font(.caption2)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.secondary.opacity(0.15))
                                .clipShape(Capsule())
                                .frame(width: 105, alignment: .leading)
                            Text(tool.description)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                        }
                        .padding(.vertical, 2)
                        Divider()
                    }
                }
                .padding(14)
                .background(Color(nsColor: .controlBackgroundColor))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .padding()
        }
        .sheet(isPresented: $state.showAddTomlSheet) {
            AddDeclarativeConnectorSheet(state: state)
        }
    }
}

private struct AddDeclarativeConnectorSheet: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Install Declarative TOML Connector")
                .font(.title3.bold())
            TextField("Filename (e.g. github_issues.toml)", text: $state.newTomlFilename)
                .textFieldStyle(.roundedBorder)
            TextEditor(text: $state.newTomlContent)
                .font(.system(.caption, design: .monospaced))
                .frame(minHeight: 260)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(Color.secondary.opacity(0.25)))
            HStack {
                Button("Cancel") { state.showAddTomlSheet = false }
                Spacer()
                Button("Install & Load Now") {
                    let fname = state.newTomlFilename
                    let content = state.newTomlContent
                    Task {
                        await state.installDeclarativeConnector(filename: fname, toml: content)
                        state.showAddTomlSheet = false
                    }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(18)
        .frame(width: 560, height: 420)
    }
}
