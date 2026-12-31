import AppKit
import SwiftUI
import ChamferAgentCore

struct ConnectorsView: View {
    @Bindable var state: AgentAppState

    private let slackManifestYAML = """
    display_information:
      name: Chamfer Local Assistant
      description: Private local Apple Silicon assistant with approval-gated posting
    oauth_config:
      scopes:
        bot:
          - channels:read
          - channels:history
          - groups:read
          - groups:history
          - im:read
          - im:history
          - im:write
          - users:read
          - users:read.email
          - chat:write
        user:
          - search:read
          - channels:read
          - channels:history
          - groups:read
          - groups:history
          - im:read
          - im:history
          - im:write
          - users:read
          - users:read.email
          - chat:write
    settings:
      org_deploy_enabled: false
      socket_mode_enabled: false
    """

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                // Header + Honest Sample Data Opt-In
                HStack(alignment: .center) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Connections")
                            .font(ChamferTheme.pageTitleFont(state.ui.fontDelta))
                        Text("Connect your accounts locally via macOS Keychain. Nothing leaves your Mac without approval.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()

                    Toggle(
                        "Try with Sample Data",
                        isOn: Binding(
                            get: { state.config.demoMode },
                            set: { next in
                                Task { await state.toggleSampleDataMode(next) }
                            }
                        )
                    )
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .help("Use built-in sample Gmail & Slack data to test Chamfer before connecting real accounts")
                }

                if state.config.demoMode {
                    HStack(spacing: 10) {
                        Image(systemName: "sparkles.rectangle.stack")
                            .foregroundStyle(.orange)
                        Text("Sample Data Mode is active — Gmail, Slack, Calendar & Reminders use built-in demo messages so you can test Chamfer safely before linking real accounts.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Turn Off") {
                            Task { await state.toggleSampleDataMode(false) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    .padding(12)
                    .background(Color.orange.opacity(0.10))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // Core Connections Gallery
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 290), spacing: 14)], spacing: 14) {
                    ForEach(state.connectors) { conn in
                        ConnectorCardView(state: state, connector: conn)
                    }
                }

                // Extensions: Declarative TOML & Seatbelt MCP Servers
                VStack(alignment: .leading, spacing: 12) {
                    HStack {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Extensions (TOML & MCP)")
                                .font(ChamferTheme.headingFont(state.ui.fontDelta))
                            Text("Add any REST API via 15-line TOML or connect local Seatbelt-confined MCP stdio servers.")
                                .font(ChamferTheme.uiFont(state.ui.fontDelta))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button {
                            state.showAddTomlSheet = true
                        } label: {
                            Label("Add TOML", systemImage: "doc.badge.plus")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)

                        Button {
                            state.ui.showAddMcpSheet = true
                        } label: {
                            Label("Add MCP Server", systemImage: "plus")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }

                    if state.config.mcpServers.isEmpty {
                        Text("No external MCP servers configured yet.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(Array(state.config.mcpServers.enumerated()), id: \.element.id) { idx, srv in
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(srv.displayName)
                                        .font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .medium))
                                    Text("\(srv.command) \(srv.args.joined(separator: " "))")
                                        .font(ChamferTheme.monoFont(state.ui.fontDelta))
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Text(srv.allowNetwork ? "Network Allowed" : "Offline Sandboxed")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(Color.secondary.opacity(0.14))
                                    .clipShape(Capsule())
                            }
                            if idx < state.config.mcpServers.count - 1 {
                                Divider()
                            }
                        }
                    }
                }
                .padding(16)
                .chamferCard()

                // Developer Tools Reference (collapsed by default)
                DisclosureGroup(
                    "Developer: Registered Tools (\(state.tools.count))",
                    isExpanded: $state.ui.showDeveloperToolsList
                ) {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(Array(state.tools.enumerated()), id: \.element.id) { idx, tool in
                            HStack(alignment: .firstTextBaseline, spacing: 10) {
                                Text(tool.name)
                                    .font(.caption.monospaced().weight(.medium))
                                    .frame(width: 190, alignment: .leading)
                                Text(tool.riskTier.displayLabel)
                                    .font(.caption2)
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(Color.secondary.opacity(0.14))
                                    .clipShape(Capsule())
                                    .frame(width: 108, alignment: .leading)
                                Text(tool.description)
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Spacer()
                            }
                            .padding(.vertical, 2)
                            if idx < state.tools.count - 1 {
                                Divider()
                            }
                        }
                    }
                    .padding(.top, 8)
                }
                .font(.callout.weight(.medium))
                .padding(16)
                .chamferCard()
            }
            .padding(24)
        }
        .sheet(
            isPresented: Binding(
                get: { state.ui.activeConnectSheet == "gmail" },
                set: { if !$0 { state.ui.activeConnectSheet = nil } }
            )
        ) {
            ConnectGmailSheet(state: state)
        }
        .sheet(
            isPresented: Binding(
                get: { state.ui.activeConnectSheet == "slack" },
                set: { if !$0 { state.ui.activeConnectSheet = nil } }
            )
        ) {
            ConnectSlackSheet(state: state, manifestYAML: slackManifestYAML)
        }
        .sheet(isPresented: $state.showAddTomlSheet) {
            AddDeclarativeConnectorSheet(state: state)
        }
        .sheet(isPresented: $state.ui.showAddMcpSheet) {
            AddMcpServerSheet(state: state)
        }
    }
}

private struct ConnectorCardView: View {
    @Bindable var state: AgentAppState
    let connector: ConnectorStatus

    private var iconMeta: (symbol: String, tint: Color, subtitle: String) {
        switch connector.id {
        case "gmail":
            return ("envelope.fill", .red, "Search threads, draft replies, and send emails after approval.")
        case "slack":
            return ("number.square.fill", .purple, "Read channels, look up team members, and draft replies.")
        case "local_workspace":
            return ("calendar.badge.clock", .blue, "Native Apple Calendar, Notes, Reminders, and Contacts — read & local write on-device via JXA.")
        default:
            return ("puzzlepiece.extension.fill", .teal, "Custom \(connector.kind.replacingOccurrences(of: "_", with: " ")) connector.")
        }
    }

    private var badgeMeta: (label: String, color: Color) {
        switch connector.connectionState {
        case "connected":
            return ("Connected", .green)
        case "local":
            return ("Ready (On-Device)", .green)
        case "demo_forced":
            return ("Demo Mode", .orange)
        default:
            return ("Not Connected", .secondary)
        }
    }

    var body: some View {
        let icon = iconMeta
        let badge = badgeMeta
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: icon.symbol)
                    .font(.title3.weight(.medium))
                    .foregroundStyle(icon.tint)
                    .frame(width: 36, height: 36)
                    .background(icon.tint.opacity(0.13))
                    .clipShape(RoundedRectangle(cornerRadius: 9, style: .continuous))

                    VStack(alignment: .leading, spacing: 3) {
                        Text(connector.displayName)
                            .font(ChamferTheme.headingFont(state.ui.fontDelta))
                            .lineLimit(1)
                        HStack(spacing: 6) {
                            Circle()
                                .fill(badge.color)
                                .frame(width: 7, height: 7)
                            Text(badge.label)
                                .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                                .foregroundStyle(badge.color)
                        }
                    }
                    Spacer()
                }

                Text(icon.subtitle)
                    .font(ChamferTheme.uiFont(state.ui.fontDelta))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                Spacer(minLength: 4)

                HStack {
                    Text("\(connector.toolCount) tools")
                        .font(ChamferTheme.metaFont(state.ui.fontDelta))
                        .foregroundStyle(.tertiary)
                    Spacer()

                    if connector.id == "gmail" || connector.id == "slack" {
                        if connector.connectionState == "connected" {
                            Button("Manage") {
                                state.openConnectSheet(connector.id)
                            }
                            .buttonStyle(.bordered)
                        } else {
                            Button(connector.connectionState == "demo_forced" ? "Connect Real Account…" : "Connect…") {
                                state.openConnectSheet(connector.id)
                            }
                            .buttonStyle(.borderedProminent)
                        }
                    } else if connector.connectionState == "local" {
                        Text("macOS Native")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                }
        }
        .padding(16)
        .frame(minHeight: 156, alignment: .topLeading)
        .chamferCard()
    }
}

// MARK: - Guided Connect Gmail Sheet (Zero-Crash OAuth PKCE + Manual Token)

private struct ConnectGmailSheet: View {
    @Bindable var state: AgentAppState

    private var isConnected: Bool {
        state.connectors.first(where: { $0.id == "gmail" })?.connectionState == "connected"
    }

    private var callbackURI: String {
        "\(state.daemonURLString.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/v1/oauth/gmail/callback"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "envelope.badge.shield.half.filled")
                    .font(.title2)
                    .foregroundStyle(.red)
                    .frame(width: 40, height: 40)
                    .background(Color.red.opacity(0.12))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                VStack(alignment: .leading, spacing: 3) {
                    Text("Connect Gmail")
                        .font(ChamferTheme.titleFont(state.ui.fontDelta))
                    Text("Stored only in macOS Keychain. Chamfer never sends emails without your approval.")
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Close") { state.ui.activeConnectSheet = nil }
                    .keyboardShortcut(.cancelAction)
            }

            if isConnected {
                HStack(spacing: 10) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.title3)
                        .foregroundStyle(.green)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Gmail is Connected")
                            .font(ChamferTheme.headingFont(state.ui.fontDelta))
                        Text("Token saved in macOS Keychain (`chamfer.gmail.token`).")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Test Connection") {
                        Task { await state.testConnector(id: "gmail") }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)
                    .disabled(state.ui.isTestingConnector)

                    Button("Disconnect", role: .destructive) {
                        Task { await state.disconnectConnector(id: "gmail", service: "chamfer.gmail.token") }
                    }
                    .buttonStyle(.bordered)
                }
                .padding(12)
                .background(Color.green.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            Picker("Method", selection: $state.ui.gmailSetupTab) {
                Text("Sign in with Google (Recommended)").tag(0)
                Text("Paste Access Token").tag(1)
            }
            .pickerStyle(.segmented)

            if state.ui.gmailSetupTab == 0 {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        // Step 1
                        VStack(alignment: .leading, spacing: 8) {
                            HStack(spacing: 8) {
                                Text("Step 1 — Enable Gmail API & create a Desktop OAuth Client")
                                    .font(.callout.weight(.semibold))
                                Spacer()
                                Button {
                                    if let url = URL(string: "https://console.cloud.google.com/apis/library/gmail.googleapis.com") {
                                        NSWorkspace.shared.open(url)
                                    }
                                } label: {
                                    Label("Enable Gmail API", systemImage: "power")
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                Button {
                                    if let url = URL(string: "https://console.cloud.google.com/apis/credentials") {
                                        NSWorkspace.shared.open(url)
                                    }
                                } label: {
                                    Label("Credentials", systemImage: "arrow.up.right.square")
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }

                            VStack(alignment: .leading, spacing: 6) {
                                Text("1. Click **Enable Gmail API** above and press **Enable** on your Google Cloud project.")
                                Text("2. Under **OAuth consent screen**, pick *External* and add your email under **Test users**.")
                                Text("3. Open **Credentials → + Create Credentials → OAuth client ID → Desktop app**.")
                                Text("4. Copy the generated **Client ID** and **Client Secret** below.")
                            }
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)

                            HStack(spacing: 6) {
                                Text("Loopback callback:")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta))
                                    .foregroundStyle(.secondary)
                                Text(callbackURI)
                                    .font(ChamferTheme.monoFont(state.ui.fontDelta))
                                    .textSelection(.enabled)
                                Spacer()
                                Button("Copy") {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString(callbackURI, forType: .string)
                                    state.showToast("Copied callback URI.")
                                }
                                .buttonStyle(.borderless)
                                .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            }
                            .padding(8)
                            .background(ChamferTheme.subtleBackground)
                            .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        .padding(14)
                        .chamferCard(cornerRadius: 10)

                        // Step 2
                        VStack(alignment: .leading, spacing: 10) {
                            Text("Step 2 — Enter your Desktop OAuth credentials")
                                .font(ChamferTheme.headingFont(state.ui.fontDelta))

                            VStack(alignment: .leading, spacing: 4) {
                                Text("Client ID")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                                    .foregroundStyle(.secondary)
                                TextField("1234567890-xxxx.apps.googleusercontent.com", text: $state.gmailClientIdInput)
                                    .textFieldStyle(.roundedBorder)
                                    .font(ChamferTheme.monoFont(state.ui.fontDelta))
                            }

                            VStack(alignment: .leading, spacing: 4) {
                                Text("Client Secret (required by Google Desktop OAuth — stored in Keychain only)")
                                    .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                                    .foregroundStyle(.secondary)
                                SecureField("GOCSPX-…", text: $state.ui.gmailClientSecretInput)
                                    .textFieldStyle(.roundedBorder)
                                    .font(ChamferTheme.monoFont(state.ui.fontDelta))
                            }

                            if state.ui.gmailWaitingOAuth {
                                HStack(spacing: 10) {
                                    ProgressView().controlSize(.small)
                                    Text("Waiting for Google Sign-In in your browser…")
                                        .font(.callout)
                                    Spacer()
                                    if let url = state.ui.gmailLastAuthUrl {
                                        Button("Re-open Browser") {
                                            NSWorkspace.shared.open(url)
                                        }
                                        .buttonStyle(.bordered)
                                        .controlSize(.small)
                                    }
                                }
                                .padding(10)
                                .background(Color.blue.opacity(0.08))
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                            } else {
                                Button {
                                    Task {
                                        if let url = await state.beginGmailOAuth() {
                                            NSWorkspace.shared.open(url)
                                        }
                                    }
                                } label: {
                                    Label("Save & Sign in with Google", systemImage: "person.badge.key.fill")
                                        .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.large)
                                .disabled(state.gmailClientIdInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }
                        .padding(12)
                        .chamferCard(cornerRadius: 10)
                    }
                }
            } else {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Already have a Gmail OAuth bearer token (for example from Google OAuth 2.0 Playground with `gmail.readonly`, `gmail.compose`, `gmail.send`, `gmail.modify`)? Paste it below to save directly into macOS Keychain.")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    SecureField("ya29.a0…", text: $state.gmailTokenInput)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())

                    Button {
                        let tok = state.gmailTokenInput
                        state.gmailTokenInput = ""
                        Task {
                            await state.saveAndVerifyConnectorToken(
                                connectorId: "gmail",
                                service: "chamfer.gmail.token",
                                token: tok
                            )
                        }
                    } label: {
                        if state.ui.isTestingConnector {
                            ProgressView().controlSize(.small).frame(maxWidth: .infinity)
                        } else {
                            Text("Save & Verify Gmail Token").frame(maxWidth: .infinity)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(
                        state.ui.isTestingConnector
                            || state.gmailTokenInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                    Spacer()
                }
                .padding(12)
                .chamferCard(cornerRadius: 10)
            }

            sheetStatusFeedback
        }
        .padding(22)
        .frame(width: 640, height: 600)
    }

    @ViewBuilder
    private var sheetStatusFeedback: some View {
        if let err = state.ui.connectorSheetError {
            HStack(alignment: .top, spacing: 8) {
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
                Text(LocalizedStringKey(err))
                    .font(ChamferTheme.uiFont(state.ui.fontDelta))
                    .textSelection(.enabled)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.10))
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        } else if let ok = state.ui.connectorSheetSuccess {
            HStack(spacing: 8) {
                Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                Text(ok).font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .medium))
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.green.opacity(0.10))
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
    }
}

// MARK: - Guided Connect Slack Sheet (Copyable YAML Manifest + auth.test verification)

private struct ConnectSlackSheet: View {
    @Bindable var state: AgentAppState
    let manifestYAML: String

    private var isConnected: Bool {
        state.connectors.first(where: { $0.id == "slack" })?.connectionState == "connected"
    }

    private var tokenHint: (String, Color)? {
        let t = state.slackTokenInput.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { return nil }
        if t.hasPrefix("xoxp-") { return ("User Token detected (includes workspace search)", .green) }
        if t.hasPrefix("xoxb-") { return ("Bot Token detected (channels, DMs & approved posts)", .blue) }
        return ("Slack tokens normally start with xoxb- or xoxp-", .orange)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "number.square.fill")
                    .font(.title2)
                    .foregroundStyle(.purple)
                    .frame(width: 40, height: 40)
                    .background(Color.purple.opacity(0.12))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                VStack(alignment: .leading, spacing: 3) {
                    Text("Connect Slack")
                        .font(ChamferTheme.titleFont(state.ui.fontDelta))
                    Text("Saved strictly in macOS Keychain. Every Slack message or DM pauses for approval.")
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Close") { state.ui.activeConnectSheet = nil }
                    .keyboardShortcut(.cancelAction)
            }

            if isConnected {
                HStack(spacing: 10) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.title3)
                        .foregroundStyle(.green)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Slack is Connected")
                            .font(ChamferTheme.headingFont(state.ui.fontDelta))
                        Text("Token saved in macOS Keychain (`chamfer.slack.token`).")
                            .font(ChamferTheme.metaFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Test Connection") {
                        Task { await state.testConnector(id: "slack") }
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.green)
                    .disabled(state.ui.isTestingConnector)

                    Button("Disconnect", role: .destructive) {
                        Task { await state.disconnectConnector(id: "slack", service: "chamfer.slack.token") }
                    }
                    .buttonStyle(.bordered)
                }
                .padding(12)
                .background(Color.green.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Step 1 — Create a Slack App using Chamfer's Manifest")
                            .font(.callout.weight(.semibold))

                        HStack(spacing: 10) {
                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(manifestYAML, forType: .string)
                                state.ui.copiedSlackManifest = true
                            } label: {
                                Label(
                                    state.ui.copiedSlackManifest ? "Copied YAML Manifest!" : "Copy App Manifest (YAML)",
                                    systemImage: state.ui.copiedSlackManifest ? "checkmark" : "doc.on.doc"
                                )
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(state.ui.copiedSlackManifest ? .green : .purple)

                            Button {
                                if let url = URL(string: "https://api.slack.com/apps") {
                                    NSWorkspace.shared.open(url)
                                }
                            } label: {
                                Label("Open api.slack.com/apps", systemImage: "arrow.up.right.square")
                            }
                            .buttonStyle(.bordered)
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            Text("1. Click **Create New App → From a manifest** and pick your workspace.")
                            Text("2. Switch to **YAML**, paste the copied manifest, and click **Create**.")
                            Text("3. Open **OAuth & Permissions → Install to Workspace** and copy your token.")
                        }
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .foregroundStyle(.secondary)

                        DisclosureGroup("Preview Manifest & Scopes", isExpanded: $state.ui.showSlackManifestPreview) {
                            Text(manifestYAML)
                                .font(.system(.caption2, design: .monospaced))
                                .textSelection(.enabled)
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .background(ChamferTheme.subtleBackground)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        }
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    }
                    .padding(12)
                    .chamferCard(cornerRadius: 10)

                    VStack(alignment: .leading, spacing: 10) {
                        Text("Step 2 — Paste your Slack OAuth Token")
                            .font(ChamferTheme.headingFont(state.ui.fontDelta))
                        Text("Tip: Use a **User Token (`xoxp-`)** for workspace-wide search, or a **Bot Token (`xoxb-`)** for invited channels & posting.")
                            .font(ChamferTheme.uiFont(state.ui.fontDelta))
                            .foregroundStyle(.secondary)

                        SecureField("xoxb-… or xoxp-…", text: $state.slackTokenInput)
                            .textFieldStyle(.roundedBorder)
                            .font(ChamferTheme.monoFont(state.ui.fontDelta))

                        if let (hintText, hintColor) = tokenHint {
                            Text(hintText)
                                .font(ChamferTheme.metaFont(state.ui.fontDelta, weight: .medium))
                                .foregroundStyle(hintColor)
                        }

                        Button {
                            let tok = state.slackTokenInput
                            state.slackTokenInput = ""
                            Task {
                                await state.saveAndVerifyConnectorToken(
                                    connectorId: "slack",
                                    service: "chamfer.slack.token",
                                    token: tok
                                )
                            }
                        } label: {
                            if state.ui.isTestingConnector {
                                ProgressView().controlSize(.small).frame(maxWidth: .infinity)
                            } else {
                                Text("Save & Verify Connection").frame(maxWidth: .infinity)
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(
                            state.ui.isTestingConnector
                                || state.slackTokenInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        )
                    }
                    .padding(12)
                    .chamferCard(cornerRadius: 10)
                }
            }

            if let err = state.ui.connectorSheetError {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
                    Text(LocalizedStringKey(err))
                        .font(ChamferTheme.uiFont(state.ui.fontDelta))
                        .textSelection(.enabled)
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.red.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            } else if let ok = state.ui.connectorSheetSuccess {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    Text(ok).font(ChamferTheme.uiFont(state.ui.fontDelta, weight: .medium))
                }
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.green.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            }
        }
        .padding(22)
        .frame(width: 640, height: 610)
    }
}

// MARK: - TOML & MCP Sheets

private struct AddDeclarativeConnectorSheet: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Add Declarative TOML Connector")
                .font(.title3.weight(.semibold))
            TextField("Filename (e.g. github_issues.toml)", text: $state.newTomlFilename)
                .textFieldStyle(.roundedBorder)
            TextEditor(text: $state.newTomlContent)
                .font(.system(.caption, design: .monospaced))
                .frame(minHeight: 260)
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(ChamferTheme.hairline, lineWidth: 1))
            HStack {
                Button("Cancel") { state.showAddTomlSheet = false }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button("Install & Load") {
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
        .padding(20)
        .frame(width: 560, height: 430)
    }
}

private struct AddMcpServerSheet: View {
    @Bindable var state: AgentAppState

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Connect Sandboxed MCP Server")
                .font(.title3.weight(.semibold))
            Text("MCP stdio servers run inside macOS Seatbelt away from ~/.ssh, ~/.aws, and Keychains.")
                .font(.caption)
                .foregroundStyle(.secondary)

            Form {
                TextField("Server ID (e.g. notion)", text: $state.mcpIdInput)
                TextField("Display Name", text: $state.mcpDisplayNameInput)
                TextField("Executable (e.g. npx)", text: $state.mcpCommandInput)
                TextField("Arguments (space-separated)", text: $state.mcpArgsInput)
                Toggle("Allow outbound network in Seatbelt sandbox", isOn: $state.mcpAllowNetwork)
            }
            .formStyle(.grouped)

            HStack {
                Button("Cancel") { state.ui.showAddMcpSheet = false }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button("Connect & Save") {
                    Task { await state.addMcpServer() }
                }
                .buttonStyle(.borderedProminent)
                .disabled(
                    state.mcpIdInput.trimmingCharacters(in: .whitespaces).isEmpty
                        || state.mcpCommandInput.trimmingCharacters(in: .whitespaces).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 480, height: 340)
    }
}
