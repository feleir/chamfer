import Foundation
import Observation
import ChamferAgentCore

public enum AppExperience: String, CaseIterable, Identifiable, Sendable {
    case picker
    case assistant
    case coder

    public var id: String { rawValue }
}

public enum AppTab: String, CaseIterable, Identifiable, Sendable {
    case chat = "Chat"
    case approvals = "Approvals"
    case connectors = "Connections"
    case memory = "Memory"

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right"
        case .approvals: return "checkmark.shield"
        case .connectors: return "cable.connector"
        case .memory: return "brain.head.profile"
        }
    }
}

/// View-local UI state kept on an `@Observable` store (builds cleanly with plain macOS
/// CommandLineTools without requiring `libSwiftUIMacros.dylib` / `@State`).
@MainActor
@Observable
public final class AgentUIState {
    // Chat workspace
    public var activeGoalId: String?
    public var optimisticUserMessage: String?
    public var liveActivityText: String?
    public var liveActivityLog: [String] = []
    public var streamingResponseText: String = ""
    public var streamingTokenCount: Int = 0
    public var streamingTokPerSec: Double = 0.0
    public var lastMeasuredTokPerSec: Double?
    public var expandedToolMessageIds: Set<String> = []
    public var activeCitationPopoverId: String?

    // Toolbar, popovers, sheets & floating toast
    public var showEnginePopover: Bool = false
    public var showSettingsSheet: Bool = false
    public var settingsTab: Int = 0
    public var showAuditSheet: Bool = false
    public var toastMessage: String?
    public var toastIsError: Bool = false
    public var copiedInstallCmd: Bool = false
    public var hideDownloadBanner: Bool = false

    // Guided Connectors sheets
    public var activeConnectSheet: String? // "gmail" | "slack"
    public var gmailSetupTab: Int = 0      // 0 = Sign in with Google, 1 = Paste Token
    public var gmailClientSecretInput: String = ""
    public var gmailWaitingOAuth: Bool = false
    public var gmailLastAuthUrl: URL?
    public var slackSetupTab: Int = 0      // 0 = App Manifest Wizard, 1 = Paste Token
    public var copiedSlackManifest: Bool = false
    public var showSlackManifestPreview: Bool = false
    public var connectorSheetError: String?
    public var connectorSheetSuccess: String?
    public var isTestingConnector: Bool = false
    public var showAddMcpSheet: Bool = false
    public var showDeveloperToolsList: Bool = false

    // Memory & Personalization
    public var showAdvancedOrpo: Bool = false

    // Approvals (inline + queue)
    public var approvalsFilter: Int = 0 // 0 = Pending, 1 = History
    public var approvalFieldEdits: [String: [String: String]] = [:]
    public var approvalRawJsonOpen: Set<String> = []
    public var approvalNoteOpen: Set<String> = []

    // Coder workspace
    public var showCoderOptionsPopover: Bool = false
    public var copiedDiffRunId: String?

    // Welcome picker
    public var rememberExperienceChoice: Bool = true
    public var hoveredExperienceCard: AppExperience?

    // Global typography size offset (`0` = Standard 14.5pt, `2` = Large, `4` = Extra Large)
    public var textSizeOffset: Double = UserDefaults.standard.double(forKey: "chamfer.textSizeOffset") {
        didSet {
            UserDefaults.standard.set(textSizeOffset, forKey: "chamfer.textSizeOffset")
        }
    }

    public var fontDelta: CGFloat { CGFloat(textSizeOffset) }

    public func increaseTextSize() {
        textSizeOffset = min(6, textSizeOffset + 1)
    }

    public func decreaseTextSize() {
        textSizeOffset = max(-2, textSizeOffset - 1)
    }

    public func resetTextSize() {
        textSizeOffset = 0
    }

    public init() {}
}

@MainActor
@Observable
public final class AgentAppState {
    public var ui = AgentUIState()

    public var daemonURLString: String = "http://127.0.0.1:7878"
    public var experience: AppExperience = .picker
    public var launchRepoOverride: String?
    public var launchModeOverride: AppExperience?
    public var hasAppliedStartupExperience: Bool = false
    public var selectedTab: AppTab = .chat

    // Coding Workspace state
    public var activeRepo: RepoOverview?
    public var recentRepos: [String] = []
    public var coderRuns: [CoderRunRecord] = []
    public var coderPromptText: String = ""
    public var coderAutoApply: Bool = true
    public var coderVerify: Bool = true
    public var coderForceSubagents: Bool = false
    public var isRunningCoder: Bool = false
    public var isPlanningCoder: Bool = false
    public var isRunningCodeDream: Bool = false
    public var coderPlanPreview: String?
    public var showRepoMapPreview: Bool = false
    public var expandedCoderRunIds: Set<String> = []

    // Backend domain state
    public var health: HealthResponse?
    public var runtimeStatus: RuntimeStatus?
    public var goals: [GoalRecord] = []
    public var approvals: [ApprovalRequest] = []
    public var connectors: [ConnectorStatus] = []
    public var tools: [ToolSpec] = []
    public var facts: [SemanticFact] = []
    public var episodes: [EpisodicEntry] = []
    public var dreamStats: DreamStats?
    public var lastDreamReceipt: DreamPassReceipt?
    public var auditEntries: [AuditEntry] = []

    public var isConnected: Bool = false
    public var isSubmittingGoal: Bool = false
    public var isRunningDream: Bool = false
    public var isRecheckingRuntime: Bool = false

    // Form inputs
    public var quickPrompt: String = ""
    public var goalPromptText: String = ""
    public var approvalDraftArgs: [String: String] = [:]
    public var approvalNotes: [String: String] = [:]
    public var approvalParseErrors: [String: String] = [:]
    public var gmailTokenInput: String = ""
    public var slackTokenInput: String = ""
    public var showAddTomlSheet: Bool = false
    public var newTomlFilename: String = "github_issues.toml"
    public var newTomlContent: String = """
    [connector]
    id = "github_issues"
    display_name = "GitHub Issues"
    auth_keychain_service = "chamfer.github.token"
    auth_header = "Authorization"
    auth_prefix = "Bearer "
    allowed_hosts = ["api.github.com"]
    external_untrusted = true

    [[tools]]
    name = "github_list_issues"
    description = "List open issues for a GitHub repository."
    risk = "read_only"
    method = "GET"
    url = "https://api.github.com/repos/{owner}/{repo}/issues?state=open"
    parameters = [
      { name = "owner", description = "GitHub org or username", required = true },
      { name = "repo", description = "Repository name", required = true }
    ]
    """
    public var newMemoryDomain: String = "email"
    public var newMemoryFactText: String = ""
    public var playbooks: [ProceduralPlaybook] = []
    public var newPlaybookTrigger: String = ""
    public var newPlaybookTitle: String = ""
    public var newPlaybookSteps: String = ""
    public var newPlaybookTools: String = ""

    // Persistent config (`~/.config/chamfer/agent.toml`)
    public var config: AgentConfigModel = AgentConfigModel()
    public var configPath: String = "~/.config/chamfer/agent.toml"
    public var recommendedModels: [String] = [
        "vllm/chamfer-assistant-4b-turbo",
        "vllm/chamfer-assistant-4b-v2",
        "vllm/chamfer-assistant-9b-v1",
        "fermion/neutrino-2",
        "vllm/chamfer-assistant-30b-k64-v1",
        "vllm/chamfer-qwen3-coder-30b-k64-v1",
        "vllm/chamfer-qwen2.5-coder-14b-v2",
        "vllm/chamfer-qwen3.5-4b-reasoner-v1",
        "ollama/qwen3.5:9b",
        "gemini/gemini-flash-latest"
    ]
    public var deniedToolsInput: String = ""
    public var gmailClientIdInput: String = ""
    public var mcpIdInput: String = ""
    public var mcpDisplayNameInput: String = ""
    public var mcpCommandInput: String = ""
    public var mcpArgsInput: String = ""
    public var mcpAllowNetwork: Bool = false
    public var isSavingConfig: Bool = false

    private var sseTask: Task<Void, Never>?
    private var pollTask: Task<Void, Never>?
    private var toastTask: Task<Void, Never>?

    public init() {}

    public var pendingApprovals: [ApprovalRequest] {
        approvals.filter { $0.status == .pending }
    }

    public var activeGoal: GoalRecord? {
        guard let id = ui.activeGoalId else { return nil }
        return goals.first(where: { $0.id == id })
    }

    public func pendingApprovals(for goalId: String) -> [ApprovalRequest] {
        approvals.filter { $0.goalId == goalId && $0.status == .pending }
    }

    public var hasLiveExternalConnector: Bool {
        connectors.contains { ($0.id == "gmail" || $0.id == "slack") && $0.connectionState == "connected" }
    }

    public var activeModelSlug: String {
        experience == .coder ? config.coderModel : config.model
    }

    public var client: AgentClient {
        let url = URL(string: daemonURLString) ?? URL(string: "http://127.0.0.1:7878")!
        return AgentClient(baseURL: url)
    }

    public func showToast(_ message: String, isError: Bool = false) {
        toastTask?.cancel()
        ui.toastMessage = message
        ui.toastIsError = isError
        toastTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(isError ? 5.5 : 3.5))
            guard !Task.isCancelled else { return }
            self?.ui.toastMessage = nil
        }
    }

    public func start() {
        Task { await refreshAll() }
        startSSEListener()
        startPollingLoop()
    }

    private func startSSEListener() {
        sseTask?.cancel()
        sseTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let stream = self.client.eventStream()
                for await event in stream {
                    await self.handleEvent(event)
                }
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func startPollingLoop() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                let fast = self?.runtimeStatus?.state == "starting" || self?.ui.gmailWaitingOAuth == true
                try? await Task.sleep(for: .seconds(fast ? 2 : 6))
                guard let self else { return }
                await self.refreshHealthAndQueues()
            }
        }
    }

    private func handleEvent(_ event: AgentEventEnvelope) async {
        switch event.type {
        case "runtime_updated":
            if let st = event.state, let msg = event.message {
                let prev = runtimeStatus
                let tgt = event.targetModel ?? prev?.targetModel ?? activeModelSlug
                let missingCmd = tgt.hasPrefix("fermion/")
                    ? "uv tool install --python /opt/homebrew/bin/python3 --upgrade fermion-research"
                    : "uv tool install vllm-mlx"
                runtimeStatus = RuntimeStatus(
                    state: st,
                    targetModel: tgt,
                    message: msg,
                    vllmMlxInstalled: st != "missing_runtime" && (prev?.vllmMlxInstalled ?? true),
                    modelCachedLocally: prev?.modelCachedLocally ?? true,
                    installCommand: st == "missing_runtime" ? missingCmd : prev?.installCommand
                )
            }
            if event.state == "ready" {
                ui.hideDownloadBanner = false
                await refreshHealthAndQueues()
            }
        case "token_delta":
            if let delta = event.delta, !delta.isEmpty {
                ui.streamingResponseText.append(delta)
            }
            if let tok = event.tokensSoFar, tok > 0 {
                ui.streamingTokenCount = tok
            }
            if let tps = event.liveTokPerSec, tps > 0 {
                ui.streamingTokPerSec = tps
            }
        case "stream_reset":
            ui.streamingResponseText = ""
            ui.streamingTokenCount = 0
            ui.streamingTokPerSec = 0.0
        case "activity":
            if let detail = event.detail, !detail.isEmpty {
                ui.liveActivityText = detail
                if ui.liveActivityLog.last != detail {
                    ui.liveActivityLog.append(detail)
                    if ui.liveActivityLog.count > 12 {
                        ui.liveActivityLog.removeFirst(ui.liveActivityLog.count - 12)
                    }
                }
            }
        case "tool_executed":
            if let tn = event.toolName {
                let msg = ChamferTheme.friendlyToolSummary(tn)
                ui.liveActivityText = msg
            }
            await refreshHealthAndQueues()
        case "approval_required":
            // Stay in the active chat thread (inline approval card appears right in the conversation!)
            if let tool = event.approval?.toolName {
                let meta = ChamferTheme.actionMeta(for: tool)
                showToast("Review staged action: \(meta.title)")
            }
            await refreshAll()
        case "connector_updated":
            await refreshAll()
            if event.connectorId == "gmail" && event.connected == true && ui.gmailWaitingOAuth {
                ui.gmailWaitingOAuth = false
                await testConnector(id: "gmail", closeSheetOnSuccess: true)
            }
        case "goal_updated", "approval_decided", "dream_completed":
            await refreshAll()
        default:
            await refreshHealthAndQueues()
        }
    }

    public func refreshHealthAndQueues() async {
        do {
            let h = try await client.health()
            health = h
            runtimeStatus = h.runtime
            dreamStats = h.dream
            isConnected = true
            approvals = try await client.listApprovals(pendingOnly: false)
            goals = try await client.listGoals()
            if ui.gmailWaitingOAuth {
                let connResp = try await client.listConnectors()
                connectors = connResp.connectors
                if connectors.first(where: { $0.id == "gmail" })?.connectionState == "connected" {
                    ui.gmailWaitingOAuth = false
                    await testConnector(id: "gmail", closeSheetOnSuccess: true)
                }
            }
        } catch {
            isConnected = false
        }
    }

    public func refreshAll() async {
        do {
            let h = try await client.health()
            health = h
            runtimeStatus = h.runtime
            dreamStats = h.dream
            isConnected = true

            async let g = client.listGoals()
            async let a = client.listApprovals(pendingOnly: false)
            async let c = client.listConnectors()
            async let m = client.listMemory()
            async let pbs = client.listPlaybooks()
            async let au = client.listAudit()
            async let cfg = client.getConfig()
            async let cs = client.coderState()

            goals = try await g
            approvals = try await a
            let connResp = try await c
            connectors = connResp.connectors
            tools = connResp.tools
            let memResp = try await m
            facts = memResp.facts
            episodes = memResp.episodes
            playbooks = (try? await pbs) ?? []
            auditEntries = try await au
            let cfgEnv = try await cfg
            config = cfgEnv.config
            configPath = cfgEnv.configPath
            if let recs = cfgEnv.recommendedModels, !recs.isEmpty {
                recommendedModels = recs
            }
            deniedToolsInput = cfgEnv.config.deniedTools.joined(separator: ", ")
            gmailClientIdInput = cfgEnv.config.gmailOauthClientId ?? ""

            let coderResp = try await cs
            activeRepo = coderResp.activeRepo
            recentRepos = coderResp.recentRepos
            coderRuns = coderResp.runs

            if !hasAppliedStartupExperience {
                hasAppliedStartupExperience = true
                if let forced = launchModeOverride {
                    await selectExperience(forced, openRepoPath: launchRepoOverride, persistDefault: false)
                } else if let repo = launchRepoOverride {
                    await selectExperience(.coder, openRepoPath: repo, persistDefault: false)
                } else if cfgEnv.config.defaultExperience == "assistant" {
                    await selectExperience(.assistant, persistDefault: false)
                } else if cfgEnv.config.defaultExperience == "coder" {
                    await selectExperience(.coder, persistDefault: false)
                }
            }
        } catch {
            isConnected = false
        }
    }

    // MARK: - Conversational Threads (ChatGPT-Style Multi-Turn)

    public func startNewChat() {
        experience = .assistant
        selectedTab = .chat
        ui.activeGoalId = nil
        ui.optimisticUserMessage = nil
        ui.liveActivityText = nil
    }

    public func selectChatThread(_ goalId: String) {
        experience = .assistant
        selectedTab = .chat
        ui.activeGoalId = goalId
    }

    public func sendChatMessage(_ rawText: String) async {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        isSubmittingGoal = true
        ui.optimisticUserMessage = trimmed
        ui.liveActivityLog = []
        ui.streamingResponseText = ""
        ui.streamingTokenCount = 0
        ui.streamingTokPerSec = 0.0
        if runtimeStatus?.state == "starting" {
            ui.liveActivityText = "Waiting for local model to finish loading (~8s)…"
            ui.liveActivityLog.append("Waiting for local Apple Silicon MLX model…")
        } else {
            ui.liveActivityText = "Analyzing request locally…"
            ui.liveActivityLog.append("Analyzing request locally…")
        }
        defer {
            isSubmittingGoal = false
            ui.optimisticUserMessage = nil
            ui.liveActivityText = nil
            ui.liveActivityLog = []
            ui.streamingResponseText = ""
            ui.streamingTokenCount = 0
            ui.streamingTokPerSec = 0.0
        }

        do {
            let updated: GoalRecord
            if let activeId = ui.activeGoalId {
                updated = try await client.replyToGoal(id: activeId, message: trimmed)
            } else {
                updated = try await client.submitGoal(prompt: trimmed)
                ui.activeGoalId = updated.id
            }
            if let lastAssist = updated.messages.last(where: { $0.role == "assistant" && $0.tokensPerSec > 0 }) {
                ui.lastMeasuredTokPerSec = lastAssist.tokensPerSec
            }
            await refreshAll()
            ui.activeGoalId = updated.id
        } catch {
            showToast(error.localizedDescription, isError: true)
            await refreshHealthAndQueues()
        }
    }

    public func submitGoal(_ prompt: String) async {
        ui.activeGoalId = nil
        selectedTab = .chat
        await sendChatMessage(prompt)
    }

    public func deleteGoal(_ id: String) async {
        do {
            try await client.deleteGoal(id: id)
            if ui.activeGoalId == id {
                ui.activeGoalId = nil
            }
            showToast("Conversation deleted.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func redraftAfterRejection(goalId: String, note: String) async {
        selectChatThread(goalId)
        await sendChatMessage("Please revise the previous draft with this feedback: \(note)")
    }

    // MARK: - Structured Human-Readable Approval Editing

    public func approvalFieldValue(for approval: ApprovalRequest, key: String) -> String {
        if let edited = ui.approvalFieldEdits[approval.id]?[key] {
            return edited
        }
        let base = (approval.editedArgs ?? approval.proposedArgs).stringDictionary ?? [:]
        return base[key] ?? ""
    }

    public func setApprovalField(for approval: ApprovalRequest, key: String, value: String) {
        var map = ui.approvalFieldEdits[approval.id]
            ?? ((approval.editedArgs ?? approval.proposedArgs).stringDictionary ?? [:])
        map[key] = value
        ui.approvalFieldEdits[approval.id] = map
        // Sync raw JSON draft if open
        let jsonObj = JSONValue.object(map.mapValues { JSONValue.string($0) })
        approvalDraftArgs[approval.id] = jsonObj.prettyJSONString()
    }

    public func hasApprovalEdits(for approval: ApprovalRequest) -> Bool {
        let original = approval.proposedArgs.stringDictionary ?? [:]
        if let edited = ui.approvalFieldEdits[approval.id] {
            return edited != original
        }
        if let raw = approvalDraftArgs[approval.id] {
            return raw.trimmingCharacters(in: .whitespacesAndNewlines)
                != approval.proposedArgs.prettyJSONString().trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return false
    }

    public func submitApprovalSmart(for approval: ApprovalRequest) async {
        let noteRaw = (approvalNotes[approval.id] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let note: String? = noteRaw.isEmpty ? nil : noteRaw

        if hasApprovalEdits(for: approval) {
            do {
                let parsed: JSONValue
                if ui.approvalRawJsonOpen.contains(approval.id),
                   let raw = approvalDraftArgs[approval.id] {
                    parsed = try JSONValue.parse(jsonString: raw)
                } else {
                    var merged: [String: JSONValue] = [:]
                    if case .object(let orig) = approval.proposedArgs {
                        merged = orig
                    }
                    if let editedFields = ui.approvalFieldEdits[approval.id] {
                        for (k, v) in editedFields {
                            merged[k] = .string(v)
                        }
                    }
                    parsed = .object(merged)
                }
                approvalParseErrors[approval.id] = nil
                await decideApproval(id: approval.id, payload: .edit(editedArgs: parsed, note: note))
                ui.approvalFieldEdits.removeValue(forKey: approval.id)
                approvalDraftArgs.removeValue(forKey: approval.id)
            } catch {
                approvalParseErrors[approval.id] = "Invalid JSON: \(error.localizedDescription)"
            }
        } else {
            await decideApproval(id: approval.id, payload: .approve(note: note))
        }
    }

    public func decideApproval(id: String, payload: ApprovalDecisionPayload) async {
        do {
            let resp = try await client.decideApproval(id: id, decision: payload)
            let meta = ChamferTheme.actionMeta(for: resp.approval.toolName)
            switch resp.approval.status {
            case .approved:
                showToast("\(meta.title) completed.")
            case .editedAndApproved:
                showToast("Sent with your edits — Chamfer can learn this style in Memory.")
            case .rejected:
                showToast("Cancelled \(meta.title.lowercased()).")
            case .pending:
                break
            }
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Guided Connectors & Keychain Lifecycle

    public func openConnectSheet(_ connectorId: String) {
        ui.connectorSheetError = nil
        ui.connectorSheetSuccess = nil
        ui.gmailWaitingOAuth = false
        ui.copiedSlackManifest = false
        ui.activeConnectSheet = connectorId
    }

    public func saveSecret(service: String, token: String) async {
        let cleanToken = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanToken.isEmpty else { return }
        do {
            try KeychainStore.saveSecret(service: service, token: cleanToken)
            try await client.saveConnectorSecret(keychainService: service, token: cleanToken)
            showToast("Saved credential to macOS Keychain.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func saveAndVerifyConnectorToken(connectorId: String, service: String, token: String) async {
        let clean = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        ui.connectorSheetError = nil
        ui.connectorSheetSuccess = nil
        ui.isTestingConnector = true
        defer { ui.isTestingConnector = false }
        do {
            try KeychainStore.saveSecret(service: service, token: clean)
            try await client.saveConnectorSecret(keychainService: service, token: clean)
            let res = try await client.testConnector(id: connectorId)
            ui.connectorSheetSuccess = res.message
            showToast(res.message)
            await refreshAll()
        } catch {
            ui.connectorSheetError = error.localizedDescription
            await refreshAll()
        }
    }

    public func testConnector(id: String, closeSheetOnSuccess: Bool = false) async {
        ui.connectorSheetError = nil
        ui.isTestingConnector = true
        defer { ui.isTestingConnector = false }
        do {
            let res = try await client.testConnector(id: id)
            ui.connectorSheetSuccess = res.message
            showToast(res.message)
            await refreshAll()
            if closeSheetOnSuccess {
                try? await Task.sleep(for: .milliseconds(1100))
                if ui.activeConnectSheet == id {
                    ui.activeConnectSheet = nil
                }
            }
        } catch {
            ui.connectorSheetError = error.localizedDescription
        }
    }

    public func disconnectConnector(id: String, service: String) async {
        ui.connectorSheetError = nil
        ui.connectorSheetSuccess = nil
        do {
            try await client.deleteConnectorSecret(keychainService: service)
            showToast("Disconnected \(id.capitalized).")
            await refreshAll()
        } catch {
            ui.connectorSheetError = error.localizedDescription
        }
    }

    public func beginGmailOAuth() async -> URL? {
        ui.connectorSheetError = nil
        ui.connectorSheetSuccess = nil
        let cleanCid = gmailClientIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSec = ui.gmailClientSecretInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanCid.isEmpty else {
            ui.connectorSheetError = "Paste your Google Cloud Desktop OAuth Client ID first (see Step 1 above)."
            return nil
        }
        do {
            let resp = try await client.startGmailOAuth(
                clientId: cleanCid,
                clientSecret: cleanSec.isEmpty ? nil : cleanSec
            )
            let url = URL(string: resp.authUrl)
            ui.gmailLastAuthUrl = url
            ui.gmailWaitingOAuth = true
            return url
        } catch {
            ui.connectorSheetError = error.localizedDescription
            return nil
        }
    }

    public func toggleSampleDataMode(_ enabled: Bool) async {
        config.demoMode = enabled
        await saveConfig(silentToast: true)
        showToast(enabled ? "Sample Data Mode enabled." : "Sample Data Mode turned off.")
    }

    public func installDeclarativeConnector(filename: String, toml: String) async {
        do {
            try await client.installDeclarativeConnector(filename: filename, tomlContent: toml)
            showToast("Installed connector `\(filename)`.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Memory & Dreaming

    public func addSemanticFact(domain: String, factText: String) async {
        let clean = factText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        do {
            _ = try await client.upsertFact(domain: domain, factText: clean)
            showToast("Saved preference in \(domain).")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func deleteSemanticFact(id: String) async {
        do {
            try await client.deleteFact(id: id)
            showToast("Removed preference.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func addPlaybook(trigger: String, title: String, steps: String, toolsCSV: String) async {
        let cleanTrigger = trigger.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSteps = steps.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanTrigger.isEmpty, !cleanSteps.isEmpty else { return }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let toolList = toolsCSV
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        do {
            _ = try await client.upsertPlaybook(
                triggerPhrase: cleanTrigger,
                title: cleanTitle.isEmpty ? cleanTrigger : cleanTitle,
                stepsText: cleanSteps,
                requiredTools: toolList
            )
            showToast("Saved playbook '\(cleanTitle.isEmpty ? cleanTrigger : cleanTitle)'.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func deletePlaybook(id: String) async {
        do {
            try await client.deletePlaybook(id: id)
            showToast("Deleted playbook.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func retryActiveGoalSmarter() async {
        guard let goalId = ui.activeGoalId else { return }
        isSubmittingGoal = true
        ui.liveActivityLog = ["Retrying with smarter escalation model…"]
        ui.liveActivityText = "Escalating…"
        ui.streamingResponseText = ""
        defer {
            isSubmittingGoal = false
            ui.liveActivityText = nil
        }
        do {
            let updated = try await client.retryGoalSmarter(id: goalId)
            ui.activeGoalId = updated.id
            showToast("Retried using \(ChamferTheme.friendlyModelName(config.escalationModel ?? "smarter model")).")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func runDreamPass() async {
        isRunningDream = true
        defer { isRunningDream = false }
        do {
            let receipt = try await client.runDreamPass()
            lastDreamReceipt = receipt
            showToast(receipt.summary)
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Config, Runtime Recheck & MCP

    public func recheckRuntime() async {
        isRecheckingRuntime = true
        defer { isRecheckingRuntime = false }
        do {
            let rt = try await client.recheckRuntime()
            runtimeStatus = rt
            if rt.vllmMlxInstalled {
                showToast("Found vllm-mlx — starting local model…")
            } else {
                showToast("vllm-mlx still not detected. Run `uv tool install vllm-mlx` in Terminal.", isError: true)
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func saveConfig(silentToast: Bool = false) async {
        isSavingConfig = true
        defer { isSavingConfig = false }
        var updated = config
        updated.deniedTools = deniedToolsInput
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let cleanCid = gmailClientIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.gmailOauthClientId = cleanCid.isEmpty ? nil : cleanCid
        do {
            let env = try await client.updateConfig(updated)
            config = env.config
            configPath = env.configPath
            if !silentToast {
                showToast("Settings saved.")
            }
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func addMcpServer() async {
        let id = mcpIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let cmd = mcpCommandInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty, !cmd.isEmpty else { return }
        let name = mcpDisplayNameInput.trimmingCharacters(in: .whitespacesAndNewlines)
        let args = mcpArgsInput
            .split(separator: " ")
            .map(String.init)
            .filter { !$0.isEmpty }
        let cfg = McpServerConfig(
            id: id,
            displayName: name.isEmpty ? id : name,
            command: cmd,
            args: args,
            allowNetwork: mcpAllowNetwork
        )
        do {
            try await client.addMcpServer(cfg)
            mcpIdInput = ""
            mcpDisplayNameInput = ""
            mcpCommandInput = ""
            mcpArgsInput = ""
            ui.showAddMcpSheet = false
            showToast("Connected sandboxed MCP server `\(id)`.")
            await refreshAll()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    // MARK: - Unified Experience Switcher & Coding Workspace

    public func selectExperience(
        _ target: AppExperience,
        openRepoPath: String? = nil,
        persistDefault: Bool = true
    ) async {
        experience = target
        if target == .picker {
            return
        }
        if persistDefault && ui.rememberExperienceChoice && config.defaultExperience == "picker" {
            config.defaultExperience = target.rawValue
            Task { await saveConfig(silentToast: true) }
        }
        do {
            let resp = try await client.switchExperience(target.rawValue)
            if let rt = resp.runtime {
                runtimeStatus = rt
            }
            if let path = openRepoPath, !path.isEmpty {
                await openRepoFolder(path: path)
            } else {
                await refreshCoderState()
            }
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func refreshCoderState() async {
        do {
            let cs = try await client.coderState()
            activeRepo = cs.activeRepo
            recentRepos = cs.recentRepos
            coderRuns = cs.runs
        } catch {
            // Non-fatal
        }
    }

    public func openRepoFolder(path: String) async {
        do {
            let resp = try await client.coderOpenRepo(path: path)
            activeRepo = resp.repo
            recentRepos = resp.recentRepos
            showToast("Opened \(resp.repo.repoName) (\(resp.repo.indexedFiles) files indexed).")
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func planCoderTask() async {
        let prompt = coderPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        isPlanningCoder = true
        defer { isPlanningCoder = false }
        do {
            let resp = try await client.coderPlanTask(repoPath: activeRepo?.repoPath, prompt: prompt)
            coderPlanPreview = resp.preview
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func runCoderTask() async {
        let prompt = coderPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        isRunningCoder = true
        coderPromptText = ""
        defer { isRunningCoder = false }
        do {
            let rec = try await client.coderRunTask(
                repoPath: activeRepo?.repoPath,
                prompt: prompt,
                autoApply: coderAutoApply,
                verify: coderVerify,
                forceSubagents: coderForceSubagents
            )
            if !rec.unifiedDiff.isEmpty {
                expandedCoderRunIds.insert(rec.id)
            }
            if rec.tokensPerSec > 0 {
                ui.lastMeasuredTokPerSec = rec.tokensPerSec
            }
            let speedStr = rec.tokensPerSec > 0 ? String(format: " · %.1f tok/s", rec.tokensPerSec) : ""
            showToast("Finished (\(rec.filesChanged.count) files · \(rec.totalTokens) tok\(speedStr)).")
            await refreshCoderState()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func clearCoderChat() async {
        do {
            try await client.coderClearChat(repoPath: activeRepo?.repoPath)
            coderPlanPreview = nil
            showToast("Cleared coding context.")
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func runCodeDream() async {
        isRunningCodeDream = true
        defer { isRunningCodeDream = false }
        do {
            _ = try await client.coderRunDream(repoPath: activeRepo?.repoPath)
            showToast("Completed Code Dream cycle.")
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }
}
