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
    case goals = "Goals"
    case approvals = "Approvals"
    case connectors = "Connectors"
    case memory = "Memory & Dream"
    case audit = "Audit Log"
    case settings = "Settings"

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .goals: return "sparkles"
        case .approvals: return "checkmark.shield"
        case .connectors: return "cable.connector"
        case .memory: return "brain.head.profile"
        case .audit: return "list.bullet.rectangle.portrait"
        case .settings: return "gearshape"
        }
    }
}

@MainActor
@Observable
public final class AgentAppState {
    public var daemonURLString: String = "http://127.0.0.1:7878"
    public var experience: AppExperience = .picker
    public var launchRepoOverride: String?
    public var launchModeOverride: AppExperience?
    public var hasAppliedStartupExperience: Bool = false
    public var selectedTab: AppTab = .goals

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

    public var health: HealthResponse?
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
    public var statusMessage: String?
    public var errorMessage: String?

    // View-local form state (kept on @Observable store so state survives tab switches
    // and builds cleanly with plain macOS CommandLineTools without SwiftUIMacros).
    public var quickPrompt: String = ""
    public var goalPromptText: String = ""
    public var expandedGoalIds: Set<String> = []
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

    // Settings & MCP configuration state (`~/.config/chamfer/agent.toml`)
    public var config: AgentConfigModel = AgentConfigModel()
    public var configPath: String = "~/.config/chamfer/agent.toml"
    public var recommendedModels: [String] = [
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

    public init() {}

    public var pendingApprovals: [ApprovalRequest] {
        approvals.filter { $0.status == .pending }
    }

    public var client: AgentClient {
        let url = URL(string: daemonURLString) ?? URL(string: "http://127.0.0.1:7878")!
        return AgentClient(baseURL: url)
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
                try? await Task.sleep(for: .seconds(6))
                guard let self else { return }
                await self.refreshHealthAndQueues()
            }
        }
    }

    private func handleEvent(_ event: AgentEventEnvelope) async {
        switch event.type {
        case "approval_required":
            statusMessage = "Approval needed: \(event.approval?.toolName ?? "action")"
            selectedTab = .approvals
            await refreshAll()
        case "goal_updated", "approval_decided", "tool_executed", "dream_completed":
            if let summary = event.summary {
                statusMessage = summary
            }
            await refreshAll()
        default:
            await refreshHealthAndQueues()
        }
    }

    public func refreshHealthAndQueues() async {
        do {
            let h = try await client.health()
            health = h
            dreamStats = h.dream
            isConnected = true
            approvals = try await client.listApprovals(pendingOnly: false)
            goals = try await client.listGoals()
        } catch {
            isConnected = false
        }
    }

    public func refreshAll() async {
        do {
            let h = try await client.health()
            health = h
            dreamStats = h.dream
            isConnected = true
            errorMessage = nil

            async let g = client.listGoals()
            async let a = client.listApprovals(pendingOnly: false)
            async let c = client.listConnectors()
            async let m = client.listMemory()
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
                    await selectExperience(forced, openRepoPath: launchRepoOverride)
                } else if let repo = launchRepoOverride {
                    await selectExperience(.coder, openRepoPath: repo)
                } else if cfgEnv.config.defaultExperience == "assistant" {
                    await selectExperience(.assistant)
                } else if cfgEnv.config.defaultExperience == "coder" {
                    await selectExperience(.coder)
                }
            }
        } catch {
            isConnected = false
            errorMessage = "Daemon unreachable at \(daemonURLString). Launch `chamfer-agentd serve`."
        }
    }

    public func submitGoal(_ prompt: String) async {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        isSubmittingGoal = true
        errorMessage = nil
        statusMessage = "Running goal on local Chamfer Assistant..."
        defer { isSubmittingGoal = false }
        do {
            let goal = try await client.submitGoal(prompt: trimmed)
            statusMessage = goal.status == .waitingApproval
                ? "Action staged in Approval Queue for your confirmation."
                : "Goal completed."
            await refreshAll()
            if goal.status == .waitingApproval {
                selectedTab = .approvals
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func decideApproval(id: String, payload: ApprovalDecisionPayload) async {
        errorMessage = nil
        do {
            let resp = try await client.decideApproval(id: id, decision: payload)
            statusMessage = "Approval \(resp.approval.toolName): \(resp.approval.status.rawValue)"
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func saveSecret(service: String, token: String) async {
        let cleanToken = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanToken.isEmpty else { return }
        errorMessage = nil
        do {
            try KeychainStore.saveSecret(service: service, token: cleanToken)
            try await client.saveConnectorSecret(keychainService: service, token: cleanToken)
            statusMessage = "Saved credential for `\(service)` to macOS Keychain."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func installDeclarativeConnector(filename: String, toml: String) async {
        errorMessage = nil
        do {
            try await client.installDeclarativeConnector(filename: filename, tomlContent: toml)
            statusMessage = "Installed connector `\(filename)`."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func addSemanticFact(domain: String, factText: String) async {
        let clean = factText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        errorMessage = nil
        do {
            _ = try await client.upsertFact(domain: domain, factText: clean)
            statusMessage = "Saved memory rule in `\(domain)`."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func deleteSemanticFact(id: String) async {
        errorMessage = nil
        do {
            try await client.deleteFact(id: id)
            statusMessage = "Deleted memory rule."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func runDreamPass() async {
        isRunningDream = true
        errorMessage = nil
        defer { isRunningDream = false }
        do {
            let receipt = try await client.runDreamPass()
            lastDreamReceipt = receipt
            statusMessage = receipt.summary
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func saveConfig() async {
        isSavingConfig = true
        errorMessage = nil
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
            statusMessage = "Saved configuration to \(env.configPath)."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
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
        errorMessage = nil
        do {
            try await client.addMcpServer(cfg)
            mcpIdInput = ""
            mcpDisplayNameInput = ""
            mcpCommandInput = ""
            mcpArgsInput = ""
            statusMessage = "Connected Seatbelt-confined MCP server `\(id)`."
            await refreshAll()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func beginGmailOAuth() async -> URL? {
        errorMessage = nil
        do {
            let cleanCid = gmailClientIdInput.trimmingCharacters(in: .whitespacesAndNewlines)
            let resp = try await client.startGmailOAuth(clientId: cleanCid.isEmpty ? nil : cleanCid)
            statusMessage = "Opened Google Sign-In in browser — callback listening on \(resp.redirectUri)"
            return URL(string: resp.authUrl)
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    // MARK: - Unified Experience Switcher & Coding Workspace

    public func selectExperience(_ target: AppExperience, openRepoPath: String? = nil) async {
        experience = target
        if target == .picker {
            return
        }
        errorMessage = nil
        do {
            let resp = try await client.switchExperience(target.rawValue)
            if resp.mlxSwapTriggered {
                statusMessage = "Switched to \(target == .coder ? "Coding Workspace" : "Personal Assistant") · loading \(resp.targetModel) in single 16 GB MLX slot..."
            } else {
                statusMessage = "Active workspace: \(target == .coder ? "Coding" : "Personal Assistant") (\(resp.targetModel))"
            }
            if let path = openRepoPath, !path.isEmpty {
                await openRepoFolder(path: path)
            } else {
                await refreshCoderState()
            }
        } catch {
            errorMessage = error.localizedDescription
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
        errorMessage = nil
        do {
            let resp = try await client.coderOpenRepo(path: path)
            activeRepo = resp.repo
            recentRepos = resp.recentRepos
            statusMessage = "Indexed \(resp.repo.repoName) (\(resp.repo.indexedFiles) files, \(resp.repo.totalSymbols) AST symbols)."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func planCoderTask() async {
        let prompt = coderPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        isPlanningCoder = true
        errorMessage = nil
        defer { isPlanningCoder = false }
        do {
            let resp = try await client.coderPlanTask(repoPath: activeRepo?.repoPath, prompt: prompt)
            coderPlanPreview = resp.preview
            statusMessage = "Generated \(resp.mode) plan preview."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func runCoderTask() async {
        let prompt = coderPromptText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        isRunningCoder = true
        errorMessage = nil
        coderPromptText = ""
        statusMessage = "Running Chamfer Coder in kernel-sandboxed Git worktree..."
        defer { isRunningCoder = false }
        do {
            let rec = try await client.coderRunTask(
                repoPath: activeRepo?.repoPath,
                prompt: prompt,
                autoApply: coderAutoApply,
                verify: coderVerify,
                forceSubagents: coderForceSubagents
            )
            statusMessage = "Coder finished (\(rec.status), \(rec.totalTokens) tok, \(rec.filesChanged.count) files)."
            await refreshCoderState()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func clearCoderChat() async {
        do {
            try await client.coderClearChat(repoPath: activeRepo?.repoPath)
            coderPlanPreview = nil
            statusMessage = "Cleared coding conversation context."
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func runCodeDream() async {
        isRunningCodeDream = true
        errorMessage = nil
        defer { isRunningCodeDream = false }
        do {
            _ = try await client.coderRunDream(repoPath: activeRepo?.repoPath)
            statusMessage = "Completed offline Code Dreaming cycle on \(activeRepo?.repoName ?? "repo")."
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
