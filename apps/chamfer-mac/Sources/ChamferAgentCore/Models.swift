import Foundation

// MARK: - Generic JSON Value (for dynamic tool arguments)

public enum JSONValue: Codable, Equatable, Sendable {
    case string(String)
    case int(Int)
    case double(Double)
    case bool(Bool)
    case array([JSONValue])
    case object([String: JSONValue])
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let arr = try? container.decode([JSONValue].self) {
            self = .array(arr)
        } else if let obj = try? container.decode([String: JSONValue].self) {
            self = .object(obj)
        } else {
            throw DecodingError.typeMismatch(
                JSONValue.self,
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Unsupported JSON value")
            )
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let s): try container.encode(s)
        case .int(let i): try container.encode(i)
        case .double(let d): try container.encode(d)
        case .bool(let b): try container.encode(b)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        case .null: try container.encodeNil()
        }
    }

    public func prettyJSONString() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(self),
              let str = String(data: data, encoding: .utf8) else {
            return "{}"
        }
        return str
    }

    public static func parse(jsonString: String) throws -> JSONValue {
        guard let data = jsonString.data(using: .utf8) else {
            throw NSError(domain: "ChamferAgent", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid UTF-8"])
        }
        return try JSONDecoder().decode(JSONValue.self, from: data)
    }

    public var stringDictionary: [String: String]? {
        guard case .object(let dict) = self else { return nil }
        var out: [String: String] = [:]
        for (k, v) in dict {
            switch v {
            case .string(let s): out[k] = s
            case .int(let i): out[k] = String(i)
            case .double(let d): out[k] = String(d)
            case .bool(let b): out[k] = String(b)
            default: out[k] = v.prettyJSONString()
            }
        }
        return out
    }
}

// MARK: - Health & Dream Stats

public struct DreamStats: Codable, Equatable, Sendable {
    public let totalSemanticFacts: Int
    public let totalEpisodicEntries: Int
    public let totalPreferenceEpisodes: Int
    public let undreamedPreferenceEpisodes: Int
    public let editedOrpoPairsAvailable: Int
    public let totalDreamRuns: Int
    public let lastDreamAt: String?

    enum CodingKeys: String, CodingKey {
        case totalSemanticFacts = "total_semantic_facts"
        case totalEpisodicEntries = "total_episodic_entries"
        case totalPreferenceEpisodes = "total_preference_episodes"
        case undreamedPreferenceEpisodes = "undreamed_preference_episodes"
        case editedOrpoPairsAvailable = "edited_orpo_pairs_available"
        case totalDreamRuns = "total_dream_runs"
        case lastDreamAt = "last_dream_at"
    }
}

public struct HealthResponse: Codable, Equatable, Sendable {
    public let status: String
    public let service: String
    public let activeExperience: String?
    public let model: String
    public let coderModel: String?
    public let mlxRunning: Bool?
    public let mlxActiveModels: [String]?
    public let demoMode: Bool?
    public let offline: Bool?
    public let pendingApprovals: Int
    public let connectors: Int
    public let tools: Int
    public let dream: DreamStats?

    enum CodingKeys: String, CodingKey {
        case status, service, model, offline, connectors, tools, dream
        case activeExperience = "active_experience"
        case coderModel = "coder_model"
        case mlxRunning = "mlx_running"
        case mlxActiveModels = "mlx_active_models"
        case demoMode = "demo_mode"
        case pendingApprovals = "pending_approvals"
    }
}

// MARK: - Goals

public enum GoalStatus: String, Codable, Equatable, Sendable {
    case running
    case waitingApproval = "waiting_approval"
    case completed
    case failed
    case cancelled

    public var displayLabel: String {
        switch self {
        case .running: return "Running"
        case .waitingApproval: return "Needs Approval"
        case .completed: return "Completed"
        case .failed: return "Failed"
        case .cancelled: return "Cancelled"
        }
    }
}

public struct GoalStepRecord: Codable, Equatable, Identifiable, Sendable {
    public var id: String { "\(stepIndex)-\(timestampUtc)-\(kind)" }
    public let stepIndex: Int
    public let kind: String
    public let toolName: String?
    public let summary: String
    public let timestampUtc: String

    enum CodingKeys: String, CodingKey {
        case stepIndex = "step_index"
        case kind
        case toolName = "tool_name"
        case summary
        case timestampUtc = "timestamp_utc"
    }
}

public struct CitationRecord: Codable, Equatable, Identifiable, Sendable {
    public var id: String { "\(source)-\(label)" }
    public let source: String
    public let label: String
    public let snippet: String
}

public struct GoalRecord: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let prompt: String
    public let status: GoalStatus
    public let finalResponse: String?
    public let steps: [GoalStepRecord]
    public let citations: [CitationRecord]
    public let createdAt: String
    public let updatedAt: String

    enum CodingKeys: String, CodingKey {
        case id, prompt, status, steps, citations
        case finalResponse = "final_response"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

public struct GoalsListResponse: Codable, Sendable {
    public let goals: [GoalRecord]
}

// MARK: - Policy & Approvals

public enum RiskTier: String, Codable, Equatable, Sendable {
    case readOnly = "read_only"
    case localWrite = "local_write"
    case externalWrite = "external_write"
    case destructive

    public var displayLabel: String {
        switch self {
        case .readOnly: return "Read-Only"
        case .localWrite: return "Local Write"
        case .externalWrite: return "External Write"
        case .destructive: return "Destructive"
        }
    }
}

public enum ApprovalStatus: String, Codable, Equatable, Sendable {
    case pending
    case approved
    case editedAndApproved = "edited_and_approved"
    case rejected
}

public struct ApprovalRequest: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let goalId: String
    public let toolName: String
    public let connectorId: String
    public let riskTier: RiskTier
    public let reason: String
    public let tainted: Bool
    public let taintSources: [String]
    public let injectionWarnings: [String]
    public let proposedArgs: JSONValue
    public let editedArgs: JSONValue?
    public let promptMessagesJson: String
    public let status: ApprovalStatus
    public let decisionNote: String?
    public let createdAt: String
    public let decidedAt: String?

    enum CodingKeys: String, CodingKey {
        case id, reason, tainted, status
        case goalId = "goal_id"
        case toolName = "tool_name"
        case connectorId = "connector_id"
        case riskTier = "risk_tier"
        case taintSources = "taint_sources"
        case injectionWarnings = "injection_warnings"
        case proposedArgs = "proposed_args"
        case editedArgs = "edited_args"
        case promptMessagesJson = "prompt_messages_json"
        case decisionNote = "decision_note"
        case createdAt = "created_at"
        case decidedAt = "decided_at"
    }
}

public struct ApprovalsListResponse: Codable, Sendable {
    public let approvals: [ApprovalRequest]
}

public struct ApprovalDecisionPayload: Codable, Sendable {
    public let action: String
    public let editedArgs: JSONValue?
    public let note: String?

    enum CodingKeys: String, CodingKey {
        case action, note
        case editedArgs = "edited_args"
    }

    public static func approve(note: String? = nil) -> ApprovalDecisionPayload {
        ApprovalDecisionPayload(action: "approve", editedArgs: nil, note: note)
    }

    public static func edit(editedArgs: JSONValue, note: String? = nil) -> ApprovalDecisionPayload {
        ApprovalDecisionPayload(action: "edit", editedArgs: editedArgs, note: note)
    }

    public static func reject(note: String? = nil) -> ApprovalDecisionPayload {
        ApprovalDecisionPayload(action: "reject", editedArgs: nil, note: note)
    }
}

public struct ApprovalDecisionResponse: Codable, Sendable {
    public let approval: ApprovalRequest
    public let executionOutput: String?

    enum CodingKeys: String, CodingKey {
        case approval
        case executionOutput = "execution_output"
    }
}

// MARK: - Connectors & Tools

public struct ConnectorStatus: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let displayName: String
    public let kind: String
    public let configured: Bool
    public let demoMode: Bool
    public let toolCount: Int
    public let keychainService: String?
    public let allowedHosts: [String]

    enum CodingKeys: String, CodingKey {
        case id, kind, configured
        case displayName = "display_name"
        case demoMode = "demo_mode"
        case toolCount = "tool_count"
        case keychainService = "keychain_service"
        case allowedHosts = "allowed_hosts"
    }
}

public struct ToolSpec: Codable, Equatable, Identifiable, Sendable {
    public var id: String { name }
    public let name: String
    public let connectorId: String
    public let description: String
    public let riskTier: RiskTier
    public let externalUntrusted: Bool

    enum CodingKeys: String, CodingKey {
        case name, description
        case connectorId = "connector_id"
        case riskTier = "risk_tier"
        case externalUntrusted = "external_untrusted"
    }
}

public struct ConnectorsResponse: Codable, Sendable {
    public let connectors: [ConnectorStatus]
    public let tools: [ToolSpec]
}

// MARK: - Memory, Dreaming & Audit

public struct SemanticFact: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let domain: String
    public let factText: String
    public let source: String
    public let confidence: Double
    public let tokenCount: Int
    public let active: Bool
    public let createdAt: String
    public let updatedAt: String

    enum CodingKeys: String, CodingKey {
        case id, domain, source, confidence, active
        case factText = "fact_text"
        case tokenCount = "token_count"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

public struct EpisodicEntry: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let goalId: String?
    public let source: String
    public let title: String
    public let content: String
    public let createdAt: String
    public let score: Double?

    enum CodingKeys: String, CodingKey {
        case id, source, title, content, score
        case goalId = "goal_id"
        case createdAt = "created_at"
    }
}

public struct MemoryResponse: Codable, Sendable {
    public let facts: [SemanticFact]
    public let episodes: [EpisodicEntry]
}

public struct DreamPassReceipt: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let episodesProcessed: Int
    public let rulesCreatedOrUpdated: Int
    public let orpoPairsExported: Int
    public let orpoExportPath: String?
    public let summary: String
    public let createdAt: String

    enum CodingKeys: String, CodingKey {
        case id, summary
        case episodesProcessed = "episodes_processed"
        case rulesCreatedOrUpdated = "rules_created_or_updated"
        case orpoPairsExported = "orpo_pairs_exported"
        case orpoExportPath = "orpo_export_path"
        case createdAt = "created_at"
    }
}

public struct AuditEntry: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let goalId: String?
    public let eventType: String
    public let toolName: String?
    public let riskTier: String?
    public let tainted: Bool
    public let detail: String
    public let createdAt: String

    enum CodingKeys: String, CodingKey {
        case id, tainted, detail
        case goalId = "goal_id"
        case eventType = "event_type"
        case toolName = "tool_name"
        case riskTier = "risk_tier"
        case createdAt = "created_at"
    }
}

public struct AuditListResponse: Codable, Sendable {
    public let audit: [AuditEntry]
}

// MARK: - Live SSE Events

public struct AgentEventEnvelope: Codable, Equatable, Sendable {
    public let type: String
    public let goalId: String?
    public let summary: String?
    public let toolName: String?
    public let approval: ApprovalRequest?
    public let receipt: DreamPassReceipt?

    enum CodingKeys: String, CodingKey {
        case type, summary, approval, receipt
        case goalId = "goal_id"
        case toolName = "tool_name"
    }

    public static func parseSSELine(_ line: String) -> AgentEventEnvelope? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("data:") else { return nil }
        let jsonStr = trimmed.dropFirst("data:".count).trimmingCharacters(in: .whitespaces)
        guard let data = jsonStr.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(AgentEventEnvelope.self, from: data)
    }
}

// MARK: - Persistent Configuration (`~/.config/chamfer/agent.toml`) & OAuth

public struct McpServerConfig: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var displayName: String
    public var command: String
    public var args: [String]
    public var allowNetwork: Bool
    public var defaultRisk: String?
    public var externalUntrusted: Bool

    public init(
        id: String,
        displayName: String,
        command: String,
        args: [String] = [],
        allowNetwork: Bool = false,
        defaultRisk: String? = nil,
        externalUntrusted: Bool = true
    ) {
        self.id = id
        self.displayName = displayName
        self.command = command
        self.args = args
        self.allowNetwork = allowNetwork
        self.defaultRisk = defaultRisk
        self.externalUntrusted = externalUntrusted
    }

    enum CodingKeys: String, CodingKey {
        case id, command, args
        case displayName = "display_name"
        case allowNetwork = "allow_network"
        case defaultRisk = "default_risk"
        case externalUntrusted = "external_untrusted"
    }
}

public struct AgentConfigModel: Codable, Equatable, Sendable {
    public var model: String
    public var coderModel: String
    public var defaultExperience: String
    public var recentRepos: [String]
    public var bind: String
    public var demoMode: Bool
    public var offline: Bool
    public var autoStartMlx: Bool
    public var speculativeMode: String
    public var requireApprovalForLocalWrite: Bool
    public var deniedTools: [String]
    public var gmailOauthClientId: String?
    public var mcpServers: [McpServerConfig]

    public init(
        model: String = "vllm/chamfer-assistant-30b-k64-v1",
        coderModel: String = "vllm/chamfer-qwen3-coder-30b-k64-v1",
        defaultExperience: String = "picker",
        recentRepos: [String] = [],
        bind: String = "127.0.0.1:7878",
        demoMode: Bool = false,
        offline: Bool = false,
        autoStartMlx: Bool = true,
        speculativeMode: String = "suffix",
        requireApprovalForLocalWrite: Bool = false,
        deniedTools: [String] = [],
        gmailOauthClientId: String? = nil,
        mcpServers: [McpServerConfig] = []
    ) {
        self.model = model
        self.coderModel = coderModel
        self.defaultExperience = defaultExperience
        self.recentRepos = recentRepos
        self.bind = bind
        self.demoMode = demoMode
        self.offline = offline
        self.autoStartMlx = autoStartMlx
        self.speculativeMode = speculativeMode
        self.requireApprovalForLocalWrite = requireApprovalForLocalWrite
        self.deniedTools = deniedTools
        self.gmailOauthClientId = gmailOauthClientId
        self.mcpServers = mcpServers
    }

    enum CodingKeys: String, CodingKey {
        case model, bind, offline
        case coderModel = "coder_model"
        case defaultExperience = "default_experience"
        case recentRepos = "recent_repos"
        case demoMode = "demo_mode"
        case autoStartMlx = "auto_start_mlx"
        case speculativeMode = "speculative_mode"
        case requireApprovalForLocalWrite = "require_approval_for_local_write"
        case deniedTools = "denied_tools"
        case gmailOauthClientId = "gmail_oauth_client_id"
        case mcpServers = "mcp_servers"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.model = try c.decodeIfPresent(String.self, forKey: .model) ?? "vllm/chamfer-assistant-30b-k64-v1"
        self.coderModel = try c.decodeIfPresent(String.self, forKey: .coderModel) ?? "vllm/chamfer-qwen3-coder-30b-k64-v1"
        self.defaultExperience = try c.decodeIfPresent(String.self, forKey: .defaultExperience) ?? "picker"
        self.recentRepos = try c.decodeIfPresent([String].self, forKey: .recentRepos) ?? []
        self.bind = try c.decodeIfPresent(String.self, forKey: .bind) ?? "127.0.0.1:7878"
        self.demoMode = try c.decodeIfPresent(Bool.self, forKey: .demoMode) ?? false
        self.offline = try c.decodeIfPresent(Bool.self, forKey: .offline) ?? false
        self.autoStartMlx = try c.decodeIfPresent(Bool.self, forKey: .autoStartMlx) ?? true
        self.speculativeMode = try c.decodeIfPresent(String.self, forKey: .speculativeMode) ?? "suffix"
        self.requireApprovalForLocalWrite = try c.decodeIfPresent(Bool.self, forKey: .requireApprovalForLocalWrite) ?? false
        self.deniedTools = try c.decodeIfPresent([String].self, forKey: .deniedTools) ?? []
        self.gmailOauthClientId = try c.decodeIfPresent(String.self, forKey: .gmailOauthClientId)
        self.mcpServers = try c.decodeIfPresent([McpServerConfig].self, forKey: .mcpServers) ?? []
    }
}

// MARK: - Unified Experience Switcher & Coding Workspace

public struct ExperienceSwitchResponse: Codable, Sendable {
    public let status: String
    public let activeExperience: String
    public let targetModel: String
    public let mlxSwapTriggered: Bool

    enum CodingKeys: String, CodingKey {
        case status
        case activeExperience = "active_experience"
        case targetModel = "target_model"
        case mlxSwapTriggered = "mlx_swap_triggered"
    }
}

public struct RepoOverview: Codable, Equatable, Sendable {
    public let repoPath: String
    public let repoName: String
    public let isGitRepo: Bool
    public let branch: String
    public let dirtyFiles: [String]
    public let indexedFiles: Int
    public let totalSymbols: Int
    public let topFiles: [String]
    public let repomapPreview: String

    enum CodingKeys: String, CodingKey {
        case branch
        case repoPath = "repo_path"
        case repoName = "repo_name"
        case isGitRepo = "is_git_repo"
        case dirtyFiles = "dirty_files"
        case indexedFiles = "indexed_files"
        case totalSymbols = "total_symbols"
        case topFiles = "top_files"
        case repomapPreview = "repomap_preview"
    }
}

public struct OpenRepoResponse: Codable, Sendable {
    public let repo: RepoOverview
    public let recentRepos: [String]

    enum CodingKeys: String, CodingKey {
        case repo
        case recentRepos = "recent_repos"
    }
}

public struct SubagentExecutionSummary: Codable, Equatable, Identifiable, Sendable {
    public var id: String { "\(wave)-\(agentId)" }
    public let agentId: String
    public let wave: Int
    public let ownedFiles: [String]
    public let filesChanged: [String]
    public let status: String
    public let tokens: Int

    enum CodingKeys: String, CodingKey {
        case wave, status, tokens
        case agentId = "agent_id"
        case ownedFiles = "owned_files"
        case filesChanged = "files_changed"
    }
}

public struct CoderRunRecord: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let repoPath: String
    public let prompt: String
    public let model: String
    public let executionMode: String
    public let status: String
    public let responseText: String?
    public let unifiedDiff: String
    public let filesChanged: [String]
    public let verifiedOk: Bool?
    public let testsPassed: Int
    public let testsFailed: Int
    public let verifyOutput: String
    public let inputTokens: Int
    public let outputTokens: Int
    public let totalTokens: Int
    public let costUsd: Double
    public let combineTier: String?
    public let subagents: [SubagentExecutionSummary]
    public let createdAt: String

    enum CodingKeys: String, CodingKey {
        case id, prompt, model, status, subagents
        case repoPath = "repo_path"
        case executionMode = "execution_mode"
        case responseText = "response_text"
        case unifiedDiff = "unified_diff"
        case filesChanged = "files_changed"
        case verifiedOk = "verified_ok"
        case testsPassed = "tests_passed"
        case testsFailed = "tests_failed"
        case verifyOutput = "verify_output"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case totalTokens = "total_tokens"
        case costUsd = "cost_usd"
        case combineTier = "combine_tier"
        case createdAt = "created_at"
    }
}

public struct CoderStateResponse: Codable, Sendable {
    public let coderModel: String
    public let activeRepo: RepoOverview?
    public let recentRepos: [String]
    public let runs: [CoderRunRecord]
    public let mlxRunning: Bool
    public let mlxActiveModels: [String]

    enum CodingKeys: String, CodingKey {
        case runs
        case coderModel = "coder_model"
        case activeRepo = "active_repo"
        case recentRepos = "recent_repos"
        case mlxRunning = "mlx_running"
        case mlxActiveModels = "mlx_active_models"
    }
}

public struct CoderPlanResponse: Codable, Sendable {
    public let mode: String
    public let preview: String
    public let sharedContract: String?

    enum CodingKeys: String, CodingKey {
        case mode, preview
        case sharedContract = "shared_contract"
    }
}

public struct ConfigEnvelope: Codable, Sendable {
    public let config: AgentConfigModel
    public let configPath: String
    public let recommendedModels: [String]?

    enum CodingKeys: String, CodingKey {
        case config
        case configPath = "config_path"
        case recommendedModels = "recommended_models"
    }
}

public struct OAuthStartResponse: Codable, Sendable {
    public let authUrl: String
    public let state: String
    public let redirectUri: String

    enum CodingKeys: String, CodingKey {
        case state
        case authUrl = "auth_url"
        case redirectUri = "redirect_uri"
    }
}
