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

public struct RuntimeStatus: Codable, Equatable, Sendable {
    public let state: String
    public let targetModel: String
    public let message: String
    public let vllmMlxInstalled: Bool
    public let modelCachedLocally: Bool
    public let installCommand: String?

    public init(
        state: String,
        targetModel: String,
        message: String,
        vllmMlxInstalled: Bool,
        modelCachedLocally: Bool,
        installCommand: String? = nil
    ) {
        self.state = state
        self.targetModel = targetModel
        self.message = message
        self.vllmMlxInstalled = vllmMlxInstalled
        self.modelCachedLocally = modelCachedLocally
        self.installCommand = installCommand
    }

    enum CodingKeys: String, CodingKey {
        case state, message
        case targetModel = "target_model"
        case vllmMlxInstalled = "vllm_mlx_installed"
        case modelCachedLocally = "model_cached_locally"
        case installCommand = "install_command"
    }
}

public struct RuntimeRecheckResponse: Codable, Sendable {
    public let runtime: RuntimeStatus
}

public struct HealthResponse: Codable, Equatable, Sendable {
    public let status: String
    public let service: String
    public let activeExperience: String?
    public let model: String
    public let coderModel: String?
    public let mlxRunning: Bool?
    public let mlxActiveModels: [String]?
    public let runtime: RuntimeStatus?
    public let demoMode: Bool?
    public let offline: Bool?
    public let pendingApprovals: Int
    public let connectors: Int
    public let tools: Int
    public let dream: DreamStats?

    enum CodingKeys: String, CodingKey {
        case status, service, model, runtime, offline, connectors, tools, dream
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

    public init(source: String, label: String, snippet: String) {
        self.source = source
        self.label = label
        self.snippet = snippet
    }
}

public struct GoalMessageRecord: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let role: String
    public let content: String
    public let toolSummaries: [String]
    public let citations: [CitationRecord]
    public let inputTokens: Int
    public let outputTokens: Int
    public let durationMs: Int
    public let tokensPerSec: Double
    public let timestampUtc: String

    public init(
        id: String,
        role: String,
        content: String,
        toolSummaries: [String] = [],
        citations: [CitationRecord] = [],
        inputTokens: Int = 0,
        outputTokens: Int = 0,
        durationMs: Int = 0,
        tokensPerSec: Double = 0.0,
        timestampUtc: String
    ) {
        self.id = id
        self.role = role
        self.content = content
        self.toolSummaries = toolSummaries
        self.citations = citations
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.durationMs = durationMs
        self.tokensPerSec = tokensPerSec
        self.timestampUtc = timestampUtc
    }

    enum CodingKeys: String, CodingKey {
        case id, role, content, citations
        case toolSummaries = "tool_summaries"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case durationMs = "duration_ms"
        case tokensPerSec = "tokens_per_sec"
        case timestampUtc = "timestamp_utc"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.role = try c.decode(String.self, forKey: .role)
        self.content = try c.decode(String.self, forKey: .content)
        self.toolSummaries = try c.decodeIfPresent([String].self, forKey: .toolSummaries) ?? []
        self.citations = try c.decodeIfPresent([CitationRecord].self, forKey: .citations) ?? []
        self.inputTokens = try c.decodeIfPresent(Int.self, forKey: .inputTokens) ?? 0
        self.outputTokens = try c.decodeIfPresent(Int.self, forKey: .outputTokens) ?? 0
        self.durationMs = try c.decodeIfPresent(Int.self, forKey: .durationMs) ?? 0
        self.tokensPerSec = try c.decodeIfPresent(Double.self, forKey: .tokensPerSec) ?? 0.0
        self.timestampUtc = try c.decodeIfPresent(String.self, forKey: .timestampUtc) ?? ""
    }
}

public struct GoalRecord: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let prompt: String
    public let status: GoalStatus
    public let finalResponse: String?
    public let messages: [GoalMessageRecord]
    public let steps: [GoalStepRecord]
    public let citations: [CitationRecord]
    public let createdAt: String
    public let updatedAt: String

    public var displayTitle: String {
        let firstLine = prompt
            .split(separator: "\n", maxSplits: 1)
            .first
            .map(String.init) ?? prompt
        let trimmed = firstLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.count <= 44 { return trimmed.isEmpty ? "Untitled Chat" : trimmed }
        return String(trimmed.prefix(43)) + "…"
    }

    public var effectiveMessages: [GoalMessageRecord] {
        if !messages.isEmpty {
            return messages
        }
        var out: [GoalMessageRecord] = [
            GoalMessageRecord(id: "\(id)-u0", role: "user", content: prompt, timestampUtc: createdAt)
        ]
        if let resp = finalResponse, !resp.isEmpty {
            out.append(
                GoalMessageRecord(
                    id: "\(id)-a0",
                    role: "assistant",
                    content: resp,
                    citations: citations,
                    timestampUtc: updatedAt
                )
            )
        }
        return out
    }

    enum CodingKeys: String, CodingKey {
        case id, prompt, status, messages, steps, citations
        case finalResponse = "final_response"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.prompt = try c.decode(String.self, forKey: .prompt)
        self.status = try c.decode(GoalStatus.self, forKey: .status)
        self.finalResponse = try c.decodeIfPresent(String.self, forKey: .finalResponse)
        self.messages = try c.decodeIfPresent([GoalMessageRecord].self, forKey: .messages) ?? []
        self.steps = try c.decodeIfPresent([GoalStepRecord].self, forKey: .steps) ?? []
        self.citations = try c.decodeIfPresent([CitationRecord].self, forKey: .citations) ?? []
        self.createdAt = try c.decode(String.self, forKey: .createdAt)
        self.updatedAt = try c.decode(String.self, forKey: .updatedAt)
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
    public let connectionState: String
    public let toolCount: Int
    public let keychainService: String?
    public let allowedHosts: [String]

    enum CodingKeys: String, CodingKey {
        case id, kind, configured
        case displayName = "display_name"
        case demoMode = "demo_mode"
        case connectionState = "connection_state"
        case toolCount = "tool_count"
        case keychainService = "keychain_service"
        case allowedHosts = "allowed_hosts"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.displayName = try c.decode(String.self, forKey: .displayName)
        self.kind = try c.decode(String.self, forKey: .kind)
        self.configured = try c.decode(Bool.self, forKey: .configured)
        self.demoMode = try c.decode(Bool.self, forKey: .demoMode)
        if let explicit = try c.decodeIfPresent(String.self, forKey: .connectionState) {
            self.connectionState = explicit
        } else if self.kind == "builtin_local" {
            self.connectionState = "local"
        } else if self.demoMode {
            self.connectionState = "demo_forced"
        } else if self.configured {
            self.connectionState = "connected"
        } else {
            self.connectionState = "not_connected"
        }
        self.toolCount = try c.decode(Int.self, forKey: .toolCount)
        self.keychainService = try c.decodeIfPresent(String.self, forKey: .keychainService)
        self.allowedHosts = try c.decodeIfPresent([String].self, forKey: .allowedHosts) ?? []
    }
}

public struct ConnectorTestResponse: Codable, Equatable, Sendable {
    public let ok: Bool
    public let connectorId: String
    public let account: String?
    public let message: String

    enum CodingKeys: String, CodingKey {
        case ok, account, message
        case connectorId = "connector_id"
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
    public let message: String?
    public let state: String?
    public let targetModel: String?
    public let toolName: String?
    public let phase: String?
    public let detail: String?
    public let delta: String?
    public let tokensSoFar: Int?
    public let liveTokPerSec: Double?
    public let connectorId: String?
    public let connected: Bool?
    public let approval: ApprovalRequest?
    public let receipt: DreamPassReceipt?

    enum CodingKeys: String, CodingKey {
        case type, summary, message, state, phase, detail, delta, connected, approval, receipt
        case goalId = "goal_id"
        case targetModel = "target_model"
        case toolName = "tool_name"
        case tokensSoFar = "tokens_so_far"
        case liveTokPerSec = "live_tok_per_sec"
        case connectorId = "connector_id"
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
    public var escalationModel: String?
    public var autoEscalateOnError: Bool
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
        escalationModel: String? = nil,
        autoEscalateOnError: Bool = true,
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
        self.escalationModel = escalationModel
        self.autoEscalateOnError = autoEscalateOnError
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
        case escalationModel = "escalation_model"
        case autoEscalateOnError = "auto_escalate_on_error"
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
        self.escalationModel = try c.decodeIfPresent(String.self, forKey: .escalationModel)
        self.autoEscalateOnError = try c.decodeIfPresent(Bool.self, forKey: .autoEscalateOnError) ?? true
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

public struct ProceduralPlaybook: Codable, Identifiable, Equatable, Sendable {
    public let id: String
    public let triggerPhrase: String
    public let title: String
    public let stepsText: String
    public let requiredTools: [String]
    public let enabled: Bool
    public let createdAt: String
    public let updatedAt: String

    enum CodingKeys: String, CodingKey {
        case id, title, enabled
        case triggerPhrase = "trigger_phrase"
        case stepsText = "steps_text"
        case requiredTools = "required_tools"
        case createdAt = "created_at"
        case updatedAt = "updated_at"
    }
}

public struct PlaybooksListResponse: Codable, Sendable {
    public let playbooks: [ProceduralPlaybook]
}

// MARK: - Unified Experience Switcher & Coding Workspace

public struct ExperienceSwitchResponse: Codable, Sendable {
    public let status: String
    public let activeExperience: String
    public let targetModel: String
    public let mlxSwapTriggered: Bool
    public let runtime: RuntimeStatus?

    enum CodingKeys: String, CodingKey {
        case status, runtime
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
    public let durationMs: Int
    public let tokensPerSec: Double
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
        case durationMs = "duration_ms"
        case tokensPerSec = "tokens_per_sec"
        case costUsd = "cost_usd"
        case combineTier = "combine_tier"
        case createdAt = "created_at"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(String.self, forKey: .id)
        self.repoPath = try c.decode(String.self, forKey: .repoPath)
        self.prompt = try c.decode(String.self, forKey: .prompt)
        self.model = try c.decode(String.self, forKey: .model)
        self.executionMode = try c.decode(String.self, forKey: .executionMode)
        self.status = try c.decode(String.self, forKey: .status)
        self.responseText = try c.decodeIfPresent(String.self, forKey: .responseText)
        self.unifiedDiff = try c.decodeIfPresent(String.self, forKey: .unifiedDiff) ?? ""
        self.filesChanged = try c.decodeIfPresent([String].self, forKey: .filesChanged) ?? []
        self.verifiedOk = try c.decodeIfPresent(Bool.self, forKey: .verifiedOk)
        self.testsPassed = try c.decodeIfPresent(Int.self, forKey: .testsPassed) ?? 0
        self.testsFailed = try c.decodeIfPresent(Int.self, forKey: .testsFailed) ?? 0
        self.verifyOutput = try c.decodeIfPresent(String.self, forKey: .verifyOutput) ?? ""
        self.inputTokens = try c.decodeIfPresent(Int.self, forKey: .inputTokens) ?? 0
        self.outputTokens = try c.decodeIfPresent(Int.self, forKey: .outputTokens) ?? 0
        self.totalTokens = try c.decodeIfPresent(Int.self, forKey: .totalTokens) ?? 0
        self.durationMs = try c.decodeIfPresent(Int.self, forKey: .durationMs) ?? 0
        self.tokensPerSec = try c.decodeIfPresent(Double.self, forKey: .tokensPerSec) ?? 0.0
        self.costUsd = try c.decodeIfPresent(Double.self, forKey: .costUsd) ?? 0.0
        self.combineTier = try c.decodeIfPresent(String.self, forKey: .combineTier)
        self.subagents = try c.decodeIfPresent([SubagentExecutionSummary].self, forKey: .subagents) ?? []
        self.createdAt = try c.decode(String.self, forKey: .createdAt)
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
