import Foundation

public enum AgentClientError: LocalizedError, Sendable {
    case invalidURL(String)
    case httpError(Int, String)

    public var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            return "Invalid Chamfer daemon URL: \(url)"
        case .httpError(let code, let body):
            struct ErrorPayload: Decodable {
                let error: String?
            }
            if let data = body.data(using: .utf8),
               let obj = try? JSONDecoder().decode(ErrorPayload.self, from: data),
               let message = obj.error, !message.isEmpty {
                return message
            }
            let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? "Request failed (HTTP \(code))." : trimmed
        }
    }
}

/// Async/await HTTP + SSE client talking exclusively to the loopback `chamfer-agentd` daemon.
public struct AgentClient: Sendable {
    public let baseURL: URL
    private let session: URLSession

    public init(baseURL: URL = URL(string: "http://127.0.0.1:7878")!, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.session = session
    }

    private func makeRequest(path: String, method: String = "GET", body: Data? = nil) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: baseURL) else {
            throw AgentClientError.invalidURL(path)
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.timeoutInterval = 180
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        return req
    }

    private func perform<T: Decodable>(_ req: URLRequest) async throws -> T {
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let msg = String(data: data, encoding: .utf8) ?? ""
            throw AgentClientError.httpError(http.statusCode, msg)
        }
        return try JSONDecoder().decode(T.self, from: data)
    }

    public func health() async throws -> HealthResponse {
        try await perform(try makeRequest(path: "/v1/health"))
    }

    public func recheckRuntime() async throws -> RuntimeStatus {
        let resp: RuntimeRecheckResponse = try await perform(try makeRequest(path: "/v1/runtime/recheck", method: "POST"))
        return resp.runtime
    }

    public func listGoals() async throws -> [GoalRecord] {
        let resp: GoalsListResponse = try await perform(try makeRequest(path: "/v1/goals"))
        return resp.goals
    }

    public func submitGoal(prompt: String) async throws -> GoalRecord {
        let body = try JSONEncoder().encode(["prompt": prompt])
        return try await perform(try makeRequest(path: "/v1/goals", method: "POST", body: body))
    }

    public func replyToGoal(id: String, message: String) async throws -> GoalRecord {
        let body = try JSONEncoder().encode(["message": message])
        return try await perform(try makeRequest(path: "/v1/goals/\(id)/reply", method: "POST", body: body))
    }

    public func retryGoalSmarter(id: String, model: String? = nil) async throws -> GoalRecord {
        let payload: [String: String] = model.map { ["model": $0] } ?? [:]
        let body = try JSONEncoder().encode(payload)
        return try await perform(try makeRequest(path: "/v1/goals/\(id)/retry-smarter", method: "POST", body: body))
    }

    public func listPlaybooks() async throws -> [ProceduralPlaybook] {
        let resp: PlaybooksListResponse = try await perform(try makeRequest(path: "/v1/playbooks"))
        return resp.playbooks
    }

    public func upsertPlaybook(triggerPhrase: String, title: String, stepsText: String, requiredTools: [String]) async throws -> ProceduralPlaybook {
        struct Body: Encodable {
            let trigger_phrase: String
            let title: String
            let steps_text: String
            let required_tools: [String]
            let enabled: Bool
        }
        let body = try JSONEncoder().encode(Body(trigger_phrase: triggerPhrase, title: title, steps_text: stepsText, required_tools: requiredTools, enabled: true))
        return try await perform(try makeRequest(path: "/v1/playbooks", method: "POST", body: body))
    }

    public func deletePlaybook(id: String) async throws {
        let req = try makeRequest(path: "/v1/playbooks/\(id)", method: "DELETE")
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func deleteGoal(id: String) async throws {
        let req = try makeRequest(path: "/v1/goals/\(id)", method: "DELETE")
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func listApprovals(pendingOnly: Bool = false) async throws -> [ApprovalRequest] {
        let q = pendingOnly ? "/v1/approvals?pending_only=true" : "/v1/approvals"
        let resp: ApprovalsListResponse = try await perform(try makeRequest(path: q))
        return resp.approvals
    }

    public func decideApproval(id: String, decision: ApprovalDecisionPayload) async throws -> ApprovalDecisionResponse {
        let body = try JSONEncoder().encode(decision)
        return try await perform(try makeRequest(path: "/v1/approvals/\(id)/decide", method: "POST", body: body))
    }

    public func listConnectors() async throws -> ConnectorsResponse {
        try await perform(try makeRequest(path: "/v1/connectors"))
    }

    public func saveConnectorSecret(keychainService: String, token: String) async throws {
        let payload = ["keychain_service": keychainService, "token": token]
        let body = try JSONEncoder().encode(payload)
        let req = try makeRequest(path: "/v1/connectors/secret", method: "POST", body: body)
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func deleteConnectorSecret(keychainService: String) async throws {
        let encoded = keychainService.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? keychainService
        let req = try makeRequest(path: "/v1/connectors/secret/\(encoded)", method: "DELETE")
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func testConnector(id: String) async throws -> ConnectorTestResponse {
        try await perform(try makeRequest(path: "/v1/connectors/\(id)/test", method: "POST"))
    }

    public func installDeclarativeConnector(filename: String, tomlContent: String) async throws {
        let payload = ["filename": filename, "toml_content": tomlContent]
        let body = try JSONEncoder().encode(payload)
        let req = try makeRequest(path: "/v1/connectors/declarative", method: "POST", body: body)
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func listMemory(domain: String? = nil, query: String? = nil) async throws -> MemoryResponse {
        var comps = URLComponents(url: baseURL.appendingPathComponent("v1/memory"), resolvingAgainstBaseURL: false)
        var items: [URLQueryItem] = []
        if let domain, !domain.isEmpty { items.append(URLQueryItem(name: "domain", value: domain)) }
        if let query, !query.isEmpty { items.append(URLQueryItem(name: "q", value: query)) }
        if !items.isEmpty { comps?.queryItems = items }
        guard let url = comps?.url else {
            throw AgentClientError.invalidURL("/v1/memory")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "GET"
        return try await perform(req)
    }

    public func upsertFact(domain: String, factText: String) async throws -> SemanticFact {
        let body = try JSONEncoder().encode(["domain": domain, "fact_text": factText])
        return try await perform(try makeRequest(path: "/v1/memory", method: "POST", body: body))
    }

    public func deleteFact(id: String) async throws {
        let req = try makeRequest(path: "/v1/memory/\(id)", method: "DELETE")
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func dreamStats() async throws -> DreamStats {
        try await perform(try makeRequest(path: "/v1/dream/stats"))
    }

    public func runDreamPass() async throws -> DreamPassReceipt {
        try await perform(try makeRequest(path: "/v1/dream/run", method: "POST"))
    }

    public func listAudit() async throws -> [AuditEntry] {
        let resp: AuditListResponse = try await perform(try makeRequest(path: "/v1/audit"))
        return resp.audit
    }

    public func getConfig() async throws -> ConfigEnvelope {
        try await perform(try makeRequest(path: "/v1/config"))
    }

    public func updateConfig(_ config: AgentConfigModel) async throws -> ConfigEnvelope {
        let body = try JSONEncoder().encode(config)
        return try await perform(try makeRequest(path: "/v1/config", method: "PUT", body: body))
    }

    public func addMcpServer(_ cfg: McpServerConfig) async throws {
        let body = try JSONEncoder().encode(cfg)
        let req = try makeRequest(path: "/v1/mcp/add", method: "POST", body: body)
        let (data, resp) = try await session.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw AgentClientError.httpError(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }
    }

    public func startGmailOAuth(clientId: String? = nil, clientSecret: String? = nil) async throws -> OAuthStartResponse {
        var payload: [String: String] = ["redirect_base": baseURL.absoluteString]
        if let clientId, !clientId.isEmpty {
            payload["client_id"] = clientId
        }
        if let clientSecret, !clientSecret.isEmpty {
            payload["client_secret"] = clientSecret
        }
        let body = try JSONEncoder().encode(payload)
        return try await perform(try makeRequest(path: "/v1/oauth/gmail/start", method: "POST", body: body))
    }

    public func switchExperience(_ experience: String, skipMlxSwap: Bool = false) async throws -> ExperienceSwitchResponse {
        struct Payload: Encodable {
            let experience: String
            let skip_mlx_swap: Bool
        }
        let body = try JSONEncoder().encode(Payload(experience: experience, skip_mlx_swap: skipMlxSwap))
        return try await perform(try makeRequest(path: "/v1/experience/switch", method: "POST", body: body))
    }

    public func coderState() async throws -> CoderStateResponse {
        try await perform(try makeRequest(path: "/v1/coder/state"))
    }

    public func coderOpenRepo(path: String) async throws -> OpenRepoResponse {
        let body = try JSONEncoder().encode(["repo_path": path])
        return try await perform(try makeRequest(path: "/v1/coder/open", method: "POST", body: body))
    }

    public func coderPlanTask(repoPath: String?, prompt: String) async throws -> CoderPlanResponse {
        struct Payload: Encodable {
            let repo_path: String?
            let prompt: String
        }
        let body = try JSONEncoder().encode(Payload(repo_path: repoPath, prompt: prompt))
        return try await perform(try makeRequest(path: "/v1/coder/plan", method: "POST", body: body))
    }

    public func coderRunTask(
        repoPath: String?,
        prompt: String,
        autoApply: Bool,
        verify: Bool,
        forceSubagents: Bool
    ) async throws -> CoderRunRecord {
        struct Payload: Encodable {
            let repo_path: String?
            let prompt: String
            let auto_apply: Bool
            let verify: Bool
            let force_subagents: Bool
        }
        let body = try JSONEncoder().encode(
            Payload(
                repo_path: repoPath,
                prompt: prompt,
                auto_apply: autoApply,
                verify: verify,
                force_subagents: forceSubagents
            )
        )
        return try await perform(try makeRequest(path: "/v1/coder/run", method: "POST", body: body))
    }

    public func coderClearChat(repoPath: String?) async throws {
        struct Payload: Encodable { let repo_path: String? }
        let body = try JSONEncoder().encode(Payload(repo_path: repoPath))
        let req = try makeRequest(path: "/v1/coder/clear", method: "POST", body: body)
        _ = try await session.data(for: req)
    }

    public func coderRunDream(repoPath: String?) async throws -> JSONValue {
        struct Payload: Encodable { let repo_path: String? }
        let body = try JSONEncoder().encode(Payload(repo_path: repoPath))
        return try await perform(try makeRequest(path: "/v1/coder/dream", method: "POST", body: body))
    }

    /// Streams live Server-Sent Events from `/v1/events`.
    public func eventStream() -> AsyncStream<AgentEventEnvelope> {
        let req = try? makeRequest(path: "/v1/events")
        let session = self.session
        return AsyncStream { continuation in
            let task = Task {
                guard let req else {
                    continuation.finish()
                    return
                }
                do {
                    let (bytes, _) = try await session.bytes(for: req)
                    for try await line in bytes.lines {
                        if let ev = AgentEventEnvelope.parseSSELine(line) {
                            continuation.yield(ev)
                        }
                    }
                } catch {
                    // Stream closed or daemon offline; caller handles reconnect
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }
}
