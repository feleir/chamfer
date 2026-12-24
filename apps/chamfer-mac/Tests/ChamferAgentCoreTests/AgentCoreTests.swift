import Foundation
import Testing
@testable import ChamferAgentCore

@Suite("ChamferAgentCore Serialization & SSE Tests")
struct AgentCoreTests {
    @Test("Decodes /v1/health response with DreamStats")
    func decodesHealthResponse() throws {
        let json = """
        {
          "status": "ok",
          "service": "chamfer-agentd",
          "model": "vllm/chamfer-assistant-30b-k64-v1",
          "pending_approvals": 2,
          "connectors": 3,
          "tools": 11,
          "dream": {
            "total_semantic_facts": 4,
            "total_episodic_entries": 12,
            "total_preference_episodes": 5,
            "undreamed_preference_episodes": 1,
            "edited_orpo_pairs_available": 3,
            "total_dream_runs": 2,
            "last_dream_at": "2026-12-23T23:00:00Z"
          }
        }
        """
        let decoded = try JSONDecoder().decode(HealthResponse.self, from: Data(json.utf8))
        #expect(decoded.status == "ok")
        #expect(decoded.pendingApprovals == 2)
        #expect(decoded.tools == 11)
        #expect(decoded.dream?.editedOrpoPairsAvailable == 3)
    }

    @Test("Decodes tainted ApprovalRequest and encodes Edit decision payload")
    func decodesApprovalAndEncodesDecision() throws {
        let json = """
        {
          "id": "appr-123",
          "goal_id": "goal-456",
          "tool_name": "gmail_send",
          "connector_id": "gmail",
          "risk_tier": "external_write",
          "reason": "External side effect requires human approval",
          "tainted": true,
          "taint_sources": ["gmail:msg_101"],
          "injection_warnings": ["prompt_override_phrase"],
          "proposed_args": {"to": "billing@cloudhost.example", "subject": "Re: INV", "body": "Confirmed"},
          "edited_args": null,
          "prompt_messages_json": "[]",
          "status": "pending",
          "decision_note": null,
          "created_at": "2026-12-23T23:10:00Z",
          "decided_at": null
        }
        """
        let appr = try JSONDecoder().decode(ApprovalRequest.self, from: Data(json.utf8))
        #expect(appr.tainted == true)
        #expect(appr.riskTier == .externalWrite)
        #expect(appr.injectionWarnings == ["prompt_override_phrase"])
        #expect(appr.proposedArgs.stringDictionary?["to"] == "billing@cloudhost.example")

        let edited = try JSONValue.parse(jsonString: #"{"to":"billing@cloudhost.example","body":"Approved."}"#)
        let payload = ApprovalDecisionPayload.edit(editedArgs: edited, note: "Keep short")
        let encoded = String(data: try JSONEncoder().encode(payload), encoding: .utf8)!
        #expect(encoded.contains(#""action":"edit""#))
        #expect(encoded.contains(#""note":"Keep short""#))
    }

    @Test("Parses live SSE data line from /v1/events")
    func parsesSSEEventLine() {
        let line = #"data: {"type":"goal_updated","goal_id":"goal-1","status":"completed","summary":"Done"}"#
        let ev = AgentEventEnvelope.parseSSELine(line)
        #expect(ev?.type == "goal_updated")
        #expect(ev?.goalId == "goal-1")
        #expect(ev?.summary == "Done")
        #expect(AgentEventEnvelope.parseSSELine(": keepalive") == nil)
    }

    @Test("Decodes ConfigEnvelope and round-trips AgentConfigModel")
    func decodesConfigEnvelope() throws {
        let json = """
        {
          "config_path": "/tmp/agent.toml",
          "recommended_models": ["vllm/chamfer-assistant-30b-k64-v1"],
          "config": {
            "model": "vllm/chamfer-assistant-30b-k64-v1",
            "bind": "127.0.0.1:7878",
            "demo_mode": false,
            "offline": false,
            "auto_start_mlx": true,
            "speculative_mode": "suffix",
            "require_approval_for_local_write": true,
            "denied_tools": ["gmail_archive"],
            "gmail_oauth_client_id": "demo.apps.googleusercontent.com",
            "mcp_servers": []
          }
        }
        """
        let env = try JSONDecoder().decode(ConfigEnvelope.self, from: Data(json.utf8))
        #expect(env.config.requireApprovalForLocalWrite == true)
        #expect(env.config.deniedTools == ["gmail_archive"])
        #expect(env.config.gmailOauthClientId == "demo.apps.googleusercontent.com")
        #expect(env.config.coderModel == "vllm/chamfer-qwen3-coder-30b-k64-v1")
    }

    @Test("Decodes unified CoderRunRecord and ExperienceSwitchResponse")
    func decodesCoderRunAndExperienceSwitch() throws {
        let swJson = """
        {
          "status": "switched",
          "active_experience": "coder",
          "target_model": "vllm/chamfer-qwen3-coder-30b-k64-v1",
          "mlx_swap_triggered": true
        }
        """
        let sw = try JSONDecoder().decode(ExperienceSwitchResponse.self, from: Data(swJson.utf8))
        #expect(sw.activeExperience == "coder")
        #expect(sw.mlxSwapTriggered == true)

        let runJson = """
        {
          "id": "code-abc123",
          "repo_path": "/tmp/demo",
          "prompt": "Fix add",
          "model": "vllm/chamfer-qwen3-coder-30b-k64-v1",
          "execution_mode": "direct",
          "status": "verified",
          "response_text": "Fixed add.",
          "unified_diff": "+    return a + b",
          "files_changed": ["src/calc.py"],
          "verified_ok": true,
          "tests_passed": 1,
          "tests_failed": 0,
          "verify_output": "",
          "input_tokens": 410,
          "output_tokens": 55,
          "total_tokens": 465,
          "cost_usd": 0.0,
          "combine_tier": null,
          "subagents": [],
          "created_at": "2026-12-24T10:00:00Z"
        }
        """
        let run = try JSONDecoder().decode(CoderRunRecord.self, from: Data(runJson.utf8))
        #expect(run.verifiedOk == true)
        #expect(run.filesChanged == ["src/calc.py"])
        #expect(run.totalTokens == 465)
    }

    @Test("Decodes multi-turn GoalRecord messages, RuntimeStatus, and honest ConnectorStatus")
    func decodesMultiTurnGoalRuntimeAndConnectorState() throws {
        let rt = RuntimeStatus(
            state: "missing_runtime",
            targetModel: "vllm/chamfer-assistant-30b-k64-v1",
            message: "vllm-mlx missing",
            vllmMlxInstalled: false,
            modelCachedLocally: false,
            installCommand: "uv tool install vllm-mlx"
        )
        #expect(rt.state == "missing_runtime")
        #expect(rt.installCommand == "uv tool install vllm-mlx")

        let goalJson = """
        {
          "id": "goal-thread-1",
          "prompt": "Summarize Elena's email",
          "status": "completed",
          "final_response": "Done",
          "messages": [
            {"id": "m1", "role": "user", "content": "Summarize Elena's email", "timestamp_utc": "2026-12-24T10:00:00Z"},
            {"id": "m2", "role": "assistant", "content": "Freeze moved to Jan 6.", "tool_summaries": ["Live Gmail (1 message) [gmail_search]"], "citations": [{"source":"gmail:live_search","label":"Live Gmail","snippet":"Jan 6"}], "input_tokens": 640, "output_tokens": 42, "duration_ms": 1500, "tokens_per_sec": 28.0, "timestamp_utc": "2026-12-24T10:00:02Z"},
            {"id": "m3", "role": "user", "content": "Now draft a short reply", "timestamp_utc": "2026-12-24T10:01:00Z"}
          ],
          "steps": [],
          "citations": [],
          "created_at": "2026-12-24T10:00:00Z",
          "updated_at": "2026-12-24T10:01:00Z"
        }
        """
        let goal = try JSONDecoder().decode(GoalRecord.self, from: Data(goalJson.utf8))
        #expect(goal.messages.count == 3)
        #expect(goal.messages[1].toolSummaries == ["Live Gmail (1 message) [gmail_search]"])
        #expect(goal.messages[1].tokensPerSec == 28.0)
        #expect(goal.messages[1].outputTokens == 42)
        #expect(goal.effectiveMessages.count == 3)

        let connJson = """
        {
          "id": "gmail",
          "display_name": "Gmail",
          "kind": "builtin_gmail",
          "configured": false,
          "demo_mode": false,
          "connection_state": "not_connected",
          "tool_count": 7,
          "keychain_service": "chamfer.gmail.token",
          "allowed_hosts": ["gmail.googleapis.com"]
        }
        """
        let conn = try JSONDecoder().decode(ConnectorStatus.self, from: Data(connJson.utf8))
        #expect(conn.connectionState == "not_connected")
        #expect(conn.demoMode == false)

        let err = AgentClientError.httpError(400, #"{"error":"Paste your Google Desktop OAuth Client ID."}"#)
        #expect(err.errorDescription == "Paste your Google Desktop OAuth Client ID.")

        let ev = AgentEventEnvelope.parseSSELine(#"data: {"type":"connector_updated","connector_id":"gmail","connected":true,"summary":"Connected"}"#)
        #expect(ev?.type == "connector_updated")
        #expect(ev?.connectorId == "gmail")
        #expect(ev?.connected == true)
    }
}
