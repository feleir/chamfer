use crate::ledger::DreamScorecard;
use crate::types::{AgentStage, TokenBreakdown, TokenUsage, VerificationSummary};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelPickerItem {
    pub spec: String,
    pub detail: String,
}

/// Real-time NDJSON event stream broadcast over `.chamfer/run/<session>.sock` to all open windows.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SessionEvent {
    SessionStarted {
        session_id: String,
        topology: String,
        repo_root: String,
    },
    AgentSpawned {
        agent_id: String,
        role: String,
        model: String,
        worktree_path: String,
        branch: String,
        token_budget: u32,
    },
    AgentStageChanged {
        agent_id: String,
        stage: AgentStage,
    },
    PreFlightMetered {
        agent_id: String,
        turn_index: u32,
        breakdown: TokenBreakdown,
    },
    StreamThinking {
        agent_id: String,
        delta: String,
    },
    StreamContent {
        agent_id: String,
        delta: String,
    },
    WireExchangeRecorded {
        agent_id: String,
        turn_id: String,
        request_preview: String,
        response_preview: String,
        usage: TokenUsage,
    },
    PatchUpdated {
        agent_id: String,
        files_changed: Vec<String>,
        unified_diff: String,
    },
    VerificationUpdated {
        agent_id: String,
        summary: VerificationSummary,
    },
    AgentFinished {
        agent_id: String,
        succeeded: bool,
        cumulative_usage: TokenUsage,
        message: String,
    },
    SwarmCombined {
        integration_worktree: String,
        integration_branch: String,
        tier_used: String,
        conflicts_remaining: usize,
        verification: VerificationSummary,
    },
    DreamEntryCreated {
        journal_id: String,
        pass_name: String,
        summary: String,
        token_delta_est: i32,
    },
    StatusMessage {
        message: String,
    },
    WorkspaceConfigUpdated {
        model: String,
        auto_apply: bool,
    },
    ModelsCatalogLoaded {
        items: Vec<ModelPickerItem>,
        active_model: String,
    },
    WorkspaceFilesLoaded {
        files: Vec<String>,
    },
    PatchApplyStateChanged {
        agent_id: String,
        applied: bool,
        files: Vec<String>,
    },
    DreamScorecardLoaded {
        scorecard: Box<DreamScorecard>,
    },
}

/// Bidirectional user control commands sent from any TUI pane or pop-out OS window to the Coordinator.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ControlCommand {
    SubscribeSnapshot,
    PauseAgent {
        agent_id: String,
    },
    ResumeAgent {
        agent_id: String,
    },
    ApproveAgent {
        agent_id: String,
    },
    RejectAndSteer {
        agent_id: String,
        note: String,
    },
    SetBudget {
        agent_id: String,
        max_tokens: u32,
    },
    SubmitTask {
        prompt: String,
        #[serde(default)]
        target_agent_id: Option<String>,
    },
    CreateTaskWindow {
        #[serde(default)]
        label: Option<String>,
    },
    ApplyAgentWorktree {
        agent_id: String,
        #[serde(default)]
        selected_hunk_indices: Option<Vec<usize>>,
    },
    UndoLastApply {
        #[serde(default)]
        agent_id: Option<String>,
    },
    CancelAgent {
        agent_id: String,
    },
    RequestModelsList,
    RefreshDreamScorecard,
    DeactivateDreamRule {
        rule_id: String,
    },
    PromoteDreamRuleToRepo {
        rule_id: String,
    },
    AbortSession,
}

pub fn encode_ndjson<T: Serialize>(value: &T) -> Result<String> {
    let mut line = serde_json::to_string(value).context("failed serializing IPC NDJSON")?;
    line.push('\n');
    Ok(line)
}

pub fn decode_ndjson<'a, T: Deserialize<'a>>(line: &'a str) -> Result<T> {
    serde_json::from_str(line.trim()).context("failed deserializing IPC NDJSON")
}
