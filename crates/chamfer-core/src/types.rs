use serde::{Deserialize, Serialize};
use std::fmt;

/// Plain-text edit block strategies (zero JSON tool-call escaping overhead).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EditFormatKind {
    #[default]
    SearchReplace,
    AnchoredUdiff,
    WholeFile,
}

impl fmt::Display for EditFormatKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SearchReplace => write!(f, "search_replace"),
            Self::AnchoredUdiff => write!(f, "anchored_udiff"),
            Self::WholeFile => write!(f, "whole_file"),
        }
    }
}

impl std::str::FromStr for EditFormatKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "search_replace" | "search-replace" | "diff" => Ok(Self::SearchReplace),
            "anchored_udiff" | "udiff" | "unified" => Ok(Self::AnchoredUdiff),
            "whole_file" | "whole" => Ok(Self::WholeFile),
            other => anyhow::bail!("unknown edit format: {other}"),
        }
    }
}

/// Explicit control over reasoning/thinking tokens (critical for vLLM-MLX, Ollama 0.40+, & Gemini).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingMode {
    #[default]
    Off,
    On,
    Budget(u32),
    Auto,
}

impl ThinkingMode {
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off | Self::Budget(0))
    }

    pub fn budget_tokens(self, fallback: u32) -> u32 {
        match self {
            Self::Off | Self::Budget(0) => 0,
            Self::Budget(n) => n,
            Self::On | Self::Auto => fallback,
        }
    }
}

/// Pre-flight input token breakdown across Chamfer's five surgical prompt blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TokenBreakdown {
    pub system_tokens: u32,
    pub dream_rule_tokens: u32,
    pub repomap_tokens: u32,
    pub dependency_sig_tokens: u32,
    pub editable_slice_tokens: u32,
    pub spec_ut_tokens: u32,
}

impl TokenBreakdown {
    pub fn total_estimated_input(&self) -> u32 {
        self.system_tokens
            .saturating_add(self.dream_rule_tokens)
            .saturating_add(self.repomap_tokens)
            .saturating_add(self.dependency_sig_tokens)
            .saturating_add(self.editable_slice_tokens)
            .saturating_add(self.spec_ut_tokens)
    }

    pub fn format_compact_bar(&self) -> String {
        format!(
            "[Sys:{} | Dream:{} | RepoMap:{} | Deps:{} | Slices:{} | Spec/UT:{}] => {} in tok",
            self.system_tokens,
            self.dream_rule_tokens,
            self.repomap_tokens,
            self.dependency_sig_tokens,
            self.editable_slice_tokens,
            self.spec_ut_tokens,
            self.total_estimated_input()
        )
    }

    pub fn accumulate(&mut self, other: &Self) {
        self.system_tokens = self.system_tokens.saturating_add(other.system_tokens);
        self.dream_rule_tokens = self
            .dream_rule_tokens
            .saturating_add(other.dream_rule_tokens);
        self.repomap_tokens = self.repomap_tokens.saturating_add(other.repomap_tokens);
        self.dependency_sig_tokens = self
            .dependency_sig_tokens
            .saturating_add(other.dependency_sig_tokens);
        self.editable_slice_tokens = self
            .editable_slice_tokens
            .saturating_add(other.editable_slice_tokens);
        self.spec_ut_tokens = self.spec_ut_tokens.saturating_add(other.spec_ut_tokens);
    }
}

/// Exact post-turn token, latency, and cost accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TokenUsage {
    pub input_tokens: u32,
    pub cached_input_tokens: u32,
    pub reasoning_tokens: u32,
    pub code_output_tokens: u32,
    pub prefill_duration_ms: u64,
    pub eval_duration_ms: u64,
    pub cost_usd: f64,
    pub cloud_equiv_usd: f64,
    pub accepted_diff_tokens: u32,
}

impl TokenUsage {
    pub fn total_output_tokens(&self) -> u32 {
        self.reasoning_tokens
            .saturating_add(self.code_output_tokens)
    }

    pub fn total_tokens(&self) -> u32 {
        self.input_tokens.saturating_add(self.total_output_tokens())
    }

    pub fn generation_tok_per_sec(&self) -> f64 {
        if self.eval_duration_ms == 0 {
            return 0.0;
        }
        (self.total_output_tokens() as f64) / ((self.eval_duration_ms as f64) / 1000.0)
    }

    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prefill_duration_ms == 0 {
            return 0.0;
        }
        (self.input_tokens as f64) / ((self.prefill_duration_ms as f64) / 1000.0)
    }

    /// Ratio of useful accepted diff tokens to total tokens burned (%).
    pub fn code_yield_pct(&self) -> f64 {
        let total = self.total_tokens();
        if total == 0 {
            return 0.0;
        }
        ((self.accepted_diff_tokens as f64) / (total as f64)) * 100.0
    }

    pub fn accumulate(&mut self, other: &Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
        self.code_output_tokens = self
            .code_output_tokens
            .saturating_add(other.code_output_tokens);
        self.prefill_duration_ms = self
            .prefill_duration_ms
            .saturating_add(other.prefill_duration_ms);
        self.eval_duration_ms = self.eval_duration_ms.saturating_add(other.eval_duration_ms);
        self.cost_usd += other.cost_usd;
        self.cloud_equiv_usd += other.cloud_equiv_usd;
        self.accepted_diff_tokens = self
            .accepted_diff_tokens
            .saturating_add(other.accepted_diff_tokens);
    }
}

/// Verbatim HTTP wire capture for zero-black-box auditing in TUI & Ledger.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RawWireExchange {
    pub provider: String,
    pub model: String,
    pub endpoint: String,
    pub request_payload: String,
    pub response_payload: String,
    pub timestamp_utc: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NativeToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    #[serde(default)]
    pub cacheable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::System,
            content: content.into(),
            cacheable: true,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::User,
            content: content.into(),
            cacheable: false,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            cacheable: false,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<serde_json::Value>,
    ) -> Self {
        Self {
            role: MessageRole::Assistant,
            content: content.into(),
            cacheable: false,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: MessageRole::Tool,
            content: content.into(),
            cacheable: false,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerateRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: f32,
    pub num_ctx: u32,
    pub max_output_tokens: Option<u32>,
    pub thinking: ThinkingMode,
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StreamChunk {
    ThinkingDelta(String),
    ContentDelta(String),
    Finished(Box<GenerateResponse>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub content: String,
    pub thinking: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<NativeToolCall>,
    pub usage: TokenUsage,
    pub wire: RawWireExchange,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentStage {
    Idle,
    Localizing,
    Slicing,
    AwaitingBudgetApproval,
    Generating,
    ApplyingPatch,
    CheckingSyntax,
    RunningSandboxedTests,
    Repairing { attempt: u32 },
    Paused,
    AwaitingUserReview,
    Succeeded,
    Failed { reason: String },
}

impl AgentStage {
    pub fn badge(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for AgentStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Idle => write!(f, "IDLE"),
            Self::Localizing => write!(f, "LOCALIZING"),
            Self::Slicing => write!(f, "SLICING"),
            Self::AwaitingBudgetApproval => write!(f, "BUDGET-GATE"),
            Self::Generating => write!(f, "GENERATING"),
            Self::ApplyingPatch => write!(f, "PATCHING"),
            Self::CheckingSyntax => write!(f, "AST-CHECK"),
            Self::RunningSandboxedTests => write!(f, "SANDBOX-UT"),
            Self::Repairing { attempt } => write!(f, "REPAIR#{attempt}"),
            Self::Paused => write!(f, "PAUSED"),
            Self::AwaitingUserReview => write!(f, "REVIEW"),
            Self::Succeeded => write!(f, "GREEN"),
            Self::Failed { .. } => write!(f, "FAILED"),
        }
    }
}

/// Deterministic exit codes for external agentic orchestrators and CI pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum HeadlessExitCode {
    Green = 0,
    GeneralError = 1,
    VerificationFailed = 2,
    BudgetExceeded = 3,
    MergeConflict = 4,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VerificationSummary {
    pub syntax_ok: bool,
    pub command_executed: Option<String>,
    pub tests_passed: u32,
    pub tests_failed: u32,
    pub distilled_failure: Option<String>,
    pub sandboxed: bool,
    pub sandbox_backend: String,
}

/// Deterministic JSON receipt emitted by `chamfer exec --output json`, `spec run`, and `swarm run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub session_id: String,
    pub status: String,
    pub exit_code: i32,
    pub worktree_path: String,
    pub branch: String,
    pub files_changed: Vec<String>,
    pub diff_unified: String,
    pub verification: VerificationSummary,
    pub preflight_breakdown: TokenBreakdown,
    pub tokens: TokenUsage,
    pub cost_usd: f64,
    pub cloud_equiv_usd: f64,
    pub provider: String,
    pub model: String,
    pub retries_used: u32,
}
