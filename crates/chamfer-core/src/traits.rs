use crate::types::{GenerateRequest, GenerateResponse, StreamChunk};
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub provider: String,
    pub size_bytes: Option<u64>,
    pub context_length: Option<u32>,
    pub supports_thinking: bool,
    pub runner: Option<String>,
}

pub type StreamCallback = Box<dyn FnMut(StreamChunk) + Send>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn provider_name(&self) -> &'static str;

    async fn list_models(&self) -> Result<Vec<ModelInfo>>;

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        on_chunk: StreamCallback,
    ) -> Result<GenerateResponse>;

    async fn generate(&self, req: GenerateRequest) -> Result<GenerateResponse> {
        self.stream_generate(req, Box::new(|_| {})).await
    }
}

/// Policy enforced at the OS kernel or container boundary during subagent compiler/test execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub worktree_root: PathBuf,
    pub extra_writable_dirs: Vec<PathBuf>,
    pub readonly_locked_paths: Vec<PathBuf>,
    pub allow_network: bool,
    pub timeout: Duration,
    pub env_overrides: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxedCommand {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub backend_used: String,
}

#[async_trait]
pub trait SandboxBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;

    async fn execute(
        &self,
        cmd: &SandboxedCommand,
        policy: &SandboxPolicy,
    ) -> Result<SandboxOutput>;
}

/// Minimal issue/MR context pulled from GitHub, GitLab, or custom TOML Forges (zero HTML bloat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactForgeIssue {
    pub id: String,
    pub title: String,
    pub body: String,
    pub labels: Vec<String>,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InlineReviewTask {
    pub thread_id: String,
    pub file_path: String,
    pub line: Option<u32>,
    pub reviewer: String,
    pub comment: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangeRequestPayload {
    pub source_branch: String,
    pub target_branch: String,
    pub title: String,
    pub summary_body: String,
    pub token_receipt_markdown: String,
    pub draft: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangeRequestReceipt {
    pub id: String,
    pub url: String,
    pub provider: String,
}

#[async_trait]
pub trait VcsForge: Send + Sync {
    fn provider_name(&self) -> &'static str;

    async fn fetch_issue_spec(&self, issue_id: &str) -> Result<CompactForgeIssue>;

    async fn fetch_review_threads(&self, change_id: &str) -> Result<Vec<InlineReviewTask>>;

    async fn fetch_ci_failures(&self, change_id: &str) -> Result<Vec<String>>;

    async fn upsert_change_request(
        &self,
        req: &ChangeRequestPayload,
    ) -> Result<ChangeRequestReceipt>;
}
