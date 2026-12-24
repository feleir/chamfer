use anyhow::{Context, Result, bail};
use chamfer_context::RepoIndex;
use chamfer_core::{LedgerStore, LlmProvider};
use chamfer_dream::{DreamConfig, run_dream_cycle};
use chamfer_llm::{PricingRegistry, ProviderRouter, RoutingPolicy};
use chamfer_sandbox::NativeOsSandbox;
use chamfer_swarm::{
    AgentRunRequest, ConversationTurnSummary, CoordinatorBus, RuntimeDeps,
    SubagentExecutionSummary, build_conversation_turn_summary, format_interactive_plan_preview,
    plan_autonomous_subagents, run_autonomous_agent_or_subagents,
};
use chamfer_vcs::WorktreeManager;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, RwLock};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoOverview {
    pub repo_path: String,
    pub repo_name: String,
    pub is_git_repo: bool,
    pub branch: String,
    pub dirty_files: Vec<String>,
    pub indexed_files: usize,
    pub total_symbols: usize,
    pub top_files: Vec<String>,
    pub repomap_preview: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoderRunRecord {
    pub id: String,
    pub repo_path: String,
    pub prompt: String,
    pub model: String,
    pub execution_mode: String,
    pub status: String,
    pub response_text: Option<String>,
    pub unified_diff: String,
    pub files_changed: Vec<String>,
    pub verified_ok: Option<bool>,
    pub tests_passed: u32,
    pub tests_failed: u32,
    pub verify_output: String,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub tokens_per_sec: f64,
    pub cost_usd: f64,
    pub combine_tier: Option<String>,
    pub subagents: Vec<SubagentExecutionSummary>,
    pub created_at: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CoderRunInput {
    pub repo_path: Option<String>,
    pub prompt: String,
    #[serde(default = "default_true")]
    pub auto_apply: bool,
    #[serde(default = "default_true")]
    pub verify: bool,
    #[serde(default)]
    pub force_subagents: bool,
    #[serde(default)]
    pub explicit_files: Vec<String>,
    #[serde(default)]
    pub verify_command: Option<String>,
}

fn default_true() -> bool {
    true
}

/// Embedded Coding Workspace service exposing the full `chamfer-swarm` + `chamfer-context`
/// + `chamfer-sandbox` + `chamfer-vcs` + `chamfer-dream` Rust engine to the unified macOS app.
#[derive(Clone, Default)]
pub struct CoderEngine {
    active_repo: Arc<RwLock<Option<RepoOverview>>>,
    runs: Arc<RwLock<Vec<CoderRunRecord>>>,
    conversations: Arc<RwLock<HashMap<String, Vec<ConversationTurnSummary>>>>,
    llm_override: Arc<RwLock<Option<Arc<dyn LlmProvider>>>>,
}

impl CoderEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_llm_override(self, llm: Arc<dyn LlmProvider>) -> Self {
        *self.llm_override.write().expect("llm_override poisoned") = Some(llm);
        self
    }

    pub fn has_llm_override(&self) -> bool {
        self.llm_override
            .read()
            .expect("llm_override poisoned")
            .is_some()
    }

    pub fn active_repo(&self) -> Option<RepoOverview> {
        self.active_repo
            .read()
            .expect("active_repo poisoned")
            .clone()
    }

    pub fn list_runs(&self) -> Vec<CoderRunRecord> {
        self.runs.read().expect("runs poisoned").clone()
    }

    pub fn clear_conversation(&self, repo_path: &str) {
        self.conversations
            .write()
            .expect("conversations poisoned")
            .remove(repo_path);
    }

    /// Indexes a project folder with Tree-sitter + Personalized PageRank RepoMap (0 LLM tokens).
    pub fn open_repo(&self, raw_path: &Path) -> Result<RepoOverview> {
        let canon = raw_path
            .canonicalize()
            .with_context(|| format!("directory not found: {}", raw_path.display()))?;
        if !canon.is_dir() {
            bail!("not a directory: {}", canon.display());
        }
        let overview = inspect_repo_overview(&canon)?;
        *self.active_repo.write().expect("active_repo poisoned") = Some(overview.clone());
        Ok(overview)
    }

    /// Previews autonomous subagent wave decomposition (`/plan`) without modifying any files.
    pub async fn plan_task(
        &self,
        repo_path: &Path,
        goal: &str,
        model_spec: &str,
        offline: bool,
    ) -> Result<serde_json::Value> {
        let canon = repo_path
            .canonicalize()
            .with_context(|| format!("directory not found: {}", repo_path.display()))?;
        let pricing = PricingRegistry::load_builtin()?;
        let llm = self.resolve_llm(model_spec, offline, &pricing)?;
        let session_id = format!("mac-plan-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let deps = build_runtime_deps(&canon, &session_id, pricing)?;

        let plan =
            plan_autonomous_subagents(&deps, &canon, &session_id, model_spec, llm, goal, &[], true)
                .await?;

        match plan {
            Some(p) => {
                let preview = format_interactive_plan_preview(goal, &p);
                Ok(serde_json::json!({
                    "mode": "subagents",
                    "preview": preview,
                    "shared_contract": p.shared_contract,
                    "subagents": p.subagents,
                }))
            }
            None => Ok(serde_json::json!({
                "mode": "direct",
                "preview": format!("Direct single-agent surgical execution recommended for: {goal}"),
                "shared_contract": null,
                "subagents": [],
            })),
        }
    }

    /// Runs a full coding task (or Q&A / folder inquiry / multi-turn plan confirmation)
    /// through `chamfer-swarm`'s kernel-sandboxed worktree + AST slicing + verification pipeline.
    pub async fn run_task(
        &self,
        input: CoderRunInput,
        model_spec: &str,
        offline: bool,
    ) -> Result<CoderRunRecord> {
        let target_repo = match input.repo_path.as_deref() {
            Some(p) if !p.trim().is_empty() => PathBuf::from(p),
            _ => match self.active_repo() {
                Some(ov) => PathBuf::from(ov.repo_path),
                None => bail!("Open a project folder first before running a coding task."),
            },
        };
        let canon = target_repo
            .canonicalize()
            .with_context(|| format!("directory not found: {}", target_repo.display()))?;
        let repo_key = canon.display().to_string();

        let pricing = PricingRegistry::load_builtin()?;
        let llm = self.resolve_llm(model_spec, offline, &pricing)?;
        let session_id = format!("mac-code-{}", &Uuid::new_v4().simple().to_string()[..8]);
        let deps = build_runtime_deps(&canon, &session_id, pricing)?;

        let history = self
            .conversations
            .read()
            .expect("conversations poisoned")
            .get(&repo_key)
            .cloned()
            .unwrap_or_default();

        let req = AgentRunRequest {
            session_id,
            agent_id: "coder-1".into(),
            role: "Surgical Coder".into(),
            model_spec: model_spec.to_string(),
            task_prompt: input.prompt.clone(),
            explicit_files: input.explicit_files.clone(),
            verify_enabled: input.verify,
            verify_command_override: input.verify_command.clone(),
            auto_apply_to_main: input.auto_apply,
            reuse_existing_worktree: false,
            interactive_chat_enabled: true,
            conversation_history: history,
            routing_policy: RoutingPolicy::LocalOnly,
            ..Default::default()
        };

        let run_start = std::time::Instant::now();
        let outcome =
            run_autonomous_agent_or_subagents(&deps, llm, req, None, input.force_subagents).await?;
        let duration_ms = run_start.elapsed().as_millis().max(1) as u64;

        let files_changed = outcome.receipt.files_changed.clone();
        let distilled_fail = outcome.receipt.verification.distilled_failure.clone();
        let turn = build_conversation_turn_summary(
            &input.prompt,
            !files_changed.is_empty(),
            &outcome.receipt.status,
            &files_changed,
            outcome.response_text.as_deref(),
            distilled_fail.as_deref(),
        );
        {
            let mut conv_map = self.conversations.write().expect("conversations poisoned");
            let entry = conv_map.entry(repo_key.clone()).or_default();
            entry.push(turn);
            if entry.len() > 8 {
                let drop_n = entry.len() - 8;
                entry.drain(0..drop_n);
            }
        }

        let ver = &outcome.receipt.verification;
        let verified_ok = if ver.command_executed.is_some() {
            Some(ver.syntax_ok && ver.tests_failed == 0 && outcome.receipt.exit_code == 0)
        } else if !files_changed.is_empty() {
            Some(ver.syntax_ok)
        } else {
            None
        };
        let tests_passed = ver.tests_passed;
        let tests_failed = ver.tests_failed;
        let verify_output = ver.distilled_failure.clone().unwrap_or_default();

        let status = match verified_ok {
            Some(true) => "verified".to_string(),
            Some(false) => "verification_failed".to_string(),
            None if !files_changed.is_empty() => "applied".to_string(),
            None => "answered".to_string(),
        };

        let usage = &outcome.receipt.tokens;
        let out_tok = usage.total_output_tokens();
        let decode_ms = if usage.eval_duration_ms > 0 {
            usage.eval_duration_ms
        } else {
            duration_ms
        };
        let tps = if decode_ms > 0 && out_tok > 0 {
            ((out_tok as f64 / (decode_ms as f64 / 1000.0)) * 10.0).round() / 10.0
        } else {
            0.0
        };
        let record = CoderRunRecord {
            id: format!("code-{}", &Uuid::new_v4().simple().to_string()[..10]),
            repo_path: repo_key,
            prompt: input.prompt,
            model: model_spec.to_string(),
            execution_mode: outcome.execution_mode,
            status,
            response_text: outcome.response_text,
            unified_diff: outcome.receipt.diff_unified,
            files_changed,
            verified_ok,
            tests_passed,
            tests_failed,
            verify_output,
            input_tokens: usage.input_tokens,
            output_tokens: out_tok,
            total_tokens: usage.total_tokens(),
            duration_ms,
            tokens_per_sec: tps,
            cost_usd: outcome.receipt.cost_usd,
            combine_tier: outcome.combine_tier,
            subagents: outcome.subagents,
            created_at: Utc::now().to_rfc3339(),
        };

        // Refresh RepoOverview after edits so dirty_files/symbols stay current
        if let Ok(updated_ov) = inspect_repo_overview(&canon) {
            *self.active_repo.write().expect("active_repo poisoned") = Some(updated_ov);
        }

        let mut runs = self.runs.write().expect("runs poisoned");
        runs.insert(0, record.clone());
        runs.truncate(50);
        Ok(record)
    }

    /// Runs an offline Code Dreaming consolidation cycle (`chamfer-dream`) on the open repo.
    pub async fn run_code_dream(
        &self,
        repo_path: &Path,
        model_spec: &str,
        offline: bool,
    ) -> Result<serde_json::Value> {
        let canon = repo_path
            .canonicalize()
            .with_context(|| format!("directory not found: {}", repo_path.display()))?;
        let pricing = PricingRegistry::load_builtin()?;
        let llm = self.resolve_llm(model_spec, offline, &pricing)?;
        let worktrees = WorktreeManager::discover(&canon, None)?;
        let ledger = Arc::new(LedgerStore::open_in_repo(&canon)?);
        let sandbox: Arc<dyn chamfer_core::SandboxBackend> = Arc::new(NativeOsSandbox::new());
        let cfg = DreamConfig {
            dreamer_model: model_spec.to_string(),
            enable_rem_sandbox_replay: false,
            ..Default::default()
        };
        let report = run_dream_cycle(&worktrees, ledger, sandbox, &pricing, llm, &cfg).await?;
        Ok(serde_json::to_value(report)?)
    }

    fn resolve_llm(
        &self,
        model_spec: &str,
        offline: bool,
        pricing: &PricingRegistry,
    ) -> Result<Arc<dyn LlmProvider>> {
        if let Some(ref mock) = *self.llm_override.read().expect("llm_override poisoned") {
            return Ok(Arc::clone(mock));
        }
        let router = ProviderRouter::new(pricing.clone(), None).with_offline(offline);
        router
            .resolve(model_spec)
            .with_context(|| format!("failed to resolve coding LLM provider for `{model_spec}`"))
    }
}

fn build_runtime_deps(
    repo_root: &Path,
    session_id: &str,
    pricing: PricingRegistry,
) -> Result<RuntimeDeps> {
    let worktrees = WorktreeManager::discover(repo_root, None)?;
    let ledger = Arc::new(LedgerStore::open_in_repo(repo_root)?);
    let sandbox = Arc::new(NativeOsSandbox::new());
    let bus = CoordinatorBus::new(session_id, None);
    Ok(RuntimeDeps {
        worktrees,
        ledger,
        sandbox,
        pricing,
        bus,
    })
}

fn inspect_repo_overview(repo_root: &Path) -> Result<RepoOverview> {
    let index = RepoIndex::build(repo_root)?;
    let indexed_files = index.files.len();
    let total_symbols: usize = index.files.values().map(|f| f.definitions.len()).sum();
    let (ranked, repomap) = index.rank_and_render_repomap(
        "architecture overview main entrypoints core modules",
        &[],
        &[],
        600,
    );
    let top_files: Vec<String> = ranked.into_iter().take(12).collect();

    let is_git_repo = repo_root.join(".git").exists()
        || Command::new("git")
            .args(["rev-parse", "--is-inside-work-tree"])
            .current_dir(repo_root)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

    let branch = if is_git_repo {
        Command::new("git")
            .args(["rev-parse", "--abbrev-ref", "HEAD"])
            .current_dir(repo_root)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "detached".into())
    } else {
        "no-git".into()
    };

    let dirty_files = if is_git_repo {
        Command::new("git")
            .args(["status", "--short"])
            .current_dir(repo_root)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .take(25)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let repo_name = repo_root
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| repo_root.display().to_string());

    Ok(RepoOverview {
        repo_path: repo_root.display().to_string(),
        repo_name,
        is_git_repo,
        branch,
        dirty_files,
        indexed_files,
        total_symbols,
        top_files,
        repomap_preview: repomap,
    })
}
