pub mod lora;

pub use lora::{
    LoraPassOutcome, LoraTrainingPair, MIN_AUTO_LORA_CONTRASTIVE_PAIRS, MIN_AUTO_LORA_EPISODES,
    export_verifiable_training_dataset, find_mlx_python_binary, fuse_text_only_mlx_checkpoint,
    is_idle_ac_safe_for_background_lora, quantize_mixed_mlx_checkpoint,
    run_mlx_lora_post_training_pass,
};

use anyhow::Result;
use chamfer_context::count_tokens;
use chamfer_core::{
    ChatMessage, DEFAULT_MAX_DREAM_RULE_TOKENS, DreamJournalEntry, DreamRule, EditFormatKind,
    EpisodeRecord, GenerateRequest, LearnedModelProfile, LedgerStore, LlmProvider, RepoMapPrior,
    SandboxBackend, ThinkingMode,
};
use chamfer_llm::PricingRegistry;
use chamfer_swarm::{AgentRunRequest, CoordinatorBus, RuntimeDeps, run_single_agent_pipeline};
use chamfer_vcs::WorktreeManager;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamConfig {
    pub dreamer_model: String,
    pub max_rule_tokens_per_scope: u32,
    pub enable_rem_sandbox_replay: bool,
    pub max_rem_replays_per_cycle: usize,
    #[serde(default = "default_true_bool")]
    pub enable_pass4_lora_consolidation: bool,
}

fn default_true_bool() -> bool {
    true
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            dreamer_model: "ollama/qwen3.5:4b".into(),
            max_rule_tokens_per_scope: DEFAULT_MAX_DREAM_RULE_TOKENS,
            enable_rem_sandbox_replay: true,
            max_rem_replays_per_cycle: 2,
            enable_pass4_lora_consolidation: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DreamCycleReport {
    pub episodes_processed: usize,
    pub rules_upserted: usize,
    pub rules_evicted_for_budget: usize,
    pub repomap_priors_updated: usize,
    pub rem_replays_attempted: usize,
    pub model_profiles_upgraded: usize,
    pub lora_adapter_promoted: Option<String>,
    pub estimated_future_token_delta: i32,
    pub journal_ids: Vec<String>,
}

/// Runs a complete offline Sleep / Dream self-improvement cycle:
/// Pass 1 (NREM): Path-scoped rule distillation from human post-edit diffs & retry traces (strict <= 200-tok cap).
/// Pass 2 (Context Diet): RepoMap co-edit edge weight & dead-file suppression calibration (0 LLM tokens).
/// Pass 3 (REM Replay): Counterfactual OS-sandboxed Git worktree replay tuning per-model EditFormat & temperature.
pub async fn run_dream_cycle(
    worktrees: &WorktreeManager,
    ledger: Arc<LedgerStore>,
    sandbox: Arc<dyn SandboxBackend>,
    pricing: &PricingRegistry,
    dreamer_llm: Arc<dyn LlmProvider>,
    cfg: &DreamConfig,
) -> Result<DreamCycleReport> {
    let episodes = ledger.list_unconsolidated_episodes(50)?;
    if episodes.is_empty() {
        return Ok(DreamCycleReport::default());
    }

    let mut report = DreamCycleReport {
        episodes_processed: episodes.len(),
        ..Default::default()
    };

    // Pass 1: NREM Scoped Rule Consolidation
    run_nrem_rule_consolidation_pass(&ledger, dreamer_llm.as_ref(), &episodes, cfg, &mut report)
        .await?;

    // Pass 2: Context Diet & RepoMap Prior Calibration (0 LLM tokens!)
    run_context_diet_calibration_pass(&ledger, &episodes, &mut report)?;

    // Pass 3: REM Counterfactual Sandboxed Worktree Replay
    if cfg.enable_rem_sandbox_replay {
        run_rem_sandbox_replay_pass(
            worktrees,
            ledger.clone(),
            sandbox,
            pricing,
            dreamer_llm,
            &episodes,
            cfg,
            &mut report,
        )
        .await?;
    }

    let ids: Vec<String> = episodes.iter().map(|e| e.id.clone()).collect();
    ledger.mark_episodes_consolidated(&ids)?;

    // Pass 4: Idle AC-Gated Apple Silicon MLX Chunked-GatedDelta QLoRA + ORPO Weight Consolidation
    // Fires automatically once >= 60 verified green episodes (or >= 30 contrastive pairs / rule saturation) accumulate!
    if cfg.enable_pass4_lora_consolidation
        && cfg.dreamer_model.starts_with("vllm/")
        && let Ok(lora_out) = lora::run_mlx_lora_post_training_pass(
            worktrees.repo_root(),
            &ledger,
            &cfg.dreamer_model,
            8,
            16,
            160,
            false,
            None,
            None,
            None,
        )
        .await
        && lora_out.promoted
    {
        report.lora_adapter_promoted = lora_out.adapter_id;
    }

    Ok(report)
}

async fn run_nrem_rule_consolidation_pass(
    ledger: &LedgerStore,
    llm: &dyn LlmProvider,
    episodes: &[EpisodeRecord],
    cfg: &DreamConfig,
    report: &mut DreamCycleReport,
) -> Result<()> {
    let signal_episodes: Vec<&EpisodeRecord> = episodes
        .iter()
        .filter(|e| e.user_correction_diff.is_some() || e.retry_count > 0 || e.syntax_errors > 0)
        .collect();

    if signal_episodes.is_empty() {
        return Ok(());
    }

    let before_rules = ledger.list_active_dream_rules()?;
    let before_json = serde_json::to_string(&before_rules)?;

    let mut digest = String::new();
    for ep in signal_episodes.iter().take(6) {
        let scope_files = if ep.modified_files.is_empty() {
            &ep.prompt_files
        } else {
            &ep.modified_files
        };
        let scope_hint = derive_scope_glob(scope_files);
        digest.push_str(&format!(
            "EPISODE [{}] scope_hint={} retries={} syntax_errs={} ut_passed={}\nTASK: {}\n",
            ep.id.chars().take(8).collect::<String>(),
            scope_hint,
            ep.retry_count,
            ep.syntax_errors,
            ep.ut_passed,
            ep.task_summary.chars().take(140).collect::<String>()
        ));
        if let Some(ref human_diff) = ep.user_correction_diff {
            digest.push_str("HUMAN_CORRECTION_DIFF:\n");
            digest.push_str(&human_diff.chars().take(600).collect::<String>());
            digest.push('\n');
        } else if ep.retry_count > 0 && ep.ut_passed && !ep.agent_diff.is_empty() {
            digest.push_str(
                "WINNING_AFTER_RETRY_DIFF (pattern that resolved Turn-0 test failure):\n",
            );
            digest.push_str(&ep.agent_diff.chars().take(650).collect::<String>());
            digest.push('\n');
        }
    }

    let sys = "You are Chamfer's NREM Memory Consolidator. Extract at most 3 ultra-concise, reusable coding rules from past human corrections and retry episodes.\n\
Emit ONLY lines in exact format:\n\
RULE | <glob_scope> | <imperative rule in <= 22 words>\n\
No markdown fences, no commentary.";

    let req = GenerateRequest {
        model: cfg.dreamer_model.clone(),
        messages: vec![ChatMessage::system(sys), ChatMessage::user(digest)],
        temperature: 0.1,
        num_ctx: 4096,
        max_output_tokens: Some(256),
        thinking: ThinkingMode::Off,
        response_format: None,
        tools: None,
    };

    let resp = llm.generate(req).await?;
    let parsed_rules = parse_nrem_rule_lines(&resp.content);
    if parsed_rules.is_empty() {
        return Ok(());
    }

    let mut touched_scopes = Vec::new();
    let ep_ids: Vec<String> = signal_episodes.iter().map(|e| e.id.clone()).collect();
    let existing = ledger.list_active_dream_rules()?;

    for (scope, rule_text) in parsed_rules {
        let tok_count = count_tokens(&rule_text).max(1);
        if tok_count > cfg.max_rule_tokens_per_scope {
            continue;
        }
        if let Some(mut dup) = existing
            .iter()
            .find(|r| {
                r.scope_glob == scope && jaccard_word_similarity(&r.rule_text, &rule_text) >= 0.65
            })
            .cloned()
        {
            dup.utility_score = (dup.utility_score + 0.25).min(2.5);
            dup.updated_at = Utc::now().to_rfc3339();
            ledger.upsert_dream_rule(&dup)?;
        } else {
            let rule = DreamRule {
                id: format!("dr-{}", &Uuid::new_v4().to_string()[..8]),
                scope_glob: scope.clone(),
                rule_text,
                token_count: tok_count,
                utility_score: 1.0,
                match_count: 0,
                source_episode_ids: ep_ids.clone(),
                active: true,
                updated_at: Utc::now().to_rfc3339(),
            };
            ledger.upsert_dream_rule(&rule)?;
            report.rules_upserted += 1;
        }
        if !touched_scopes.contains(&scope) {
            touched_scopes.push(scope);
        }
    }

    for scope in &touched_scopes {
        let evicted = ledger.enforce_scope_rule_budget(scope, cfg.max_rule_tokens_per_scope)?;
        report.rules_evicted_for_budget += evicted;
    }

    let after_rules = ledger.list_active_dream_rules()?;
    let after_json = serde_json::to_string(&after_rules)?;
    let jid = format!("dj-{}", &Uuid::new_v4().to_string()[..8]);
    let est_delta = -((report.rules_upserted as i32) * 450);
    report.estimated_future_token_delta += est_delta;

    ledger.append_dream_journal(&DreamJournalEntry {
        id: jid.clone(),
        pass_name: "nrem_rules".into(),
        summary: format!(
            "Upserted {} scoped micro-rules ({} evicted under {}-tok cap)",
            report.rules_upserted, report.rules_evicted_for_budget, cfg.max_rule_tokens_per_scope
        ),
        token_delta_est: est_delta,
        before_snapshot_json: before_json,
        after_snapshot_json: after_json,
        episode_ids: ep_ids,
        reverted: false,
        created_at: Utc::now().to_rfc3339(),
    })?;
    report.journal_ids.push(jid);
    Ok(())
}

fn run_context_diet_calibration_pass(
    ledger: &LedgerStore,
    episodes: &[EpisodeRecord],
    report: &mut DreamCycleReport,
) -> Result<()> {
    let existing = ledger.list_repomap_priors()?;
    let before_json = serde_json::to_string(&existing)?;
    let mut map: HashMap<(String, String), RepoMapPrior> = existing
        .into_iter()
        .map(|p| ((p.file_a.clone(), p.file_b.clone()), p))
        .collect();

    let mut dead_context_suppressions = 0i32;

    for ep in episodes {
        for pf in &ep.prompt_files {
            let key = (pf.clone(), pf.clone());
            let entry = map.entry(key).or_insert(RepoMapPrior {
                file_a: pf.clone(),
                file_b: pf.clone(),
                weight_boost: 0.0,
                hit_count: 0,
                miss_count: 0,
            });
            if ep.modified_files.contains(pf) {
                entry.hit_count += 1;
            } else {
                entry.miss_count += 1;
                dead_context_suppressions += 1;
            }
        }

        if ep.ut_passed && ep.modified_files.len() >= 2 {
            for i in 0..ep.modified_files.len() {
                for j in (i + 1)..ep.modified_files.len() {
                    let mut a = ep.modified_files[i].clone();
                    let mut b = ep.modified_files[j].clone();
                    if a > b {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let entry = map.entry((a.clone(), b.clone())).or_insert(RepoMapPrior {
                        file_a: a,
                        file_b: b,
                        weight_boost: 0.0,
                        hit_count: 0,
                        miss_count: 0,
                    });
                    entry.hit_count += 1;
                    entry.weight_boost = (entry.weight_boost + 0.35).min(3.0);
                }
            }
        }
    }

    let updated_list: Vec<RepoMapPrior> = map.into_values().collect();
    for p in &updated_list {
        ledger.upsert_repomap_prior(p)?;
        report.repomap_priors_updated += 1;
    }

    let after_json = serde_json::to_string(&updated_list)?;
    let jid = format!("dj-{}", &Uuid::new_v4().to_string()[..8]);
    let est_delta = -(dead_context_suppressions * 120);
    report.estimated_future_token_delta += est_delta;

    ledger.append_dream_journal(&DreamJournalEntry {
        id: jid.clone(),
        pass_name: "context_diet".into(),
        summary: format!(
            "Calibrated {} RepoMap co-edit & dead-context priors",
            report.repomap_priors_updated
        ),
        token_delta_est: est_delta,
        before_snapshot_json: before_json,
        after_snapshot_json: after_json,
        episode_ids: episodes.iter().map(|e| e.id.clone()).collect(),
        reverted: false,
        created_at: Utc::now().to_rfc3339(),
    })?;
    report.journal_ids.push(jid);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_rem_sandbox_replay_pass(
    worktrees: &WorktreeManager,
    ledger: Arc<LedgerStore>,
    sandbox: Arc<dyn SandboxBackend>,
    pricing: &PricingRegistry,
    llm: Arc<dyn LlmProvider>,
    episodes: &[EpisodeRecord],
    cfg: &DreamConfig,
    report: &mut DreamCycleReport,
) -> Result<()> {
    let candidates: Vec<&EpisodeRecord> = episodes
        .iter()
        .filter(|e| (e.retry_count > 0 || !e.ut_passed) && !e.base_commit.is_empty())
        .take(cfg.max_rem_replays_per_cycle)
        .collect();

    for ep in candidates {
        report.rem_replays_attempted += 1;
        let alt_format = match ep.edit_format {
            EditFormatKind::SearchReplace => EditFormatKind::AnchoredUdiff,
            EditFormatKind::AnchoredUdiff | EditFormatKind::WholeFile => {
                EditFormatKind::SearchReplace
            }
        };

        let dream_session = format!("dream-rem-{}", &Uuid::new_v4().to_string()[..6]);
        let deps = RuntimeDeps {
            worktrees: worktrees.clone(),
            ledger: ledger.clone(),
            sandbox: sandbox.clone(),
            pricing: pricing.clone(),
            bus: CoordinatorBus::new(&dream_session, None),
        };

        let replay_req = AgentRunRequest {
            session_id: dream_session,
            agent_id: "rem-replay".into(),
            role: "REM Counterfactual Replay".into(),
            model_spec: ep.model.clone(),
            task_prompt: ep.task_summary.clone(),
            spec: None,
            explicit_files: ep.modified_files.clone(),
            base_ref: Some(ep.base_commit.clone()),
            verify_enabled: true,
            verify_command_override: None,
            lock_tests: true,
            protect_inline_cfg_test: true,
            max_retries: 0, // Must succeed first-pass to win promotion!
            max_input_token_budget: 8192,
            edit_format_override: Some(alt_format),
            thinking_override: Some(ThinkingMode::Off),
            auto_apply_to_main: false,
            auto_dream_threshold: None,
            ..Default::default()
        };

        if let Ok(replay_res) = run_single_agent_pipeline(&deps, llm.clone(), replay_req).await {
            let replay_tok = replay_res.receipt.tokens.total_tokens();
            let improved = replay_res.receipt.status == "passed"
                && (!ep.ut_passed || replay_tok < ep.total_tokens);

            if improved {
                let prev = ledger.get_learned_model_profile(&ep.model)?;
                let before_json = serde_json::to_string(&prev)?;
                let base_prof = pricing.profile_for(&ep.model);
                let upgraded = LearnedModelProfile {
                    model: ep.model.clone(),
                    preferred_edit_format: alt_format,
                    temperature: (base_prof.temperature * 0.5).max(0.02),
                    num_ctx: base_prof.default_num_ctx,
                    thinking_default: false,
                    evidence_episode_id: ep.id.clone(),
                    updated_at: Utc::now().to_rfc3339(),
                };
                ledger.upsert_learned_model_profile(&upgraded)?;
                report.model_profiles_upgraded += 1;

                let delta = (replay_tok as i32) - (ep.total_tokens as i32);
                report.estimated_future_token_delta += delta.min(-50);
                let jid = format!("dj-{}", &Uuid::new_v4().to_string()[..8]);
                ledger.append_dream_journal(&DreamJournalEntry {
                    id: jid.clone(),
                    pass_name: "rem_replay".into(),
                    summary: format!(
                        "Promoted edit_format={} for {} after REM sandbox replay ({} -> {} tok)",
                        alt_format, ep.model, ep.total_tokens, replay_tok
                    ),
                    token_delta_est: delta,
                    before_snapshot_json: before_json,
                    after_snapshot_json: serde_json::to_string(&upgraded)?,
                    episode_ids: vec![ep.id.clone()],
                    reverted: false,
                    created_at: Utc::now().to_rfc3339(),
                })?;
                report.journal_ids.push(jid);
            }
            // Always clean up ephemeral REM sandbox worktree & branch
            let _ = worktrees.remove_worktree(&replay_res.worktree, true);
        }
    }
    Ok(())
}

pub fn parse_nrem_rule_lines(raw: &str) -> Vec<(String, String)> {
    let mut rules = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('-').trim();
        let parts: Vec<&str> = trimmed.split('|').map(str::trim).collect();
        if parts.len() >= 3 && parts[0].eq_ignore_ascii_case("RULE") {
            let scope = if parts[1].is_empty() {
                "**/*".to_string()
            } else {
                parts[1].trim_matches('`').to_string()
            };
            let text = parts[2..].join(" | ").trim().to_string();
            if !text.is_empty() {
                rules.push((scope, text));
            }
        }
    }
    rules
}

fn derive_scope_glob(modified_files: &[String]) -> String {
    if let Some(first) = modified_files.first() {
        let p = Path::new(first);
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("*");
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            return format!("{}/**/*.{ext}", parent.to_string_lossy().replace('\\', "/"));
        }
        return format!("**/*.{ext}");
    }
    "**/*".into()
}

fn jaccard_word_similarity(a: &str, b: &str) -> f64 {
    let set_a: HashSet<String> = a
        .split_whitespace()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    let set_b: HashSet<String> = b
        .split_whitespace()
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if set_a.is_empty() || set_b.is_empty() {
        return 0.0;
    }
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    inter / union
}

#[cfg(test)]
mod tests {
    use super::*;
    use chamfer_llm::MockLlmProvider;
    use chamfer_sandbox::NativeOsSandbox;
    use std::process::Command;
    use tempfile::tempdir;

    #[tokio::test]
    async fn dream_cycle_distills_human_corrections_calibrates_priors_and_caps_budget() {
        let dir = tempdir().unwrap();
        for args in [
            vec!["init", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@local"],
        ] {
            Command::new("git")
                .args(&args)
                .current_dir(dir.path())
                .output()
                .unwrap();
        }
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/api.rs"), "pub fn run() {}\n").unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let mgr = WorktreeManager::discover(dir.path(), None).unwrap();
        let ledger = Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap());

        ledger
            .record_episode(&EpisodeRecord {
                id: "ep-101".into(),
                session_id: "s-1".into(),
                task_summary: "Add handler error return".into(),
                base_commit: mgr.head_commit_sha().unwrap(),
                model: "ollama/qwen3.5:9b".into(),
                edit_format: EditFormatKind::SearchReplace,
                prompt_files: vec!["src/api.rs".into(), "src/unused_bloat.rs".into()],
                modified_files: vec!["src/api.rs".into()],
                retry_count: 1,
                syntax_errors: 0,
                ut_passed: true,
                total_tokens: 1600,
                agent_diff: "+ unwrap()".into(),
                user_correction_diff: Some("- .unwrap()\n+ .context(\"api err\")?".into()),
                consolidated: false,
                created_at: Utc::now().to_rfc3339(),
            })
            .unwrap();

        let dreamer_mock = Arc::new(MockLlmProvider::with_outputs(vec![
            "RULE | src/**/*.rs | Propagate fallible results with `?` and `.context(...)` instead of `.unwrap()`.\n".into(),
        ]));

        let report = run_dream_cycle(
            &mgr,
            ledger.clone(),
            Arc::new(NativeOsSandbox::new()),
            &PricingRegistry::default(),
            dreamer_mock,
            &DreamConfig {
                enable_rem_sandbox_replay: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(report.episodes_processed, 1);
        assert_eq!(report.rules_upserted, 1);
        assert!(report.repomap_priors_updated >= 2);
        assert!(report.estimated_future_token_delta < 0);

        let rules = ledger.list_active_dream_rules().unwrap();
        assert_eq!(rules.len(), 1);
        assert!(rules[0].rule_text.contains("context"));

        // Verify dead-weight file recorded a miss while edited file recorded a hit
        let priors = ledger.list_repomap_priors().unwrap();
        let unused_prior = priors
            .iter()
            .find(|p| p.file_a == "src/unused_bloat.rs")
            .unwrap();
        assert_eq!(unused_prior.miss_count, 1);
    }
}
