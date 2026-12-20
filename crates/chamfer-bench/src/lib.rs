pub mod crust;
pub mod polyglot;
pub mod quality;

pub use crust::{CrustBenchConfig, CrustBenchmarkScorecard, CrustRepoScore, run_crust_benchmark};
pub use polyglot::{
    LanguageAggregate, PolyglotBenchConfig, PolyglotBenchmarkScorecard, PolyglotTaskScore,
    run_polyglot_benchmark,
};
pub use quality::{CodeQualityMetrics, evaluate_code_quality};

use anyhow::Result;
use chamfer_context::{RepoIndex, build_surgical_context, count_tokens};
use chamfer_core::{EditFormatKind, EpisodeRecord, LedgerStore, LlmProvider};
use chamfer_dream::{DreamConfig, run_dream_cycle};
use chamfer_llm::PricingRegistry;
use chamfer_sandbox::NativeOsSandbox;
use chamfer_vcs::WorktreeManager;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tempfile::tempdir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuerySlicingMetric {
    pub query: String,
    pub top_localized_file: String,
    pub naive_full_files_tokens: u32,
    pub chamfer_surgical_tokens: u32,
    pub token_savings_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMapBenchmarkReport {
    pub indexed_files: usize,
    pub total_indexed_symbols: usize,
    pub entire_repo_tokens: u32,
    pub avg_naive_full_files_tokens: f64,
    pub avg_chamfer_surgical_tokens: f64,
    pub avg_token_savings_pct: f64,
    pub samples: Vec<QuerySlicingMetric>,
}

/// Benchmarks Chamfer's Tree-sitter PageRank RepoMap + AST Span Slicer against naive full-file reading
/// on any real Git repository (including Chamfer's own multi-crate workspace).
pub fn run_repomap_slicing_benchmark(
    repo_root: &Path,
    queries: &[String],
) -> Result<RepoMapBenchmarkReport> {
    let index = RepoIndex::build(repo_root)?;
    let mut entire_repo_tokens = 0u32;
    let mut total_indexed_symbols = 0usize;

    for (rel, info) in &index.files {
        total_indexed_symbols += info.definitions.len();
        if let Ok(src) = std::fs::read_to_string(repo_root.join(rel)) {
            entire_repo_tokens += count_tokens(&src);
        }
    }

    let default_queries = vec![
        "enforce 200 token dream rule budget in select_scoped_rules_within_budget".to_string(),
        "fix indentation matching in apply_search_replace_buffer".to_string(),
        "build macOS Seatbelt kernel sandbox profile in build_macos_seatbelt_profile".to_string(),
        "resolve AST three-way merge conflicts in ast_three_way_merge".to_string(),
    ];
    let active_queries = if queries.is_empty() {
        &default_queries
    } else {
        queries
    };

    let mut samples = Vec::new();
    for q in active_queries {
        let (ranked, repomap) = index.rank_and_render_repomap(q, &[], &[], 450);
        let top = ranked.first().cloned().unwrap_or_default();
        let target = if top.is_empty() {
            Vec::new()
        } else {
            vec![top.clone()]
        };
        let bundle = build_surgical_context(repo_root, &index, q, &target, &ranked, repomap, 2400)?;
        samples.push(QuerySlicingMetric {
            query: q.clone(),
            top_localized_file: top,
            naive_full_files_tokens: bundle.raw_full_files_tokens,
            chamfer_surgical_tokens: bundle.sliced_bundle_tokens,
            token_savings_pct: bundle.token_savings_pct(),
        });
    }

    let denom = samples.len().max(1) as f64;
    let avg_naive = samples
        .iter()
        .map(|s| s.naive_full_files_tokens as f64)
        .sum::<f64>()
        / denom;
    let avg_surgical = samples
        .iter()
        .map(|s| s.chamfer_surgical_tokens as f64)
        .sum::<f64>()
        / denom;
    let avg_savings = if avg_naive > 0.0 && avg_surgical < avg_naive {
        ((avg_naive - avg_surgical) / avg_naive) * 100.0
    } else {
        0.0
    };

    Ok(RepoMapBenchmarkReport {
        indexed_files: index.files.len(),
        total_indexed_symbols,
        entire_repo_tokens,
        avg_naive_full_files_tokens: avg_naive,
        avg_chamfer_surgical_tokens: avg_surgical,
        avg_token_savings_pct: avg_savings,
        samples,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongitudinalDreamBenchReport {
    pub rules_learned: usize,
    pub scoped_rule_tokens_injected: u32,
    pub dead_file_rank_before_dream: usize,
    pub dead_file_rank_after_dream: usize,
    pub coedited_partner_rank_after_dream: usize,
}

/// Evaluates longitudinal self-improvement: verifies that after Wake episodes + Dream consolidation,
/// dead-weight files drop in PageRank priority while co-edited files bubble up and scoped rules stay <= 200 tokens.
pub async fn run_longitudinal_dream_benchmark(
    dreamer_llm: Arc<dyn LlmProvider>,
    dreamer_model_name: &str,
) -> Result<LongitudinalDreamBenchReport> {
    let dir = tempdir()?;
    for args in [
        vec!["init", "-b", "main"],
        vec!["config", "user.name", "Bench"],
        vec!["config", "user.email", "bench@local"],
    ] {
        Command::new("git")
            .args(&args)
            .current_dir(dir.path())
            .output()?;
    }
    std::fs::create_dir_all(dir.path().join("src"))?;
    std::fs::write(
        dir.path().join("src/handler.rs"),
        "use crate::schema::Payload;\nuse crate::noise::NoiseType;\npub fn handle(p: Payload) -> i32 { p.val }\n",
    )?;
    std::fs::write(
        dir.path().join("src/schema.rs"),
        "pub struct Payload { pub val: i32 }\n",
    )?;
    std::fs::write(
        dir.path().join("src/noise.rs"),
        "pub struct NoiseType { pub a: i32, pub b: i32, pub c: i32 }\n",
    )?;
    Command::new("git")
        .args(["add", "-A"])
        .current_dir(dir.path())
        .output()?;
    Command::new("git")
        .args(["commit", "-m", "bench-init"])
        .current_dir(dir.path())
        .output()?;

    let mgr = WorktreeManager::discover(dir.path(), None)?;
    let ledger = Arc::new(LedgerStore::open_in_repo(dir.path())?);
    let index = RepoIndex::build(dir.path())?;

    let (ranked_before, _) = index.rank_and_render_repomap("update Payload handler", &[], &[], 400);
    let dead_before = ranked_before
        .iter()
        .position(|f| f == "src/noise.rs")
        .unwrap_or(0);

    // Record 4 historical episodes where `noise.rs` was dead weight in prompt_files while `handler.rs` + `schema.rs` were co-edited
    let base_sha = mgr.head_commit_sha()?;
    for i in 0..4 {
        ledger.record_episode(&EpisodeRecord {
            id: format!("bench-ep-{i}"),
            session_id: "bench".into(),
            task_summary: "Update Payload validation in handler".into(),
            base_commit: base_sha.clone(),
            model: dreamer_model_name.into(),
            edit_format: EditFormatKind::SearchReplace,
            prompt_files: vec![
                "src/handler.rs".into(),
                "src/noise.rs".into(),
                "src/schema.rs".into(),
            ],
            modified_files: vec!["src/handler.rs".into(), "src/schema.rs".into()],
            retry_count: 1,
            syntax_errors: 0,
            ut_passed: true,
            total_tokens: 1100,
            agent_diff: "+ p.val".into(),
            user_correction_diff: Some(
                "- p.val.unwrap()\n+ p.val.ok_or(ApiError::InvalidPayload)?".into(),
            ),
            consolidated: false,
            created_at: Utc::now().to_rfc3339(),
        })?;
    }

    let report = run_dream_cycle(
        &mgr,
        ledger.clone(),
        Arc::new(NativeOsSandbox::new()),
        &PricingRegistry::default(),
        dreamer_llm,
        &DreamConfig {
            dreamer_model: dreamer_model_name.into(),
            max_rule_tokens_per_scope: 200,
            enable_rem_sandbox_replay: false,
            max_rem_replays_per_cycle: 0,
            enable_pass4_lora_consolidation: false,
        },
    )
    .await?;

    let priors = ledger.list_repomap_priors()?;
    let (ranked_after, _) =
        index.rank_and_render_repomap("update Payload handler", &[], &priors, 400);
    let dead_after = ranked_after
        .iter()
        .position(|f| f == "src/noise.rs")
        .unwrap_or(ranked_after.len());
    let partner_after = ranked_after
        .iter()
        .position(|f| f == "src/schema.rs")
        .unwrap_or(ranked_after.len());

    let (_, rule_tok) =
        ledger.select_scoped_rules_within_budget(&["src/handler.rs".into()], 200)?;

    Ok(LongitudinalDreamBenchReport {
        rules_learned: report.rules_upserted,
        scoped_rule_tokens_injected: rule_tok,
        dead_file_rank_before_dream: dead_before,
        dead_file_rank_after_dream: dead_after,
        coedited_partner_rank_after_dream: partner_after,
    })
}
