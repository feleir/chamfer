use crate::quality::{CodeQualityMetrics, evaluate_code_quality};
use anyhow::{Context, Result, bail};
use chamfer_core::LedgerStore;
use chamfer_llm::{PricingRegistry, ProviderRouter, RoutingPolicy, detect_configured_cloud_model};
use chamfer_sandbox::NativeOsSandbox;
use chamfer_swarm::{AgentRunRequest, CoordinatorBus, RuntimeDeps, run_single_agent_pipeline};
use chamfer_vcs::WorktreeManager;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;
use tempfile::tempdir;

#[derive(Debug, Clone)]
pub struct PolyglotBenchConfig {
    pub chamfer_repo_root: PathBuf,
    pub dataset_dir: PathBuf,
    pub model_spec: String,
    pub languages: Vec<String>,
    pub limit_per_language: usize,
    pub explicit_exercises: Vec<String>,
    pub max_retries: u32,
    pub routing_policy: RoutingPolicy,
    pub hybrid_model_spec: Option<String>,
    pub enable_smart_gate1_skip: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyglotTaskScore {
    pub language: String,
    pub exercise: String,
    pub pass_at_1: bool,
    pub pass_at_2: bool,
    pub retries_used: u32,
    pub tests_passed: u32,
    pub tests_failed: u32,
    pub input_tokens: u32,
    pub cached_input_tokens: u32,
    pub code_output_tokens: u32,
    pub reasoning_tokens: u32,
    pub total_tokens: u32,
    pub elapsed_ms: u64,
    pub quality: CodeQualityMetrics,
    pub failure_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LanguageAggregate {
    pub language: String,
    pub tasks: usize,
    pub pass_at_1: usize,
    pub pass_at_1_pct: f64,
    pub pass_at_2: usize,
    pub pass_at_2_pct: f64,
    pub lint_clean_solved: usize,
    pub avg_quality_on_solved: f64,
    pub total_tokens: u64,
    pub effective_tokens_per_solved: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyglotBenchmarkScorecard {
    pub benchmark_name: String,
    pub model: String,
    pub total_tasks: usize,
    pub pass_at_1_count: usize,
    pub pass_at_1_pct: f64,
    pub pass_at_2_count: usize,
    pub pass_at_2_pct: f64,
    pub lint_clean_solved_count: usize,
    pub lint_clean_solved_pct: f64,
    pub avg_quality_score_on_solved: f64,
    pub avg_cyclomatic_complexity: f64,
    pub total_input_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub total_code_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_tokens: u64,
    pub avg_tokens_per_task: f64,
    pub effective_tokens_per_solved_task: f64,
    pub total_elapsed_secs: f64,
    pub by_language: Vec<LanguageAggregate>,
    pub tasks: Vec<PolyglotTaskScore>,
}

impl PolyglotBenchmarkScorecard {
    pub fn to_markdown_report(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "### Aider Polyglot Benchmark Scorecard (`{}`)\n\n",
            self.model
        ));
        md.push_str("| Metric | Value |\n| :--- | :--- |\n");
        md.push_str(&format!(
            "| **Tasks Evaluated** | `{}` |\n",
            self.total_tasks
        ));
        md.push_str(&format!(
            "| **Pass@1 (First-Shot, 0 Retries)** | **`{:.1}%`** (`{}/{}`) |\n",
            self.pass_at_1_pct, self.pass_at_1_count, self.total_tasks
        ));
        md.push_str(&format!(
            "| **Pass@2 (<= 1 Sandboxed UT Repair)** | **`{:.1}%`** (`{}/{}`) |\n",
            self.pass_at_2_pct, self.pass_at_2_count, self.total_tasks
        ));
        md.push_str(&format!(
            "| **Lint-Clean Solved (`0` Clippy/Ruff Warnings)** | **`{:.1}%`** (`{}/{}` solved) |\n",
            self.lint_clean_solved_pct, self.lint_clean_solved_count, self.pass_at_2_count
        ));
        md.push_str(&format!(
            "| **Avg Code Quality Score (on Solved)** | **`{:.1} / 100`** (Avg Max CC: `{:.1}`) |\n",
            self.avg_quality_score_on_solved, self.avg_cyclomatic_complexity
        ));
        md.push_str(&format!(
            "| **Total Tokens (`In` / `Cached` / `Code Out`)** | `{}` (`{}` in, `{}` cached, `{}` out) |\n",
            self.total_tokens,
            self.total_input_tokens,
            self.total_cached_input_tokens,
            self.total_code_output_tokens
        ));
        md.push_str(&format!(
            "| **Avg Tokens / Task** | **`{:.0}` tokens** |\n",
            self.avg_tokens_per_task
        ));
        md.push_str(&format!(
            "| **Effective Tokens / Solved Task** | **`{:.0}` tokens** |\n\n",
            self.effective_tokens_per_solved_task
        ));

        md.push_str("#### Per-Task Breakdown\n\n");
        md.push_str("| Lang | Exercise | Pass@1 | Pass@2 | Retries | Tokens (In / Out) | Lint Warns | Max CC | Quality |\n");
        md.push_str("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n");
        for t in &self.tasks {
            md.push_str(&format!(
                "| `{}` | `{}` | {} | {} | `{}` | `{} / {}` | `{}` | `{}` | `{:.1}` |\n",
                t.language,
                t.exercise,
                if t.pass_at_1 { "PASS" } else { "-" },
                if t.pass_at_2 { "PASS" } else { "FAIL" },
                t.retries_used,
                t.input_tokens,
                t.code_output_tokens + t.reasoning_tokens,
                t.quality.linter_warnings,
                t.quality.max_cyclomatic_complexity,
                t.quality.quality_score
            ));
        }
        md
    }
}

/// Runs tasks from `Aider-AI/polyglot-benchmark` inside isolated OS-sandboxed Git worktrees
/// (strictly stripping `.meta` reference solutions and enforcing Read-Only kernel test locks!).
pub async fn run_polyglot_benchmark(
    cfg: &PolyglotBenchConfig,
) -> Result<PolyglotBenchmarkScorecard> {
    if !cfg.dataset_dir.exists() {
        bail!(
            "Polyglot dataset not found at {}. Clone https://github.com/Aider-AI/polyglot-benchmark.git into eval/datasets/polyglot-benchmark.",
            cfg.dataset_dir.display()
        );
    }

    let repo_canon = std::fs::canonicalize(&cfg.chamfer_repo_root)
        .unwrap_or_else(|_| cfg.chamfer_repo_root.clone());
    let pricing = PricingRegistry::load_with_repo_overrides(Some(&repo_canon))?;
    let router = ProviderRouter::new(pricing.clone(), None);
    let specs: Vec<String> = cfg
        .model_spec
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let primary_spec = specs
        .first()
        .cloned()
        .unwrap_or_else(|| cfg.model_spec.clone());
    let llm = router.resolve(&primary_spec)?;
    let mut cascade_chain = Vec::new();
    if specs.len() > 1 {
        for sp in &specs {
            cascade_chain.push(chamfer_swarm::CascadeTier {
                model_spec: sp.clone(),
                provider: router.resolve(sp)?,
            });
        }
    }
    let hybrid_cloud_tier = if cfg.routing_policy.allows_cloud_burst(false) {
        cfg.hybrid_model_spec
            .clone()
            .or_else(detect_configured_cloud_model)
            .and_then(|spec| {
                router
                    .resolve(&spec)
                    .ok()
                    .map(|provider| chamfer_swarm::CascadeTier {
                        model_spec: spec,
                        provider,
                    })
            })
    } else {
        None
    };
    let sandbox = Arc::new(NativeOsSandbox::new());

    let venv_pytest = repo_canon.join("eval/.venv/bin/pytest");
    let venv_ruff = repo_canon.join("eval/.venv/bin/ruff");
    let shared_cargo_target = repo_canon.join(".chamfer/cache/polyglot-cargo-target");
    std::fs::create_dir_all(&shared_cargo_target)?;

    let suite_start = Instant::now();
    let mut task_scores: Vec<PolyglotTaskScore> = Vec::new();
    let mut lang_aggs: Vec<LanguageAggregate> = Vec::new();

    for lang in &cfg.languages {
        let lang_norm = lang.trim().to_ascii_lowercase();
        let practice_dir = cfg
            .dataset_dir
            .join(&lang_norm)
            .join("exercises")
            .join("practice");
        if !practice_dir.is_dir() {
            bail!(
                "unsupported or missing polyglot track: {}",
                practice_dir.display()
            );
        }

        let mut exercise_dirs: Vec<PathBuf> = std::fs::read_dir(&practice_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        exercise_dirs.sort();

        if !cfg.explicit_exercises.is_empty() {
            exercise_dirs.retain(|p| {
                let name = p.file_name().unwrap_or_default().to_string_lossy();
                cfg.explicit_exercises.iter().any(|ex| ex == name.as_ref())
            });
        } else if cfg.limit_per_language > 0 {
            exercise_dirs.truncate(cfg.limit_per_language);
        }

        let mut lang_scores = Vec::new();
        let count_lang = exercise_dirs.len();
        for (idx, ex_dir) in exercise_dirs.into_iter().enumerate() {
            let ex_name = ex_dir
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            eprintln!(
                "[polyglot] ({}/{}) running {}::{} on {} ...",
                idx + 1,
                count_lang,
                lang_norm,
                ex_name,
                cfg.model_spec
            );
            let score = match evaluate_single_polyglot_exercise(
                &lang_norm,
                &ex_dir,
                &primary_spec,
                &cascade_chain,
                cfg.routing_policy,
                hybrid_cloud_tier.clone(),
                cfg.enable_smart_gate1_skip,
                cfg.max_retries,
                llm.clone(),
                sandbox.clone(),
                &pricing,
                &venv_pytest,
                &venv_ruff,
                &shared_cargo_target,
            )
            .await
            {
                Ok(s) => s,
                Err(err) => {
                    eprintln!("[polyglot]   -> {lang_norm}::{ex_name} error: {err:#}");
                    PolyglotTaskScore {
                        language: lang_norm.clone(),
                        exercise: ex_name,
                        pass_at_1: false,
                        pass_at_2: false,
                        retries_used: cfg.max_retries,
                        tests_passed: 0,
                        tests_failed: 1,
                        input_tokens: 0,
                        cached_input_tokens: 0,
                        code_output_tokens: 0,
                        reasoning_tokens: 0,
                        total_tokens: 0,
                        elapsed_ms: 0,
                        quality: CodeQualityMetrics::default(),
                        failure_reason: Some(format!("{err:#}")),
                    }
                }
            };
            eprintln!(
                "[polyglot]   -> {}::{} pass@1={} pass@2={} retries={} tok={} quality={:.1}",
                lang_norm,
                score.exercise,
                score.pass_at_1,
                score.pass_at_2,
                score.retries_used,
                score.total_tokens,
                score.quality.quality_score
            );
            lang_scores.push(score.clone());
            task_scores.push(score);
        }

        lang_aggs.push(summarize_language(&lang_norm, &lang_scores));
    }

    let total_tasks = task_scores.len();
    let p1 = task_scores.iter().filter(|t| t.pass_at_1).count();
    let p2 = task_scores.iter().filter(|t| t.pass_at_2).count();
    let lint_clean = task_scores
        .iter()
        .filter(|t| t.pass_at_2 && t.quality.linter_warnings == 0)
        .count();

    let solved: Vec<&PolyglotTaskScore> = task_scores.iter().filter(|t| t.pass_at_2).collect();
    let avg_qual = if solved.is_empty() {
        0.0
    } else {
        solved.iter().map(|t| t.quality.quality_score).sum::<f64>() / (solved.len() as f64)
    };
    let avg_cc = if task_scores.is_empty() {
        0.0
    } else {
        task_scores
            .iter()
            .map(|t| t.quality.max_cyclomatic_complexity as f64)
            .sum::<f64>()
            / (task_scores.len() as f64)
    };

    let tot_in: u64 = task_scores.iter().map(|t| t.input_tokens as u64).sum();
    let tot_cached: u64 = task_scores
        .iter()
        .map(|t| t.cached_input_tokens as u64)
        .sum();
    let tot_code: u64 = task_scores
        .iter()
        .map(|t| t.code_output_tokens as u64)
        .sum();
    let tot_reason: u64 = task_scores.iter().map(|t| t.reasoning_tokens as u64).sum();
    let tot_tok: u64 = task_scores.iter().map(|t| t.total_tokens as u64).sum();

    let denom_tasks = total_tasks.max(1) as f64;
    let eff_tok = if p2 == 0 {
        tot_tok as f64
    } else {
        (tot_tok as f64) / (p2 as f64)
    };

    Ok(PolyglotBenchmarkScorecard {
        benchmark_name: "Aider-AI/polyglot-benchmark".into(),
        model: cfg.model_spec.clone(),
        total_tasks,
        pass_at_1_count: p1,
        pass_at_1_pct: (p1 as f64 / denom_tasks) * 100.0,
        pass_at_2_count: p2,
        pass_at_2_pct: (p2 as f64 / denom_tasks) * 100.0,
        lint_clean_solved_count: lint_clean,
        lint_clean_solved_pct: if p2 == 0 {
            0.0
        } else {
            (lint_clean as f64 / p2 as f64) * 100.0
        },
        avg_quality_score_on_solved: avg_qual,
        avg_cyclomatic_complexity: avg_cc,
        total_input_tokens: tot_in,
        total_cached_input_tokens: tot_cached,
        total_code_output_tokens: tot_code,
        total_reasoning_tokens: tot_reason,
        total_tokens: tot_tok,
        avg_tokens_per_task: (tot_tok as f64) / denom_tasks,
        effective_tokens_per_solved_task: eff_tok,
        total_elapsed_secs: suite_start.elapsed().as_secs_f64(),
        by_language: lang_aggs,
        tasks: task_scores,
    })
}

#[allow(clippy::too_many_arguments)]
async fn evaluate_single_polyglot_exercise(
    language: &str,
    ex_dir: &Path,
    model_spec: &str,
    cascade_chain: &[chamfer_swarm::CascadeTier],
    routing_policy: RoutingPolicy,
    hybrid_cloud_tier: Option<chamfer_swarm::CascadeTier>,
    enable_smart_gate1_skip: bool,
    max_retries: u32,
    llm: Arc<dyn chamfer_core::LlmProvider>,
    sandbox: Arc<NativeOsSandbox>,
    pricing: &PricingRegistry,
    venv_pytest: &Path,
    venv_ruff: &Path,
    shared_cargo_target: &Path,
) -> Result<PolyglotTaskScore> {
    let exercise = ex_dir
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let started = Instant::now();

    // Read official instructions BEFORE copying without `.docs` / `.meta`
    let docs_dir = ex_dir.join(".docs");
    let mut instructions = std::fs::read_to_string(docs_dir.join("instructions.md"))
        .with_context(|| format!("missing instructions.md in {}", ex_dir.display()))?;
    let append_path = docs_dir.join("instructions.append.md");
    if append_path.exists()
        && let Ok(extra) = std::fs::read_to_string(&append_path)
    {
        instructions.push_str("\n\n");
        instructions.push_str(&extra);
    }

    // Create isolated temporary Git repository for this exercise (strictly excluding `.meta` exemplar answers!)
    let tmp = tempdir()?;
    let mut impl_files = Vec::new();
    copy_exercise_without_meta(ex_dir, tmp.path(), tmp.path(), language, &mut impl_files)?;

    for args in [
        vec!["init", "-b", "main"],
        vec!["config", "user.name", "PolyglotBench"],
        vec!["config", "user.email", "bench@chamfer.local"],
        vec!["add", "-A"],
        vec!["commit", "-m", "polyglot-starter"],
    ] {
        Command::new("git")
            .args(&args)
            .current_dir(tmp.path())
            .output()?;
    }

    let verify_cmd = match language {
        // CRITICAL: Include `-- --include-ignored` so ALL Exercism Rust tests run, not just test #1!
        "rust" => "cargo test --quiet -- --include-ignored".to_string(),
        "python" => {
            let py_runner = if venv_pytest.exists() {
                venv_pytest.to_string_lossy().into_owned()
            } else {
                "pytest".to_string()
            };
            format!("PYTHONPATH=. '{py_runner}' --tb=short -q -p no:cacheprovider")
        }
        other => bail!("unsupported polyglot language: {other}"),
    };
    let _ = shared_cargo_target;

    let deps = RuntimeDeps {
        worktrees: WorktreeManager::discover(tmp.path(), None)?,
        ledger: Arc::new(LedgerStore::open_in_repo(tmp.path())?),
        sandbox,
        pricing: pricing.clone(),
        bus: CoordinatorBus::new(format!("poly-{exercise}"), None),
    };

    let res = run_single_agent_pipeline(
        &deps,
        llm,
        AgentRunRequest {
            session_id: format!("poly-{exercise}"),
            agent_id: "poly-coder".into(),
            role: "Polyglot Benchmark Coder".into(),
            model_spec: model_spec.to_string(),
            cascade_chain: cascade_chain.to_vec(),
            routing_policy,
            hybrid_cloud_tier,
            enable_smart_gate1_skip,
            task_prompt: format!(
                "Solve this {language} programming exercise by editing ONLY the implementation file(s): {}.\n\
Do NOT modify test files.\n\nEXERCISE SPECIFICATION:\n{}",
                impl_files.join(", "),
                instructions.trim()
            ),
            spec: None,
            explicit_files: impl_files.clone(),
            base_ref: None,
            verify_enabled: true,
            verify_command_override: Some(verify_cmd),
            lock_tests: true,
            protect_inline_cfg_test: true,
            max_retries,
            max_input_token_budget: 12_000,
            edit_format_override: None,
            thinking_override: None,
            auto_apply_to_main: true,
            reuse_existing_worktree: false,
            interactive_chat_enabled: false,
            conversation_history: Vec::new(),
            auto_dream_threshold: None,
            boost_samples: 1,
        },
    )
    .await?;

    let r = &res.receipt;
    let passed = r.status == "passed";
    let pass_at_1 = passed && r.retries_used == 0;
    let pass_at_2 = passed;

    let quality = evaluate_code_quality(
        &res.worktree.path,
        language,
        &impl_files,
        passed,
        Some(venv_ruff),
        Some(shared_cargo_target),
    );

    Ok(PolyglotTaskScore {
        language: language.to_string(),
        exercise,
        pass_at_1,
        pass_at_2,
        retries_used: r.retries_used,
        tests_passed: r.verification.tests_passed,
        tests_failed: r.verification.tests_failed,
        input_tokens: r.tokens.input_tokens,
        cached_input_tokens: r.tokens.cached_input_tokens,
        code_output_tokens: r.tokens.code_output_tokens,
        reasoning_tokens: r.tokens.reasoning_tokens,
        total_tokens: r.tokens.total_tokens(),
        elapsed_ms: started.elapsed().as_millis() as u64,
        quality,
        failure_reason: r.verification.distilled_failure.clone(),
    })
}

fn copy_exercise_without_meta(
    src_dir: &Path,
    dst_root: &Path,
    dst_dir: &Path,
    language: &str,
    impl_files: &mut Vec<String>,
) -> Result<()> {
    std::fs::create_dir_all(dst_dir)?;
    for entry in std::fs::read_dir(src_dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        // Exclude `.meta` (contains solution!) and `.docs` (already passed in prompt) and `.git`
        if name_str == ".meta" || name_str == ".docs" || name_str == ".git" || name_str == "target"
        {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst_dir.join(&name);
        if src_path.is_dir() {
            copy_exercise_without_meta(&src_path, dst_root, &dst_path, language, impl_files)?;
        } else if src_path.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
            let rel = dst_path
                .strip_prefix(dst_root)
                .unwrap_or(&dst_path)
                .to_string_lossy()
                .replace('\\', "/");
            let is_impl = match language {
                "rust" => rel.starts_with("src/") && rel.ends_with(".rs"),
                "python" => {
                    rel.ends_with(".py")
                        && !rel.ends_with("_test.py")
                        && !rel.starts_with("test_")
                        && !rel.starts_with("tests/")
                }
                _ => false,
            };
            if is_impl {
                impl_files.push(rel);
            }
        }
    }
    Ok(())
}

fn summarize_language(language: &str, scores: &[PolyglotTaskScore]) -> LanguageAggregate {
    let tasks = scores.len();
    let p1 = scores.iter().filter(|s| s.pass_at_1).count();
    let p2 = scores.iter().filter(|s| s.pass_at_2).count();
    let clean = scores
        .iter()
        .filter(|s| s.pass_at_2 && s.quality.linter_warnings == 0)
        .count();
    let solved: Vec<&PolyglotTaskScore> = scores.iter().filter(|s| s.pass_at_2).collect();
    let avg_q = if solved.is_empty() {
        0.0
    } else {
        solved.iter().map(|s| s.quality.quality_score).sum::<f64>() / (solved.len() as f64)
    };
    let tot_tok: u64 = scores.iter().map(|s| s.total_tokens as u64).sum();
    let denom = tasks.max(1) as f64;

    LanguageAggregate {
        language: language.to_string(),
        tasks,
        pass_at_1: p1,
        pass_at_1_pct: (p1 as f64 / denom) * 100.0,
        pass_at_2: p2,
        pass_at_2_pct: (p2 as f64 / denom) * 100.0,
        lint_clean_solved: clean,
        avg_quality_on_solved: avg_q,
        total_tokens: tot_tok,
        effective_tokens_per_solved: if p2 == 0 {
            tot_tok as f64
        } else {
            tot_tok as f64 / p2 as f64
        },
    }
}
