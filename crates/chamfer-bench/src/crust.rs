use crate::quality::{CodeQualityMetrics, evaluate_code_quality};
use anyhow::{Context, Result, bail};
use chamfer_core::LedgerStore;
use chamfer_llm::{PricingRegistry, ProviderRouter};
use chamfer_sandbox::NativeOsSandbox;
use chamfer_swarm::{
    CoordinatorBus, MigrationPlan, RuntimeDeps, StepTelemetry, auto_discover_migration_steps,
    run_checkpointed_migration,
};
use chamfer_vcs::WorktreeManager;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;
use tempfile::tempdir;

#[derive(Debug, Clone)]
pub struct CrustBenchConfig {
    pub chamfer_repo_root: PathBuf,
    pub dataset_dir: PathBuf,
    pub model_spec: String,
    pub projects: Vec<String>,
    pub limit: usize,
    pub max_retries_per_step: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrustRepoScore {
    pub project: String,
    pub modules_total: usize,
    pub modules_completed: usize,
    pub compile_pass: bool,
    pub test_pass: bool,
    pub zero_unsafe: bool,
    pub unsafe_blocks_found: usize,
    pub tests_passed: u32,
    pub tests_failed: u32,
    pub peak_single_step_input_tokens: u32,
    pub total_input_tokens: u32,
    pub total_output_tokens: u32,
    pub total_tokens: u32,
    pub elapsed_ms: u64,
    pub quality: CodeQualityMetrics,
    pub steps: Vec<StepTelemetry>,
    pub failure_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrustBenchmarkScorecard {
    pub benchmark_name: String,
    pub model: String,
    pub total_repos: usize,
    pub compile_pass_count: usize,
    pub compile_pass_pct: f64,
    pub test_pass_count: usize,
    pub test_pass_pct: f64,
    pub safe_rust_pass_count: usize,
    pub safe_rust_pass_pct: f64,
    pub avg_quality_score_on_solved: f64,
    pub max_peak_step_input_tokens: u32,
    pub total_tokens: u64,
    pub avg_tokens_per_repo: f64,
    pub total_elapsed_secs: f64,
    pub repos: Vec<CrustRepoScore>,
}

impl CrustBenchmarkScorecard {
    pub fn to_markdown_report(&self) -> String {
        let mut md = String::new();
        md.push_str(&format!(
            "### CRUST-Bench Multi-File C-to-Safe-Rust Migration Scorecard (`{}`)\n\n",
            self.model
        ));
        md.push_str("| Metric | Value |\n| :--- | :--- |\n");
        md.push_str(&format!(
            "| **C Repositories Evaluated** | `{}` |\n",
            self.total_repos
        ));
        md.push_str(&format!(
            "| **Compile Pass (`cargo check`)** | **`{:.1}%`** (`{}/{}`) |\n",
            self.compile_pass_pct, self.compile_pass_count, self.total_repos
        ));
        md.push_str(&format!(
            "| **Full Test Suite Pass (`cargo test`)** | **`{:.1}%`** (`{}/{}`) |\n",
            self.test_pass_pct, self.test_pass_count, self.total_repos
        ));
        md.push_str(&format!(
            "| **100% Safe Rust Verified (`0 unsafe` + Tests Pass)** | **`{:.1}%`** (`{}/{}`) |\n",
            self.safe_rust_pass_pct, self.safe_rust_pass_count, self.total_repos
        ));
        md.push_str(&format!(
            "| **Peak Single-Wave Input Context (`O(1)` Bounded)** | **`{}` tokens** |\n",
            self.max_peak_step_input_tokens
        ));
        md.push_str(&format!(
            "| **Total Cumulative Tokens (Avg / Repo)** | `{}` (**`{:.0}` tok/repo**) |\n",
            self.total_tokens, self.avg_tokens_per_repo
        ));
        md.push_str(&format!(
            "| **Avg Code Quality Score (on Solved)** | **`{:.1} / 100`** |\n\n",
            self.avg_quality_score_on_solved
        ));

        md.push_str("#### Per-Repository Breakdown\n\n");
        md.push_str("| Repository | Modules | Compile | Tests | `0 unsafe` | Peak Wave In | Total Tok | Clippy Warns | Quality |\n");
        md.push_str("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n");
        for r in &self.repos {
            md.push_str(&format!(
                "| `{}` | `{}/{}` | {} | {} | {} | `{}` | `{}` | `{}` | `{:.1}` |\n",
                r.project,
                r.modules_completed,
                r.modules_total,
                if r.compile_pass { "PASS" } else { "FAIL" },
                if r.test_pass { "PASS" } else { "FAIL" },
                if r.zero_unsafe { "YES" } else { "NO" },
                r.peak_single_step_input_tokens,
                r.total_tokens,
                r.quality.linter_warnings,
                r.quality.quality_score
            ));
        }
        md
    }
}

/// Evaluates Chamfer's Wave-Checkpointed Multi-File Migration Engine on `CRUST-Bench`
/// (translating multi-file C repositories into 100% Safe Rust with `0 unsafe` blocks and kernel-locked tests).
pub async fn run_crust_benchmark(cfg: &CrustBenchConfig) -> Result<CrustBenchmarkScorecard> {
    let cbench_root = cfg.dataset_dir.join("datasets").join("CBench");
    let rbench_root = cfg.dataset_dir.join("datasets").join("RBench");
    if !cbench_root.is_dir() || !rbench_root.is_dir() {
        bail!(
            "CRUST-Bench datasets not found under {}. Expected datasets/CBench and datasets/RBench.",
            cfg.dataset_dir.display()
        );
    }

    let repo_canon = std::fs::canonicalize(&cfg.chamfer_repo_root)
        .unwrap_or_else(|_| cfg.chamfer_repo_root.clone());
    let pricing = PricingRegistry::load_with_repo_overrides(Some(&repo_canon))?;
    let router = ProviderRouter::new(pricing.clone(), None);
    let sandbox = Arc::new(NativeOsSandbox::new());
    let shared_cargo_target = repo_canon.join(".chamfer/cache/crust-cargo-target");
    std::fs::create_dir_all(&shared_cargo_target)?;

    let selected: Vec<String> = if !cfg.projects.is_empty() {
        cfg.projects.clone()
    } else {
        let defaults = vec![
            "bitset".to_string(),
            "CircularBuffer".to_string(),
            "chtrie".to_string(),
            "libbeaufort".to_string(),
        ];
        defaults.into_iter().take(cfg.limit.max(1)).collect()
    };

    let suite_start = Instant::now();
    let mut repo_scores = Vec::new();
    let total_repos = selected.len();

    for (idx, proj) in selected.iter().enumerate() {
        eprintln!(
            "[crust-bench] ({}/{}) migrating C -> Safe Rust repository `{}` on {} ...",
            idx + 1,
            total_repos,
            proj,
            cfg.model_spec
        );
        let score = match evaluate_single_crust_repo(
            proj,
            &cbench_root.join(proj),
            &rbench_root.join(proj),
            &cfg.model_spec,
            cfg.max_retries_per_step,
            &router,
            &pricing,
            sandbox.clone(),
            &shared_cargo_target,
        )
        .await
        {
            Ok(s) => s,
            Err(err) => {
                eprintln!("[crust-bench]   -> `{proj}` error: {err:#}");
                CrustRepoScore {
                    project: proj.clone(),
                    modules_total: 1,
                    modules_completed: 0,
                    compile_pass: false,
                    test_pass: false,
                    zero_unsafe: true,
                    unsafe_blocks_found: 0,
                    tests_passed: 0,
                    tests_failed: 1,
                    peak_single_step_input_tokens: 0,
                    total_input_tokens: 0,
                    total_output_tokens: 0,
                    total_tokens: 0,
                    elapsed_ms: 0,
                    quality: CodeQualityMetrics::default(),
                    steps: Vec::new(),
                    failure_reason: Some(format!("{err:#}")),
                }
            }
        };
        eprintln!(
            "[crust-bench]   -> `{}` modules={}/{} compile={} tests={} zero_unsafe={} peak_in={} total_tok={} quality={:.1}",
            score.project,
            score.modules_completed,
            score.modules_total,
            score.compile_pass,
            score.test_pass,
            score.zero_unsafe,
            score.peak_single_step_input_tokens,
            score.total_tokens,
            score.quality.quality_score
        );
        repo_scores.push(score);
    }

    let compile_cnt = repo_scores.iter().filter(|r| r.compile_pass).count();
    let test_cnt = repo_scores.iter().filter(|r| r.test_pass).count();
    let safe_cnt = repo_scores
        .iter()
        .filter(|r| r.test_pass && r.zero_unsafe)
        .count();
    let solved: Vec<&CrustRepoScore> = repo_scores
        .iter()
        .filter(|r| r.test_pass && r.zero_unsafe)
        .collect();
    let avg_qual = if solved.is_empty() {
        0.0
    } else {
        solved.iter().map(|r| r.quality.quality_score).sum::<f64>() / (solved.len() as f64)
    };
    let max_peak = repo_scores
        .iter()
        .map(|r| r.peak_single_step_input_tokens)
        .max()
        .unwrap_or(0);
    let tot_tok: u64 = repo_scores.iter().map(|r| r.total_tokens as u64).sum();
    let denom = total_repos.max(1) as f64;

    Ok(CrustBenchmarkScorecard {
        benchmark_name: "CRUST-Bench (C-to-Safe-Rust Repository Migration)".into(),
        model: cfg.model_spec.clone(),
        total_repos,
        compile_pass_count: compile_cnt,
        compile_pass_pct: (compile_cnt as f64 / denom) * 100.0,
        test_pass_count: test_cnt,
        test_pass_pct: (test_cnt as f64 / denom) * 100.0,
        safe_rust_pass_count: safe_cnt,
        safe_rust_pass_pct: (safe_cnt as f64 / denom) * 100.0,
        avg_quality_score_on_solved: avg_qual,
        max_peak_step_input_tokens: max_peak,
        total_tokens: tot_tok,
        avg_tokens_per_repo: (tot_tok as f64) / denom,
        total_elapsed_secs: suite_start.elapsed().as_secs_f64(),
        repos: repo_scores,
    })
}

#[allow(clippy::too_many_arguments)]
async fn evaluate_single_crust_repo(
    project: &str,
    cbench_dir: &Path,
    rbench_dir: &Path,
    model_spec: &str,
    max_retries_per_step: u32,
    router: &ProviderRouter,
    pricing: &PricingRegistry,
    sandbox: Arc<NativeOsSandbox>,
    shared_cargo_target: &Path,
) -> Result<CrustRepoScore> {
    if !cbench_dir.is_dir() || !rbench_dir.is_dir() {
        bail!(
            "CRUST-Bench project `{project}` missing CBench ({}) or RBench ({})",
            cbench_dir.display(),
            rbench_dir.display()
        );
    }

    let started = Instant::now();
    let tmp = tempdir()?;

    // 1. Copy RBench starter crate (excluding `.git` and `target`)
    copy_dir_filtered(rbench_dir, tmp.path(), &[".git", "target"])?;

    // 2. Materialize `src/interfaces/*.rs` -> `src/*.rs`, then remove `src/interfaces/`
    let iface_dir = tmp.path().join("src").join("interfaces");
    let mut target_rs_files: Vec<String> = Vec::new();
    if iface_dir.is_dir() {
        for entry in std::fs::read_dir(&iface_dir)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Some(fname) = p.file_name()
            {
                let dst = tmp.path().join("src").join(fname);
                std::fs::copy(&p, &dst)?;
                target_rs_files.push(format!("src/{}", fname.to_string_lossy()));
            }
        }
        let _ = std::fs::remove_dir_all(&iface_dir);
    }
    // Also queue root `src/lib.rs` if it contains `unimplemented!()` or `todo!()` stubs (e.g. `libbeaufort`!)
    let root_lib = tmp.path().join("src").join("lib.rs");
    if root_lib.is_file()
        && !target_rs_files.iter().any(|f| f == "src/lib.rs")
        && let Ok(lib_src) = std::fs::read_to_string(&root_lib)
        && (lib_src.contains("unimplemented!(") || lib_src.contains("todo!("))
    {
        target_rs_files.insert(0, "src/lib.rs".to_string());
    }
    target_rs_files.sort();

    // 3. Collect Read-Only locked test files under `src/bin/*.rs` (and ensure `fn main()` exists)
    let mut locked_test_files: Vec<String> = Vec::new();
    let bin_dir = tmp.path().join("src").join("bin");
    if bin_dir.is_dir() {
        for entry in std::fs::read_dir(&bin_dir)? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("rs")
                && let Some(fname) = p.file_name()
            {
                let mut content = std::fs::read_to_string(&p).unwrap_or_default();
                if !content.contains("fn main") {
                    content.push_str("\nfn main() {}\n");
                    std::fs::write(&p, content)?;
                }
                locked_test_files.push(format!("src/bin/{}", fname.to_string_lossy()));
            }
        }
    }
    locked_test_files.sort();

    // 4. Copy legacy C `.c` & `.h` implementation sources (excluding C test files) into `legacy_c/`
    let legacy_dst = tmp.path().join("legacy_c");
    copy_c_sources_only(cbench_dir, cbench_dir, &legacy_dst)?;

    // 5. If `Cargo.toml` declares external crates, pre-warm `cargo fetch` BEFORE airgapped Seatbelt execution!
    let cargo_toml = std::fs::read_to_string(tmp.path().join("Cargo.toml")).unwrap_or_default();
    if has_nonempty_cargo_dependencies(&cargo_toml) {
        let _ = Command::new("cargo")
            .args(["fetch", "--quiet"])
            .current_dir(tmp.path())
            .output();
    }

    // 6. Initialize isolated Git repo for Chamfer worktree & wave checkpointing
    for args in [
        vec!["init", "-b", "main"],
        vec!["config", "user.name", "CrustBench"],
        vec!["config", "user.email", "crust@chamfer.local"],
        vec!["add", "-A"],
        vec!["commit", "-m", "crust-starter"],
    ] {
        Command::new("git")
            .args(&args)
            .current_dir(tmp.path())
            .output()?;
    }

    // 7. Topologically discover C `#include` wave order & run checkpointed migration!
    let steps = auto_discover_migration_steps(tmp.path(), "legacy_c", &target_rs_files, "c")
        .context("failed discovering topological C migration steps")?;

    let plan = MigrationPlan {
        migration_id: format!("crust-{project}"),
        source_language: "c".into(),
        target_language: "rust".into(),
        forbid_unsafe: true,
        locked_test_files,
        intermediate_verify_cmd: Some("cargo test --no-run --quiet".into()),
        final_verify_cmd: "cargo test --quiet".into(),
        steps,
    };

    let deps = RuntimeDeps {
        worktrees: WorktreeManager::discover(tmp.path(), None)?,
        ledger: Arc::new(LedgerStore::open_in_repo(tmp.path())?),
        sandbox,
        pricing: pricing.clone(),
        bus: CoordinatorBus::new(format!("crust-{project}"), None),
    };

    let outcome =
        run_checkpointed_migration(&deps, router, plan, model_spec, max_retries_per_step).await?;

    // 8. Check authentic compile pass (all target modules migrated without `unimplemented!()` stubs + `cargo check`)
    let has_remaining_unimplemented = target_rs_files.iter().any(|rel| {
        std::fs::read_to_string(tmp.path().join(rel))
            .map(|s| s.contains("unimplemented!("))
            .unwrap_or(true)
    });
    let cargo_check_ok = Command::new("cargo")
        .args(["check", "--quiet"])
        .env("CARGO_TARGET_DIR", shared_cargo_target)
        .current_dir(tmp.path())
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let compile_pass = !has_remaining_unimplemented && cargo_check_ok;

    let test_pass = outcome.modules_completed == outcome.modules_total
        && outcome.final_verification.tests_failed == 0
        && outcome.final_verification.distilled_failure.is_none();
    let zero_unsafe = outcome.unsafe_blocks_found == 0;

    let quality = evaluate_code_quality(
        tmp.path(),
        "rust",
        &target_rs_files,
        test_pass && zero_unsafe,
        None,
        Some(shared_cargo_target),
    );

    Ok(CrustRepoScore {
        project: project.to_string(),
        modules_total: outcome.modules_total,
        modules_completed: outcome.modules_completed,
        compile_pass,
        test_pass,
        zero_unsafe,
        unsafe_blocks_found: outcome.unsafe_blocks_found,
        tests_passed: outcome.final_verification.tests_passed,
        tests_failed: outcome.final_verification.tests_failed,
        peak_single_step_input_tokens: outcome.peak_single_step_input_tokens,
        total_input_tokens: outcome.cumulative_tokens.input_tokens,
        total_output_tokens: outcome.cumulative_tokens.total_output_tokens(),
        total_tokens: outcome.cumulative_tokens.total_tokens(),
        elapsed_ms: started.elapsed().as_millis() as u64,
        quality,
        steps: outcome.steps,
        failure_reason: outcome.final_verification.distilled_failure,
    })
}

fn copy_dir_filtered(src: &Path, dst: &Path, skip_names: &[&str]) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if skip_names.iter().any(|s| *s == name_str) {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_filtered(&sp, &dp, skip_names)?;
        } else if sp.is_file() {
            std::fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

fn copy_c_sources_only(root: &Path, cur: &Path, dst_root: &Path) -> Result<()> {
    for entry in std::fs::read_dir(cur)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "tests" || name == "test" || name == "build" {
            continue;
        }
        let sp = entry.path();
        if sp.is_dir() {
            copy_c_sources_only(root, &sp, dst_root)?;
        } else if sp.is_file() {
            let ext = sp
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let lower_name = name.to_ascii_lowercase();
            if matches!(ext.as_str(), "c" | "h")
                && !lower_name.starts_with("test")
                && !lower_name.ends_with("_test.c")
            {
                let rel = sp.strip_prefix(root).unwrap_or(&sp);
                let dp = dst_root.join(rel);
                if let Some(parent) = dp.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(&sp, &dp)?;
            }
        }
    }
    Ok(())
}

fn has_nonempty_cargo_dependencies(cargo_toml: &str) -> bool {
    let Some((_, after)) = cargo_toml.split_once("[dependencies]") else {
        return false;
    };
    let section = after.split('[').next().unwrap_or("");
    section
        .lines()
        .map(str::trim)
        .any(|l| !l.is_empty() && !l.starts_with('#'))
}
