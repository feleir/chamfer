use crate::bus::CoordinatorBus;
use crate::pipeline::{AgentRunRequest, RuntimeDeps, run_single_agent_pipeline};
use anyhow::{Context, Result};
use chamfer_context::RepoIndex;
use chamfer_core::{SpecContract, TokenUsage, VerificationSummary};
use chamfer_llm::ProviderRouter;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationStep {
    pub step_id: String,
    pub source_files: Vec<String>,
    pub target_file: String,
    #[serde(default)]
    pub completed: bool,
    #[serde(default)]
    pub checkpoint_commit: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationPlan {
    pub migration_id: String,
    pub source_language: String,
    pub target_language: String,
    pub forbid_unsafe: bool,
    pub locked_test_files: Vec<String>,
    pub intermediate_verify_cmd: Option<String>,
    pub final_verify_cmd: String,
    pub steps: Vec<MigrationStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepTelemetry {
    pub step_id: String,
    pub target_file: String,
    pub passed: bool,
    pub retries_used: u32,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub checkpoint_commit: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MigrationOutcome {
    pub migration_id: String,
    pub status: String,
    pub modules_total: usize,
    pub modules_completed: usize,
    pub forbid_unsafe_enforced: bool,
    pub unsafe_blocks_found: usize,
    pub peak_single_step_input_tokens: u32,
    pub cumulative_tokens: TokenUsage,
    pub final_verification: VerificationSummary,
    pub steps: Vec<StepTelemetry>,
}

impl MigrationPlan {
    pub fn load_or_save_checkpoint(&self, repo_root: &Path) -> Result<()> {
        let dir = repo_root.join(".chamfer").join("migrations");
        std::fs::create_dir_all(&dir)?;
        let file = dir.join(format!("{}.toml", self.migration_id));
        std::fs::write(file, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn load_checkpoint(repo_root: &Path, migration_id: &str) -> Result<Option<Self>> {
        let file = repo_root
            .join(".chamfer")
            .join("migrations")
            .join(format!("{migration_id}.toml"));
        if !file.exists() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&file)?;
        Ok(Some(toml::from_str(&raw)?))
    }
}

/// Topologically orders multi-file C/Python source modules into bottom-up migration waves
/// by analyzing `#include "..."` / local `import` edges so leaf modules migrate first!
pub fn auto_discover_migration_steps(
    repo_root: &Path,
    legacy_dir_rel: &str,
    target_files_rel: &[String],
    source_language: &str,
) -> Result<Vec<MigrationStep>> {
    let legacy_dir = repo_root.join(legacy_dir_rel);
    let mut legacy_by_stem: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut all_legacy = Vec::new();
    collect_legacy_files(repo_root, &legacy_dir, &mut legacy_by_stem, &mut all_legacy)?;

    let target_stems: HashSet<String> = target_files_rel
        .iter()
        .map(|t| {
            Path::new(t)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .to_ascii_lowercase()
                .replace('-', "_")
        })
        .collect();

    // Shared headers (e.g. `include/beaufort.h` in a repo whose targets are `tableau.rs`, `encrypt.rs`, `decrypt.rs`)
    let shared_headers: Vec<String> = legacy_by_stem
        .iter()
        .filter(|(s, _)| !target_stems.contains(*s))
        .flat_map(|(_, files)| files.iter().filter(|f| f.ends_with(".h")).cloned())
        .collect();

    // Build stem dependency graph from `#include "foo.h"`, `#include <foo.h>`, and cross-stem symbol calls
    let mut deps_map: HashMap<String, HashSet<String>> = HashMap::new();
    let mut included_headers_map: HashMap<String, Vec<String>> = HashMap::new();
    for (stem, files) in &legacy_by_stem {
        let mut deps = HashSet::new();
        let mut extra_hdrs = shared_headers.clone();
        for rel in files {
            if let Ok(txt) = std::fs::read_to_string(repo_root.join(rel)) {
                let txt_lower = txt.to_ascii_lowercase();
                for other_stem in &target_stems {
                    if other_stem != stem && other_stem.len() >= 3 && txt_lower.contains(other_stem)
                    {
                        deps.insert(other_stem.clone());
                    }
                }
                for line in txt.lines() {
                    let trimmed = line.trim();
                    if source_language == "c"
                        && let Some(rest) = trimmed.strip_prefix("#include")
                    {
                        let rest = rest.trim();
                        let hdr_opt = if let Some(q) = rest.strip_prefix('"') {
                            q.split_once('"').map(|(h, _)| h)
                        } else if let Some(a) = rest.strip_prefix('<') {
                            a.split_once('>').map(|(h, _)| h)
                        } else {
                            None
                        };
                        if let Some(hdr) = hdr_opt {
                            let dep_stem = Path::new(hdr)
                                .file_stem()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .to_ascii_lowercase()
                                .replace('-', "_");
                            if &dep_stem != stem && legacy_by_stem.contains_key(&dep_stem) {
                                if target_stems.contains(&dep_stem) {
                                    deps.insert(dep_stem.clone());
                                }
                                if let Some(dep_files) = legacy_by_stem.get(&dep_stem) {
                                    for df in dep_files {
                                        if df.ends_with(".h") && !extra_hdrs.contains(df) {
                                            extra_hdrs.push(df.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        deps_map.insert(stem.clone(), deps);
        included_headers_map.insert(stem.clone(), extra_hdrs);
    }

    // Match each target Rust module `src/<mod>.rs` to its corresponding legacy `.h`/`.c` files
    let mut raw_steps: Vec<(String, MigrationStep)> = Vec::new();
    for target in target_files_rel {
        let stem = Path::new(target)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase()
            .replace('-', "_");
        let mut matched = legacy_by_stem
            .get(&stem)
            .cloned()
            .unwrap_or_else(|| all_legacy.clone());
        if let Some(hdrs) = included_headers_map.get(&stem) {
            for h in hdrs {
                if !matched.contains(h) {
                    matched.insert(0, h.clone());
                }
            }
        }
        raw_steps.push((
            stem.clone(),
            MigrationStep {
                step_id: format!("mig-{stem}"),
                source_files: matched,
                target_file: target.clone(),
                completed: false,
                checkpoint_commit: None,
            },
        ));
    }

    // Topological sort: leaves (0 internal dependencies) migrate first!
    let mut ordered = Vec::new();
    let mut placed: HashSet<String> = HashSet::new();
    let mut remaining = raw_steps;

    while !remaining.is_empty() {
        let mut progress = false;
        let mut next_rem = Vec::new();
        for (stem, step) in remaining {
            let ready = deps_map
                .get(&stem)
                .map(|d| d.iter().all(|req| placed.contains(req)))
                .unwrap_or(true);
            if ready {
                placed.insert(stem);
                ordered.push(step);
                progress = true;
            } else {
                next_rem.push((stem, step));
            }
        }
        if !progress {
            // Break cycle deterministically
            if let Some((stem, step)) = next_rem.first().cloned() {
                next_rem.remove(0);
                placed.insert(stem);
                ordered.push(step);
            }
        }
        remaining = next_rem;
    }

    Ok(ordered)
}

fn collect_legacy_files(
    repo_root: &Path,
    dir: &Path,
    by_stem: &mut BTreeMap<String, Vec<String>>,
    all: &mut Vec<String>,
) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        if p.is_dir() {
            collect_legacy_files(repo_root, &p, by_stem, all)?;
        } else if p.is_file() {
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "c" | "h" | "py" | "js" | "ts") {
                let rel = p
                    .strip_prefix(repo_root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let stem = p
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .replace('-', "_");
                all.push(rel.clone());
                by_stem.entry(stem).or_default().push(rel);
            }
        }
    }
    Ok(())
}

/// Executes a long-horizon multi-file repository migration with:
/// - O(1) bounded context per step (only current legacy module + upstream migrated public signatures!)
/// - Crash-resumable Git Checkpoints after every migrated module (`.chamfer/migrations/<id>.toml`)
/// - Optional strict `0 unsafe` enforcement and kernel-sandboxed compiler + functional test gates!
pub async fn run_checkpointed_migration(
    deps: &RuntimeDeps,
    router: &ProviderRouter,
    mut plan: MigrationPlan,
    model_spec: &str,
    max_retries_per_step: u32,
) -> Result<MigrationOutcome> {
    let specs: Vec<String> = model_spec
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let primary_model_spec = specs
        .first()
        .cloned()
        .unwrap_or_else(|| model_spec.to_string());
    let llm = router.resolve(&primary_model_spec)?;
    let mut cascade_chain = Vec::new();
    if specs.len() > 1 {
        for sp in &specs {
            cascade_chain.push(crate::pipeline::CascadeTier {
                model_spec: sp.clone(),
                provider: router.resolve(sp)?,
            });
        }
    }
    let repo_root = deps.worktrees.repo_root();

    // Resume from existing checkpoint if present
    if let Some(saved) = MigrationPlan::load_checkpoint(repo_root, &plan.migration_id)? {
        for step in &mut plan.steps {
            if let Some(prev) = saved.steps.iter().find(|s| s.step_id == step.step_id)
                && prev.completed
            {
                step.completed = true;
                step.checkpoint_commit = prev.checkpoint_commit.clone();
            }
        }
    }

    let total_steps = plan.steps.len();
    let mut cumulative_tokens = TokenUsage::default();
    let mut peak_single_step_input_tokens = 0u32;
    let mut step_telemetries = Vec::new();
    let mut completed_targets: Vec<String> = plan
        .steps
        .iter()
        .filter(|s| s.completed)
        .map(|s| s.target_file.clone())
        .collect();
    let mut last_verification = VerificationSummary::default();

    for idx in 0..total_steps {
        if plan.steps[idx].completed {
            step_telemetries.push(StepTelemetry {
                step_id: plan.steps[idx].step_id.clone(),
                target_file: plan.steps[idx].target_file.clone(),
                passed: true,
                retries_used: 0,
                input_tokens: 0,
                output_tokens: 0,
                checkpoint_commit: plan.steps[idx].checkpoint_commit.clone(),
            });
            continue;
        }

        let is_final_step = idx + 1 == total_steps;
        let step_id = plan.steps[idx].step_id.clone();
        let target_file = plan.steps[idx].target_file.clone();
        let source_files = plan.steps[idx].source_files.clone();

        // Build compact legacy source block (strictly bounded to this module's source/header files!)
        let mut legacy_block = String::new();
        for sf in &source_files {
            if let Ok(raw_legacy) = std::fs::read_to_string(repo_root.join(sf)) {
                let capped: String = raw_legacy.lines().take(260).collect::<Vec<_>>().join("\n");
                legacy_block.push_str(&format!("LEGACY_SOURCE ({sf}):\n```\n{capped}\n```\n\n"));
            }
        }

        // Extract ONLY public signatures from `src/lib.rs` AND all sibling crate modules (completed or starter!)
        // so downstream waves (`encrypt.rs`) always know exact `use crate::<mod>::<item>` paths (`E0425` fix)!
        let mut upstream_sigs = String::new();
        if let Ok(idx_now) = RepoIndex::build(repo_root) {
            let mut sig_files: Vec<String> = Vec::new();
            if repo_root.join("src/lib.rs").is_file() && target_file != "src/lib.rs" {
                sig_files.push("src/lib.rs".into());
            }
            for s in &plan.steps {
                if s.target_file != target_file && !sig_files.contains(&s.target_file) {
                    sig_files.push(s.target_file.clone());
                }
            }
            for done_rel in &completed_targets {
                if done_rel != &target_file && !sig_files.contains(done_rel) {
                    sig_files.push(done_rel.clone());
                }
            }
            for sib_rel in sig_files.into_iter().take(8) {
                if let Some(info) = idx_now.files.get(&sib_rel)
                    && !info.definitions.is_empty()
                {
                    let mod_stem = Path::new(&sib_rel)
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy();
                    let mod_path = if sib_rel == "src/lib.rs" {
                        "crate".to_string()
                    } else {
                        format!("crate::{mod_stem}")
                    };
                    upstream_sigs.push_str(&format!(
                        "// CRATE MODULE INTERFACE `{mod_path}` ({sib_rel}):\n"
                    ));
                    for d in info.definitions.iter().take(20) {
                        upstream_sigs.push_str(&format!("{};\n", d.signature));
                    }
                }
            }
        }

        let safety_rule = if plan.forbid_unsafe {
            "CRITICAL SAFETY & SIGNATURE INVARIANT: Emit 100% safe, idiomatic Rust (`0 unsafe` blocks, no raw pointers `*const`/`*mut`, no `libc`). NEVER change any existing `pub fn` or `pub struct` parameter/return types in the target file (e.g. do NOT change `&str` to `Option<&str>`). Only replace `unimplemented!()` bodies."
        } else {
            "NEVER change any existing `pub fn` or `pub struct` parameter/return types; only replace `unimplemented!()` bodies."
        };

        let verify_cmd = if is_final_step {
            Some(plan.final_verify_cmd.clone())
        } else {
            plan.intermediate_verify_cmd.clone()
        };

        let step_prompt = format!(
            "LONG-HORIZON MIGRATION WAVE ({}/{}): Translate `{}` -> `{}` (`{target_file}`).\n\
{safety_rule}\n\n\
{upstream_sigs}\n\
{legacy_block}\
Implement the complete `{target_file}` module cleanly.",
            idx + 1,
            total_steps,
            plan.source_language,
            plan.target_language
        );

        let step_session = format!("{}-w{}", plan.migration_id, idx + 1);
        let step_deps = RuntimeDeps {
            worktrees: deps.worktrees.clone(),
            ledger: deps.ledger.clone(),
            sandbox: deps.sandbox.clone(),
            pricing: deps.pricing.clone(),
            bus: CoordinatorBus::new(&step_session, None),
        };

        let starter_pub_sigs: Vec<String> = std::fs::read_to_string(repo_root.join(&target_file))
            .ok()
            .map(|src| {
                chamfer_patch::extract_public_interface_signatures(&target_file, &src)
                    .into_iter()
                    .map(|(_, sig)| sig)
                    .collect()
            })
            .unwrap_or_default();

        let step_spec = if plan.locked_test_files.is_empty() && starter_pub_sigs.is_empty() {
            None
        } else {
            Some(SpecContract {
                id: step_id.clone(),
                title: format!("Migrate {}", target_file),
                intent: format!(
                    "Translate {} -> {} for {}",
                    plan.source_language, plan.target_language, target_file
                ),
                target_files: vec![target_file.clone()],
                public_signatures: starter_pub_sigs,
                locked_test_files: plan.locked_test_files.clone(),
                verify_command: verify_cmd.clone(),
                ..Default::default()
            })
        };

        let res = run_single_agent_pipeline(
            &step_deps,
            llm.clone(),
            AgentRunRequest {
                session_id: step_session,
                agent_id: step_id.clone(),
                role: format!("Migration Wave {}/{}", idx + 1, total_steps),
                model_spec: primary_model_spec.clone(),
                cascade_chain: cascade_chain.clone(),
                task_prompt: step_prompt,
                spec: step_spec,
                explicit_files: vec![target_file.clone()],
                base_ref: None,
                verify_enabled: verify_cmd.is_some(),
                verify_command_override: verify_cmd,
                lock_tests: true,
                protect_inline_cfg_test: true,
                max_retries: max_retries_per_step,
                max_input_token_budget: 14_000,
                // Let pipeline auto-pick WholeFile for initial stub (<75 lines), surgical SearchReplace for repairs,
                // and Adaptive Stage-Gated Thinking (Off on Attempt 0 -> On during Attempt >= 1 compiler/test repairs)!
                edit_format_override: None,
                thinking_override: None,
                auto_apply_to_main: true,
                ..Default::default()
            },
        )
        .await?;

        let step_in = res
            .receipt
            .preflight_breakdown
            .total_estimated_input()
            .max(res.receipt.tokens.input_tokens / (res.receipt.retries_used + 1).max(1));
        peak_single_step_input_tokens = peak_single_step_input_tokens.max(step_in);
        cumulative_tokens.accumulate(&res.receipt.tokens);
        last_verification = res.receipt.verification.clone();

        // If the agent produced a syntax-clean, `0-unsafe`, stub-free implementation in its worktree
        // that compiled cleanly (only failing a runtime test assertion, like `leftpad`), copy it onto `repo_root`
        // so `compile_pass` isn't wiped back to `unimplemented!()` when the worktree is removed!
        if res.receipt.status != "passed" {
            let wt_target = res.worktree.path.join(&target_file);
            if let Ok(wt_src) = std::fs::read_to_string(&wt_target) {
                let wt_unsafe = plan.forbid_unsafe && contains_rust_unsafe_keyword(&wt_src);
                let wt_has_stub = wt_src.contains("unimplemented!(");
                let compiled_ok = res
                    .receipt
                    .verification
                    .distilled_failure
                    .as_deref()
                    .is_none_or(|d| !d.contains("error[E") && !d.contains("could not compile"));
                if !wt_unsafe
                    && !wt_has_stub
                    && compiled_ok
                    && chamfer_patch::validate_file_syntax(&target_file, &wt_src).is_empty()
                {
                    let _ = std::fs::write(repo_root.join(&target_file), wt_src);
                }
            }
        }

        // Check `0 unsafe` invariant on the written target file
        let target_src = std::fs::read_to_string(repo_root.join(&target_file)).unwrap_or_default();
        let has_unsafe = plan.forbid_unsafe && contains_rust_unsafe_keyword(&target_src);
        let step_passed = res.receipt.status == "passed" && !has_unsafe;

        // Commit Git Checkpoint for completed wave so next wave branches cleanly off committed Git state!
        let checkpoint_sha = if step_passed {
            let _ = std::process::Command::new("git")
                .args(["add", &target_file])
                .current_dir(repo_root)
                .output();
            let _ = std::process::Command::new("git")
                .args([
                    "-c",
                    "user.name=Chamfer Migration Engine",
                    "-c",
                    "user.email=chamfer@local",
                    "commit",
                    "-m",
                    &format!(
                        "chamfer-migrate({}): completed {}",
                        plan.migration_id, target_file
                    ),
                ])
                .current_dir(repo_root)
                .output();
            deps.worktrees.head_commit_sha().ok()
        } else {
            None
        };

        let _ = deps.worktrees.remove_worktree(&res.worktree, true);

        plan.steps[idx].completed = step_passed;
        plan.steps[idx].checkpoint_commit = checkpoint_sha.clone();
        plan.load_or_save_checkpoint(repo_root)
            .context("failed saving migration checkpoint")?;

        if step_passed {
            completed_targets.push(target_file.clone());
        }

        step_telemetries.push(StepTelemetry {
            step_id,
            target_file,
            passed: step_passed,
            retries_used: res.receipt.retries_used,
            input_tokens: res.receipt.tokens.input_tokens,
            output_tokens: res.receipt.tokens.total_output_tokens(),
            checkpoint_commit: checkpoint_sha,
        });
    }

    // Count total `unsafe` occurrences across all target files
    let mut unsafe_blocks_found = 0usize;
    for s in &plan.steps {
        if let Ok(txt) = std::fs::read_to_string(repo_root.join(&s.target_file))
            && contains_rust_unsafe_keyword(&txt)
        {
            unsafe_blocks_found += 1;
        }
    }

    let modules_completed = plan.steps.iter().filter(|s| s.completed).count();
    let all_done = modules_completed == total_steps
        && (!plan.forbid_unsafe || unsafe_blocks_found == 0)
        && last_verification.tests_failed == 0
        && last_verification.distilled_failure.is_none();

    Ok(MigrationOutcome {
        migration_id: plan.migration_id,
        status: if all_done { "passed" } else { "partial" }.into(),
        modules_total: total_steps,
        modules_completed,
        forbid_unsafe_enforced: plan.forbid_unsafe,
        unsafe_blocks_found,
        peak_single_step_input_tokens,
        cumulative_tokens,
        final_verification: last_verification,
        steps: step_telemetries,
    })
}

pub fn contains_rust_unsafe_keyword(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("//"))
        .any(|l| l.contains("unsafe {") || l.contains("unsafe fn "))
}
