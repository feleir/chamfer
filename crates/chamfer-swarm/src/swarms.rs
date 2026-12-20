use crate::pipeline::{
    AgentPipelineResult, AgentRunRequest, RuntimeDeps, run_single_agent_pipeline,
};
use anyhow::{Context, Result};
use chamfer_core::{
    ExecutionReceipt, HeadlessExitCode, SessionEvent, SpecContract, SwarmManifest, TokenUsage,
};
use chamfer_llm::ProviderRouter;
use chamfer_vcs::{CombineTier, WorktreeHandle, combine_agent_worktrees};
use chamfer_verify::{
    build_red_test_author_prompt, detect_verify_command, run_sandboxed_verification,
};
use futures::future::join_all;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceContenderSummary {
    pub agent_id: String,
    pub model: String,
    pub passed: bool,
    pub total_tokens: u32,
    pub retries: u32,
    pub worktree_path: String,
    pub branch: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaceSwarmOutcome {
    pub session_id: String,
    pub winner_index: usize,
    pub winner_receipt: ExecutionReceipt,
    pub contenders: Vec<RaceContenderSummary>,
}

/// Tournament / Best-of-N Swarm (`chamfer swarm race`):
/// Runs multiple models concurrently in separate OS-sandboxed Git worktrees (visible side-by-side
/// in separate TUI panes or pop-out OS terminal windows) and picks the most token-frugal passing diff!
#[allow(clippy::too_many_arguments)]
pub async fn run_race_swarm(
    deps: &RuntimeDeps,
    router: &ProviderRouter,
    session_id: &str,
    models: &[String],
    task_prompt: &str,
    spec: Option<SpecContract>,
    explicit_files: Vec<String>,
    max_retries: u32,
    auto_apply_winner: bool,
) -> Result<RaceSwarmOutcome> {
    anyhow::ensure!(!models.is_empty(), "race swarm requires at least 1 model");

    deps.bus.publish(SessionEvent::SessionStarted {
        session_id: session_id.to_string(),
        topology: "race".into(),
        repo_root: deps.worktrees.repo_root().to_string_lossy().into_owned(),
    });

    let mut futs = Vec::new();
    for (idx, model_spec) in models.iter().enumerate() {
        let llm = router.resolve(model_spec)?;
        let agent_id = format!("race-{}", idx + 1);
        let req = AgentRunRequest {
            session_id: session_id.to_string(),
            agent_id,
            role: format!("Contender #{} ({model_spec})", idx + 1),
            model_spec: model_spec.clone(),
            task_prompt: task_prompt.to_string(),
            spec: spec.clone(),
            explicit_files: explicit_files.clone(),
            verify_enabled: true,
            max_retries,
            auto_apply_to_main: false,
            ..Default::default()
        };
        futs.push(run_single_agent_pipeline(deps, llm, req));
    }

    // If racing multiple distinct local `ollama/` models on one GPU host, run sequentially so each 8-10 GB model
    // executes 100% in Metal VRAM without unified-memory swap thrashing; cloud or single-model runs execute in parallel!
    let distinct_local_ollama = models
        .iter()
        .filter(|m| m.starts_with("ollama/") || !m.contains('/'))
        .collect::<std::collections::HashSet<_>>()
        .len();

    let mut completed: Vec<AgentPipelineResult> = Vec::new();
    if distinct_local_ollama > 1 {
        for fut in futs {
            completed.push(fut.await?);
        }
    } else {
        let results: Vec<Result<AgentPipelineResult>> = join_all(futs).await;
        for r in results {
            completed.push(r?);
        }
    }

    // Rank contenders: (1) status == "passed", (2) fewer retries, (3) fewer total tokens
    let mut indices: Vec<usize> = (0..completed.len()).collect();
    indices.sort_by(|&a, &b| {
        let ra = &completed[a].receipt;
        let rb = &completed[b].receipt;
        let pass_a = ra.status == "passed";
        let pass_b = rb.status == "passed";
        pass_b
            .cmp(&pass_a)
            .then_with(|| ra.retries_used.cmp(&rb.retries_used))
            .then_with(|| ra.tokens.total_tokens().cmp(&rb.tokens.total_tokens()))
    });

    let winner_index = indices[0];
    if auto_apply_winner && completed[winner_index].receipt.status == "passed" {
        deps.worktrees
            .apply_worktree_to_repo(&completed[winner_index].worktree)?;
    }

    let contenders = completed
        .iter()
        .map(|c| RaceContenderSummary {
            agent_id: c.worktree.agent_id.clone(),
            model: format!("{}/{}", c.receipt.provider, c.receipt.model),
            passed: c.receipt.status == "passed",
            total_tokens: c.receipt.tokens.total_tokens(),
            retries: c.receipt.retries_used,
            worktree_path: c.receipt.worktree_path.clone(),
            branch: c.receipt.branch.clone(),
        })
        .collect();

    Ok(RaceSwarmOutcome {
        session_id: session_id.to_string(),
        winner_index,
        winner_receipt: completed.remove(winner_index).receipt,
        contenders,
    })
}

/// Contract-Driven DAG Swarm (`chamfer swarm run`):
/// Executes parallel waves of subagents in disjoint sandboxed Git worktrees (ZERO inter-agent prose chatter),
/// then combines all branches via Chamfer's 3-Tier Combiner (Git -> Tree-sitter AST -> Integrator) + full UT gate!
pub async fn run_dag_swarm(
    deps: &RuntimeDeps,
    router: &ProviderRouter,
    session_id: &str,
    manifest: &SwarmManifest,
    default_model: &str,
    auto_apply: bool,
) -> Result<ExecutionReceipt> {
    let waves = manifest.topological_waves()?;
    let base_sha = deps.worktrees.head_commit_sha()?;

    deps.bus.publish(SessionEvent::SessionStarted {
        session_id: session_id.to_string(),
        topology: format!("dag:{}", manifest.swarm_name),
        repo_root: deps.worktrees.repo_root().to_string_lossy().into_owned(),
    });

    let mut all_handles: Vec<WorktreeHandle> = Vec::new();
    let mut total_usage = TokenUsage::default();
    let mut total_breakdown = chamfer_core::TokenBreakdown::default();
    let mut total_retries = 0u32;
    let mut current_base_ref = base_sha.clone();

    let num_waves = waves.len();
    for (wave_idx, wave_tasks) in waves.into_iter().enumerate() {
        let mut wave_futs = Vec::new();
        for task in wave_tasks {
            let model_spec = task
                .model_override
                .clone()
                .unwrap_or_else(|| default_model.to_string());
            let llm = router.resolve(&model_spec)?;

            let mut contract_prompt = format!("CONTRACT [{}]: {}\n", task.task_id, task.objective);
            if !task.interface_signatures.is_empty() {
                contract_prompt.push_str("REQUIRED_PUBLIC_SIGNATURES:\n");
                for sig in &task.interface_signatures {
                    contract_prompt.push_str(&format!("- {sig}\n"));
                }
            }
            contract_prompt.push_str(&format!(
                "OWNED_FILES_ONLY: {}",
                task.owned_files.join(", ")
            ));

            let mut files_for_slice = task.owned_files.clone();
            files_for_slice.extend(task.readonly_context_files.clone());

            let task_spec =
                if task.interface_signatures.is_empty() && task.locked_test_files.is_empty() {
                    None
                } else {
                    Some(SpecContract {
                        id: task.task_id.clone(),
                        title: task.role.clone(),
                        intent: task.objective.clone(),
                        target_files: task.owned_files.clone(),
                        public_signatures: task.interface_signatures.clone(),
                        locked_test_files: task.locked_test_files.clone(),
                        ..Default::default()
                    })
                };

            let req = AgentRunRequest {
                session_id: session_id.to_string(),
                agent_id: task.task_id.clone(),
                role: task.role.clone(),
                model_spec,
                task_prompt: contract_prompt,
                spec: task_spec,
                explicit_files: files_for_slice,
                base_ref: Some(current_base_ref.clone()),
                // Wave workers validate AST syntax immediately; full combined UTs run in Integration gate!
                verify_enabled: false,
                verify_command_override: None,
                lock_tests: !task.locked_test_files.is_empty(),
                protect_inline_cfg_test: true,
                max_retries: 2,
                max_input_token_budget: task.token_budget,
                edit_format_override: None,
                thinking_override: None,
                auto_apply_to_main: false,
                ..Default::default()
            };
            wave_futs.push(run_single_agent_pipeline(deps, llm, req));
        }

        let wave_results = join_all(wave_futs).await;
        let mut wave_handles = Vec::new();
        for res in wave_results {
            let out = res?;
            total_usage.accumulate(&out.receipt.tokens);
            total_breakdown.accumulate(&out.receipt.preflight_breakdown);
            total_retries += out.receipt.retries_used;
            wave_handles.push(out.worktree.clone());
            all_handles.push(out.worktree);
        }

        // If there are downstream waves depending on this wave's types, combine wave branches now!
        if wave_idx + 1 < num_waves && !wave_handles.is_empty() {
            let interim =
                combine_agent_worktrees(&deps.worktrees, session_id, &base_sha, &all_handles)?;
            if interim.unresolved_conflicts.is_empty() {
                current_base_ref = interim.integration_handle.branch;
            }
        }
    }

    // Final 3-Tier Workspace Combination across all subagent branches!
    let mut combine =
        combine_agent_worktrees(&deps.worktrees, session_id, &base_sha, &all_handles)?;

    // Tier 3: If genuine semantic conflicts remain, invoke Sandboxed Integrator Agent on conflict hunks only!
    if combine.tier_used == CombineTier::Tier3NeedsIntegrator {
        let llm = router.resolve(default_model)?;
        let conflict_files: Vec<String> = combine
            .unresolved_conflicts
            .iter()
            .map(|c| c.file_path.clone())
            .collect();
        let integrator_req = AgentRunRequest {
            session_id: session_id.to_string(),
            agent_id: "integrator".into(),
            role: "Tier-3 Conflict Integrator".into(),
            model_spec: default_model.to_string(),
            task_prompt: "Resolve all <<<<<<< / ======= / >>>>>>> merge conflict markers cleanly preserving both features.".into(),
            explicit_files: conflict_files,
            base_ref: Some(combine.integration_handle.branch.clone()),
            verify_enabled: true,
            max_retries: 1,
            ..Default::default()
        };
        let fixed = run_single_agent_pipeline(deps, llm, integrator_req).await?;
        total_usage.accumulate(&fixed.receipt.tokens);
        combine.integration_handle = fixed.worktree;
        combine.unresolved_conflicts.clear();
    }

    // Run mandatory Combined Sandboxed Unit-Test Gate on the merged Integration Worktree!
    let verify_cmd = manifest
        .verify_command
        .clone()
        .or_else(|| detect_verify_command(&combine.integration_handle.path));

    let verification = if let Some(ref cmd_str) = verify_cmd {
        let shared_cache = if cmd_str.contains("cargo ") {
            Some(
                deps.worktrees
                    .repo_root()
                    .join(".chamfer")
                    .join("cache")
                    .join("cargo-target"),
            )
        } else {
            None
        };
        run_sandboxed_verification(
            deps.sandbox.as_ref(),
            &combine.integration_handle.path,
            cmd_str,
            None,
            shared_cache,
            120,
        )
        .await?
    } else {
        Default::default()
    };

    deps.bus.publish(SessionEvent::SwarmCombined {
        integration_worktree: combine
            .integration_handle
            .path
            .to_string_lossy()
            .into_owned(),
        integration_branch: combine.integration_handle.branch.clone(),
        tier_used: combine.tier_used.to_string(),
        conflicts_remaining: combine.unresolved_conflicts.len(),
        verification: verification.clone(),
    });

    let passed = combine.unresolved_conflicts.is_empty()
        && verification.tests_failed == 0
        && verification.distilled_failure.is_none();

    if passed && auto_apply {
        deps.worktrees
            .apply_worktree_to_repo(&combine.integration_handle)?;
    }

    let combined_diff = deps.worktrees.diff_worktree(&combine.integration_handle)?;
    let (prov, mod_name) = chamfer_llm::PricingRegistry::split_model_spec(default_model);

    Ok(ExecutionReceipt {
        session_id: session_id.to_string(),
        status: if passed { "passed" } else { "failed" }.into(),
        exit_code: if !combine.unresolved_conflicts.is_empty() {
            HeadlessExitCode::MergeConflict as i32
        } else if passed {
            HeadlessExitCode::Green as i32
        } else {
            HeadlessExitCode::VerificationFailed as i32
        },
        worktree_path: combine
            .integration_handle
            .path
            .to_string_lossy()
            .into_owned(),
        branch: combine.integration_handle.branch,
        files_changed: combined_diff.changed_files,
        diff_unified: combined_diff.unified_diff,
        verification,
        preflight_breakdown: total_breakdown,
        cost_usd: total_usage.cost_usd,
        cloud_equiv_usd: total_usage.cloud_equiv_usd,
        tokens: total_usage,
        provider: prov,
        model: mod_name,
        retries_used: total_retries,
    })
}

/// Dual-Track Spec-Driven Development Pipeline (`chamfer spec run`):
/// Track 1 (`Red`): If locked unit tests do not yet exist (or `generate_missing_tests == true`),
/// authors unit tests from `SpecContract` + public signatures WITHOUT seeing implementation bodies.
/// Track 2 (`Green`): Kernel-locks those unit tests Read-Only and implements production code until Green!
pub async fn run_spec_tdd_pipeline(
    deps: &RuntimeDeps,
    router: &ProviderRouter,
    session_id: &str,
    spec: SpecContract,
    model_spec: &str,
    generate_missing_tests: bool,
    auto_apply: bool,
) -> Result<ExecutionReceipt> {
    deps.bus.publish(SessionEvent::SessionStarted {
        session_id: session_id.to_string(),
        topology: format!("spec-tdd:{}", spec.id),
        repo_root: deps.worktrees.repo_root().to_string_lossy().into_owned(),
    });

    let llm = router.resolve(model_spec)?;
    let mut base_ref_for_green: Option<String> = None;
    let mut total_usage = TokenUsage::default();

    if generate_missing_tests && !spec.locked_test_files.is_empty() {
        let test_target = &spec.locked_test_files[0];
        let exists_in_repo = deps.worktrees.repo_root().join(test_target).exists();
        if !exists_in_repo {
            let sigs = spec.public_signatures.join("\n");
            let red_prompt = build_red_test_author_prompt(&spec, &sigs, test_target);
            let red_req = AgentRunRequest {
                session_id: session_id.to_string(),
                agent_id: "track1-red-tests".into(),
                role: "Spec Test Author (Red)".into(),
                model_spec: model_spec.to_string(),
                task_prompt: red_prompt,
                spec: None,
                explicit_files: vec![test_target.clone()],
                verify_enabled: false, // Syntax-validated by Tree-sitter; expected Red until Green track!
                lock_tests: false,
                protect_inline_cfg_test: false,
                max_retries: 1,
                ..Default::default()
            };
            let red_res = run_single_agent_pipeline(deps, llm.clone(), red_req).await?;
            total_usage.accumulate(&red_res.receipt.tokens);
            let _ = deps
                .worktrees
                .commit_worktree_snapshot(&red_res.worktree, "chamfer track-1 red spec tests")
                .context("failed snapshotting generated Red unit tests")?;
            base_ref_for_green = Some(red_res.worktree.branch);
        }
    }

    // Track 2: Kernel-Lock the tests Read-Only and implement production code until Green!
    let green_req = AgentRunRequest {
        session_id: session_id.to_string(),
        agent_id: "track2-green-impl".into(),
        role: "Sandboxed Implementer (Green)".into(),
        model_spec: model_spec.to_string(),
        task_prompt: "Implement production code satisfying all SPEC invariants and passing all locked read-only unit tests.".into(),
        spec: Some(spec.clone()),
        explicit_files: spec.target_files.clone(),
        base_ref: base_ref_for_green,
        verify_enabled: true,
        verify_command_override: spec.verify_command.clone(),
        lock_tests: true,
        protect_inline_cfg_test: true,
        max_retries: 2,
        max_input_token_budget: spec.max_token_budget,
        auto_apply_to_main: auto_apply,
        ..Default::default()
    };

    let mut green_res = run_single_agent_pipeline(deps, llm, green_req).await?;
    green_res.receipt.tokens.accumulate(&total_usage);
    green_res.receipt.cost_usd = green_res.receipt.tokens.cost_usd;
    green_res.receipt.cloud_equiv_usd = green_res.receipt.tokens.cloud_equiv_usd;
    Ok(green_res.receipt)
}
