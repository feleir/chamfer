use crate::bus::CoordinatorBus;
use anyhow::Result;
use chamfer_context::{RepoIndex, build_surgical_context, count_tokens, meter_prompt_breakdown};
use chamfer_core::{
    AgentStage, ChatMessage, DEFAULT_MAX_DREAM_RULE_TOKENS, EditFormatKind, EpisodeRecord,
    ExecutionReceipt, GenerateRequest, HeadlessExitCode, LedgerStore, LlmProvider, SandboxBackend,
    SessionEvent, SpecContract, StreamChunk, ThinkingMode, TokenBreakdown, TokenUsage,
    VerificationSummary,
};
use chamfer_llm::PricingRegistry;
use chamfer_patch::{
    commit_patch_set_to_disk, parse_edits, parse_need_context_directives,
    stage_operations_on_worktree, system_contract_for, validate_file_syntax,
};
use chamfer_sandbox::TestTamperGuard;
use chamfer_vcs::{WorktreeHandle, WorktreeManager};
use chamfer_verify::{
    build_green_coder_prompt, detect_verify_command, run_sandboxed_verification,
};
use chrono::Utc;
use std::path::PathBuf;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct AgentRunRequest {
    pub session_id: String,
    pub agent_id: String,
    pub role: String,
    pub model_spec: String,
    pub task_prompt: String,
    pub spec: Option<SpecContract>,
    pub explicit_files: Vec<String>,
    pub base_ref: Option<String>,
    pub verify_enabled: bool,
    pub verify_command_override: Option<String>,
    pub lock_tests: bool,
    pub protect_inline_cfg_test: bool,
    pub max_retries: u32,
    pub max_input_token_budget: u32,
    pub edit_format_override: Option<EditFormatKind>,
    pub thinking_override: Option<ThinkingMode>,
    pub auto_apply_to_main: bool,
}

impl Default for AgentRunRequest {
    fn default() -> Self {
        Self {
            session_id: format!("s-{}", &Uuid::new_v4().to_string()[..8]),
            agent_id: "coder-1".into(),
            role: "Surgical Coder".into(),
            model_spec: "ollama/qwen3.5:9b".into(),
            task_prompt: String::new(),
            spec: None,
            explicit_files: Vec::new(),
            base_ref: None,
            verify_enabled: true,
            verify_command_override: None,
            lock_tests: true,
            protect_inline_cfg_test: true,
            max_retries: 2,
            max_input_token_budget: 8192,
            edit_format_override: None,
            thinking_override: None,
            auto_apply_to_main: false,
        }
    }
}

pub struct RuntimeDeps {
    pub worktrees: WorktreeManager,
    pub ledger: Arc<LedgerStore>,
    pub sandbox: Arc<dyn SandboxBackend>,
    pub pricing: PricingRegistry,
    pub bus: CoordinatorBus,
}

pub struct AgentPipelineResult {
    pub receipt: ExecutionReceipt,
    pub worktree: WorktreeHandle,
    pub episode_id: String,
}

/// Executes Chamfer's zero-tool-schema, stateless bounded-context code-generation loop
/// inside an isolated Git worktree with 0-ms Tree-sitter syntax gating & OS-sandboxed UT verification.
pub async fn run_single_agent_pipeline(
    deps: &RuntimeDeps,
    llm: Arc<dyn LlmProvider>,
    req: AgentRunRequest,
) -> Result<AgentPipelineResult> {
    let wt = deps
        .worktrees
        .create_worktree(&req.session_id, &req.agent_id, req.base_ref.as_deref())?;

    deps.bus.publish(SessionEvent::AgentSpawned {
        agent_id: req.agent_id.clone(),
        role: req.role.clone(),
        model: req.model_spec.clone(),
        worktree_path: wt.path.to_string_lossy().into_owned(),
        branch: wt.branch.clone(),
        token_budget: req.max_input_token_budget,
    });

    // Resolve model profile (honoring any offline Dream-tuned override in SQLite!)
    let mut profile = deps.pricing.profile_for(&req.model_spec);
    if let Ok(Some(learned)) = deps.ledger.get_learned_model_profile(&req.model_spec) {
        profile.preferred_edit_format = learned.preferred_edit_format;
        profile.temperature = learned.temperature;
        profile.default_num_ctx = learned.num_ctx;
    }
    let edit_format = req
        .edit_format_override
        .unwrap_or(profile.preferred_edit_format);
    let thinking_mode = req
        .thinking_override
        .unwrap_or_else(|| profile.default_thinking_mode());

    // Snapshot test tamper guard prior to any LLM code edits
    let spec_locked = req
        .spec
        .as_ref()
        .map(|s| s.locked_test_files.clone())
        .unwrap_or_default();
    let tamper_guard = if req.lock_tests {
        Some(TestTamperGuard::snapshot(
            &wt.path,
            &spec_locked,
            req.protect_inline_cfg_test,
        )?)
    } else {
        None
    };

    // Stage 1: Deterministic RepoMap + Surgical AST Slicing (0 LLM tokens!)
    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Localizing,
    });

    let mut target_files = req.explicit_files.clone();
    if target_files.is_empty()
        && let Some(ref s) = req.spec
    {
        target_files = s.target_files.clone();
    }

    let query_text = if let Some(ref s) = req.spec {
        format!("{} {} {}", s.title, s.intent, req.task_prompt)
    } else {
        req.task_prompt.clone()
    };

    let priors = deps.ledger.list_repomap_priors().unwrap_or_default();
    let repo_index = RepoIndex::build(&wt.path)?;
    let (ranked_files, repomap_block) =
        repo_index.rank_and_render_repomap(&query_text, &target_files, &priors, 550);

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Slicing,
    });

    let verify_cmd = req
        .verify_command_override
        .clone()
        .or_else(|| req.spec.as_ref().and_then(|s| s.verify_command.clone()))
        .or_else(|| {
            if req.verify_enabled {
                detect_verify_command(&wt.path)
            } else {
                None
            }
        });

    let mut cumulative_usage = TokenUsage::default();
    let mut first_breakdown = TokenBreakdown::default();
    let mut last_verification = VerificationSummary {
        syntax_ok: true,
        command_executed: verify_cmd.clone(),
        tests_passed: 0,
        tests_failed: 0,
        distilled_failure: None,
        sandboxed: req.verify_enabled,
        sandbox_backend: deps.sandbox.backend_name().into(),
    };
    let mut repair_diagnostic: Option<String> = None;
    let mut retries_used = 0u32;
    let mut syntax_error_count = 0u32;
    let mut succeeded = false;
    let mut budget_exceeded = false;
    let mut prompt_files_used: Vec<String> = Vec::new();
    let mut dynamically_expanded_files: Vec<String> = Vec::new();
    let mut expansions_used = 0u32;

    let mut attempt = 0u32;
    while attempt <= req.max_retries {
        deps.bus.wait_if_paused(&req.agent_id).await;
        if deps.bus.is_aborted() {
            break;
        }

        // Re-index & re-slice fresh from current worktree state (Stateless Bounded-Turn O(N) scaling!)
        let current_index = if attempt == 0 && expansions_used == 0 {
            repo_index.clone()
        } else {
            RepoIndex::build(&wt.path)?
        };
        let bundle = build_surgical_context(
            &wt.path,
            &current_index,
            &query_text,
            &target_files,
            &ranked_files,
            if attempt == 0 {
                repomap_block.clone()
            } else {
                // On stateless repair turns, omit RepoMap completely to save another ~500 tokens!
                String::new()
            },
            3600,
        )?;
        if attempt == 0 && expansions_used == 0 {
            prompt_files_used = bundle.editable_files.clone();
            prompt_files_used.extend(bundle.dependency_files.clone());
        }

        // Auto-select WholeFile format when creating a new file or rewriting a single small stub (<75 lines)
        let active_edit_format = if let Some(explicit_fmt) = req.edit_format_override {
            explicit_fmt
        } else if bundle.editable_files.len() == 1 {
            let single_p = wt.path.join(&bundle.editable_files[0]);
            let line_cnt = std::fs::read_to_string(&single_p)
                .map(|s| s.lines().count())
                .unwrap_or(0);
            if line_cnt <= 75 {
                EditFormatKind::WholeFile
            } else {
                edit_format
            }
        } else {
            edit_format
        };

        // Fetch path-scoped Dream rules strictly capped at <= 200 tokens
        let (dream_rules, _) = deps
            .ledger
            .select_scoped_rules_within_budget(
                &bundle.editable_files,
                DEFAULT_MAX_DREAM_RULE_TOKENS,
            )
            .unwrap_or_default();
        let dream_block = if dream_rules.is_empty() {
            String::new()
        } else {
            let mut s = String::from("LEARNED_REPO_RULES:\n");
            for r in &dream_rules {
                s.push_str(&format!("- {}\n", r.rule_text));
            }
            s
        };

        // Read locked test excerpt (from explicit Spec OR auto-discovered Read-Only locked test files)
        let auto_locked: Vec<String> = if !spec_locked.is_empty() {
            spec_locked.clone()
        } else if let Some(ref g) = tamper_guard {
            g.locked_relative_paths()
                .into_iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect()
        } else {
            Vec::new()
        };
        let locked_excerpt = read_compact_locked_tests(&wt.path, &auto_locked);
        let spec_task_block = build_green_coder_prompt(
            req.spec.as_ref(),
            &req.task_prompt,
            locked_excerpt.as_deref(),
            repair_diagnostic.as_deref(),
        );

        let sys_contract = system_contract_for(active_edit_format);
        let expanded_context_block = read_expanded_files(&wt.path, &dynamically_expanded_files);
        let combined_dep_sigs = if expanded_context_block.is_empty() {
            bundle.dependency_signatures_block.clone()
        } else {
            format!(
                "{}\n{}",
                bundle.dependency_signatures_block, expanded_context_block
            )
        };

        let breakdown = meter_prompt_breakdown(
            sys_contract,
            &dream_block,
            &bundle.repomap_block,
            &combined_dep_sigs,
            &bundle.editable_slices_block,
            &spec_task_block,
        );
        if attempt == 0 && expansions_used == 0 {
            first_breakdown = breakdown;
        }

        deps.bus.publish(SessionEvent::PreFlightMetered {
            agent_id: req.agent_id.clone(),
            turn_index: attempt,
            breakdown,
        });

        let effective_cap = deps
            .bus
            .effective_budget(&req.agent_id, req.max_input_token_budget);
        if breakdown.total_estimated_input() > effective_cap {
            budget_exceeded = true;
            deps.bus.publish(SessionEvent::AgentStageChanged {
                agent_id: req.agent_id.clone(),
                stage: AgentStage::Failed {
                    reason: format!(
                        "pre-flight input {} exceeds budget cap {}",
                        breakdown.total_estimated_input(),
                        effective_cap
                    ),
                },
            });
            break;
        }

        // Assemble user message from surgical blocks
        let mut user_content = String::new();
        if !dream_block.is_empty() {
            user_content.push_str(&dream_block);
            user_content.push('\n');
        }
        if !bundle.repomap_block.is_empty() {
            user_content.push_str("REPO_MAP:\n");
            user_content.push_str(&bundle.repomap_block);
            user_content.push('\n');
        }
        if !combined_dep_sigs.is_empty() {
            user_content.push_str(&combined_dep_sigs);
            user_content.push('\n');
        }
        if !bundle.editable_slices_block.is_empty() {
            user_content.push_str(&bundle.editable_slices_block);
            user_content.push('\n');
        }
        user_content.push_str(&spec_task_block);

        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: if attempt == 0 {
                AgentStage::Generating
            } else {
                retries_used = attempt;
                AgentStage::Repairing { attempt }
            },
        });

        let max_out = match thinking_mode {
            ThinkingMode::On => 6144,
            _ => 4096,
        };
        let gen_req = GenerateRequest {
            model: req.model_spec.clone(),
            messages: vec![
                ChatMessage::system(sys_contract),
                ChatMessage::user(user_content),
            ],
            temperature: profile.temperature,
            num_ctx: profile.default_num_ctx,
            max_output_tokens: Some(max_out),
            thinking: thinking_mode,
        };

        let bus_for_stream = deps.bus.clone();
        let agent_for_stream = req.agent_id.clone();
        let gen_resp = llm
            .stream_generate(
                gen_req,
                Box::new(move |chunk| match chunk {
                    StreamChunk::ThinkingDelta(d) => {
                        bus_for_stream.publish(SessionEvent::StreamThinking {
                            agent_id: agent_for_stream.clone(),
                            delta: d,
                        });
                    }
                    StreamChunk::ContentDelta(d) => {
                        bus_for_stream.publish(SessionEvent::StreamContent {
                            agent_id: agent_for_stream.clone(),
                            delta: d,
                        });
                    }
                    StreamChunk::Finished(_) => {}
                }),
            )
            .await?;

        let mut turn_usage = gen_resp.usage.clone();
        let stage_label = if attempt == 0 { "generate" } else { "repair" };

        // Check if the model requested on-demand AST/file expansion (`NEED_CONTEXT: <path>`)
        let requested_ctx = parse_need_context_directives(&gen_resp.content);
        if !requested_ctx.is_empty() && expansions_used < 2 {
            let mut added_any = false;
            for req_path in requested_ctx {
                if wt.path.join(&req_path).is_file()
                    && !dynamically_expanded_files.contains(&req_path)
                {
                    dynamically_expanded_files.push(req_path);
                    added_any = true;
                }
            }
            if added_any {
                expansions_used += 1;
                let _ = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    attempt,
                    "context-expand",
                    &breakdown,
                    &turn_usage,
                    &gen_resp.wire,
                );
                cumulative_usage.accumulate(&turn_usage);
                // Re-run stateless turn with newly pulled file WITHOUT consuming a failure retry!
                continue;
            }
        }

        // Parse plain-text edit blocks
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::ApplyingPatch,
        });

        let default_file = if bundle.editable_files.len() == 1 {
            Some(bundle.editable_files[0].as_str())
        } else {
            None
        };

        let ops = match parse_edits(&gen_resp.content, active_edit_format, default_file) {
            Ok(o) => o,
            Err(parse_err) => {
                let _ = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    attempt,
                    stage_label,
                    &breakdown,
                    &turn_usage,
                    &gen_resp.wire,
                );
                cumulative_usage.accumulate(&turn_usage);
                repair_diagnostic = Some(format!(
                    "Edit format parse error: {parse_err}. Emit valid {active_edit_format} blocks with file paths."
                ));
                last_verification.syntax_ok = false;
                last_verification.distilled_failure = repair_diagnostic.clone();
                attempt += 1;
                continue;
            }
        };

        let staged = match stage_operations_on_worktree(&wt.path, &ops) {
            Ok(s) => s,
            Err(apply_err) => {
                let _ = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    attempt,
                    stage_label,
                    &breakdown,
                    &turn_usage,
                    &gen_resp.wire,
                );
                cumulative_usage.accumulate(&turn_usage);
                repair_diagnostic = Some(format!(
                    "Patch anchor mismatch: {apply_err}. Ensure SEARCH lines match FILE content verbatim."
                ));
                last_verification.distilled_failure = repair_diagnostic.clone();
                attempt += 1;
                continue;
            }
        };

        // 0-ms Tree-sitter Syntax Gate BEFORE writing or invoking slow compiler tools!
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::CheckingSyntax,
        });

        let mut syntax_diags = Vec::new();
        for (rel, new_src) in &staged.modified_files {
            syntax_diags.extend(validate_file_syntax(rel, new_src));
        }

        if !syntax_diags.is_empty() {
            syntax_error_count += syntax_diags.len() as u32;
            let _ = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                attempt,
                stage_label,
                &breakdown,
                &turn_usage,
                &gen_resp.wire,
            );
            cumulative_usage.accumulate(&turn_usage);
            // Keep worktree untouched on AST syntax rejection so disk never holds broken syntax!
            let msg = syntax_diags
                .iter()
                .map(|d| d.to_compact_line())
                .collect::<Vec<_>>()
                .join("\n");
            repair_diagnostic = Some(msg.clone());
            last_verification.syntax_ok = false;
            last_verification.distilled_failure = Some(msg);
            attempt += 1;
            continue;
        }

        // Syntax is valid -> commit patched files to isolated worktree!
        commit_patch_set_to_disk(&wt.path, &staged)?;
        turn_usage.accepted_diff_tokens = count_tokens(&staged.unified_diff);
        let turn_rec = deps.ledger.record_turn(
            &req.session_id,
            &req.agent_id,
            attempt,
            stage_label,
            &breakdown,
            &turn_usage,
            &gen_resp.wire,
        )?;
        cumulative_usage.accumulate(&turn_usage);

        deps.bus.publish(SessionEvent::WireExchangeRecorded {
            agent_id: req.agent_id.clone(),
            turn_id: turn_rec.id,
            request_preview: gen_resp.wire.request_payload.chars().take(1200).collect(),
            response_preview: gen_resp.wire.response_payload.chars().take(1200).collect(),
            usage: turn_usage,
        });

        let wt_diff = deps.worktrees.diff_worktree(&wt)?;
        deps.bus.publish(SessionEvent::PatchUpdated {
            agent_id: req.agent_id.clone(),
            files_changed: wt_diff.changed_files.clone(),
            unified_diff: wt_diff.unified_diff.clone(),
        });

        // Verify tamper guard even if external command is disabled
        if let Some(ref guard) = tamper_guard
            && let Err(tamper_err) = guard.verify_untampered(&wt.path)
        {
            repair_diagnostic = Some(tamper_err.to_string());
            last_verification.tests_failed = 1;
            last_verification.distilled_failure = repair_diagnostic.clone();
            attempt += 1;
            continue;
        }

        // Run Kernel-Sandboxed Unit Tests / Compiler Check!
        if req.verify_enabled
            && let Some(ref cmd_str) = verify_cmd
        {
            deps.bus.publish(SessionEvent::AgentStageChanged {
                agent_id: req.agent_id.clone(),
                stage: AgentStage::RunningSandboxedTests,
            });
            let shared_cache: Option<PathBuf> = if cmd_str.contains("cargo ") {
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
            let ver = run_sandboxed_verification(
                deps.sandbox.as_ref(),
                &wt.path,
                cmd_str,
                tamper_guard.as_ref(),
                shared_cache,
                120,
            )
            .await?;
            last_verification = ver.clone();
            deps.bus.publish(SessionEvent::VerificationUpdated {
                agent_id: req.agent_id.clone(),
                summary: ver.clone(),
            });

            if ver.tests_failed > 0 || ver.distilled_failure.is_some() {
                repair_diagnostic = ver.distilled_failure;
                attempt += 1;
                continue;
            }
        } else {
            last_verification.syntax_ok = true;
            last_verification.distilled_failure = None;
        }

        succeeded = true;
        break;
    }

    let final_diff = deps.worktrees.diff_worktree(&wt)?;
    if succeeded && req.auto_apply_to_main {
        deps.worktrees.apply_worktree_to_repo(&wt)?;
    }

    let final_stage = if succeeded {
        AgentStage::Succeeded
    } else if budget_exceeded {
        AgentStage::Failed {
            reason: "token budget cap exceeded".into(),
        }
    } else {
        AgentStage::Failed {
            reason: last_verification
                .distilled_failure
                .clone()
                .unwrap_or_else(|| "verification failed".into()),
        }
    };
    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: final_stage,
    });

    // Record episodic trace for `chamfer-dreamd` offline consolidation & REM replay!
    let episode_id = Uuid::new_v4().to_string();
    let _ = deps.ledger.record_episode(&EpisodeRecord {
        id: episode_id.clone(),
        session_id: req.session_id.clone(),
        task_summary: query_text,
        base_commit: wt.base_commit.clone(),
        model: req.model_spec.clone(),
        edit_format,
        prompt_files: prompt_files_used,
        modified_files: final_diff.changed_files.clone(),
        retry_count: retries_used,
        syntax_errors: syntax_error_count,
        ut_passed: succeeded,
        total_tokens: cumulative_usage.total_tokens(),
        agent_diff: final_diff.unified_diff.clone(),
        user_correction_diff: None,
        consolidated: false,
        created_at: Utc::now().to_rfc3339(),
    });

    let exit_code = if succeeded {
        HeadlessExitCode::Green as i32
    } else if budget_exceeded {
        HeadlessExitCode::BudgetExceeded as i32
    } else {
        HeadlessExitCode::VerificationFailed as i32
    };

    let status_str = if succeeded {
        "passed"
    } else if budget_exceeded {
        "budget_exceeded"
    } else {
        "failed"
    };

    deps.bus.publish(SessionEvent::AgentFinished {
        agent_id: req.agent_id.clone(),
        succeeded,
        cumulative_usage: cumulative_usage.clone(),
        message: status_str.into(),
    });

    let (provider_name, model_short) = PricingRegistry::split_model_spec(&req.model_spec);
    let receipt = ExecutionReceipt {
        session_id: req.session_id,
        status: status_str.into(),
        exit_code,
        worktree_path: wt.path.to_string_lossy().into_owned(),
        branch: wt.branch.clone(),
        files_changed: final_diff.changed_files,
        diff_unified: final_diff.unified_diff,
        verification: last_verification,
        preflight_breakdown: first_breakdown,
        cost_usd: cumulative_usage.cost_usd,
        cloud_equiv_usd: cumulative_usage.cloud_equiv_usd,
        tokens: cumulative_usage,
        provider: provider_name,
        model: model_short,
        retries_used,
    };

    Ok(AgentPipelineResult {
        receipt,
        worktree: wt,
        episode_id,
    })
}

fn read_compact_locked_tests(worktree_root: &std::path::Path, locked_files: &[String]) -> Option<String> {
    let mut out = String::new();
    for rel in locked_files.iter().take(2) {
        let p = worktree_root.join(rel);
        if let Ok(txt) = std::fs::read_to_string(&p) {
            out.push_str(&format!("// {rel}\n"));
            let snippet: String = txt.lines().take(95).collect::<Vec<_>>().join("\n");
            out.push_str(&snippet);
            out.push('\n');
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

fn read_expanded_files(worktree_root: &std::path::Path, rel_paths: &[String]) -> String {
    let mut out = String::new();
    for rel in rel_paths {
        let p = worktree_root.join(rel);
        if let Ok(txt) = std::fs::read_to_string(&p) {
            out.push_str(&format!("// EXPANDED_CONTEXT ({rel}):\n"));
            let snippet: String = txt.lines().take(180).collect::<Vec<_>>().join("\n");
            out.push_str(&snippet);
            out.push('\n');
        }
    }
    out
}
