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
    commit_patch_set_to_disk, extract_public_interface_signatures, parse_edits,
    parse_need_context_directives, stage_operations_on_worktree, system_contract_for_turn,
    validate_file_syntax, verify_public_signatures_preserved,
};
use chamfer_sandbox::TestTamperGuard;
use chamfer_vcs::{WorktreeHandle, WorktreeManager};
use chamfer_verify::{build_green_coder_prompt, detect_verify_command, run_sandboxed_verification};
use chrono::Utc;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Clone)]
pub struct CascadeTier {
    pub model_spec: String,
    pub provider: Arc<dyn LlmProvider>,
}

impl std::fmt::Debug for CascadeTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CascadeTier")
            .field("model_spec", &self.model_spec)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct AgentRunRequest {
    pub session_id: String,
    pub agent_id: String,
    pub role: String,
    pub model_spec: String,
    /// Optional speculative escalation chain (e.g. `[qwen3.5:4b, qwen3.5:9b]`): Turn 0 runs tier 0,
    /// escalating seamlessly to tier `min(turn_idx, len-1)` on subsequent repair turns!
    pub cascade_chain: Vec<CascadeTier>,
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
    /// When true, reuses the agent window's existing worktree so follow-up prompts build on prior edits.
    pub reuse_existing_worktree: bool,
    /// Enables conversational/greeting handling and non-failing prose fallback for interactive CLI/TUI sessions.
    pub interactive_chat_enabled: bool,
    /// Automatically spawns detached `chamfer-dreamd --once` after accumulating N unconsolidated episodes.
    pub auto_dream_threshold: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptExecutionKind {
    InstantGreetingOrHelp,
    FolderInquiry,
    CodeEdit,
}

impl Default for AgentRunRequest {
    fn default() -> Self {
        Self {
            session_id: format!("s-{}", &Uuid::new_v4().to_string()[..8]),
            agent_id: "coder-1".into(),
            role: "Surgical Coder".into(),
            model_spec: "ollama/qwen3.5:9b".into(),
            cascade_chain: Vec::new(),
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
            reuse_existing_worktree: false,
            interactive_chat_enabled: false,
            auto_dream_threshold: Some(5),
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
    pub response_text: Option<String>,
}

/// Executes Chamfer's zero-tool-schema, stateless bounded-context code-generation loop
/// inside an isolated Git worktree with 0-ms Tree-sitter syntax gating & OS-sandboxed UT verification
/// (or runs grounded local folder inspection/Q&A when the prompt asks a read-only repository question).
pub async fn run_single_agent_pipeline(
    deps: &RuntimeDeps,
    llm: Arc<dyn LlmProvider>,
    req: AgentRunRequest,
) -> Result<AgentPipelineResult> {
    match classify_prompt_intent(&req) {
        PromptExecutionKind::InstantGreetingOrHelp => {
            return run_instant_greeting_pipeline(deps, req);
        }
        PromptExecutionKind::FolderInquiry => {
            return run_folder_inquiry_pipeline(deps, llm, req).await;
        }
        PromptExecutionKind::CodeEdit => {}
    }

    let wt = deps.worktrees.open_or_create_worktree(
        &req.session_id,
        &req.agent_id,
        req.base_ref.as_deref(),
        req.reuse_existing_worktree,
    )?;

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
    let (mut ranked_files, mut repomap_block) =
        repo_index.rank_and_render_repomap(&query_text, &target_files, &priors, 550);

    let mut cumulative_usage = TokenUsage::default();

    // Zero-Tool Micro-Localization Pass for Large Unpinned Repositories (>40 indexed files, e.g. SWE-bench):
    // Picks 1-2 exact production target files from Top-18 PageRank candidates in ~500 tokens (<1s) before slicing!
    if target_files.is_empty() && repo_index.files.len() > 40 {
        let menu = repo_index.render_localization_candidates(&query_text, &ranked_files, 18);
        if !menu.is_empty() {
            let loc_req = GenerateRequest {
                model: req.model_spec.clone(),
                messages: vec![
                    ChatMessage::system(
                        "You are Chamfer's fault localizer. Pick the 1 to 2 source files most likely needing edits. Output ONLY: TARGET_FILES: <path1>, <path2>",
                    ),
                    ChatMessage::user(format!(
                        "ISSUE:\n{}\n\nCANDIDATE_FILES:\n{menu}",
                        query_text.chars().take(1800).collect::<String>()
                    )),
                ],
                temperature: 0.0,
                num_ctx: profile.default_num_ctx,
                max_output_tokens: Some(96),
                thinking: ThinkingMode::Off,
            };
            if let Ok(loc_resp) = llm.generate(loc_req).await {
                let _ = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    0,
                    "localize",
                    &TokenBreakdown::default(),
                    &loc_resp.usage,
                    &loc_resp.wire,
                );
                cumulative_usage.accumulate(&loc_resp.usage);
                let picked = repo_index.parse_localized_targets(&loc_resp.content, 2);
                if !picked.is_empty() {
                    target_files = picked;
                    (ranked_files, repomap_block) = repo_index.rank_and_render_repomap(
                        &query_text,
                        &target_files,
                        &priors,
                        550,
                    );
                }
            }
        }
    }

    // Snapshot starter public signatures if SpecContract enforces public_signatures (0-ms InterfaceSignatureGuard!)
    let mut locked_interface_sigs: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    if req
        .spec
        .as_ref()
        .is_some_and(|s| !s.public_signatures.is_empty())
    {
        for rel in &target_files {
            if let Ok(starter_src) = std::fs::read_to_string(wt.path.join(rel)) {
                let sigs = extract_public_interface_signatures(rel, &starter_src);
                if !sigs.is_empty() {
                    locked_interface_sigs.insert(rel.clone(), sigs);
                }
            }
        }
    }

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

    // Separate cheap compiler/syntax/format repairs from functional test-assertion retries,
    // while tracking the highest-scoring worktree snapshot `(compiled_ok, tests_passed, -tests_failed)`!
    let mut func_attempt = 0u32;
    let mut compile_repairs_used = 0u32;
    let max_compile_repairs = if req.max_retries > 0 { 1u32 } else { 0u32 };
    let max_total_turns = req.max_retries + max_compile_repairs + 1;
    let mut turn_idx = 0u32;
    let mut initial_file_states: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut best_snapshot: Option<BestWorktreeSnapshot> = None;
    let mut restored_to_best_on_exit = false;
    let mut prev_zero_pass_compile_fp: Option<String> = None;

    let mut last_model_spec_used = req.model_spec.clone();

    deps.bus.clear_agent_cancelled(&req.agent_id);
    while func_attempt <= req.max_retries && turn_idx < max_total_turns {
        deps.bus.wait_if_paused(&req.agent_id).await;
        if deps.bus.is_aborted() || deps.bus.is_agent_cancelled(&req.agent_id) {
            break;
        }

        // Resolve active model & provider for this turn (supporting speculative `--cascade` escalation!)
        let (turn_model_spec, turn_llm): (String, Arc<dyn LlmProvider>) =
            if !req.cascade_chain.is_empty() {
                let tier = &req.cascade_chain[(turn_idx as usize).min(req.cascade_chain.len() - 1)];
                (tier.model_spec.clone(), tier.provider.clone())
            } else {
                (req.model_spec.clone(), llm.clone())
            };
        last_model_spec_used = turn_model_spec.clone();
        let mut turn_profile = deps.pricing.profile_for(&turn_model_spec);
        if let Ok(Some(learned)) = deps.ledger.get_learned_model_profile(&turn_model_spec) {
            turn_profile.preferred_edit_format = learned.preferred_edit_format;
            turn_profile.temperature = learned.temperature;
            turn_profile.default_num_ctx = learned.num_ctx;
        }
        let turn_thinking_default = turn_profile.default_thinking_mode();

        // Re-index & re-slice fresh from current worktree state (Stateless Bounded-Turn O(N) scaling!)
        let current_index = if turn_idx == 0 && expansions_used == 0 {
            repo_index.clone()
        } else {
            RepoIndex::build(&wt.path)?
        };
        let mut bundle = build_surgical_context(
            &wt.path,
            &current_index,
            &query_text,
            &target_files,
            &ranked_files,
            if turn_idx == 0 {
                repomap_block.clone()
            } else {
                // On stateless repair turns, omit RepoMap completely to save another ~500 tokens!
                String::new()
            },
            3600,
        )?;
        if turn_idx == 0 && expansions_used == 0 {
            prompt_files_used = bundle.editable_files.clone();
            prompt_files_used.extend(bundle.dependency_files.clone());
        }

        // Auto-select WholeFile format ONLY on Turn 0 stubs (<=75 lines) or tiny empty stubs (<=22 lines);
        // on repair turns (`turn_idx >= 1`) with >22 lines on disk, force surgical `SearchReplace` (~10x fewer output tokens!)
        let active_edit_format = if let Some(explicit_fmt) = req.edit_format_override {
            explicit_fmt
        } else if bundle.editable_files.is_empty() && turn_idx == 0 {
            EditFormatKind::WholeFile
        } else if bundle.editable_files.len() == 1 {
            let single_p = wt.path.join(&bundle.editable_files[0]);
            let line_cnt = std::fs::read_to_string(&single_p)
                .map(|s| s.lines().count())
                .unwrap_or(0);
            let whole_file_ceiling = if turn_idx == 0 { 75 } else { 22 };
            if line_cnt <= whole_file_ceiling {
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

        // Extract full-file imports/exports + representative assertions across matched Read-Only locked tests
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
        let locked_excerpt = extract_locked_test_contract_summary(
            &wt.path,
            &auto_locked,
            &bundle.editable_files,
            !spec_locked.is_empty(),
        );
        let spec_task_block = build_green_coder_prompt(
            req.spec.as_ref(),
            &req.task_prompt,
            locked_excerpt.as_deref(),
            repair_diagnostic.as_deref(),
        );

        let allow_need_context = !current_index.files.is_empty()
            && req.explicit_files.is_empty()
            && expansions_used == 0
            && turn_idx == 0;
        let sys_contract_owned = system_contract_for_turn(active_edit_format, allow_need_context);
        let sys_contract = sys_contract_owned.as_str();
        let expanded_context_block = read_expanded_files(&wt.path, &dynamically_expanded_files);
        let mut combined_dep_sigs = if expanded_context_block.is_empty() {
            bundle.dependency_signatures_block.clone()
        } else {
            format!(
                "{}\n{}",
                bundle.dependency_signatures_block, expanded_context_block
            )
        };

        let effective_cap = deps
            .bus
            .effective_budget(&req.agent_id, req.max_input_token_budget);
        let mut breakdown = meter_prompt_breakdown(
            sys_contract,
            &dream_block,
            &bundle.repomap_block,
            &combined_dep_sigs,
            &bundle.editable_slices_block,
            &spec_task_block,
        );

        // Dynamic Auto-Shrink Safety Valve: if a huge 3,000-line file pushed pre-flight tokens over cap,
        // re-slice automatically with a tighter AST span budget before ever failing `budget_exceeded`!
        if breakdown.total_estimated_input() > effective_cap {
            let tight_slice_cap = (effective_cap / 3).clamp(800, 1800);
            bundle = build_surgical_context(
                &wt.path,
                &current_index,
                &query_text,
                &target_files,
                &ranked_files,
                String::new(),
                tight_slice_cap,
            )?;
            combined_dep_sigs = bundle.dependency_signatures_block.clone();
            breakdown = meter_prompt_breakdown(
                sys_contract,
                &dream_block,
                &bundle.repomap_block,
                &combined_dep_sigs,
                &bundle.editable_slices_block,
                &spec_task_block,
            );
        }

        if turn_idx == 0 && expansions_used == 0 {
            first_breakdown = breakdown;
        }

        deps.bus.publish(SessionEvent::PreFlightMetered {
            agent_id: req.agent_id.clone(),
            turn_index: turn_idx,
            breakdown,
        });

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
        } else if !current_index.workspace_files.is_empty() {
            user_content.push_str("WORKSPACE_FILES:\n");
            for (rel, lines) in current_index.workspace_files.iter().take(60) {
                user_content.push_str(&format!("  {rel} ({lines} lines)\n"));
            }
            user_content.push('\n');
        }
        if !combined_dep_sigs.is_empty() {
            user_content.push_str(&combined_dep_sigs);
            user_content.push('\n');
        }
        if !bundle.editable_slices_block.is_empty() {
            user_content.push_str(&bundle.editable_slices_block);
            user_content.push('\n');
        } else if !current_index.manifest_files.is_empty() && turn_idx == 0 {
            for m_rel in current_index.manifest_files.iter().take(2) {
                if let Ok(src) = std::fs::read_to_string(wt.path.join(m_rel)) {
                    let snippet: String = src.lines().take(90).collect::<Vec<_>>().join("\n");
                    user_content.push_str(&format!("FILE: {m_rel}\n```\n{snippet}\n```\n"));
                }
            }
        }
        user_content.push_str(&spec_task_block);

        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: if turn_idx == 0 {
                AgentStage::Generating
            } else {
                retries_used = turn_idx;
                AgentStage::Repairing { attempt: turn_idx }
            },
        });

        // Selective Functional-Only Thinking: Turn 0 and compiler/syntax/signature repairs run at 1-pass `think: false` speed;
        // ONLY when code already compiled cleanly and failed a functional unit-test assertion do we enable the <=448-token scratchpad!
        let is_functional_assertion_repair = turn_idx >= 1
            && turn_profile.supports_thinking
            && last_verification.syntax_ok
            && !is_compile_or_import_failure(&last_verification);
        let active_thinking = if let Some(explicit) = req.thinking_override {
            explicit
        } else if is_functional_assertion_repair {
            ThinkingMode::On
        } else {
            turn_thinking_default
        };
        let max_out = if turn_idx >= 1 && active_edit_format == EditFormatKind::SearchReplace {
            1280
        } else {
            2304
        };
        let needed_ctx = breakdown
            .total_estimated_input()
            .saturating_add(max_out)
            .saturating_add(512);
        let safe_num_ctx = if needed_ctx <= turn_profile.default_num_ctx {
            turn_profile.default_num_ctx
        } else {
            needed_ctx.next_power_of_two().clamp(8192, 32768)
        };
        let gen_req = GenerateRequest {
            model: turn_model_spec,
            messages: vec![
                ChatMessage::system(sys_contract),
                ChatMessage::user(user_content),
            ],
            temperature: turn_profile.temperature,
            num_ctx: safe_num_ctx,
            max_output_tokens: Some(max_out),
            thinking: active_thinking,
        };

        let bus_for_stream = deps.bus.clone();
        let agent_for_stream = req.agent_id.clone();
        let gen_resp = turn_llm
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
        let stage_label = if turn_idx == 0 { "generate" } else { "repair" };

        // Check if the model requested on-demand AST/file expansion (`NEED_CONTEXT: <path>`) — strictly capped at 1 expansion!
        let requested_ctx = parse_need_context_directives(&gen_resp.content);
        if !requested_ctx.is_empty() {
            if expansions_used < 1 {
                let mut added_any = false;
                for req_path in requested_ctx {
                    if wt.path.join(&req_path).is_file()
                        && !dynamically_expanded_files.contains(&req_path)
                    {
                        dynamically_expanded_files.push(req_path);
                        added_any = true;
                    }
                }
                expansions_used += 1;
                if added_any {
                    let _ = deps.ledger.record_turn(
                        &req.session_id,
                        &req.agent_id,
                        turn_idx,
                        "context-expand",
                        &breakdown,
                        &turn_usage,
                        &gen_resp.wire,
                    );
                    cumulative_usage.accumulate(&turn_usage);
                    // Re-run stateless turn with newly pulled file (and `NEED_CONTEXT` now disabled!) without consuming a retry!
                    continue;
                }
            }
            // Model emitted `NEED_CONTEXT` after expansion limit or for an invalid/already-loaded path:
            // immediately redirect to code generation without burning a functional retry!
            let _ = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                turn_idx,
                stage_label,
                &breakdown,
                &turn_usage,
                &gen_resp.wire,
            );
            cumulative_usage.accumulate(&turn_usage);
            expansions_used = expansions_used.max(1);
            repair_diagnostic = Some(
                "Context expansion budget reached—all relevant code is already shown above. Do NOT emit NEED_CONTEXT; emit the plain-text file edit block now.".into(),
            );
            last_verification.syntax_ok = false;
            last_verification.distilled_failure = repair_diagnostic.clone();
            advance_repair_counters(
                true,
                &mut compile_repairs_used,
                max_compile_repairs,
                &mut func_attempt,
                &mut turn_idx,
            );
            continue;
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

        let staged = match parse_and_stage_with_editable_inference(
            &wt.path,
            &gen_resp.content,
            active_edit_format,
            default_file,
            &bundle.editable_files,
            &current_index,
        ) {
            Ok(s) => s,
            Err((is_parse_err, err_msg)) => {
                let turn_rec = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    turn_idx,
                    stage_label,
                    &breakdown,
                    &turn_usage,
                    &gen_resp.wire,
                );
                cumulative_usage.accumulate(&turn_usage);

                // Interactive Safety Net: if the user typed an ambiguous/conversational message and on Turn 0
                // the model responded in clean prose rather than emitting broken patch markers, succeed cleanly
                // as an answered message instead of failing in red!
                if req.interactive_chat_enabled
                    && turn_idx == 0
                    && is_parse_err
                    && !gen_resp.content.trim().is_empty()
                    && !looks_like_attempted_patch(&gen_resp.content)
                {
                    if let Ok(rec) = turn_rec {
                        deps.bus.publish(SessionEvent::WireExchangeRecorded {
                            agent_id: req.agent_id.clone(),
                            turn_id: rec.id,
                            request_preview: gen_resp
                                .wire
                                .request_payload
                                .chars()
                                .take(1200)
                                .collect(),
                            response_preview: gen_resp
                                .wire
                                .response_payload
                                .chars()
                                .take(1200)
                                .collect(),
                            usage: turn_usage,
                        });
                    }
                    let note = "\n\n(No files were modified — describe the concrete code change or @file when you want me to edit code.)";
                    deps.bus.publish(SessionEvent::StreamContent {
                        agent_id: req.agent_id.clone(),
                        delta: note.into(),
                    });
                    deps.bus.publish(SessionEvent::AgentStageChanged {
                        agent_id: req.agent_id.clone(),
                        stage: AgentStage::Succeeded,
                    });
                    deps.bus.publish(SessionEvent::AgentFinished {
                        agent_id: req.agent_id.clone(),
                        succeeded: true,
                        cumulative_usage: cumulative_usage.clone(),
                        message: "answered".into(),
                    });
                    let (provider_name, model_short) =
                        PricingRegistry::split_model_spec(&last_model_spec_used);
                    let receipt = ExecutionReceipt {
                        session_id: req.session_id,
                        status: "answered".into(),
                        exit_code: HeadlessExitCode::Green as i32,
                        worktree_path: wt.path.to_string_lossy().into_owned(),
                        branch: wt.branch.clone(),
                        files_changed: Vec::new(),
                        diff_unified: String::new(),
                        verification: VerificationSummary {
                            syntax_ok: true,
                            command_executed: None,
                            tests_passed: 0,
                            tests_failed: 0,
                            distilled_failure: None,
                            sandboxed: false,
                            sandbox_backend: "conversational-reply".into(),
                        },
                        preflight_breakdown: breakdown,
                        cost_usd: cumulative_usage.cost_usd,
                        cloud_equiv_usd: cumulative_usage.cloud_equiv_usd,
                        tokens: cumulative_usage,
                        provider: provider_name,
                        model: model_short,
                        retries_used: 0,
                    };
                    return Ok(AgentPipelineResult {
                        receipt,
                        worktree: wt,
                        episode_id: Uuid::new_v4().to_string(),
                        response_text: Some(format!("{}{note}", gen_resp.content)),
                    });
                }

                if is_parse_err {
                    repair_diagnostic = Some(format!(
                        "Edit format parse error: {err_msg}. Emit valid {active_edit_format} blocks with exact relative file paths."
                    ));
                    last_verification.syntax_ok = false;
                } else {
                    repair_diagnostic = Some(format!(
                        "Patch anchor mismatch: {err_msg}. Ensure SEARCH lines match FILE content verbatim (do not include omitted middle lines without matching code)."
                    ));
                }
                last_verification.distilled_failure = repair_diagnostic.clone();
                advance_repair_counters(
                    true,
                    &mut compile_repairs_used,
                    max_compile_repairs,
                    &mut func_attempt,
                    &mut turn_idx,
                );
                continue;
            }
        };

        // 0-ms Tree-sitter Syntax Gate + Public Interface Signature Guard BEFORE writing or invoking slow compiler tools!
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::CheckingSyntax,
        });

        let mut syntax_diags = Vec::new();
        let mut sig_violations = Vec::new();
        for (rel, new_src) in &staged.modified_files {
            let candidate_diags = validate_file_syntax(rel, new_src);
            if !candidate_diags.is_empty() {
                let baseline_err_count = std::fs::read_to_string(wt.path.join(rel))
                    .map(|orig| validate_file_syntax(rel, &orig).len())
                    .unwrap_or(0);
                // If baseline file had 0 errors, strictly enforce 0 errors; if baseline file already had
                // Tree-sitter grammar quirks (e.g. newer language syntax in untouched regions), reject only regressions.
                if baseline_err_count == 0 || candidate_diags.len() > baseline_err_count {
                    syntax_diags.extend(candidate_diags);
                }
            }
            if let Some(expected_sigs) = locked_interface_sigs.get(rel) {
                sig_violations.extend(verify_public_signatures_preserved(
                    rel,
                    expected_sigs,
                    new_src,
                ));
            }
        }

        if !syntax_diags.is_empty() || !sig_violations.is_empty() {
            syntax_error_count += (syntax_diags.len() + sig_violations.len()) as u32;
            let _ = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                turn_idx,
                stage_label,
                &breakdown,
                &turn_usage,
                &gen_resp.wire,
            );
            cumulative_usage.accumulate(&turn_usage);
            // Keep worktree untouched on AST syntax or signature rejection so disk never holds broken code!
            let mut lines: Vec<String> = syntax_diags.iter().map(|d| d.to_compact_line()).collect();
            lines.extend(sig_violations);
            let msg = lines.join("\n");
            repair_diagnostic = Some(msg.clone());
            last_verification.syntax_ok = false;
            last_verification.distilled_failure = Some(msg);
            advance_repair_counters(
                true,
                &mut compile_repairs_used,
                max_compile_repairs,
                &mut func_attempt,
                &mut turn_idx,
            );
            continue;
        }

        // Record baseline starter contents for any newly touched file before modifying worktree disk
        for rel in staged.modified_files.keys() {
            initial_file_states
                .entry(rel.clone())
                .or_insert_with(|| std::fs::read_to_string(wt.path.join(rel)).ok());
        }

        // Syntax & public signatures are valid -> commit patched files to isolated worktree!
        commit_patch_set_to_disk(&wt.path, &staged)?;
        restored_to_best_on_exit = false;
        turn_usage.accepted_diff_tokens = count_tokens(&staged.unified_diff);
        let turn_rec = deps.ledger.record_turn(
            &req.session_id,
            &req.agent_id,
            turn_idx,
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
        // Non-Empty Diff Gate: prevent false-green 0-diff exits when pre-existing PASS_TO_PASS tests pass on unmodified code!
        if wt_diff.changed_files.is_empty() || wt_diff.unified_diff.trim().is_empty() {
            repair_diagnostic = Some(
                "Edit produced zero net diff against the repository. Emit a concrete source modification resolving the task.".into(),
            );
            last_verification.syntax_ok = false;
            last_verification.distilled_failure = repair_diagnostic.clone();
            advance_repair_counters(
                true,
                &mut compile_repairs_used,
                max_compile_repairs,
                &mut func_attempt,
                &mut turn_idx,
            );
            continue;
        }
        deps.bus.publish(SessionEvent::PatchUpdated {
            agent_id: req.agent_id.clone(),
            files_changed: wt_diff.changed_files.clone(),
            unified_diff: wt_diff.unified_diff.clone(),
        });

        // Verify tamper guard even if external command is disabled; if violated, roll back immediately!
        if let Some(ref guard) = tamper_guard
            && let Err(tamper_err) = guard.verify_untampered(&wt.path)
        {
            restore_worktree_snapshot(
                &wt.path,
                &initial_file_states,
                best_snapshot.as_ref().map(|b| &b.files),
            );
            restored_to_best_on_exit = best_snapshot.is_some();
            repair_diagnostic = Some(tamper_err.to_string());
            last_verification.tests_failed = 1;
            last_verification.distilled_failure = repair_diagnostic.clone();
            advance_repair_counters(
                true,
                &mut compile_repairs_used,
                max_compile_repairs,
                &mut func_attempt,
                &mut turn_idx,
            );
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
            let pre_verify_untracked = deps.worktrees.list_untracked_files(&wt);
            let ver = run_sandboxed_verification(
                deps.sandbox.as_ref(),
                &wt.path,
                cmd_str,
                tamper_guard.as_ref(),
                shared_cache,
                120,
            )
            .await?;
            // Clean up any ephemeral untracked runtime files created by the test runner itself (e.g. `.sqlite3` test DBs)
            for post_rel in deps.worktrees.list_untracked_files(&wt) {
                if !pre_verify_untracked.contains(&post_rel) {
                    let _ = std::fs::remove_file(wt.path.join(&post_rel));
                }
            }
            last_verification = ver.clone();
            deps.bus.publish(SessionEvent::VerificationUpdated {
                agent_id: req.agent_id.clone(),
                summary: ver.clone(),
            });

            if ver.tests_failed > 0 || ver.distilled_failure.is_some() {
                let is_compile_err = is_compile_or_import_failure(&ver);
                let score = (
                    !is_compile_err,
                    ver.tests_passed,
                    -(ver.tests_failed as i64),
                );
                let mut diag_msg = ver.distilled_failure.clone().unwrap_or_default();

                // Early Compiler-Stall Stop: if two consecutive verified turns fail to compile with 0 tests passing
                // and produce the exact same compiler error fingerprint, stop immediately instead of burning futile decode minutes!
                let cur_compile_fp = if is_compile_err && ver.tests_passed == 0 {
                    Some(compile_error_fingerprint(&diag_msg))
                } else {
                    None
                };
                let stalled_on_same_compile_err = cur_compile_fp.is_some()
                    && cur_compile_fp.as_deref() != Some("")
                    && cur_compile_fp == prev_zero_pass_compile_fp;
                prev_zero_pass_compile_fp = cur_compile_fp;

                match best_snapshot {
                    None => {
                        let snap = capture_worktree_snapshot(&wt.path, &initial_file_states);
                        best_snapshot = Some(BestWorktreeSnapshot {
                            score,
                            files: snap,
                            verification: ver,
                        });
                    }
                    Some(ref best) => {
                        if score >= best.score {
                            let snap = capture_worktree_snapshot(&wt.path, &initial_file_states);
                            best_snapshot = Some(BestWorktreeSnapshot {
                                score,
                                files: snap,
                                verification: ver,
                            });
                        } else {
                            // Candidate regressed vs. earlier snapshot (e.g. 9/10 passed -> broken compile or 6/10 passed):
                            // restore the best worktree snapshot so the next repair turn starts cleanly without cascading regressions!
                            restore_worktree_snapshot(
                                &wt.path,
                                &initial_file_states,
                                Some(&best.files),
                            );
                            restored_to_best_on_exit = true;
                            diag_msg.push_str(&format!(
                                "\n(Note: candidate regressed vs best snapshot [{} passed, {} failed]; worktree restored to best snapshot.)",
                                best.score.1,
                                -best.score.2
                            ));
                        }
                    }
                }

                repair_diagnostic = Some(diag_msg);
                if stalled_on_same_compile_err {
                    break;
                }
                advance_repair_counters(
                    is_compile_err,
                    &mut compile_repairs_used,
                    max_compile_repairs,
                    &mut func_attempt,
                    &mut turn_idx,
                );
                continue;
            }
        } else {
            last_verification.syntax_ok = true;
            last_verification.distilled_failure = None;
        }

        succeeded = true;
        break;
    }

    if !succeeded
        && restored_to_best_on_exit
        && let Some(ref best) = best_snapshot
    {
        last_verification = best.verification.clone();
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
        model: last_model_spec_used.clone(),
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

    maybe_spawn_auto_dream_daemon(deps, req.auto_dream_threshold, &last_model_spec_used);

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

    let (provider_name, model_short) = PricingRegistry::split_model_spec(&last_model_spec_used);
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
        response_text: None,
    })
}

pub fn is_folder_inquiry_prompt(req: &AgentRunRequest) -> bool {
    matches!(
        classify_prompt_intent(req),
        PromptExecutionKind::InstantGreetingOrHelp | PromptExecutionKind::FolderInquiry
    )
}

pub fn classify_prompt_intent(req: &AgentRunRequest) -> PromptExecutionKind {
    if req.spec.is_some()
        || req.edit_format_override.is_some()
        || (!req.interactive_chat_enabled
            && std::env::var("CHAMFER_DISABLE_AUTO_DREAM").as_deref() == Ok("1"))
    {
        return PromptExecutionKind::CodeEdit;
    }
    let trimmed = req.task_prompt.trim();
    if trimmed.is_empty() {
        return PromptExecutionKind::CodeEdit;
    }
    let lower_trim = trimmed.to_ascii_lowercase();
    if matches!(lower_trim.as_str(), "/help" | "help" | "?") {
        return PromptExecutionKind::InstantGreetingOrHelp;
    }
    for prefix in [
        "/ask ",
        "/explain ",
        "/check ",
        "/summary",
        "/overview",
        "/chat ",
    ] {
        if lower_trim.starts_with(prefix) {
            return PromptExecutionKind::FolderInquiry;
        }
    }

    // Normalize punctuation into clean words for word-boundary checks
    let clean_words: Vec<String> = lower_trim
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .filter(|w| !w.is_empty())
        .map(ToString::to_string)
        .collect();
    let normalized = clean_words.join(" ");

    // 1) Instant `<2 ms`, `0`-token response for casual greetings & conversational acknowledgements
    if req.explicit_files.is_empty() && clean_words.len() <= 5 {
        const GREETINGS: &[&str] = &[
            "hello",
            "hi",
            "hey",
            "hola",
            "yo",
            "sup",
            "greetings",
            "good morning",
            "good afternoon",
            "good evening",
            "hi there",
            "hello there",
            "hey there",
            "hi chamfer",
            "hello chamfer",
            "hey chamfer",
            "thanks",
            "thank you",
            "thx",
            "ok",
            "okay",
            "cool",
            "nice",
            "great",
            "awesome",
            "ping",
            "are you there",
            "who are you",
            "what can you do",
        ];
        if GREETINGS.contains(&normalized.as_str()) {
            return PromptExecutionKind::InstantGreetingOrHelp;
        }
    }

    // 2) Interrogative question openers ALWAYS route to Q&A (even if the question mentions words like
    //    `add`, `update`, or `delete`, e.g. "How do I add a route?" or "Where do we update prices?")!
    const QUESTION_OPENERS: &[&str] = &[
        "what ",
        "what's ",
        "whats ",
        "why ",
        "where ",
        "when ",
        "which ",
        "who ",
        "whose ",
        "explain",
        "describe",
        "summarize",
        "tell me",
        "show me",
        "walk me through",
        "can you check",
        "could you check",
        "can you explain",
        "could you explain",
        "can you tell",
        "could you tell",
        "can you show",
        "could you show",
        "can you describe",
        "can you summarize",
        "do you ",
        "do we ",
        "does this ",
        "does it ",
        "does the ",
        "is there ",
        "is this ",
        "is it ",
        "are there ",
        "are we ",
    ];
    if QUESTION_OPENERS.iter().any(|op| lower_trim.starts_with(op))
        || (lower_trim.starts_with("how ") && !lower_trim.starts_with("how about "))
    {
        return PromptExecutionKind::FolderInquiry;
    }

    let has_edit_verb = has_code_edit_verb(&clean_words);

    // 3) Prompts ending with `?`: treat as Q&A unless phrased as a polite edit request ("Can you fix ...?")
    if trimmed.ends_with('?') {
        let polite_edit_request = (lower_trim.starts_with("can you ")
            || lower_trim.starts_with("could you ")
            || lower_trim.starts_with("would you ")
            || lower_trim.starts_with("will you ")
            || lower_trim.starts_with("please "))
            && has_edit_verb;
        if !polite_edit_request {
            return PromptExecutionKind::FolderInquiry;
        }
    }

    // 4) Read-only analysis phrases without direct mutation verbs
    let padded = format!(" {lower_trim} ");
    let inquiry_markers = [
        "what does ",
        "what is ",
        "what are ",
        "check what ",
        "summary of",
        "overview",
        "how does ",
        "how do ",
        "how is ",
        "where is ",
        "where are ",
        "which file",
        "analyze",
        "understand",
        "inspect",
        "review ",
        "audit ",
    ];
    if !has_edit_verb && inquiry_markers.iter().any(|m| padded.contains(m)) {
        return PromptExecutionKind::FolderInquiry;
    }

    // 5) In interactive mode, if the prompt contains NO code-editing verbs at all (e.g. "Hello friend",
    //    "architecture details", "thoughts on this repo"), answer conversationally instead of failing codegen!
    if req.interactive_chat_enabled && !has_edit_verb {
        return PromptExecutionKind::FolderInquiry;
    }

    PromptExecutionKind::CodeEdit
}

fn has_code_edit_verb(words: &[String]) -> bool {
    const EDIT_VERBS: &[&str] = &[
        "fix",
        "fixes",
        "add",
        "implement",
        "create",
        "write",
        "refactor",
        "update",
        "modify",
        "change",
        "remove",
        "delete",
        "replace",
        "rename",
        "migrate",
        "port",
        "convert",
        "bump",
        "patch",
        "edit",
        "rewrite",
        "optimize",
        "simplify",
        "extract",
        "inline",
        "deduplicate",
        "wire",
        "expose",
        "enforce",
        "upgrade",
        "downgrade",
        "scaffold",
        "generate",
        "build",
        "clean",
        "format",
        "move",
        "split",
        "merge",
        "handle",
        "support",
        "enable",
        "disable",
        "prevent",
        "allow",
        "configure",
    ];
    words.iter().any(|w| EDIT_VERBS.contains(&w.as_str()))
}

fn looks_like_attempted_patch(output: &str) -> bool {
    output.contains("<<<<<<<")
        || output.contains("=======")
        || output.contains(">>>>>>>")
        || output.contains("@@ -")
        || output.lines().any(|l| {
            let t = l.trim();
            t.starts_with("FILE:") || t.starts_with("--- a/") || t.starts_with("+++ b/")
        })
}

fn run_instant_greeting_pipeline(
    deps: &RuntimeDeps,
    req: AgentRunRequest,
) -> Result<AgentPipelineResult> {
    let repo_root = deps.worktrees.repo_root().to_path_buf();
    let folder_name = repo_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("workspace");
    let (file_count, sample_file) = RepoIndex::build(&repo_root)
        .map(|idx| {
            let count = idx.workspace_files.len();
            let sample = idx
                .files
                .keys()
                .next()
                .cloned()
                .or_else(|| idx.workspace_files.first().map(|(p, _)| p.clone()))
                .unwrap_or_else(|| "src/main.rs".into());
            (count, sample)
        })
        .unwrap_or((0, "src/main.rs".into()));

    deps.bus.publish(SessionEvent::AgentSpawned {
        agent_id: req.agent_id.clone(),
        role: req.role.clone(),
        model: req.model_spec.clone(),
        worktree_path: repo_root.to_string_lossy().into_owned(),
        branch: "read-only".into(),
        token_budget: req.max_input_token_budget,
    });

    let reply = format!(
        "Hi! I'm Chamfer (`{}`), active in `{}` ({} indexed project files).\n\n\
You can ask questions about this folder or give coding instructions directly:\n\
  • Ask questions       : \"What does this repository do?\", \"How does `{sample_file}` work?\"\n\
  • Edit or add code    : \"Add input validation to @{sample_file}\", \"Fix failing tests\"\n\
  • Parallel subagents  : Give a multi-file goal (or `/swarm <goal>`) and `main` will spin up & merge subagents\n\
  • Models & windows    : `/model` (live Ollama & Cloud picker), `[+ New Task]` / `Ctrl+N`, `/quit`\n",
        req.model_spec, folder_name, file_count
    );

    let usage = TokenUsage::default();
    let breakdown = TokenBreakdown::default();
    deps.bus.publish(SessionEvent::PreFlightMetered {
        agent_id: req.agent_id.clone(),
        turn_index: 0,
        breakdown,
    });
    deps.bus.publish(SessionEvent::StreamContent {
        agent_id: req.agent_id.clone(),
        delta: reply.clone(),
    });
    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Succeeded,
    });
    deps.bus.publish(SessionEvent::AgentFinished {
        agent_id: req.agent_id.clone(),
        succeeded: true,
        cumulative_usage: usage.clone(),
        message: "answered".into(),
    });

    let (provider_name, model_short) = PricingRegistry::split_model_spec(&req.model_spec);
    let receipt = ExecutionReceipt {
        session_id: req.session_id,
        status: "answered".into(),
        exit_code: HeadlessExitCode::Green as i32,
        worktree_path: repo_root.to_string_lossy().into_owned(),
        branch: "read-only".into(),
        files_changed: Vec::new(),
        diff_unified: String::new(),
        verification: VerificationSummary {
            syntax_ok: true,
            command_executed: None,
            tests_passed: 0,
            tests_failed: 0,
            distilled_failure: None,
            sandboxed: false,
            sandbox_backend: "instant-help".into(),
        },
        preflight_breakdown: breakdown,
        cost_usd: 0.0,
        cloud_equiv_usd: 0.0,
        tokens: usage,
        provider: provider_name,
        model: model_short,
        retries_used: 0,
    };
    let dummy_wt = WorktreeHandle {
        session_id: receipt.session_id.clone(),
        agent_id: req.agent_id,
        branch: "read-only".into(),
        path: repo_root,
        base_commit: "HEAD".into(),
    };
    Ok(AgentPipelineResult {
        receipt,
        worktree: dummy_wt,
        episode_id: Uuid::new_v4().to_string(),
        response_text: Some(reply),
    })
}

async fn run_folder_inquiry_pipeline(
    deps: &RuntimeDeps,
    llm: Arc<dyn LlmProvider>,
    req: AgentRunRequest,
) -> Result<AgentPipelineResult> {
    let candidate_wt = deps
        .worktrees
        .worktrees_base()
        .join(&req.session_id)
        .join(&req.agent_id);
    let repo_root = if req.reuse_existing_worktree && candidate_wt.join(".git").exists() {
        candidate_wt
    } else {
        deps.worktrees.repo_root().to_path_buf()
    };
    let (active_model_spec, active_llm): (String, Arc<dyn LlmProvider>) =
        (req.model_spec.clone(), llm);

    deps.bus.publish(SessionEvent::AgentSpawned {
        agent_id: req.agent_id.clone(),
        role: "Repo Inspector".into(),
        model: active_model_spec.clone(),
        worktree_path: repo_root.to_string_lossy().into_owned(),
        branch: "read-only".into(),
        token_budget: req.max_input_token_budget,
    });

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Localizing,
    });

    let clean_question = req
        .task_prompt
        .trim()
        .strip_prefix("/ask ")
        .or_else(|| req.task_prompt.trim().strip_prefix("/explain "))
        .or_else(|| req.task_prompt.trim().strip_prefix("/check "))
        .or_else(|| req.task_prompt.trim().strip_prefix("/chat "))
        .unwrap_or(req.task_prompt.trim())
        .to_string();

    let priors = deps.ledger.list_repomap_priors().unwrap_or_default();
    let repo_index = RepoIndex::build(&repo_root)?;

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Slicing,
    });

    let q_lower = clean_question.to_ascii_lowercase();
    let mentions_specific_file_or_symbol = repo_index.files.iter().any(|(rel, info)| {
        let stem = std::path::Path::new(rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        (stem.len() >= 3
            && !matches!(
                stem.as_str(),
                "main" | "index" | "app" | "lib" | "mod" | "code"
            )
            && q_lower.contains(&stem))
            || info.definitions.iter().any(|d| {
                let dl = d.name.to_ascii_lowercase();
                dl.len() >= 4 && q_lower.contains(&dl)
            })
    });
    let is_broad_overview = !mentions_specific_file_or_symbol
        || q_lower.contains("repository")
        || q_lower.contains("repo")
        || q_lower.contains("project")
        || q_lower.contains("folder")
        || q_lower.contains("codebase")
        || q_lower.contains("this code")
        || q_lower.contains("the code")
        || q_lower.contains("this app")
        || q_lower.contains("this tool")
        || q_lower.contains("what is this")
        || q_lower.contains("what does this do")
        || q_lower.contains("overview")
        || q_lower.contains("summarize")
        || q_lower.contains("architecture");

    // Adaptive token sizing for fast question prefill:
    // - Pinned `@file` questions: ~1,050-token overview + pinned file
    // - Targeted symbol/how/where/why questions: ~1,450-token slice
    // - Broad repo/code overview questions ("what does this code do?"): ~2,300-token balanced multi-file overview
    let target_slice_budget = if !req.explicit_files.is_empty() {
        1050
    } else if is_broad_overview {
        2300
    } else {
        1450
    };
    let slice_budget = req
        .max_input_token_budget
        .saturating_sub(600)
        .min(target_slice_budget)
        .max(900);
    let max_out_tokens = if is_broad_overview { 1024 } else { 768 };

    let (overview_block, mut excerpts_block) =
        repo_index.build_folder_overview_blocks(&repo_root, &clean_question, &priors, slice_budget);

    // Prepend any explicitly `@path` pinned files right at the top of excerpts!
    for pin in &req.explicit_files {
        let p = repo_root.join(pin);
        if let Ok(raw) = std::fs::read_to_string(&p) {
            let snippet: String = raw.lines().take(160).collect::<Vec<_>>().join("\n");
            excerpts_block = format!("PINNED_FILE: {pin}\n```\n{snippet}\n```\n{excerpts_block}");
        }
    }

    let sys_prompt = if is_broad_overview && req.explicit_files.is_empty() {
        "You are Chamfer, a fast local software engineering assistant operating across the ENTIRE project folder shown below. \
The user is asking a project-level question (e.g. 'what does this code / repository do?'). \
Describe the WHOLE project's purpose, architecture, and key modules/entrypoints synthesized from PROJECT_FILE (README / package manifests), WORKSPACE_FILES, REPO_MAP_SYMBOLS, and ALL provided FILE_EXCERPT blocks. \
NEVER describe only one single FILE_EXCERPT file (such as a UI helper) as if it were the entire project."
    } else {
        "You are Chamfer, a fast local software engineering assistant operating directly inside the user's project folder shown below. \
Answer the user's question or message helpfully, accurately, and concisely based on the real files, manifests, directories, and source code provided below. \
Cite actual relative file paths and key modules/functions when relevant. Never say you cannot access external repositories—the local workspace is already loaded below."
    };

    let task_block = format!("USER_QUESTION:\n{clean_question}");
    let breakdown = meter_prompt_breakdown(
        sys_prompt,
        "",
        &overview_block,
        "",
        &excerpts_block,
        &task_block,
    );

    deps.bus.publish(SessionEvent::PreFlightMetered {
        agent_id: req.agent_id.clone(),
        turn_index: 0,
        breakdown,
    });

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Generating,
    });

    let profile = deps.pricing.profile_for(&active_model_spec);
    let needed_ctx = breakdown
        .total_estimated_input()
        .saturating_add(max_out_tokens)
        .saturating_add(512);
    let safe_num_ctx = if needed_ctx <= profile.default_num_ctx {
        profile.default_num_ctx
    } else {
        needed_ctx.next_power_of_two().clamp(8192, 32768)
    };

    let user_msg = if excerpts_block.is_empty() {
        format!("{overview_block}\n{task_block}")
    } else {
        format!("{overview_block}\n{excerpts_block}\n{task_block}")
    };

    let gen_req = GenerateRequest {
        model: active_model_spec.clone(),
        messages: vec![ChatMessage::system(sys_prompt), ChatMessage::user(user_msg)],
        temperature: 0.1,
        num_ctx: safe_num_ctx,
        max_output_tokens: Some(max_out_tokens),
        thinking: req.thinking_override.unwrap_or(ThinkingMode::Off),
    };

    let bus_for_stream = deps.bus.clone();
    let agent_for_stream = req.agent_id.clone();
    let gen_resp = active_llm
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

    let turn_rec = deps.ledger.record_turn(
        &req.session_id,
        &req.agent_id,
        0,
        "inspect",
        &breakdown,
        &gen_resp.usage,
        &gen_resp.wire,
    )?;

    deps.bus.publish(SessionEvent::WireExchangeRecorded {
        agent_id: req.agent_id.clone(),
        turn_id: turn_rec.id,
        request_preview: gen_resp.wire.request_payload.chars().take(1200).collect(),
        response_preview: gen_resp.wire.response_payload.chars().take(1200).collect(),
        usage: gen_resp.usage.clone(),
    });

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: req.agent_id.clone(),
        stage: AgentStage::Succeeded,
    });
    deps.bus.publish(SessionEvent::AgentFinished {
        agent_id: req.agent_id.clone(),
        succeeded: true,
        cumulative_usage: gen_resp.usage.clone(),
        message: "answered".into(),
    });

    let (provider_name, model_short) = PricingRegistry::split_model_spec(&active_model_spec);
    let receipt = ExecutionReceipt {
        session_id: req.session_id,
        status: "answered".into(),
        exit_code: HeadlessExitCode::Green as i32,
        worktree_path: repo_root.to_string_lossy().into_owned(),
        branch: "read-only".into(),
        files_changed: Vec::new(),
        diff_unified: String::new(),
        verification: VerificationSummary {
            syntax_ok: true,
            command_executed: None,
            tests_passed: 0,
            tests_failed: 0,
            distilled_failure: None,
            sandboxed: false,
            sandbox_backend: "read-only-inspect".into(),
        },
        preflight_breakdown: breakdown,
        cost_usd: gen_resp.usage.cost_usd,
        cloud_equiv_usd: gen_resp.usage.cloud_equiv_usd,
        tokens: gen_resp.usage,
        provider: provider_name,
        model: model_short,
        retries_used: 0,
    };
    let dummy_wt = WorktreeHandle {
        session_id: receipt.session_id.clone(),
        agent_id: req.agent_id,
        branch: "read-only".into(),
        path: repo_root,
        base_commit: "HEAD".into(),
    };
    Ok(AgentPipelineResult {
        receipt,
        worktree: dummy_wt,
        episode_id: Uuid::new_v4().to_string(),
        response_text: Some(gen_resp.content),
    })
}

fn maybe_spawn_auto_dream_daemon(
    deps: &RuntimeDeps,
    auto_dream_threshold: Option<usize>,
    dream_model: &str,
) {
    let Some(threshold) = auto_dream_threshold else {
        return;
    };
    if threshold == 0 || std::env::var_os("CHAMFER_DISABLE_AUTO_DREAM").is_some() {
        return;
    }
    let unconsolidated = deps
        .ledger
        .list_unconsolidated_episodes(threshold + 1)
        .map(|v| v.len())
        .unwrap_or(0);
    if unconsolidated < threshold {
        return;
    }
    let Ok(cur_exe) = std::env::current_exe() else {
        return;
    };
    let Some(bin_dir) = cur_exe.parent() else {
        return;
    };
    let dreamd = bin_dir.join("chamfer-dreamd");
    if !dreamd.is_file() {
        return;
    }
    let _ = std::process::Command::new(dreamd)
        .arg("--repo")
        .arg(deps.worktrees.repo_root())
        .arg("--model")
        .arg(dream_model)
        .arg("--once")
        .arg("--no-rem-replay")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

fn parse_and_stage_with_editable_inference(
    worktree_root: &std::path::Path,
    raw_output: &str,
    preferred_format: EditFormatKind,
    default_file: Option<&str>,
    editable_files: &[String],
    repo_index: &RepoIndex,
) -> std::result::Result<chamfer_patch::AppliedPatchSet, (bool, String)> {
    match parse_edits(raw_output, preferred_format, default_file) {
        Ok(mut ops) => {
            // Normalize basename-only paths (e.g. `aggregator.py` -> `src/analytics/aggregator.py`) when unique!
            for op in &mut ops {
                let cur_p = op.file_path().to_string();
                if !worktree_root.join(&cur_p).exists() {
                    let suffix = format!("/{cur_p}");
                    let mut matches: Vec<&String> = editable_files
                        .iter()
                        .filter(|ef| *ef == &cur_p || ef.ends_with(&suffix))
                        .collect();
                    if matches.is_empty() {
                        matches = repo_index
                            .files
                            .keys()
                            .filter(|rf| rf.ends_with(&suffix))
                            .collect();
                    }
                    if matches.len() == 1 {
                        let resolved = matches[0].clone();
                        match op {
                            chamfer_patch::FileEditOperation::SearchReplace {
                                file_path, ..
                            }
                            | chamfer_patch::FileEditOperation::UnifiedDiffHunk {
                                file_path, ..
                            }
                            | chamfer_patch::FileEditOperation::WholeFile { file_path, .. } => {
                                *file_path = resolved;
                            }
                        }
                    }
                }
            }
            stage_operations_on_worktree(worktree_root, &ops).map_err(|e| (false, e.to_string()))
        }
        Err(parse_err) => {
            // If `editable_files.len() > 1` (`default_file == None`) and the model omitted the filename header
            // before `<<<<<<< SEARCH`, test which editable candidate uniquely matches the `SEARCH` anchor on disk!
            if default_file.is_none() && editable_files.len() > 1 {
                let mut valid_staged = Vec::new();
                for cand in editable_files {
                    if let Ok(cand_ops) = parse_edits(raw_output, preferred_format, Some(cand))
                        && cand_ops.iter().all(|o| {
                            !matches!(o, chamfer_patch::FileEditOperation::WholeFile { .. })
                        })
                        && let Ok(st) = stage_operations_on_worktree(worktree_root, &cand_ops)
                    {
                        valid_staged.push(st);
                    }
                }
                if valid_staged.len() == 1 {
                    return Ok(valid_staged.remove(0));
                }
            }
            Err((true, parse_err.to_string()))
        }
    }
}

struct BestWorktreeSnapshot {
    score: (bool, u32, i64),
    files: BTreeMap<String, Option<String>>,
    verification: VerificationSummary,
}

fn advance_repair_counters(
    is_compile_or_format: bool,
    compile_repairs_used: &mut u32,
    max_compile_repairs: u32,
    func_attempt: &mut u32,
    turn_idx: &mut u32,
) {
    if is_compile_or_format && *compile_repairs_used < max_compile_repairs {
        *compile_repairs_used += 1;
    } else {
        *func_attempt += 1;
    }
    *turn_idx += 1;
}

fn compile_error_fingerprint(diag: &str) -> String {
    let mut keys = Vec::new();
    for line in diag.lines() {
        let tr = line.trim();
        if tr.starts_with("error[E")
            || tr.starts_with("error:")
            || tr.contains("SyntaxError")
            || tr.contains("ImportError")
            || tr.contains("ModuleNotFoundError")
        {
            keys.push(tr.chars().take(72).collect::<String>());
            if keys.len() >= 2 {
                break;
            }
        }
    }
    keys.join("|")
}

fn is_compile_or_import_failure(ver: &VerificationSummary) -> bool {
    if !ver.syntax_ok {
        return true;
    }
    let Some(ref d) = ver.distilled_failure else {
        return false;
    };
    let has_compile_marker = d.contains("error[E")
        || d.contains("could not compile")
        || d.contains("SyntaxError")
        || d.contains("IndentationError")
        || d.contains("ImportError")
        || d.contains("ModuleNotFoundError")
        || d.contains("ERROR collecting");
    has_compile_marker || (ver.tests_passed == 0 && d.contains("error:"))
}

fn capture_worktree_snapshot(
    worktree_root: &std::path::Path,
    tracked_initial_files: &BTreeMap<String, Option<String>>,
) -> BTreeMap<String, Option<String>> {
    let mut snap = BTreeMap::new();
    for rel in tracked_initial_files.keys() {
        snap.insert(
            rel.clone(),
            std::fs::read_to_string(worktree_root.join(rel)).ok(),
        );
    }
    snap
}

fn restore_worktree_snapshot(
    worktree_root: &std::path::Path,
    tracked_initial_files: &BTreeMap<String, Option<String>>,
    best_files: Option<&BTreeMap<String, Option<String>>>,
) {
    for (rel, init_opt) in tracked_initial_files {
        let target_opt = best_files.and_then(|b| b.get(rel)).unwrap_or(init_opt);
        let full = worktree_root.join(rel);
        match target_opt {
            Some(contents) => {
                if let Some(parent) = full.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&full, contents);
            }
            None => {
                let _ = std::fs::remove_file(&full);
            }
        }
    }
}

/// Scans the ENTIRE matched locked test file(s) so imports, symbol exports, nested module paths,
/// and builder call-sites appearing past line 95 are never truncated, while filtering out unrelated
/// test files in massive 2,500-file repositories (`django`, `sympy`).
pub fn extract_locked_test_contract_summary(
    worktree_root: &std::path::Path,
    locked_files: &[String],
    editable_files: &[String],
    explicit_spec_locked: bool,
) -> Option<String> {
    if locked_files.is_empty() {
        return None;
    }

    let selected: Vec<&String> = if explicit_spec_locked {
        locked_files.iter().take(3).collect()
    } else if locked_files.len() <= 4 {
        locked_files.iter().take(2).collect()
    } else {
        // Large repo (>4 test files): match test filenames against editable target stems!
        let stems: Vec<String> = editable_files
            .iter()
            .filter_map(|f| {
                std::path::Path::new(f)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase().replace('-', "_"))
            })
            .filter(|s| s.len() >= 3 && s != "lib" && s != "mod" && s != "__init__")
            .collect();
        if stems.is_empty() {
            return None;
        }
        locked_files
            .iter()
            .filter(|lf| {
                let lower = lf.to_ascii_lowercase().replace('-', "_");
                stems.iter().any(|st| lower.contains(st))
            })
            .take(2)
            .collect()
    };

    if selected.is_empty() {
        return None;
    }

    let mut out = String::new();
    for rel in selected {
        let p = worktree_root.join(rel);
        let Ok(txt) = std::fs::read_to_string(&p) else {
            continue;
        };
        let all_lines: Vec<&str> = txt.lines().collect();
        out.push_str(&format!("// {rel} (full-file contract summary)\n"));
        if all_lines.len() <= 105 {
            out.push_str(&txt);
            if !txt.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }

        // 1) Collect ALL `use` / `import` / `from` / `mod` declarations across the entire test file (lines 0..N)
        let mut import_lines: Vec<String> = Vec::new();
        let mut in_multiline_use = false;
        for line in &all_lines {
            let trimmed = line.trim();
            if in_multiline_use {
                import_lines.push((*line).to_string());
                if trimmed.contains(';') || trimmed.ends_with(')') {
                    in_multiline_use = false;
                }
                if import_lines.len() >= 35 {
                    break;
                }
                continue;
            }
            let is_import = trimmed.starts_with("use ")
                || trimmed.starts_with("pub use ")
                || trimmed.starts_with("extern crate ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("from ");
            if is_import {
                import_lines.push((*line).to_string());
                let opens_rust_use = (trimmed.starts_with("use ")
                    || trimmed.starts_with("pub use "))
                    && !trimmed.contains(';');
                let opens_py_from =
                    trimmed.starts_with("from ") && trimmed.contains('(') && !trimmed.contains(')');
                if opens_rust_use || opens_py_from {
                    in_multiline_use = true;
                }
                if import_lines.len() >= 35 {
                    break;
                }
            }
        }

        if !import_lines.is_empty() {
            out.push_str("// [All imports & required symbol exports across full test suite]:\n");
            for il in &import_lines {
                out.push_str(il);
                out.push('\n');
            }
        }

        // 2) Keep top ~40 setup/helper lines + scan remaining lines (40..N) for test headers & public API call sites!
        let head_limit = 40.min(all_lines.len());
        for line in &all_lines[..head_limit] {
            if !import_lines.iter().any(|il| il == line) {
                out.push_str(line);
                out.push('\n');
            }
        }

        let mut tail_contracts = Vec::new();
        for line in &all_lines[head_limit..] {
            let trimmed = line.trim();
            if trimmed.starts_with("fn ")
                || trimmed.starts_with("def test")
                || trimmed.starts_with("class Test")
                || trimmed.starts_with("assert")
                || trimmed.contains("::new(")
                || trimmed.contains(".with_")
                || trimmed.starts_with("let expected")
            {
                tail_contracts.push(*line);
                if tail_contracts.len() >= 50 {
                    break;
                }
            }
        }
        if !tail_contracts.is_empty() {
            out.push_str("// [Additional test signatures & API call-sites from lines 41..EOF]:\n");
            for tl in tail_contracts {
                out.push_str(tl);
                out.push('\n');
            }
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
