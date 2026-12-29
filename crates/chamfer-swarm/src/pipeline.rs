use crate::bus::CoordinatorBus;
use crate::funnel::{
    CandidateScore, decide_turn_portfolio, extract_reproducer_test_source,
    filter_and_dedup_candidates_in_ram, generate_prefix_cached_portfolio,
    looks_like_blind_bugfix_prompt, select_adaptive_thinking_budget,
};
use anyhow::Result;
use chamfer_context::{
    AstProbeDirective, RepoIndex, build_surgical_context, count_tokens, meter_prompt_breakdown,
};
use chamfer_core::{
    AgentStage, ChatMessage, DEFAULT_MAX_DREAM_RULE_TOKENS, EditFormatKind, EpisodeRecord,
    ExecutionReceipt, GenerateRequest, HeadlessExitCode, LedgerStore, LlmProvider, SandboxBackend,
    SessionEvent, SpecContract, StreamChunk, ThinkingMode, TokenBreakdown, TokenUsage,
    TurnRewardAnnotation, VerificationSummary,
};
use chamfer_llm::{
    PricingRegistry, ProviderRouter, RoutingPolicy, SmartModelRouter, TaskRoutingSignals,
    VllmMlxManager, detect_configured_cloud_model, detect_midstream_repetition_loop,
    is_offline_mode_configured,
};
use chamfer_patch::{
    ContextProbeSpec, apply_operation_to_buffer, commit_patch_set_to_disk,
    compute_static_code_metrics, extract_public_interface_signatures,
    parse_context_probe_directives, parse_edits, stage_operations_on_worktree,
    system_contract_for_turn,
};
use chamfer_sandbox::TestTamperGuard;
use chamfer_vcs::{WorktreeHandle, WorktreeManager};
use chamfer_verify::{
    ReproValidationStatus, build_green_coder_prompt, detect_verify_command,
    run_sandboxed_verification, validate_reproducer_on_head,
};
use chrono::Utc;
use std::collections::{BTreeMap, HashMap};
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

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ConversationTurnSummary {
    pub user_prompt: String,
    pub assistant_reply: String,
    /// True when the assistant proposed a plan or asked a yes/no confirmation without modifying files yet.
    pub awaiting_code_action: bool,
    pub files_changed: Vec<String>,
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
    /// Bounded per-window multi-turn conversation history so follow-up replies ("yes", refinements, Q&A) retain context.
    pub conversation_history: Vec<ConversationTurnSummary>,
    /// Automatically spawns detached `chamfer-dreamd --once` after accumulating N unconsolidated episodes.
    pub auto_dream_threshold: Option<usize>,
    /// Explicit Best-of-N parallel candidate sampling override (`1` = auto policy, `2..=4` = forced `--boost`).
    pub boost_samples: u8,
    /// Model routing policy (`LocalOnly` air-gapped $0, `Hybrid` local-first with cloud burst on UT fail, `Auto`).
    pub routing_policy: RoutingPolicy,
    /// Optional resolved cloud burst tier used when `routing_policy` escalates after local verification fails.
    pub hybrid_cloud_tier: Option<CascadeTier>,
    /// Enables Gate-1 pre-emptive skip of Turn-0 zero-thinking tier when AST/task difficulty >= 0.52.
    pub enable_smart_gate1_skip: bool,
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
            conversation_history: Vec::new(),
            auto_dream_threshold: Some(5),
            boost_samples: 1,
            routing_policy: std::env::var("CHAMFER_ROUTING_POLICY")
                .map(|s| RoutingPolicy::parse_str(&s))
                .unwrap_or(RoutingPolicy::LocalOnly),
            hybrid_cloud_tier: resolve_env_hybrid_cloud_tier(),
            enable_smart_gate1_skip: std::env::var("CHAMFER_NO_SMART_ROUTE")
                .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
                .unwrap_or(true),
        }
    }
}

fn resolve_env_hybrid_cloud_tier() -> Option<CascadeTier> {
    let pol = std::env::var("CHAMFER_ROUTING_POLICY")
        .map(|s| RoutingPolicy::parse_str(&s))
        .unwrap_or(RoutingPolicy::LocalOnly);
    let offline = is_offline_mode_configured(false);
    if !pol.allows_cloud_burst(offline) {
        return None;
    }
    let cloud_spec = detect_configured_cloud_model()?;
    let router = ProviderRouter::new(PricingRegistry::default(), None).with_offline(offline);
    let provider = router.resolve(&cloud_spec).ok()?;
    Some(CascadeTier {
        model_spec: cloud_spec,
        provider,
    })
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
    if !req.conversation_history.is_empty() && !req.task_prompt.trim().is_empty() {
        deps.bus.publish(SessionEvent::StreamContent {
            agent_id: req.agent_id.clone(),
            delta: format!("> {}\n\n", req.task_prompt.trim()),
        });
    }

    let (effective_coder_task, is_confirming_pending_plan, combined_conv_query) =
        render_coder_task_with_conversation(&req);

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

    let mut query_text = if let Some(ref s) = req.spec {
        format!("{} {} {}", s.title, s.intent, combined_conv_query)
    } else {
        combined_conv_query.clone()
    };

    let priors = deps.ledger.list_repomap_priors().unwrap_or_default();
    let repo_index = RepoIndex::build(&wt.path)?;
    let (mut ranked_files, mut repomap_block) =
        repo_index.rank_and_render_repomap(&query_text, &target_files, &priors, 550);

    // Co-served Apple Silicon `bge-small-en-v1.5-4bit` Semantic Reranking Boost (~95 MB VRAM, <35 ms):
    // When `vllm-mlx` is active and embeddings are enabled, boost files semantically matching symptom descriptions!
    let (primary_prov, _) = PricingRegistry::split_model_spec(&req.model_spec);
    let mut semantic_boosts: Option<HashMap<String, f32>> = None;
    if target_files.is_empty() && primary_prov == "vllm" && repo_index.files.len() > 12 {
        let summaries = repo_index.build_file_semantic_summaries(&ranked_files, 42);
        if !summaries.is_empty() {
            let mut texts = Vec::with_capacity(1 + summaries.len());
            texts.push(query_text.chars().take(1200).collect::<String>());
            for (_, s) in &summaries {
                texts.push(s.clone());
            }
            let vllm_mgr = VllmMlxManager::default();
            if let Some(vecs) = vllm_mgr.embed_texts(&texts).await
                && vecs.len() == 1 + summaries.len()
            {
                let q_vec = &vecs[0];
                let mut boosts = HashMap::new();
                for ((rel, _), f_vec) in summaries.iter().zip(vecs[1..].iter()) {
                    let cos: f32 = q_vec.iter().zip(f_vec.iter()).map(|(a, b)| a * b).sum();
                    if cos > 0.35 {
                        boosts.insert(rel.clone(), cos);
                    }
                }
                if !boosts.is_empty() {
                    (ranked_files, repomap_block) = repo_index
                        .rank_and_render_repomap_with_semantic(
                            &query_text,
                            &target_files,
                            &priors,
                            Some(&boosts),
                            550,
                        );
                    semantic_boosts = Some(boosts);
                }
            }
        }
    }

    let mut cumulative_usage = TokenUsage::default();
    let episode_id = Uuid::new_v4().to_string();
    let mut ast_probe_blocks: Vec<String> = Vec::new();

    // Option A Decomposed Stage-1 Micro-Localization Pass for Unpinned Repositories (>25 indexed files):
    // Localizes BOTH 1-2 `target_files` AND 1-3 `target_symbols` (`Class.method` / `fn_name`) using `llguidance`
    // constrained `json_schema` `enum` on `vllm`/`ollama`, then pre-probes exact AST function spans!
    if target_files.is_empty() && repo_index.files.len() > 25 {
        let menu = repo_index.render_localization_candidates(&query_text, &ranked_files, 20);
        if !menu.is_empty() {
            let candidate_enum: Vec<String> = ranked_files.iter().take(20).cloned().collect();
            let use_schema =
                matches!(primary_prov.as_str(), "vllm" | "ollama") && !candidate_enum.is_empty();
            let loc_schema = if use_schema {
                Some(serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "chamfer_fault_localization",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["target_files", "target_symbols"],
                            "properties": {
                                "target_files": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 2,
                                    "items": {
                                        "type": "string",
                                        "enum": candidate_enum
                                    }
                                },
                                "target_symbols": {
                                    "type": "array",
                                    "minItems": 0,
                                    "maxItems": 3,
                                    "items": {
                                        "type": "string"
                                    }
                                }
                            }
                        }
                    }
                }))
            } else {
                None
            };
            let loc_sys = if use_schema {
                "You are Chamfer's fault localizer. Pick the 1-2 source files and 1-3 specific function/method symbols most likely needing edits in JSON."
            } else {
                "You are Chamfer's fault localizer. Pick the 1-2 source files and 1-3 symbols needing edits.\nOutput:\nTARGET_FILES: <path1>, <path2>\nTARGET_SYMBOLS: <sym1>, <sym2>"
            };
            let loc_req = GenerateRequest {
                model: req.model_spec.clone(),
                messages: vec![
                    ChatMessage::system(loc_sys),
                    ChatMessage::user(format!(
                        "ISSUE:\n{}\n\nCANDIDATE_FILES:\n{menu}",
                        query_text.chars().take(1800).collect::<String>()
                    )),
                ],
                temperature: 0.0,
                num_ctx: profile.default_num_ctx,
                max_output_tokens: Some(160),
                thinking: ThinkingMode::Off,
                response_format: loc_schema,
                tools: None,
            };
            if let Ok(loc_resp) = llm.generate(loc_req).await {
                if let Ok(trec) = deps.ledger.record_turn(
                    &req.session_id,
                    &req.agent_id,
                    0,
                    "localize",
                    &TokenBreakdown::default(),
                    &loc_resp.usage,
                    &loc_resp.wire,
                ) {
                    let _ = deps.ledger.annotate_turn_verdict(
                        &trec.id,
                        &TurnRewardAnnotation {
                            episode_id: Some(episode_id.clone()),
                            assembled_thinking: loc_resp.thinking.clone(),
                            assembled_content: loc_resp.content.clone(),
                            verdict: "localize".into(),
                            ..Default::default()
                        },
                    );
                }
                cumulative_usage.accumulate(&loc_resp.usage);
                let mut picked = Vec::new();
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(loc_resp.content.trim())
                    && let Some(arr) = val.get("target_files").and_then(|v| v.as_array())
                {
                    for item in arr.iter().take(2) {
                        if let Some(p) = item.as_str()
                            && repo_index.files.contains_key(p)
                            && !picked.contains(&p.to_string())
                        {
                            picked.push(p.to_string());
                        }
                    }
                }
                if picked.is_empty() {
                    picked = repo_index.parse_localized_targets(&loc_resp.content, 2);
                }
                let picked_syms = repo_index.parse_localized_symbols(&loc_resp.content, 3);
                if !picked_syms.is_empty() {
                    query_text.push(' ');
                    query_text.push_str(&picked_syms.join(" "));
                    for sym in picked_syms.iter().take(2) {
                        let file_hint = picked.first().cloned();
                        if let Some((Some(found_f), block)) = repo_index.resolve_ast_probe(
                            &wt.path,
                            &AstProbeDirective::ReadSymbol {
                                file_hint,
                                symbol: sym.clone(),
                            },
                        ) {
                            if !picked.contains(&found_f) && picked.len() < 3 {
                                picked.push(found_f);
                            }
                            if !ast_probe_blocks.contains(&block) && ast_probe_blocks.len() < 2 {
                                ast_probe_blocks.push(block);
                            }
                        }
                    }
                }
                if !picked.is_empty() {
                    target_files = picked;
                    (ranked_files, repomap_block) = repo_index
                        .rank_and_render_repomap_with_semantic(
                            &query_text,
                            &target_files,
                            &priors,
                            semantic_boosts.as_ref(),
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
    let mut verified_reproducer: Option<(String, String, String)> = None; // (rel_path, source, run_cmd)
    let mut last_turn_was_zero_diff = false;
    let mut fast_tier_skipped_on_turn0 = false;
    let mut architect_blueprint_injected = false;
    let local_tier_specs: Vec<String> = if !req.cascade_chain.is_empty() {
        req.cascade_chain
            .iter()
            .map(|c| c.model_spec.clone())
            .collect()
    } else {
        vec![req.model_spec.clone()]
    };
    let smart_router = SmartModelRouter::new(
        req.routing_policy,
        is_offline_mode_configured(false),
        local_tier_specs,
        req.hybrid_cloud_tier.as_ref().map(|c| c.model_spec.clone()),
    );

    deps.bus.clear_agent_cancelled(&req.agent_id);
    while func_attempt <= req.max_retries && turn_idx < max_total_turns {
        deps.bus.wait_if_paused(&req.agent_id).await;
        if deps.bus.is_aborted() || deps.bus.is_agent_cancelled(&req.agent_id) {
            break;
        }

        // Re-index & re-slice fresh from current worktree state (preserving `repomap_block` for prefix KV-cache stability!)
        let current_index = if turn_idx == 0 && expansions_used == 0 {
            repo_index.clone()
        } else {
            RepoIndex::build(&wt.path)?
        };
        let slice_budget = if current_index.files.len() >= 120 {
            2400
        } else {
            3600
        };
        let mut bundle = build_surgical_context(
            &wt.path,
            &current_index,
            &query_text,
            &target_files,
            &ranked_files,
            repomap_block.clone(),
            slice_budget,
        )?;
        if turn_idx == 0 && expansions_used == 0 {
            prompt_files_used = bundle.editable_files.clone();
            prompt_files_used.extend(bundle.dependency_files.clone());
        }

        // Fetch path-scoped Dream rules (merging SQLite personal rules + git-tracked `.chamfer/rules.toml`) <= 200 tokens
        let (dream_rules, _) = deps
            .ledger
            .select_scoped_rules_within_budget_in_repo(
                Some(deps.worktrees.repo_root()),
                &bundle.editable_files,
                DEFAULT_MAX_DREAM_RULE_TOKENS,
            )
            .unwrap_or_default();

        // 3-Gate Native Rust Smart Router (Gate 1 pre-generation AST/difficulty selection + Gate 3 local/hybrid escalation!)
        let mut target_loc_sum = 0usize;
        let mut target_max_cc = 1i32;
        for rel_f in &bundle.editable_files {
            if let Ok(src_f) = std::fs::read_to_string(wt.path.join(rel_f)) {
                target_loc_sum += src_f.lines().count();
                let sm = chamfer_patch::compute_static_code_metrics(rel_f, &src_f);
                target_max_cc = target_max_cc.max(sm.cyclomatic_complexity);
            }
        }
        let primary_lang = bundle
            .editable_files
            .first()
            .and_then(|f| std::path::Path::new(f).extension())
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let diag_str = repair_diagnostic.as_deref().unwrap_or("");
        let has_borrow_diag = diag_str.contains("E0382")
            || diag_str.contains("E0502")
            || diag_str.contains("E0594")
            || diag_str.contains("E0277")
            || diag_str.contains("E0499");
        let routing_decision =
            if req.enable_smart_gate1_skip || req.routing_policy != RoutingPolicy::LocalOnly {
                let sig = TaskRoutingSignals {
                    prompt_text: format!("{combined_conv_query}\n{diag_str}"),
                    repo_file_count: current_index.files.len(),
                    editable_file_count: bundle.editable_files.len(),
                    target_total_loc: target_loc_sum,
                    max_cyclomatic_complexity: target_max_cc,
                    primary_language: primary_lang,
                    turn_index: turn_idx,
                    has_compiler_or_test_failure: turn_idx >= 1 || !diag_str.is_empty(),
                    has_borrow_or_trait_error: has_borrow_diag,
                    dream_rules_count: dream_rules.len(),
                    is_migration_wave: req.task_prompt.contains("LONG-HORIZON MIGRATION"),
                    historical_fast_pass_rate: None,
                };
                Some(smart_router.select_for_turn(&sig, fast_tier_skipped_on_turn0))
            } else {
                None
            };

        // Option D (`RoutingPolicy::ArchitectHybrid` — Architect Fix Blueprint + Local Scribe Patcher):
        // On Turn 1 after a local verification failure, request ONLY a <= 160-word 3-bullet surgical fix
        // blueprint from the upper/cloud Architect tier and let the local $0.00 Scribe model apply the edit!
        if req.routing_policy.is_architect_scribe_mode()
            && turn_idx == 1
            && !architect_blueprint_injected
            && let Some(ref cur_diag) = repair_diagnostic
        {
            let arch_tier_opt = req
                .hybrid_cloud_tier
                .as_ref()
                .or_else(|| req.cascade_chain.last())
                .filter(|t| t.model_spec != req.model_spec);
            if let Some(arch_tier) = arch_tier_opt {
                architect_blueprint_injected = true;
                let arch_slice: String = bundle.editable_slices_block.chars().take(5500).collect();
                let arch_req = GenerateRequest {
                    model: arch_tier.model_spec.clone(),
                    messages: vec![
                        ChatMessage::system(
                            "You are Chamfer's Senior Software Architect. Diagnose the root cause of the failing verification in <= 140 words using strictly 3 bullets:\n- TARGET_SYMBOL: <file::function_or_method>\n- ROOT_CAUSE: <why tests/compiler failed>\n- EXACT_CHANGE: <concise code-level fix instructions>\nDo NOT output full files.",
                        ),
                        ChatMessage::user(format!(
                            "TASK:\n{}\n\nCURRENT_CODE_SLICE:\n{arch_slice}\n\nFAILING_VERIFICATION:\n{}",
                            req.task_prompt.chars().take(1800).collect::<String>(),
                            cur_diag.chars().take(1600).collect::<String>()
                        )),
                    ],
                    temperature: 0.1,
                    num_ctx: 16384,
                    max_output_tokens: Some(384),
                    thinking: ThinkingMode::Budget(512),
                    response_format: None,
                    tools: None,
                };
                if let Ok(arch_resp) = arch_tier.provider.generate(arch_req).await {
                    let _ = deps.ledger.record_turn(
                        &req.session_id,
                        &req.agent_id,
                        turn_idx,
                        "architect-blueprint",
                        &TokenBreakdown::default(),
                        &arch_resp.usage,
                        &arch_resp.wire,
                    );
                    cumulative_usage.accumulate(&arch_resp.usage);
                    let bp = arch_resp.content.trim();
                    if !bp.is_empty() {
                        deps.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Architect-Scribe Hybrid: blueprint from {} -> local Scribe {}",
                                arch_tier.model_spec, req.model_spec
                            ),
                        });
                        repair_diagnostic = Some(format!(
                            "{cur_diag}\n\nARCHITECT_FIX_BLUEPRINT (apply this exact fix using SEARCH/REPLACE):\n{bp}"
                        ));
                    }
                }
            }
        }

        let (turn_model_spec, turn_llm): (String, Arc<dyn LlmProvider>) =
            if req.routing_policy.is_architect_scribe_mode() && turn_idx <= 1 {
                (req.model_spec.clone(), llm.clone())
            } else if let Some(ref dec) = routing_decision {
                if turn_idx == 0 && dec.tier_index > 0 && !dec.is_cloud_burst {
                    fast_tier_skipped_on_turn0 = true;
                }
                if dec.is_cloud_burst
                    && let Some(ref cloud_tier) = req.hybrid_cloud_tier
                {
                    deps.bus.publish(SessionEvent::StatusMessage {
                        message: format!(
                            "SmartRouter [{}]: {} -> {}",
                            dec.tier_role, dec.reason, cloud_tier.model_spec
                        ),
                    });
                    (cloud_tier.model_spec.clone(), cloud_tier.provider.clone())
                } else if !req.cascade_chain.is_empty() {
                    let tier = &req.cascade_chain[dec.tier_index.min(req.cascade_chain.len() - 1)];
                    if req.cascade_chain.len() > 1 {
                        deps.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "SmartRouter [{}]: {} -> {}",
                                dec.tier_role, dec.reason, tier.model_spec
                            ),
                        });
                    }
                    (tier.model_spec.clone(), tier.provider.clone())
                } else {
                    (req.model_spec.clone(), llm.clone())
                }
            } else if !req.cascade_chain.is_empty() {
                let tier = &req.cascade_chain[(turn_idx as usize).min(req.cascade_chain.len() - 1)];
                (tier.model_spec.clone(), tier.provider.clone())
            } else {
                (req.model_spec.clone(), llm.clone())
            };
        last_model_spec_used = turn_model_spec.clone();
        let (turn_prov_name, _) = PricingRegistry::split_model_spec(&turn_model_spec);
        let mut turn_profile = deps.pricing.profile_for(&turn_model_spec);
        if let Ok(Some(learned)) = deps.ledger.get_learned_model_profile(&turn_model_spec) {
            turn_profile.preferred_edit_format = learned.preferred_edit_format;
            turn_profile.temperature = learned.temperature;
            turn_profile.default_num_ctx = learned.num_ctx;
        }

        // Auto-select WholeFile format on empty/greenfield/starter-boilerplate workspaces (e.g. fresh `npm create vite`
        // with `src/App.jsx` + `src/main.jsx`!), multi-file new-app scaffolding, Turn 0 stubs (<=85 lines),
        // OR on Turn >= 1 whenever unmigrated skeleton stubs remain on disk (`CRUST-Bench` fix!)
        let is_greenfield_scaffolding = req.explicit_files.is_empty()
            && is_greenfield_scaffolding_goal(&combined_conv_query, &current_index);
        let active_edit_format = if let Some(explicit_fmt) = req.edit_format_override {
            explicit_fmt
        } else if bundle.editable_files.is_empty() || is_greenfield_scaffolding {
            EditFormatKind::WholeFile
        } else if bundle.editable_files.len() == 1 {
            let single_p = wt.path.join(&bundle.editable_files[0]);
            let disk_src = std::fs::read_to_string(&single_p).unwrap_or_default();
            let line_cnt = disk_src.lines().count();
            let has_unmigrated_stubs =
                disk_src.contains("unimplemented!(") || disk_src.contains("todo!(");
            let whole_file_ceiling = if turn_idx == 0 || has_unmigrated_stubs {
                85
            } else {
                24
            };
            if line_cnt <= whole_file_ceiling {
                EditFormatKind::WholeFile
            } else {
                edit_format
            }
        } else {
            edit_format
        };

        let mut dream_block = if dream_rules.is_empty() {
            String::new()
        } else {
            let mut s = String::from("LEARNED_REPO_RULES:\n");
            for r in &dream_rules {
                s.push_str(&format!("- {}\n", r.rule_text));
            }
            s
        };
        if is_greenfield_scaffolding {
            let arch_guidance =
                default_modular_architecture_guidance(&current_index, &combined_conv_query);
            if !dream_block.is_empty() && !dream_block.ends_with('\n') {
                dream_block.push('\n');
            }
            dream_block.push_str(&arch_guidance);
        }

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
            &effective_coder_task,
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
        let probe_joined = if ast_probe_blocks.is_empty() {
            String::new()
        } else {
            ast_probe_blocks.join("\n")
        };
        let extra_ctx = match (expanded_context_block.is_empty(), probe_joined.is_empty()) {
            (true, true) => String::new(),
            (false, true) => expanded_context_block,
            (true, false) => probe_joined,
            (false, false) => format!("{expanded_context_block}\n{probe_joined}"),
        };
        let mut combined_dep_sigs = if extra_ctx.is_empty() {
            bundle.dependency_signatures_block.clone()
        } else {
            format!("{}\n{extra_ctx}", bundle.dependency_signatures_block)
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

        // 6-Tier Adaptive Thinking Budget Controller + Prefix-Cached Continuous-Batched Best-of-N Funnel!
        let prev_is_compile = is_compile_or_import_failure(&last_verification);
        let mut active_thinking = select_adaptive_thinking_budget(
            turn_profile.supports_thinking,
            req.thinking_override,
            turn_idx,
            &bundle.editable_files,
            &req.task_prompt,
            req.spec.is_some(),
            &last_verification,
            prev_is_compile,
        );
        if req.thinking_override.is_none()
            && turn_profile.supports_thinking
            && let Some(ref dec) = routing_decision
            && dec.tier_role == "local-reasoner-skip-t0"
            && let Some(rec_th) = dec.recommended_thinking
        {
            active_thinking = rec_th;
        }
        let max_out = if active_edit_format == EditFormatKind::WholeFile
            && (bundle.editable_files.is_empty()
                || is_greenfield_scaffolding
                || is_confirming_pending_plan)
        {
            6144
        } else if active_edit_format == EditFormatKind::WholeFile {
            4096
        } else if turn_idx >= 1 && active_edit_format == EditFormatKind::SearchReplace {
            2048
        } else {
            3072
        };
        let needed_ctx = breakdown
            .total_estimated_input()
            .saturating_add(max_out)
            .saturating_add(active_thinking.budget_tokens(512))
            .saturating_add(512);
        let safe_num_ctx = if needed_ctx <= turn_profile.default_num_ctx {
            turn_profile.default_num_ctx
        } else {
            needed_ctx.next_power_of_two().clamp(8192, 32768)
        };
        let effective_temp = if last_turn_was_zero_diff {
            turn_profile.temperature.max(0.45)
        } else {
            turn_profile.temperature
        };
        last_turn_was_zero_diff = false;
        let gen_req = GenerateRequest {
            model: turn_model_spec.clone(),
            messages: vec![
                ChatMessage::system(sys_contract),
                ChatMessage::user(user_content),
            ],
            temperature: effective_temp,
            num_ctx: safe_num_ctx,
            max_output_tokens: Some(max_out),
            thinking: active_thinking,
            response_format: None,
            tools: None,
        };

        // Co-batch a `VerifiedRedOnHead` reproducer slot (`R0`) on Turn 0 when `--boost` is active
        // and no existing locked test contract was provided
        let repro_lang = if turn_idx == 0
            && verified_reproducer.is_none()
            && req.verify_enabled
            && verify_cmd.is_some()
            && locked_excerpt.is_none()
            && spec_locked.is_empty()
            && req.boost_samples > 1
            && looks_like_blind_bugfix_prompt(&req.task_prompt, req.spec.is_some())
        {
            if bundle.editable_files.iter().any(|f| f.ends_with(".rs")) {
                Some("rs")
            } else if bundle.editable_files.iter().any(|f| f.ends_with(".py")) {
                Some("py")
            } else {
                None
            }
        } else {
            None
        };

        let portfolio_slots = decide_turn_portfolio(
            &turn_prov_name,
            &turn_model_spec,
            turn_idx,
            effective_temp,
            active_thinking,
            turn_profile.supports_thinking,
            req.boost_samples,
            repro_lang,
        );

        let bus_for_stream = deps.bus.clone();
        let agent_for_stream = req.agent_id.clone();
        let mut raw_portfolio = generate_prefix_cached_portfolio(
            turn_llm.clone(),
            &gen_req,
            &portfolio_slots,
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

        let mut turn_usage = TokenUsage::default();
        for (_, r) in &raw_portfolio {
            turn_usage.accumulate(&r.usage);
        }

        // Seamless Multi-Chunk Tail-Stitched Continuation Loop (up to 3 continuation chunks = ~24,576 code tokens):
        // If generation hit `max_tokens` mid-file (unclosed ``` fence, dangling `FILE:`, or unclosed `<<<<<<< SEARCH`),
        // automatically continue from the exact cutoff point with warm prefix KV cache instead of stopping mid-file!
        if raw_portfolio.len() == 1
            && chamfer_patch::has_unclosed_edit_block(&raw_portfolio[0].1.content)
            && !detect_midstream_repetition_loop(&raw_portfolio[0].1.content)
        {
            const MAX_CONTINUATION_CHUNKS: usize = 3;
            for cont_idx in 0..MAX_CONTINUATION_CHUNKS {
                if deps.bus.is_aborted() || deps.bus.is_agent_cancelled(&req.agent_id) {
                    break;
                }
                let current_accum = raw_portfolio[0].1.content.clone();
                if !chamfer_patch::has_unclosed_edit_block(&current_accum) {
                    break;
                }
                deps.bus.publish(SessionEvent::StatusMessage {
                    message: format!(
                        "Output hit single-pass token window — seamlessly continuing file stream (chunk {}/{MAX_CONTINUATION_CHUNKS})...",
                        cont_idx + 1
                    ),
                });
                let tail_window: String = current_accum
                    .chars()
                    .rev()
                    .take(6000)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let mut cont_msgs = gen_req.messages.clone();
                cont_msgs.push(ChatMessage::assistant(tail_window));
                cont_msgs.push(ChatMessage::user(
                    "OUTPUT_WINDOW_CONTINUATION: Your previous output stopped mid-file due to token length. \
Continue emitting the EXACT remaining lines starting immediately after the final character above. \
Do NOT repeat already-finished files, do NOT add prose, close the open ``` or >>>>>>> REPLACE block, and emit any remaining planned files."
                        .to_string(),
                ));
                let cont_out_cap = max_out.clamp(3072, 6144);
                let cont_ctx = safe_num_ctx.max(16384);
                let cont_req = GenerateRequest {
                    model: turn_model_spec.clone(),
                    messages: cont_msgs,
                    temperature: effective_temp.min(0.15),
                    num_ctx: cont_ctx,
                    max_output_tokens: Some(cont_out_cap),
                    thinking: ThinkingMode::Off,
                    response_format: None,
                    tools: None,
                };
                let bus_cont = deps.bus.clone();
                let agent_cont = req.agent_id.clone();
                match turn_llm
                    .stream_generate(
                        cont_req,
                        Box::new(move |chunk| {
                            if let StreamChunk::ContentDelta(d) = chunk {
                                bus_cont.publish(SessionEvent::StreamContent {
                                    agent_id: agent_cont.clone(),
                                    delta: d,
                                });
                            }
                        }),
                    )
                    .await
                {
                    Ok(cont_resp) => {
                        turn_usage.accumulate(&cont_resp.usage);
                        if cont_resp.content.trim().is_empty() {
                            break;
                        }
                        let stitched = chamfer_patch::stitch_continuation_chunk(
                            &raw_portfolio[0].1.content,
                            &cont_resp.content,
                        );
                        raw_portfolio[0].1.content = stitched;
                        raw_portfolio[0]
                            .1
                            .wire
                            .response_payload
                            .push_str("\n--- [CHAMFER_AUTO_CONTINUATION_CHUNK] ---\n");
                        raw_portfolio[0]
                            .1
                            .wire
                            .response_payload
                            .push_str(&cont_resp.wire.response_payload);
                    }
                    Err(_) => break,
                }
            }
        }

        let lead_resp = raw_portfolio[0].1.clone();
        let stage_label = if turn_idx == 0 { "generate" } else { "repair" };

        // Gate 2: Mid-stream degeneracy / n-gram repetition loop guard -> escalate immediately without burning compiler cycles!
        if detect_midstream_repetition_loop(&lead_resp.content) {
            let _ = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                turn_idx,
                stage_label,
                &breakdown,
                &turn_usage,
                &lead_resp.wire,
            );
            cumulative_usage.accumulate(&turn_usage);
            repair_diagnostic = Some(
                "Previous generation entered a repetitive line loop. Emit ONLY a concise, non-repetitive file edit block.".into(),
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

        // Option A Zero-Bash AST Symbol & Grep Probe Loop (`NEED_CONTEXT: path::symbol`, `READ_SYMBOL:`, `GREP_SYMBOL:`):
        // Allows up to 2 sub-second pure-Rust AST probes on large repos (`1` on small repos) and promotes discovered files into `target_files`!
        let requested_probes = parse_context_probe_directives(&lead_resp.content);
        let max_probes_allowed = if current_index.files.len() > 25 { 2 } else { 1 };
        if !requested_probes.is_empty() && raw_portfolio.len() == 1 {
            if expansions_used < max_probes_allowed {
                let mut added_any = false;
                for p_spec in requested_probes.into_iter().take(2) {
                    let ast_dir = match p_spec {
                        ContextProbeSpec::FileOrSymbol(rel) => {
                            AstProbeDirective::NeedFile { rel_path: rel }
                        }
                        ContextProbeSpec::ReadSymbol { file_hint, symbol } => {
                            AstProbeDirective::ReadSymbol { file_hint, symbol }
                        }
                        ContextProbeSpec::GrepSymbol(pat) => {
                            AstProbeDirective::GrepSymbol { pattern: pat }
                        }
                    };
                    if let Some((found_file_opt, probe_block)) =
                        current_index.resolve_ast_probe(&wt.path, &ast_dir)
                    {
                        if let Some(found_f) = found_file_opt
                            && current_index.files.contains_key(&found_f)
                            && !target_files.contains(&found_f)
                            && target_files.len() < 4
                        {
                            target_files.push(found_f);
                            added_any = true;
                        }
                        if !ast_probe_blocks.contains(&probe_block) && ast_probe_blocks.len() < 4 {
                            ast_probe_blocks.push(probe_block);
                            added_any = true;
                        }
                    } else if let AstProbeDirective::NeedFile { rel_path } = ast_dir
                        && wt.path.join(&rel_path).is_file()
                        && !dynamically_expanded_files.contains(&rel_path)
                    {
                        dynamically_expanded_files.push(rel_path);
                        added_any = true;
                    }
                }
                expansions_used += 1;
                if added_any {
                    if let Ok(trec) = deps.ledger.record_turn(
                        &req.session_id,
                        &req.agent_id,
                        turn_idx,
                        "context-expand",
                        &breakdown,
                        &turn_usage,
                        &lead_resp.wire,
                    ) {
                        let _ = deps.ledger.annotate_turn_verdict(
                            &trec.id,
                            &TurnRewardAnnotation {
                                episode_id: Some(episode_id.clone()),
                                assembled_thinking: lead_resp.thinking.clone(),
                                assembled_content: lead_resp.content.clone(),
                                verdict: "context_expand".into(),
                                ..Default::default()
                            },
                        );
                    }
                    cumulative_usage.accumulate(&turn_usage);
                    continue;
                }
            }
            let _ = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                turn_idx,
                stage_label,
                &breakdown,
                &turn_usage,
                &lead_resp.wire,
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

        // Stages 0-2 of Verifier Funnel (100% in RAM: fuzzy stage + skeleton graft + AST syntax + signature guard + dedup!)
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::ApplyingPatch,
        });

        let default_file = if is_greenfield_scaffolding {
            None
        } else if bundle.editable_files.len() == 1 {
            Some(bundle.editable_files[0].as_str())
        } else {
            None
        };

        let (survivors, repro_resp_opt, first_err_opt) = filter_and_dedup_candidates_in_ram(
            &wt.path,
            raw_portfolio,
            &locked_interface_sigs,
            |raw_text| {
                parse_and_stage_with_editable_inference(
                    &wt.path,
                    raw_text,
                    active_edit_format,
                    default_file,
                    &bundle.editable_files,
                    &current_index,
                )
            },
        );

        // Validate co-batched `R0` reproducer on unmodified HEAD before modifying worktree disk!
        if verified_reproducer.is_none()
            && let Some(repro_resp) = repro_resp_opt
            && let Some(lang) = repro_lang
            && let Some((repro_rel, repro_src)) =
                extract_reproducer_test_source(&repro_resp.content, lang == "rs")
        {
            let shared_cache = if lang == "rs" {
                Some(
                    deps.worktrees
                        .repo_root()
                        .join(".chamfer/cache/cargo-target"),
                )
            } else {
                None
            };
            let mentions_import = req.task_prompt.contains("ImportError")
                || req.task_prompt.contains("ModuleNotFoundError");
            if let Ok(ReproValidationStatus::VerifiedRedOnHead {
                rel_path, run_cmd, ..
            }) = validate_reproducer_on_head(
                deps.sandbox.as_ref(),
                &wt.path,
                &repro_rel,
                &repro_src,
                mentions_import,
                verify_cmd.as_deref(),
                shared_cache,
            )
            .await
            {
                verified_reproducer = Some((rel_path, repro_src, run_cmd));
            }
        }

        if survivors.is_empty() {
            let (is_parse_err, err_msg, err_resp) = first_err_opt.unwrap_or_else(|| {
                (
                    true,
                    "no valid edit blocks found in model output".into(),
                    lead_resp.clone(),
                )
            });
            let turn_rec = deps.ledger.record_turn(
                &req.session_id,
                &req.agent_id,
                turn_idx,
                stage_label,
                &breakdown,
                &turn_usage,
                &err_resp.wire,
            );
            if let Ok(ref rec) = turn_rec {
                let verdict = if is_parse_err {
                    "format_parse_error"
                } else if err_msg.contains("syntax error") {
                    "ast_syntax_error"
                } else if err_msg.contains("public signature")
                    || err_msg.contains("required public")
                {
                    "signature_violation"
                } else if err_msg.contains("zero net diff") {
                    "zero_diff"
                } else {
                    "anchor_mismatch"
                };
                let _ = deps.ledger.annotate_turn_verdict(
                    &rec.id,
                    &TurnRewardAnnotation {
                        episode_id: Some(episode_id.clone()),
                        assembled_thinking: err_resp.thinking.clone(),
                        assembled_content: err_resp.content.clone(),
                        verdict: verdict.into(),
                        reward_scalar: -0.8,
                        ..Default::default()
                    },
                );
            }
            cumulative_usage.accumulate(&turn_usage);

            // Interactive Safety Net for conversational replies (skipped when the user already confirmed "yes"
            // to a pending plan so Turn 1 forces real file blocks instead of looping in prose!)
            if req.interactive_chat_enabled
                && !is_confirming_pending_plan
                && turn_idx == 0
                && is_parse_err
                && !err_resp.content.trim().is_empty()
                && !looks_like_attempted_patch(&err_resp.content)
            {
                if let Ok(rec) = turn_rec {
                    deps.bus.publish(SessionEvent::WireExchangeRecorded {
                        agent_id: req.agent_id.clone(),
                        turn_id: rec.id,
                        request_preview: err_resp.wire.request_payload.chars().take(1200).collect(),
                        response_preview: err_resp
                            .wire
                            .response_payload
                            .chars()
                            .take(1200)
                            .collect(),
                        usage: turn_usage,
                    });
                }
                let note = if reply_proposes_plan_or_asks_confirmation(&err_resp.content) {
                    "\n\n(No files were modified yet — reply 'yes' to build this plan, or tell me any changes you'd like first.)"
                } else {
                    "\n\n(No files were modified — describe the concrete code change or @file when you want me to edit code.)"
                };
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
                    episode_id,
                    response_text: Some(format!("{}{note}", err_resp.content)),
                });
            }

            if !is_parse_err
                && (err_msg.contains("syntax error") || err_msg.contains("public signature"))
            {
                syntax_error_count += 1;
                repair_diagnostic = Some(err_msg.clone());
            } else if err_msg.contains("zero net diff") {
                last_turn_was_zero_diff = true;
                repair_diagnostic = Some(
                    "Previous edit was REJECTED because REPLACE was byte-identical to SEARCH (zero net diff). You MUST change the implementation logic inside REPLACE to fix the failing behavior — NEVER emit identical SEARCH and REPLACE blocks."
                        .into(),
                );
            } else if is_parse_err && is_confirming_pending_plan {
                repair_diagnostic = Some(format!(
                    "The user ALREADY confirmed execution ('{}') of the proposed plan. Do NOT output prose or ask yes/no again—emit valid {active_edit_format} code file blocks now.",
                    req.task_prompt.trim()
                ));
            } else if is_parse_err {
                // Incremental Multi-File Salvage: if a multi-file `WholeFile` response completed >=1 closed,
                // syntax-valid files before truncating on a trailing file, commit the completed files onto the
                // worktree immediately so the repair turn ONLY needs to generate the remaining incomplete file!
                let (completed_ops, truncated_file_opt) =
                    chamfer_patch::salvage_completed_whole_files(&err_resp.content, default_file);
                if !completed_ops.is_empty()
                    && let Some(trunc_path) = truncated_file_opt
                    && let Ok(partial_staged) =
                        chamfer_patch::stage_operations_on_worktree(&wt.path, &completed_ops)
                    && partial_staged
                        .modified_files
                        .iter()
                        .all(|(p, src)| chamfer_patch::validate_file_syntax(p, src).is_empty())
                {
                    for rel in partial_staged.modified_files.keys() {
                        initial_file_states
                            .entry(rel.clone())
                            .or_insert_with(|| std::fs::read_to_string(wt.path.join(rel)).ok());
                    }
                    let saved_names: Vec<String> =
                        partial_staged.modified_files.keys().cloned().collect();
                    commit_patch_set_to_disk(&wt.path, &partial_staged)?;
                    repair_diagnostic = Some(format!(
                        "INCREMENTAL PROGRESS SAVED: Completed file(s) [{}] are already written to disk—do NOT re-emit them. Now emit ONLY the complete `FILE: {trunc_path}` (and any remaining uncreated files) with a closed ``` fence.",
                        saved_names.join(", ")
                    ));
                } else {
                    repair_diagnostic = Some(format!(
                        "Edit format parse error: {err_msg}. Emit valid {active_edit_format} blocks with exact relative file paths and closed fences."
                    ));
                }
            } else {
                repair_diagnostic = Some(format!(
                    "Patch anchor mismatch: {err_msg}. Copy the exact lines from disk shown above into SEARCH."
                ));
            }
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

        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::CheckingSyntax,
        });

        // Snapshot baseline starter contents for all files touched by any surviving candidate
        let turn_entry_snapshot = capture_worktree_snapshot(&wt.path, &initial_file_states);
        for cand in &survivors {
            for rel in cand.staged.modified_files.keys() {
                initial_file_states
                    .entry(rel.clone())
                    .or_insert_with(|| std::fs::read_to_string(wt.path.join(rel)).ok());
            }
        }

        // Stage 3-4: Evaluate unique AST survivors against TamperGuard, Sandboxed Tests, & VerifiedReproducer!
        let mut best_turn_winner: Option<(
            CandidateScore,
            chamfer_patch::AppliedPatchSet,
            VerificationSummary,
            chamfer_core::GenerateResponse,
            Option<String>,
        )> = None;

        for cand in survivors {
            restore_worktree_snapshot(
                &wt.path,
                &initial_file_states,
                if turn_entry_snapshot.is_empty() {
                    None
                } else {
                    Some(&turn_entry_snapshot)
                },
            );
            commit_patch_set_to_disk(&wt.path, &cand.staged)?;

            if let Some(ref guard) = tamper_guard
                && let Err(tamper_err) = guard.verify_untampered(&wt.path)
            {
                let ver = VerificationSummary {
                    syntax_ok: true,
                    command_executed: verify_cmd.clone(),
                    tests_passed: 0,
                    tests_failed: 1,
                    distilled_failure: Some(tamper_err.to_string()),
                    sandboxed: true,
                    sandbox_backend: deps.sandbox.backend_name().into(),
                };
                let sc = CandidateScore {
                    reproducer_passed: false,
                    full_suite_clean: false,
                    compiled_clean: false,
                    tests_passed: 0,
                    neg_tests_failed: -999,
                    ast_cluster_votes: cand.ast_cluster_votes,
                    neg_anti_pattern_delta: -cand.static_delta.anti_pattern_delta,
                    neg_cyclomatic_delta: -cand.static_delta.cyclomatic_delta,
                    neg_diff_lines: -cand.static_delta.diff_changed_lines,
                };
                if best_turn_winner.as_ref().is_none_or(|w| sc > w.0) {
                    best_turn_winner = Some((
                        sc,
                        cand.staged,
                        ver,
                        cand.response,
                        Some(tamper_err.to_string()),
                    ));
                }
                continue;
            }

            let mut ver = VerificationSummary {
                syntax_ok: true,
                command_executed: verify_cmd.clone(),
                tests_passed: 1,
                tests_failed: 0,
                distilled_failure: None,
                sandboxed: req.verify_enabled,
                sandbox_backend: deps.sandbox.backend_name().into(),
            };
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
                            .join(".chamfer/cache/cargo-target"),
                    )
                } else {
                    None
                };
                let pre_verify_untracked = deps.worktrees.list_untracked_files(&wt);
                ver = run_sandboxed_verification(
                    deps.sandbox.as_ref(),
                    &wt.path,
                    cmd_str,
                    tamper_guard.as_ref(),
                    shared_cache,
                    120,
                )
                .await?;
                for post_rel in deps.worktrees.list_untracked_files(&wt) {
                    if !pre_verify_untracked.contains(&post_rel) {
                        let _ = std::fs::remove_file(wt.path.join(&post_rel));
                    }
                }
            }

            let full_clean = ver.tests_failed == 0 && ver.distilled_failure.is_none();
            let is_comp_err = is_compile_or_import_failure(&ver);

            // Check VerifiedRedOnHead reproducer if full suite passed!
            let mut repro_ok = false;
            let mut repro_fail_diag: Option<String> = None;
            if full_clean && let Some((ref r_rel, ref r_src, ref r_cmd)) = verified_reproducer {
                let r_full = wt.path.join(r_rel);
                if let Some(p) = r_full.parent() {
                    let _ = std::fs::create_dir_all(p);
                }
                let _ = std::fs::write(&r_full, r_src);
                let shared_cache = if r_cmd.contains("cargo ") {
                    Some(
                        deps.worktrees
                            .repo_root()
                            .join(".chamfer/cache/cargo-target"),
                    )
                } else {
                    None
                };
                if let Ok(r_ver) = run_sandboxed_verification(
                    deps.sandbox.as_ref(),
                    &wt.path,
                    r_cmd,
                    None,
                    shared_cache,
                    25,
                )
                .await
                {
                    if r_ver.tests_failed == 0 && r_ver.distilled_failure.is_none() {
                        repro_ok = true;
                    } else {
                        repro_fail_diag = r_ver.distilled_failure;
                    }
                }
                let _ = std::fs::remove_file(&r_full);
            } else if full_clean {
                repro_ok = true;
            }

            let sc = CandidateScore {
                reproducer_passed: repro_ok,
                full_suite_clean: full_clean,
                compiled_clean: !is_comp_err,
                tests_passed: ver.tests_passed,
                neg_tests_failed: -(ver.tests_failed as i64),
                ast_cluster_votes: cand.ast_cluster_votes,
                neg_anti_pattern_delta: -cand.static_delta.anti_pattern_delta,
                neg_cyclomatic_delta: -cand.static_delta.cyclomatic_delta,
                neg_diff_lines: -cand.static_delta.diff_changed_lines,
            };

            let early_perfect = repro_ok && full_clean;
            if best_turn_winner.as_ref().is_none_or(|w| sc > w.0) {
                best_turn_winner = Some((sc, cand.staged, ver, cand.response, repro_fail_diag));
            }
            if early_perfect {
                break;
            }
        }

        let (win_score, win_staged, mut ver, win_resp, repro_fail_diag) =
            best_turn_winner.expect("survivors was non-empty");

        // Commit winning candidate cleanly onto worktree disk
        restore_worktree_snapshot(
            &wt.path,
            &initial_file_states,
            if turn_entry_snapshot.is_empty() {
                None
            } else {
                Some(&turn_entry_snapshot)
            },
        );
        commit_patch_set_to_disk(&wt.path, &win_staged)?;
        restored_to_best_on_exit = false;

        let wt_diff = deps.worktrees.diff_worktree(&wt)?;
        turn_usage.accepted_diff_tokens = count_tokens(&wt_diff.unified_diff);
        let turn_rec = deps.ledger.record_turn(
            &req.session_id,
            &req.agent_id,
            turn_idx,
            stage_label,
            &breakdown,
            &turn_usage,
            &win_resp.wire,
        )?;
        cumulative_usage.accumulate(&turn_usage);

        deps.bus.publish(SessionEvent::WireExchangeRecorded {
            agent_id: req.agent_id.clone(),
            turn_id: turn_rec.id.clone(),
            request_preview: win_resp.wire.request_payload.chars().take(1200).collect(),
            response_preview: win_resp.wire.response_payload.chars().take(1200).collect(),
            usage: turn_usage,
        });

        deps.bus.publish(SessionEvent::PatchUpdated {
            agent_id: req.agent_id.clone(),
            files_changed: wt_diff.changed_files.clone(),
            unified_diff: wt_diff.unified_diff.clone(),
        });

        // If regression tests passed on HEAD, but the VerifiedRedOnHead bug reproducer still failed,
        // prevent a false-green exit on Turn 0 and feed the reproducer's stack trace into Turn 1!
        if win_score.full_suite_clean
            && !win_score.reproducer_passed
            && func_attempt < req.max_retries
            && let Some(r_diag) = repro_fail_diag
        {
            ver.tests_failed = 1;
            ver.distilled_failure = Some(format!(
                "Existing regression tests passed, but bug reproducer test still FAILED:\n{r_diag}"
            ));
        }

        last_verification = ver.clone();
        deps.bus.publish(SessionEvent::VerificationUpdated {
            agent_id: req.agent_id.clone(),
            summary: ver.clone(),
        });

        if ver.tests_failed > 0 || ver.distilled_failure.is_some() {
            let is_compile_err = is_compile_or_import_failure(&ver);
            let mut diag_msg = ver.distilled_failure.clone().unwrap_or_default();
            let cur_compile_fp = if is_compile_err && ver.tests_passed == 0 {
                Some(compile_error_fingerprint(&diag_msg))
            } else {
                None
            };
            let _ = deps.ledger.annotate_turn_verdict(
                &turn_rec.id,
                &TurnRewardAnnotation {
                    episode_id: Some(episode_id.clone()),
                    assembled_thinking: win_resp.thinking,
                    assembled_content: win_resp.content,
                    verdict: if is_compile_err {
                        "compile_error".into()
                    } else {
                        "ut_failed".into()
                    },
                    tests_passed: ver.tests_passed,
                    tests_failed: ver.tests_failed,
                    error_fingerprint: cur_compile_fp.clone(),
                    reward_scalar: if is_compile_err { -0.3 } else { 0.0 },
                },
            );

            let score = (
                !is_compile_err,
                ver.tests_passed,
                -(ver.tests_failed as i64),
            );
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

        let _ = deps.ledger.annotate_turn_verdict(
            &turn_rec.id,
            &TurnRewardAnnotation {
                episode_id: Some(episode_id.clone()),
                assembled_thinking: win_resp.thinking,
                assembled_content: win_resp.content,
                verdict: "ut_passed".into(),
                tests_passed: ver.tests_passed,
                tests_failed: 0,
                error_fingerprint: None,
                reward_scalar: 1.0,
            },
        );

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

    // Compute static quality score (0..100) for anti-reward-hacking Dream LoRA filtering
    let mut total_anti = 0i32;
    let mut total_unsafe = 0i32;
    for rel in &final_diff.changed_files {
        if let Ok(src) = std::fs::read_to_string(wt.path.join(rel)) {
            let m = compute_static_code_metrics(rel, &src);
            total_anti += m.anti_pattern_count;
            total_unsafe += m.unsafe_block_count;
        }
    }
    let quality_score =
        (100.0 - (total_anti as f64 * 4.0) - (total_unsafe as f64 * 25.0)).clamp(0.0, 100.0);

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

    // Record episodic trace for `chamfer-dreamd` offline consolidation & Pass-4 LoRA!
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
    let _ = deps
        .ledger
        .annotate_episode_quality(&episode_id, Some(quality_score), true, false);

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

    let has_prior_conversation = !req.conversation_history.is_empty();
    let pending_plan_active = has_pending_unexecuted_plan(&req.conversation_history);

    // 1) Instant `<2 ms`, `0`-token response for casual greetings (only when no active conversation/plan is underway!)
    if req.explicit_files.is_empty() && clean_words.len() <= 5 && !pending_plan_active {
        const PURE_GREETINGS: &[&str] = &[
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
            "ping",
            "are you there",
            "who are you",
            "what can you do",
        ];
        const COLD_ACKS: &[&str] = &[
            "thanks",
            "thank you",
            "thx",
            "ok",
            "okay",
            "cool",
            "nice",
            "great",
            "awesome",
        ];
        if PURE_GREETINGS.contains(&normalized.as_str())
            || (!has_prior_conversation && COLD_ACKS.contains(&normalized.as_str()))
        {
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

    // 4) Multi-turn interactive conversation continuity:
    //    - Pure rejection ("no", "cancel", "stop") of a pending plan routes to conversational `FolderInquiry`
    //      with full history so the assistant acknowledges without touching files.
    //    - Affirmative confirmation ("yes", "ok", "go ahead", "proceed") or non-question plan refinements
    //      ("no, use vanilla html and js", "option 1", "with dark mode") route directly to `CodeEdit`!
    if has_prior_conversation {
        if is_pure_plan_rejection(&normalized) {
            return PromptExecutionKind::FolderInquiry;
        }
        let has_substantive_prior = req.conversation_history.iter().any(|t| {
            t.awaiting_code_action
                || !t.files_changed.is_empty()
                || (!t.assistant_reply.trim().is_empty()
                    && !t.assistant_reply.starts_with("Hi! I'm Chamfer"))
        });
        if pending_plan_active
            || (has_substantive_prior && is_affirmative_confirmation(&clean_words, &normalized))
        {
            return PromptExecutionKind::CodeEdit;
        }
    }

    // 5) Read-only analysis phrases without direct mutation verbs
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

    // 6) In interactive mode, if the prompt contains NO code-editing verbs and NO explicit `@file` pins,
    //    answer conversationally (e.g. "Hello friend", "architecture details") instead of failing codegen!
    if req.interactive_chat_enabled && !has_edit_verb && req.explicit_files.is_empty() {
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
        "make",
        "set",
        "improve",
        "insert",
        "append",
        "prepend",
        "drop",
        "adjust",
        "extend",
        "include",
        "ensure",
        "wrap",
        "unwrap",
        "document",
        "comment",
        "uncomment",
        "switch",
        "use",
        "integrate",
        "connect",
        "hook",
        "style",
        "align",
        "polish",
        "harden",
        "validate",
        "sanitize",
        "sort",
        "filter",
        "debounce",
        "throttle",
        "cache",
        "log",
        "export",
        "import",
        "install",
        "pin",
        "restore",
        "revert",
        "develop",
        "design",
        "setup",
        "initialize",
        "init",
        "bootstrap",
        "craft",
    ];
    words.iter().any(|w| EDIT_VERBS.contains(&w.as_str()))
}

pub fn reply_proposes_plan_or_asks_confirmation(reply: &str) -> bool {
    let trimmed = reply.trim();
    if trimmed.is_empty() || trimmed.starts_with("Hi! I'm Chamfer") {
        return false;
    }
    if trimmed.ends_with('?') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    [
        "yes/no",
        "yes or no",
        "(y/n)",
        "would you like",
        "do you want",
        "shall i",
        "should i",
        "want me to",
        "ready to proceed",
        "let me know if you want",
        "confirm",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

pub fn has_pending_unexecuted_plan(history: &[ConversationTurnSummary]) -> bool {
    for turn in history.iter().rev() {
        if !turn.files_changed.is_empty() {
            return false;
        }
        if turn.awaiting_code_action {
            return true;
        }
    }
    false
}

fn is_pure_plan_rejection(normalized: &str) -> bool {
    matches!(
        normalized,
        "no" | "nope"
            | "nah"
            | "no thanks"
            | "no thank you"
            | "cancel"
            | "stop"
            | "abort"
            | "nevermind"
            | "never mind"
            | "dont"
            | "don't"
            | "do not"
            | "not yet"
            | "wait"
    )
}

pub fn is_affirmative_confirmation(clean_words: &[String], normalized: &str) -> bool {
    if matches!(
        normalized,
        "yes"
            | "yep"
            | "yeah"
            | "yup"
            | "y"
            | "si"
            | "sure"
            | "sure thing"
            | "ok"
            | "okay"
            | "k"
            | "go ahead"
            | "proceed"
            | "do it"
            | "do that"
            | "lets do it"
            | "let's do it"
            | "sounds good"
            | "looks good"
            | "lgtm"
            | "approved"
            | "approve"
            | "confirm"
            | "confirmed"
            | "please do"
            | "yes please"
            | "ok please"
            | "go for it"
            | "ship it"
            | "continue"
            | "start"
            | "build it"
            | "implement it"
    ) {
        return true;
    }
    clean_words.first().is_some_and(|first| {
        matches!(
            first.as_str(),
            "yes" | "yep" | "yeah" | "yup" | "si" | "sure" | "ok" | "okay" | "proceed" | "confirm"
        )
    })
}

/// Counts non-manifest, non-config production code files and their total lines so boilerplate starter templates
/// (e.g. `npm create vite` with `package.json`, `vite.config.js`, `index.html`, `src/main.jsx`, `src/App.jsx`)
/// are recognized as greenfield/starter workspaces rather than mature single-file codebases!
pub fn starter_code_file_stats(repo_index: &RepoIndex) -> (usize, usize) {
    let mut code_files = 0usize;
    let mut code_lines = 0usize;
    for (rel, info) in &repo_index.files {
        let low = rel.to_ascii_lowercase();
        let fname = low.rsplit('/').next().unwrap_or(&low);
        let is_meta_or_cfg = matches!(
            fname,
            "package.json"
                | "package-lock.json"
                | "pnpm-lock.yaml"
                | "yarn.lock"
                | "cargo.toml"
                | "cargo.lock"
                | "pyproject.toml"
                | "requirements.txt"
                | "index.html"
                | "makefile"
        ) || fname.starts_with("readme")
            || fname.starts_with("tsconfig")
            || fname.starts_with("jsconfig")
            || fname.starts_with("vite.config.")
            || fname.starts_with("next.config.")
            || fname.starts_with("tailwind.config.")
            || fname.starts_with("postcss.config.")
            || fname.starts_with("eslint")
            || fname.ends_with(".md")
            || fname.ends_with(".css")
            || fname.ends_with(".svg");
        if !is_meta_or_cfg {
            code_files += 1;
            code_lines += info.line_count;
        }
    }
    (code_files, code_lines)
}

pub fn is_greenfield_scaffolding_goal(goal_text: &str, repo_index: &RepoIndex) -> bool {
    let (code_files, code_lines) = starter_code_file_stats(repo_index);
    if code_files > 5 || code_lines > 260 {
        return false;
    }
    let lower = goal_text.to_ascii_lowercase();
    if lower.contains("single file")
        || lower.contains("one file")
        || lower.contains("in a single ")
        || lower.contains("monolithic")
    {
        return false;
    }
    let has_create = lower.contains("create ")
        || lower.contains("build ")
        || lower.contains("scaffold")
        || lower.contains("bootstrap")
        || lower.contains("make ")
        || lower.contains("generate ")
        || lower.contains("develop ")
        || lower.contains("implement ");
    let has_app_noun = lower.contains("webapp")
        || lower.contains("web app")
        || lower.contains("app")
        || lower.contains("website")
        || lower.contains("application")
        || lower.contains("project")
        || lower.contains("frontend")
        || lower.contains("backend")
        || lower.contains("fullstack")
        || lower.contains("full-stack")
        || lower.contains("shop")
        || lower.contains("store")
        || lower.contains("dashboard")
        || lower.contains("portal")
        || lower.contains("platform")
        || lower.contains("from scratch");
    has_create && has_app_noun
}

/// Built-in default software-architecture guidance preventing single-file "god-component" monoliths
/// (such as dumping components, mock data, API clients, and domain state all into `App.jsx`).
/// Automatically adapts module conventions to the detected workspace stack (`React JSX`, `React TSX`, `Python`, `Rust`, or `Web ES Modules`).
pub fn default_modular_architecture_guidance(repo_index: &RepoIndex, _goal_text: &str) -> String {
    let has_jsx_app = repo_index
        .files
        .keys()
        .any(|p| p.ends_with("App.jsx") || p.ends_with(".jsx"));
    let has_tsx_or_ts = repo_index.files.keys().any(|p| {
        p.ends_with("App.tsx")
            || p.ends_with(".tsx")
            || p.ends_with("tsconfig.json")
            || p.ends_with(".ts")
    });

    let stack_hint = if has_jsx_app && !has_tsx_or_ts {
        "Detected React JSX workspace: emit separate `.js`/`.jsx` modules (`src/data/` or `src/mocks/`, `src/api/` or `src/services/`, `src/components/*.jsx`) and keep `src/App.jsx` as a thin composition root importing them."
    } else if has_tsx_or_ts {
        "Detected TypeScript/TSX workspace: emit separate `.ts`/`.tsx` modules (`src/types/`, `src/data/` or `src/mocks/`, `src/api/` or `src/services/`, `src/components/*.tsx`) and keep the root `App.tsx`/`main.ts` thin."
    } else {
        "Separate distinct layers across focused files (`data/` or `mocks/`, `api/` or `services/`, `components/` or domain modules, plus a thin entrypoint)—never combine everything into one monolithic file."
    };

    format!(
        "ARCHITECTURE_STANDARDS (Default Modular Layout — NEVER put components, mocks, API logic, and state all inside a single god-file like App.jsx/main.*):\n\
- {stack_hint}\n\
- Data & Mocks: isolate seed datasets, mock catalogs, fixtures, and schemas in dedicated `data/` or `mocks/` modules.\n\
- API & Domain Logic: isolate API clients, fetch/service handlers, business rules, and reusable state hooks in `api/`, `services/`, or `hooks/`.\n\
- Focused UI / Feature Modules: give each distinct component or view its own file under `components/` (~150 lines max) and emit a separate `FILE: <relative_path>` block for EVERY created or updated file.\n"
    )
}

fn strip_synthetic_chamfer_footer(raw: &str) -> &str {
    if let Some((before, _)) = raw.split_once("\n\n(No files were modified") {
        before.trim()
    } else {
        raw.trim()
    }
}

pub fn build_conversation_turn_summary(
    user_prompt: &str,
    had_code_edit_intent: bool,
    status: &str,
    files_changed: &[String],
    response_text: Option<&str>,
    distilled_failure: Option<&str>,
) -> ConversationTurnSummary {
    let cleaned_resp = response_text
        .map(strip_synthetic_chamfer_footer)
        .filter(|s| !s.is_empty());
    let assistant_reply = if !files_changed.is_empty() {
        format!("Applied verified edits to: {}", files_changed.join(", "))
    } else if let Some(txt) = cleaned_resp {
        txt.chars().take(2400).collect::<String>()
    } else if let Some(fail) = distilled_failure.filter(|s| !s.trim().is_empty()) {
        format!(
            "Edit attempt failed verification: {}",
            fail.trim().chars().take(600).collect::<String>()
        )
    } else {
        format!("Completed with status: {status}")
    };
    let is_static_greeting = assistant_reply.starts_with("Hi! I'm Chamfer");
    let awaiting_code_action = files_changed.is_empty()
        && !is_static_greeting
        && (had_code_edit_intent || reply_proposes_plan_or_asks_confirmation(&assistant_reply));
    ConversationTurnSummary {
        user_prompt: user_prompt.trim().to_string(),
        assistant_reply,
        awaiting_code_action,
        files_changed: files_changed.to_vec(),
    }
}

/// Synthesizes `(effective_coder_task, is_confirming_pending_plan, combined_repomap_query)` from
/// `req.task_prompt` and `req.conversation_history`. Returns `req.task_prompt` untouched when
/// `conversation_history` is empty so stateless single-shot benchmarks pay `0` extra tokens.
pub fn render_coder_task_with_conversation(req: &AgentRunRequest) -> (String, bool, String) {
    if req.conversation_history.is_empty() {
        let t = req.task_prompt.clone();
        return (t.clone(), false, t);
    }
    let pending_plan = has_pending_unexecuted_plan(&req.conversation_history);
    let start_idx = req.conversation_history.len().saturating_sub(4);
    let recent = &req.conversation_history[start_idx..];

    let mut query_parts: Vec<String> = Vec::new();
    let mut ctx_block = String::from("PRIOR_CONVERSATION_CONTEXT:\n");
    for (idx, turn) in recent.iter().enumerate() {
        let is_latest = idx + 1 == recent.len();
        if !turn.user_prompt.is_empty() {
            query_parts.push(turn.user_prompt.clone());
        }
        if !turn.files_changed.is_empty() {
            query_parts.push(turn.files_changed.join(" "));
        }
        let max_chars = if is_latest { 2000 } else { 700 };
        let clipped_reply: String = turn.assistant_reply.chars().take(max_chars).collect();
        ctx_block.push_str(&format!(
            "[Turn {}] User: {}\n[Turn {}] Assistant: {}\n",
            idx + 1,
            turn.user_prompt,
            idx + 1,
            clipped_reply
        ));
    }
    query_parts.push(req.task_prompt.clone());
    let combined_query = query_parts.join(" ");

    let effective_task = if pending_plan {
        let anchor_goal = recent
            .iter()
            .rev()
            .find(|t| t.awaiting_code_action && !t.user_prompt.is_empty())
            .map(|t| t.user_prompt.as_str())
            .unwrap_or(req.task_prompt.trim());
        format!(
            "{anchor_goal}\n\n{ctx_block}\nUSER_CONFIRMATION_OR_REFINEMENT: {}\nEXECUTION_DIRECTIVE: The user confirmed/refined the proposed plan above. Implement the full solution NOW by emitting complete code file blocks—do NOT repeat the prose plan or ask yes/no again.",
            req.task_prompt.trim()
        )
    } else {
        format!("{}\n\n{ctx_block}", req.task_prompt.trim())
    };
    (effective_task, pending_plan, combined_query)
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
    if !req.conversation_history.is_empty() && !req.task_prompt.trim().is_empty() {
        deps.bus.publish(SessionEvent::StreamContent {
            agent_id: req.agent_id.clone(),
            delta: format!("> {}\n\n", req.task_prompt.trim()),
        });
    }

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

    let mut history_for_meter = String::new();
    let start_h = req.conversation_history.len().saturating_sub(4);
    for turn in &req.conversation_history[start_h..] {
        history_for_meter.push_str(&turn.user_prompt);
        history_for_meter.push('\n');
        let clipped: String = turn.assistant_reply.chars().take(1200).collect();
        history_for_meter.push_str(&clipped);
        history_for_meter.push('\n');
    }
    let task_block = format!("USER_QUESTION:\n{clean_question}");
    let breakdown = meter_prompt_breakdown(
        sys_prompt,
        &history_for_meter,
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

    let mut messages = vec![ChatMessage::system(sys_prompt)];
    for turn in &req.conversation_history[start_h..] {
        if !turn.user_prompt.trim().is_empty() {
            messages.push(ChatMessage::user(turn.user_prompt.clone()));
            let clipped_reply: String = turn.assistant_reply.chars().take(1600).collect();
            messages.push(ChatMessage::assistant(clipped_reply));
        }
    }
    messages.push(ChatMessage::user(user_msg));

    let gen_req = GenerateRequest {
        model: active_model_spec.clone(),
        messages,
        temperature: 0.1,
        num_ctx: safe_num_ctx,
        max_output_tokens: Some(max_out_tokens),
        thinking: req.thinking_override.unwrap_or(ThinkingMode::Off),
        response_format: None,
        tools: None,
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
                        set_op_file_path(op, resolved);
                    } else if matches.len() > 1 {
                        // Duplicate basename disambiguation (e.g. SymPy's two `normalforms.py` files):
                        // probe which matching candidate actually satisfies the edit hunk on disk!
                        let mut matching_cands = Vec::new();
                        for cand in &matches {
                            if let Ok(disk_src) = std::fs::read_to_string(worktree_root.join(cand))
                                && apply_operation_to_buffer(Some(&disk_src), op).is_ok()
                            {
                                matching_cands.push((*cand).clone());
                            }
                        }
                        if matching_cands.len() == 1 {
                            set_op_file_path(op, matching_cands.remove(0));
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

fn set_op_file_path(op: &mut chamfer_patch::FileEditOperation, resolved: String) {
    match op {
        chamfer_patch::FileEditOperation::SearchReplace { file_path, .. }
        | chamfer_patch::FileEditOperation::UnifiedDiffHunk { file_path, .. }
        | chamfer_patch::FileEditOperation::WholeFile { file_path, .. } => {
            *file_path = resolved;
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
        if all_lines.len() <= 165 {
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
                || trimmed.contains("+=")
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
