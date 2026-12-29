use crate::pipeline::{
    AgentRunRequest, CascadeTier, PromptExecutionKind, RuntimeDeps, classify_prompt_intent,
    render_coder_task_with_conversation, run_single_agent_pipeline,
};
use anyhow::Result;
use chamfer_context::RepoIndex;
use chamfer_core::{
    AgentStage, ChatMessage, ExecutionReceipt, GenerateRequest, HeadlessExitCode, LlmProvider,
    SessionEvent, ThinkingMode, TokenBreakdown, TokenUsage, VerificationSummary,
};
use chamfer_llm::PricingRegistry;
use chamfer_sandbox::TestTamperGuard;
use chamfer_vcs::{CombineTier, WorktreeHandle, combine_agent_worktrees};
use chamfer_verify::{detect_verify_command, run_sandboxed_verification};
use futures::future::join_all;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedSubagentSpec {
    pub wave: usize,
    pub owned_files: Vec<String>,
    pub objective: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousSubagentPlan {
    pub shared_contract: Option<String>,
    pub subagents: Vec<PlannedSubagentSpec>,
    pub planner_usage: TokenUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentExecutionSummary {
    pub agent_id: String,
    pub wave: usize,
    pub owned_files: Vec<String>,
    pub files_changed: Vec<String>,
    pub status: String,
    pub tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousExecutionOutcome {
    /// `"direct"` when handled by a single agent, `"subagents"` when planned & coordinated across subagents.
    pub execution_mode: String,
    pub shared_contract: Option<String>,
    pub subagents: Vec<SubagentExecutionSummary>,
    pub combine_tier: Option<String>,
    pub integration_repaired: bool,
    pub receipt: ExecutionReceipt,
    pub response_text: Option<String>,
}

pub fn is_non_production_or_test_path(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    let fname = lower.rsplit('/').next().unwrap_or(&lower);
    lower.starts_with("tests/")
        || lower.starts_with("test/")
        || lower.contains("/tests/")
        || lower.contains("/__tests__/")
        || fname.starts_with("test_")
        || fname.ends_with("_test.py")
        || fname.ends_with("_test.rs")
        || fname.ends_with("_test.go")
        || fname.ends_with(".test.ts")
        || fname.ends_with(".test.js")
        || fname.ends_with(".spec.ts")
        || fname.ends_with(".spec.js")
        || fname == "conftest.py"
}

fn production_files_in_index(repo_index: &RepoIndex) -> Vec<String> {
    repo_index
        .files
        .iter()
        .filter(|(rel, info)| {
            if is_non_production_or_test_path(rel) {
                return false;
            }
            let fname = rel.rsplit('/').next().unwrap_or(rel);
            !(fname == "__init__.py" && info.definitions.is_empty() && info.line_count <= 5)
        })
        .map(|(rel, _)| rel.clone())
        .collect()
}

/// Detects explicit multi-file / full-application greenfield creation requests (e.g. "create a full webapp for a shop")
/// where decomposing across 2-4 file-scoped subagent waves avoids monolithic single-turn truncation!
pub fn is_greenfield_multi_file_app_goal(raw_prompt: &str) -> bool {
    let lower = raw_prompt.to_ascii_lowercase();
    let word_cnt = lower.split_whitespace().count();
    if word_cnt < 5 {
        return false;
    }
    let has_create = lower.contains("create ")
        || lower.contains("build ")
        || lower.contains("scaffold")
        || lower.contains("bootstrap")
        || lower.contains("develop ");
    let has_multi_qualifier = lower.contains("full webapp")
        || lower.contains("full web app")
        || lower.contains("full app")
        || lower.contains("complete webapp")
        || lower.contains("complete web app")
        || lower.contains("full-stack")
        || lower.contains("fullstack")
        || lower.contains("multi-file")
        || lower.contains("multifile")
        || lower.contains("e-commerce")
        || lower.contains("ecommerce");
    has_create && has_multi_qualifier
}

/// Fast 0-ms repo-aware pre-filter:
/// - Never invokes the planner on questions/greetings, 1-file `@pin` prompts, or prompts
///   uniquely referencing symbols inside a single production file.
/// - Automatically triggers the planner WITHOUT needing `"subagent"` or `@file` hints whenever the prompt
///   creates a multi-file greenfield app or touches >=2 production modules/stems.
pub fn should_evaluate_autonomous_subagents(
    raw_prompt: &str,
    pins: &[String],
    repo_index: &RepoIndex,
    force_subagents: bool,
) -> bool {
    if force_subagents {
        return true;
    }
    if pins.len() == 1 {
        return false;
    }
    let prod_files = production_files_in_index(repo_index);
    if prod_files.len() < 2 {
        return pins.is_empty() && is_greenfield_multi_file_app_goal(raw_prompt);
    }
    if pins.len() >= 2 {
        return true;
    }

    let semi_clauses = raw_prompt
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .count();
    if semi_clauses >= 2 {
        return true;
    }

    let lower = raw_prompt.to_ascii_lowercase();
    if lower.contains("subagent")
        || lower.contains("sub-agent")
        || lower.contains("in parallel")
        || lower.contains("parallel")
        || lower.contains("split into")
    {
        return true;
    }

    let prompt_words: Vec<String> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 3)
        .map(ToString::to_string)
        .collect();
    if prompt_words.len() < 6 {
        return false;
    }

    // Score which production files match the prompt by symbol definition or filename stem prefix!
    let mut symbol_matched_files = BTreeSet::new();
    let mut stem_matched_files = BTreeSet::new();

    for rel in &prod_files {
        if let Some(indexed) = repo_index.files.get(rel) {
            for def in &indexed.definitions {
                let d_low = def.name.to_ascii_lowercase();
                if d_low.len() >= 4 && lower.contains(&d_low) {
                    symbol_matched_files.insert(rel.clone());
                }
            }
        }

        let stem = Path::new(rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(
            stem.as_str(),
            "lib" | "main" | "mod" | "index" | "app" | "utils" | "common" | "types" | "__init__"
        ) {
            continue;
        }
        // Match full stem tokens (e.g. `token_bucket` -> `token` + `bucket`, or 5-char root `validat` <-> `validators`/`validation`)
        let stem_parts: Vec<&str> = stem.split('_').filter(|p| p.len() >= 4).collect();
        let matched_stem = if stem_parts.len() >= 2 {
            stem_parts
                .iter()
                .all(|part| prompt_words.iter().any(|pw| stems_share_root(pw, part)))
        } else if let Some(single) = stem_parts.first() {
            prompt_words.iter().any(|pw| stems_share_root(pw, single))
        } else {
            false
        };
        if matched_stem {
            stem_matched_files.insert(rel.clone());
        }
    }

    let mut all_matched = symbol_matched_files.clone();
    all_matched.extend(stem_matched_files.iter().cloned());

    // Unprompted multi-module match: user's prompt references concepts from 2+ distinct production files!
    if all_matched.len() >= 2 {
        return true;
    }

    // Fast false-positive guard: if the prompt explicitly names a symbol in ONLY 1 production file
    // and touches 0 other production file stems, keep it 100% direct in 0 ms!
    if symbol_matched_files.len() == 1 && all_matched.len() == 1 {
        return false;
    }

    // Multi-deliverable linguistic check for prompts whose domain terms don't literally match filenames
    let word_count = raw_prompt.split_whitespace().count();
    if word_count < 9 {
        return false;
    }
    lower.contains(" and ")
        || lower.contains(" as well as ")
        || lower.contains(" both ")
        || lower.contains(" across ")
        || (lower.contains("1.") && lower.contains("2."))
        || (lower.contains("1)") && lower.contains("2)"))
}

fn stems_share_root(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let min_len = a.len().min(b.len());
    if min_len < 4 {
        return false;
    }
    let prefix_len = min_len.min(5);
    a.get(..prefix_len) == b.get(..prefix_len)
}

/// RepoMap-Grounded Autonomous Architect Planner:
/// Inspects production module AST signatures (plus any locked test contract imports) and decides whether
/// `main` should handle `goal` directly (`Ok(None)`) or coordinate 2-4 file-scoped subagents (`Ok(Some)`).
#[allow(clippy::too_many_arguments)]
pub async fn plan_autonomous_subagents(
    deps: &RuntimeDeps,
    work_root: &Path,
    session_id: &str,
    model_spec: &str,
    llm: Arc<dyn LlmProvider>,
    goal: &str,
    explicit_pins: &[String],
    force_subagents: bool,
) -> Result<Option<AutonomousSubagentPlan>> {
    let repo_index = RepoIndex::build(work_root)?;
    let prod_files = production_files_in_index(&repo_index);

    // Explicit `;`-delimited subtasks
    let semi_parts: Vec<String> = goal
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if semi_parts.len() >= 2 && prod_files.len() >= 2 {
        let mut specs = Vec::new();
        for (i, part) in semi_parts.into_iter().take(4).enumerate() {
            let inferred = infer_owned_files_from_text(&part, &prod_files, i);
            specs.push(PlannedSubagentSpec {
                wave: 0,
                owned_files: inferred,
                objective: part,
            });
        }
        if let Some(valid) = sanitize_and_validate_subagents(specs, &prod_files, force_subagents) {
            return Ok(Some(AutonomousSubagentPlan {
                shared_contract: None,
                subagents: valid,
                planner_usage: TokenUsage::default(),
            }));
        }
    }

    let is_starter_app_scaffold =
        crate::pipeline::is_greenfield_scaffolding_goal(goal, &repo_index)
            && lower_is_webapp_scaffold(goal);
    if prod_files.len() < 2 || is_starter_app_scaffold {
        if !force_subagents && !is_greenfield_multi_file_app_goal(goal) {
            return Ok(None);
        }
        let existing_list: Vec<String> = repo_index.files.keys().take(12).cloned().collect();
        return plan_greenfield_subagent_waves_with_files(
            deps,
            session_id,
            model_spec,
            llm,
            goal,
            &existing_list,
        )
        .await;
    }

    let priors = deps.ledger.list_repomap_priors().unwrap_or_default();
    let (ranked, _) = repo_index.rank_and_render_repomap(goal, explicit_pins, &priors, 600);

    let mut ordered_prod: Vec<String> = ranked
        .into_iter()
        .filter(|r| prod_files.contains(r))
        .collect();
    for pf in &prod_files {
        if !ordered_prod.contains(pf) {
            ordered_prod.push(pf.clone());
        }
    }

    let mut modules_block = String::from("PRODUCTION_MODULES:\n");
    for rel in ordered_prod.iter().take(18) {
        if let Some(info) = repo_index.files.get(rel) {
            if info.definitions.is_empty() {
                modules_block.push_str(&format!("- {rel} ({} lines)\n", info.line_count));
            } else {
                let sigs: Vec<String> = info
                    .definitions
                    .iter()
                    .take(6)
                    .map(|d| d.signature.clone())
                    .collect();
                modules_block.push_str(&format!("- {rel}: {}\n", sigs.join(" ; ")));
            }
        }
    }

    let sys = if force_subagents {
        "You are Chamfer's Lead Architect. Route GOAL across 2 to 4 file-scoped subagents over PRODUCTION_MODULES.\n\
Output format:\n\
MODE: SUBAGENTS\n\
CONTRACT: <1-line exact shared function/type signatures across modules, or NONE>\n\
SUBAGENT: wave=0 | files=<path1> | <high-level scope from GOAL for path1 (do NOT invent formulas or numbers not in GOAL)>\n\
SUBAGENT: wave=0 | files=<path2> | <high-level scope from GOAL for path2 (do NOT invent formulas or numbers not in GOAL)>\n\
Use wave=0 for independent parallel modules, or wave=0 then wave=1 if wave=1 imports new types added in wave=0. Never assign test files to `files=`."
    } else {
        "You are Chamfer's Lead Architect. Decide whether GOAL should run as ONE single-agent edit (`MODE: DIRECT`) or route across 2 to 4 file-scoped subagents (`MODE: SUBAGENTS`).\n\
Rules:\n\
1. Output `MODE: DIRECT` if GOAL only needs edits in ONE production file or modifies a single class/function.\n\
2. Output `MODE: SUBAGENTS` when GOAL requires implementing or modifying 2 or more distinct production files in PRODUCTION_MODULES.\n\
3. Each SUBAGENT must own disjoint `files=` from PRODUCTION_MODULES (never assign test files to `files=`).\n\
4. State each subagent's scope strictly using the user's GOAL wording—NEVER guess or invent numerical formulas, rates, or constants not explicitly written in GOAL (each subagent reads its file's own docstrings & unit tests directly).\n\
5. Write `CONTRACT:` ONLY for existing or cross-module function/method signatures (names & types), or `NONE`.\n\n\
Exact output format:\n\
MODE: DIRECT\n\
-- OR --\n\
MODE: SUBAGENTS\n\
CONTRACT: <exact shared function/type signatures, or NONE>\n\
SUBAGENT: wave=0 | files=<prod_path_1> | <concise module scope from GOAL>\n\
SUBAGENT: wave=0 | files=<prod_path_2> | <concise module scope from GOAL>"
    };

    let user_msg = format!("{modules_block}\nGOAL:\n{goal}");

    let (prov_name, _) = chamfer_llm::PricingRegistry::split_model_spec(model_spec);
    let enum_files: Vec<String> = ordered_prod.iter().take(18).cloned().collect();
    let use_json_schema = prov_name == "vllm" && !enum_files.is_empty();
    let planner_schema = if use_json_schema {
        let mode_enum = if force_subagents {
            serde_json::json!(["SUBAGENTS"])
        } else {
            serde_json::json!(["DIRECT", "SUBAGENTS"])
        };
        Some(serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "chamfer_subagent_plan",
                "strict": true,
                "schema": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["mode", "contract", "subagents"],
                    "properties": {
                        "mode": { "type": "string", "enum": mode_enum },
                        "contract": { "type": "string" },
                        "subagents": {
                            "type": "array",
                            "maxItems": 4,
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["wave", "files", "objective"],
                                "properties": {
                                    "wave": { "type": "integer", "enum": [0, 1, 2] },
                                    "files": {
                                        "type": "array",
                                        "minItems": 1,
                                        "maxItems": 3,
                                        "items": { "type": "string", "enum": enum_files }
                                    },
                                    "objective": { "type": "string" }
                                }
                            }
                        }
                    }
                }
            }
        }))
    } else {
        None
    };

    let req = GenerateRequest {
        model: model_spec.to_string(),
        messages: vec![ChatMessage::system(sys), ChatMessage::user(user_msg)],
        temperature: 0.0,
        num_ctx: 8192,
        max_output_tokens: Some(420),
        thinking: ThinkingMode::Off,
        response_format: planner_schema,
        tools: None,
    };

    let resp = match llm.generate(req).await {
        Ok(r) => r,
        Err(_) => {
            return Ok(deterministic_multi_module_stub_plan(
                &repo_index,
                work_root,
                goal,
                &prod_files,
                TokenUsage::default(),
            ));
        }
    };

    let _ = deps.ledger.record_turn(
        session_id,
        "main",
        0,
        "plan-subagents",
        &TokenBreakdown::default(),
        &resp.usage,
        &resp.wire,
    );

    let (contract, raw_specs, explicit_direct) =
        parse_planner_response_with_mode(&resp.content, &prod_files);

    if !force_subagents && explicit_direct {
        // Guard against 4B planner false-negative collapse to `DIRECT` when 2..=4 stem-matched modules
        // on disk clearly contain unimplemented stubs (`M2_three_module_data_pipeline` fix!)
        if let Some(det_plan) = deterministic_multi_module_stub_plan(
            &repo_index,
            work_root,
            goal,
            &prod_files,
            resp.usage.clone(),
        ) {
            return Ok(Some(det_plan));
        }
        return Ok(None);
    }

    let Some(valid_specs) =
        sanitize_and_validate_subagents(raw_specs, &prod_files, force_subagents)
    else {
        return Ok(deterministic_multi_module_stub_plan(
            &repo_index,
            work_root,
            goal,
            &prod_files,
            resp.usage,
        ));
    };

    Ok(Some(AutonomousSubagentPlan {
        shared_contract: contract,
        subagents: valid_specs,
        planner_usage: resp.usage,
    }))
}

fn lower_is_webapp_scaffold(goal: &str) -> bool {
    let l = goal.to_ascii_lowercase();
    l.contains("webapp")
        || l.contains("web app")
        || l.contains("shopping")
        || l.contains("e-commerce")
        || l.contains("ecommerce")
        || l.contains("website")
        || l.contains("dashboard")
        || l.contains("frontend")
        || l.contains("fullstack")
        || l.contains("full-stack")
}

/// Plans 2 to 4 file-scoped subagent waves for greenfield or starter-template multi-file applications,
/// enforcing separation of concerns (`data/mocks`, `api/services`, `components/*`, and a thin `App.jsx`/`index.html` composition root)
/// with an explicit `SHARED_CONTRACT` so each subagent generates only 1-2 focused files!
pub async fn plan_greenfield_subagent_waves(
    deps: &RuntimeDeps,
    session_id: &str,
    model_spec: &str,
    llm: Arc<dyn LlmProvider>,
    goal: &str,
) -> Result<Option<AutonomousSubagentPlan>> {
    plan_greenfield_subagent_waves_with_files(deps, session_id, model_spec, llm, goal, &[]).await
}

pub async fn plan_greenfield_subagent_waves_with_files(
    deps: &RuntimeDeps,
    session_id: &str,
    model_spec: &str,
    llm: Arc<dyn LlmProvider>,
    goal: &str,
    existing_list: &[String],
) -> Result<Option<AutonomousSubagentPlan>> {
    let sys = "You are Chamfer's Lead Architect designing a clean, modular multi-file software project.\n\
Decompose GOAL across 3 to 4 focused modules owned by wave-ordered subagents so each subagent writes only 1-2 small files—NEVER dump components, mock data, API clients, and state into a single monolithic `App.jsx` or `app.js`!\n\
Rules:\n\
1. Define a concise 1-line `CONTRACT:` listing exact shared exports, function signatures, data shapes, API routes, and CSS/DOM hooks so all modules integrate with zero mismatches.\n\
2. Enforce clean separation of concerns across waves:\n\
   - `wave=0` (foundational modules built in parallel): dedicated data/mocks (`src/data/...` or `src/mocks/...`) and API/service/domain logic (`src/api/...` or `src/services/...` or stylesheet).\n\
   - `wave=1`: focused UI components (`src/components/...`) and/or thin composition entrypoint (`src/App.jsx`, `src/App.tsx`, or `index.html`) that imports `wave=0` modules.\n\
3. Match any existing starter template extensions shown in `EXISTING_WORKSPACE_FILES` (e.g. `.jsx`/`.js` if `src/App.jsx` exists; `.tsx`/`.ts` if `tsconfig.json` or `src/App.tsx` exists; dependency-free HTML/CSS/ES-modules if empty).\n\n\
Exact output format:\n\
MODE: SUBAGENTS\n\
CONTRACT: <exact shared exports, data shapes, routes, and DOM/component props>\n\
SUBAGENT: wave=0 | files=<data_or_mocks_path> | <mock data / types / seed catalog responsibility>\n\
SUBAGENT: wave=0 | files=<api_or_service_path> | <API client / cart or domain service responsibility>\n\
SUBAGENT: wave=1 | files=<components_path>,<entrypoint_path> | <focused UI components + thin App/entrypoint wiring>";

    let user_body = if existing_list.is_empty() {
        format!("GOAL:\n{goal}")
    } else {
        format!(
            "EXISTING_WORKSPACE_FILES:\n{}\n\nGOAL:\n{goal}",
            existing_list.join(", ")
        )
    };

    let req = GenerateRequest {
        model: model_spec.to_string(),
        messages: vec![ChatMessage::system(sys), ChatMessage::user(user_body)],
        temperature: 0.05,
        num_ctx: 8192,
        max_output_tokens: Some(480),
        thinking: ThinkingMode::Off,
        response_format: None,
        tools: None,
    };
    let Ok(resp) = llm.generate(req).await else {
        return Ok(None);
    };
    let _ = deps.ledger.record_turn(
        session_id,
        "main",
        0,
        "plan-greenfield",
        &TokenBreakdown::default(),
        &resp.usage,
        &resp.wire,
    );
    let (contract, raw_specs, explicit_direct) =
        parse_planner_response_with_mode(&resp.content, &[]);
    if explicit_direct {
        return Ok(None);
    }
    let Some(valid_specs) = sanitize_and_validate_subagents(raw_specs, &[], false) else {
        return Ok(None);
    };
    Ok(Some(AutonomousSubagentPlan {
        shared_contract: contract,
        subagents: valid_specs,
        planner_usage: resp.usage,
    }))
}

/// Formats an `AutonomousSubagentPlan` as an interactive Markdown preview for `/plan <goal>`.
pub fn format_interactive_plan_preview(goal: &str, plan: &AutonomousSubagentPlan) -> String {
    let mut out = format!(
        "### Architecture & Wave Plan\n**Goal:** {}\n\n",
        goal.trim()
    );
    if let Some(ref c) = plan.shared_contract {
        out.push_str(&format!("**Shared Interface Contract:**\n`{c}`\n\n"));
    }
    out.push_str("**Incremental / Parallel Subagent Waves:**\n");
    for (idx, sp) in plan.subagents.iter().enumerate() {
        out.push_str(&format!(
            "{}. **Wave {}** — `{}`: {}\n",
            idx + 1,
            sp.wave,
            sp.owned_files.join("`, `"),
            sp.objective
        ));
    }
    out.push_str(
        "\nWould you like me to proceed and build these files across parallel subagent windows? (yes/no — or reply with changes)",
    );
    out
}

/// Deterministic fallback decomposition when `2..=4` distinct production modules match prompt stems/symbols
/// AND contain explicit stub bodies (`NotImplementedError`, `todo!()`, `unimplemented!()`).
fn deterministic_multi_module_stub_plan(
    repo_index: &RepoIndex,
    work_root: &Path,
    goal: &str,
    prod_files: &[String],
    planner_usage: TokenUsage,
) -> Option<AutonomousSubagentPlan> {
    let lower = goal.to_ascii_lowercase();
    let prompt_words: Vec<String> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 3)
        .map(ToString::to_string)
        .collect();

    let mut matched_stub_files = Vec::new();
    for rel in prod_files {
        let stem = Path::new(rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem_hit = stem.len() >= 4
            && !matches!(stem.as_str(), "lib" | "main" | "mod" | "index" | "__init__")
            && prompt_words.iter().any(|pw| stems_share_root(pw, &stem));
        let sym_hit = repo_index.files.get(rel).is_some_and(|info| {
            info.definitions.iter().any(|d| {
                let dl = d.name.to_ascii_lowercase();
                dl.len() >= 4 && lower.contains(&dl)
            })
        });
        if !stem_hit && !sym_hit {
            continue;
        }
        let Ok(src) = std::fs::read_to_string(work_root.join(rel)) else {
            continue;
        };
        if src.contains("NotImplementedError")
            || src.contains("unimplemented!(")
            || src.contains("todo!(")
        {
            matched_stub_files.push(rel.clone());
        }
    }

    if !(2..=4).contains(&matched_stub_files.len()) {
        return None;
    }

    // Order waves via `RepoIndex` cross-file symbol dependency edges (0 if independent, 1 if imports a peer stub)
    let stub_set: BTreeSet<&str> = matched_stub_files.iter().map(String::as_str).collect();
    let mut specs = Vec::new();
    let mut contract_sigs = Vec::new();

    for rel in &matched_stub_files {
        let mut depends_on_peer = false;
        if let Some(info) = repo_index.files.get(rel) {
            for d in info.definitions.iter().take(4) {
                contract_sigs.push(d.signature.clone());
            }
            for ident in info.referenced_identifiers.keys() {
                if let Some(def_files) = repo_index.symbol_to_files.get(ident)
                    && def_files
                        .iter()
                        .any(|df| df != rel && stub_set.contains(df.as_str()))
                {
                    depends_on_peer = true;
                }
            }
        }
        specs.push(PlannedSubagentSpec {
            wave: usize::from(depends_on_peer),
            owned_files: vec![rel.clone()],
            objective: format!("Implement `{rel}` to satisfy GOAL: {goal}"),
        });
    }

    Some(AutonomousSubagentPlan {
        shared_contract: if contract_sigs.is_empty() {
            None
        } else {
            Some(contract_sigs.join(" ; "))
        },
        subagents: specs,
        planner_usage,
    })
}

pub fn parse_planner_response(
    raw: &str,
    prod_files: &[String],
) -> (Option<String>, Vec<PlannedSubagentSpec>) {
    let (c, s, _) = parse_planner_response_with_mode(raw, prod_files);
    (c, s)
}

fn parse_planner_response_with_mode(
    raw: &str,
    prod_files: &[String],
) -> (Option<String>, Vec<PlannedSubagentSpec>, bool) {
    // 1) Support `llguidance` JSON schema planner output (`{"mode": "...", "contract": "...", "subagents": [...]}`)
    let trimmed = raw.trim();
    let json_candidate = if trimmed.starts_with('{') {
        Some(trimmed)
    } else if let (Some(l), Some(r)) = (trimmed.find('{'), trimmed.rfind('}'))
        && r > l
    {
        Some(&trimmed[l..=r])
    } else {
        None
    };
    if let Some(jc) = json_candidate
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(jc)
    {
        let mode = val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_uppercase();
        if mode == "DIRECT" || mode == "SINGLE" {
            return (None, Vec::new(), true);
        }
        let contract = val
            .get("contract")
            .or_else(|| val.get("shared_contract"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|c| !c.is_empty() && !c.eq_ignore_ascii_case("none"))
            .map(ToString::to_string);
        let mut specs = Vec::new();
        if let Some(arr) = val.get("subagents").and_then(|v| v.as_array()) {
            for item in arr.iter().take(4) {
                let wave = item
                    .get("wave")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0)
                    .min(2) as usize;
                let mut owned = Vec::new();
                if let Some(f_arr) = item.get("files").and_then(|v| v.as_array()) {
                    for f in f_arr {
                        if let Some(fs) = f.as_str() {
                            owned.extend(resolve_file_list(fs, prod_files));
                        }
                    }
                }
                let objective = item
                    .get("objective")
                    .or_else(|| item.get("goal"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if owned.is_empty() && !objective.is_empty() {
                    owned = infer_owned_files_from_text(&objective, prod_files, specs.len());
                }
                if !objective.is_empty() {
                    specs.push(PlannedSubagentSpec {
                        wave,
                        owned_files: owned,
                        objective,
                    });
                }
            }
        }
        return (contract, specs, false);
    }

    if raw.to_ascii_uppercase().contains("MODE: DIRECT") {
        return (None, Vec::new(), true);
    }

    // 2) Resilient plain-text parser supporting bullets, numbered prefixes (`1. SUBAGENT:`), bold (`**SUBAGENT:**`), and `SUBAGENT 1:`
    let mut contract: Option<String> = None;
    let mut specs = Vec::new();

    for line in raw.lines() {
        let raw_trimmed = line.trim();
        let started_with_bullet = raw_trimmed.starts_with(['-', '*', '•']);
        let mut tr = raw_trimmed.trim_start_matches(['-', '*', '•', ' ']).trim();
        let mut started_with_number = false;
        // Strip leading numbering like `1.`, `2)` and markdown bold `**`
        if let Some(idx) = tr.find(['.', ')'])
            && idx > 0
            && idx <= 3
            && tr[..idx].chars().all(|c| c.is_ascii_digit())
        {
            tr = tr[idx + 1..].trim();
            started_with_number = true;
        }
        let clean_line = tr.replace("**", "");
        let tr = clean_line.trim();

        if let Some(c) = tr
            .strip_prefix("CONTRACT:")
            .or_else(|| tr.strip_prefix("Contract:"))
        {
            let c_trim = c.trim();
            if !c_trim.is_empty() && !c_trim.eq_ignore_ascii_case("none") {
                contract = Some(c_trim.to_string());
            }
            continue;
        }

        let rest_opt = tr
            .strip_prefix("SUBAGENT:")
            .or_else(|| tr.strip_prefix("Subagent:"))
            .or_else(|| tr.strip_prefix("SUBTASK:"))
            .or_else(|| tr.strip_prefix("Subtask:"))
            .or_else(|| {
                // Match `SUBAGENT 1:` or `Subagent #2:`
                let upper = tr.to_ascii_uppercase();
                if (upper.starts_with("SUBAGENT ") || upper.starts_with("SUBTASK "))
                    && let Some((_, after_colon)) = tr.split_once(':')
                {
                    Some(after_colon)
                } else {
                    None
                }
            });

        if rest_opt.is_none()
            && (started_with_bullet || started_with_number)
            && let Some((lhs, rhs)) = tr.split_once(':')
        {
            let clean_lhs = lhs.trim().trim_matches('`');
            let resolved = resolve_file_list(clean_lhs, prod_files);
            let obj = rhs.trim();
            if !resolved.is_empty() && !obj.is_empty() && specs.len() < 4 {
                specs.push(PlannedSubagentSpec {
                    wave: 0,
                    owned_files: resolved,
                    objective: obj.to_string(),
                });
                continue;
            }
        }

        let Some(rest) = rest_opt else {
            continue;
        };

        let parts: Vec<&str> = rest.split('|').map(str::trim).collect();
        let mut wave = 0usize;
        let mut owned = Vec::new();

        let objective: String = if parts.len() >= 3 {
            for p in &parts[..parts.len() - 1] {
                let low = p.to_ascii_lowercase();
                if let Some(w_str) = low.strip_prefix("wave=") {
                    wave = w_str.trim().parse::<usize>().unwrap_or(0).min(2);
                } else if let Some(f_str) = p
                    .strip_prefix("files=")
                    .or_else(|| p.strip_prefix("file="))
                    .or_else(|| p.strip_prefix("FILES="))
                {
                    owned.extend(resolve_file_list(f_str, prod_files));
                }
            }
            parts[parts.len() - 1].to_string()
        } else if parts.len() == 2 {
            if let Some(f_str) = parts[0]
                .strip_prefix("files=")
                .or_else(|| parts[0].strip_prefix("file="))
            {
                owned.extend(resolve_file_list(f_str, prod_files));
            } else {
                owned.extend(resolve_file_list(parts[0], prod_files));
            }
            parts[1].to_string()
        } else {
            rest.trim().to_string()
        };

        if owned.is_empty() {
            owned = infer_owned_files_from_text(&objective, prod_files, specs.len());
        }
        if !objective.is_empty() {
            specs.push(PlannedSubagentSpec {
                wave,
                owned_files: owned,
                objective,
            });
        }
    }

    (contract, specs, false)
}

fn resolve_file_list(raw_list: &str, prod_files: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw_list.split([',', ' ']) {
        let cleaned = item
            .trim()
            .trim_start_matches('@')
            .trim_matches(['`', '"', '\'', '[', ']']);
        if cleaned.is_empty() || is_non_production_or_test_path(cleaned) {
            continue;
        }
        if let Some(exact) = prod_files.iter().find(|pf| pf.as_str() == cleaned) {
            if !out.contains(exact) {
                out.push(exact.clone());
            }
            continue;
        }
        let suffix = format!("/{cleaned}");
        let suffix_matches: Vec<&String> = prod_files
            .iter()
            .filter(|pf| pf.ends_with(&suffix))
            .collect();
        if suffix_matches.len() == 1 && !out.contains(suffix_matches[0]) {
            out.push(suffix_matches[0].clone());
        } else if cleaned.contains('.') && !cleaned.contains("..") {
            // Allow valid new production file path if explicitly requested
            let cand = cleaned.to_string();
            if !out.contains(&cand) {
                out.push(cand);
            }
        }
    }
    out
}

fn infer_owned_files_from_text(
    text: &str,
    prod_files: &[String],
    fallback_idx: usize,
) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut matched = Vec::new();
    for pf in prod_files {
        let pf_low = pf.to_ascii_lowercase();
        let fname = pf_low.rsplit('/').next().unwrap_or(&pf_low);
        let stem = Path::new(fname)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if lower.contains(&pf_low)
            || (fname.len() >= 4 && lower.contains(fname))
            || (stem.len() >= 4
                && !matches!(stem, "main" | "lib" | "mod" | "index" | "__init__")
                && lower
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .any(|w| stems_share_root(w, stem)))
        {
            matched.push(pf.clone());
        }
    }
    if matched.is_empty()
        && let Some(fallback) = prod_files.get(fallback_idx)
    {
        matched.push(fallback.clone());
    }
    matched
}

fn sanitize_and_validate_subagents(
    specs: Vec<PlannedSubagentSpec>,
    prod_files: &[String],
    force_subagents: bool,
) -> Option<Vec<PlannedSubagentSpec>> {
    if specs.len() < 2 && !force_subagents {
        return None;
    }
    if specs.is_empty() {
        return None;
    }

    // Merge any two subagents that were assigned the exact same single file set so parallel agents don't clobber each other!
    let mut merged_by_files: Vec<PlannedSubagentSpec> = Vec::new();
    for mut sp in specs.into_iter().take(4) {
        sp.owned_files
            .retain(|f| !is_non_production_or_test_path(f));
        sp.owned_files.sort();
        sp.owned_files.dedup();
        if sp.owned_files.is_empty() && !prod_files.is_empty() {
            sp.owned_files = infer_owned_files_from_text(&sp.objective, prod_files, 0);
        }
        if let Some(existing) = merged_by_files
            .iter_mut()
            .find(|e| !sp.owned_files.is_empty() && e.owned_files == sp.owned_files)
        {
            existing.objective = format!("{}; {}", existing.objective, sp.objective);
            existing.wave = existing.wave.max(sp.wave);
        } else {
            merged_by_files.push(sp);
        }
    }

    let distinct_files: BTreeSet<&String> = merged_by_files
        .iter()
        .flat_map(|s| s.owned_files.iter())
        .collect();

    // Never spin up multiple subagents if everything collapsed onto < 2 distinct production files!
    if (merged_by_files.len() < 2 || distinct_files.len() < 2) && !force_subagents {
        return None;
    }

    // Normalize wave numbers to contiguous `0..W`
    let unique_waves: BTreeSet<usize> = merged_by_files.iter().map(|s| s.wave).collect();
    let wave_map: BTreeMap<usize, usize> = unique_waves
        .into_iter()
        .enumerate()
        .map(|(norm, orig)| (orig, norm))
        .collect();
    for sp in &mut merged_by_files {
        sp.wave = *wave_map.get(&sp.wave).unwrap_or(&0);
    }
    merged_by_files.sort_by_key(|s| s.wave);

    Some(merged_by_files)
}

/// Unified Autonomous Execution Entry Point (`main` agent in TUI & `chamfer run`):
/// 1. Handles greetings & repository Q&A directly (`0` subagents).
/// 2. Evaluates whether a coding goal warrants multi-agent decomposition (`should_evaluate_autonomous_subagents` + `plan_autonomous_subagents`).
/// 3. If `DIRECT`: runs `run_single_agent_pipeline` directly on `req.agent_id` (`0` subagent overhead).
/// 4. If `SUBAGENTS`: executes wave-ordered subagents in parallel isolated Git worktrees, combines them via
///    3-Tier Tree-sitter AST Merge, runs OS-sandboxed combined verification, and performs a 1-turn integration
///    repair on `main` if any combined test assertion fails!
pub async fn run_autonomous_agent_or_subagents(
    deps: &RuntimeDeps,
    llm: Arc<dyn LlmProvider>,
    req: AgentRunRequest,
    subagent_counter: Option<Arc<Mutex<u32>>>,
    force_subagents: bool,
) -> Result<AutonomousExecutionOutcome> {
    if !force_subagents
        && matches!(
            classify_prompt_intent(&req),
            PromptExecutionKind::InstantGreetingOrHelp | PromptExecutionKind::FolderInquiry
        )
    {
        let out = run_single_agent_pipeline(deps, llm, req).await?;
        return Ok(AutonomousExecutionOutcome {
            execution_mode: "direct".into(),
            shared_contract: None,
            subagents: Vec::new(),
            combine_tier: None,
            integration_repaired: false,
            receipt: out.receipt,
            response_text: out.response_text,
        });
    }

    let inspect_root = {
        let existing_wt = deps
            .worktrees
            .worktrees_base()
            .join(&req.session_id)
            .join(&req.agent_id);
        if req.reuse_existing_worktree && existing_wt.join(".git").exists() {
            existing_wt
        } else {
            deps.worktrees.repo_root().to_path_buf()
        }
    };

    let (effective_planner_goal, _, _) = render_coder_task_with_conversation(&req);
    let repo_index = RepoIndex::build(&inspect_root)?;
    let evaluate_plan = should_evaluate_autonomous_subagents(
        &effective_planner_goal,
        &req.explicit_files,
        &repo_index,
        force_subagents,
    );

    if evaluate_plan {
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: req.agent_id.clone(),
            stage: AgentStage::Localizing,
        });
        if let Some(plan) = plan_autonomous_subagents(
            deps,
            &inspect_root,
            &req.session_id,
            &req.model_spec,
            llm.clone(),
            &effective_planner_goal,
            &req.explicit_files,
            force_subagents,
        )
        .await?
        {
            let ctr = subagent_counter.unwrap_or_else(|| Arc::new(Mutex::new(0)));
            return execute_planned_subagents(deps, llm, req, plan, ctr).await;
        }
    }

    let out = run_single_agent_pipeline(deps, llm, req).await?;
    Ok(AutonomousExecutionOutcome {
        execution_mode: "direct".into(),
        shared_contract: None,
        subagents: Vec::new(),
        combine_tier: None,
        integration_repaired: false,
        receipt: out.receipt,
        response_text: out.response_text,
    })
}

async fn execute_planned_subagents(
    deps: &RuntimeDeps,
    llm: Arc<dyn LlmProvider>,
    req: AgentRunRequest,
    plan: AutonomousSubagentPlan,
    subagent_counter: Arc<Mutex<u32>>,
) -> Result<AutonomousExecutionOutcome> {
    let coordinator_id = req.agent_id.clone();
    let main_wt = deps.worktrees.open_or_create_worktree(
        &req.session_id,
        &coordinator_id,
        req.base_ref.as_deref(),
        req.reuse_existing_worktree,
    )?;

    deps.bus.publish(SessionEvent::AgentSpawned {
        agent_id: coordinator_id.clone(),
        role: req.role.clone(),
        model: req.model_spec.clone(),
        worktree_path: main_wt.path.to_string_lossy().into_owned(),
        branch: main_wt.branch.clone(),
        token_budget: req.max_input_token_budget,
    });

    let _ = deps
        .worktrees
        .commit_worktree_snapshot(&main_wt, "chamfer pre-subagent checkpoint");
    let initial_base_sha = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&main_wt.path)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            deps.worktrees
                .head_commit_sha()
                .unwrap_or_else(|_| main_wt.base_commit.clone())
        });

    // Snapshot read-only locked tests prior to any subagent execution!
    let tamper_guard = if req.lock_tests {
        Some(TestTamperGuard::snapshot(
            &main_wt.path,
            &[],
            req.protect_inline_cfg_test,
        )?)
    } else {
        None
    };

    let mut assigned: Vec<(String, PlannedSubagentSpec)> = Vec::new();
    {
        let mut ctr = subagent_counter.lock().unwrap();
        for sp in plan.subagents {
            *ctr += 1;
            assigned.push((format!("subagent-{}", *ctr), sp));
        }
    }

    deps.bus.publish(SessionEvent::PatchUpdated {
        agent_id: coordinator_id.clone(),
        files_changed: Vec::new(),
        unified_diff: String::new(),
    });
    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: coordinator_id.clone(),
        stage: AgentStage::Generating,
    });

    let mut plan_banner = format!(
        "\n─── Main Agent Planned & Spun Up {} Subagent(s) ───\n",
        assigned.len()
    );
    if let Some(ref c) = plan.shared_contract {
        plan_banner.push_str(&format!("  Contract : {c}\n"));
    }
    for (sub_id, sp) in &assigned {
        plan_banner.push_str(&format!(
            "  • {sub_id} [wave {} | {}] → {}\n",
            sp.wave,
            sp.owned_files.join(", "),
            sp.objective
        ));
    }
    deps.bus.publish(SessionEvent::StreamContent {
        agent_id: coordinator_id.clone(),
        delta: plan_banner,
    });

    let mut total_usage = plan.planner_usage.clone();
    let mut total_breakdown = TokenBreakdown::default();
    let mut total_retries = 0u32;
    let mut all_handles: Vec<WorktreeHandle> = Vec::new();
    let mut summaries: Vec<SubagentExecutionSummary> = Vec::new();
    let mut current_wave_base = initial_base_sha.clone();

    let (synthesized_overall_goal, _, _) = render_coder_task_with_conversation(&req);
    let max_wave = assigned.iter().map(|(_, s)| s.wave).max().unwrap_or(0);
    for wave_idx in 0..=max_wave {
        let wave_items: Vec<(String, PlannedSubagentSpec)> = assigned
            .iter()
            .filter(|(_, s)| s.wave == wave_idx)
            .cloned()
            .collect();
        if wave_items.is_empty() {
            continue;
        }

        let wave_futs = wave_items.into_iter().map(|(sub_id, sp)| {
            let llm_w = llm.clone();
            let sid_w = req.session_id.clone();
            let model_w = req.model_spec.clone();
            let casc_w = req.cascade_chain.clone();
            let base_w = current_wave_base.clone();
            let contract_opt = plan.shared_contract.clone();
            let budget = req.max_input_token_budget;
            let overall_goal = synthesized_overall_goal.clone();
            let repo_root_w = deps.worktrees.repo_root().to_path_buf();
            async move {
                let mut prompt_buf = format!(
                    "OVERALL_GOAL: {overall_goal}\nASSIGNED_SUBAGENT_SCOPE: {}\nFollow the exact docstrings, type signatures, and LOCKED_UNIT_TESTS in your owned file(s).\n",
                    sp.objective
                );
                if let Some(c) = contract_opt {
                    prompt_buf.push_str(&format!("SHARED_INTERFACE_SIGNATURES: {c}\n"));
                }
                if !sp.owned_files.is_empty() {
                    prompt_buf.push_str(&format!(
                        "OWNED_FILES_ONLY (modify ONLY these file(s); do NOT touch other modules or test files): {}",
                        sp.owned_files.join(", ")
                    ));
                }
                // Enforce 0-ms `InterfaceSignatureGuard` on starter public signatures across swarm subagents!
                let mut starter_sigs = Vec::new();
                for owned in &sp.owned_files {
                    if let Ok(src) = std::fs::read_to_string(repo_root_w.join(owned)) {
                        for (_, sig) in chamfer_patch::extract_public_interface_signatures(owned, &src) {
                            starter_sigs.push(sig);
                        }
                    }
                }
                let sub_spec = if starter_sigs.is_empty() {
                    None
                } else {
                    Some(chamfer_core::SpecContract {
                        id: sub_id.clone(),
                        title: format!("Subagent {sub_id}"),
                        intent: sp.objective.clone(),
                        target_files: sp.owned_files.clone(),
                        public_signatures: starter_sigs,
                        ..Default::default()
                    })
                };
                let sub_req = AgentRunRequest {
                    session_id: sid_w,
                    agent_id: sub_id.clone(),
                    role: format!("Subagent W{wave_idx}"),
                    model_spec: model_w,
                    cascade_chain: casc_w,
                    task_prompt: prompt_buf,
                    spec: sub_spec,
                    explicit_files: sp.owned_files.clone(),
                    base_ref: Some(base_w),
                    // Wave subagents validate 0-ms Tree-sitter syntax + TestTamperGuard immediately;
                    // full cross-module unit tests execute right after 3-Tier AST merge on `main`!
                    verify_enabled: false,
                    lock_tests: true,
                    protect_inline_cfg_test: true,
                    max_retries: 1,
                    max_input_token_budget: budget,
                    auto_apply_to_main: false,
                    auto_dream_threshold: None,
                    ..Default::default()
                };
                let res = run_single_agent_pipeline(deps, llm_w, sub_req).await;
                (sub_id, sp, res)
            }
        });

        let wave_outcomes = join_all(wave_futs).await;
        for (sub_id, sp, res) in wave_outcomes {
            let out = res?;
            total_usage.accumulate(&out.receipt.tokens);
            total_breakdown.accumulate(&out.receipt.preflight_breakdown);
            total_retries += out.receipt.retries_used;
            if !out.receipt.files_changed.is_empty() {
                all_handles.push(out.worktree);
            }
            summaries.push(SubagentExecutionSummary {
                agent_id: sub_id,
                wave: sp.wave,
                owned_files: sp.owned_files,
                files_changed: out.receipt.files_changed,
                status: out.receipt.status,
                tokens: out.receipt.tokens.total_tokens(),
            });
        }

        // Combine wave 0 before launching wave 1 so wave 1 branches off wave 0's new symbols!
        if wave_idx < max_wave && !all_handles.is_empty() {
            let interim = combine_agent_worktrees(
                &deps.worktrees,
                &req.session_id,
                &initial_base_sha,
                &all_handles,
            )?;
            if interim.unresolved_conflicts.is_empty() {
                current_wave_base = interim.integration_handle.branch;
            }
        }
    }

    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: coordinator_id.clone(),
        stage: AgentStage::ApplyingPatch,
    });

    if all_handles.is_empty() {
        let (provider_name, model_short) = PricingRegistry::split_model_spec(&req.model_spec);
        let receipt = ExecutionReceipt {
            session_id: req.session_id,
            status: "failed".into(),
            exit_code: HeadlessExitCode::VerificationFailed as i32,
            worktree_path: main_wt.path.to_string_lossy().into_owned(),
            branch: main_wt.branch,
            files_changed: Vec::new(),
            diff_unified: String::new(),
            verification: VerificationSummary {
                syntax_ok: false,
                command_executed: None,
                tests_passed: 0,
                tests_failed: 1,
                distilled_failure: Some("subagents produced no file edits".into()),
                sandboxed: true,
                sandbox_backend: deps.sandbox.backend_name().into(),
            },
            preflight_breakdown: total_breakdown,
            tokens: total_usage.clone(),
            cost_usd: total_usage.cost_usd,
            cloud_equiv_usd: total_usage.cloud_equiv_usd,
            provider: provider_name,
            model: model_short,
            retries_used: total_retries,
        };
        return Ok(AutonomousExecutionOutcome {
            execution_mode: "subagents".into(),
            shared_contract: plan.shared_contract,
            subagents: summaries,
            combine_tier: None,
            integration_repaired: false,
            receipt,
            response_text: None,
        });
    }

    // 3-Tier Workspace Combination (Tier 1 Git -> Tier 2 Tree-sitter AST -> Tier 3 Conflict Integrator)
    let mut combine = combine_agent_worktrees(
        &deps.worktrees,
        &req.session_id,
        &initial_base_sha,
        &all_handles,
    )?;

    if combine.tier_used == CombineTier::Tier3NeedsIntegrator {
        let conflict_files: Vec<String> = combine
            .unresolved_conflicts
            .iter()
            .map(|c| c.file_path.clone())
            .collect();
        let integrator_req = AgentRunRequest {
            session_id: req.session_id.clone(),
            agent_id: "integrator".into(),
            role: "Tier-3 Conflict Integrator".into(),
            model_spec: req.model_spec.clone(),
            cascade_chain: req.cascade_chain.clone(),
            task_prompt: format!(
                "Resolve all <<<<<<< / ======= / >>>>>>> merge conflict markers cleanly while satisfying GOAL: {}",
                req.task_prompt
            ),
            explicit_files: conflict_files,
            base_ref: Some(combine.integration_handle.branch.clone()),
            verify_enabled: false,
            max_retries: 1,
            auto_dream_threshold: None,
            ..Default::default()
        };
        let fixed = run_single_agent_pipeline(deps, llm.clone(), integrator_req).await?;
        total_usage.accumulate(&fixed.receipt.tokens);
        total_retries += 1;
        combine.integration_handle = fixed.worktree;
        combine.unresolved_conflicts.clear();
    }

    let tier_used_str = combine.tier_used.to_string();
    let conflicts_remaining = combine.unresolved_conflicts.len();

    // Sync combined files from `combine.integration_handle` into `main_wt`!
    let merged_initial = deps.worktrees.diff_worktree(&combine.integration_handle)?;
    for rel in &merged_initial.changed_files {
        let src = combine.integration_handle.path.join(rel);
        let dst = main_wt.path.join(rel);
        if src.exists() {
            if let Some(parent) = dst.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::copy(&src, &dst);
        } else if dst.exists() {
            let _ = std::fs::remove_file(&dst);
        }
    }

    // Post-Merge Combined OS-Sandboxed Verification Gate on `main_wt`!
    let verify_cmd = req.verify_command_override.clone().or_else(|| {
        if req.verify_enabled {
            detect_verify_command(&main_wt.path)
        } else {
            None
        }
    });

    let mut verification = VerificationSummary {
        syntax_ok: conflicts_remaining == 0,
        command_executed: verify_cmd.clone(),
        tests_passed: 0,
        tests_failed: 0,
        distilled_failure: None,
        sandboxed: req.verify_enabled,
        sandbox_backend: deps.sandbox.backend_name().into(),
    };

    if conflicts_remaining == 0
        && let Some(ref cmd_str) = verify_cmd
    {
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: coordinator_id.clone(),
            stage: AgentStage::RunningSandboxedTests,
        });
        let pre_untracked: BTreeSet<String> = deps
            .worktrees
            .list_untracked_files(&main_wt)
            .into_iter()
            .collect();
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
        verification = run_sandboxed_verification(
            deps.sandbox.as_ref(),
            &main_wt.path,
            cmd_str,
            tamper_guard.as_ref(),
            shared_cache,
            90,
        )
        .await?;
        for rel_u in deps.worktrees.list_untracked_files(&main_wt) {
            if !pre_untracked.contains(&rel_u) {
                let p = main_wt.path.join(&rel_u);
                if p.is_file() {
                    let _ = std::fs::remove_file(&p);
                } else if p.is_dir() {
                    let _ = std::fs::remove_dir_all(&p);
                }
            }
        }
    }

    let mut integration_repaired = false;
    let combined_passed = conflicts_remaining == 0
        && verification.tests_failed == 0
        && verification.distilled_failure.is_none();

    // Automatic Post-Merge Integration Repair on `main_wt` if combined tests caught a cross-module seam or bug!
    if !combined_passed
        && conflicts_remaining == 0
        && req.max_retries > 0
        && let Some(ref fail_diag) = verification.distilled_failure.clone()
    {
        integration_repaired = true;
        total_retries += 1;
        deps.bus.publish(SessionEvent::AgentStageChanged {
            agent_id: coordinator_id.clone(),
            stage: AgentStage::Repairing { attempt: 1 },
        });
        deps.bus.publish(SessionEvent::StreamContent {
            agent_id: coordinator_id.clone(),
            delta: "  ↻ Post-merge verification found an integration issue — Main Agent running surgical repair...\n".into(),
        });

        // Escalate repair turn to highest cascade tier (e.g. 9B when running 4B->9B cascade!)
        let (repair_model, repair_llm) = match req.cascade_chain.last() {
            Some(CascadeTier {
                model_spec,
                provider,
            }) => (model_spec.clone(), provider.clone()),
            None => (req.model_spec.clone(), llm.clone()),
        };

        let repair_req = AgentRunRequest {
            session_id: req.session_id.clone(),
            agent_id: coordinator_id.clone(),
            role: req.role.clone(),
            model_spec: repair_model,
            cascade_chain: Vec::new(),
            task_prompt: format!(
                "Fix the merged multi-module implementation so all unit tests pass.\nORIGINAL_GOAL: {}\nCOMBINED_TEST_FAILURE:\n{}",
                req.task_prompt, fail_diag
            ),
            explicit_files: merged_initial.changed_files.clone(),
            verify_enabled: req.verify_enabled,
            verify_command_override: verify_cmd.clone(),
            lock_tests: req.lock_tests,
            protect_inline_cfg_test: req.protect_inline_cfg_test,
            max_retries: 0,
            max_input_token_budget: req.max_input_token_budget,
            auto_apply_to_main: false,
            reuse_existing_worktree: true,
            auto_dream_threshold: None,
            ..Default::default()
        };
        // Snapshot pre-repair merged worktree & score so post-merge repair NEVER regresses a clean AST merge!
        let mut pre_repair_files: BTreeMap<String, Option<String>> = BTreeMap::new();
        for rel in &merged_initial.changed_files {
            pre_repair_files.insert(
                rel.clone(),
                std::fs::read_to_string(main_wt.path.join(rel)).ok(),
            );
        }
        let pre_repair_ver = verification.clone();
        let pre_is_err = pre_repair_ver
            .distilled_failure
            .as_deref()
            .is_some_and(|d| {
                d.contains("SyntaxError") || d.contains("ImportError") || d.contains("error[E")
            });
        let pre_score = (
            !pre_is_err,
            pre_repair_ver.tests_passed,
            -(pre_repair_ver.tests_failed as i64),
        );

        if let Ok(repaired) = run_single_agent_pipeline(deps, repair_llm, repair_req).await {
            total_usage.accumulate(&repaired.receipt.tokens);
            let post_ver = repaired.receipt.verification;
            let post_diff_ok = deps
                .worktrees
                .diff_worktree(&main_wt)
                .is_ok_and(|d| !d.changed_files.is_empty());
            let post_is_err = post_ver.distilled_failure.as_deref().is_some_and(|d| {
                d.contains("SyntaxError") || d.contains("ImportError") || d.contains("error[E")
            });
            let post_score = (
                !post_is_err,
                post_ver.tests_passed,
                -(post_ver.tests_failed as i64),
            );
            let post_clean = post_ver.tests_failed == 0 && post_ver.distilled_failure.is_none();

            if post_clean || (post_diff_ok && post_score >= pre_score) {
                verification = post_ver;
            } else {
                // Restore pre-repair merged worktree monotonically!
                for (rel, content_opt) in &pre_repair_files {
                    let full = main_wt.path.join(rel);
                    match content_opt {
                        Some(txt) => {
                            let _ = std::fs::write(&full, txt);
                        }
                        None => {
                            let _ = std::fs::remove_file(&full);
                        }
                    }
                }
                verification = pre_repair_ver;
            }
        }
    }

    let final_diff = deps.worktrees.diff_worktree(&main_wt)?;
    let final_passed = conflicts_remaining == 0
        && verification.tests_failed == 0
        && verification.distilled_failure.is_none()
        && !final_diff.changed_files.is_empty();

    if final_passed && req.auto_apply_to_main {
        let _ = deps.worktrees.apply_worktree_to_repo(&main_wt);
    }

    deps.bus.publish(SessionEvent::VerificationUpdated {
        agent_id: coordinator_id.clone(),
        summary: verification.clone(),
    });
    deps.bus.publish(SessionEvent::SwarmCombined {
        integration_worktree: main_wt.path.to_string_lossy().into_owned(),
        integration_branch: main_wt.branch.clone(),
        tier_used: tier_used_str.clone(),
        conflicts_remaining,
        verification: verification.clone(),
    });

    let summary_header: Vec<String> = summaries
        .iter()
        .map(|s| {
            format!(
                "//   • {} [wave {} | {}]: {}",
                s.agent_id,
                s.wave,
                s.status,
                if s.files_changed.is_empty() {
                    "no edits".to_string()
                } else {
                    s.files_changed.join(", ")
                }
            )
        })
        .collect();
    let display_diff = format!(
        "// Main Agent Coordinated & Merged {} Subagent(s) via {} (repaired={}):\n{}\n\n{}",
        summaries.len(),
        tier_used_str,
        integration_repaired,
        summary_header.join("\n"),
        final_diff.unified_diff
    );

    deps.bus.publish(SessionEvent::PatchUpdated {
        agent_id: coordinator_id.clone(),
        files_changed: final_diff.changed_files.clone(),
        unified_diff: display_diff,
    });

    let final_stage = if final_passed {
        AgentStage::Succeeded
    } else {
        AgentStage::Failed {
            reason: verification
                .distilled_failure
                .clone()
                .unwrap_or_else(|| "post-merge verification failed".into()),
        }
    };
    deps.bus.publish(SessionEvent::AgentStageChanged {
        agent_id: coordinator_id.clone(),
        stage: final_stage,
    });
    deps.bus.publish(SessionEvent::AgentFinished {
        agent_id: coordinator_id,
        succeeded: final_passed,
        cumulative_usage: total_usage.clone(),
        message: if final_passed {
            format!("merged {} subagents & passed", summaries.len())
        } else {
            "subagent integration failed checks".into()
        },
    });

    let (provider_name, model_short) = PricingRegistry::split_model_spec(&req.model_spec);
    let receipt = ExecutionReceipt {
        session_id: req.session_id,
        status: if final_passed {
            "passed".into()
        } else {
            "failed".into()
        },
        exit_code: if final_passed {
            HeadlessExitCode::Green as i32
        } else if conflicts_remaining > 0 {
            HeadlessExitCode::MergeConflict as i32
        } else {
            HeadlessExitCode::VerificationFailed as i32
        },
        worktree_path: main_wt.path.to_string_lossy().into_owned(),
        branch: main_wt.branch,
        files_changed: final_diff.changed_files,
        diff_unified: final_diff.unified_diff,
        verification,
        preflight_breakdown: total_breakdown,
        tokens: total_usage.clone(),
        cost_usd: total_usage.cost_usd,
        cloud_equiv_usd: total_usage.cloud_equiv_usd,
        provider: provider_name,
        model: model_short,
        retries_used: total_retries,
    };

    Ok(AutonomousExecutionOutcome {
        execution_mode: "subagents".into(),
        shared_contract: plan.shared_contract,
        subagents: summaries,
        combine_tier: Some(tier_used_str),
        integration_repaired,
        receipt,
        response_text: None,
    })
}
