use anyhow::Result;
use chamfer_core::{
    GenerateRequest, GenerateResponse, LlmProvider, StreamCallback, ThinkingMode,
    VerificationSummary,
};
use chamfer_patch::{
    AppliedPatchSet, ast_normalized_fingerprint, compute_static_code_metrics,
    graft_missing_rust_skeleton_methods, validate_file_syntax, verify_public_signatures_preserved,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct CandidateSlotSpec {
    pub slot_id: u8,
    pub temperature: f32,
    pub thinking: ThinkingMode,
    pub user_tail_hint: String,
    pub is_reproducer_slot: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StaticDeltaMetrics {
    pub diff_changed_lines: i32,
    pub cyclomatic_delta: i32,
    pub anti_pattern_delta: i32,
}

/// Deterministic 9-key lexicographic rank (`Ord` maximizes top-to-bottom):
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CandidateScore {
    pub reproducer_passed: bool,
    pub full_suite_clean: bool,
    pub compiled_clean: bool,
    pub tests_passed: u32,
    pub neg_tests_failed: i64,
    pub ast_cluster_votes: u8,
    pub neg_anti_pattern_delta: i32,
    pub neg_cyclomatic_delta: i32,
    pub neg_diff_lines: i32,
}

pub struct InMemoryCandidate {
    pub slot_id: u8,
    pub ast_fingerprint: String,
    pub ast_cluster_votes: u8,
    pub staged: AppliedPatchSet,
    pub static_delta: StaticDeltaMetrics,
    pub response: GenerateResponse,
}

/// Adaptive 6-tier `<think>` reasoning token controller:
/// - `0` tok: simple single-file Turn-0 edits, localization, planning, & quick Q&A
/// - `64` tok: multi-hop architectural `/ask` audits
/// - `256` tok: Turn-0 multi-file (`>=2`), Spec/TDD contracts, or Rust lifetime/closure/trait/algorithm synthesis
/// - `384` tok: Turn-1 syntax/delimiter/anchor/signature-guard repairs
/// - `1024` tok: Turn-1+ `rustc` borrow/type/trait errors or failing unit-test assertions
/// - `1536` tok: Turn-2+ hard stall / cascade escalation recovery
#[allow(clippy::too_many_arguments)]
pub fn select_adaptive_thinking_budget(
    supports_thinking: bool,
    explicit_override: Option<ThinkingMode>,
    turn_idx: u32,
    editable_files: &[String],
    task_prompt: &str,
    has_spec: bool,
    last_verification: &VerificationSummary,
    is_compile_err: bool,
) -> ThinkingMode {
    if let Some(explicit) = explicit_override {
        return explicit;
    }
    if !supports_thinking {
        return ThinkingMode::Off;
    }
    if turn_idx == 0 {
        let is_rust = editable_files.iter().any(|f| f.ends_with(".rs"));
        let lower = task_prompt.to_ascii_lowercase();
        let hard_turn0 = has_spec
            || (is_rust
                && (lower.contains("lifetime")
                    || lower.contains("closure")
                    || lower.contains("trait")
                    || lower.contains("iterator")
                    || lower.contains("borrow")
                    || lower.contains("async")
                    || lower.contains("puzzle")
                    || lower.contains("alphametic")
                    || lower.contains("migrate")));
        return if hard_turn0 {
            ThinkingMode::Budget(256)
        } else {
            ThinkingMode::Off
        };
    }

    // Turn >= 1 repair schedule (compact Apple-Silicon-calibrated budgets)
    if !last_verification.syntax_ok {
        return ThinkingMode::Budget(256);
    }
    let diag = last_verification.distilled_failure.as_deref().unwrap_or("");
    let is_rust_type_or_borrow_err = diag.contains("error[E0382]")
        || diag.contains("error[E0594]")
        || diag.contains("error[E0277]")
        || diag.contains("error[E0308]")
        || diag.contains("error[E0499]")
        || diag.contains("error[E0502]")
        || diag.contains("error[E0597]");

    if turn_idx >= 2 {
        ThinkingMode::Budget(768)
    } else if !is_compile_err || is_rust_type_or_borrow_err || last_verification.tests_failed > 0 {
        ThinkingMode::Budget(512)
    } else {
        ThinkingMode::Budget(256)
    }
}

/// Determines whether a bugfix task lacks an existing failing UT on HEAD and should co-batch
/// a `VerifiedRedOnHead` reproducer slot (`R0`) over the shared KV prefix.
pub fn looks_like_blind_bugfix_prompt(task_prompt: &str, has_spec: bool) -> bool {
    if has_spec {
        return false;
    }
    let lower = task_prompt.to_ascii_lowercase();
    let bug_signal = lower.contains("bug")
        || lower.contains("fix ")
        || lower.contains("issue")
        || lower.contains("traceback")
        || lower.contains("exception")
        || lower.contains("error")
        || lower.contains("crash")
        || lower.contains("wrong")
        || lower.contains("incorrect")
        || lower.contains("regression")
        || lower.contains("fails when");
    bug_signal && task_prompt.len() >= 80
}

/// Builds the continuous-batching candidate portfolio:
/// - `N=1` on single-slot `ollama/` (unless `boost_samples > 1`)
/// - On continuous-batching `vllm/`: `N=1` on easy Turn 0, automatically escalating to `N=3`
///   diverse prefix-cached candidates on Turn >= 1 repairs, `--boost`, or co-batched blind bugfixes!
#[allow(clippy::too_many_arguments)]
pub fn decide_turn_portfolio(
    provider_name: &str,
    model_spec: &str,
    turn_idx: u32,
    base_temp: f32,
    base_thinking: ThinkingMode,
    supports_thinking: bool,
    boost_samples: u8,
    synthesize_reproducer_for_lang: Option<&str>,
) -> Vec<CandidateSlotSpec> {
    let is_batched_vllm = provider_name == "vllm";
    let is_heavy_optiq = model_spec.to_ascii_lowercase().contains("optiq");

    let patch_count: u8 = if boost_samples > 1 {
        if is_batched_vllm && !is_heavy_optiq {
            boost_samples.clamp(2, 4)
        } else {
            2
        }
    } else {
        1
    };

    let mut slots = Vec::new();
    slots.push(CandidateSlotSpec {
        slot_id: 0,
        temperature: if turn_idx == 0 && patch_count > 1 {
            0.05
        } else {
            base_temp
        },
        thinking: base_thinking,
        user_tail_hint: String::new(),
        is_reproducer_slot: false,
    });

    if patch_count >= 2 {
        slots.push(CandidateSlotSpec {
            slot_id: 1,
            temperature: 0.35,
            thinking: if supports_thinking {
                ThinkingMode::Budget(base_thinking.budget_tokens(384).max(384))
            } else {
                ThinkingMode::Off
            },
            user_tail_hint:
                "\nSTRATEGY: Minimal surgical guard or boundary fix preserving all invariants."
                    .into(),
            is_reproducer_slot: false,
        });
    }
    if patch_count >= 3 {
        slots.push(CandidateSlotSpec {
            slot_id: 2,
            temperature: 0.65,
            thinking: if supports_thinking {
                ThinkingMode::Budget(base_thinking.budget_tokens(512).max(512))
            } else {
                ThinkingMode::Off
            },
            user_tail_hint:
                "\nSTRATEGY: Check edge cases, caller types, ownership, and off-by-one boundaries."
                    .into(),
            is_reproducer_slot: false,
        });
    }

    if let Some(repro_ext) = synthesize_reproducer_for_lang
        && is_batched_vllm
        && !is_heavy_optiq
    {
        let repro_file = if repro_ext == "rs" {
            "tests/chamfer_repro_test.rs"
        } else {
            ".chamfer_repro_test.py"
        };
        slots.push(CandidateSlotSpec {
            slot_id: 99,
            temperature: 0.1,
            thinking: ThinkingMode::Off,
            user_tail_hint: format!(
                "\nREPRODUCER_MODE: Do NOT edit existing files. Emit ONLY a new WholeFile block `FILE: {repro_file}` with a minimal self-contained unit test that FAILS on the current bug described in TASK and PASSES once fixed."
            ),
            is_reproducer_slot: true,
        });
    }

    slots
}

/// Prefix-Lead TTFT-Staggered Continuous Batching:
/// Streams `C0` first; the instant `C0`'s first `StreamChunk` arrives (meaning `vllm-mlx` finished
/// prefilling the shared prompt and committed KV blocks to `--enable-prefix-cache`!), launches
/// `C1..C_{N-1}` in parallel so they hit 98-100% cached prefix KV and decode in the same Metal weight-read loop!
pub async fn generate_prefix_cached_portfolio(
    llm: Arc<dyn LlmProvider>,
    base_req: &GenerateRequest,
    slots: &[CandidateSlotSpec],
    on_lead_chunk: StreamCallback,
) -> Result<Vec<(CandidateSlotSpec, GenerateResponse)>> {
    assert!(!slots.is_empty());
    if slots.len() == 1 {
        let mut r0 = base_req.clone();
        r0.temperature = slots[0].temperature;
        r0.thinking = slots[0].thinking;
        let resp = llm.stream_generate(r0, on_lead_chunk).await?;
        return Ok(vec![(slots[0].clone(), resp)]);
    }

    let (ttft_tx, ttft_rx) = tokio::sync::oneshot::channel::<()>();
    let mut ttft_signal = Some(ttft_tx);
    let mut lead_cb = on_lead_chunk;

    let slot0 = slots[0].clone();
    let mut req0 = base_req.clone();
    req0.temperature = slot0.temperature;
    req0.thinking = slot0.thinking;
    let llm0 = llm.clone();

    let lead_fut = async move {
        let resp = llm0
            .stream_generate(
                req0,
                Box::new(move |chunk| {
                    if let Some(tx) = ttft_signal.take() {
                        let _ = tx.send(());
                    }
                    lead_cb(chunk);
                }),
            )
            .await?;
        Ok::<(CandidateSlotSpec, GenerateResponse), anyhow::Error>((slot0, resp))
    };

    let follower_slots = slots[1..].to_vec();
    let followers_fut = async move {
        let _ = tokio::time::timeout(std::time::Duration::from_millis(4000), ttft_rx).await;
        let futs = follower_slots.into_iter().map(|slot| {
            let llm_f = llm.clone();
            let mut req_f = base_req.clone();
            req_f.temperature = slot.temperature;
            req_f.thinking = slot.thinking;
            if slot.is_reproducer_slot {
                req_f.max_output_tokens = Some(768);
            }
            if !slot.user_tail_hint.is_empty()
                && let Some(last_msg) = req_f.messages.last_mut()
            {
                last_msg.content.push_str(&slot.user_tail_hint);
            }
            async move {
                let resp = llm_f.generate(req_f).await?;
                Ok::<(CandidateSlotSpec, GenerateResponse), anyhow::Error>((slot, resp))
            }
        });
        // Filter out individual follower errors gracefully as long as lead succeeds
        let results = futures::future::join_all(futs).await;
        Ok::<Vec<(CandidateSlotSpec, GenerateResponse)>, anyhow::Error>(
            results.into_iter().filter_map(Result::ok).collect(),
        )
    };

    let (lead_out, mut followers_out) = tokio::try_join!(lead_fut, followers_fut)?;
    let mut all = Vec::with_capacity(1 + followers_out.len());
    all.push(lead_out);
    all.append(&mut followers_out);
    Ok(all)
}

/// Runs Stages 0-2 of the Verifier Funnel 100% in RAM (`0` disk writes, `0` extra Git worktrees):
/// 1. Staging + optional `CRUST-Bench` missing-skeleton-method AST grafting
/// 2. 0-diff rejection + AST-normalized SHA-256 deduplication (`ast_cluster_votes`)
/// 3. 0-ms Tree-sitter `validate_file_syntax` + `verify_public_signatures_preserved`
/// 4. Static quality delta (`diff_changed_lines`, `cyclomatic_delta`, `anti_pattern_delta`)
pub type CandidateStageFailure = (bool, String, GenerateResponse);
pub type RamFunnelResult = (
    Vec<InMemoryCandidate>,
    Option<GenerateResponse>,
    Option<CandidateStageFailure>,
);

pub fn filter_and_dedup_candidates_in_ram<F>(
    worktree_root: &Path,
    raw_candidates: Vec<(CandidateSlotSpec, GenerateResponse)>,
    locked_interface_sigs: &BTreeMap<String, Vec<(String, String)>>,
    mut stage_fn: F,
) -> RamFunnelResult
where
    F: FnMut(&str) -> std::result::Result<AppliedPatchSet, (bool, String)>,
{
    let mut reproducer_resp = None;
    let mut first_error: Option<(bool, String, GenerateResponse)> = None;
    let mut cluster_map: HashMap<String, usize> = HashMap::new();
    let mut survivors: Vec<InMemoryCandidate> = Vec::new();

    for (slot, resp) in raw_candidates {
        if slot.is_reproducer_slot {
            reproducer_resp = Some(resp);
            continue;
        }
        let mut staged = match stage_fn(&resp.content) {
            Ok(s) => s,
            Err((is_parse, msg)) => {
                if first_error.is_none() {
                    first_error = Some((is_parse, msg, resp));
                }
                continue;
            }
        };

        if staged.unified_diff.trim().is_empty() || staged.modified_files.is_empty() {
            if first_error.is_none() {
                first_error = Some((
                    false,
                    "Edit produced zero net diff against the repository. Emit a concrete source modification resolving the task.".into(),
                    resp,
                ));
            }
            continue;
        }

        // Attempt 0-ms deterministic skeleton method grafting if any required starter `pub fn` (e.g. RAII `free`) was omitted
        for (rel, new_src) in &mut staged.modified_files {
            if locked_interface_sigs.contains_key(rel)
                && let Ok(starter_src) = std::fs::read_to_string(worktree_root.join(rel))
                && let Some(grafted) =
                    graft_missing_rust_skeleton_methods(rel, &starter_src, new_src)
            {
                *new_src = grafted;
            }
        }

        // Stage 1: 0-ms Tree-sitter Syntax Gate + Public Interface Signature Guard
        let mut syntax_or_sig_errs = Vec::new();
        for (rel, new_src) in &staged.modified_files {
            let candidate_diags = validate_file_syntax(rel, new_src);
            if !candidate_diags.is_empty() {
                let baseline_errs = std::fs::read_to_string(worktree_root.join(rel))
                    .map(|orig| validate_file_syntax(rel, &orig).len())
                    .unwrap_or(0);
                if baseline_errs == 0 || candidate_diags.len() > baseline_errs {
                    syntax_or_sig_errs
                        .extend(candidate_diags.into_iter().map(|d| d.to_compact_line()));
                }
            }
            if let Some(expected_sigs) = locked_interface_sigs.get(rel) {
                syntax_or_sig_errs.extend(verify_public_signatures_preserved(
                    rel,
                    expected_sigs,
                    new_src,
                ));
            }
        }
        if !syntax_or_sig_errs.is_empty() {
            if first_error.is_none() {
                first_error = Some((false, syntax_or_sig_errs.join("\n"), resp));
            }
            continue;
        }

        // Compute semantic AST-normalized fingerprint across modified files
        let mut combined_fp = String::new();
        let mut cc_delta = 0i32;
        let mut anti_delta = 0i32;
        for (rel, new_src) in &staged.modified_files {
            combined_fp.push_str(rel);
            combined_fp.push(':');
            combined_fp.push_str(&ast_normalized_fingerprint(rel, new_src));
            combined_fp.push('|');

            let new_m = compute_static_code_metrics(rel, new_src);
            let old_m = std::fs::read_to_string(worktree_root.join(rel))
                .map(|orig| compute_static_code_metrics(rel, &orig))
                .unwrap_or_default();
            cc_delta += new_m.cyclomatic_complexity - old_m.cyclomatic_complexity;
            anti_delta += new_m.anti_pattern_count - old_m.anti_pattern_count;
        }

        if let Some(&existing_idx) = cluster_map.get(&combined_fp) {
            survivors[existing_idx].ast_cluster_votes =
                survivors[existing_idx].ast_cluster_votes.saturating_add(1);
            continue;
        }

        let diff_lines = staged
            .unified_diff
            .lines()
            .filter(|l| {
                (l.starts_with('+') && !l.starts_with("+++"))
                    || (l.starts_with('-') && !l.starts_with("---"))
            })
            .count() as i32;

        let idx = survivors.len();
        cluster_map.insert(combined_fp.clone(), idx);
        survivors.push(InMemoryCandidate {
            slot_id: slot.slot_id,
            ast_fingerprint: combined_fp,
            ast_cluster_votes: 1,
            staged,
            static_delta: StaticDeltaMetrics {
                diff_changed_lines: diff_lines,
                cyclomatic_delta: cc_delta,
                anti_pattern_delta: anti_delta,
            },
            response: resp,
        });
    }

    (survivors, reproducer_resp, first_error)
}

/// Extracts a standalone test file from `R0`'s raw output (`WholeFile` block or fenced code block).
pub fn extract_reproducer_test_source(raw: &str, is_rust: bool) -> Option<(String, String)> {
    let default_rel = if is_rust {
        "tests/chamfer_repro_test.rs"
    } else {
        ".chamfer_repro_test.py"
    };
    if let Ok(ops) = chamfer_patch::parse_whole_file(raw, Some(default_rel))
        && let Some(chamfer_patch::FileEditOperation::WholeFile { content, .. }) =
            ops.into_iter().next()
        && validate_file_syntax(default_rel, &content).is_empty()
    {
        return Some((default_rel.to_string(), content));
    }
    None
}
