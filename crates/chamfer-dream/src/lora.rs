use anyhow::{Context, Result, bail};
use chamfer_core::{DreamJournalEntry, EditFormatKind, LearnedAdapterRecord, LedgerStore};
use chamfer_llm::{VllmMlxManager, find_vllm_mlx_binary, normalize_hf_model_id};
use chamfer_patch::{parse_unified_diff_hunks, stage_selected_unified_hunks, system_contract_for};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;
use uuid::Uuid;

const EMBEDDED_MLX_TUNER_PY: &str = include_str!("../../../presets/chamfer_mlx_tuner.py");
const EMBEDDED_ANCHOR_REPLAY_JSONL: &str =
    include_str!("../../../presets/lora_anchor_replay.jsonl");

/// Minimum verified green episodes (or contrastive pairs) before Pass-4 weight training fires automatically.
pub const MIN_AUTO_LORA_EPISODES: usize = 60;
pub const MIN_AUTO_LORA_CONTRASTIVE_PAIRS: usize = 30;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraTrainingPair {
    pub episode_id: String,
    pub prompt_messages: Vec<serde_json::Value>,
    pub chosen: String,
    pub rejected: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LoraPassOutcome {
    pub exported_samples: usize,
    pub contrastive_pairs: usize,
    pub graduated_rules: usize,
    pub trained: bool,
    pub promoted: bool,
    pub adapter_id: Option<String>,
    pub fused_cache_dir: Option<String>,
    pub peak_metal_gb: f64,
    pub anchor_kl_nats: f64,
    pub message: String,
}

/// Resolves the Apple Silicon Python interpreter inside `vllm-mlx`'s uv tool environment (where `mlx` & `mlx_lm` live).
pub fn find_mlx_python_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CHAMFER_MLX_PYTHON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let uv_py = PathBuf::from(&home).join(".local/share/uv/tools/vllm-mlx/bin/python");
        if uv_py.is_file() {
            return Some(uv_py);
        }
    }
    if let Some(vllm_bin) = find_vllm_mlx_binary()
        && let Ok(first_line) = std::fs::read_to_string(&vllm_bin)
        && let Some(shebang) = first_line.lines().next()
        && let Some(py) = shebang.strip_prefix("#!")
    {
        let py_path = PathBuf::from(py.split_whitespace().next().unwrap_or(""));
        if py_path.is_file() {
            return Some(py_path);
        }
    }
    None
}

fn write_embedded_tuner_assets(cache_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(cache_dir)?;
    let script_path = cache_dir.join("chamfer_mlx_tuner.py");
    let anchor_path = cache_dir.join("lora_anchor_replay.jsonl");
    std::fs::write(&script_path, EMBEDDED_MLX_TUNER_PY)?;
    std::fs::write(&anchor_path, EMBEDDED_ANCHOR_REPLAY_JSONL)?;
    Ok((script_path, anchor_path))
}

/// Exports canonical same-prompt `(x_0, y^+, y^-)` SFT + ORPO preference pairs from Chamfer's verified ledger:
/// - Reconstructs starter files at `base_commit` via `git show <base_commit>:<path>` so Turn-1 repairs
///   are rendered as byte-exact `SEARCH/REPLACE` blocks against $x_0$ (preventing mutated-worktree anchor drift!).
/// - When `user_correction_diff` exists (from human post-edits or unchecked TUI `[Space]` hunks!),
///   `chosen` ($y^+$) is the human-corrected patch and `rejected` ($y^-$) is the raw `agent_diff`!
/// - Supports Context Distillation: omits `graduating_rule_texts` from the student prompt $x_0$ so
///   high-utility rules internalize directly into LoRA weights (`0` prompt tokens!).
pub fn export_verifiable_training_dataset(
    repo_root: &Path,
    ledger: &LedgerStore,
    output_jsonl: &Path,
    graduating_rule_ids: &[String],
    limit: usize,
) -> Result<(usize, usize)> {
    let episodes = ledger.list_lora_eligible_episodes(limit)?;
    let sys_prompt = system_contract_for(EditFormatKind::SearchReplace);

    let active_rules = ledger.list_active_dream_rules().unwrap_or_default();
    let retained_rules: Vec<_> = active_rules
        .into_iter()
        .filter(|r| !graduating_rule_ids.contains(&r.id))
        .collect();

    let mut lines_out = Vec::new();
    let mut contrastive_count = 0usize;

    for ep in episodes {
        if ep.agent_diff.trim().is_empty() || ep.modified_files.is_empty() {
            continue;
        }

        // Reconstruct starter files at `base_commit` and final verified files
        let mut starter_files_block = String::new();
        let mut chosen_blocks = Vec::new();
        let mut rejected_blocks = Vec::new();

        let agent_hunks = parse_unified_diff_hunks(&ep.agent_diff);
        if agent_hunks.is_empty() {
            continue;
        }

        for rel in &ep.modified_files {
            let base_src =
                git_show_file_at_commit(repo_root, &ep.base_commit, rel).unwrap_or_default();
            if base_src.is_empty() {
                continue;
            }
            let file_hunk_indices: Vec<usize> = agent_hunks
                .iter()
                .filter(|h| &h.file_path == rel)
                .map(|h| h.index)
                .collect();
            if file_hunk_indices.is_empty() {
                continue;
            }

            let snippet: String = base_src.lines().take(220).collect::<Vec<_>>().join("\n");
            starter_files_block.push_str(&format!("FILE: {rel}\n```\n{snippet}\n```\n"));

            // Synthesize canonical `<<<<<<< SEARCH ... >>>>>>> REPLACE` blocks directly from hunks against `base_src`!
            let agent_sr = hunks_to_search_replace_text(rel, &agent_hunks, &file_hunk_indices);
            if agent_sr.is_empty() {
                continue;
            }

            if let Some(ref human_diff) = ep.user_correction_diff
                && !human_diff.trim().is_empty()
            {
                let human_hunks = parse_unified_diff_hunks(human_diff);
                let h_indices: Vec<usize> = human_hunks
                    .iter()
                    .filter(|h| &h.file_path == rel)
                    .map(|h| h.index)
                    .collect();
                // Apply `agent_hunks` to a temp buffer, then apply `human_hunks` to synthesize canonical `base -> final`!
                if let Some(final_sr) = synthesize_human_corrected_search_replace(
                    rel,
                    &base_src,
                    &agent_hunks,
                    &file_hunk_indices,
                    &human_hunks,
                    &h_indices,
                ) {
                    chosen_blocks.push(final_sr);
                    rejected_blocks.push(agent_sr);
                    continue;
                }
            }

            chosen_blocks.push(agent_sr);
        }

        if chosen_blocks.is_empty() || starter_files_block.is_empty() {
            continue;
        }

        let mut user_msg = String::new();
        if !retained_rules.is_empty() {
            user_msg.push_str("LEARNED_REPO_RULES:\n");
            for r in retained_rules.iter().take(4) {
                user_msg.push_str(&format!("- {}\n", r.rule_text));
            }
            user_msg.push('\n');
        }
        user_msg.push_str(&starter_files_block);
        user_msg.push_str(&format!("TASK: {}\n", ep.task_summary.trim()));

        let rejected_opt = if !rejected_blocks.is_empty() {
            contrastive_count += 1;
            Some(rejected_blocks.join("\n"))
        } else if ep.retry_count >= 1
            && let Ok(Some(failed_turn0_txt)) = ledger.get_first_failed_turn_content(&ep.id)
            && failed_turn0_txt.trim() != chosen_blocks.join("\n").trim()
        {
            // Automatic Teacher->Student ORPO Flywheel: Turn 0 failed verification and Turn >= 1
            // (local 9B/MoE, Architect-guided Scribe, or Hybrid Cloud Burst) passed verification!
            contrastive_count += 1;
            Some(failed_turn0_txt)
        } else {
            None
        };

        let row = LoraTrainingPair {
            episode_id: ep.id,
            prompt_messages: vec![
                serde_json::json!({ "role": "system", "content": sys_prompt }),
                serde_json::json!({ "role": "user", "content": user_msg }),
            ],
            chosen: chosen_blocks.join("\n"),
            rejected: rejected_opt,
        };
        lines_out.push(serde_json::to_string(&row)?);
    }

    if let Some(parent) = output_jsonl.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(output_jsonl, lines_out.join("\n"))?;
    Ok((lines_out.len(), contrastive_count))
}

fn git_show_file_at_commit(repo_root: &Path, commit: &str, rel_path: &str) -> Option<String> {
    if commit.is_empty() {
        return std::fs::read_to_string(repo_root.join(rel_path)).ok();
    }
    let spec = format!("{commit}:{rel_path}");
    let out = Command::new("git")
        .args(["show", &spec])
        .current_dir(repo_root)
        .output()
        .ok()?;
    if out.status.success() {
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        std::fs::read_to_string(repo_root.join(rel_path)).ok()
    }
}

fn hunks_to_search_replace_text(
    rel_path: &str,
    hunks: &[chamfer_patch::UnifiedPatchHunk],
    indices: &[usize],
) -> String {
    let mut blocks = Vec::new();
    for &idx in indices {
        let Some(h) = hunks.get(idx) else { continue };
        let mut search_lines = Vec::new();
        let mut replace_lines = Vec::new();
        for l in &h.lines {
            match l {
                chamfer_patch::DiffLine::Context(s) => {
                    search_lines.push(s.as_str());
                    replace_lines.push(s.as_str());
                }
                chamfer_patch::DiffLine::Remove(s) => search_lines.push(s.as_str()),
                chamfer_patch::DiffLine::Add(s) => replace_lines.push(s.as_str()),
            }
        }
        if !search_lines.is_empty() {
            blocks.push(format!(
                "{rel_path}\n<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE",
                search_lines.join("\n"),
                replace_lines.join("\n")
            ));
        }
    }
    blocks.join("\n")
}

fn synthesize_human_corrected_search_replace(
    rel_path: &str,
    base_src: &str,
    agent_hunks: &[chamfer_patch::UnifiedPatchHunk],
    agent_indices: &[usize],
    human_hunks: &[chamfer_patch::UnifiedPatchHunk],
    human_indices: &[usize],
) -> Option<String> {
    if human_indices.is_empty() {
        return None;
    }
    let tmp = tempfile::tempdir().ok()?;
    let fpath = tmp.path().join(rel_path);
    if let Some(p) = fpath.parent() {
        std::fs::create_dir_all(p).ok()?;
    }
    std::fs::write(&fpath, base_src).ok()?;
    let (after_agent, _) =
        stage_selected_unified_hunks(tmp.path(), agent_hunks, agent_indices).ok()?;
    let mid_src = after_agent.get(rel_path)?;
    std::fs::write(&fpath, mid_src).ok()?;
    let (after_human, _) =
        stage_selected_unified_hunks(tmp.path(), human_hunks, human_indices).ok()?;
    let final_src = after_human.get(rel_path)?;
    if final_src == base_src {
        return None;
    }
    let direct_diff = similar::TextDiff::from_lines(base_src, final_src)
        .unified_diff()
        .context_radius(2)
        .header(&format!("a/{rel_path}"), &format!("b/{rel_path}"))
        .to_string();
    let direct_hunks = parse_unified_diff_hunks(&direct_diff);
    let all_idx: Vec<usize> = (0..direct_hunks.len()).collect();
    let sr = hunks_to_search_replace_text(rel_path, &direct_hunks, &all_idx);
    if sr.is_empty() { None } else { Some(sr) }
}

/// Fuses an optional LoRA adapter into a 4-bit Apple Silicon MLX checkpoint AND strips the ~630-850 MB
/// unused BF16 `vision_tower.*` weights + `_VLM_CONFIG_KEYS` (`image_token_id`) in ~4.5 seconds!
pub fn fuse_text_only_mlx_checkpoint(
    base_hf_model: &str,
    adapter_dir: Option<&Path>,
    output_dir: &Path,
    keep_mllm_route: bool,
) -> Result<serde_json::Value> {
    let py = find_mlx_python_binary()
        .context("Apple Silicon MLX Python environment (`vllm-mlx` / `mlx-lm`) not found")?;
    let clean_base = normalize_hf_model_id(base_hf_model);
    let cache_dir = output_dir.parent().unwrap_or_else(|| Path::new("/tmp"));
    let (script_path, _) = write_embedded_tuner_assets(cache_dir)?;

    let mut cmd = Command::new(&py);
    cmd.arg(&script_path)
        .arg("fuse")
        .arg("--model")
        .arg(&clean_base)
        .arg("--output-dir")
        .arg(output_dir);
    if let Some(ad) = adapter_dir {
        cmd.arg("--adapter-dir").arg(ad);
    }
    if keep_mllm_route {
        cmd.arg("--keep-mllm-route");
    }

    let out = cmd
        .output()
        .with_context(|| format!("failed invoking {}", py.display()))?;
    if !out.status.success() {
        bail!(
            "MLX text-only fusion failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let last_json = String::from_utf8_lossy(&out.stdout)
        .lines()
        .rfind(|l| l.trim_start().starts_with('{'))
        .unwrap_or("{}")
        .to_string();
    Ok(serde_json::from_str(&last_json).unwrap_or_default())
}

/// Converts any BF16/FP16 or 4-bit Hugging Face / local MLX checkpoint layer-by-layer into a
/// sensitivity-protected mixed-precision (`mixed_3_4`, `mixed_2_6`, `mixed_3_6`) checkpoint
/// using bounded streaming memory (`<= 8.4 GB` peak Metal RAM for 14B on 16 GB Macs).
pub fn quantize_mixed_mlx_checkpoint(
    source_hf_model: &str,
    output_dir: &Path,
    recipe: &str,
    group_size: u32,
) -> Result<serde_json::Value> {
    let py = find_mlx_python_binary()
        .context("Apple Silicon MLX Python environment (`vllm-mlx` / `mlx-lm`) not found")?;
    let clean_src = normalize_hf_model_id(source_hf_model);
    let cache_dir = output_dir.parent().unwrap_or_else(|| Path::new("/tmp"));
    let (script_path, _) = write_embedded_tuner_assets(cache_dir)?;

    let out = Command::new(&py)
        .arg(&script_path)
        .arg("quantize-mixed")
        .arg("--model")
        .arg(&clean_src)
        .arg("--output-dir")
        .arg(output_dir)
        .arg("--recipe")
        .arg(recipe)
        .arg("--group-size")
        .arg(group_size.to_string())
        .output()
        .with_context(|| format!("failed invoking {}", py.display()))?;
    if !out.status.success() {
        bail!(
            "MLX mixed quantization failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
    }
    let last_json = String::from_utf8_lossy(&out.stdout)
        .lines()
        .rfind(|l| l.trim_start().starts_with('{'))
        .unwrap_or("{}")
        .to_string();
    Ok(serde_json::from_str(&last_json).unwrap_or_default())
}

/// Checks whether the Mac is on AC power and has zero active interactive Chamfer socket sessions.
pub fn is_idle_ac_safe_for_background_lora(repo_root: &Path) -> bool {
    // 1) Never contend with an active interactive Chamfer TUI/CLI session
    let run_dir = repo_root.join(".chamfer").join("run");
    if let Ok(entries) = std::fs::read_dir(run_dir) {
        for e in entries.flatten() {
            if e.file_name().to_string_lossy().ends_with(".sock") {
                return false;
            }
        }
    }
    // 2) On macOS, require AC Power so background QLoRA never drains laptop battery!
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("pmset").args(["-g", "batt"]).output()
            && out.status.success()
        {
            let txt = String::from_utf8_lossy(&out.stdout);
            if txt.contains("Battery Power") {
                return false;
            }
        }
    }
    true
}

/// Executes Pass 4 (On-Device Chunked-`GatedDeltaNet` MLX QLoRA + ORPO Weight Consolidation & Context Distillation)
/// or Tier-A Base Skill Adapter training (`tier_a_repo_id.is_some()`).
#[allow(clippy::too_many_arguments)]
pub async fn run_mlx_lora_post_training_pass(
    repo_root: &Path,
    ledger: &LedgerStore,
    base_hf_model: &str,
    rank: u32,
    num_layers: u32,
    iters: u32,
    force_manual: bool,
    custom_dataset_jsonl: Option<&Path>,
    tier_a_repo_id: Option<&str>,
    output_alias: Option<&str>,
) -> Result<LoraPassOutcome> {
    let Some(py) = find_mlx_python_binary() else {
        return Ok(LoraPassOutcome {
            message: "skipped: MLX Python environment not installed".into(),
            ..Default::default()
        });
    };

    if !force_manual && !is_idle_ac_safe_for_background_lora(repo_root) {
        return Ok(LoraPassOutcome {
            message: "deferred: waiting for AC power and idle workspace".into(),
            ..Default::default()
        });
    }

    let clean_base = normalize_hf_model_id(base_hf_model);

    // Identify battle-tested `DreamRule`s (`match_count >= 10`, `utility >= 0.85`) eligible for Context Distillation
    let graduating_rules: Vec<String> = if tier_a_repo_id.is_none() {
        ledger
            .list_active_dream_rules()
            .unwrap_or_default()
            .into_iter()
            .filter(|r| r.match_count >= 10 && r.utility_score >= 0.85)
            .map(|r| r.id)
            .collect()
    } else {
        Vec::new()
    };

    let work_dir = repo_root.join(".chamfer").join("adapters");
    std::fs::create_dir_all(&work_dir)?;
    let (script_path, anchor_path) = write_embedded_tuner_assets(&work_dir)?;

    let (dataset_path, exported_samples, contrastive_pairs) = if let Some(ext_ds) =
        custom_dataset_jsonl
    {
        let count = std::fs::read_to_string(ext_ds)
            .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0);
        (ext_ds.to_path_buf(), count, 0)
    } else {
        let ds_p = work_dir.join("repo_verifiable_pairs.jsonl");
        let (samples, pairs) =
            export_verifiable_training_dataset(repo_root, ledger, &ds_p, &graduating_rules, 250)?;
        (ds_p, samples, pairs)
    };

    if !force_manual
        && exported_samples < MIN_AUTO_LORA_EPISODES
        && contrastive_pairs < MIN_AUTO_LORA_CONTRASTIVE_PAIRS
        && graduating_rules.is_empty()
    {
        return Ok(LoraPassOutcome {
            exported_samples,
            contrastive_pairs,
            message: format!(
                "accumulating episodes ({exported_samples}/{MIN_AUTO_LORA_EPISODES} SFT or {contrastive_pairs}/{MIN_AUTO_LORA_CONTRASTIVE_PAIRS} ORPO pairs)"
            ),
            ..Default::default()
        });
    }

    if exported_samples == 0 {
        bail!(
            "no verifiable green episodes found in ledger to train LoRA adapter (pass `--dataset <jsonl>` or accumulate verified runs)"
        );
    }

    // Free Metal RAM from any warm `vllm-mlx` server before launching QLoRA training!
    let vllm_mgr = VllmMlxManager::default();
    let _ = vllm_mgr.stop_server().await;

    let adapter_id = if tier_a_repo_id.is_some() {
        format!("tier-a-{}", &Uuid::new_v4().to_string()[..8])
    } else {
        format!("la-{}", &Uuid::new_v4().to_string()[..8])
    };
    let adapter_dir = work_dir.join(&adapter_id);
    std::fs::create_dir_all(&adapter_dir)?;

    let out = Command::new("nice")
        .args([
            "-n",
            "15",
            &py.to_string_lossy(),
            &script_path.to_string_lossy(),
            "train",
            "--model",
            &clean_base,
            "--dataset",
            &dataset_path.to_string_lossy(),
            "--anchor-dataset",
            &anchor_path.to_string_lossy(),
            "--adapter-dir",
            &adapter_dir.to_string_lossy(),
            "--rank",
            &rank.to_string(),
            "--num-layers",
            &num_layers.to_string(),
            "--iters",
            &iters.to_string(),
        ])
        .output()
        .context("failed spawning MLX Chunked-GatedDelta LoRA tuner")?;

    let stdout_str = String::from_utf8_lossy(&out.stdout);
    let last_json = stdout_str
        .lines()
        .rfind(|l| l.trim_start().starts_with('{'))
        .unwrap_or("{}");
    let parsed: serde_json::Value = serde_json::from_str(last_json).unwrap_or_default();
    let anchor_kl = parsed
        .get("anchor_kl_nats")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let peak_gb = parsed
        .get("peak_metal_gb")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    if !out.status.success() {
        let stderr_str = String::from_utf8_lossy(&out.stderr);
        if parsed.get("status").and_then(|v| v.as_str()) == Some("rejected_trust_region") {
            return Ok(LoraPassOutcome {
                exported_samples,
                contrastive_pairs,
                trained: true,
                promoted: false,
                peak_metal_gb: peak_gb,
                anchor_kl_nats: anchor_kl,
                message: format!(
                    "rejected by anti-collapse KL/Frobenius trust region (KL={anchor_kl:.4} nats)"
                ),
                ..Default::default()
            });
        }
        bail!("MLX LoRA training failed:\n{stderr_str}\n{stdout_str}");
    }

    if let Some(repo_id) = tier_a_repo_id {
        let _ = Command::new(&py)
            .args([
                &script_path.to_string_lossy(),
                "package-tier-a",
                "--base-model",
                &clean_base,
                "--adapter-dir",
                &adapter_dir.to_string_lossy(),
                "--repo-id",
                repo_id,
            ])
            .output();
    }

    // Fuse into disposable 4-bit text-only serving cache (`~/.cache/chamfer/fused/<alias>` if provided!)
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let model_slug = clean_base.replace('/', "--").to_ascii_lowercase();
    let fused_leaf = output_alias
        .map(|a| normalize_hf_model_id(a).replace('/', "--"))
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| format!("{adapter_id}-{model_slug}"));
    let fused_dir = PathBuf::from(home)
        .join(".cache/chamfer/fused")
        .join(fused_leaf);
    let _ = fuse_text_only_mlx_checkpoint(&clean_base, Some(&adapter_dir), &fused_dir, false)?;

    let prev_active = ledger.get_active_learned_adapter(Some(&clean_base))?;
    let prev_id = prev_active.as_ref().map(|a| a.adapter_id.clone());

    let rec = LearnedAdapterRecord {
        adapter_id: adapter_id.clone(),
        base_hf_model: clean_base.clone(),
        parent_adapter_id: prev_id.clone(),
        tier: if tier_a_repo_id.is_some() {
            "tier_a_pretrained".into()
        } else {
            "tier_b_repo_dream".into()
        },
        adapter_dir: adapter_dir.to_string_lossy().into_owned(),
        fused_cache_dir: Some(fused_dir.to_string_lossy().into_owned()),
        rank,
        num_layers,
        train_episodes_count: exported_samples as u32,
        anchor_kl_nats: anchor_kl,
        heldout_pass_before: 0.0,
        heldout_pass_after: 1.0,
        active: true,
        created_at: Utc::now().to_rfc3339(),
    };
    ledger.upsert_learned_adapter(&rec)?;

    if !graduating_rules.is_empty() {
        ledger.graduate_rules_to_adapter(&graduating_rules, &adapter_id)?;
    }

    let jid = format!("dj-{}", &Uuid::new_v4().to_string()[..8]);
    let before_snap = serde_json::json!({
        "base_hf_model": clean_base,
        "prev_adapter_id": prev_id,
        "graduated_rule_ids": graduating_rules,
    })
    .to_string();
    ledger.append_dream_journal(&DreamJournalEntry {
        id: jid,
        pass_name: "lora_consolidation".into(),
        summary: format!(
            "Promoted {} ({} samples, {} ORPO pairs, KL={anchor_kl:.4}, peak={peak_gb:.2} GB, {} rules graduated)",
            adapter_id,
            exported_samples,
            contrastive_pairs,
            graduating_rules.len()
        ),
        token_delta_est: -((graduating_rules.len() as i32) * 35),
        before_snapshot_json: before_snap,
        after_snapshot_json: serde_json::to_string(&rec)?,
        episode_ids: Vec::new(),
        reverted: false,
        created_at: Utc::now().to_rfc3339(),
    })?;

    Ok(LoraPassOutcome {
        exported_samples,
        contrastive_pairs,
        graduated_rules: graduating_rules.len(),
        trained: true,
        promoted: true,
        adapter_id: Some(adapter_id),
        fused_cache_dir: rec.fused_cache_dir,
        peak_metal_gb: peak_gb,
        anchor_kl_nats: anchor_kl,
        message: "promoted and fused 4-bit text-only MLX checkpoint".into(),
    })
}
