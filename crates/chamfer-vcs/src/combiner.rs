use crate::worktree::{WorktreeHandle, WorktreeManager, run_git};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::process::Command;
use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CombineTier {
    Tier1GitClean,
    Tier2AstStructural,
    Tier3NeedsIntegrator,
}

impl std::fmt::Display for CombineTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tier1GitClean => write!(f, "tier1_git_clean"),
            Self::Tier2AstStructural => write!(f, "tier2_ast_structural"),
            Self::Tier3NeedsIntegrator => write!(f, "tier3_needs_integrator"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnresolvedConflict {
    pub file_path: String,
    pub conflict_content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CombineOutcome {
    pub integration_handle: WorktreeHandle,
    pub tier_used: CombineTier,
    pub ast_merged_files: Vec<String>,
    pub unresolved_conflicts: Vec<UnresolvedConflict>,
}

/// 3-Tier Git Workspace Combiner:
/// Tier 1: Fast Git 3-way merge (`git merge`).
/// Tier 2: `mergiraf` (if installed) + built-in Pure-Rust Tree-sitter Structural 3-way AST Merge (0 LLM tokens!).
/// Tier 3: Scoped conflict extraction for Sandboxed Integrator agent.
pub fn combine_agent_worktrees(
    mgr: &WorktreeManager,
    session_id: &str,
    base_commit: &str,
    agent_handles: &[WorktreeHandle],
) -> Result<CombineOutcome> {
    let integration = mgr.create_worktree(session_id, "integration", Some(base_commit))?;
    let mut used_ast = false;
    let mut ast_merged_files = Vec::new();
    let mut unresolved_conflicts = Vec::new();

    for agent in agent_handles {
        // Ensure agent branch has its validated snapshot committed
        let _ = mgr.commit_worktree_snapshot(
            agent,
            &format!("chamfer snapshot for subagent {}", agent.agent_id),
        )?;

        let merge_status = Command::new("git")
            .args([
                "-c",
                "user.name=Chamfer Combiner",
                "-c",
                "user.email=chamfer@local",
                "merge",
                "--no-edit",
                &agent.branch,
            ])
            .current_dir(&integration.path)
            .output()?;

        if merge_status.status.success() {
            continue;
        }

        // Tier 1 encountered line-level conflicts -> escalate to Tier 2 Structural AST Merge!
        let conflicted_raw = run_git(
            &integration.path,
            &["diff", "--name-only", "--diff-filter=U"],
        )?;
        let conflicted_files: Vec<String> = conflicted_raw
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();

        let mut all_resolved_in_this_branch = true;
        for rel_file in conflicted_files {
            let base_blob = run_git(&integration.path, &["show", &format!(":1:{rel_file}")])
                .unwrap_or_default();
            let ours_blob = run_git(&integration.path, &["show", &format!(":2:{rel_file}")])
                .unwrap_or_default();
            let theirs_blob = run_git(&integration.path, &["show", &format!(":3:{rel_file}")])
                .unwrap_or_default();

            if let Some(merged_text) =
                try_tier2_structural_merge(&rel_file, &base_blob, &ours_blob, &theirs_blob)
            {
                std::fs::write(integration.path.join(&rel_file), &merged_text)?;
                run_git(&integration.path, &["add", &rel_file])?;
                used_ast = true;
                if !ast_merged_files.contains(&rel_file) {
                    ast_merged_files.push(rel_file);
                }
            } else {
                all_resolved_in_this_branch = false;
                let conflict_content =
                    std::fs::read_to_string(integration.path.join(&rel_file)).unwrap_or_default();
                unresolved_conflicts.push(UnresolvedConflict {
                    file_path: rel_file,
                    conflict_content,
                });
            }
        }

        if all_resolved_in_this_branch {
            run_git(
                &integration.path,
                &[
                    "-c",
                    "user.name=Chamfer AST Combiner",
                    "-c",
                    "user.email=chamfer@local",
                    "commit",
                    "--no-edit",
                ],
            )?;
        } else {
            // Leave conflict markers intact in integration worktree for Tier 3 Integrator repair
            break;
        }
    }

    let tier_used = if !unresolved_conflicts.is_empty() {
        CombineTier::Tier3NeedsIntegrator
    } else if used_ast {
        CombineTier::Tier2AstStructural
    } else {
        CombineTier::Tier1GitClean
    };

    Ok(CombineOutcome {
        integration_handle: integration,
        tier_used,
        ast_merged_files,
        unresolved_conflicts,
    })
}

/// Attempts `mergiraf` CLI if installed on host, then falls back to Chamfer's built-in
/// pure-Rust Tree-sitter top-level declaration 3-way AST merger!
pub fn try_tier2_structural_merge(
    file_path: &str,
    base: &str,
    ours: &str,
    theirs: &str,
) -> Option<String> {
    if let Some(ext_merged) = try_external_mergiraf(file_path, base, ours, theirs) {
        return Some(ext_merged);
    }
    ast_three_way_merge(file_path, base, ours, theirs)
}

fn try_external_mergiraf(file_path: &str, base: &str, ours: &str, theirs: &str) -> Option<String> {
    let dir = tempfile::tempdir().ok()?;
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("txt");
    let b_path = dir.path().join(format!("base.{ext}"));
    let o_path = dir.path().join(format!("ours.{ext}"));
    let t_path = dir.path().join(format!("theirs.{ext}"));
    std::fs::write(&b_path, base).ok()?;
    std::fs::write(&o_path, ours).ok()?;
    std::fs::write(&t_path, theirs).ok()?;

    let out = Command::new("mergiraf")
        .args(["merge"])
        .arg(&b_path)
        .arg(&o_path)
        .arg(&t_path)
        .output()
        .ok()?;
    if out.status.success() {
        let merged = String::from_utf8_lossy(&out.stdout).into_owned();
        if !merged.contains("<<<<<<<") {
            return Some(merged);
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AstDeclItem {
    key: String,
    source_text: String,
}

/// Built-in pure-Rust Tree-sitter 3-way structural AST merger for Rust (`.rs`) and Python (`.py`).
/// Resolves concurrent additions/modifications of distinct functions, structs, imports, modules,
/// and impl blocks at overlapping file lines with 0 LLM tokens!
pub fn ast_three_way_merge(
    file_path: &str,
    base: &str,
    ours: &str,
    theirs: &str,
) -> Option<String> {
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    let language = match ext.as_str() {
        "rs" => Language::from(tree_sitter_rust::LANGUAGE),
        "py" => Language::from(tree_sitter_python::LANGUAGE),
        _ => return None,
    };

    let base_items = extract_top_level_items(base, &language)?;
    let ours_items = extract_top_level_items(ours, &language)?;
    let theirs_items = extract_top_level_items(theirs, &language)?;

    let base_map: BTreeMap<&str, &str> = base_items
        .iter()
        .map(|i| (i.key.as_str(), i.source_text.as_str()))
        .collect();
    let ours_map: BTreeMap<&str, &str> = ours_items
        .iter()
        .map(|i| (i.key.as_str(), i.source_text.as_str()))
        .collect();
    let theirs_map: BTreeMap<&str, &str> = theirs_items
        .iter()
        .map(|i| (i.key.as_str(), i.source_text.as_str()))
        .collect();

    // Preserve deterministic ordering: Ours order first, followed by newly added items from Theirs
    let mut ordered_keys: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for item in &ours_items {
        if seen.insert(item.key.clone()) {
            ordered_keys.push(item.key.clone());
        }
    }
    for item in &theirs_items {
        if seen.insert(item.key.clone()) {
            ordered_keys.push(item.key.clone());
        }
    }

    let mut merged_blocks = Vec::new();
    for key in &ordered_keys {
        let k = key.as_str();
        let b = base_map.get(k).copied();
        let o = ours_map.get(k).copied();
        let t = theirs_map.get(k).copied();

        let chosen = match (b, o, t) {
            // Identical in both branches
            (_, Some(ov), Some(tv)) if ov.trim() == tv.trim() => Some(ov),
            // Unchanged in Ours, modified in Theirs
            (Some(bv), Some(ov), Some(tv)) if bv.trim() == ov.trim() => Some(tv),
            // Unchanged in Theirs, modified in Ours
            (Some(bv), Some(ov), Some(tv)) if bv.trim() == tv.trim() => Some(ov),
            // Deleted in Theirs while unchanged in Ours
            (Some(bv), Some(ov), None) if bv.trim() == ov.trim() => None,
            // Deleted in Ours while unchanged in Theirs
            (Some(bv), None, Some(tv)) if bv.trim() == tv.trim() => None,
            // Added only in Ours
            (None, Some(ov), None) => Some(ov),
            // Added only in Theirs
            (None, None, Some(tv)) => Some(tv),
            // True semantic collision on the exact same AST symbol!
            _ => return None,
        };

        if let Some(block) = chosen {
            merged_blocks.push(block.trim_end().to_string());
        }
    }

    let mut combined = merged_blocks.join("\n\n");
    combined.push('\n');

    // Final safety gate: verify merged output parses with ZERO syntax errors!
    let mut verifier = Parser::new();
    verifier.set_language(&language).ok()?;
    let tree = verifier.parse(&combined, None)?;
    if tree.root_node().has_error() {
        return None;
    }

    Some(combined)
}

fn extract_top_level_items(source: &str, language: &Language) -> Option<Vec<AstDeclItem>> {
    let mut parser = Parser::new();
    parser.set_language(language).ok()?;
    let tree = parser.parse(source, None)?;
    let root = tree.root_node();
    if root.has_error() {
        return None;
    }

    let bytes = source.as_bytes();
    let mut cursor = root.walk();
    let children: Vec<Node<'_>> = root.children(&mut cursor).collect();
    let mut items = Vec::new();
    let mut pending_prefix = String::new();
    let mut anon_counter = 0usize;

    for child in children {
        let kind = child.kind();
        let text = child.utf8_text(bytes).ok()?;
        // Attach doc comments and attributes (`#[derive(...)]`) to the declaration that follows!
        if kind == "line_comment"
            || kind == "block_comment"
            || kind == "attribute_item"
            || kind == "comment"
        {
            pending_prefix.push_str(text);
            pending_prefix.push('\n');
            continue;
        }

        let full_text = if pending_prefix.is_empty() {
            text.to_string()
        } else {
            let mut s = std::mem::take(&mut pending_prefix);
            s.push_str(text);
            s
        };

        let key = derive_ast_item_key(child, bytes, &mut anon_counter);
        items.push(AstDeclItem {
            key,
            source_text: full_text,
        });
    }

    //Ensure no duplicate keys exist within a single revision (which would make key-based merge ambiguous)
    let unique: HashSet<&str> = items.iter().map(|i| i.key.as_str()).collect();
    if unique.len() != items.len() {
        return None;
    }
    Some(items)
}

fn derive_ast_item_key(node: Node<'_>, src: &[u8], anon_idx: &mut usize) -> String {
    let kind = node.kind();
    if let Some(name_node) = node.child_by_field_name("name")
        && let Ok(name) = name_node.utf8_text(src)
    {
        return format!("{kind}::{name}");
    }
    if kind == "impl_item" {
        let ty = node
            .child_by_field_name("type")
            .and_then(|n| n.utf8_text(src).ok())
            .unwrap_or("anon");
        let tr = node
            .child_by_field_name("trait")
            .and_then(|n| n.utf8_text(src).ok())
            .unwrap_or("inherent");
        return format!("impl::{tr}::{ty}");
    }
    if kind == "use_declaration" || kind == "import_statement" || kind == "import_from_statement" {
        let norm: String = node
            .utf8_text(src)
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        return format!("import::{norm}");
    }
    *anon_idx += 1;
    format!("{kind}::#{anon_idx}")
}
