use crate::repomap::{RepoIndex, extract_query_terms};
use crate::tokenizer::count_tokens;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

/// Threshold (in lines) above which Chamfer slices target AST symbol spans instead of sending the whole file.
pub const LARGE_FILE_LINE_THRESHOLD: usize = 120;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlicedContextBundle {
    pub editable_files: Vec<String>,
    pub dependency_files: Vec<String>,
    pub repomap_block: String,
    pub dependency_signatures_block: String,
    pub editable_slices_block: String,
    pub raw_full_files_tokens: u32,
    pub sliced_bundle_tokens: u32,
}

impl SlicedContextBundle {
    /// Percentage of input context tokens saved compared to naively stuffing full files.
    pub fn token_savings_pct(&self) -> f64 {
        if self.raw_full_files_tokens == 0
            || self.sliced_bundle_tokens >= self.raw_full_files_tokens
        {
            return 0.0;
        }
        ((self.raw_full_files_tokens - self.sliced_bundle_tokens) as f64
            / self.raw_full_files_tokens as f64)
            * 100.0
    }
}

/// Builds a surgical context bundle:
/// 1. Compact Personalized PageRank RepoMap
/// 2. Signature-only headers for upstream dependency files (stripping function bodies `{ ... }`!)
/// 3. AST-span-sliced target editable files (keeping imports + relevant symbol bodies + exact context!)
pub fn build_surgical_context(
    worktree_root: &Path,
    index: &RepoIndex,
    query: &str,
    explicit_target_files: &[String],
    ranked_files: &[String],
    repomap_block: String,
    max_slice_tokens: u32,
) -> Result<SlicedContextBundle> {
    let editable_files: Vec<String> = if !explicit_target_files.is_empty() {
        explicit_target_files.to_vec()
    } else {
        ranked_files.iter().take(2).cloned().collect()
    };

    let editable_set: HashSet<&str> = editable_files.iter().map(String::as_str).collect();
    let dependency_files: Vec<String> = ranked_files
        .iter()
        .filter(|f| !editable_set.contains(f.as_str()))
        .take(3)
        .cloned()
        .collect();

    let mut raw_full_files_tokens = 0u32;
    for rel in editable_files.iter().chain(dependency_files.iter()) {
        if let Ok(full_text) = std::fs::read_to_string(worktree_root.join(rel)) {
            raw_full_files_tokens += count_tokens(&full_text);
        }
    }

    // 1. Dependency Signatures Only (zero implementation body bloat!)
    let mut dep_block = String::new();
    for dep_rel in &dependency_files {
        if let Some(info) = index.files.get(dep_rel)
            && !info.definitions.is_empty()
        {
            dep_block.push_str(&format!("// DEPENDENCY SIGNATURES: {dep_rel}\n"));
            for def in &info.definitions {
                dep_block.push_str(&format!("{};\n", def.signature));
            }
        }
    }

    // 2. Editable Slices (full file if small or brand-new; AST symbol spans if large!)
    let query_terms = extract_query_terms(query);
    let mut slices_block = String::new();
    let mut used_slice_tokens = 0u32;

    for edit_rel in &editable_files {
        let full_path = worktree_root.join(edit_rel);
        if !full_path.exists() {
            slices_block.push_str(&format!("// NEW FILE TO CREATE: {edit_rel}\n\n"));
            continue;
        }
        let source = std::fs::read_to_string(&full_path)?;
        let sliced = slice_single_editable_file(edit_rel, &source, index, &query_terms);
        let entry = format!("FILE: {edit_rel}\n```\n{sliced}\n```\n");
        let tok = count_tokens(&entry);
        if used_slice_tokens.saturating_add(tok) <= max_slice_tokens || slices_block.is_empty() {
            used_slice_tokens += tok;
            slices_block.push_str(&entry);
        }
    }

    let sliced_bundle_tokens = count_tokens(&repomap_block)
        + count_tokens(&dep_block)
        + count_tokens(&slices_block);

    Ok(SlicedContextBundle {
        editable_files,
        dependency_files,
        repomap_block,
        dependency_signatures_block: dep_block,
        editable_slices_block: slices_block,
        raw_full_files_tokens,
        sliced_bundle_tokens,
    })
}

fn slice_single_editable_file(
    rel_path: &str,
    source: &str,
    index: &RepoIndex,
    query_terms: &HashSet<String>,
) -> String {
    let lines: Vec<&str> = source.lines().collect();
    if lines.len() <= LARGE_FILE_LINE_THRESHOLD {
        return source.trim_end().to_string();
    }

    let Some(info) = index.files.get(rel_path) else {
        return lines[..LARGE_FILE_LINE_THRESHOLD].join("\n");
    };

    // Identify matching AST symbol line ranges
    let mut keep_line = vec![false; lines.len()];
    // Always preserve top imports / module attributes (first 18 lines)
    for flag in keep_line.iter_mut().take(18.min(lines.len())) {
        *flag = true;
    }

    let mut matched_any_symbol = false;
    for def in &info.definitions {
        let matches_query = query_terms.iter().any(|t| {
            def.name.eq_ignore_ascii_case(t)
                || def
                    .name
                    .to_ascii_lowercase()
                    .contains(&t.to_ascii_lowercase())
        });
        if matches_query {
            matched_any_symbol = true;
            let start_idx = def.start_line.saturating_sub(4);
            let end_idx = (def.end_line + 3).min(lines.len());
            for flag in &mut keep_line[start_idx..end_idx] {
                *flag = true;
            }
        }
    }

    if !matched_any_symbol {
        // Fallback: preserve top 80 lines + bottom 40 lines (where recent functions/tests live)
        for flag in keep_line.iter_mut().take(80.min(lines.len())) {
            *flag = true;
        }
        let tail_start = lines.len().saturating_sub(40);
        for flag in &mut keep_line[tail_start..] {
            *flag = true;
        }
    }

    let mut out_lines = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        if keep_line[i] {
            out_lines.push(lines[i].to_string());
            i += 1;
        } else {
            let skip_start = i + 1;
            while i < lines.len() && !keep_line[i] {
                i += 1;
            }
            let skip_end = i;
            out_lines.push(format!(
                "// ... [elided unchanged lines L{skip_start}-L{skip_end}] ..."
            ));
        }
    }
    out_lines.join("\n")
}
