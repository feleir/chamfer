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

    // 1. Dependency Signatures Only (zero implementation body bloat, strictly capped at <= 1,100 tokens!)
    let query_terms = extract_query_terms(query);
    let mut dep_block = String::new();
    let mut dep_used_tok = 0u32;
    for dep_rel in &dependency_files {
        if let Some(info) = index.files.get(dep_rel)
            && !info.definitions.is_empty()
        {
            let mut sorted_defs: Vec<_> = info.definitions.iter().collect();
            sorted_defs.sort_by_key(|d| {
                let hit = query_terms.iter().any(|qt| {
                    d.name.eq_ignore_ascii_case(qt)
                        || d.name.to_ascii_lowercase().contains(&qt.to_ascii_lowercase())
                });
                (!hit, d.start_line)
            });
            let mut section = format!("// DEPENDENCY SIGNATURES: {dep_rel}\n");
            for def in sorted_defs.into_iter().take(25) {
                section.push_str(&format!("{};\n", def.signature));
            }
            let sec_tok = count_tokens(&section);
            if dep_used_tok.saturating_add(sec_tok) <= 1100 || dep_block.is_empty() {
                dep_used_tok += sec_tok;
                dep_block.push_str(&section);
            }
        }
    }

    // 2. Editable Slices (full file if small or brand-new; AST symbol spans bounded to `max_slice_tokens` if large!)
    let mut slices_block = String::new();
    let mut used_slice_tokens = 0u32;
    let max_lines_per_file = ((max_slice_tokens as usize) / 8).clamp(110, 420);

    for edit_rel in &editable_files {
        let full_path = worktree_root.join(edit_rel);
        if !full_path.exists() {
            slices_block.push_str(&format!("// NEW FILE TO CREATE: {edit_rel}\n\n"));
            continue;
        }
        let source = std::fs::read_to_string(&full_path)?;
        let sliced = slice_single_editable_file(
            edit_rel,
            &source,
            index,
            &query_terms,
            max_lines_per_file,
        );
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
    max_kept_lines: usize,
) -> String {
    let lines: Vec<&str> = source.lines().collect();
    if lines.len() <= LARGE_FILE_LINE_THRESHOLD {
        return source.trim_end().to_string();
    }

    let Some(info) = index.files.get(rel_path) else {
        return lines[..LARGE_FILE_LINE_THRESHOLD.min(lines.len())].join("\n");
    };

    // Identify matching AST symbol line ranges
    let mut keep_line = vec![false; lines.len()];
    // Always preserve top imports / module attributes (first 18 lines)
    let mut kept_count = 18.min(lines.len());
    for flag in keep_line.iter_mut().take(kept_count) {
        *flag = true;
    }

    // Score every AST symbol definition by query term specificity + body identifier occurrences
    // (preventing short generic prefixes at the top of a 2,500-line file from crowding out deep target methods!)
    let mut scored_defs: Vec<(usize, &crate::repomap::SymbolDef)> = info
        .definitions
        .iter()
        .filter_map(|def| {
            let def_lower = def.name.to_ascii_lowercase();
            let mut score = 0usize;
            for t in query_terms {
                let tl = t.to_ascii_lowercase();
                if def_lower == tl {
                    score += 120;
                } else if tl.len() >= 5 && (def_lower.contains(&tl) || tl.contains(&def_lower)) {
                    score += 20;
                } else if tl.len() == 4 && def_lower.contains(&tl) {
                    score += 4;
                }
            }
            // Also check if rare query identifiers (>= 6 chars) appear inside this symbol's body lines
            let s_line = def.start_line.saturating_sub(1).min(lines.len());
            let e_line = def.end_line.min(lines.len());
            let span_len = e_line.saturating_sub(s_line);
            if span_len <= 140 && s_line < e_line {
                let body_slice = &lines[s_line..e_line];
                for t in query_terms {
                    if t.len() >= 6
                        && body_slice.iter().any(|l| l.contains(t.as_str()))
                    {
                        score += 25;
                    }
                }
            }
            if score > 0 { Some((score, def)) } else { None }
        })
        .collect();

    scored_defs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.start_line.cmp(&b.1.start_line))
    });

    let mut matched_any_symbol = false;
    for (_, def) in scored_defs {
        if kept_count >= max_kept_lines {
            break;
        }
        matched_any_symbol = true;
        let span_len = def.end_line.saturating_sub(def.start_line);
        let has_nested_children = info.definitions.iter().any(|child| {
            child.start_line > def.start_line && child.end_line <= def.end_line
        });
        // If this is a giant container class/impl (e.g. >130-line class) with nested methods,
        // keep ONLY its 14-line class header so nested matching methods are sliced surgically without blowing budget!
        let (start_idx, end_idx) = if span_len > 130 && has_nested_children {
            (
                def.start_line.saturating_sub(2),
                (def.start_line + 14).min(lines.len()),
            )
        } else {
            let s = def.start_line.saturating_sub(4);
            let max_span = max_kept_lines.saturating_sub(kept_count).max(30);
            let e = (def.end_line + 3).min(s + max_span).min(lines.len());
            (s, e)
        };
        for flag in &mut keep_line[start_idx..end_idx] {
            if !*flag {
                *flag = true;
                kept_count += 1;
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
