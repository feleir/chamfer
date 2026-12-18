use anyhow::{Context, Result, bail};
use chamfer_core::EditFormatKind;
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use std::collections::BTreeMap;
use std::path::Path;

/// Ultra-compact system contracts (< 130 tokens, ZERO JSON tool schemas!).
pub fn system_contract_for(format: EditFormatKind) -> &'static str {
    match format {
        EditFormatKind::SearchReplace => {
            "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY plain-text file edits—no prose, no JSON.\n\
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <relative_path>\n\
For each edit, write the relative file path on its own line followed immediately by:\n\
<<<<<<< SEARCH\n\
<only the 3-8 changed lines + 2 context lines; never full file>\n\
=======\n\
<replacement lines>\n\
>>>>>>> REPLACE"
        }
        EditFormatKind::AnchoredUdiff => {
            "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY unified diffs—no prose, no JSON.\n\
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <relative_path>\n\
Use exact context lines:\n\
--- a/<relative_path>\n\
+++ b/<relative_path>\n\
@@ ... @@\n\
 context\n\
-removed\n\
+added"
        }
        EditFormatKind::WholeFile => {
            "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY complete file blocks—no prose, no JSON.\n\
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <relative_path>\n\
For each modified or created file:\n\
FILE: <relative_path>\n\
```\n\
<full idiomatic file source>\n\
```"
        }
    }
}

/// Turn-aware system contract: omits `NEED_CONTEXT:` once context expansion has already occurred,
/// on repair turns, or when target files were explicitly pinned—preventing runaway `NEED_CONTEXT` loops!
pub fn system_contract_for_turn(format: EditFormatKind, allow_need_context: bool) -> String {
    let base = system_contract_for(format);
    if allow_need_context {
        base.to_string()
    } else {
        base.lines()
            .filter(|l| !l.contains("NEED_CONTEXT:"))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Extracts any `NEED_CONTEXT: <relative_path>` directives requested by the LLM for on-demand AST expansion.
pub fn parse_need_context_directives(raw_output: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in raw_output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("NEED_CONTEXT:") {
            for item in rest.split(',') {
                let cleaned = item
                    .trim()
                    .trim_matches('`')
                    .split("::")
                    .next()
                    .unwrap_or("")
                    .split(':')
                    .next()
                    .unwrap_or("")
                    .trim();
                if !cleaned.is_empty()
                    && !cleaned.contains("..")
                    && !paths.contains(&cleaned.to_string())
                {
                    paths.push(cleaned.to_string());
                }
            }
        }
    }
    paths
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileEditOperation {
    SearchReplace {
        file_path: String,
        search: String,
        replace: String,
    },
    UnifiedDiffHunk {
        file_path: String,
        lines: Vec<DiffLine>,
    },
    WholeFile {
        file_path: String,
        content: String,
    },
}

impl FileEditOperation {
    pub fn file_path(&self) -> &str {
        match self {
            Self::SearchReplace { file_path, .. }
            | Self::UnifiedDiffHunk { file_path, .. }
            | Self::WholeFile { file_path, .. } => file_path,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffLine {
    Context(String),
    Remove(String),
    Add(String),
}

/// Parses LLM plain-text output using the requested format with automatic fallback detection.
pub fn parse_edits(
    raw_output: &str,
    preferred: EditFormatKind,
    default_single_file: Option<&str>,
) -> Result<Vec<FileEditOperation>> {
    let primary = match preferred {
        EditFormatKind::SearchReplace => parse_search_replace(raw_output, default_single_file),
        EditFormatKind::AnchoredUdiff => parse_anchored_udiff(raw_output, default_single_file),
        EditFormatKind::WholeFile => parse_whole_file(raw_output, default_single_file),
    };
    if let Ok(ops) = primary
        && !ops.is_empty()
    {
        return Ok(ops);
    }

    // Resilient fallback if a local model switched plain-text formats
    if let Ok(ops) = parse_search_replace(raw_output, default_single_file)
        && !ops.is_empty()
    {
        return Ok(ops);
    }
    if let Ok(ops) = parse_anchored_udiff(raw_output, default_single_file)
        && !ops.is_empty()
    {
        return Ok(ops);
    }
    if let Ok(ops) = parse_whole_file(raw_output, default_single_file)
        && !ops.is_empty()
    {
        return Ok(ops);
    }

    bail!("no valid edit blocks found in model output")
}

fn clean_candidate_path(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("```") {
        // Check ` ```rust src/lib.rs ` style fence header
        if let Some(rest) = trimmed.strip_prefix("```") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() == 2 && looks_like_path(parts[1]) {
                return Some(normalize_rel_path(parts[1]));
            }
            if parts.len() == 1 && looks_like_path(parts[0]) {
                return Some(normalize_rel_path(parts[0]));
            }
        }
        return None;
    }
    let stripped = trimmed
        .trim_start_matches('#')
        .trim()
        .strip_prefix("FILE:")
        .or_else(|| trimmed.strip_prefix("File:"))
        .or_else(|| trimmed.strip_prefix("file:"))
        .unwrap_or(trimmed)
        .trim()
        .trim_matches('`')
        .trim_matches('*')
        .trim();
    if looks_like_path(stripped) {
        Some(normalize_rel_path(stripped))
    } else {
        None
    }
}

fn looks_like_path(s: &str) -> bool {
    if s.is_empty()
        || s.contains(' ')
        || s.starts_with('<')
        || s.starts_with('>')
        || s.starts_with('=')
    {
        return false;
    }
    (s.contains('/') || s.contains('.'))
        && !s.starts_with("http://")
        && !s.starts_with("https://")
        && !s.ends_with(':')
}

fn normalize_rel_path(s: &str) -> String {
    s.trim_start_matches("./")
        .trim_start_matches("a/")
        .trim_start_matches("b/")
        .to_string()
}

pub fn parse_search_replace(
    raw: &str,
    default_file: Option<&str>,
) -> Result<Vec<FileEditOperation>> {
    let lines: Vec<&str> = raw.lines().collect();
    let mut ops = Vec::new();
    let mut current_file: Option<String> = default_file.map(ToString::to_string);
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if line.trim_start().starts_with("<<<<<<<") {
            let file = current_file
                .clone()
                .or_else(|| default_file.map(ToString::to_string))
                .context("<<<<<<< SEARCH block missing preceding file path")?;
            i += 1;
            let mut search_lines = Vec::new();
            while i < lines.len() && !lines[i].trim_start().starts_with("=======") {
                if !lines[i].trim_start().starts_with("```") {
                    search_lines.push(lines[i]);
                }
                i += 1;
            }
            if i >= lines.len() {
                bail!("unterminated <<<<<<< SEARCH block (missing =======)");
            }
            i += 1; // skip =======
            let mut replace_lines = Vec::new();
            while i < lines.len() && !lines[i].trim_start().starts_with(">>>>>>>") {
                if !lines[i].trim_start().starts_with("```") {
                    replace_lines.push(lines[i]);
                }
                i += 1;
            }
            // Note: local models frequently emit `<|im_end|>` right after the last replacement line of a single
            // `<<<<<<< SEARCH ... =======` hunk without trailing `>>>>>>> REPLACE`. Because Chamfer's 0-ms Tree-sitter
            // syntax gate validates the resulting file AST before touching disk, accepting non-empty EOF-closed
            // replacement blocks is 100% syntax-safe while rescuing valid single-hunk patches!
            if i >= lines.len() && replace_lines.is_empty() {
                bail!("unterminated ======= block (missing >>>>>>> REPLACE)");
            }
            ops.push(FileEditOperation::SearchReplace {
                file_path: file,
                search: search_lines.join("\n"),
                replace: replace_lines.join("\n"),
            });
        } else if let Some(candidate) = clean_candidate_path(line) {
            current_file = Some(candidate);
        }
        i += 1;
    }
    Ok(ops)
}

pub fn parse_anchored_udiff(
    raw: &str,
    default_file: Option<&str>,
) -> Result<Vec<FileEditOperation>> {
    let mut ops = Vec::new();
    let mut current_file: Option<String> = default_file.map(ToString::to_string);
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = rest.split_whitespace().next().unwrap_or("");
            if path != "/dev/null" {
                current_file = Some(normalize_rel_path(path));
            }
            i += 1;
            continue;
        }
        if line.starts_with("--- ") {
            i += 1;
            continue;
        }
        if line.starts_with("@@") {
            let file = current_file
                .clone()
                .context("unified diff hunk @@ missing +++ file header")?;
            i += 1;
            let mut hunk_lines = Vec::new();
            while i < lines.len() {
                let hl = lines[i];
                if hl.starts_with("@@")
                    || hl.starts_with("--- ")
                    || hl.starts_with("+++ ")
                    || hl.starts_with("```")
                {
                    break;
                }
                if let Some(added) = hl.strip_prefix('+') {
                    hunk_lines.push(DiffLine::Add(added.to_string()));
                } else if let Some(removed) = hl.strip_prefix('-') {
                    hunk_lines.push(DiffLine::Remove(removed.to_string()));
                } else if let Some(ctx) = hl.strip_prefix(' ') {
                    hunk_lines.push(DiffLine::Context(ctx.to_string()));
                } else if hl.is_empty() {
                    hunk_lines.push(DiffLine::Context(String::new()));
                } else {
                    break;
                }
                i += 1;
            }
            if !hunk_lines.is_empty() {
                ops.push(FileEditOperation::UnifiedDiffHunk {
                    file_path: file,
                    lines: hunk_lines,
                });
            }
            continue;
        }
        i += 1;
    }
    Ok(ops)
}

pub fn parse_whole_file(raw: &str, default_file: Option<&str>) -> Result<Vec<FileEditOperation>> {
    let lines: Vec<&str> = raw.lines().collect();
    let mut ops = Vec::new();
    let mut pending_file: Option<String> = None;
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        // Only accept explicit `FILE:` headers or true path-only lines (not prose sentences ending in `.`)
        if (trimmed.starts_with("FILE:")
            || trimmed.starts_with("File:")
            || (!trimmed.contains(' ') && trimmed.contains('/')))
            && let Some(p) = clean_candidate_path(line)
        {
            pending_file = Some(p);
        } else if default_file.is_none()
            && !trimmed.contains(' ')
            && let Some(p) = clean_candidate_path(line)
        {
            pending_file = Some(p);
        }

        if trimmed.starts_with("```") {
            if pending_file.is_none() {
                pending_file =
                    clean_candidate_path(line).or_else(|| default_file.map(ToString::to_string));
            }
            if let Some(file) = pending_file.take() {
                i += 1;
                let mut body = Vec::new();
                while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                    body.push(lines[i]);
                    i += 1;
                }
                let has_conflict_markers = body.iter().any(|l| {
                    let t = l.trim_start();
                    t.starts_with("<<<<<<<") || t == "=======" || t.starts_with(">>>>>>>")
                });
                if !has_conflict_markers {
                    let mut content = body.join("\n");
                    if !content.is_empty() && !content.ends_with('\n') {
                        content.push('\n');
                    }
                    ops.push(FileEditOperation::WholeFile {
                        file_path: file,
                        content,
                    });
                }
            }
        }
        i += 1;
    }

    // Fallback for single-file tasks where a local model emitted raw unfenced code directly
    if ops.is_empty()
        && let Some(single) = default_file
    {
        let trimmed_raw = raw.trim();
        let looks_like_raw_code = trimmed_raw.starts_with("def ")
            || trimmed_raw.starts_with("import ")
            || trimmed_raw.starts_with("from ")
            || trimmed_raw.starts_with("class ")
            || trimmed_raw.starts_with("pub ")
            || trimmed_raw.starts_with("use ")
            || trimmed_raw.starts_with("fn ")
            || trimmed_raw.starts_with("mod ")
            || trimmed_raw.starts_with("#![");
        let has_conflict_markers = trimmed_raw.contains("<<<<<<<")
            || trimmed_raw.contains(">>>>>>>")
            || trimmed_raw.lines().any(|l| l.trim() == "=======");
        if looks_like_raw_code && !has_conflict_markers {
            let mut content = trimmed_raw.to_string();
            content.push('\n');
            ops.push(FileEditOperation::WholeFile {
                file_path: single.to_string(),
                content,
            });
        }
    }

    Ok(ops)
}

/// Applies an edit operation to an in-memory string (None if file does not yet exist).
pub fn apply_operation_to_buffer(existing: Option<&str>, op: &FileEditOperation) -> Result<String> {
    match op {
        FileEditOperation::WholeFile { content, .. } => Ok(content.clone()),
        FileEditOperation::SearchReplace {
            file_path,
            search,
            replace,
        } => apply_search_replace_buffer(existing, file_path, search, replace),
        FileEditOperation::UnifiedDiffHunk { file_path, lines } => {
            apply_udiff_hunk_buffer(existing.unwrap_or(""), file_path, lines)
        }
    }
}

fn apply_search_replace_buffer(
    existing: Option<&str>,
    file_path: &str,
    search: &str,
    replace: &str,
) -> Result<String> {
    if search.trim().is_empty() {
        return match existing {
            None | Some("") => {
                let mut out = replace.to_string();
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                Ok(out)
            }
            Some(cur) => bail!(
                "empty SEARCH block is only allowed when creating a new/empty file ({file_path}), current len={}",
                cur.len()
            ),
        };
    }

    let source = existing
        .with_context(|| format!("target file '{file_path}' does not exist for SEARCH block"))?;

    // Tier 1: Exact substring match (when unique or first exact match)
    if let Some(idx) = source.find(search) {
        let mut out = String::with_capacity(source.len() + replace.len());
        out.push_str(&source[..idx]);
        out.push_str(replace);
        out.push_str(&source[idx + search.len()..]);
        return Ok(out);
    }

    // Tier 1.5: Elision-marker-aware split matching!
    // When `AstSpanSlicer` elides unchanged sections with `// ... [elided ...]` (or `# ...`),
    // models sometimes include those markers inside `SEARCH` (and `REPLACE`). Splitting around aligned
    // elision markers applies each real code hunk cleanly without deleting elided middle lines!
    if search.lines().any(is_elision_marker_line)
        && let Some(patched) = try_apply_elided_search_replace(source, file_path, search, replace)
    {
        return Ok(patched);
    }

    let src_lines: Vec<&str> = source.lines().collect();
    let search_lines: Vec<&str> = search.lines().collect();
    let replace_lines: Vec<&str> = replace.lines().collect();
    let trailing_newline = source.ends_with('\n');

    if search_lines.is_empty() || search_lines.len() > src_lines.len() {
        bail!("SEARCH block in '{file_path}' exceeds or misses file lines");
    }

    // Tier 2: Trailing-whitespace-normalized line match
    for start in 0..=(src_lines.len() - search_lines.len()) {
        let matches = src_lines[start..start + search_lines.len()]
            .iter()
            .zip(search_lines.iter())
            .all(|(a, b)| a.trim_end() == b.trim_end());
        if matches {
            return Ok(splice_lines(
                &src_lines,
                start,
                search_lines.len(),
                &replace_lines
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect::<Vec<_>>(),
                trailing_newline,
            ));
        }
    }

    // Tier 3: Indentation-relative match (preserves actual base indentation delta!)
    for start in 0..=(src_lines.len() - search_lines.len()) {
        let window = &src_lines[start..start + search_lines.len()];
        let trimmed_match = window
            .iter()
            .zip(search_lines.iter())
            .all(|(a, b)| a.trim() == b.trim());
        if trimmed_match {
            let delta = first_non_empty_indent(window) as isize
                - first_non_empty_indent(&search_lines) as isize;
            let adjusted: Vec<String> = replace_lines
                .iter()
                .map(|line| shift_indent(line, delta))
                .collect();
            return Ok(splice_lines(
                &src_lines,
                start,
                search_lines.len(),
                &adjusted,
                trailing_newline,
            ));
        }
    }

    // Tier 4: Small-file complete-module replacement fallback (when existing file <= 90 lines
    // and REPLACE is a complete syntactically valid module replacing a starter stub)
    if src_lines.len() <= 90
        && replace_lines.len() >= 3
        && (replace.contains("pub fn ")
            || replace.contains("fn ")
            || replace.contains("def ")
            || replace.contains("class "))
        && crate::syntax::validate_file_syntax(file_path, replace).is_empty()
    {
        let mut out = replace.to_string();
        if !out.ends_with('\n') {
            out.push('\n');
        }
        return Ok(out);
    }

    bail!("failed to match SEARCH block in '{file_path}'")
}

fn is_elision_marker_line(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("// ... [elided")
        || t.starts_with("# ... [elided")
        || t == "// ..."
        || t == "# ..."
        || t == "/* ... */"
}

fn split_on_elision_markers(block: &str) -> (Vec<String>, usize) {
    let mut segments = Vec::new();
    let mut cur = Vec::new();
    let mut marker_count = 0usize;
    for line in block.lines() {
        if is_elision_marker_line(line) {
            marker_count += 1;
            if !cur.is_empty() {
                segments.push(cur.join("\n"));
                cur.clear();
            }
        } else {
            cur.push(line);
        }
    }
    if !cur.is_empty() {
        segments.push(cur.join("\n"));
    }
    (segments, marker_count)
}

fn try_apply_elided_search_replace(
    source: &str,
    file_path: &str,
    search: &str,
    replace: &str,
) -> Option<String> {
    // Case A: Leading/trailing elision lines only -> strip outer elision lines and retry directly!
    let s_trimmed: Vec<&str> = search
        .lines()
        .skip_while(|l| is_elision_marker_line(l))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .skip_while(|l| is_elision_marker_line(l))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let r_trimmed: Vec<&str> = replace
        .lines()
        .skip_while(|l| is_elision_marker_line(l))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .skip_while(|l| is_elision_marker_line(l))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    if !s_trimmed.is_empty() && !s_trimmed.iter().any(|l| is_elision_marker_line(l)) {
        let s_clean = s_trimmed.join("\n");
        let r_clean = r_trimmed.join("\n");
        return apply_search_replace_buffer(Some(source), file_path, &s_clean, &r_clean).ok();
    }

    // Case B: Aligned internal elision markers in both SEARCH and REPLACE -> apply paired sub-hunks!
    let (s_segs, s_markers) = split_on_elision_markers(&s_trimmed.join("\n"));
    let (r_segs, r_markers) = split_on_elision_markers(&r_trimmed.join("\n"));
    if s_markers > 0 && s_markers == r_markers && s_segs.len() == r_segs.len() && !s_segs.is_empty()
    {
        let mut working = source.to_string();
        for (s_part, r_part) in s_segs.iter().zip(r_segs.iter()) {
            if s_part.trim() == r_part.trim() {
                continue;
            }
            working =
                apply_search_replace_buffer(Some(&working), file_path, s_part, r_part).ok()?;
        }
        return Some(working);
    }
    None
}

fn apply_udiff_hunk_buffer(source: &str, file_path: &str, hunk: &[DiffLine]) -> Result<String> {
    let expected_old: Vec<&str> = hunk
        .iter()
        .filter_map(|l| match l {
            DiffLine::Context(s) | DiffLine::Remove(s) => Some(s.as_str()),
            DiffLine::Add(_) => None,
        })
        .collect();

    let new_block: Vec<String> = hunk
        .iter()
        .filter_map(|l| match l {
            DiffLine::Context(s) | DiffLine::Add(s) => Some(s.clone()),
            DiffLine::Remove(_) => None,
        })
        .collect();

    if expected_old.is_empty() {
        let mut out = source.to_string();
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&new_block.join("\n"));
        out.push('\n');
        return Ok(out);
    }

    let src_lines: Vec<&str> = source.lines().collect();
    let trailing_newline = source.ends_with('\n') || source.is_empty();
    if expected_old.len() > src_lines.len() {
        bail!("unified diff hunk in '{file_path}' larger than file");
    }

    for start in 0..=(src_lines.len() - expected_old.len()) {
        let exact_or_trim = src_lines[start..start + expected_old.len()]
            .iter()
            .zip(expected_old.iter())
            .all(|(a, b)| a.trim_end() == b.trim_end());
        if exact_or_trim {
            return Ok(splice_lines(
                &src_lines,
                start,
                expected_old.len(),
                &new_block,
                trailing_newline,
            ));
        }
    }

    bail!("could not locate unified diff anchor lines in '{file_path}'")
}

fn first_non_empty_indent(lines: &[&str]) -> usize {
    lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.len() - l.trim_start_matches(' ').len())
        .unwrap_or(0)
}

fn shift_indent(line: &str, delta: isize) -> String {
    if line.trim().is_empty() {
        return String::new();
    }
    if delta >= 0 {
        format!("{}{}", " ".repeat(delta as usize), line)
    } else {
        let remove = (-delta) as usize;
        let leading_spaces = line.len() - line.trim_start_matches(' ').len();
        let actual_remove = remove.min(leading_spaces);
        line[actual_remove..].to_string()
    }
}

fn splice_lines(
    src_lines: &[&str],
    start: usize,
    remove_len: usize,
    replacement: &[String],
    trailing_newline: bool,
) -> String {
    let mut result: Vec<&str> = Vec::with_capacity(src_lines.len() + replacement.len());
    result.extend_from_slice(&src_lines[..start]);
    for r in replacement {
        result.push(r.as_str());
    }
    result.extend_from_slice(&src_lines[start + remove_len..]);
    let mut joined = result.join("\n");
    if trailing_newline && !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
}

#[derive(Debug, Clone)]
pub struct AppliedPatchSet {
    pub modified_files: BTreeMap<String, String>,
    pub unified_diff: String,
}

/// Transactionally computes all patched buffers inside `worktree_root`, rejecting path traversal,
/// and optionally writing them once every operation succeeds.
pub fn stage_operations_on_worktree(
    worktree_root: &Path,
    ops: &[FileEditOperation],
) -> Result<AppliedPatchSet> {
    let mut originals: BTreeMap<String, Option<String>> = BTreeMap::new();
    let mut buffers: BTreeMap<String, String> = BTreeMap::new();

    for op in ops {
        let rel = op.file_path();
        if rel.contains("..") || Path::new(rel).is_absolute() {
            bail!("refusing unsafe non-relative edit path: {rel}");
        }
        if !originals.contains_key(rel) {
            let full = worktree_root.join(rel);
            let existing = if full.exists() {
                Some(
                    std::fs::read_to_string(&full)
                        .with_context(|| format!("failed reading {}", full.display()))?,
                )
            } else {
                None
            };
            if let Some(ref text) = existing {
                buffers.insert(rel.to_string(), text.clone());
            }
            originals.insert(rel.to_string(), existing);
        }
        let current = buffers.get(rel).map(String::as_str);
        let updated = apply_operation_to_buffer(current, op)?;
        buffers.insert(rel.to_string(), updated);
    }

    let mut full_diff = String::new();
    for (rel, new_content) in &buffers {
        let old_content = originals.get(rel).and_then(|o| o.as_deref()).unwrap_or("");
        if old_content != new_content {
            let diff = TextDiff::from_lines(old_content, new_content)
                .unified_diff()
                .context_radius(3)
                .header(&format!("a/{rel}"), &format!("b/{rel}"))
                .to_string();
            full_diff.push_str(&diff);
        }
    }

    Ok(AppliedPatchSet {
        modified_files: buffers,
        unified_diff: full_diff,
    })
}

pub fn commit_patch_set_to_disk(worktree_root: &Path, patch: &AppliedPatchSet) -> Result<()> {
    for (rel, content) in &patch.modified_files {
        let dest = worktree_root.join(rel);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&dest, content)
            .with_context(|| format!("failed writing patched file {}", dest.display()))?;
    }
    Ok(())
}
