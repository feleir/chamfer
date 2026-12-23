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
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n\
For each edit, write the relative file path on its own line followed immediately by:\n\
<<<<<<< SEARCH\n\
<only the 3-8 changed lines + 2 context lines; never full file>\n\
=======\n\
<replacement lines>\n\
>>>>>>> REPLACE"
        }
        EditFormatKind::AnchoredUdiff => {
            "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY unified diffs—no prose, no JSON.\n\
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n\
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
If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n\
For each modified or created file:\n\
FILE: <relative_path>\n\
```\n\
<full idiomatic file source>\n\
```"
        }
    }
}

/// Turn-aware system contract: keeps the `< 85`-word system prompt 100% byte-identical across
/// repair turns so `vllm-mlx` and `Ollama` preserve prefix KV-cache blocks from token #0!
pub fn system_contract_for_turn(format: EditFormatKind, _allow_need_context: bool) -> String {
    system_contract_for(format).to_string()
}

/// Structured zero-bash context/symbol probe emitted by an agent turn (`NEED_CONTEXT:`, `READ_SYMBOL:`, `GREP_SYMBOL:`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextProbeSpec {
    FileOrSymbol(String),
    ReadSymbol {
        file_hint: Option<String>,
        symbol: String,
    },
    GrepSymbol(String),
}

/// Parses `NEED_CONTEXT: <path_or_path::symbol>`, `READ_SYMBOL: <[path::]symbol>`, and `GREP_SYMBOL: <pattern>`.
pub fn parse_context_probe_directives(raw_output: &str) -> Vec<ContextProbeSpec> {
    let mut out = Vec::new();
    for line in raw_output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("READ_SYMBOL:") {
            for item in rest.split(',') {
                let clean = item.trim().trim_matches('`');
                if clean.is_empty() || clean.contains("..") {
                    continue;
                }
                let spec = if let Some((f, s)) = clean.split_once("::") {
                    ContextProbeSpec::ReadSymbol {
                        file_hint: if f.trim().is_empty() {
                            None
                        } else {
                            Some(f.trim().to_string())
                        },
                        symbol: s.trim().to_string(),
                    }
                } else {
                    ContextProbeSpec::ReadSymbol {
                        file_hint: None,
                        symbol: clean.to_string(),
                    }
                };
                if !out.contains(&spec) {
                    out.push(spec);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("GREP_SYMBOL:") {
            let clean = rest.trim().trim_matches('`').trim_matches('"');
            if clean.len() >= 2 {
                let spec = ContextProbeSpec::GrepSymbol(clean.to_string());
                if !out.contains(&spec) {
                    out.push(spec);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("NEED_CONTEXT:") {
            for item in rest.split(',') {
                let clean = item.trim().trim_matches('`');
                if clean.is_empty() || clean.contains("..") {
                    continue;
                }
                let spec = if let Some((f, s)) = clean.split_once("::") {
                    ContextProbeSpec::ReadSymbol {
                        file_hint: if f.trim().is_empty() {
                            None
                        } else {
                            Some(f.trim().to_string())
                        },
                        symbol: s.trim().to_string(),
                    }
                } else if !clean.contains('/') && !clean.contains('.') {
                    ContextProbeSpec::ReadSymbol {
                        file_hint: None,
                        symbol: clean.to_string(),
                    }
                } else {
                    ContextProbeSpec::FileOrSymbol(
                        clean.split(':').next().unwrap_or(clean).trim().to_string(),
                    )
                };
                if !out.contains(&spec) {
                    out.push(spec);
                }
            }
        }
    }
    out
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

fn is_search_open_marker(line: &str) -> bool {
    let t = line.trim();
    let hashes = t.chars().take_while(|&c| c == '<').count();
    hashes >= 4 && (t.len() == hashes || t[hashes..].trim().eq_ignore_ascii_case("SEARCH"))
}

fn is_divider_marker(line: &str) -> bool {
    let t = line.trim();
    let eqs = t.chars().take_while(|&c| c == '=').count();
    eqs >= 4 && t.len() == eqs
}

fn is_replace_close_marker(line: &str) -> bool {
    let t = line.trim();
    let gt = t.chars().take_while(|&c| c == '>').count();
    gt >= 4 && (t.len() == gt || t[gt..].trim().eq_ignore_ascii_case("REPLACE"))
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
        if is_search_open_marker(line) {
            let file = current_file
                .clone()
                .or_else(|| default_file.map(ToString::to_string))
                .context("<<<<<<< SEARCH block missing preceding file path")?;
            i += 1;
            let mut search_lines = Vec::new();
            while i < lines.len() && !is_divider_marker(lines[i]) {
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
            let mut stopped_on_next_hunk = false;
            while i < lines.len() && !is_replace_close_marker(lines[i]) {
                // CRITICAL FIX: Never swallow a subsequent `<<<<<<< SEARCH` (or `<path>\n<<<<<<< SEARCH`)
                // into the previous hunk's replacement body when the model omitted `>>>>>>> REPLACE`!
                if is_search_open_marker(lines[i])
                    || (clean_candidate_path(lines[i]).is_some()
                        && i + 1 < lines.len()
                        && is_search_open_marker(lines[i + 1]))
                {
                    stopped_on_next_hunk = true;
                    break;
                }
                if !lines[i].trim_start().starts_with("```") {
                    replace_lines.push(lines[i]);
                }
                i += 1;
            }
            if i >= lines.len() && !stopped_on_next_hunk && replace_lines.is_empty() {
                bail!("unterminated ======= block (missing >>>>>>> REPLACE)");
            }
            ops.push(FileEditOperation::SearchReplace {
                file_path: file,
                search: search_lines.join("\n"),
                replace: replace_lines.join("\n"),
            });
            if stopped_on_next_hunk {
                continue;
            }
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
    let (ops, truncated_file) = salvage_completed_whole_files(raw, default_file);
    if let Some(unclosed_path) = truncated_file {
        bail!(
            "truncated mid-file: unclosed ``` code fence while generating '{unclosed_path}' ({} complete file(s) preceded it)",
            ops.len()
        );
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
        let has_conflict_markers = trimmed_raw.lines().any(|l| {
            is_search_open_marker(l) || is_divider_marker(l) || is_replace_close_marker(l)
        });
        if looks_like_raw_code && !has_conflict_markers {
            let mut content = trimmed_raw.to_string();
            content.push('\n');
            return Ok(vec![FileEditOperation::WholeFile {
                file_path: single.to_string(),
                content,
            }]);
        }
    }

    Ok(ops)
}

/// Extracts all **fully closed** (`FILE: <path>\n```...```) whole-file operations emitted in `raw`,
/// along with `Some(truncated_file_path)` if the stream hit `max_tokens` mid-file before closing ```` ``` ````
/// (or ended right after a dangling `FILE: <path>` header).
pub fn salvage_completed_whole_files(
    raw: &str,
    default_file: Option<&str>,
) -> (Vec<FileEditOperation>, Option<String>) {
    let lines: Vec<&str> = raw.lines().collect();
    let mut ops = Vec::new();
    let mut pending_file: Option<String> = None;
    let mut pending_was_explicit_header = false;
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if (trimmed.starts_with("FILE:") || trimmed.starts_with("File:"))
            && let Some(p) = clean_candidate_path(line)
        {
            pending_file = Some(p);
            pending_was_explicit_header = true;
        } else if !trimmed.contains(' ')
            && trimmed.contains('/')
            && let Some(p) = clean_candidate_path(line)
        {
            pending_file = Some(p);
            pending_was_explicit_header = false;
        } else if default_file.is_none()
            && !trimmed.contains(' ')
            && let Some(p) = clean_candidate_path(line)
        {
            pending_file = Some(p);
            pending_was_explicit_header = false;
        }

        if trimmed.starts_with("```") {
            if pending_file.is_none() {
                pending_file =
                    clean_candidate_path(line).or_else(|| default_file.map(ToString::to_string));
            }
            if let Some(file) = pending_file.take() {
                pending_was_explicit_header = false;
                i += 1;
                let mut body = Vec::new();
                while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                    body.push(lines[i]);
                    i += 1;
                }
                if i >= lines.len() {
                    // Stream ended before closing ``` fence — file was truncated mid-stream!
                    return (ops, Some(file));
                }
                let has_conflict_markers = body.iter().any(|l| {
                    is_search_open_marker(l) || is_divider_marker(l) || is_replace_close_marker(l)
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

    let dangling = if pending_was_explicit_header {
        pending_file
    } else {
        None
    };
    (ops, dangling)
}

/// Detects when an LLM output stream was cut off mid-file or mid-patch due to output token limits:
/// - Odd number of ```` ``` ```` code fence lines (an unclosed fenced code block)
/// - Dangling `FILE: <path>` header at the tail with no fenced body yet
/// - Unclosed `<<<<<<< SEARCH` block that never reached `>>>>>>> REPLACE`
pub fn has_unclosed_edit_block(raw: &str) -> bool {
    let mut fence_open = false;
    let mut in_search = false;
    let mut in_replace = false;
    let mut dangling_explicit_file = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if (trimmed.starts_with("FILE:") || trimmed.starts_with("File:"))
            && !fence_open
            && clean_candidate_path(line).is_some()
        {
            dangling_explicit_file = true;
        }
        if line.trim_start().starts_with("```") {
            fence_open = !fence_open;
            if fence_open {
                dangling_explicit_file = false;
            }
            continue;
        }
        if !fence_open {
            if is_search_open_marker(line) {
                in_search = true;
                in_replace = false;
                dangling_explicit_file = false;
            } else if in_search && is_divider_marker(line) {
                in_search = false;
                in_replace = true;
            } else if (in_search || in_replace) && is_replace_close_marker(line) {
                in_search = false;
                in_replace = false;
            }
        }
    }

    fence_open || dangling_explicit_file || in_search || in_replace
}

/// Seamlessly stitches a continuation stream chunk onto a mid-stream-truncated `prefix`:
/// - Strips redundant re-opened `FILE: <same_path>` + opening ```` ```lang ```` headers if `prefix` was already inside an open fence
/// - Deduplicates up to 20 overlapping boundary lines if the model echoed the last few lines of `prefix` for continuity
pub fn stitch_continuation_chunk(prefix: &str, continuation: &str) -> String {
    if continuation.is_empty() {
        return prefix.to_string();
    }
    let prefix_fence_open = prefix
        .lines()
        .filter(|l| l.trim_start().starts_with("```"))
        .count()
        % 2
        == 1;

    let mut cont_slice = continuation;
    if prefix_fence_open {
        // Check if the model started the continuation with `[FILE: ...]\n```[lang]\n` instead of raw code lines
        let c_lines: Vec<&str> = continuation.lines().collect();
        let mut strip_lines = 0usize;
        if let Some(first) = c_lines.first().map(|l| l.trim()) {
            if (first.starts_with("FILE:") || first.starts_with("File:"))
                && c_lines
                    .get(1)
                    .is_some_and(|l2| l2.trim_start().starts_with("```"))
            {
                strip_lines = 2;
            } else if first.starts_with("```") && first.len() > 3 && c_lines.len() > 1 {
                // Re-opened ` ```html ` or ` ```js ` header (NOT a bare closing ` ``` `!)
                strip_lines = 1;
            }
        }
        if strip_lines > 0 {
            let mut byte_off = 0usize;
            for _ in 0..strip_lines {
                if let Some(nl) = cont_slice[byte_off..].find('\n') {
                    byte_off += nl + 1;
                }
            }
            cont_slice = &cont_slice[byte_off..];
        }
    }

    // Line-level suffix/prefix overlap deduplication (up to 20 lines) when `prefix` ended on a newline
    let pref_lines: Vec<&str> = prefix.lines().collect();
    let cont_lines: Vec<&str> = cont_slice.lines().collect();
    let max_overlap = pref_lines.len().min(cont_lines.len()).min(20);
    let mut overlap_k = 0usize;
    if prefix.ends_with('\n') {
        for k in (1..=max_overlap).rev() {
            let p_tail = &pref_lines[pref_lines.len() - k..];
            let c_head = &cont_lines[..k];
            let non_trivial = p_tail.iter().any(|l| !l.trim().is_empty());
            if non_trivial && p_tail == c_head {
                overlap_k = k;
                break;
            }
        }
    }

    if overlap_k > 0 {
        let mut byte_off = 0usize;
        for _ in 0..overlap_k {
            if let Some(nl) = cont_slice[byte_off..].find('\n') {
                byte_off += nl + 1;
            } else {
                byte_off = cont_slice.len();
                break;
            }
        }
        return format!("{prefix}{}", &cont_slice[byte_off..]);
    }

    // Also handle mid-line suffix/prefix character overlap (up to 120 chars) if `prefix` was cut mid-token/mid-line!
    if !prefix.ends_with('\n') {
        let p_last_line = pref_lines.last().copied().unwrap_or("");
        let c_first_line = cont_lines.first().copied().unwrap_or("");
        let max_ch = p_last_line.len().min(c_first_line.len()).min(120);
        for byte_k in (4..=max_ch).rev() {
            if p_last_line.is_char_boundary(p_last_line.len() - byte_k)
                && c_first_line.is_char_boundary(byte_k)
                && p_last_line[p_last_line.len() - byte_k..] == c_first_line[..byte_k]
            {
                return format!("{prefix}{}", &cont_slice[byte_k..]);
            }
        }
    }

    format!("{prefix}{cont_slice}")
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

    // Strip any accidental `[elided unchanged lines ...]` marker echoed into REPLACE if SEARCH has none!
    let cleaned_replace_cow: std::borrow::Cow<'_, str> =
        if !search.lines().any(is_elision_marker_line)
            && replace
                .lines()
                .any(|l| l.contains("[elided unchanged lines"))
        {
            std::borrow::Cow::Owned(
                replace
                    .lines()
                    .filter(|l| !l.contains("[elided unchanged lines"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            )
        } else {
            std::borrow::Cow::Borrowed(replace)
        };
    let replace = cleaned_replace_cow.as_ref();

    // Tier 1: Exact substring match (rejecting ambiguous 1-2 line duplicate anchors in giant files)
    if let Some(idx) = source.find(search) {
        let has_second = source[idx + search.len()..].contains(search);
        if !has_second || search.lines().count() >= 3 {
            let mut out = String::with_capacity(source.len() + replace.len());
            out.push_str(&source[..idx]);
            out.push_str(replace);
            out.push_str(&source[idx + search.len()..]);
            return Ok(out);
        }
        bail!(
            "ambiguous short SEARCH block in '{file_path}' matches multiple locations; include 2-3 surrounding context lines"
        );
    }

    // Tier 1.5: Elision-marker-aware split matching!
    if search.lines().any(is_elision_marker_line)
        && let Some(patched) = try_apply_elided_search_replace(source, file_path, search, replace)
    {
        return Ok(patched);
    }

    let src_lines: Vec<&str> = source.lines().collect();
    let search_lines: Vec<&str> = search.lines().collect();
    let replace_lines: Vec<&str> = replace.lines().collect();
    let trailing_newline = source.ends_with('\n');

    if search_lines.is_empty() {
        bail!("empty SEARCH block in '{file_path}'");
    }

    if search_lines.len() <= src_lines.len() {
        // Tier 2: Trailing-whitespace-normalized line match (unique or >= 3 lines)
        let mut tier2_hits = Vec::new();
        for start in 0..=(src_lines.len() - search_lines.len()) {
            let matches = src_lines[start..start + search_lines.len()]
                .iter()
                .zip(search_lines.iter())
                .all(|(a, b)| a.trim_end() == b.trim_end());
            if matches {
                tier2_hits.push(start);
            }
        }
        if tier2_hits.len() == 1 || (!tier2_hits.is_empty() && search_lines.len() >= 3) {
            return Ok(splice_lines(
                &src_lines,
                tier2_hits[0],
                search_lines.len(),
                &replace_lines
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect::<Vec<_>>(),
                trailing_newline,
            ));
        }

        // Tier 3: Indentation-relative match (tab- and space-aware)
        let mut tier3_hits = Vec::new();
        for start in 0..=(src_lines.len() - search_lines.len()) {
            let window = &src_lines[start..start + search_lines.len()];
            let trimmed_match = window
                .iter()
                .zip(search_lines.iter())
                .all(|(a, b)| a.trim() == b.trim());
            if trimmed_match {
                tier3_hits.push(start);
            }
        }
        if tier3_hits.len() == 1 || (!tier3_hits.is_empty() && search_lines.len() >= 3) {
            let start = tier3_hits[0];
            let window = &src_lines[start..start + search_lines.len()];
            let adjusted = reindent_replace_lines(window, &search_lines, &replace_lines);
            return Ok(splice_lines(
                &src_lines,
                start,
                search_lines.len(),
                &adjusted,
                trailing_newline,
            ));
        }
    }

    // Tier 3.5: Unique Blank-Line & Pure-Comment-Insensitive Projection Match!
    // Rescues 4B/9B models that omit or add a blank line or `#`/`//` comment inside a multi-line SEARCH block.
    if let Some(patched) = try_apply_blank_comment_insensitive(
        &src_lines,
        &search_lines,
        &replace_lines,
        file_path,
        trailing_newline,
    ) {
        return Ok(patched);
    }

    // Tier 3.6: Python Folded/Omitted Docstring Bridge!
    // Rescues edits on large Python functions whose >16-line docstring was folded by AST slicing
    // when the model omits `# ... [elided]` or omits the docstring between `def ...:` and the body,
    // while preserving the full original docstring on disk untouched!
    if (file_path.ends_with(".py") || file_path.ends_with(".pyi"))
        && let Some(patched) = try_apply_python_docstring_bridge(
            &src_lines,
            &search_lines,
            &replace_lines,
            file_path,
            trailing_newline,
        )
    {
        return Ok(patched);
    }

    // Tier 3.8: Unique Outer-Anchor (>=0.88) + Mean (>=0.82) Levenshtein Fuzzy Match + 0-ms AST Syntax Gate!
    if let Some(patched) = try_apply_fuzzy_anchored_match(
        &src_lines,
        &search_lines,
        &replace_lines,
        file_path,
        trailing_newline,
    ) {
        return Ok(patched);
    }

    // Tier 3.9: Tree-Sitter Unique AST Function/Method Symbol-Replacement Fallback + 0-ms AST Syntax Gate!
    // Rescues full-method SEARCH/REPLACE blocks in 2,500-line files when middle SEARCH lines had minor drift,
    // while enforcing uniqueness, whole-function completeness, docstring preservation, and valid AST syntax.
    if let Some(patched) = try_apply_ast_symbol_replacement(
        source,
        &src_lines,
        &search_lines,
        &replace_lines,
        file_path,
        trailing_newline,
    ) {
        return Ok(patched);
    }

    // Tier 4: Small-file complete-module replacement fallback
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

    // Emit closest verbatim lines on disk so Turn 1 never guesses blind!
    if let Some((best_start, best_end, snippet)) =
        find_closest_anchor_window(&src_lines, &search_lines)
    {
        bail!(
            "failed to match SEARCH block in '{file_path}'. Closest verbatim lines on disk (L{}-L{}):\n{}",
            best_start + 1,
            best_end,
            snippet
        );
    }

    bail!("failed to match SEARCH block in '{file_path}'")
}

fn is_pure_comment_or_blank(line: &str, file_path: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return true;
    }
    if file_path.ends_with(".py") || file_path.ends_with(".pyi") || file_path.ends_with(".sh") {
        t.starts_with('#')
    } else {
        t.starts_with("//")
    }
}

fn try_apply_blank_comment_insensitive(
    src_lines: &[&str],
    search_lines: &[&str],
    replace_lines: &[&str],
    file_path: &str,
    trailing_newline: bool,
) -> Option<String> {
    let proj_search: Vec<&str> = search_lines
        .iter()
        .filter(|l| !is_pure_comment_or_blank(l, file_path))
        .map(|l| l.trim())
        .collect();
    if proj_search.len() < 2 {
        return None;
    }
    let proj_src: Vec<(usize, &str)> = src_lines
        .iter()
        .enumerate()
        .filter(|(_, l)| !is_pure_comment_or_blank(l, file_path))
        .map(|(idx, l)| (idx, l.trim()))
        .collect();
    if proj_search.len() > proj_src.len() {
        return None;
    }

    let mut matches = Vec::new();
    for p_start in 0..=(proj_src.len() - proj_search.len()) {
        let ok = proj_src[p_start..p_start + proj_search.len()]
            .iter()
            .zip(proj_search.iter())
            .all(|((_, a), b)| a == b);
        if ok {
            let orig_start = proj_src[p_start].0;
            let orig_end = proj_src[p_start + proj_search.len() - 1].0;
            matches.push((orig_start, orig_end));
        }
    }
    // Require strict uniqueness so we never mutate an unintended duplicate block!
    if matches.len() != 1 {
        return None;
    }
    let (orig_start, orig_end) = matches[0];
    let remove_len = orig_end + 1 - orig_start;
    let window = &src_lines[orig_start..orig_start + remove_len];
    let adjusted = reindent_replace_lines(window, search_lines, replace_lines);
    let candidate = splice_lines(
        src_lines,
        orig_start,
        remove_len,
        &adjusted,
        trailing_newline,
    );
    if crate::syntax::validate_file_syntax(file_path, &candidate).is_empty() {
        Some(candidate)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct PyDocSpan {
    header_end_idx: usize,
    doc_open_idx: usize,
    doc_close_idx: usize,
}

fn find_python_multiline_docstrings(lines: &[&str]) -> Vec<PyDocSpan> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let tr = lines[i].trim();
        let is_def_or_class =
            tr.starts_with("def ") || tr.starts_with("async def ") || tr.starts_with("class ");
        if !is_def_or_class {
            i += 1;
            continue;
        }
        // Advance to end of `def ...):` or `class ...:` signature header (up to 10 lines)
        let mut hdr_end = None;
        for (j, hline) in lines
            .iter()
            .enumerate()
            .take((i + 10).min(lines.len()))
            .skip(i)
        {
            let code_part = hline.split('#').next().unwrap_or("").trim_end();
            if code_part.ends_with(':') {
                hdr_end = Some(j);
                break;
            }
        }
        let Some(he) = hdr_end else {
            i += 1;
            continue;
        };
        // Check first non-blank, non-comment line immediately below header
        let mut k = he + 1;
        while k < lines.len() && is_pure_comment_or_blank(lines[k], "x.py") {
            k += 1;
        }
        if k >= lines.len() {
            break;
        }
        let first_body = lines[k].trim();
        let quote_opt = if first_body.starts_with("\"\"\"")
            || first_body.starts_with("r\"\"\"")
            || first_body.starts_with("u\"\"\"")
        {
            Some("\"\"\"")
        } else if first_body.starts_with("'''")
            || first_body.starts_with("r'''")
            || first_body.starts_with("u'''")
        {
            Some("'''")
        } else {
            None
        };
        let Some(quote) = quote_opt else {
            i = he + 1;
            continue;
        };
        let after_open = first_body
            .find(quote)
            .map(|pos| &first_body[pos + 3..])
            .unwrap_or("");
        if after_open.contains(quote) {
            // Single-line docstring — not folded by AST slicer
            i = k + 1;
            continue;
        }
        // Find closing triple quote
        let mut close_idx = None;
        for (m, mline) in lines.iter().enumerate().skip(k + 1) {
            if mline.contains(quote) {
                close_idx = Some(m);
                break;
            }
        }
        if let Some(ci) = close_idx {
            spans.push(PyDocSpan {
                header_end_idx: he,
                doc_open_idx: k,
                doc_close_idx: ci,
            });
            i = ci + 1;
        } else {
            i = k + 1;
        }
    }
    spans
}

fn try_apply_python_docstring_bridge(
    src_lines: &[&str],
    search_lines: &[&str],
    replace_lines: &[&str],
    file_path: &str,
    trailing_newline: bool,
) -> Option<String> {
    let src_docs = find_python_multiline_docstrings(src_lines);
    if src_docs.is_empty() {
        return None;
    }
    let search_docs = find_python_multiline_docstrings(search_lines);
    let in_doc = |idx: usize, docs: &[PyDocSpan]| -> bool {
        docs.iter()
            .any(|d| idx >= d.doc_open_idx && idx <= d.doc_close_idx)
    };

    let proj_search: Vec<&str> = search_lines
        .iter()
        .enumerate()
        .filter(|(idx, l)| !in_doc(*idx, &search_docs) && !is_pure_comment_or_blank(l, file_path))
        .map(|(_, l)| l.trim())
        .collect();
    if proj_search.len() < 2 {
        return None;
    }

    let proj_src: Vec<(usize, &str)> = src_lines
        .iter()
        .enumerate()
        .filter(|(idx, l)| !in_doc(*idx, &src_docs) && !is_pure_comment_or_blank(l, file_path))
        .map(|(idx, l)| (idx, l.trim()))
        .collect();
    if proj_search.len() > proj_src.len() {
        return None;
    }

    let mut matches = Vec::new();
    for p_start in 0..=(proj_src.len() - proj_search.len()) {
        let ok = proj_src[p_start..p_start + proj_search.len()]
            .iter()
            .zip(proj_search.iter())
            .all(|((_, a), b)| a == b);
        if ok {
            let orig_start = proj_src[p_start].0;
            let orig_end = proj_src[p_start + proj_search.len() - 1].0;
            matches.push((orig_start, orig_end));
        }
    }
    if matches.len() != 1 {
        return None;
    }
    let (orig_start, orig_end) = matches[0];

    // Check if the matched span crossed at least one disk docstring so we restore it verbatim!
    let bridged_doc = src_docs
        .iter()
        .find(|d| orig_start <= d.header_end_idx && d.doc_close_idx < orig_end)?;
    let disk_doc_len = bridged_doc.doc_close_idx + 1 - bridged_doc.doc_open_idx;

    let remove_len = orig_end + 1 - orig_start;
    let window = &src_lines[orig_start..orig_start + remove_len];
    let mut adjusted = reindent_replace_lines(window, search_lines, replace_lines);

    // Inspect `adjusted` replace lines: if the model omitted or abridged the docstring, splice
    // the original full disk docstring back right below the `def`/`class` signature header!
    let adj_refs: Vec<&str> = adjusted.iter().map(String::as_str).collect();
    let repl_docs = find_python_multiline_docstrings(&adj_refs);
    if let Some(rd) = repl_docs.first() {
        let repl_doc_len = rd.doc_close_idx + 1 - rd.doc_open_idx;
        if repl_doc_len < disk_doc_len {
            let preserved: Vec<String> = src_lines
                [bridged_doc.doc_open_idx..=bridged_doc.doc_close_idx]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            adjusted.splice(rd.doc_open_idx..=rd.doc_close_idx, preserved);
        }
    } else {
        // Model omitted docstring altogether after `def ...:` -> re-insert original disk docstring!
        let mut hdr_end_in_repl = None;
        for (j, rline) in adj_refs.iter().enumerate().take(12) {
            let tr = rline.trim();
            if (tr.starts_with("def ")
                || tr.starts_with("async def ")
                || tr.starts_with("class ")
                || hdr_end_in_repl.is_some())
                && rline
                    .split('#')
                    .next()
                    .unwrap_or("")
                    .trim_end()
                    .ends_with(':')
            {
                hdr_end_in_repl = Some(j);
                break;
            }
            if tr.starts_with("def ") || tr.starts_with("async def ") || tr.starts_with("class ") {
                hdr_end_in_repl = Some(j);
            }
        }
        if let Some(he) = hdr_end_in_repl
            && adj_refs
                .get(he)
                .is_some_and(|l| l.split('#').next().unwrap_or("").trim_end().ends_with(':'))
        {
            let preserved: Vec<String> = src_lines
                [bridged_doc.doc_open_idx..=bridged_doc.doc_close_idx]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            adjusted.splice((he + 1)..(he + 1), preserved);
        }
    }

    let candidate = splice_lines(
        src_lines,
        orig_start,
        remove_len,
        &adjusted,
        trailing_newline,
    );
    if crate::syntax::validate_file_syntax(file_path, &candidate).is_empty() {
        Some(candidate)
    } else {
        None
    }
}

fn normalized_line_similarity(a: &str, b: &str) -> f64 {
    let at = a.trim();
    let bt = b.trim();
    if at == bt {
        return 1.0;
    }
    if at.is_empty() || bt.is_empty() {
        return 0.0;
    }
    let ac: Vec<char> = at.chars().collect();
    let bc: Vec<char> = bt.chars().collect();
    let max_len = ac.len().max(bc.len());
    if max_len > 220 {
        return 0.0;
    }
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[bc.len()] as f64 / max_len as f64)
}

fn try_apply_fuzzy_anchored_match(
    src_lines: &[&str],
    search_lines: &[&str],
    replace_lines: &[&str],
    file_path: &str,
    trailing_newline: bool,
) -> Option<String> {
    let s_nonempty: Vec<&str> = search_lines
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if s_nonempty.len() < 3 || search_lines.len() > src_lines.len() {
        return None;
    }
    let first_s = s_nonempty[0];
    let last_s = *s_nonempty.last()?;
    let w_len = search_lines.len();

    let mut best_score = 0.0f64;
    let mut second_best = 0.0f64;
    let mut best_start = None;

    for start in 0..=(src_lines.len() - w_len) {
        let win = &src_lines[start..start + w_len];
        let first_win = win.iter().map(|l| l.trim()).find(|l| !l.is_empty())?;
        if normalized_line_similarity(first_win, first_s) < 0.88 {
            continue;
        }
        let Some(last_win) = win.iter().rev().map(|l| l.trim()).find(|l| !l.is_empty()) else {
            continue;
        };
        if normalized_line_similarity(last_win, last_s) < 0.88 {
            continue;
        }
        let mut sum = 0.0;
        for (a, b) in win.iter().zip(search_lines.iter()) {
            if a.trim().is_empty() && b.trim().is_empty() {
                sum += 1.0;
            } else {
                sum += normalized_line_similarity(a, b);
            }
        }
        let mean = sum / (w_len as f64);
        if mean > best_score {
            second_best = best_score;
            best_score = mean;
            best_start = Some(start);
        } else if mean > second_best {
            second_best = mean;
        }
    }

    let start = best_start?;
    if best_score < 0.84 || (best_score - second_best) < 0.08 {
        return None;
    }
    let window = &src_lines[start..start + w_len];
    let adjusted = reindent_replace_lines(window, search_lines, replace_lines);
    let candidate = splice_lines(src_lines, start, w_len, &adjusted, trailing_newline);
    if crate::syntax::validate_file_syntax(file_path, &candidate).is_empty() {
        Some(candidate)
    } else {
        None
    }
}

fn extract_leading_fn_signature(lines: &[&str], file_path: &str) -> Option<(String, usize, bool)> {
    let is_py = file_path.ends_with(".py") || file_path.ends_with(".pyi");
    let is_rs = file_path.ends_with(".rs");
    if !is_py && !is_rs {
        return None;
    }
    let mut saw_decorator_or_attr = false;
    for (idx, raw) in lines.iter().enumerate() {
        if is_pure_comment_or_blank(raw, file_path) || is_elision_marker_line(raw) {
            continue;
        }
        let tr = raw.trim();
        if is_py && tr.starts_with('@') {
            saw_decorator_or_attr = true;
            continue;
        }
        if is_rs && tr.starts_with("#[") {
            saw_decorator_or_attr = true;
            continue;
        }
        if is_py {
            let rest = tr
                .strip_prefix("async def ")
                .or_else(|| tr.strip_prefix("def "))?;
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some((name, idx, saw_decorator_or_attr));
            }
            return None;
        }
        if is_rs {
            let tokens: Vec<&str> = tr.split_whitespace().collect();
            let fn_pos = tokens.iter().position(|&t| t == "fn")?;
            if fn_pos > 4 {
                return None;
            }
            let after = tokens.get(fn_pos + 1)?;
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some((name, idx, saw_decorator_or_attr));
            }
            return None;
        }
        return None;
    }
    None
}

fn last_non_comment_code_line<'a>(ls: &[&'a str], file_path: &str) -> Option<&'a str> {
    ls.iter()
        .rev()
        .copied()
        .find(|l| !is_pure_comment_or_blank(l, file_path) && !is_elision_marker_line(l))
}

fn try_apply_ast_symbol_replacement(
    source: &str,
    src_lines: &[&str],
    search_lines: &[&str],
    replace_lines: &[&str],
    file_path: &str,
    trailing_newline: bool,
) -> Option<String> {
    let is_py = file_path.ends_with(".py") || file_path.ends_with(".pyi");
    let (search_fn, search_sig_idx, search_has_attr) =
        extract_leading_fn_signature(search_lines, file_path)?;
    let (replace_fn, _, _) = extract_leading_fn_signature(replace_lines, file_path)?;
    if search_fn != replace_fn {
        return None;
    }

    let mut spans = crate::syntax::find_ast_function_spans(file_path, source, &search_fn);
    if spans.is_empty() {
        return None;
    }

    let search_sig_line = search_lines[search_sig_idx];
    if spans.len() > 1 {
        let search_indent = search_sig_line.len() - search_sig_line.trim_start().len();
        let filtered: Vec<_> = spans
            .iter()
            .filter(|sp| {
                let disk_sig = src_lines
                    .get(sp.signature_start_line)
                    .copied()
                    .unwrap_or("");
                let disk_indent = disk_sig.len() - disk_sig.trim_start().len();
                disk_indent == search_indent
                    && normalized_line_similarity(disk_sig, search_sig_line) >= 0.86
            })
            .cloned()
            .collect();
        if filtered.len() == 1 {
            spans = filtered;
        } else {
            return None;
        }
    }

    let span = &spans[0];
    let disk_sig = src_lines.get(span.signature_start_line).copied()?;
    if normalized_line_similarity(disk_sig, search_sig_line) < 0.80 {
        return None;
    }

    let orig_start = if search_has_attr {
        span.start_line
    } else {
        span.signature_start_line
    };
    let orig_end = span.end_line;
    if orig_end < orig_start || orig_end >= src_lines.len() {
        return None;
    }
    let disk_window = &src_lines[orig_start..=orig_end];
    if disk_window.len() < 3 {
        return None;
    }

    // Completeness Gate: ensure `SEARCH` & `REPLACE` target the ENTIRE function body rather than
    // a 2-line top-of-function prefix (preventing accidental truncation of the bottom of a method!).
    let disk_last = last_non_comment_code_line(disk_window, file_path)?;
    let search_last = last_non_comment_code_line(search_lines, file_path)?;
    let tail_matches = normalized_line_similarity(disk_last, search_last) >= 0.82;

    let complete_body = if is_py {
        let count_exec = |ls: &[&str]| -> usize {
            let docs = find_python_multiline_docstrings(ls);
            ls.iter()
                .enumerate()
                .filter(|(idx, l)| {
                    let in_doc = docs
                        .iter()
                        .any(|d| *idx >= d.doc_open_idx && *idx <= d.doc_close_idx);
                    !in_doc && !is_pure_comment_or_blank(l, file_path) && !is_elision_marker_line(l)
                })
                .count()
        };
        let disk_exec = count_exec(disk_window);
        let search_exec = count_exec(search_lines);
        let repl_exec = count_exec(replace_lines);
        tail_matches
            || (disk_exec >= 3
                && search_exec.saturating_mul(5) >= disk_exec.saturating_mul(3)
                && repl_exec >= 2)
    } else {
        let braces_balanced = |ls: &[&str]| -> bool {
            let mut open = 0usize;
            let mut close = 0usize;
            for l in ls {
                if is_pure_comment_or_blank(l, file_path) {
                    continue;
                }
                for ch in l.chars() {
                    if ch == '{' {
                        open += 1;
                    } else if ch == '}' {
                        close += 1;
                    }
                }
            }
            open > 0 && open == close
        };
        (tail_matches && braces_balanced(replace_lines))
            || (braces_balanced(search_lines) && braces_balanced(replace_lines))
    };

    if !complete_body {
        return None;
    }

    let mut adjusted = reindent_replace_lines(disk_window, search_lines, replace_lines);

    // Preserve multi-line Python docstrings on disk if omitted or abridged in `REPLACE`!
    if is_py {
        let disk_docs = find_python_multiline_docstrings(disk_window);
        if let Some(dd) = disk_docs.first()
            && dd.header_end_idx <= 10
        {
            let disk_doc_len = dd.doc_close_idx + 1 - dd.doc_open_idx;
            let preserved: Vec<String> = disk_window[dd.doc_open_idx..=dd.doc_close_idx]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let adj_refs: Vec<&str> = adjusted.iter().map(String::as_str).collect();
            let repl_docs = find_python_multiline_docstrings(&adj_refs);
            if let Some(rd) = repl_docs.first() {
                let repl_doc_len = rd.doc_close_idx + 1 - rd.doc_open_idx;
                if repl_doc_len < disk_doc_len {
                    adjusted.splice(rd.doc_open_idx..=rd.doc_close_idx, preserved);
                }
            } else {
                let mut hdr_end_in_repl = None;
                for (j, rline) in adj_refs.iter().enumerate().take(12) {
                    let tr = rline.trim();
                    if (tr.starts_with("def ")
                        || tr.starts_with("async def ")
                        || hdr_end_in_repl.is_some())
                        && rline
                            .split('#')
                            .next()
                            .unwrap_or("")
                            .trim_end()
                            .ends_with(':')
                    {
                        hdr_end_in_repl = Some(j);
                        break;
                    }
                    if tr.starts_with("def ") || tr.starts_with("async def ") {
                        hdr_end_in_repl = Some(j);
                    }
                }
                if let Some(he) = hdr_end_in_repl {
                    adjusted.splice((he + 1)..(he + 1), preserved);
                }
            }
        }
    }

    let remove_len = orig_end + 1 - orig_start;
    let candidate = splice_lines(
        src_lines,
        orig_start,
        remove_len,
        &adjusted,
        trailing_newline,
    );
    if candidate != source && crate::syntax::validate_file_syntax(file_path, &candidate).is_empty()
    {
        Some(candidate)
    } else {
        None
    }
}

fn find_closest_anchor_window(
    src_lines: &[&str],
    search_lines: &[&str],
) -> Option<(usize, usize, String)> {
    if src_lines.is_empty() || search_lines.is_empty() {
        return None;
    }
    let search_tokens: std::collections::HashSet<&str> = search_lines
        .iter()
        .flat_map(|l| l.split(|c: char| !c.is_ascii_alphanumeric() && c != '_'))
        .filter(|t| t.len() >= 3)
        .collect();
    if search_tokens.is_empty() {
        return None;
    }
    let win_len = search_lines.len().clamp(4, 10).min(src_lines.len());
    let mut best_hits = 0usize;
    let mut best_start = 0usize;
    for start in 0..=(src_lines.len() - win_len) {
        let mut hits = 0usize;
        for line in &src_lines[start..start + win_len] {
            for tok in line.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if search_tokens.contains(tok) {
                    hits += 1;
                }
            }
        }
        if hits > best_hits {
            best_hits = hits;
            best_start = start;
        }
    }
    if best_hits == 0 {
        return None;
    }
    let end = (best_start + win_len).min(src_lines.len());
    let snippet = src_lines[best_start..end].join("\n");
    Some((best_start, end, snippet))
}

fn is_elision_marker_line(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("// ... [elided")
        || t.starts_with("# ... [elided")
        || t.starts_with("// ... existing")
        || t.starts_with("# ... existing")
        || t == "// ..."
        || t == "# ..."
        || t == "/* ... */"
        || t == "..."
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

fn leading_indent_str<'a>(lines: &[&'a str]) -> &'a str {
    lines
        .iter()
        .find(|l| !l.trim().is_empty())
        .map(|l| {
            let non_ws = l.trim_start_matches([' ', '\t']);
            &l[..l.len() - non_ws.len()]
        })
        .unwrap_or("")
}

fn reindent_replace_lines(
    src_window: &[&str],
    search_lines: &[&str],
    replace_lines: &[&str],
) -> Vec<String> {
    let target_prefix = leading_indent_str(src_window);
    let search_prefix = leading_indent_str(search_lines);
    if target_prefix == search_prefix {
        return replace_lines.iter().map(|s| (*s).to_string()).collect();
    }
    if target_prefix.contains('\t') || search_prefix.contains('\t') {
        return replace_lines
            .iter()
            .map(|line| {
                if line.trim().is_empty() {
                    String::new()
                } else if let Some(rest) = line.strip_prefix(search_prefix) {
                    format!("{target_prefix}{rest}")
                } else {
                    format!("{target_prefix}{}", line.trim_start_matches([' ', '\t']))
                }
            })
            .collect();
    }
    let delta = target_prefix.len() as isize - search_prefix.len() as isize;
    replace_lines
        .iter()
        .map(|line| shift_indent(line, delta))
        .collect()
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
    let mut applied_count = 0usize;
    let mut first_err: Option<anyhow::Error> = None;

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
        match apply_operation_to_buffer(current, op) {
            Ok(updated) => {
                buffers.insert(rel.to_string(), updated);
                applied_count += 1;
            }
            Err(e) => {
                if ops.len() == 1 {
                    return Err(e);
                }
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }

    if applied_count == 0
        && let Some(e) = first_err
    {
        return Err(e);
    }
    // If some secondary hunk in a multi-hunk patch missed its anchor, accept the applied subset
    // ONLY when every modified file parses with 0 Tree-sitter syntax errors and produces a non-empty diff!
    if first_err.is_some() {
        let mut any_changed = false;
        let mut all_syntax_clean = true;
        for (rel, new_content) in &buffers {
            let old_content = originals.get(rel).and_then(|o| o.as_deref()).unwrap_or("");
            if old_content != new_content {
                any_changed = true;
                if !crate::syntax::validate_file_syntax(rel, new_content).is_empty() {
                    all_syntax_clean = false;
                    break;
                }
            }
        }
        if (!any_changed || !all_syntax_clean)
            && let Some(e) = first_err
        {
            return Err(e);
        }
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedPatchHunk {
    pub index: usize,
    pub file_path: String,
    pub header: String,
    pub raw_text: String,
    pub lines: Vec<DiffLine>,
    pub staged: bool,
}

/// Parses a multi-file unified diff string into addressable `UnifiedPatchHunk` entries for per-hunk TUI staging.
pub fn parse_unified_diff_hunks(unified_diff: &str) -> Vec<UnifiedPatchHunk> {
    let lines: Vec<&str> = unified_diff.lines().collect();
    let mut hunks = Vec::new();
    let mut current_file = String::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = rest.split_whitespace().next().unwrap_or("");
            if path != "/dev/null" {
                current_file = normalize_rel_path(path);
            }
            i += 1;
            continue;
        }
        if line.starts_with("--- ") {
            i += 1;
            continue;
        }
        if line.starts_with("@@") {
            let header = line.to_string();
            let mut raw_lines = vec![line];
            let mut diff_lines = Vec::new();
            i += 1;
            while i < lines.len() {
                let hl = lines[i];
                if hl.starts_with("@@") || hl.starts_with("--- ") || hl.starts_with("+++ ") {
                    break;
                }
                if hl.starts_with("\\ No newline") {
                    i += 1;
                    continue;
                }
                raw_lines.push(hl);
                if let Some(added) = hl.strip_prefix('+') {
                    diff_lines.push(DiffLine::Add(added.to_string()));
                } else if let Some(removed) = hl.strip_prefix('-') {
                    diff_lines.push(DiffLine::Remove(removed.to_string()));
                } else if let Some(ctx) = hl.strip_prefix(' ') {
                    diff_lines.push(DiffLine::Context(ctx.to_string()));
                } else if hl.is_empty() {
                    diff_lines.push(DiffLine::Context(String::new()));
                }
                i += 1;
            }
            if !current_file.is_empty() && !diff_lines.is_empty() {
                let idx = hunks.len();
                hunks.push(UnifiedPatchHunk {
                    index: idx,
                    file_path: current_file.clone(),
                    header,
                    raw_text: raw_lines.join("\n"),
                    lines: diff_lines,
                    staged: true,
                });
            }
            continue;
        }
        i += 1;
    }
    hunks
}

/// Applies only the selected subset of `UnifiedPatchHunk`s onto `repo_root` buffers, returning
/// `(patched_files, rejected_hunks_diff)` so unchecked hunks become negative Dream training diffs!
pub fn stage_selected_unified_hunks(
    repo_root: &Path,
    all_hunks: &[UnifiedPatchHunk],
    selected_indices: &[usize],
) -> Result<(BTreeMap<String, String>, String)> {
    let selected_set: std::collections::HashSet<usize> = selected_indices.iter().copied().collect();
    let mut buffers: BTreeMap<String, String> = BTreeMap::new();
    let mut rejected_diff = String::new();

    for hunk in all_hunks {
        if !selected_set.contains(&hunk.index) {
            rejected_diff.push_str(&format!(
                "--- a/{0}\n+++ b/{0}\n{1}\n",
                hunk.file_path, hunk.raw_text
            ));
            continue;
        }
        let rel = &hunk.file_path;
        if rel.contains("..") || Path::new(rel).is_absolute() {
            bail!("unsafe hunk path: {rel}");
        }
        if !buffers.contains_key(rel) {
            let full = repo_root.join(rel);
            let existing = if full.exists() {
                std::fs::read_to_string(&full)?
            } else {
                String::new()
            };
            buffers.insert(rel.clone(), existing);
        }
        let cur = buffers.get(rel).map(String::as_str).unwrap_or("");
        let updated = apply_udiff_hunk_buffer(cur, rel, &hunk.lines)?;
        buffers.insert(rel.clone(), updated);
    }

    Ok((buffers, rejected_diff))
}
