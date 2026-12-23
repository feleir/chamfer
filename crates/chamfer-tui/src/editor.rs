#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutocompleteKind {
    SlashCommand,
    FilePin {
        token_start: usize,
        token_end: usize,
    },
}

#[derive(Debug, Clone, Default)]
pub struct AutocompleteState {
    pub kind: Option<AutocompleteKind>,
    /// `(completion_text, description, takes_argument)`
    pub candidates: Vec<(String, String, bool)>,
    pub selected_idx: usize,
}

impl AutocompleteState {
    pub fn is_open(&self) -> bool {
        self.kind.is_some() && !self.candidates.is_empty()
    }

    pub fn close(&mut self) {
        self.kind = None;
        self.candidates.clear();
        self.selected_idx = 0;
    }

    pub fn move_up(&mut self) {
        if !self.candidates.is_empty() {
            self.selected_idx = if self.selected_idx == 0 {
                self.candidates.len() - 1
            } else {
                self.selected_idx - 1
            };
        }
    }

    pub fn move_down(&mut self) {
        if !self.candidates.is_empty() {
            self.selected_idx = (self.selected_idx + 1) % self.candidates.len();
        }
    }
}

pub const SLASH_COMMANDS: &[(&str, &str, bool)] = &[
    (
        "/model",
        "Open live Model Picker (Ollama, vLLM-MLX, Cloud) or switch model",
        false,
    ),
    (
        "/vllm",
        "Manage Apple Silicon vLLM-MLX server (start, stop, status, <hf-id>)",
        true,
    ),
    (
        "/new",
        "Open an independent Git-worktree task window (Ctrl+N)",
        false,
    ),
    (
        "/swarm",
        "Force multi-agent parallel planning & 3-Tier AST worktree merge",
        true,
    ),
    (
        "/plan",
        "Preview modular file & subagent wave architecture before building",
        true,
    ),
    (
        "/direct",
        "Run task directly on main without subagent decomposition",
        true,
    ),
    (
        "/race",
        "Race multiple models side-by-side in parallel tiled windows",
        true,
    ),
    (
        "/apply",
        "Apply focused window's verified diff onto working folder ([a])",
        false,
    ),
    (
        "/undo",
        "Revert last applied patch from working folder ([u])",
        false,
    ),
    (
        "/autoapply",
        "Toggle automatic apply of verified patches (on / off)",
        false,
    ),
    (
        "/copy",
        "Copy focused window diff, answer, or wire I/O to clipboard ([y])",
        false,
    ),
    (
        "/cancel",
        "Abort in-flight generation on focused window (Ctrl+C)",
        false,
    ),
    (
        "/clear",
        "Clear multi-turn conversation memory for the focused window",
        false,
    ),
    (
        "/mouse",
        "Toggle mouse capture vs native terminal text selection (Alt+M)",
        false,
    ),
    (
        "/dream",
        "Run background Dream consolidation & refresh Repo Intelligence Scorecard ([d])",
        false,
    ),
    (
        "/boost",
        "Toggle Best-of-N parallel candidate sampling on continuous-batching local AI",
        false,
    ),
    (
        "/review",
        "Run $0 air-gapped local AI + AST pre-commit bug/invariant review on working diff",
        false,
    ),
    (
        "/doctor",
        "Run 6-point hardware, Metal/VRAM, sandbox, embedder, and Dream health probe",
        false,
    ),
    (
        "/help",
        "Open Keyboard & Slash-Command Cheatsheet ([?] or F1)",
        false,
    ),
    ("/quit", "Exit Chamfer cleanly (Ctrl+D)", false),
];

/// Snaps any byte index onto a valid UTF-8 character boundary within `0..=text.len()`.
pub fn clamp_char_boundary(text: &str, idx: usize) -> usize {
    let mut pos = idx.min(text.len());
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

pub fn prev_char_boundary(text: &str, cursor: usize) -> usize {
    let c = clamp_char_boundary(text, cursor);
    if c == 0 {
        return 0;
    }
    text[..c]
        .char_indices()
        .next_back()
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn next_char_boundary(text: &str, cursor: usize) -> usize {
    let c = clamp_char_boundary(text, cursor);
    if c >= text.len() {
        return text.len();
    }
    let ch = text[c..].chars().next().unwrap();
    c + ch.len_utf8()
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '/' | '.' | '@' | ':')
}

pub fn prev_word_boundary(text: &str, cursor: usize) -> usize {
    let c = clamp_char_boundary(text, cursor);
    if c == 0 {
        return 0;
    }
    let mut chars: Vec<(usize, char)> = text[..c].char_indices().collect();
    while let Some((_, ch)) = chars.last() {
        if ch.is_whitespace() {
            chars.pop();
        } else {
            break;
        }
    }
    while let Some((_, ch)) = chars.last() {
        if is_word_char(*ch) {
            chars.pop();
        } else {
            break;
        }
    }
    chars.last().map(|(i, ch)| *i + ch.len_utf8()).unwrap_or(0)
}

pub fn next_word_boundary(text: &str, cursor: usize) -> usize {
    let c = clamp_char_boundary(text, cursor);
    if c >= text.len() {
        return text.len();
    }
    let mut iter = text[c..].char_indices().peekable();
    while let Some((_, ch)) = iter.peek() {
        if ch.is_whitespace() {
            iter.next();
        } else {
            break;
        }
    }
    while let Some((_, ch)) = iter.peek() {
        if is_word_char(*ch) {
            iter.next();
        } else {
            break;
        }
    }
    iter.peek().map(|(off, _)| c + *off).unwrap_or(text.len())
}

pub fn insert_char_at(text: &mut String, cursor: &mut usize, ch: char) {
    let c = clamp_char_boundary(text, *cursor);
    text.insert(c, ch);
    *cursor = c + ch.len_utf8();
}

pub fn insert_str_at(text: &mut String, cursor: &mut usize, s: &str) {
    let c = clamp_char_boundary(text, *cursor);
    text.insert_str(c, s);
    *cursor = c + s.len();
}

pub fn backspace_at(text: &mut String, cursor: &mut usize) {
    let c = clamp_char_boundary(text, *cursor);
    if c == 0 {
        return;
    }
    let prev = prev_char_boundary(text, c);
    text.drain(prev..c);
    *cursor = prev;
}

pub fn delete_forward_at(text: &mut String, cursor: &mut usize) {
    let c = clamp_char_boundary(text, *cursor);
    if c >= text.len() {
        return;
    }
    let next = next_char_boundary(text, c);
    text.drain(c..next);
    *cursor = c;
}

pub fn delete_prev_word_at(text: &mut String, cursor: &mut usize) {
    let c = clamp_char_boundary(text, *cursor);
    if c == 0 {
        return;
    }
    let start = prev_word_boundary(text, c);
    text.drain(start..c);
    *cursor = start;
}

pub fn delete_to_start_at(text: &mut String, cursor: &mut usize) {
    let c = clamp_char_boundary(text, *cursor);
    if c > 0 {
        text.drain(0..c);
        *cursor = 0;
    }
}

pub fn delete_to_end_at(text: &mut String, cursor: &mut usize) {
    let c = clamp_char_boundary(text, *cursor);
    if c < text.len() {
        text.truncate(c);
    }
}

/// Recomputes live `/` slash-command or `@file` workspace path autocomplete candidates around `cursor`.
pub fn recompute_autocomplete(
    text: &str,
    cursor: usize,
    workspace_files: &[String],
    state: &mut AutocompleteState,
) {
    let c = clamp_char_boundary(text, cursor);
    if text.is_empty() {
        state.close();
        return;
    }

    // 1) Slash command palette when buffer starts with `/` and cursor is still inside the first token
    if text.starts_with('/') && !text[..c].contains(char::is_whitespace) {
        let token_end = text.find(char::is_whitespace).unwrap_or(text.len());
        let query = text[..token_end].to_ascii_lowercase();
        let mut cands = Vec::new();
        for &(cmd, desc, takes_arg) in SLASH_COMMANDS {
            if cmd.starts_with(&query) || cmd[1..].contains(query.trim_start_matches('/')) {
                cands.push((cmd.to_string(), desc.to_string(), takes_arg));
            }
        }
        if cands.is_empty() {
            state.close();
        } else {
            state.kind = Some(AutocompleteKind::SlashCommand);
            state.candidates = cands;
            state.selected_idx = state.selected_idx.min(state.candidates.len() - 1);
        }
        return;
    }

    // 2) `@file` fuzzy workspace file autocomplete on the token immediately preceding `cursor`
    let before = &text[..c];
    let token_start = before
        .rfind(char::is_whitespace)
        .map(|i| i + 1)
        .unwrap_or(0);
    let token_end = text[c..]
        .find(char::is_whitespace)
        .map(|off| c + off)
        .unwrap_or(text.len());
    let token = &text[token_start..token_end];

    if let Some(raw_query) = token.strip_prefix('@')
        && !workspace_files.is_empty()
    {
        let q = raw_query.to_ascii_lowercase();
        let mut scored: Vec<(i32, &String)> = workspace_files
            .iter()
            .filter_map(|path| fuzzy_score_path(path, &q).map(|sc| (sc, path)))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.len().cmp(&b.1.len())));
        let cands: Vec<(String, String, bool)> = scored
            .into_iter()
            .take(8)
            .map(|(_, p)| {
                let parent = std::path::Path::new(p)
                    .parent()
                    .and_then(|d| {
                        let s = d.to_string_lossy();
                        if s.is_empty() {
                            None
                        } else {
                            Some(s.into_owned())
                        }
                    })
                    .unwrap_or_else(|| "repo root".into());
                (format!("@{p}"), format!("pin file ({parent})"), true)
            })
            .collect();
        if cands.is_empty() {
            state.close();
        } else {
            state.kind = Some(AutocompleteKind::FilePin {
                token_start,
                token_end,
            });
            state.candidates = cands;
            state.selected_idx = state.selected_idx.min(state.candidates.len() - 1);
        }
        return;
    }

    state.close();
}

fn fuzzy_score_path(path: &str, query: &str) -> Option<i32> {
    if query.is_empty() {
        // Prioritize top-level source files & manifests when `@` is first typed
        let depth = path.matches('/').count() as i32;
        return Some(100 - depth * 10);
    }
    let lower = path.to_ascii_lowercase();
    let basename = lower.rsplit('/').next().unwrap_or(&lower);
    if lower == query || basename == query {
        return Some(1000);
    }
    if basename.starts_with(query) {
        return Some(850 - (basename.len() as i32));
    }
    if lower.starts_with(query) {
        return Some(750 - (lower.len() as i32));
    }
    if basename.contains(query) {
        return Some(600 - (basename.len() as i32));
    }
    if lower.contains(query) {
        return Some(450 - (lower.len() as i32));
    }
    // Subsequence match across path characters
    let mut q_chars = query.chars().peekable();
    for ch in lower.chars() {
        if q_chars.peek() == Some(&ch) {
            q_chars.next();
        }
    }
    if q_chars.peek().is_none() {
        Some(200 - (lower.len() as i32))
    } else {
        None
    }
}

/// Applies the highlighted autocomplete candidate into `text` and advances `cursor`.
/// Returns `true` if the command should be submitted immediately (zero-arg slash command on `Enter`).
pub fn apply_autocomplete_selection(
    text: &mut String,
    cursor: &mut usize,
    state: &mut AutocompleteState,
    triggered_by_enter: bool,
) -> bool {
    let Some((insert, _, takes_arg)) = state.candidates.get(state.selected_idx).cloned() else {
        state.close();
        return false;
    };
    match state.kind.clone() {
        Some(AutocompleteKind::SlashCommand) => {
            let token_end = text.find(char::is_whitespace).unwrap_or(text.len());
            if triggered_by_enter && !takes_arg {
                text.replace_range(0..token_end, &insert);
                *cursor = text.len();
                state.close();
                return true;
            }
            let replacement = format!("{insert} ");
            text.replace_range(0..token_end, &replacement);
            *cursor = replacement.len();
            state.close();
            false
        }
        Some(AutocompleteKind::FilePin {
            token_start,
            token_end,
        }) => {
            let replacement = format!("{insert} ");
            let safe_start = clamp_char_boundary(text, token_start);
            let safe_end = clamp_char_boundary(text, token_end).max(safe_start);
            text.replace_range(safe_start..safe_end, &replacement);
            *cursor = safe_start + replacement.len();
            state.close();
            false
        }
        None => false,
    }
}
