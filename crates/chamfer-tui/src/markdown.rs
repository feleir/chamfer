use crate::theme::ChamferTheme;
use ratatui::{
    style::{Modifier, Style},
    text::{Line, Span},
};

/// Lightweight zero-dependency Markdown styler for repository Q&A answers and conversational replies.
/// Fixes the red-bullet bug where `- item` Markdown lists were previously rendered as deleted diff lines.
pub fn render_markdown_lines(text: &str, theme: &ChamferTheme) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut in_code_fence = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim_start();

        if let Some(lang_rest) = trimmed.strip_prefix("```") {
            if !in_code_fence {
                in_code_fence = true;
                let lang = lang_rest.trim();
                let label = if lang.is_empty() {
                    "  ╭─ code ─────────────────────────".to_string()
                } else {
                    format!("  ╭─ {lang} ─────────────────────────")
                };
                out.push(Line::styled(label, Style::default().fg(theme.text_dim)));
            } else {
                in_code_fence = false;
                out.push(Line::styled(
                    "  ╰────────────────────────────────".to_string(),
                    Style::default().fg(theme.text_dim),
                ));
            }
            continue;
        }

        if in_code_fence {
            out.push(Line::from(vec![
                Span::styled("  │ ", Style::default().fg(theme.text_dim)),
                Span::styled(
                    raw_line.to_string(),
                    Style::default()
                        .fg(theme.diff_hunk_fg)
                        .bg(theme.surface_code),
                ),
            ]));
            continue;
        }

        if trimmed.starts_with("───") {
            out.push(Line::styled(
                raw_line.to_string(),
                Style::default()
                    .fg(theme.warn_fg)
                    .add_modifier(Modifier::BOLD),
            ));
            continue;
        }

        if let Some(h) = trimmed
            .strip_prefix("### ")
            .or_else(|| trimmed.strip_prefix("## "))
            .or_else(|| trimmed.strip_prefix("# "))
        {
            out.push(Line::from(vec![
                Span::styled(
                    "▍ ",
                    Style::default()
                        .fg(theme.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .fg(theme.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            continue;
        }

        let leading_spaces = raw_line.len() - trimmed.len();
        let indent = " ".repeat(leading_spaces);
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("• "))
        {
            let mut spans = vec![Span::styled(
                format!("{indent}  • "),
                Style::default()
                    .fg(theme.accent_brand)
                    .add_modifier(Modifier::BOLD),
            )];
            spans.extend(parse_inline_markdown(item, theme));
            out.push(Line::from(spans));
            continue;
        }

        out.push(Line::from(parse_inline_markdown(raw_line, theme)));
    }

    out
}

fn parse_inline_markdown(line: &str, theme: &ChamferTheme) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = line;

    while !rest.is_empty() {
        let next_tick = rest.find('`');
        let next_bold = rest.find("**");

        let use_tick = match (next_tick, next_bold) {
            (Some(_), None) => true,
            (Some(t), Some(b)) => t <= b,
            (None, _) => false,
        };

        if use_tick {
            let t = next_tick.unwrap();
            if t > 0 {
                spans.push(Span::styled(
                    rest[..t].to_string(),
                    Style::default().fg(theme.text_primary),
                ));
            }
            let after = &rest[t + 1..];
            if let Some(end) = after.find('`') {
                spans.push(Span::styled(
                    format!(" {} ", &after[..end]),
                    Style::default()
                        .fg(theme.diff_hunk_fg)
                        .bg(theme.surface_code),
                ));
                rest = &after[end + 1..];
            } else {
                spans.push(Span::styled(
                    rest[t..].to_string(),
                    Style::default().fg(theme.text_primary),
                ));
                break;
            }
        } else if let Some(b) = next_bold {
            if b > 0 {
                spans.push(Span::styled(
                    rest[..b].to_string(),
                    Style::default().fg(theme.text_primary),
                ));
            }
            let after = &rest[b + 2..];
            if let Some(end) = after.find("**") {
                spans.push(Span::styled(
                    after[..end].to_string(),
                    Style::default()
                        .fg(theme.text_primary)
                        .add_modifier(Modifier::BOLD),
                ));
                rest = &after[end + 2..];
            } else {
                spans.push(Span::styled(
                    rest[b..].to_string(),
                    Style::default().fg(theme.text_primary),
                ));
                break;
            }
        } else {
            spans.push(Span::styled(
                rest.to_string(),
                Style::default().fg(theme.text_primary),
            ));
            break;
        }
    }

    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

/// Delta-inspired unified diff renderer with collapsed file pills, dual old/new gutter line numbers,
/// subtle dark-emerald / dark-crimson line tinting, and optional per-hunk `[✓]/[✗]` staging badges.
pub fn render_diff_lines(diff: &str, theme: &ChamferTheme) -> Vec<Line<'static>> {
    render_diff_lines_with_staging(diff, &[], None, theme)
}

pub fn count_diff_hunks(diff: &str) -> usize {
    diff.lines().filter(|l| l.starts_with("@@")).count()
}

pub fn render_diff_lines_with_staging(
    diff: &str,
    hunk_staged: &[bool],
    focused_hunk: Option<usize>,
    theme: &ChamferTheme,
) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let mut old_ln: Option<u32> = None;
    let mut new_ln: Option<u32> = None;
    let mut current_hunk_idx: usize = 0;
    let total_hunks = hunk_staged.len();

    for l in diff.lines() {
        if l.starts_with("diff --git ") || l.starts_with("index ") {
            continue;
        }
        if l.starts_with("--- ") {
            continue;
        }
        if let Some(path_rest) = l.strip_prefix("+++ ") {
            let clean_path = path_rest.strip_prefix("b/").unwrap_or(path_rest);
            old_ln = None;
            new_ln = None;
            out.push(Line::from(vec![
                Span::styled("── ", Style::default().fg(theme.text_dim)),
                Span::styled(
                    format!("📄 {clean_path}"),
                    Style::default()
                        .fg(theme.accent_brand)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    " ──────────────────────────",
                    Style::default().fg(theme.text_dim),
                ),
            ]));
            continue;
        }
        if l.starts_with("@@") {
            let (o_start, n_start) = parse_hunk_header_numbers(l);
            old_ln = o_start;
            new_ln = n_start;
            let h_idx = current_hunk_idx;
            current_hunk_idx += 1;
            if total_hunks > 0 && h_idx < total_hunks {
                let staged = hunk_staged[h_idx];
                let is_foc = focused_hunk == Some(h_idx);
                let cursor = if is_foc { "▶ " } else { "  " };
                let badge = if staged {
                    format!("[✓ Stage {}/{total_hunks}] ", h_idx + 1)
                } else {
                    format!("[✗ Skip  {}/{total_hunks}] ", h_idx + 1)
                };
                let badge_color = if staged { theme.pass_fg } else { theme.warn_fg };
                let mut spans = vec![
                    Span::styled(
                        cursor,
                        Style::default()
                            .fg(theme.target_border)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        badge,
                        Style::default()
                            .fg(badge_color)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(l.to_string(), Style::default().fg(theme.diff_hunk_fg)),
                ];
                if is_foc {
                    spans.push(Span::styled(
                        "  ([Space] toggle · [n/p] hunk · [a] apply)",
                        Style::default().fg(theme.text_dim),
                    ));
                }
                out.push(Line::from(spans));
            } else {
                out.push(Line::styled(
                    format!("  {l}"),
                    Style::default().fg(theme.diff_hunk_fg),
                ));
            }
            continue;
        }
        if l.starts_with("// Main Agent Coordinated") || l.starts_with("//   • ") {
            out.push(Line::styled(
                l.to_string(),
                Style::default()
                    .fg(theme.tok_dream)
                    .add_modifier(Modifier::BOLD),
            ));
            continue;
        }
        if l.starts_with("<<<<<<<") || l.starts_with("=======") || l.starts_with(">>>>>>>") {
            out.push(Line::styled(
                l.to_string(),
                Style::default()
                    .fg(theme.warn_fg)
                    .add_modifier(Modifier::BOLD),
            ));
            continue;
        }

        if let Some(added) = l.strip_prefix('+') {
            let n_str = match new_ln {
                Some(n) => {
                    new_ln = Some(n + 1);
                    format!("{n:>4}")
                }
                None => "   +".into(),
            };
            out.push(Line::from(vec![
                Span::styled(
                    format!("     {n_str} │ "),
                    Style::default().fg(theme.diff_add_fg),
                ),
                Span::styled(
                    format!("+{added}"),
                    Style::default().fg(theme.diff_add_fg).bg(theme.diff_add_bg),
                ),
            ]));
        } else if let Some(removed) = l.strip_prefix('-') {
            let o_str = match old_ln {
                Some(o) => {
                    old_ln = Some(o + 1);
                    format!("{o:>4}")
                }
                None => "   -".into(),
            };
            out.push(Line::from(vec![
                Span::styled(
                    format!("{o_str}      │ "),
                    Style::default().fg(theme.diff_del_fg),
                ),
                Span::styled(
                    format!("-{removed}"),
                    Style::default().fg(theme.diff_del_fg).bg(theme.diff_del_bg),
                ),
            ]));
        } else {
            let o_str = match old_ln {
                Some(o) => {
                    old_ln = Some(o + 1);
                    format!("{o:>4}")
                }
                None => "    ".into(),
            };
            let n_str = match new_ln {
                Some(n) => {
                    new_ln = Some(n + 1);
                    format!("{n:>4}")
                }
                None => "    ".into(),
            };
            let gutter = if o_str.trim().is_empty() && n_str.trim().is_empty() {
                String::new()
            } else {
                format!("{o_str} {n_str} │ ")
            };
            out.push(Line::from(vec![
                Span::styled(gutter, Style::default().fg(theme.text_dim)),
                Span::styled(l.to_string(), Style::default().fg(theme.text_secondary)),
            ]));
        }
    }

    out
}

fn parse_hunk_header_numbers(header: &str) -> (Option<u32>, Option<u32>) {
    // Format: `@@ -old_start[,old_cnt] +new_start[,new_cnt] @@`
    let mut old_start = None;
    let mut new_start = None;
    for tok in header.split_whitespace() {
        if let Some(rest) = tok.strip_prefix('-') {
            let num = rest.split(',').next().unwrap_or("");
            if let Ok(v) = num.parse::<u32>() {
                old_start = Some(v);
            }
        } else if let Some(rest) = tok.strip_prefix('+') {
            let num = rest.split(',').next().unwrap_or("");
            if let Ok(v) = num.parse::<u32>() {
                new_start = Some(v);
            }
        }
    }
    (old_start, new_start)
}
