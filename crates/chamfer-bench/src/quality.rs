use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodeQualityMetrics {
    pub language: String,
    pub total_loc: usize,
    pub function_count: usize,
    pub max_fn_lines: usize,
    pub max_cyclomatic_complexity: usize,
    pub avg_cyclomatic_complexity: f64,
    pub linter_warnings: usize,
    pub anti_pattern_count: usize,
    pub quality_score: f64,
}

/// Evaluates objective static code quality on generated implementation files:
/// 1. Static linter warnings (`cargo clippy` for Rust, `ruff check` for Python)
/// 2. Tree-sitter AST McCabe Cyclomatic Complexity & function length modularity
/// 3. Risky shortcut / anti-pattern frequency (`.unwrap()`, `unsafe`, bare `except:`, `eval(`)
pub fn evaluate_code_quality(
    worktree_root: &Path,
    language: &str,
    impl_files: &[String],
    tests_passed: bool,
    ruff_bin: Option<&Path>,
    shared_cargo_target: Option<&Path>,
) -> CodeQualityMetrics {
    let mut total_loc = 0usize;
    let mut fn_complexities: Vec<usize> = Vec::new();
    let mut max_fn_lines = 0usize;
    let mut anti_pattern_count = 0usize;

    let ts_lang = match language {
        "rust" => Some(Language::from(tree_sitter_rust::LANGUAGE)),
        "python" => Some(Language::from(tree_sitter_python::LANGUAGE)),
        _ => None,
    };

    for rel in impl_files {
        let Ok(src) = std::fs::read_to_string(worktree_root.join(rel)) else {
            continue;
        };
        total_loc += count_non_comment_loc(&src, language);
        anti_pattern_count += count_anti_patterns(&src, language);

        if let Some(ref lang) = ts_lang {
            let mut parser = Parser::new();
            if parser.set_language(lang).is_ok()
                && let Some(tree) = parser.parse(&src, None)
            {
                collect_function_metrics(
                    tree.root_node(),
                    language,
                    &mut fn_complexities,
                    &mut max_fn_lines,
                );
            }
        }
    }

    let function_count = fn_complexities.len();
    let max_cc = fn_complexities.iter().copied().max().unwrap_or(1);
    let avg_cc = if fn_complexities.is_empty() {
        1.0
    } else {
        fn_complexities.iter().sum::<usize>() as f64 / fn_complexities.len() as f64
    };

    let linter_warnings = match language {
        "rust" => count_rust_clippy_warnings(worktree_root, shared_cargo_target),
        "python" => count_python_ruff_warnings(worktree_root, impl_files, ruff_bin),
        _ => 0,
    };

    let quality_score = if !tests_passed {
        0.0
    } else {
        let mut score = 100.0;
        score -= (linter_warnings as f64) * 6.0;
        score -= (anti_pattern_count as f64) * 4.0;
        if max_cc > 12 {
            score -= ((max_cc - 12) as f64) * 2.0;
        }
        if max_fn_lines > 60 {
            score -= ((max_fn_lines - 60) as f64) * 0.5;
        }
        score.clamp(0.0, 100.0)
    };

    CodeQualityMetrics {
        language: language.to_string(),
        total_loc,
        function_count,
        max_fn_lines,
        max_cyclomatic_complexity: max_cc,
        avg_cyclomatic_complexity: avg_cc,
        linter_warnings,
        anti_pattern_count,
        quality_score,
    }
}

fn count_non_comment_loc(src: &str, language: &str) -> usize {
    let comment_prefix = if language == "python" { "#" } else { "//" };
    src.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with(comment_prefix))
        .count()
}

fn count_anti_patterns(src: &str, language: &str) -> usize {
    match language {
        "rust" => {
            src.matches(".unwrap()").count()
                + src.matches("unsafe ").count()
                + src.matches("todo!(").count()
                + src.matches("unimplemented!(").count()
        }
        "python" => {
            src.lines()
                .filter(|l| l.trim() == "except:" || l.trim().starts_with("except: "))
                .count()
                + src.matches("eval(").count()
                + src.matches("exec(").count()
        }
        _ => 0,
    }
}

fn collect_function_metrics(
    node: Node<'_>,
    language: &str,
    complexities: &mut Vec<usize>,
    max_lines: &mut usize,
) {
    let is_fn = matches!(node.kind(), "function_item" | "function_definition");
    if is_fn {
        let lines = (node.end_position().row + 1).saturating_sub(node.start_position().row);
        *max_lines = (*max_lines).max(lines);
        let cc = 1 + count_branch_nodes(node, language);
        complexities.push(cc);
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_function_metrics(child, language, complexities, max_lines);
    }
}

fn count_branch_nodes(node: Node<'_>, language: &str) -> usize {
    let branch = match language {
        "rust" => matches!(
            node.kind(),
            "if_expression"
                | "match_arm"
                | "for_expression"
                | "while_expression"
                | "loop_expression"
                | "try_expression"
        ),
        "python" => matches!(
            node.kind(),
            "if_statement"
                | "elif_clause"
                | "for_statement"
                | "while_statement"
                | "except_clause"
                | "conditional_expression"
                | "boolean_operator"
        ),
        _ => false,
    };

    let mut total = usize::from(branch);
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        total += count_branch_nodes(child, language);
    }
    total
}

fn count_rust_clippy_warnings(worktree_root: &Path, shared_target: Option<&Path>) -> usize {
    let mut cmd = Command::new("cargo");
    cmd.args(["clippy", "--quiet", "--message-format=json"])
        .current_dir(worktree_root);
    if let Some(target_dir) = shared_target {
        cmd.env("CARGO_TARGET_DIR", target_dir);
    }
    let Ok(out) = cmd.output() else {
        return 0;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut warnings = 0usize;
    for line in stdout.lines() {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line)
            && v["reason"].as_str() == Some("compiler-message")
            && v["message"]["level"].as_str() == Some("warning")
        {
            warnings += 1;
        }
    }
    warnings
}

fn count_python_ruff_warnings(
    worktree_root: &Path,
    impl_files: &[String],
    ruff_bin: Option<&Path>,
) -> usize {
    let bin = ruff_bin
        .filter(|p| p.exists())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "ruff".into());
    let mut cmd = Command::new(bin);
    cmd.args(["check", "--output-format=json"]);
    for f in impl_files {
        cmd.arg(f);
    }
    cmd.current_dir(worktree_root);
    let Ok(out) = cmd.output() else {
        return 0;
    };
    serde_json::from_slice::<Vec<serde_json::Value>>(&out.stdout)
        .map(|arr| arr.len())
        .unwrap_or(0)
}
