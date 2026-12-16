use serde::{Deserialize, Serialize};
use std::path::Path;
use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyntaxDiagnostic {
    pub file_path: String,
    pub line: usize,
    pub column: usize,
    pub message: String,
}

impl SyntaxDiagnostic {
    pub fn to_compact_line(&self) -> String {
        format!(
            "{}:{}:{}: syntax error ({})",
            self.file_path, self.line, self.column, self.message
        )
    }
}

/// 0-ms deterministic syntax checker catching broken ASTs before disk compiler invocation.
pub fn validate_file_syntax(file_path: &str, source: &str) -> Vec<SyntaxDiagnostic> {
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "rs" => validate_treesitter(
            file_path,
            source,
            Language::from(tree_sitter_rust::LANGUAGE),
        ),
        "py" => validate_treesitter(
            file_path,
            source,
            Language::from(tree_sitter_python::LANGUAGE),
        ),
        "json" => match serde_json::from_str::<serde_json::Value>(source) {
            Ok(_) => Vec::new(),
            Err(e) => vec![SyntaxDiagnostic {
                file_path: file_path.to_string(),
                line: e.line(),
                column: e.column(),
                message: e.to_string(),
            }],
        },
        _ => Vec::new(),
    }
}

fn validate_treesitter(
    file_path: &str,
    source: &str,
    language: Language,
) -> Vec<SyntaxDiagnostic> {
    let mut parser = Parser::new();
    if parser.set_language(&language).is_err() {
        return Vec::new();
    }
    let Some(tree) = parser.parse(source, None) else {
        return Vec::new();
    };
    let root = tree.root_node();
    if !root.has_error() {
        return Vec::new();
    }

    let mut diags = Vec::new();
    collect_error_nodes(root, file_path, source, &mut diags);
    diags.truncate(5); // Cap diagnostics strictly to avoid token bloat
    diags
}

fn collect_error_nodes(
    node: Node<'_>,
    file_path: &str,
    source: &str,
    out: &mut Vec<SyntaxDiagnostic>,
) {
    if node.is_error() || node.is_missing() {
        let pos = node.start_position();
        let snippet: String = source
            .lines()
            .nth(pos.row)
            .unwrap_or("")
            .trim()
            .chars()
            .take(60)
            .collect();
        let kind = if node.is_missing() {
            format!("missing {}", node.kind())
        } else {
            format!("unexpected token near `{snippet}`")
        };
        out.push(SyntaxDiagnostic {
            file_path: file_path.to_string(),
            line: pos.row + 1,
            column: pos.column + 1,
            message: kind,
        });
        return;
    }

    if !node.has_error() {
        return;
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_error_nodes(child, file_path, source, out);
    }
}
