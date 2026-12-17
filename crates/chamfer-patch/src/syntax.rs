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

/// 0-ms Tree-sitter Interface Signature Guard: extracts normalized public Rust/Python function
/// headers (`pub fn name(params) -> ret`) from a starter stub so migrations & spec runs cannot
/// silently mutate public parameter/return types (e.g. changing `&str` to `Option<&str>`).
pub fn extract_public_interface_signatures(file_path: &str, source: &str) -> Vec<(String, String)> {
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "rs" {
        return Vec::new();
    }
    let mut parser = Parser::new();
    let lang = Language::from(tree_sitter_rust::LANGUAGE);
    if parser.set_language(&lang).is_err() {
        return Vec::new();
    }
    let Some(tree) = parser.parse(source, None) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    collect_rust_pub_fn_sigs(tree.root_node(), source.as_bytes(), "", &mut out);
    out
}

/// Verifies in 0 ms that every starter `pub fn` signature is preserved verbatim (normalized for whitespace
/// and harmless `mut` parameter bindings) before invoking slow `cargo test` builds.
pub fn verify_public_signatures_preserved(
    file_path: &str,
    expected_sigs: &[(String, String)],
    candidate_source: &str,
) -> Vec<String> {
    if expected_sigs.is_empty() {
        return Vec::new();
    }
    let candidate = extract_public_interface_signatures(file_path, candidate_source);
    let mut violations = Vec::new();
    for (qualified_name, expected_sig) in expected_sigs {
        match candidate.iter().find(|(n, _)| n == qualified_name) {
            None => violations.push(format!(
                "{file_path}: missing required public function `{expected_sig}`"
            )),
            Some((_, actual_sig)) => {
                if normalize_rust_sig(actual_sig) != normalize_rust_sig(expected_sig) {
                    violations.push(format!(
                        "{file_path}: altered public signature `{actual_sig}` (MUST keep exact `{expected_sig}`)"
                    ));
                }
            }
        }
    }
    violations.truncate(4);
    violations
}

fn normalize_rust_sig(sig: &str) -> String {
    // Allow adding `mut ` before local parameter names (`mut x: i32` vs `x: i32`), which is ABI/caller-identical in Rust!
    sig.replace("(mut ", "(")
        .replace(", mut ", ", ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn collect_rust_pub_fn_sigs(
    node: Node<'_>,
    src: &[u8],
    scope_prefix: &str,
    out: &mut Vec<(String, String)>,
) {
    match node.kind() {
        "function_item" => {
            let full = node.utf8_text(src).unwrap_or("");
            let header = node
                .child_by_field_name("body")
                .map(|b| std::str::from_utf8(&src[node.start_byte()..b.start_byte()]).unwrap_or(""))
                .unwrap_or(full)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .trim_end_matches('{')
                .trim()
                .to_string();
            if (header.starts_with("pub fn ") || header.starts_with("pub const fn "))
                && let Some(name_node) = node.child_by_field_name("name")
                && let Ok(fn_name) = name_node.utf8_text(src)
            {
                let qname = if scope_prefix.is_empty() {
                    fn_name.to_string()
                } else {
                    format!("{scope_prefix}::{fn_name}")
                };
                out.push((qname, header));
            }
            return;
        }
        "impl_item" => {
            let impl_ty = node
                .child_by_field_name("type")
                .and_then(|t| t.utf8_text(src).ok())
                .unwrap_or("impl")
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("");
            let next_prefix = if scope_prefix.is_empty() {
                impl_ty
            } else {
                format!("{scope_prefix}::{impl_ty}")
            };
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                collect_rust_pub_fn_sigs(child, src, &next_prefix, out);
            }
            return;
        }
        _ => {}
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_rust_pub_fn_sigs(child, src, scope_prefix, out);
    }
}
