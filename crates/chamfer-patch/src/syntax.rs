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

fn validate_treesitter(file_path: &str, source: &str, language: Language) -> Vec<SyntaxDiagnostic> {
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
    diags.truncate(5);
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

/// 0-ms Tree-sitter Interface Signature Guard: extracts normalized public Rust (`pub fn`, `pub const fn`,
/// `pub async fn`) and Python (`def name(...)`) contract headers so migrations & swarms cannot
/// silently break public signatures.
pub fn extract_public_interface_signatures(file_path: &str, source: &str) -> Vec<(String, String)> {
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut parser = Parser::new();
    match ext.as_str() {
        "rs" => {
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
        "py" => {
            let lang = Language::from(tree_sitter_python::LANGUAGE);
            if parser.set_language(&lang).is_err() {
                return Vec::new();
            }
            let Some(tree) = parser.parse(source, None) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            collect_python_def_sigs(tree.root_node(), source.as_bytes(), "", &mut out);
            out
        }
        _ => Vec::new(),
    }
}

/// Verifies in 0 ms that every starter public signature is preserved verbatim before invoking slow builds.
pub fn verify_public_signatures_preserved(
    file_path: &str,
    expected_sigs: &[(String, String)],
    candidate_source: &str,
) -> Vec<String> {
    if expected_sigs.is_empty() {
        return Vec::new();
    }
    let is_py = file_path.ends_with(".py");
    let candidate = extract_public_interface_signatures(file_path, candidate_source);
    let mut violations = Vec::new();
    for (qualified_name, expected_sig) in expected_sigs {
        match candidate.iter().find(|(n, _)| n == qualified_name) {
            None => violations.push(format!(
                "{file_path}: missing required public function `{expected_sig}`"
            )),
            Some((_, actual_sig)) => {
                let same = if is_py {
                    normalize_python_sig(actual_sig) == normalize_python_sig(expected_sig)
                } else {
                    normalize_rust_sig(actual_sig) == normalize_rust_sig(expected_sig)
                };
                if !same {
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
    sig.replace("(mut ", "(")
        .replace(", mut ", ", ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn normalize_python_sig(sig: &str) -> String {
    let head = sig.split("->").next().unwrap_or(sig);
    let Some((before_p, after_p)) = head.split_once('(') else {
        return head.trim().to_string();
    };
    let params_raw = after_p.rsplit_once(')').map_or(after_p, |(p, _)| p);
    let param_names: Vec<String> = params_raw
        .split(',')
        .map(|p| {
            p.split(':')
                .next()
                .unwrap_or(p)
                .split('=')
                .next()
                .unwrap_or(p)
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .collect();
    format!("{}({})", before_p.trim(), param_names.join(","))
}

fn collect_python_def_sigs(
    node: Node<'_>,
    src: &[u8],
    scope_prefix: &str,
    out: &mut Vec<(String, String)>,
) {
    match node.kind() {
        "function_definition" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Ok(fn_name) = name_node.utf8_text(src)
                && (!fn_name.starts_with('_') || fn_name == "__init__")
            {
                let header = node
                    .child_by_field_name("body")
                    .map(|b| {
                        std::str::from_utf8(&src[node.start_byte()..b.start_byte()]).unwrap_or("")
                    })
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim_end_matches(':')
                    .trim()
                    .to_string();
                let qname = if scope_prefix.is_empty() {
                    fn_name.to_string()
                } else {
                    format!("{scope_prefix}.{fn_name}")
                };
                out.push((qname, header));
            }
            return;
        }
        "class_definition" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Ok(cls_name) = name_node.utf8_text(src)
                && !cls_name.starts_with('_')
            {
                let next_prefix = if scope_prefix.is_empty() {
                    cls_name.to_string()
                } else {
                    format!("{scope_prefix}.{cls_name}")
                };
                let mut cursor = node.walk();
                for child in node.children(&mut cursor) {
                    collect_python_def_sigs(child, src, &next_prefix, out);
                }
            }
            return;
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_python_def_sigs(child, src, scope_prefix, out);
    }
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
            if (header.starts_with("pub fn ")
                || header.starts_with("pub const fn ")
                || header.starts_with("pub async fn "))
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StaticCodeMetrics {
    pub cyclomatic_complexity: i32,
    pub anti_pattern_count: i32,
    pub unsafe_block_count: i32,
}

pub fn compute_static_code_metrics(file_path: &str, source: &str) -> StaticCodeMetrics {
    let is_rs = file_path.ends_with(".rs");
    let is_py = file_path.ends_with(".py");
    let prod_slice = if is_rs {
        source.split("#[cfg(test)]").next().unwrap_or(source)
    } else {
        source
    };

    let mut cc = 1i32;
    let mut anti = 0i32;
    let mut unsafe_cnt = 0i32;

    for line in prod_slice.lines() {
        let tr = line.trim();
        if tr.is_empty() || (is_rs && tr.starts_with("//")) || (is_py && tr.starts_with('#')) {
            continue;
        }
        for kw in [
            "if ", "else if ", "elif ", "for ", "while ", "match ", "case ", "&&", "||",
        ] {
            if tr.contains(kw) {
                cc += 1;
            }
        }
        if is_rs {
            if tr.contains(".unwrap()") {
                anti += 1;
            }
            if tr.contains("todo!(") || tr.contains("unimplemented!(") {
                anti += 2;
            }
            if tr.starts_with("unsafe ") || tr.contains(" unsafe {") || tr.starts_with("unsafe{") {
                unsafe_cnt += 1;
                anti += 3;
            }
        } else if is_py {
            if tr == "except:" || tr.starts_with("except:") {
                anti += 1;
            }
            if tr.contains("NotImplementedError") {
                anti += 2;
            }
        }
    }

    StaticCodeMetrics {
        cyclomatic_complexity: cc,
        anti_pattern_count: anti,
        unsafe_block_count: unsafe_cnt,
    }
}

pub fn ast_normalized_fingerprint(file_path: &str, source: &str) -> String {
    use sha2::{Digest, Sha256};
    let is_py = file_path.ends_with(".py");
    let mut canonical = String::with_capacity(source.len());
    for line in source.lines() {
        let tr = line.trim();
        if tr.is_empty() || (is_py && tr.starts_with('#')) || (!is_py && tr.starts_with("//")) {
            continue;
        }
        canonical.push_str(tr);
        canonical.push('\n');
    }
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn graft_missing_rust_skeleton_methods(
    file_path: &str,
    starter_source: &str,
    candidate_source: &str,
) -> Option<String> {
    if !file_path.ends_with(".rs") {
        return None;
    }
    let expected = extract_public_interface_signatures(file_path, starter_source);
    if expected.is_empty() {
        return None;
    }
    let actual = extract_public_interface_signatures(file_path, candidate_source);
    let missing: Vec<&(String, String)> = expected
        .iter()
        .filter(|(qname, _)| !actual.iter().any(|(aname, _)| aname == qname))
        .collect();
    if missing.is_empty() {
        return None;
    }

    let mut top_level_stubs = Vec::new();
    let mut impl_stubs: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();

    for (qname, sig) in missing {
        let name_lower = qname.to_ascii_lowercase();
        let is_unit_return = !sig.contains("->") || sig.ends_with("-> ()");
        let is_raii_drop_like = name_lower.ends_with("free")
            || name_lower.ends_with("delete")
            || name_lower.ends_with("destroy")
            || name_lower.ends_with("clear")
            || name_lower.ends_with("close");
        let body = if is_unit_return && is_raii_drop_like {
            "{}"
        } else if sig.ends_with("-> bool") {
            "{ false }"
        } else if sig.ends_with("-> usize") || sig.ends_with("-> i32") || sig.ends_with("-> u32") {
            "{ 0 }"
        } else if sig.contains("-> Option<") {
            "{ None }"
        } else {
            "{ unimplemented!() }"
        };
        let stub = format!("    {sig} {body}");
        if let Some((ty, _)) = qname.split_once("::") {
            impl_stubs.entry(ty.to_string()).or_default().push(stub);
        } else {
            top_level_stubs.push(format!("{sig} {body}"));
        }
    }

    let mut grafted = candidate_source.trim_end().to_string();
    for (ty, stubs) in impl_stubs {
        grafted.push_str(&format!("\n\nimpl {ty} {{\n{}\n}}\n", stubs.join("\n")));
    }
    for stub in top_level_stubs {
        grafted.push_str(&format!("\n{stub}\n"));
    }

    if validate_file_syntax(file_path, &grafted).is_empty()
        && verify_public_signatures_preserved(file_path, &expected, &grafted).is_empty()
    {
        Some(grafted)
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AstFunctionSpan {
    pub name: String,
    pub enclosing_scope: Option<String>,
    /// 0-based inclusive start line (including attached decorators / outer attributes).
    pub start_line: usize,
    /// 0-based inclusive start line of `def`/`fn` signature itself.
    pub signature_start_line: usize,
    /// 0-based inclusive end line of the function body.
    pub end_line: usize,
}

/// Locates AST function/method spans (`function_definition` in Python, `function_item` in Rust)
/// matching `target_fn_name` in 0 ms so full-method `SEARCH/REPLACE` blocks can splice deterministically
/// even when middle lines in a 2,500-line file had minor elision or whitespace/line drift.
pub fn find_ast_function_spans(
    file_path: &str,
    source: &str,
    target_fn_name: &str,
) -> Vec<AstFunctionSpan> {
    if target_fn_name.is_empty() {
        return Vec::new();
    }
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut parser = Parser::new();
    let mut out = Vec::new();
    match ext.as_str() {
        "py" | "pyi" => {
            let lang = Language::from(tree_sitter_python::LANGUAGE);
            if parser.set_language(&lang).is_err() {
                return Vec::new();
            }
            let Some(tree) = parser.parse(source, None) else {
                return Vec::new();
            };
            collect_python_fn_spans(
                tree.root_node(),
                source.as_bytes(),
                &lines,
                None,
                target_fn_name,
                &mut out,
            );
        }
        "rs" => {
            let lang = Language::from(tree_sitter_rust::LANGUAGE);
            if parser.set_language(&lang).is_err() {
                return Vec::new();
            }
            let Some(tree) = parser.parse(source, None) else {
                return Vec::new();
            };
            collect_rust_fn_spans(
                tree.root_node(),
                source.as_bytes(),
                &lines,
                None,
                target_fn_name,
                &mut out,
            );
        }
        _ => {}
    }
    out
}

fn node_inclusive_end_line(node: Node<'_>, lines: &[&str]) -> usize {
    let pos = node.end_position();
    let mut end = if pos.column == 0 && pos.row > node.start_position().row {
        pos.row.saturating_sub(1)
    } else {
        pos.row
    };
    end = end.min(lines.len().saturating_sub(1));
    while end > node.start_position().row && lines[end].trim().is_empty() {
        end -= 1;
    }
    end
}

fn collect_python_fn_spans(
    node: Node<'_>,
    src: &[u8],
    lines: &[&str],
    enclosing_scope: Option<&str>,
    target_fn_name: &str,
    out: &mut Vec<AstFunctionSpan>,
) {
    match node.kind() {
        "decorated_definition" => {
            if let Some(defn) = node.child_by_field_name("definition") {
                if defn.kind() == "function_definition" {
                    if let Some(name_node) = defn.child_by_field_name("name")
                        && let Ok(fn_name) = name_node.utf8_text(src)
                        && fn_name == target_fn_name
                    {
                        out.push(AstFunctionSpan {
                            name: fn_name.to_string(),
                            enclosing_scope: enclosing_scope.map(str::to_string),
                            start_line: node.start_position().row,
                            signature_start_line: defn.start_position().row,
                            end_line: node_inclusive_end_line(defn, lines),
                        });
                    }
                    if let Some(body) = defn.child_by_field_name("body") {
                        let mut cursor = body.walk();
                        for child in body.children(&mut cursor) {
                            collect_python_fn_spans(
                                child,
                                src,
                                lines,
                                enclosing_scope,
                                target_fn_name,
                                out,
                            );
                        }
                    }
                    return;
                } else if defn.kind() == "class_definition" {
                    collect_python_fn_spans(defn, src, lines, enclosing_scope, target_fn_name, out);
                    return;
                }
            }
        }
        "function_definition" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Ok(fn_name) = name_node.utf8_text(src)
                && fn_name == target_fn_name
            {
                out.push(AstFunctionSpan {
                    name: fn_name.to_string(),
                    enclosing_scope: enclosing_scope.map(str::to_string),
                    start_line: node.start_position().row,
                    signature_start_line: node.start_position().row,
                    end_line: node_inclusive_end_line(node, lines),
                });
            }
            if let Some(body) = node.child_by_field_name("body") {
                let mut cursor = body.walk();
                for child in body.children(&mut cursor) {
                    collect_python_fn_spans(
                        child,
                        src,
                        lines,
                        enclosing_scope,
                        target_fn_name,
                        out,
                    );
                }
            }
            return;
        }
        "class_definition" => {
            let cls_name = node
                .child_by_field_name("name")
                .and_then(|n| n.utf8_text(src).ok())
                .unwrap_or("");
            let next_scope = match (enclosing_scope, cls_name.is_empty()) {
                (_, true) => enclosing_scope.map(str::to_string),
                (Some(prev), false) => Some(format!("{prev}.{cls_name}")),
                (None, false) => Some(cls_name.to_string()),
            };
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                collect_python_fn_spans(
                    child,
                    src,
                    lines,
                    next_scope.as_deref(),
                    target_fn_name,
                    out,
                );
            }
            return;
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_python_fn_spans(child, src, lines, enclosing_scope, target_fn_name, out);
    }
}

fn collect_rust_fn_spans(
    node: Node<'_>,
    src: &[u8],
    lines: &[&str],
    enclosing_scope: Option<&str>,
    target_fn_name: &str,
    out: &mut Vec<AstFunctionSpan>,
) {
    match node.kind() {
        "function_item" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Ok(fn_name) = name_node.utf8_text(src)
                && fn_name == target_fn_name
            {
                let mut attr_start = node.start_position().row;
                let mut prev = node.prev_sibling();
                while let Some(p) = prev {
                    if p.kind() == "attribute_item" {
                        attr_start = p.start_position().row;
                        prev = p.prev_sibling();
                    } else {
                        break;
                    }
                }
                out.push(AstFunctionSpan {
                    name: fn_name.to_string(),
                    enclosing_scope: enclosing_scope.map(str::to_string),
                    start_line: attr_start,
                    signature_start_line: node.start_position().row,
                    end_line: node_inclusive_end_line(node, lines),
                });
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
            let next_scope = match enclosing_scope {
                Some(prev) => format!("{prev}::{impl_ty}"),
                None => impl_ty,
            };
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                collect_rust_fn_spans(
                    child,
                    src,
                    lines,
                    Some(next_scope.as_str()),
                    target_fn_name,
                    out,
                );
            }
            return;
        }
        _ => {}
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_rust_fn_spans(child, src, lines, enclosing_scope, target_fn_name, out);
    }
}
