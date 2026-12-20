use crate::tokenizer::count_tokens;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use tree_sitter::{Language, Node, Parser};

/// Deterministically resolves exact installed third-party package signatures (`Cargo.lock` ->
/// `~/.cargo/registry/src`, `.venv/lib/python*/site-packages`, `node_modules/**/*.d.ts`) for
/// external symbols imported by `editable_files` — injecting `<= max_tokens` at 0 LLM tool cost.
pub fn extract_external_dependency_stubs(
    worktree_root: &Path,
    editable_files: &[String],
    max_tokens: u32,
) -> String {
    if max_tokens == 0 || editable_files.is_empty() {
        return String::new();
    }

    let mut rust_imports: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    let mut py_imports: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    let mut ts_imports: BTreeMap<String, HashSet<String>> = BTreeMap::new();

    for rel in editable_files {
        let full = worktree_root.join(rel);
        let Ok(src) = std::fs::read_to_string(&full) else {
            continue;
        };
        let ext = full
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "rs" => collect_rust_use_imports(&src, &mut rust_imports),
            "py" => collect_python_imports(&src, &mut py_imports),
            "ts" | "tsx" | "js" | "jsx" => collect_ts_imports(&src, &mut ts_imports),
            _ => {}
        }
    }

    let mut out = String::new();
    let mut used_tokens = 0u32;

    if !rust_imports.is_empty() {
        for (crate_ident, syms) in &rust_imports {
            if used_tokens >= max_tokens {
                break;
            }
            if let Some(sigs) = resolve_rust_crate_signatures(worktree_root, crate_ident, syms)
                && !sigs.is_empty()
            {
                let mut block = format!("// EXTERNAL CRATE STUBS: {crate_ident}\n");
                for s in sigs.into_iter().take(10) {
                    block.push_str(&s);
                    block.push('\n');
                }
                let tok = count_tokens(&block);
                if used_tokens.saturating_add(tok) <= max_tokens {
                    used_tokens += tok;
                    out.push_str(&block);
                }
            }
        }
    }

    if !py_imports.is_empty() {
        for (pkg, syms) in &py_imports {
            if used_tokens >= max_tokens {
                break;
            }
            if let Some(sigs) = resolve_python_pkg_signatures(worktree_root, pkg, syms)
                && !sigs.is_empty()
            {
                let mut block = format!("# EXTERNAL PACKAGE STUBS: {pkg}\n");
                for s in sigs.into_iter().take(10) {
                    block.push_str(&s);
                    block.push('\n');
                }
                let tok = count_tokens(&block);
                if used_tokens.saturating_add(tok) <= max_tokens {
                    used_tokens += tok;
                    out.push_str(&block);
                }
            }
        }
    }

    if !ts_imports.is_empty() {
        for (pkg, syms) in &ts_imports {
            if used_tokens >= max_tokens {
                break;
            }
            if let Some(sigs) = resolve_ts_dts_signatures(worktree_root, pkg, syms)
                && !sigs.is_empty()
            {
                let mut block = format!("// EXTERNAL TYPES: {pkg}\n");
                for s in sigs.into_iter().take(8) {
                    block.push_str(&s);
                    block.push('\n');
                }
                let tok = count_tokens(&block);
                if used_tokens.saturating_add(tok) <= max_tokens {
                    used_tokens += tok;
                    out.push_str(&block);
                }
            }
        }
    }

    out
}

fn collect_rust_use_imports(source: &str, out: &mut BTreeMap<String, HashSet<String>>) {
    for line in source.lines().take(120) {
        let tr = line.trim();
        let Some(rest) = tr
            .strip_prefix("use ")
            .or_else(|| tr.strip_prefix("pub use "))
        else {
            continue;
        };
        let clean = rest.trim_end_matches(';').trim();
        let Some((root, tail)) = clean.split_once("::") else {
            continue;
        };
        if matches!(root, "std" | "core" | "alloc" | "crate" | "self" | "super") {
            continue;
        }
        let entry = out.entry(root.to_string()).or_default();
        for tok in tail.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if tok.len() >= 3 && tok != "prelude" && tok != "self" {
                entry.insert(tok.to_string());
            }
        }
    }
}

fn collect_python_imports(source: &str, out: &mut BTreeMap<String, HashSet<String>>) {
    const PY_STDLIB: &[&str] = &[
        "os",
        "sys",
        "re",
        "json",
        "math",
        "time",
        "typing",
        "pathlib",
        "collections",
        "itertools",
        "functools",
        "dataclasses",
        "datetime",
        "subprocess",
        "unittest",
        "hashlib",
        "tempfile",
        "abc",
        "io",
        "enum",
        "copy",
        "logging",
    ];
    for line in source.lines().take(120) {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("from ") {
            if rest.starts_with('.') {
                continue;
            }
            if let Some((mod_path, names_part)) = rest.split_once(" import ") {
                let top_pkg = mod_path.split('.').next().unwrap_or("").trim();
                if top_pkg.is_empty() || PY_STDLIB.contains(&top_pkg) || top_pkg == "__future__" {
                    continue;
                }
                let entry = out.entry(top_pkg.to_string()).or_default();
                for name in names_part.split(',') {
                    let sym = name
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_matches(|c: char| c == '(' || c == ')');
                    if sym.len() >= 2 && sym != "*" {
                        entry.insert(sym.to_string());
                    }
                }
            }
        }
    }
}

fn collect_ts_imports(source: &str, out: &mut BTreeMap<String, HashSet<String>>) {
    for line in source.lines().take(100) {
        let tr = line.trim();
        if !tr.starts_with("import ") || !tr.contains(" from ") {
            continue;
        }
        let Some((lhs, rhs)) = tr.split_once(" from ") else {
            continue;
        };
        let pkg = rhs
            .trim()
            .trim_end_matches(';')
            .trim_matches(['"', '\''])
            .trim();
        if pkg.is_empty() || pkg.starts_with('.') || pkg.starts_with('/') {
            continue;
        }
        let entry = out.entry(pkg.to_string()).or_default();
        if let Some(start) = lhs.find('{')
            && let Some(end) = lhs.find('}')
            && start < end
        {
            for part in lhs[start + 1..end].split(',') {
                let sym = part.split_whitespace().next().unwrap_or("").trim();
                if sym.len() >= 2 {
                    entry.insert(sym.to_string());
                }
            }
        }
    }
}

fn resolve_rust_crate_signatures(
    worktree_root: &Path,
    crate_ident: &str,
    wanted_syms: &HashSet<String>,
) -> Option<Vec<String>> {
    if wanted_syms.is_empty() {
        return None;
    }
    let lock_path = find_ancestor_file(worktree_root, "Cargo.lock")?;
    let lock_raw = std::fs::read_to_string(lock_path).ok()?;
    let hyphen_name = crate_ident.replace('_', "-");
    let version = find_cargo_lock_version(&lock_raw, crate_ident)
        .or_else(|| find_cargo_lock_version(&lock_raw, &hyphen_name))?;

    // Exclude workspace-local crates
    if worktree_root.join("crates").join(&hyphen_name).is_dir()
        || worktree_root.join(&hyphen_name).is_dir()
    {
        return None;
    }

    let cargo_home = std::env::var("CARGO_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cargo"))
        })?;
    let reg_src = cargo_home.join("registry").join("src");
    let entries = std::fs::read_dir(reg_src).ok()?;

    let mut crate_dir = None;
    for reg in entries.flatten() {
        for cand_name in [
            format!("{crate_ident}-{version}"),
            format!("{hyphen_name}-{version}"),
        ] {
            let p = reg.path().join(cand_name);
            if p.join("src").is_dir() {
                crate_dir = Some(p);
                break;
            }
        }
        if crate_dir.is_some() {
            break;
        }
    }
    let src_dir = crate_dir?.join("src");

    let mut candidate_files = vec![src_dir.join("lib.rs")];
    if let Ok(rd) = std::fs::read_dir(&src_dir) {
        for e in rd.flatten().take(12) {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("rs")
                && p.file_name().and_then(|s| s.to_str()) != Some("lib.rs")
            {
                candidate_files.push(p);
            }
        }
    }

    let lang = Language::from(tree_sitter_rust::LANGUAGE);
    let mut parser = Parser::new();
    parser.set_language(&lang).ok()?;

    let mut matched_sigs = Vec::new();
    for file in candidate_files {
        let Ok(code) = std::fs::read_to_string(&file) else {
            continue;
        };
        if code.len() > 256_000 {
            continue;
        }
        let Some(tree) = parser.parse(&code, None) else {
            continue;
        };
        collect_matching_ast_signatures(
            tree.root_node(),
            code.as_bytes(),
            wanted_syms,
            true,
            &mut matched_sigs,
        );
        if matched_sigs.len() >= 10 {
            break;
        }
    }
    matched_sigs.sort();
    matched_sigs.dedup();
    Some(matched_sigs)
}

fn find_cargo_lock_version(lock_raw: &str, pkg_name: &str) -> Option<String> {
    let target = format!("name = \"{pkg_name}\"");
    let mut lines = lock_raw.lines();
    while let Some(line) = lines.next() {
        if line.trim() == target {
            for next in lines.by_ref().take(4) {
                if let Some(v) = next.trim().strip_prefix("version = \"") {
                    return Some(v.trim_end_matches('"').to_string());
                }
            }
        }
    }
    None
}

fn resolve_python_pkg_signatures(
    worktree_root: &Path,
    pkg: &str,
    wanted_syms: &HashSet<String>,
) -> Option<Vec<String>> {
    if wanted_syms.is_empty() || worktree_root.join(pkg).exists() {
        return None;
    }
    let site_packages = find_python_site_packages(worktree_root)?;
    let pkg_dir = site_packages.join(pkg);
    let mut files = Vec::new();
    for cand in [
        pkg_dir.join("__init__.pyi"),
        pkg_dir.join("__init__.py"),
        site_packages.join(format!("{pkg}.pyi")),
        site_packages.join(format!("{pkg}.py")),
    ] {
        if cand.is_file() {
            files.push(cand);
        }
    }
    if files.is_empty() {
        return None;
    }

    let lang = Language::from(tree_sitter_python::LANGUAGE);
    let mut parser = Parser::new();
    parser.set_language(&lang).ok()?;
    let mut sigs = Vec::new();
    for f in files {
        let Ok(code) = std::fs::read_to_string(&f) else {
            continue;
        };
        if code.len() > 256_000 {
            continue;
        }
        if let Some(tree) = parser.parse(&code, None) {
            collect_matching_ast_signatures(
                tree.root_node(),
                code.as_bytes(),
                wanted_syms,
                false,
                &mut sigs,
            );
        }
    }
    sigs.sort();
    sigs.dedup();
    Some(sigs)
}

fn find_python_site_packages(worktree_root: &Path) -> Option<PathBuf> {
    let mut venv_roots = Vec::new();
    if let Ok(env_venv) = std::env::var("VIRTUAL_ENV") {
        venv_roots.push(PathBuf::from(env_venv));
    }
    for rel in [".venv", "venv"] {
        let p = worktree_root.join(rel);
        if p.is_dir() {
            venv_roots.push(p);
        }
    }
    for root in venv_roots {
        let lib = root.join("lib");
        if let Ok(entries) = std::fs::read_dir(lib) {
            for e in entries.flatten() {
                let sp = e.path().join("site-packages");
                if sp.is_dir() {
                    return Some(sp);
                }
            }
        }
    }
    None
}

fn resolve_ts_dts_signatures(
    worktree_root: &Path,
    pkg: &str,
    wanted_syms: &HashSet<String>,
) -> Option<Vec<String>> {
    if wanted_syms.is_empty() {
        return None;
    }
    let nm = find_ancestor_dir(worktree_root, "node_modules")?;
    let pkg_dir = nm.join(pkg);
    let dts = [pkg_dir.join("index.d.ts"), pkg_dir.join("dist/index.d.ts")]
        .into_iter()
        .find(|p| p.is_file())?;
    let raw = std::fs::read_to_string(dts).ok()?;
    if raw.len() > 256_000 {
        return None;
    }
    let mut sigs = Vec::new();
    for line in raw.lines() {
        let tr = line.trim();
        if (tr.starts_with("export interface ")
            || tr.starts_with("export type ")
            || tr.starts_with("export declare function ")
            || tr.starts_with("export function ")
            || tr.starts_with("export class "))
            && wanted_syms.iter().any(|sym| tr.contains(sym.as_str()))
        {
            let compact: String = tr.trim_end_matches('{').trim().chars().take(140).collect();
            sigs.push(compact);
            if sigs.len() >= 8 {
                break;
            }
        }
    }
    Some(sigs)
}

fn collect_matching_ast_signatures(
    node: Node<'_>,
    src: &[u8],
    wanted: &HashSet<String>,
    require_rust_pub: bool,
    out: &mut Vec<String>,
) {
    let kind = node.kind();
    if matches!(
        kind,
        "function_item"
            | "struct_item"
            | "enum_item"
            | "trait_item"
            | "type_item"
            | "function_definition"
            | "class_definition"
    ) && let Some(name_node) = node.child_by_field_name("name")
        && let Ok(name) = name_node.utf8_text(src)
        && wanted.contains(name)
    {
        let start = node.start_byte();
        let end = node
            .child_by_field_name("body")
            .map(|b| b.start_byte())
            .unwrap_or_else(|| node.end_byte().min(start + 220));
        let header = String::from_utf8_lossy(&src[start..end.max(start)])
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .trim_end_matches('{')
            .trim_end_matches(':')
            .trim()
            .to_string();
        if !require_rust_pub || header.starts_with("pub ") {
            let truncated: String = header.chars().take(150).collect();
            out.push(truncated);
        }
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        collect_matching_ast_signatures(child, src, wanted, require_rust_pub, out);
    }
}

fn find_ancestor_file(start: &Path, filename: &str) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let cand = dir.join(filename);
        if cand.is_file() {
            return Some(cand);
        }
        cur = dir.parent();
    }
    None
}

fn find_ancestor_dir(start: &Path, dirname: &str) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let cand = dir.join(dirname);
        if cand.is_dir() {
            return Some(cand);
        }
        cur = dir.parent();
    }
    None
}
