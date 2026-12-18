use crate::tokenizer::count_tokens;
use anyhow::Result;
use chamfer_core::RepoMapPrior;
use ignore::WalkBuilder;
use petgraph::graph::{DiGraph, NodeIndex};
use petgraph::visit::EdgeRef;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use tree_sitter::{Language, Node, Parser};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
}

#[derive(Debug, Clone)]
pub struct IndexedFile {
    pub rel_path: String,
    pub definitions: Vec<SymbolDef>,
    pub referenced_identifiers: HashMap<String, usize>,
    pub line_count: usize,
}

#[derive(Debug, Clone)]
pub struct RepoIndex {
    pub files: BTreeMap<String, IndexedFile>,
    pub symbol_to_files: HashMap<String, Vec<String>>,
}

impl RepoIndex {
    /// Scans a repository respecting `.gitignore` and builds a cross-file Tree-sitter AST symbol index.
    pub fn build(root: &Path) -> Result<Self> {
        let mut files = BTreeMap::new();
        let mut symbol_to_files: HashMap<String, Vec<String>> = HashMap::new();

        let walker = WalkBuilder::new(root)
            .hidden(true)
            .git_ignore(true)
            .git_exclude(true)
            .build();

        for entry in walker.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            if rel.starts_with(".chamfer") || rel.starts_with("target/") {
                continue;
            }

            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let lang = match ext.as_str() {
                "rs" => Some(Language::from(tree_sitter_rust::LANGUAGE)),
                "py" => Some(Language::from(tree_sitter_python::LANGUAGE)),
                _ => None,
            };
            let Some(language) = lang else {
                continue;
            };
            let Ok(source) = std::fs::read_to_string(path) else {
                continue;
            };
            if source.len() > 512_000 {
                continue;
            }

            if let Some(indexed) = index_single_file(&rel, &source, &language) {
                for def in &indexed.definitions {
                    symbol_to_files
                        .entry(def.name.clone())
                        .or_default()
                        .push(rel.clone());
                }
                files.insert(rel, indexed);
            }
        }

        Ok(Self {
            files,
            symbol_to_files,
        })
    }

    /// Runs Personalized PageRank (`petgraph`) seeded by query keywords + learned Dream priors,
    /// returning `(ranked_files, compact_repomap_outline)`.
    pub fn rank_and_render_repomap(
        &self,
        query: &str,
        pinned_files: &[String],
        dream_priors: &[RepoMapPrior],
        max_repomap_tokens: u32,
    ) -> (Vec<String>, String) {
        if self.files.is_empty() {
            return (Vec::new(), String::new());
        }

        let mut graph: DiGraph<String, f64> = DiGraph::new();
        let mut node_map: HashMap<String, NodeIndex> = HashMap::new();
        for rel in self.files.keys() {
            let idx = graph.add_node(rel.clone());
            node_map.insert(rel.clone(), idx);
        }

        let mut prior_boosts: HashMap<(String, String), f64> = HashMap::new();
        let mut file_penalty: HashMap<String, f64> = HashMap::new();
        for p in dream_priors {
            if p.file_a == p.file_b {
                // Self-prior tracks dead-weight context suppression vs hit utility
                let ratio =
                    (p.hit_count as f64 + 1.0) / (p.hit_count as f64 + p.miss_count as f64 + 1.0);
                file_penalty.insert(p.file_a.clone(), ratio.clamp(0.2, 2.0));
            } else {
                prior_boosts.insert((p.file_a.clone(), p.file_b.clone()), p.weight_boost);
                prior_boosts.insert((p.file_b.clone(), p.file_a.clone()), p.weight_boost);
            }
        }

        // Add directed edges: if File A references a symbol defined in File B -> edge A -> B
        for (file_a, info_a) in &self.files {
            let idx_a = node_map[file_a];
            let mut edge_weights: HashMap<NodeIndex, f64> = HashMap::new();
            for (ident, count) in &info_a.referenced_identifiers {
                if let Some(def_files) = self.symbol_to_files.get(ident) {
                    // Skip ubiquitous boilerplate names (e.g. `__init__`, `setUp`) defined in >40 files
                    // so 2,500-file repos keep sparse, high-signal O(N) PageRank dependency graphs!
                    if def_files.len() > 40 {
                        continue;
                    }
                    let idf = 1.0 / (def_files.len() as f64);
                    for file_b in def_files {
                        if file_b != file_a
                            && let Some(&idx_b) = node_map.get(file_b)
                        {
                            let dream_mult = 1.0
                                + prior_boosts
                                    .get(&(file_a.clone(), file_b.clone()))
                                    .copied()
                                    .unwrap_or(0.0);
                            *edge_weights.entry(idx_b).or_insert(0.0) +=
                                ((*count as f64).ln_1p() + 1.0) * idf * dream_mult.max(0.1);
                        }
                    }
                }
            }
            for (idx_b, w) in edge_weights {
                graph.add_edge(idx_a, idx_b, w);
            }
        }

        let query_tokens = extract_query_terms(query);
        let pinned_set: HashSet<&str> = pinned_files.iter().map(String::as_str).collect();
        let n = graph.node_count();
        let mut personalization = vec![1.0f64; n];

        for idx in graph.node_indices() {
            let rel = &graph[idx];
            let info = &self.files[rel];
            let mut score = 1.0;
            if pinned_set.contains(rel.as_str()) {
                score += 25.0;
            }
            if query.contains(rel.as_str()) {
                score += 40.0;
            }
            let file_stem_lower = Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let rel_lower = rel.to_ascii_lowercase();
            for tok in &query_tokens {
                let tl = tok.to_ascii_lowercase();
                if tl.len() >= 4 && file_stem_lower == tl {
                    // Exact module/file stem hit (e.g. `serializer` -> `serializer.py`, `combiner` -> `combiner.rs`)
                    score += 65.0;
                } else if tl.len() >= 4 && rel_lower.contains(&tl) {
                    score += 6.0;
                }
            }
            for def in &info.definitions {
                let df = self
                    .symbol_to_files
                    .get(&def.name)
                    .map(|v| v.len())
                    .unwrap_or(1) as f64;
                if query_tokens.contains(&def.name) {
                    // Exact case-sensitive identifier definition match weighted by IDF
                    score += 220.0 / df;
                } else if def.name.len() >= 5
                    && query_tokens
                        .iter()
                        .any(|qt| qt.len() >= 5 && qt.eq_ignore_ascii_case(&def.name))
                {
                    score += 160.0 / df;
                }
            }
            // Also boost files that call/reference rare domain symbols (1 <= df <= 5, len >= 6) named in the query
            for tok in &query_tokens {
                if tok.len() >= 6
                    && info.referenced_identifiers.contains_key(tok)
                    && let Some(def_files) = self.symbol_to_files.get(tok)
                    && def_files.len() <= 5
                {
                    score += 30.0 / (def_files.len() as f64);
                }
            }
            // Deprioritize test/doc files unless explicitly pinned so production modules rank #1-#3
            if !pinned_set.contains(rel.as_str())
                && (rel.starts_with("tests/")
                    || rel.contains("/tests/")
                    || rel.contains("/test_")
                    || rel.ends_with("_test.py")
                    || rel.starts_with("docs/"))
            {
                score *= 0.2;
            }
            if let Some(&mult) = file_penalty.get(rel) {
                score *= mult;
            }
            personalization[idx.index()] = score;
        }

        let sum_p: f64 = personalization.iter().sum();
        if sum_p > 0.0 {
            for p in &mut personalization {
                *p /= sum_p;
            }
        }

        // 20 iterations of Personalized PageRank; blend structural graph centrality (0.45)
        // with query-personalized fault localization (0.55) so target edit files rank #1
        // and foundational type hubs rank #2-#4 as signature-only dependencies!
        let damping = 0.45;
        let mut ranks = personalization.clone();
        for _ in 0..20 {
            let mut next = vec![0.0f64; n];
            let mut dangling_mass = 0.0f64;

            for u in graph.node_indices() {
                let out_weight: f64 = graph.edges(u).map(|e| *e.weight()).sum();
                if out_weight <= 1e-12 {
                    dangling_mass += ranks[u.index()];
                } else {
                    for edge in graph.edges(u) {
                        let v = edge.target();
                        next[v.index()] +=
                            damping * ranks[u.index()] * (*edge.weight() / out_weight);
                    }
                }
            }
            for i in 0..n {
                next[i] += (1.0 - damping) * personalization[i]
                    + damping * dangling_mass * personalization[i];
            }
            ranks = next;
        }

        let mut ranked_nodes: Vec<(String, f64)> = graph
            .node_indices()
            .map(|idx| (graph[idx].clone(), ranks[idx.index()]))
            .collect();
        ranked_nodes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let ranked_files: Vec<String> = ranked_nodes.iter().map(|(f, _)| f.clone()).collect();

        // Pack compact symbol outline strictly within `max_repomap_tokens`
        let mut repomap_out = String::new();
        let mut used_tokens = 0u32;
        for (rel, _) in &ranked_nodes {
            let info = &self.files[rel];
            let mut entry = format!("{rel}:\n");
            if info.definitions.is_empty() {
                entry.push_str("  (module)\n");
            } else {
                // Prioritize symbols matching query terms first so deep-in-file targets are never truncated!
                let mut sorted_defs: Vec<&SymbolDef> = info.definitions.iter().collect();
                sorted_defs.sort_by_key(|d| {
                    let hit = query_tokens.iter().any(|qt| {
                        d.name.eq_ignore_ascii_case(qt)
                            || d.name
                                .to_ascii_lowercase()
                                .contains(&qt.to_ascii_lowercase())
                    });
                    (!hit, d.start_line)
                });
                for def in sorted_defs.into_iter().take(20) {
                    entry.push_str(&format!("  {}\n", def.signature));
                }
            }
            let entry_tok = count_tokens(&entry);
            if used_tokens.saturating_add(entry_tok) > max_repomap_tokens {
                if repomap_out.is_empty() {
                    // Always include at least truncated top file header
                    repomap_out.push_str(&format!("{rel}\n"));
                }
                break;
            }
            used_tokens += entry_tok;
            repomap_out.push_str(&entry);
        }

        (ranked_files, repomap_out)
    }

    /// Renders a compact Top-K production-file candidate menu (~400-550 tokens) for Chamfer's
    /// Zero-Tool Micro-Localization pass on large (>40-file) unpinned repositories.
    pub fn render_localization_candidates(
        &self,
        query: &str,
        ranked_files: &[String],
        top_k: usize,
    ) -> String {
        let query_tokens = extract_query_terms(query);
        let mut out = String::new();
        for rel in ranked_files.iter().take(top_k) {
            let Some(info) = self.files.get(rel) else {
                continue;
            };
            let mut sorted_defs: Vec<&SymbolDef> = info.definitions.iter().collect();
            sorted_defs.sort_by_key(|d| {
                let hit = query_tokens.iter().any(|qt| {
                    d.name.eq_ignore_ascii_case(qt)
                        || d.name
                            .to_ascii_lowercase()
                            .contains(&qt.to_ascii_lowercase())
                });
                (!hit, d.start_line)
            });
            let syms: Vec<&str> = sorted_defs
                .into_iter()
                .take(8)
                .map(|d| d.name.as_str())
                .collect();
            if syms.is_empty() {
                out.push_str(&format!("- {rel} ({} lines)\n", info.line_count));
            } else {
                out.push_str(&format!(
                    "- {rel} ({}L): [{}]\n",
                    info.line_count,
                    syms.join(", ")
                ));
            }
        }
        out
    }

    /// Parses `TARGET_FILES: path1, path2` (or bare file paths) emitted by the Micro-Localization turn,
    /// validating every candidate against `self.files` (and rejecting test files unless no prod file matched).
    pub fn parse_localized_targets(&self, raw_response: &str, max_targets: usize) -> Vec<String> {
        let mut picked = Vec::new();
        for line in raw_response.lines() {
            let trimmed = line.trim();
            let payload = trimmed
                .strip_prefix("TARGET_FILES:")
                .or_else(|| trimmed.strip_prefix("FILES:"))
                .unwrap_or(trimmed);
            for token in payload.split([',', ' ', '\t', '`', '"', '\'']) {
                let cleaned = token.trim().trim_start_matches("./").trim_matches('*');
                if cleaned.is_empty() {
                    continue;
                }
                if self.files.contains_key(cleaned) && !picked.contains(&cleaned.to_string()) {
                    picked.push(cleaned.to_string());
                    if picked.len() >= max_targets {
                        return picked;
                    }
                }
            }
        }
        picked
    }
}

fn index_single_file(rel_path: &str, source: &str, language: &Language) -> Option<IndexedFile> {
    let mut parser = Parser::new();
    parser.set_language(language).ok()?;
    let tree = parser.parse(source, None)?;

    let mut definitions = Vec::new();
    let mut referenced_identifiers = HashMap::new();
    walk_ast_for_index(
        tree.root_node(),
        rel_path,
        source.as_bytes(),
        &mut definitions,
        &mut referenced_identifiers,
    );

    Some(IndexedFile {
        rel_path: rel_path.to_string(),
        definitions,
        referenced_identifiers,
        line_count: source.lines().count(),
    })
}

fn walk_ast_for_index(
    node: Node<'_>,
    rel_path: &str,
    src: &[u8],
    defs: &mut Vec<SymbolDef>,
    refs: &mut HashMap<String, usize>,
) {
    let kind = node.kind();
    match kind {
        "function_item"
        | "struct_item"
        | "enum_item"
        | "trait_item"
        | "type_item"
        | "function_definition"
        | "class_definition" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && let Ok(name) = name_node.utf8_text(src)
                && name.len() >= 2
            {
                let sig = extract_compact_signature(node, src);
                defs.push(SymbolDef {
                    name: name.to_string(),
                    kind: kind.to_string(),
                    signature: sig,
                    file_path: rel_path.to_string(),
                    start_line: node.start_position().row + 1,
                    end_line: node.end_position().row + 1,
                });
            }
        }
        "identifier" | "type_identifier" => {
            if let Ok(ident) = node.utf8_text(src)
                && ident.len() >= 3
            {
                *refs.entry(ident.to_string()).or_insert(0) += 1;
            }
        }
        _ => {}
    }

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk_ast_for_index(child, rel_path, src, defs, refs);
    }
}

fn extract_compact_signature(node: Node<'_>, src: &[u8]) -> String {
    let start = node.start_byte();
    let end = node
        .child_by_field_name("body")
        .map(|b| b.start_byte())
        .unwrap_or_else(|| node.end_byte().min(start + 160));
    let slice = std::str::from_utf8(&src[start..end.max(start)]).unwrap_or("");
    let collapsed = slice
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches('{')
        .trim_end_matches(':')
        .trim()
        .to_string();
    if collapsed.len() > 140 {
        format!("{}...", &collapsed[..140])
    } else {
        collapsed
    }
}

pub(crate) fn extract_query_terms(query: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "when",
        "where",
        "which",
        "while",
        "have",
        "has",
        "had",
        "will",
        "would",
        "could",
        "should",
        "does",
        "did",
        "not",
        "are",
        "was",
        "were",
        "into",
        "only",
        "also",
        "than",
        "then",
        "there",
        "here",
        "after",
        "before",
        "using",
        "used",
        "use",
        "make",
        "made",
        "some",
        "more",
        "most",
        "such",
        "each",
        "both",
        "issue",
        "github",
        "resolve",
        "cleanly",
        "minimal",
        "idiomatic",
        "modify",
        "files",
    ];
    query
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 3 && !STOPWORDS.contains(&w.to_ascii_lowercase().as_str()))
        .map(ToString::to_string)
        .collect()
}
