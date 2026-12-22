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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AstProbeDirective {
    /// Inspect an exact AST function/method/class span (`path/to/file.py::Symbol` or bare `Symbol`).
    ReadSymbol {
        file_hint: Option<String>,
        symbol: String,
    },
    /// Pure-Rust `< 5 ms` lexical search across indexed source files returning `file:line (in Symbol)`.
    GrepSymbol { pattern: String },
    /// Expand a source file (up to bounded line budget).
    NeedFile { rel_path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedFile {
    pub rel_path: String,
    pub definitions: Vec<SymbolDef>,
    pub referenced_identifiers: HashMap<String, usize>,
    pub line_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct RepoIndexCacheFile {
    entries: HashMap<String, (u64, u64, IndexedFile)>,
}

#[derive(Debug, Clone)]
pub struct RepoIndex {
    pub files: BTreeMap<String, IndexedFile>,
    pub symbol_to_files: HashMap<String, Vec<String>>,
    pub workspace_files: Vec<(String, usize)>,
    pub manifest_files: Vec<String>,
}

impl RepoIndex {
    /// Scans a repository/folder respecting `.gitignore` and builds a cross-file Tree-sitter AST
    /// + polyglot lexical symbol index alongside a complete workspace file & manifest inventory.
    pub fn build(root: &Path) -> Result<Self> {
        let mut files = BTreeMap::new();
        let mut symbol_to_files: HashMap<String, Vec<String>> = HashMap::new();
        let mut workspace_files = Vec::new();
        let mut manifest_files = Vec::new();

        let cache_path = root.join(".chamfer").join("cache").join("repomap_v2.zst");
        let use_disk_cache = root.join(".chamfer").is_dir();
        let prev_cache: RepoIndexCacheFile = if use_disk_cache && cache_path.is_file() {
            std::fs::read(&cache_path)
                .ok()
                .and_then(|b| zstd::decode_all(b.as_slice()).ok())
                .and_then(|raw| serde_json::from_slice(&raw).ok())
                .unwrap_or_default()
        } else {
            RepoIndexCacheFile::default()
        };
        let mut next_cache = RepoIndexCacheFile::default();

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
            if is_ignored_build_or_lock_path(&rel) {
                continue;
            }

            let meta = std::fs::metadata(path).ok();
            let byte_len = meta.as_ref().map_or(0, |m| m.len());
            if byte_len > 512_000 {
                continue;
            }
            let mtime_secs = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_secs());

            if use_disk_cache
                && mtime_secs > 0
                && let Some((c_mtime, c_len, cached_idx)) = prev_cache.entries.get(&rel)
                && *c_mtime == mtime_secs
                && *c_len == byte_len
            {
                workspace_files.push((rel.clone(), cached_idx.line_count));
                if is_project_manifest_or_readme(&rel) {
                    manifest_files.push(rel.clone());
                }
                for def in &cached_idx.definitions {
                    symbol_to_files
                        .entry(def.name.clone())
                        .or_default()
                        .push(rel.clone());
                }
                next_cache
                    .entries
                    .insert(rel.clone(), (mtime_secs, byte_len, cached_idx.clone()));
                files.insert(rel, cached_idx.clone());
                continue;
            }

            let Ok(source) = std::fs::read_to_string(path) else {
                continue;
            };
            if source.len() > 512_000 {
                continue;
            }

            let line_count = source.lines().count();
            workspace_files.push((rel.clone(), line_count));
            if is_project_manifest_or_readme(&rel) {
                manifest_files.push(rel.clone());
            }

            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let indexed_opt = match ext.as_str() {
                "rs" => {
                    index_single_file(&rel, &source, &Language::from(tree_sitter_rust::LANGUAGE))
                }
                "py" => {
                    index_single_file(&rel, &source, &Language::from(tree_sitter_python::LANGUAGE))
                }
                other if is_polyglot_source_extension(other) => {
                    Some(index_lexical_source_file(&rel, &source))
                }
                _ => None,
            };

            if let Some(indexed) = indexed_opt {
                for def in &indexed.definitions {
                    symbol_to_files
                        .entry(def.name.clone())
                        .or_default()
                        .push(rel.clone());
                }
                if use_disk_cache && mtime_secs > 0 {
                    next_cache
                        .entries
                        .insert(rel.clone(), (mtime_secs, byte_len, indexed.clone()));
                }
                files.insert(rel, indexed);
            }
        }

        if use_disk_cache && !next_cache.entries.is_empty() {
            if let Some(parent) = cache_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(json_bytes) = serde_json::to_vec(&next_cache)
                && let Ok(compressed) = zstd::encode_all(json_bytes.as_slice(), 1)
            {
                let _ = std::fs::write(&cache_path, compressed);
            }
        }

        workspace_files.sort_by(|a, b| a.0.cmp(&b.0));
        manifest_files.sort_by_key(|p| {
            let lower = p.to_ascii_lowercase();
            let depth = p.matches('/').count();
            let prio = if lower.starts_with("readme") {
                0usize
            } else if matches!(
                lower.as_str(),
                "cargo.toml" | "package.json" | "pyproject.toml" | "go.mod" | "composer.json"
            ) {
                1
            } else {
                2
            };
            (depth, prio, p.clone())
        });

        Ok(Self {
            files,
            symbol_to_files,
            workspace_files,
            manifest_files,
        })
    }

    /// Builds compact `<path>: <top symbol signatures>` summaries for co-served local MLX embedding reranking.
    pub fn build_file_semantic_summaries(
        &self,
        candidate_files: &[String],
        limit: usize,
    ) -> Vec<(String, String)> {
        candidate_files
            .iter()
            .take(limit)
            .filter_map(|rel| {
                let info = self.files.get(rel)?;
                let sigs: Vec<&str> = info
                    .definitions
                    .iter()
                    .take(12)
                    .map(|d| d.signature.as_str())
                    .collect();
                let summary = if sigs.is_empty() {
                    rel.clone()
                } else {
                    format!("{rel} :: {}", sigs.join(" | "))
                };
                Some((rel.clone(), summary))
            })
            .collect()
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
        self.rank_and_render_repomap_with_semantic(
            query,
            pinned_files,
            dream_priors,
            None,
            max_repomap_tokens,
        )
    }

    /// Personalized PageRank enhanced with optional dense cosine-similarity boosts from a co-served local embedder.
    pub fn rank_and_render_repomap_with_semantic(
        &self,
        query: &str,
        pinned_files: &[String],
        dream_priors: &[RepoMapPrior],
        semantic_cosine_boosts: Option<&HashMap<String, f32>>,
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
            if let Some(sem_map) = semantic_cosine_boosts
                && let Some(&cos) = sem_map.get(rel)
                && cos > 0.35
            {
                // Semantic cosine similarity boost (rescues bug reports describing symptoms without exact symbol names!)
                score += ((cos - 0.35) as f64) * 180.0;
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
                .take(10)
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

    /// Parses optional `TARGET_SYMBOLS: sym1, sym2` (or JSON `"target_symbols": [...]`) from
    /// Stage-1 Micro-Localization so Stage-2 AST slicing focuses directly on the target function spans!
    pub fn parse_localized_symbols(&self, raw_response: &str, max_symbols: usize) -> Vec<String> {
        let mut syms = Vec::new();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_response.trim())
            && let Some(arr) = val.get("target_symbols").and_then(|v| v.as_array())
        {
            for item in arr.iter().take(max_symbols) {
                if let Some(s) = item.as_str() {
                    let clean = s.trim().trim_matches('`').to_string();
                    if clean.len() >= 2 && !syms.contains(&clean) {
                        syms.push(clean);
                    }
                }
            }
        }
        for line in raw_response.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed
                .strip_prefix("TARGET_SYMBOLS:")
                .or_else(|| trimmed.strip_prefix("SYMBOLS:"))
            {
                for tok in rest.split([',', ' ', '\t', '`', '"', '\'']) {
                    let clean = tok.trim();
                    if clean.len() >= 2 && !syms.contains(&clean.to_string()) {
                        syms.push(clean.to_string());
                        if syms.len() >= max_symbols {
                            return syms;
                        }
                    }
                }
            }
        }
        syms
    }

    /// Zero-bash deterministic Rust AST probe resolver (`< 5 ms`):
    /// - `ReadSymbol`: extracts the exact Tree-sitter AST span `[start_line..=end_line]` of a function/method/class
    ///   (even at line 2,400 of a large module!) and returns `(Some(file_path), snippet_block)`.
    /// - `GrepSymbol`: scans indexed source files for `pattern`, returning top `file:line (in Symbol)` matches
    ///   plus the highest-hit production file path so `target_files` promotes it automatically.
    /// - `NeedFile`: reads a bounded excerpt of `rel_path`.
    pub fn resolve_ast_probe(
        &self,
        root: &Path,
        probe: &AstProbeDirective,
    ) -> Option<(Option<String>, String)> {
        match probe {
            AstProbeDirective::ReadSymbol { file_hint, symbol } => {
                let sym_tail = symbol
                    .rsplit("::")
                    .next()
                    .unwrap_or(symbol)
                    .rsplit('.')
                    .next()
                    .unwrap_or(symbol)
                    .trim();
                if sym_tail.is_empty() {
                    return None;
                }
                let mut best_match: Option<(&str, &SymbolDef, u8)> = None;
                for (rel, info) in &self.files {
                    if let Some(hint) = file_hint
                        && rel != hint
                        && !rel.ends_with(hint)
                    {
                        continue;
                    }
                    for def in &info.definitions {
                        let rank = if def.name == sym_tail || def.signature.contains(symbol) {
                            3
                        } else if def.name.eq_ignore_ascii_case(sym_tail) {
                            2
                        } else if def
                            .name
                            .to_ascii_lowercase()
                            .contains(&sym_tail.to_ascii_lowercase())
                        {
                            1
                        } else {
                            0
                        };
                        if rank > 0
                            && best_match
                                .as_ref()
                                .is_none_or(|(_, _, prev_r)| rank > *prev_r)
                        {
                            best_match = Some((rel.as_str(), def, rank));
                        }
                    }
                }
                let (matched_rel, def, _) = best_match?;
                let raw = std::fs::read_to_string(root.join(matched_rel)).ok()?;
                let lines: Vec<&str> = raw.lines().collect();
                let s_idx = def.start_line.saturating_sub(1).min(lines.len());
                let e_idx = def.end_line.min(lines.len()).min(s_idx + 140);
                if s_idx >= e_idx {
                    return None;
                }
                let snippet = lines[s_idx..e_idx].join("\n");
                let block = format!(
                    "SYMBOL_PROBE: {}::{} (lines {}..{})\n```\n{}\n```\n",
                    matched_rel,
                    def.name,
                    s_idx + 1,
                    e_idx,
                    snippet
                );
                Some((Some(matched_rel.to_string()), block))
            }
            AstProbeDirective::GrepSymbol { pattern } => {
                let pat = pattern.trim();
                if pat.len() < 2 {
                    return None;
                }
                let pat_low = pat.to_ascii_lowercase();
                let mut hits: Vec<(String, usize, String, String)> = Vec::new();
                let mut file_hit_counts: HashMap<String, usize> = HashMap::new();
                for (rel, info) in &self.files {
                    if is_secondary_or_bundled_path_for_overview(rel) {
                        continue;
                    }
                    let Ok(raw) = std::fs::read_to_string(root.join(rel)) else {
                        continue;
                    };
                    for (idx, line) in raw.lines().enumerate() {
                        if line.to_ascii_lowercase().contains(&pat_low) {
                            let lno = idx + 1;
                            let enclosing = info
                                .definitions
                                .iter()
                                .filter(|d| lno >= d.start_line && lno <= d.end_line)
                                .min_by_key(|d| d.end_line.saturating_sub(d.start_line))
                                .map(|d| d.name.clone())
                                .unwrap_or_else(|| "module".into());
                            *file_hit_counts.entry(rel.clone()).or_insert(0) += 1;
                            if hits.len() < 10 {
                                hits.push((
                                    rel.clone(),
                                    lno,
                                    enclosing,
                                    truncate_utf8_chars(line.trim(), 130),
                                ));
                            }
                        }
                    }
                }
                if hits.is_empty() {
                    return None;
                }
                let top_file = file_hit_counts
                    .into_iter()
                    .max_by_key(|(_, c)| *c)
                    .map(|(f, _)| f);
                let mut block = format!("GREP_PROBE (`{pat}`):\n");
                for (rel, lno, sym, code) in hits {
                    block.push_str(&format!("  {rel}:{lno} [{sym}]: {code}\n"));
                }
                Some((top_file, block))
            }
            AstProbeDirective::NeedFile { rel_path } => {
                if let Some((f, sym)) = rel_path.split_once("::") {
                    return self.resolve_ast_probe(
                        root,
                        &AstProbeDirective::ReadSymbol {
                            file_hint: if f.trim().is_empty() {
                                None
                            } else {
                                Some(f.trim().to_string())
                            },
                            symbol: sym.trim().to_string(),
                        },
                    );
                }
                let full = root.join(rel_path);
                if !full.is_file() {
                    return None;
                }
                let raw = std::fs::read_to_string(full).ok()?;
                let capped: String = raw.lines().take(140).collect::<Vec<_>>().join("\n");
                Some((
                    Some(rel_path.clone()),
                    format!("EXPANDED_FILE: {rel_path}\n```\n{capped}\n```\n"),
                ))
            }
        }
    }

    /// Builds a comprehensive, token-bounded local folder overview (`file_tree_and_manifests`, `top_code_excerpts`)
    /// so repository-level inspection questions ("What does this repository do?", "What does this code do?")
    /// always operate across the user's entire local folder rather than fixating on a single source file.
    pub fn build_folder_overview_blocks(
        &self,
        root: &Path,
        query: &str,
        priors: &[RepoMapPrior],
        max_total_tokens: u32,
    ) -> (String, String) {
        let folder_name = root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace");
        let file_list_cap = if max_total_tokens <= 1500 { 45 } else { 75 };
        let mut overview = format!(
            "LOCAL_WORKSPACE_ROOT: {} ({} files in folder)\nWORKSPACE_FILES:\n",
            folder_name,
            self.workspace_files.len()
        );
        for (rel, lines) in self.workspace_files.iter().take(file_list_cap) {
            overview.push_str(&format!("  {rel} ({lines} lines)\n"));
        }
        if self.workspace_files.len() > file_list_cap {
            overview.push_str(&format!(
                "  ... ({} additional files omitted)\n",
                self.workspace_files.len() - file_list_cap
            ));
        }

        // Dedicated manifest & README allowance (independent of WORKSPACE_FILES length!) so `README.md`
        // and `package.json` / `Cargo.toml` / `pyproject.toml` are NEVER starved out on 50+ file folders!
        let dedicated_manifest_budget = (max_total_tokens * 2 / 5).clamp(450, 950);
        let mut manifest_used = 0u32;
        for m_rel in self.manifest_files.iter().take(3) {
            if let Ok(raw) = std::fs::read_to_string(root.join(m_rel)) {
                let max_lines = if max_total_tokens <= 1500 { 35 } else { 55 };
                let raw_lines: String = raw.lines().take(max_lines).collect::<Vec<_>>().join("\n");
                let excerpt = truncate_utf8_chars(&raw_lines, 1800);
                let block = format!("\nPROJECT_FILE: {m_rel}\n```\n{excerpt}\n```\n");
                let b_tok = count_tokens(&block);
                if manifest_used.saturating_add(b_tok) <= dedicated_manifest_budget
                    || manifest_used == 0
                {
                    manifest_used += b_tok;
                    overview.push_str(&block);
                }
            }
        }

        let repomap_budget = (max_total_tokens / 4).clamp(240, 520);
        let (ranked, repomap_outline) =
            self.rank_and_render_repomap(query, &[], priors, repomap_budget);
        if !repomap_outline.is_empty() {
            overview.push_str("\nREPO_MAP_SYMBOLS:\n");
            overview.push_str(&repomap_outline);
        }
        let mut used_tokens = count_tokens(&overview);

        // Determine if the user's question names a specific file/symbol in this workspace vs asking broadly ("what does this code do?")
        let q_lower = query.to_ascii_lowercase();
        let has_specific_target = self.files.iter().any(|(rel, info)| {
            let stem = Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            (stem.len() >= 3
                && !matches!(
                    stem.as_str(),
                    "main" | "index" | "app" | "lib" | "mod" | "code"
                )
                && q_lower.contains(&stem))
                || info.definitions.iter().any(|d| {
                    let dl = d.name.to_ascii_lowercase();
                    dl.len() >= 4 && q_lower.contains(&dl)
                })
        });

        let mut candidate_files: Vec<String> = Vec::new();
        if !has_specific_target {
            // Broad project/code question: put main entrypoints FIRST so a single large UI helper (`src/ui.js`)
            // never monopolizes the excerpt block!
            for (rel, _) in &self.workspace_files {
                let low = rel.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "src/main.js"
                        | "src/main.ts"
                        | "src/main.rs"
                        | "src/main.py"
                        | "src/index.js"
                        | "src/index.ts"
                        | "src/lib.rs"
                        | "src/app.js"
                        | "src/app.ts"
                        | "src/app.py"
                        | "main.py"
                        | "main.go"
                        | "index.js"
                        | "index.ts"
                ) {
                    candidate_files.push(rel.clone());
                }
            }
        }

        for r in ranked {
            if !is_secondary_or_bundled_path_for_overview(&r) && !candidate_files.contains(&r) {
                candidate_files.push(r);
            }
            if candidate_files.len() >= 5 {
                break;
            }
        }
        if candidate_files.is_empty() {
            candidate_files = self
                .workspace_files
                .iter()
                .map(|(p, _)| p.clone())
                .filter(|p| {
                    !self.manifest_files.contains(p)
                        && !is_secondary_or_bundled_path_for_overview(p)
                })
                .take(4)
                .collect();
        }

        // Sample balanced multi-file excerpts (3-5 modules at ~35 lines each on broad queries) so the LLM
        // always sees multiple core modules across the folder instead of 105 lines of just 1 file!
        let (excerpt_line_cap, excerpt_char_cap) = if !has_specific_target {
            (36usize, 1300usize)
        } else if max_total_tokens <= 1500 {
            (60usize, 2000usize)
        } else {
            (85usize, 2600usize)
        };

        let mut excerpts = String::new();
        let mut excerpt_count = 0usize;
        for rel in candidate_files.into_iter().take(5) {
            if let Ok(raw) = std::fs::read_to_string(root.join(&rel)) {
                let raw_lines: String = raw
                    .lines()
                    .take(excerpt_line_cap)
                    .collect::<Vec<_>>()
                    .join("\n");
                let snippet = truncate_utf8_chars(&raw_lines, excerpt_char_cap);
                let block = format!("FILE_EXCERPT: {rel}\n```\n{snippet}\n```\n");
                let b_tok = count_tokens(&block);
                // Guarantee at least 2 distinct file excerpts on multi-file repos so answers cover the project!
                if used_tokens.saturating_add(b_tok) <= max_total_tokens || excerpt_count < 2 {
                    used_tokens += b_tok;
                    excerpts.push_str(&block);
                    excerpt_count += 1;
                }
            }
        }

        (overview, excerpts)
    }
}

fn is_secondary_or_bundled_path_for_overview(rel: &str) -> bool {
    let low = rel.to_ascii_lowercase();
    let fname = low.rsplit('/').next().unwrap_or(&low);
    low.starts_with("test/")
        || low.starts_with("tests/")
        || low.contains("/test/")
        || low.contains("/tests/")
        || low.ends_with(".user.js")
        || low.ends_with(".bundle.js")
        || fname.ends_with(".test.js")
        || fname.ends_with(".test.ts")
        || fname.starts_with("test_")
        || fname == "highs.mjs"
}

fn is_ignored_build_or_lock_path(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    if lower.starts_with(".chamfer")
        || lower.starts_with(".git/")
        || lower.starts_with("target/")
        || lower.starts_with("node_modules/")
        || lower.starts_with("dist/")
        || lower.starts_with("build/")
        || lower.starts_with(".next/")
        || lower.starts_with("vendor/")
        || lower.contains("/node_modules/")
        || lower.contains("/__pycache__/")
        || lower.ends_with(".min.js")
        || lower.ends_with(".min.css")
        || lower.ends_with(".map")
    {
        return true;
    }
    let fname = lower.rsplit('/').next().unwrap_or(&lower);
    matches!(
        fname,
        "cargo.lock"
            | "package-lock.json"
            | "yarn.lock"
            | "pnpm-lock.yaml"
            | "poetry.lock"
            | "uv.lock"
            | "gemfile.lock"
            | "composer.lock"
    )
}

fn is_project_manifest_or_readme(rel: &str) -> bool {
    let fname = rel.rsplit('/').next().unwrap_or(rel).to_ascii_lowercase();
    fname.starts_with("readme")
        || matches!(
            fname.as_str(),
            "cargo.toml"
                | "package.json"
                | "pyproject.toml"
                | "setup.py"
                | "go.mod"
                | "makefile"
                | "dockerfile"
                | "docker-compose.yml"
                | "docker-compose.yaml"
                | "cmakelists.txt"
                | "composer.json"
                | "gemfile"
                | "pom.xml"
                | "build.gradle"
                | "build.gradle.kts"
        )
}

fn is_polyglot_source_extension(ext: &str) -> bool {
    matches!(
        ext,
        "ts" | "tsx"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "go"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "java"
            | "kt"
            | "kts"
            | "swift"
            | "rb"
            | "php"
            | "cs"
            | "scala"
            | "zig"
            | "lua"
            | "sh"
            | "bash"
            | "zsh"
            | "sql"
            | "html"
            | "css"
            | "scss"
            | "vue"
            | "svelte"
            | "dart"
            | "ex"
            | "exs"
    )
}

fn index_lexical_source_file(rel_path: &str, source: &str) -> IndexedFile {
    let lines: Vec<&str> = source.lines().collect();
    let mut definitions = Vec::new();
    let mut referenced_identifiers: HashMap<String, usize> = HashMap::new();

    for (idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if let Some((kind, name, sig)) = try_extract_lexical_definition(trimmed) {
            let end_line = (idx + 35).min(lines.len()).max(idx + 1);
            definitions.push(SymbolDef {
                name,
                kind: kind.to_string(),
                signature: sig,
                file_path: rel_path.to_string(),
                start_line: idx + 1,
                end_line,
            });
        }
        for tok in trimmed.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if tok.len() >= 3
                && tok
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            {
                *referenced_identifiers.entry(tok.to_string()).or_insert(0) += 1;
            }
        }
    }

    // Refine `end_line` of each lexical definition so it ends right before the next definition
    for i in 0..definitions.len() {
        if i + 1 < definitions.len() && definitions[i + 1].start_line > definitions[i].start_line {
            definitions[i].end_line = definitions[i + 1].start_line - 1;
        } else {
            definitions[i].end_line = lines.len().max(definitions[i].start_line);
        }
    }

    IndexedFile {
        rel_path: rel_path.to_string(),
        definitions,
        referenced_identifiers,
        line_count: lines.len(),
    }
}

fn try_extract_lexical_definition(trimmed: &str) -> Option<(&'static str, String, String)> {
    if trimmed.starts_with("//")
        || trimmed.starts_with('#')
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
    {
        return None;
    }
    let stripped = trimmed
        .strip_prefix("export ")
        .unwrap_or(trimmed)
        .strip_prefix("default ")
        .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
        .strip_prefix("public ")
        .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
        .strip_prefix("private ")
        .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
        .strip_prefix("protected ")
        .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
        .strip_prefix("async ")
        .unwrap_or(trimmed.strip_prefix("export ").unwrap_or(trimmed))
        .trim();

    let prefixes: &[(&str, &str)] = &[
        ("function ", "function"),
        ("func ", "function"),
        ("fn ", "function"),
        ("def ", "function"),
        ("class ", "class"),
        ("interface ", "interface"),
        ("struct ", "struct"),
        ("enum ", "enum"),
        ("trait ", "trait"),
        ("protocol ", "protocol"),
        ("type ", "type"),
        ("const ", "const"),
    ];
    for (kw, kind) in prefixes {
        if let Some(rest) = stripped.strip_prefix(kw) {
            let rest = rest.trim_start();
            // Handle Go receiver methods `func (s *Server) Start(...)`
            let after_recv = if *kw == "func " && rest.starts_with('(') {
                rest.split_once(')')
                    .map(|(_, r)| r.trim_start())
                    .unwrap_or(rest)
            } else {
                rest
            };
            let name: String = after_recv
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if name.len() >= 2 {
                let sig_raw = trimmed.trim_end_matches('{').trim_end_matches(':').trim();
                let sig = truncate_utf8_chars(sig_raw, 140);
                return Some((kind, name, sig));
            }
        }
    }
    None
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
        None,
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
    container_name: Option<&str>,
    defs: &mut Vec<SymbolDef>,
    refs: &mut HashMap<String, usize>,
) {
    let kind = node.kind();
    let mut next_container = container_name.map(ToString::to_string);
    match kind {
        "impl_item" => {
            if let Some(ty_node) = node.child_by_field_name("type")
                && let Ok(ty_raw) = ty_node.utf8_text(src)
            {
                let clean_ty = ty_raw.split('<').next().unwrap_or(ty_raw).trim();
                if clean_ty.len() >= 2 {
                    let sig = extract_compact_signature(node, src);
                    defs.push(SymbolDef {
                        name: clean_ty.to_string(),
                        kind: "impl_item".to_string(),
                        signature: sig,
                        file_path: rel_path.to_string(),
                        start_line: node.start_position().row + 1,
                        end_line: node.end_position().row + 1,
                    });
                    next_container = Some(clean_ty.to_string());
                }
            }
        }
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
                let raw_sig = extract_compact_signature(node, src);
                let sig = if let Some(parent) = container_name
                    && matches!(kind, "function_item" | "function_definition")
                {
                    let sep = if rel_path.ends_with(".py") { "." } else { "::" };
                    format!("[{parent}{sep}{name}] {raw_sig}")
                } else {
                    raw_sig
                };
                defs.push(SymbolDef {
                    name: name.to_string(),
                    kind: kind.to_string(),
                    signature: sig,
                    file_path: rel_path.to_string(),
                    start_line: node.start_position().row + 1,
                    end_line: node.end_position().row + 1,
                });
                if matches!(kind, "class_definition" | "trait_item") {
                    next_container = Some(name.to_string());
                }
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
        walk_ast_for_index(child, rel_path, src, next_container.as_deref(), defs, refs);
    }
}

fn extract_compact_signature(node: Node<'_>, src: &[u8]) -> String {
    let start = node.start_byte();
    let end = node
        .child_by_field_name("body")
        .map(|b| b.start_byte())
        .unwrap_or_else(|| node.end_byte().min(start + 240));
    let slice = String::from_utf8_lossy(&src[start..end.max(start)]);
    let collapsed = slice
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches('{')
        .trim_end_matches(':')
        .trim()
        .to_string();
    truncate_utf8_chars(&collapsed, 140)
}

fn truncate_utf8_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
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
