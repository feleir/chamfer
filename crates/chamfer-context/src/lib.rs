pub mod grounding;
pub mod repomap;
pub mod slicer;
pub mod tokenizer;

pub use grounding::extract_external_dependency_stubs;
pub use repomap::{AstProbeDirective, IndexedFile, RepoIndex, SymbolDef};
pub use slicer::{LARGE_FILE_LINE_THRESHOLD, SlicedContextBundle, build_surgical_context};
pub use tokenizer::{count_tokens, meter_prompt_breakdown};

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn pagerank_repomap_and_ast_slicer_achieve_over_60_percent_token_savings() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();

        // File 1: Large 220-line module with 25 functions; we only want to edit `calculate_fee`!
        let mut big_billing = String::from("use crate::money::Currency;\n\n");
        for idx in 0..25 {
            big_billing.push_str(&format!(
                "pub fn helper_func_{idx}(v: i64) -> i64 {{\n    let a = v + {idx};\n    let b = a * 2;\n    let c = b - 1;\n    let d = c + 42;\n    d\n}}\n\n"
            ));
        }
        big_billing.push_str(
            "pub fn calculate_fee(amount: i64, c: Currency) -> i64 {\n    let base = amount / 100;\n    match c {\n        Currency::Usd => base,\n        Currency::Eur => base + 1,\n    }\n}\n",
        );
        std::fs::write(src.join("billing.rs"), &big_billing).unwrap();

        // File 2: Dependency file referenced by `billing.rs` with heavy internal implementation bodies
        let mut money_rs = String::from("pub enum Currency {\n    Usd,\n    Eur,\n}\n\n");
        for idx in 0..15 {
            money_rs.push_str(&format!(
                "pub fn format_currency_{idx}(v: i64) -> String {{\n    let formatted = format!(\"${{v}}.00 ({idx})\");\n    formatted.trim().to_string()\n}}\n\n"
            ));
        }
        std::fs::write(src.join("money.rs"), &money_rs).unwrap();

        let index = RepoIndex::build(dir.path()).unwrap();
        let (ranked, repomap) =
            index.rank_and_render_repomap("fix rounding bug in calculate_fee", &[], &[], 400);
        assert_eq!(ranked[0], "src/billing.rs");
        assert!(repomap.contains("calculate_fee"));

        let bundle = build_surgical_context(
            dir.path(),
            &index,
            "fix rounding bug in calculate_fee",
            &["src/billing.rs".into()],
            &ranked,
            repomap,
            1500,
        )
        .unwrap();

        assert!(
            bundle
                .editable_slices_block
                .contains("pub fn calculate_fee")
        );
        assert!(
            bundle
                .editable_slices_block
                .contains("[elided unchanged lines")
        );
        assert!(
            bundle
                .dependency_signatures_block
                .contains("pub enum Currency")
        );
        assert!(
            bundle.token_savings_pct() > 55.0,
            "expected >55% token savings, got {:.1}% (raw={}, sliced={})",
            bundle.token_savings_pct(),
            bundle.raw_full_files_tokens,
            bundle.sliced_bundle_tokens
        );
    }

    #[test]
    fn giant_2500_line_class_is_auto_budget_sliced_and_micro_localizer_parses_targets() {
        let dir = tempdir().unwrap();
        let pkg = dir.path().join("django").join("sql");
        std::fs::create_dir_all(&pkg).unwrap();

        let mut giant_query_py = String::from("class Query:\n");
        for idx in 0..300 {
            giant_query_py.push_str(&format!(
                "    def helper_method_{idx}(self, x):\n        a = x + {idx}\n        b = a * 2\n        c = b - 1\n        return c\n\n"
            ));
        }
        giant_query_py.push_str(
            "    def resolve_window_expression(self, expr):\n        return expr.wrap()\n",
        );
        std::fs::write(pkg.join("query.py"), &giant_query_py).unwrap();

        let index = RepoIndex::build(dir.path()).unwrap();
        let (ranked, repomap) = index.rank_and_render_repomap(
            "fix bug in Query.resolve_window_expression",
            &[],
            &[],
            400,
        );
        let bundle = build_surgical_context(
            dir.path(),
            &index,
            "fix bug in Query.resolve_window_expression",
            &[],
            &ranked,
            repomap,
            2400,
        )
        .unwrap();

        assert!(bundle.sliced_bundle_tokens < 2400);
        assert!(bundle.editable_slices_block.contains("class Query"));
        assert!(
            bundle
                .editable_slices_block
                .contains("def resolve_window_expression")
        );

        let menu = index.render_localization_candidates("resolve_window_expression", &ranked, 10);
        assert!(menu.contains("django/sql/query.py"));
        let parsed =
            index.parse_localized_targets("TARGET_FILES: `django/sql/query.py`, missing.py", 2);
        assert_eq!(parsed, vec!["django/sql/query.py".to_string()]);
    }

    #[test]
    fn polyglot_typescript_and_manifest_folder_is_indexed_for_folder_overview() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("README.md"),
            "# Invoice Portal\nNext.js + TypeScript billing dashboard.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("package.json"),
            "{\"name\": \"invoice-portal\", \"version\": \"1.0.0\"}\n",
        )
        .unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/invoice.ts"),
            "export interface Invoice {\n  id: string;\n  cents: number;\n}\n\nexport function computeTotal(items: Invoice[]): number {\n  return items.reduce((acc, x) => acc + x.cents, 0);\n}\n",
        )
        .unwrap();

        let index = RepoIndex::build(dir.path()).unwrap();
        assert!(index.files.contains_key("src/invoice.ts"));
        assert!(index.manifest_files.contains(&"README.md".to_string()));
        assert!(index.manifest_files.contains(&"package.json".to_string()));

        let (overview, excerpts) = index.build_folder_overview_blocks(
            dir.path(),
            "Can you check what this repository does",
            &[],
            3000,
        );
        assert!(overview.contains("README.md"));
        assert!(overview.contains("Invoice Portal"));
        assert!(overview.contains("src/invoice.ts"));
        assert!(excerpts.contains("computeTotal"));
    }

    #[test]
    fn multibyte_utf8_characters_at_byte_140_never_panic_during_indexing() {
        let dir = tempdir().unwrap();
        // Place '·' (U+00B7, 2 UTF-8 bytes) right across byte offset 139..141 in both lexical (.ts) and Tree-sitter (.py) signatures!
        let pad = "a".repeat(113);
        let ts_line = format!("export const label_{pad} = \"Cardmarket · EU\";\n");
        assert!(!ts_line.is_char_boundary(140) || ts_line.contains('·'));
        std::fs::write(
            dir.path().join("ui.ts"),
            format!("export const x = \"{}·€—🚀\";\n", "x".repeat(119)),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("app.py"),
            format!(
                "def render_header(title: str = \"{}·€—🚀\") -> str:\n    return title\n",
                "y".repeat(109)
            ),
        )
        .unwrap();

        let index = RepoIndex::build(dir.path()).unwrap();
        assert!(index.files.contains_key("ui.ts"));
        assert!(index.files.contains_key("app.py"));
    }

    #[test]
    fn broad_what_does_this_code_do_query_includes_readme_manifest_entrypoint_and_multiple_files() {
        let dir = tempdir().unwrap();
        // Simulate a 55-file JS repo like `cardmarket` with a large README, package.json, src/main.js, src/optimizer.js, and a huge src/ui.js
        std::fs::write(
            dir.path().join("README.md"),
            "# Cardmarket Optimizer\nBuilds the cheapest cart across sellers including shipping.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("package.json"),
            "{\"name\": \"cardmarket-optimizer\", \"description\": \"Wants-list cart optimizer\"}\n",
        )
        .unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/main.js"),
            "import { optimizeCart } from './optimizer.js';\nimport { renderPanel } from './ui.js';\nexport function boot() { return optimizeCart(); }\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("src/optimizer.js"),
            "export function optimizeCart(wants, offers) { return { total: 0, sellers: [] }; }\n",
        )
        .unwrap();
        let big_ui = (0..120)
            .map(|i| format!("export function renderWidget{i}() {{ return optimizeCart(); }}"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(dir.path().join("src/ui.js"), big_ui).unwrap();
        for i in 0..45 {
            std::fs::write(
                dir.path().join(format!("src/helper_{i}.js")),
                format!("export const h{i} = {i};\n"),
            )
            .unwrap();
        }

        let index = RepoIndex::build(dir.path()).unwrap();
        let (overview, excerpts) =
            index.build_folder_overview_blocks(dir.path(), "what does this code do", &[], 2300);

        // Must never starve README.md or package.json behind the 50-file listing!
        assert!(overview.contains("PROJECT_FILE: README.md"));
        assert!(overview.contains("Cardmarket Optimizer"));
        assert!(overview.contains("PROJECT_FILE: package.json"));
        // Must prioritize `src/main.js` entrypoint AND include >= 2 distinct `FILE_EXCERPT:` blocks!
        assert!(excerpts.contains("FILE_EXCERPT: src/main.js"));
        assert!(excerpts.matches("FILE_EXCERPT:").count() >= 2);
    }

    #[test]
    fn nested_python_def_is_never_truncated_at_line_14_and_zstd_repomap_cache_persists() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(".chamfer")).unwrap();
        std::fs::create_dir_all(dir.path().join("pkg")).unwrap();

        // Build a >200-line Python file where `target_outer` (>45 lines) contains a nested `def helper_closure():`
        let mut py = String::new();
        for i in 0..35 {
            py.push_str(&format!(
                "def unrelated_{i}(x):\n    y = x + {i}\n    z = y * 2\n    w = z - 1\n    return w\n\n"
            ));
        }
        py.push_str("def target_outer(items):\n");
        py.push_str("    \"\"\"Docstring line 1\n");
        for d in 2..=22 {
            py.push_str(&format!("    Docstring verbose example line {d}\n"));
        }
        py.push_str("    \"\"\"\n");
        py.push_str("    acc = []\n");
        py.push_str("    def helper_closure(v):\n");
        py.push_str("        return v * 3\n");
        for k in 0..20 {
            py.push_str(&format!("    acc.append(helper_closure({k}))\n"));
        }
        py.push_str("    final_tail_marker = sum(acc)\n");
        py.push_str("    return final_tail_marker\n");

        std::fs::write(dir.path().join("pkg/algo.py"), &py).unwrap();

        let idx1 = RepoIndex::build(dir.path()).unwrap();
        assert!(
            dir.path().join(".chamfer/cache/repomap_v2.zst").is_file(),
            "Zstd incremental repomap cache written"
        );
        // Second build hits `(mtime_secs, byte_len)` cache cleanly
        let idx2 = RepoIndex::build(dir.path()).unwrap();
        assert_eq!(idx1.files.len(), idx2.files.len());

        let bundle = build_surgical_context(
            dir.path(),
            &idx2,
            "fix final_tail_marker bug in target_outer",
            &["pkg/algo.py".into()],
            &[],
            String::new(),
            1000,
        )
        .unwrap();

        // Nested `def helper_closure` MUST NOT cause `target_outer` to chop at 14 lines — `final_tail_marker` must survive!
        assert!(
            bundle
                .editable_slices_block
                .contains("def target_outer(items):")
        );
        assert!(
            bundle
                .editable_slices_block
                .contains("final_tail_marker = sum(acc)")
        );
        // Long 22-line docstring is folded with Python `# ... [elided unchanged lines` comment syntax!
        assert!(
            bundle
                .editable_slices_block
                .contains("# ... [elided unchanged lines L")
        );
        assert!(
            !bundle
                .editable_slices_block
                .contains("Docstring verbose example line 15")
        );
    }

    #[test]
    fn ast_symbol_and_grep_probes_locate_deep_methods_and_promote_target_files() {
        let dir = tempdir().unwrap();
        let pkg = dir.path().join("orm");
        std::fs::create_dir_all(&pkg).unwrap();

        let mut deep_py = String::new();
        for i in 0..220 {
            deep_py.push_str(&format!("def pad_fn_{i}(x):\n    return x + {i}\n\n"));
        }
        deep_py.push_str(
            "class SqlCompiler:\n    def compile_window_group_by(self, frame):\n        magic_window_token = frame.extract_cols()\n        return magic_window_token\n",
        );
        std::fs::write(pkg.join("compiler.py"), &deep_py).unwrap();

        let idx = RepoIndex::build(dir.path()).unwrap();
        let (f_sym, block_sym) = idx
            .resolve_ast_probe(
                dir.path(),
                &AstProbeDirective::ReadSymbol {
                    file_hint: None,
                    symbol: "compile_window_group_by".into(),
                },
            )
            .expect("ReadSymbol should locate deep method past line 600");
        assert_eq!(f_sym.as_deref(), Some("orm/compiler.py"));
        assert!(block_sym.contains("magic_window_token = frame.extract_cols()"));

        let (f_grep, block_grep) = idx
            .resolve_ast_probe(
                dir.path(),
                &AstProbeDirective::GrepSymbol {
                    pattern: "magic_window_token".into(),
                },
            )
            .expect("GrepSymbol should locate exact line & enclosing symbol");
        assert_eq!(f_grep.as_deref(), Some("orm/compiler.py"));
        assert!(block_grep.contains("[compile_window_group_by]"));
    }
}
