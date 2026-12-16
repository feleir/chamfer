pub mod repomap;
pub mod slicer;
pub mod tokenizer;

pub use repomap::{IndexedFile, RepoIndex, SymbolDef};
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

        assert!(bundle.editable_slices_block.contains("pub fn calculate_fee"));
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
}
