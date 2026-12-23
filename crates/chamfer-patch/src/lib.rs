pub mod formats;
pub mod syntax;

pub use formats::{
    AppliedPatchSet, ContextProbeSpec, DiffLine, FileEditOperation, UnifiedPatchHunk,
    apply_operation_to_buffer, commit_patch_set_to_disk, has_unclosed_edit_block,
    parse_anchored_udiff, parse_context_probe_directives, parse_edits,
    parse_need_context_directives, parse_search_replace, parse_unified_diff_hunks,
    parse_whole_file, salvage_completed_whole_files, stage_operations_on_worktree,
    stage_selected_unified_hunks, stitch_continuation_chunk, system_contract_for,
    system_contract_for_turn,
};
pub use syntax::{
    AstFunctionSpan, StaticCodeMetrics, SyntaxDiagnostic, ast_normalized_fingerprint,
    compute_static_code_metrics, extract_public_interface_signatures, find_ast_function_spans,
    graft_missing_rust_skeleton_methods, validate_file_syntax, verify_public_signatures_preserved,
};

#[cfg(test)]
mod tests {
    use super::*;
    use chamfer_core::EditFormatKind;
    use proptest::prelude::*;

    #[test]
    fn system_contracts_respect_zero_bloat_word_ceiling() {
        for fmt in [
            EditFormatKind::SearchReplace,
            EditFormatKind::AnchoredUdiff,
            EditFormatKind::WholeFile,
        ] {
            let prompt = system_contract_for(fmt);
            let words = prompt.split_whitespace().count();
            assert!(
                words <= 85,
                "system contract for {fmt} grew too large ({words} words)"
            );
            assert!(!prompt.contains("\"properties\""));
        }
    }

    #[test]
    fn fuzzy_indentation_search_replace_preserves_target_indent() {
        let existing = "impl Calculator {\n    pub fn compute(&self, x: i32) -> i32 {\n        let y = x + 1;\n        y\n    }\n}\n";
        // LLM emitted SEARCH/REPLACE shifted left by 4 spaces!
        let llm_out = r#"src/calc.rs
<<<<<<< SEARCH
pub fn compute(&self, x: i32) -> i32 {
    let y = x + 1;
    y
}
=======
pub fn compute(&self, x: i32) -> i32 {
    let y = x.saturating_add(2);
    y * 2
}
>>>>>>> REPLACE
"#;
        let ops = parse_edits(llm_out, EditFormatKind::SearchReplace, None).unwrap();
        assert_eq!(ops.len(), 1);
        let patched = apply_operation_to_buffer(Some(existing), &ops[0]).unwrap();
        assert!(patched.contains("    pub fn compute(&self, x: i32) -> i32 {"));
        assert!(patched.contains("        let y = x.saturating_add(2);"));
        assert!(validate_file_syntax("src/calc.rs", &patched).is_empty());
    }

    #[test]
    fn anchored_udiff_ignores_drifted_line_numbers() {
        let existing = "fn a() {}\nfn b() {\n    println!(\"old\");\n}\nfn c() {}\n";
        // Line numbers @@ -99,3 +99,3 @@ are completely wrong, as LLMs often emit,
        // but context anchoring still applies cleanly!
        let udiff = "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -99,3 +99,3 @@\n fn b() {\n-    println!(\"old\");\n+    println!(\"new\");\n }\n";
        let ops = parse_edits(udiff, EditFormatKind::AnchoredUdiff, None).unwrap();
        let patched = apply_operation_to_buffer(Some(existing), &ops[0]).unwrap();
        assert!(patched.contains("println!(\"new\");"));
        assert!(validate_file_syntax("src/lib.rs", &patched).is_empty());
    }

    #[test]
    fn treesitter_syntax_gate_catches_broken_rust_and_python() {
        let broken_rs = "pub fn broken(x: i32) -> i32 {\n    x + 1\n"; // missing `}`
        let diags_rs = validate_file_syntax("src/main.rs", broken_rs);
        assert!(!diags_rs.is_empty());

        let valid_py = "def greet(name: str) -> str:\n    return f'hello {name}'\n";
        assert!(validate_file_syntax("app.py", valid_py).is_empty());

        let broken_py = "def greet(name: str)\n    return name\n"; // missing `:`
        assert!(!validate_file_syntax("app.py", broken_py).is_empty());
    }

    #[test]
    fn interface_signature_guard_catches_option_wrapping_in_zero_ms() {
        let starter = "pub fn leftpad(s: &str, pad: &str, min_len: usize, dst: &mut [u8]) -> usize {\n    unimplemented!()\n}\n";
        let sigs = extract_public_interface_signatures("src/leftpad.rs", starter);
        assert_eq!(sigs.len(), 1);

        // Valid implementation (even adding local `mut min_len: usize`) -> 0 violations!
        let valid = "pub fn leftpad(s: &str, pad: &str, mut min_len: usize, dst: &mut [u8]) -> usize {\n    min_len += 0;\n    s.len().min(dst.len())\n}\n";
        assert!(verify_public_signatures_preserved("src/leftpad.rs", &sigs, valid).is_empty());

        // Invalid signature mutation (`s: &str` -> `s: Option<&str>`) -> caught immediately in 0 ms!
        let mutated = "pub fn leftpad(s: Option<&str>, pad: &str, min_len: usize, dst: &mut [u8]) -> usize {\n    0\n}\n";
        let errs = verify_public_signatures_preserved("src/leftpad.rs", &sigs, mutated);
        assert_eq!(errs.len(), 1);
        assert!(errs[0].contains("altered public signature"));
    }

    #[test]
    fn fenced_bare_conflict_markers_parse_as_search_replace_and_never_pollute_whole_file() {
        let fenced_sr = "```python beer_song.py\n<<<<<<<\ndef recite():\n    return []\n=======\ndef recite():\n    return ['ok']\n>>>>>>>\n```\n";
        let ops = parse_edits(
            fenced_sr,
            EditFormatKind::SearchReplace,
            Some("beer_song.py"),
        )
        .unwrap();
        assert_eq!(ops.len(), 1);
        assert!(matches!(ops[0], FileEditOperation::SearchReplace { .. }));

        // Truncated conflict block missing `<<<<<<<` must NEVER be swallowed as raw WholeFile code!
        let malformed = "```python\n=======\ndef recite():\n    pass\n>>>>>>> REPLACE\n```\n";
        assert!(
            parse_edits(
                malformed,
                EditFormatKind::SearchReplace,
                Some("beer_song.py")
            )
            .is_err()
        );
    }

    #[test]
    fn elision_marker_aware_search_replace_preserves_elided_middle_lines() {
        let full_file = "class BigService:\n    def helper_a(self):\n        return 1\n\n    def hidden_middle(self):\n        return 999\n\n    def target_method(self, x):\n        return x\n";
        let llm_out = r#"src/service.py
<<<<<<< SEARCH
class BigService:
// ... [elided unchanged lines L2-L7] ...
    def target_method(self, x):
        return x
=======
class BigService:
// ... [elided unchanged lines L2-L7] ...
    def target_method(self, x):
        return x + 42
>>>>>>> REPLACE
"#;
        let ops = parse_edits(llm_out, EditFormatKind::SearchReplace, None).unwrap();
        let patched = apply_operation_to_buffer(Some(full_file), &ops[0]).unwrap();
        assert!(patched.contains("def hidden_middle(self):\n        return 999"));
        assert!(patched.contains("return x + 42"));

        // Single-hunk EOF-closed `<<<<<<< SEARCH ... =======` (omitting trailing `>>>>>>> REPLACE`) also parses cleanly!
        let eof_closed = "src/service.py\n<<<<<<< SEARCH\n    def target_method(self, x):\n        return x\n=======\n    def target_method(self, x):\n        return x * 10";
        let ops_eof = parse_edits(eof_closed, EditFormatKind::SearchReplace, None).unwrap();
        let patched_eof = apply_operation_to_buffer(Some(full_file), &ops_eof[0]).unwrap();
        assert!(patched_eof.contains("return x * 10"));
    }

    #[test]
    fn blank_comment_fuzzy_matching_per_hunk_staging_and_crust_skeleton_grafting() {
        // 1) Tier 3.5 blank/comment-insensitive projection & 4-char markers
        let src = "pub fn compute_total(items: &[i64]) -> i64 {\n    // original comment skipped by model\n    let mut sum = 0;\n\n    for x in items {\n        sum += *x;\n    }\n    sum\n}\n";
        let llm_patch = "src/math.rs\n<<<< SEARCH\npub fn compute_total(items: &[i64]) -> i64 {\n    let mut sum = 0;\n    for x in items {\n        sum += *x;\n    }\n    sum\n}\n====\npub fn compute_total(items: &[i64]) -> i64 {\n    items.iter().copied().sum()\n}\n>>>> REPLACE\n";
        let ops = parse_edits(llm_patch, EditFormatKind::SearchReplace, None).unwrap();
        let out = apply_operation_to_buffer(Some(src), &ops[0]).unwrap();
        assert!(out.contains("items.iter().copied().sum()"));

        // 2) Per-hunk unified diff parsing and selective staging (`[Space]` partial hunk apply)
        let dir = tempfile::tempdir().unwrap();
        let orig_multi = "fn alpha() -> i32 {\n    1\n}\n\nfn middle() {\n    let _ = 0;\n    let _ = 1;\n    let _ = 2;\n    let _ = 3;\n    let _ = 4;\n}\n\nfn beta() -> i32 {\n    2\n}\n";
        std::fs::write(dir.path().join("lib.rs"), orig_multi).unwrap();
        let full_ops = vec![
            FileEditOperation::SearchReplace {
                file_path: "lib.rs".into(),
                search: "fn alpha() -> i32 {\n    1\n}".into(),
                replace: "fn alpha() -> i32 {\n    10\n}".into(),
            },
            FileEditOperation::SearchReplace {
                file_path: "lib.rs".into(),
                search: "fn beta() -> i32 {\n    2\n}".into(),
                replace: "fn beta() -> i32 {\n    20\n}".into(),
            },
        ];
        let staged = stage_operations_on_worktree(dir.path(), &full_ops).unwrap();
        let hunks = parse_unified_diff_hunks(&staged.unified_diff);
        assert_eq!(hunks.len(), 2);
        // Stage ONLY hunk 1 (`beta` -> 20), skipping hunk 0 (`alpha` stays 1)!
        let (partial, unselected_diff) =
            stage_selected_unified_hunks(dir.path(), &hunks, &[1]).unwrap();
        let updated_lib = &partial["lib.rs"];
        assert!(updated_lib.contains("fn alpha() -> i32 {\n    1\n}"));
        assert!(updated_lib.contains("fn beta() -> i32 {\n    20\n}"));
        assert!(unselected_diff.contains("+    10"));

        // 3) CRUST-Bench missing skeleton method AST grafting
        let skeleton = "pub fn a() -> i32 {\n    unimplemented!()\n}\n\npub fn b() -> i32 {\n    unimplemented!()\n}\n";
        let partial_cand = "pub fn a() -> i32 {\n    42\n}\n";
        let grafted = graft_missing_rust_skeleton_methods("src/lib.rs", skeleton, partial_cand)
            .expect("missing skeleton fn b grafted");
        assert!(grafted.contains("pub fn a() -> i32 {\n    42\n}"));
        assert!(grafted.contains("pub fn b() -> i32"));
    }

    #[test]
    fn python_folded_docstring_bridge_preserves_full_docstring_and_multi_hunk_rescue() {
        let mut disk_py = String::from(
            "class Ring:\n    def simplify_elem(self, x):\n        \"\"\"Doc line 1\n",
        );
        for i in 2..=22 {
            disk_py.push_str(&format!("        Doc line {i}\n"));
        }
        disk_py.push_str(
            "        \"\"\"\n        if x == 0:\n            return 0\n        return x\n",
        );

        // Pattern A: Model omitted the docstring completely between `def ...:` and `if x == 0:`
        let omitted_doc_patch = "sympy/rings.py\n<<<<<<< SEARCH\n    def simplify_elem(self, x):\n        if x == 0:\n            return 0\n=======\n    def simplify_elem(self, x):\n        if x <= 0:\n            return 0\n>>>>>>> REPLACE\n";
        let ops_a = parse_edits(omitted_doc_patch, EditFormatKind::SearchReplace, None).unwrap();
        let out_a = apply_operation_to_buffer(Some(&disk_py), &ops_a[0]).unwrap();
        assert!(out_a.contains("if x <= 0:"));
        assert!(
            out_a.contains("Doc line 18"),
            "original 22-line docstring preserved!"
        );

        // Pattern B: Model copied only the 2 visible preview lines of the folded docstring (dropping `# ... [elided]`)
        let abridged_doc_patch = "sympy/rings.py\n<<<<<<< SEARCH\n    def simplify_elem(self, x):\n        \"\"\"Doc line 1\n        Doc line 2\n        \"\"\"\n        if x == 0:\n            return 0\n=======\n    def simplify_elem(self, x):\n        \"\"\"Doc line 1\n        Doc line 2\n        \"\"\"\n        if x is None or x == 0:\n            return 0\n>>>>>>> REPLACE\n";
        let ops_b = parse_edits(abridged_doc_patch, EditFormatKind::SearchReplace, None).unwrap();
        let out_b = apply_operation_to_buffer(Some(&disk_py), &ops_b[0]).unwrap();
        assert!(out_b.contains("if x is None or x == 0:"));
        assert!(
            out_b.contains("Doc line 20"),
            "original 22-line docstring preserved!"
        );

        // Multi-hunk partial valid-hunk rescue when 1 valid hunk + 1 stale-anchor hunk are emitted
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("rings.py"), &disk_py).unwrap();
        let multi_ops = vec![
            FileEditOperation::SearchReplace {
                file_path: "rings.py".into(),
                search: "        if x == 0:\n            return 0".into(),
                replace: "        if x == 0:\n            return 1".into(),
            },
            FileEditOperation::SearchReplace {
                file_path: "rings.py".into(),
                search: "        nonexistent_anchor_line = 999".into(),
                replace: "        nonexistent_anchor_line = 0".into(),
            },
        ];
        let rescued = stage_operations_on_worktree(dir.path(), &multi_ops).unwrap();
        assert!(rescued.modified_files["rings.py"].contains("return 1"));
    }

    #[test]
    fn tier39_treesitter_ast_symbol_replacement_rescues_drifted_methods_and_blocks_partial_truncation()
     {
        let mut big_py = String::from(
            "class Expr:\n    def keep_before(self):\n        return 7\n\n    def _eval_power(self, expt):\n        \"\"\"Doc line 1\n",
        );
        for i in 2..=18 {
            big_py.push_str(&format!("        Doc line {i}\n"));
        }
        big_py.push_str(
            "        \"\"\"\n        base = self.base\n        old_mid_1 = base + 1\n        old_mid_2 = old_mid_1 * 2\n        old_mid_3 = old_mid_2 - 3\n        return old_mid_3\n\n    def keep_after(self):\n        return 9\n",
        );

        // SEARCH misquoted/omitted middle lines & docstring (so Tiers 1..3.8 miss), while replacing the full method
        let py_patch = "sympy/core/power.py\n<<<<<<< SEARCH\n    def _eval_power(self, expt):\n        base = self.base\n        drifted_line = 999\n        return old_mid_3\n=======\n    def _eval_power(self, expt):\n        if expt == 0:\n            return 1\n        return self.base ** expt\n>>>>>>> REPLACE\n";
        let ops = parse_edits(py_patch, EditFormatKind::SearchReplace, None).unwrap();
        let patched_py = apply_operation_to_buffer(Some(&big_py), &ops[0]).unwrap();
        assert!(patched_py.contains("if expt == 0:"));
        assert!(patched_py.contains("Doc line 16"));
        assert!(patched_py.contains("def keep_before(self):"));
        assert!(patched_py.contains("def keep_after(self):"));

        // Safety gate: a partial 2-line prefix SEARCH with drifted 2nd line MUST NOT truncate the bottom of `_eval_power`!
        let partial_bad = "sympy/core/power.py\n<<<<<<< SEARCH\n    def _eval_power(self, expt):\n        totally_wrong_first_line = 123\n=======\n    def _eval_power(self, expt):\n        totally_wrong_first_line = 456\n>>>>>>> REPLACE\n";
        let bad_ops = parse_edits(partial_bad, EditFormatKind::SearchReplace, None).unwrap();
        assert!(apply_operation_to_buffer(Some(&big_py), &bad_ops[0]).is_err());

        // Rust impl method symbol replacement with drifted middle lines
        let rs_src = "struct Engine;\n\nimpl Engine {\n    pub fn helper(&self) -> i32 {\n        1\n    }\n\n    pub fn transform(&self, x: i32) -> i32 {\n        let a = x + 1;\n        let b = a * 3;\n        let c = b - 5;\n        c\n    }\n}\n";
        let rs_patch = "src/engine.rs\n<<<<<<< SEARCH\n    pub fn transform(&self, x: i32) -> i32 {\n        let drifted = 12345;\n        c\n    }\n=======\n    pub fn transform(&self, x: i32) -> i32 {\n        x.saturating_mul(4)\n    }\n>>>>>>> REPLACE\n";
        let rs_ops = parse_edits(rs_patch, EditFormatKind::SearchReplace, None).unwrap();
        let patched_rs = apply_operation_to_buffer(Some(rs_src), &rs_ops[0]).unwrap();
        assert!(patched_rs.contains("x.saturating_mul(4)"));
        assert!(patched_rs.contains("pub fn helper(&self) -> i32"));
    }

    proptest! {
        #[test]
        fn exact_search_replace_roundtrip(
            prefix in "[a-zA-Z0-9_ ]{1,30}",
            target in "[a-zA-Z0-9_]{3,20}",
            replacement in "[a-zA-Z0-9_]{3,20}",
            suffix in "[a-zA-Z0-9_ ]{1,30}",
        ) {
            let doc = format!("{prefix}\nfn target_fn() {{ let v = \"{target}\"; }}\n{suffix}\n");
            let op = FileEditOperation::SearchReplace {
                file_path: "src/prop.rs".into(),
                search: format!("fn target_fn() {{ let v = \"{target}\"; }}"),
                replace: format!("fn target_fn() {{ let v = \"{replacement}\"; }}"),
            };
            let updated = apply_operation_to_buffer(Some(&doc), &op).unwrap();
            prop_assert!(updated.contains(&replacement));
        }
    }
}
