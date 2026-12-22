pub mod combiner;
pub mod forge;
pub mod worktree;

pub use combiner::{
    CombineOutcome, CombineTier, UnresolvedConflict, ast_three_way_merge, combine_agent_worktrees,
    try_tier2_structural_merge,
};
pub use forge::{
    CustomCliForge, CustomForgeConfig, GitHubForge, GitLabForge, detect_remote_forge,
    format_token_receipt_markdown,
};
pub use worktree::{WorktreeDiff, WorktreeHandle, WorktreeManager};

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use tempfile::tempdir;

    fn init_temp_git_repo() -> tempfile::TempDir {
        let dir = tempdir().unwrap();
        for args in [
            vec!["init", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@local"],
        ] {
            Command::new("git")
                .args(&args)
                .current_dir(dir.path())
                .output()
                .unwrap();
        }
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn base_fn() -> i32 {\n    1\n}\n",
        )
        .unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "initial"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        dir
    }

    #[test]
    fn worktree_isolation_and_tier2_ast_three_way_merge_resolves_same_line_additions() {
        let repo_dir = init_temp_git_repo();
        let mgr = WorktreeManager::discover(repo_dir.path(), None).unwrap();
        let base_sha = mgr.head_commit_sha().unwrap();

        // Spawn two parallel subagent worktrees editing the EXACT same end-of-file lines of `src/lib.rs`!
        // Standard line-based `git merge` ALWAYS fails with a conflict here,
        // while Chamfer's Tier-2 Tree-sitter AST merger resolves it cleanly with 0 LLM tokens!
        let wt_a = mgr
            .create_worktree("sess1", "coder-a", Some(&base_sha))
            .unwrap();
        let wt_b = mgr
            .create_worktree("sess1", "coder-b", Some(&base_sha))
            .unwrap();

        std::fs::write(
            wt_a.path.join("src/lib.rs"),
            "pub fn base_fn() -> i32 {\n    1\n}\n\npub fn alpha_feature() -> &'static str {\n    \"alpha\"\n}\n",
        )
        .unwrap();
        std::fs::write(
            wt_b.path.join("src/lib.rs"),
            "pub fn base_fn() -> i32 {\n    1\n}\n\npub fn beta_feature() -> &'static str {\n    \"beta\"\n}\n",
        )
        .unwrap();

        // Main working tree remains completely untouched!
        let main_lib = std::fs::read_to_string(repo_dir.path().join("src/lib.rs")).unwrap();
        assert!(!main_lib.contains("alpha_feature"));
        assert!(!main_lib.contains("beta_feature"));

        // Combine both subagent worktrees!
        let outcome =
            combine_agent_worktrees(&mgr, "sess1", &base_sha, &[wt_a.clone(), wt_b.clone()])
                .unwrap();
        assert_eq!(outcome.tier_used, CombineTier::Tier2AstStructural);
        assert!(outcome.unresolved_conflicts.is_empty());

        let combined_lib =
            std::fs::read_to_string(outcome.integration_handle.path.join("src/lib.rs")).unwrap();
        assert!(combined_lib.contains("pub fn base_fn()"));
        assert!(combined_lib.contains("pub fn alpha_feature()"));
        assert!(combined_lib.contains("pub fn beta_feature()"));

        // Apply combined result to main repo and verify human correction diff detection
        mgr.apply_worktree_to_repo(&outcome.integration_handle)
            .unwrap();
        assert!(
            mgr.compute_human_correction_diff(&outcome.integration_handle, &["src/lib.rs".into()])
                .unwrap()
                .is_none()
        );
        // Simulate human developer tweaking 1 line after applying
        std::fs::write(
            repo_dir.path().join("src/lib.rs"),
            combined_lib.replace("\"beta\"", "\"beta_v2\""),
        )
        .unwrap();
        let human_diff = mgr
            .compute_human_correction_diff(&outcome.integration_handle, &["src/lib.rs".into()])
            .unwrap()
            .expect("human diff captured");
        assert!(human_diff.contains("beta_v2"));
    }

    #[test]
    fn open_or_create_worktree_with_reuse_preserves_prior_window_edits() {
        let repo_dir = init_temp_git_repo();
        let mgr = WorktreeManager::discover(repo_dir.path(), None).unwrap();

        let wt1 = mgr
            .open_or_create_worktree("sess-reuse", "task-1", None, false)
            .unwrap();
        std::fs::write(
            wt1.path.join("src/lib.rs"),
            "pub fn base_fn() -> i32 {\n    42\n}\n",
        )
        .unwrap();

        // Reopening with `reuse_existing: true` (when the user clicks `task-1` and sends a follow-up prompt)
        // must preserve the existing modified file in `task-1`'s worktree!
        let wt2 = mgr
            .open_or_create_worktree("sess-reuse", "task-1", None, true)
            .unwrap();
        assert_eq!(wt1.path, wt2.path);
        let preserved = std::fs::read_to_string(wt2.path.join("src/lib.rs")).unwrap();
        assert!(preserved.contains("42"));
    }

    #[test]
    fn recursive_impl_member_ast_merge_and_partial_hunk_apply_with_implicit_human_capture() {
        let repo_dir = init_temp_git_repo();
        std::fs::write(
            repo_dir.path().join("src/lib.rs"),
            "pub struct Engine;\n\nimpl Engine {\n    pub fn existing(&self) -> i32 {\n        1\n    }\n}\n",
        )
        .unwrap();
        std::process::Command::new("git")
            .args(["add", "-A"])
            .current_dir(repo_dir.path())
            .status()
            .unwrap();
        std::process::Command::new("git")
            .args(["commit", "-m", "engine impl"])
            .current_dir(repo_dir.path())
            .status()
            .unwrap();

        let mgr = WorktreeManager::discover(repo_dir.path(), None).unwrap();
        let base_sha = mgr.head_commit_sha().unwrap();

        // Both subagents touch the EXACT SAME `impl Engine` block simultaneously!
        let wt_a = mgr.create_worktree("sess-impl", "sub-a", None).unwrap();
        std::fs::write(
            wt_a.path.join("src/lib.rs"),
            "pub struct Engine;\n\nimpl Engine {\n    pub fn existing(&self) -> i32 {\n        1\n    }\n\n    pub fn method_a(&self) -> i32 {\n        10\n    }\n}\n",
        )
        .unwrap();

        let wt_b = mgr.create_worktree("sess-impl", "sub-b", None).unwrap();
        std::fs::write(
            wt_b.path.join("src/lib.rs"),
            "pub struct Engine;\n\nimpl Engine {\n    pub fn existing(&self) -> i32 {\n        1\n    }\n\n    pub fn method_b(&self) -> i32 {\n        20\n    }\n}\n",
        )
        .unwrap();

        let outcome = combine_agent_worktrees(&mgr, "sess-impl", &base_sha, &[wt_a, wt_b]).unwrap();
        assert_eq!(outcome.tier_used, CombineTier::Tier2AstStructural);
        assert!(outcome.unresolved_conflicts.is_empty());
        let merged =
            std::fs::read_to_string(outcome.integration_handle.path.join("src/lib.rs")).unwrap();
        assert!(merged.contains("pub fn method_a"));
        assert!(merged.contains("pub fn method_b"));

        // Verify implicit human post-apply feedback capture into LedgerStore!
        let ledger = chamfer_core::LedgerStore::open_in_repo(repo_dir.path()).unwrap();
        ledger
            .record_episode(&chamfer_core::EpisodeRecord {
                id: "ep-human-1".into(),
                session_id: "sess-impl".into(),
                task_summary: "Add engine methods".into(),
                base_commit: base_sha,
                model: "vllm/qwen".into(),
                edit_format: chamfer_core::EditFormatKind::SearchReplace,
                prompt_files: vec!["src/lib.rs".into()],
                modified_files: vec!["src/lib.rs".into()],
                retry_count: 0,
                syntax_errors: 0,
                ut_passed: true,
                total_tokens: 460,
                agent_diff: String::new(),
                user_correction_diff: None,
                consolidated: false,
                created_at: "2026-12-20T12:00:00Z".into(),
            })
            .unwrap();
        mgr.apply_worktree_with_backup(&outcome.integration_handle)
            .unwrap();
        ledger
            .record_applied_episode_snapshot("ep-human-1", &[("src/lib.rs".into(), merged.clone())])
            .unwrap();
        // Developer edits `20` -> `200` on disk in their IDE
        std::fs::write(
            repo_dir.path().join("src/lib.rs"),
            merged.replace("20", "200"),
        )
        .unwrap();
        let captured = mgr.capture_implicit_human_corrections(&ledger).unwrap();
        assert_eq!(captured, 1);
        let unconsolidated = ledger.list_unconsolidated_episodes(10).unwrap();
        assert!(
            unconsolidated[0]
                .user_correction_diff
                .as_deref()
                .unwrap_or("")
                .contains("+        200")
        );
    }

    #[test]
    fn committed_worktree_snapshot_applies_to_working_folder_even_with_head_base_and_syncs_dirty_edits()
     {
        let repo_dir = init_temp_git_repo();
        let mgr = WorktreeManager::discover(repo_dir.path(), None).unwrap();
        let wt = mgr
            .open_or_create_worktree("ws-live", "main", None, false)
            .unwrap();
        std::fs::write(
            wt.path.join("src/lib.rs"),
            "pub fn base_fn() -> i32 {\n    777\n}\n",
        )
        .unwrap();
        // Pipeline commits snapshot inside worktree (moving worktree HEAD forward!)
        mgr.commit_worktree_snapshot(&wt, "verified edit").unwrap();

        // Regression test for `base_commit: "HEAD"` auto-apply bug: must STILL apply `777` onto `repo_root`!
        let handle_with_head = WorktreeHandle {
            base_commit: "HEAD".into(),
            ..wt.clone()
        };
        let (applied, _backups) = mgr.apply_worktree_with_backup(&handle_with_head).unwrap();
        assert_eq!(applied, vec!["src/lib.rs".to_string()]);
        let on_disk = std::fs::read_to_string(repo_dir.path().join("src/lib.rs")).unwrap();
        assert!(on_disk.contains("777"));

        // Follow-up new worktree must inherit uncommitted `777` from `repo_root` instead of reverting to old `1`!
        let wt_followup = mgr
            .open_or_create_worktree("ws-live", "subagent-1", None, false)
            .unwrap();
        let sub_disk = std::fs::read_to_string(wt_followup.path.join("src/lib.rs")).unwrap();
        assert!(sub_disk.contains("777"));
    }
}
