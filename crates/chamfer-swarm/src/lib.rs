pub mod autonomy;
pub mod bus;
pub mod funnel;
pub mod migration;
pub mod pipeline;
pub mod swarms;

pub use autonomy::{
    AutonomousExecutionOutcome, AutonomousSubagentPlan, PlannedSubagentSpec,
    SubagentExecutionSummary, format_interactive_plan_preview, is_greenfield_multi_file_app_goal,
    is_non_production_or_test_path, parse_planner_response, plan_autonomous_subagents,
    plan_greenfield_subagent_waves, run_autonomous_agent_or_subagents,
    should_evaluate_autonomous_subagents,
};
pub use bus::{CoordinatorBus, ReviewDecision, connect_ipc_client};
pub use migration::{
    MigrationOutcome, MigrationPlan, MigrationStep, StepTelemetry, auto_discover_migration_steps,
    contains_rust_unsafe_keyword, run_checkpointed_migration,
};
pub use pipeline::{
    AgentPipelineResult, AgentRunRequest, CascadeTier, ConversationTurnSummary,
    PromptExecutionKind, RuntimeDeps, build_conversation_turn_summary, classify_prompt_intent,
    default_modular_architecture_guidance, extract_locked_test_contract_summary,
    has_pending_unexecuted_plan, is_affirmative_confirmation, is_folder_inquiry_prompt,
    is_greenfield_scaffolding_goal, render_coder_task_with_conversation,
    reply_proposes_plan_or_asks_confirmation, run_single_agent_pipeline, starter_code_file_stats,
};
pub use swarms::{
    RaceContenderSummary, RaceSwarmOutcome, run_dag_swarm, run_race_swarm, run_spec_tdd_pipeline,
};

#[cfg(test)]
mod tests {
    use super::*;
    use chamfer_core::{ControlCommand, LedgerStore, SessionEvent};
    use chamfer_llm::{MockLlmProvider, PricingRegistry};
    use chamfer_sandbox::NativeOsSandbox;
    use chamfer_vcs::WorktreeManager;
    use std::process::Command;
    use std::sync::Arc;
    use tempfile::tempdir;

    #[tokio::test]
    async fn unix_socket_ipc_bus_streams_replay_and_live_events_to_popout_client() {
        let dir = tempdir().unwrap();
        let sock = dir.path().join("sess.sock");
        let bus = CoordinatorBus::new("sess-ipc", Some(sock.clone()));
        bus.start_unix_ipc_server().unwrap();

        bus.publish(SessionEvent::SessionStarted {
            session_id: "sess-ipc".into(),
            topology: "single".into(),
            repo_root: "/tmp/repo".into(),
        });

        let (mut rx, cmd_tx) = connect_ipc_client(&sock).await.unwrap();
        let first = rx.recv().await.expect("hydrated replay event");
        match first {
            SessionEvent::SessionStarted { session_id, .. } => assert_eq!(session_id, "sess-ipc"),
            other => panic!("unexpected event: {other:?}"),
        }

        cmd_tx
            .send(ControlCommand::SetBudget {
                agent_id: "coder-1".into(),
                max_tokens: 4096,
            })
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert_eq!(bus.effective_budget("coder-1", 8192), 4096);
    }

    #[tokio::test]
    async fn pipeline_recovers_via_stateless_repair_and_blocks_test_tampering() {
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
        std::fs::create_dir_all(dir.path().join("tests")).unwrap();
        std::fs::write(
            dir.path().join("src/math.py"),
            "def add(a: int, b: int) -> int:\n    return 0\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tests/test_math.py"),
            "from src.math import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        )
        .unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-tdd", None),
        };

        // Turn 0 emits broken syntax -> caught in 0ms by Tree-sitter without dirtying disk!
        // Turn 1 emits valid `a + b` -> passes sandboxed Python UT verification!
        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            "src/math.py\n<<<<<<< SEARCH\ndef add(a: int, b: int) -> int:\n    return 0\n=======\ndef add(a: int, b: int) -> int\n    return a + b\n>>>>>>> REPLACE\n".into(),
            "src/math.py\n<<<<<<< SEARCH\ndef add(a: int, b: int) -> int:\n    return 0\n=======\ndef add(a: int, b: int) -> int:\n    return a + b\n>>>>>>> REPLACE\n".into(),
        ]));

        let res = run_single_agent_pipeline(
            &deps,
            mock,
            AgentRunRequest {
                session_id: "sess-tdd".into(),
                agent_id: "coder-py".into(),
                model_spec: "mock/coder".into(),
                task_prompt: "Fix add(a, b) to return a + b".into(),
                explicit_files: vec!["src/math.py".into()],
                verify_enabled: true,
                verify_command_override: Some(
                    "python3 -c 'from src.math import add; assert add(2, 3) == 5'".into(),
                ),
                lock_tests: true,
                max_retries: 2,
                auto_apply_to_main: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(
            res.receipt.status, "passed",
            "verification diag: {:?}",
            res.receipt.verification
        );
        assert_eq!(res.receipt.retries_used, 1);
        let applied = std::fs::read_to_string(dir.path().join("src/math.py")).unwrap();
        assert!(applied.contains("return a + b"));
    }

    #[test]
    fn topological_migration_wave_discovery_orders_leaf_c_modules_first() {
        let dir = tempdir().unwrap();
        let legacy = dir.path().join("legacy_c");
        std::fs::create_dir_all(&legacy).unwrap();
        // `xml.c` depends on `vec.h`, while `vec.c` has 0 internal dependencies -> `vec` must migrate first!
        std::fs::write(
            legacy.join("vec.h"),
            "typedef struct Vec { int len; } Vec;\n",
        )
        .unwrap();
        std::fs::write(legacy.join("vec.c"), "#include \"vec.h\"\n").unwrap();
        std::fs::write(legacy.join("xml.h"), "#include \"vec.h\"\n").unwrap();
        std::fs::write(
            legacy.join("xml.c"),
            "#include \"xml.h\"\n#include \"vec.h\"\n",
        )
        .unwrap();

        let targets = vec!["src/xml.rs".to_string(), "src/vec.rs".to_string()];
        let steps = auto_discover_migration_steps(dir.path(), "legacy_c", &targets, "c").unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].target_file, "src/vec.rs");
        assert_eq!(steps[1].target_file, "src/xml.rs");
        assert!(steps[1].source_files.iter().any(|f| f.ends_with("vec.h")));

        let plan = MigrationPlan {
            migration_id: "test-mig".into(),
            source_language: "c".into(),
            target_language: "rust".into(),
            forbid_unsafe: true,
            locked_test_files: vec!["src/bin/tests.rs".into()],
            intermediate_verify_cmd: Some("cargo test --no-run --quiet".into()),
            final_verify_cmd: "cargo test --quiet".into(),
            steps,
        };
        plan.load_or_save_checkpoint(dir.path()).unwrap();
        let loaded = MigrationPlan::load_checkpoint(dir.path(), "test-mig")
            .unwrap()
            .expect("saved checkpoint");
        assert_eq!(loaded.steps.len(), 2);
        assert!(!contains_rust_unsafe_keyword(
            "// unsafe in comment only\npub fn ok() {}"
        ));
        assert!(contains_rust_unsafe_keyword(
            "pub fn bad() { unsafe { std::ptr::null::<u8>(); } }"
        ));
    }

    #[test]
    fn full_file_locked_test_contract_extractor_captures_late_imports_and_filters_large_repos() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("tests")).unwrap();
        let mut big_test = String::from("// header\n");
        for i in 0..135 {
            big_test.push_str(&format!("// filler comment line {i}\n"));
        }
        big_test.push_str("use go_counting::{Board, WHITE};\n");
        big_test
            .push_str("fn test_late_export() {\n    assert_eq!(Board::new().color(), WHITE);\n}\n");
        std::fs::write(dir.path().join("tests/go_counting.rs"), &big_test).unwrap();

        for idx in 0..5 {
            std::fs::write(
                dir.path().join(format!("tests/unrelated_{idx}.rs")),
                "#[test]\nfn noise() {}\n",
            )
            .unwrap();
        }

        let locked = vec![
            "tests/unrelated_0.rs".into(),
            "tests/unrelated_1.rs".into(),
            "tests/unrelated_2.rs".into(),
            "tests/unrelated_3.rs".into(),
            "tests/unrelated_4.rs".into(),
            "tests/go_counting.rs".into(),
        ];
        let editable = vec!["src/go_counting.rs".into()];
        let summary = extract_locked_test_contract_summary(dir.path(), &locked, &editable, false)
            .expect("matched go_counting test contract");
        assert!(
            summary.contains("use go_counting::{Board, WHITE};"),
            "late import after line 135 must be extracted: {summary}"
        );
        assert!(summary.contains("fn test_late_export()"));
        assert!(!summary.contains("unrelated_0"));
    }

    #[tokio::test]
    async fn separated_compile_repairs_and_monotonic_best_snapshot_rollback_prevent_regression() {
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
            dir.path().join("src/calc.rs"),
            "pub fn clamp_pos(x: i32) -> i32 {\n    0\n}\n",
        )
        .unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-rollback", None),
        };

        // Turn 0: Mutates `pub fn clamp_pos(x: i32)` -> `Option<i32>` -> caught in 0ms by InterfaceSignatureGuard
        //         (consumes 1 cheap compile/signature repair; `func_attempt` stays 0!).
        // Turn 1: Preserves signature and passes 2/3 assertions (`MARKER_BEST`) -> saved as best_snapshot (`func_attempt` -> 1).
        // Turn 2: Regresses to 0/3 assertions (`MARKER_REGRESSED`) -> rolled back to `MARKER_BEST` on disk!
        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            "FILE: src/calc.rs\n```\npub fn clamp_pos(x: Option<i32>) -> i32 {\n    x.unwrap_or(0)\n}\n```\n".into(),
            "FILE: src/calc.rs\n```\n// MARKER_BEST\npub fn clamp_pos(x: i32) -> i32 {\n    x.max(0)\n}\n```\n".into(),
            "FILE: src/calc.rs\n```\n// MARKER_REGRESSED\npub fn clamp_pos(x: i32) -> i32 {\n    -999\n}\n```\n".into(),
        ]));

        let verify_py = "python3 -c 's=open(\"src/calc.rs\").read(); \
            p = (2 if \"MARKER_BEST\" in s else 0); \
            f = (1 if \"MARKER_BEST\" in s else 3); \
            print(f\"test result: FAILED. {p} passed; {f} failed;\"); \
            raise SystemExit(1)'";

        let res = run_single_agent_pipeline(
            &deps,
            mock,
            AgentRunRequest {
                session_id: "sess-rollback".into(),
                agent_id: "coder-rs".into(),
                model_spec: "mock/coder".into(),
                task_prompt: "Implement clamp_pos".into(),
                spec: Some(chamfer_core::SpecContract {
                    id: "spec-clamp".into(),
                    title: "Clamp positive".into(),
                    intent: "Preserve signature".into(),
                    target_files: vec!["src/calc.rs".into()],
                    public_signatures: vec!["pub fn clamp_pos(x: i32) -> i32".into()],
                    ..Default::default()
                }),
                explicit_files: vec!["src/calc.rs".into()],
                verify_enabled: true,
                verify_command_override: Some(verify_py.into()),
                lock_tests: false,
                max_retries: 1,
                auto_apply_to_main: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        // Even with `max_retries: 1`, Turn 0's 0-ms signature violation used a cheap compile repair,
        // allowing Turn 1 AND Turn 2 (`retries_used == 2`) to run, and Turn 2's regression rolled back to `MARKER_BEST`!
        assert_eq!(res.receipt.retries_used, 2);
        assert_eq!(res.receipt.verification.tests_passed, 2);
        assert_eq!(res.receipt.verification.tests_failed, 1);
        let wt_file = std::fs::read_to_string(res.worktree.path.join("src/calc.rs")).unwrap();
        assert!(
            wt_file.contains("MARKER_BEST") && !wt_file.contains("MARKER_REGRESSED"),
            "worktree should hold rolled-back best snapshot, got:\n{wt_file}"
        );
    }

    #[tokio::test]
    async fn early_compiler_stall_stop_aborts_repeated_zero_pass_borrow_checker_error() {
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
        std::fs::write(dir.path().join("src/node.rs"), "pub fn run() {}\n").unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-stall", None),
        };

        // Even with `max_retries: 3` (which would otherwise run 5 turns), repeating the exact same 0-pass
        // `error[E0382]` compiler failure twice in a row must stop after Turn 1 (`retries_used == 1`)!
        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            "FILE: src/node.rs\n```\npub fn run() { let _x = 1; }\n```\n".into(),
            "FILE: src/node.rs\n```\npub fn run() { let _x = 2; }\n```\n".into(),
            "FILE: src/node.rs\n```\npub fn run() { let _x = 3; }\n```\n".into(),
            "FILE: src/node.rs\n```\npub fn run() { let _x = 4; }\n```\n".into(),
        ]));

        let verify_err = "python3 -c 'print(\"error[E0382]: borrow of moved value: `edge`\"); raise SystemExit(1)'";
        let res = run_single_agent_pipeline(
            &deps,
            mock,
            AgentRunRequest {
                session_id: "sess-stall".into(),
                agent_id: "coder-stall".into(),
                model_spec: "mock/coder".into(),
                task_prompt: "Implement node".into(),
                explicit_files: vec!["src/node.rs".into()],
                verify_enabled: true,
                verify_command_override: Some(verify_err.into()),
                lock_tests: false,
                max_retries: 3,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(res.receipt.status, "failed");
        assert_eq!(
            res.receipt.retries_used, 1,
            "must early-stop after 1st repeated compiler stall instead of burning 4 turns"
        );
    }

    #[tokio::test]
    async fn non_empty_diff_gate_cascade_escalation_and_verification_artifact_cleanup() {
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
            dir.path().join("src/svc.py"),
            "def compute() -> int:\n    return 1\n",
        )
        .unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-cascade", None),
        };

        // Tier-0 (`mock/fast-4b`) emits a no-op identical file (`0` net diff) -> blocked by Non-Empty Diff Gate!
        // Tier-1 (`mock/strong-9b`) escalates seamlessly and emits `return 42` -> passes verification, AND the test
        // command creates `default_1.sqlite3` on disk which must be cleaned up automatically out of `files_changed`!
        let tier0_4b = Arc::new(MockLlmProvider::with_outputs(vec![
            "FILE: src/svc.py\n```\ndef compute() -> int:\n    return 1\n```\n".into(),
        ]));
        let tier1_9b = Arc::new(MockLlmProvider::with_outputs(vec![
            "FILE: src/svc.py\n```\ndef compute() -> int:\n    return 42\n```\n".into(),
        ]));

        let verify_with_sqlite_pollution = "python3 -c 'open(\"default_1.sqlite3\",\"w\").write(\"tmp\"); \
            from src.svc import compute; assert compute() == 42'";

        let res = run_single_agent_pipeline(
            &deps,
            tier0_4b.clone(),
            AgentRunRequest {
                session_id: "sess-cascade".into(),
                agent_id: "coder-cas".into(),
                model_spec: "mock/fast-4b".into(),
                cascade_chain: vec![
                    CascadeTier {
                        model_spec: "mock/fast-4b".into(),
                        provider: tier0_4b,
                    },
                    CascadeTier {
                        model_spec: "mock/strong-9b".into(),
                        provider: tier1_9b,
                    },
                ],
                task_prompt: "Make compute() return 42".into(),
                explicit_files: vec!["src/svc.py".into()],
                verify_enabled: true,
                verify_command_override: Some(verify_with_sqlite_pollution.into()),
                lock_tests: false,
                max_retries: 1,
                auto_dream_threshold: None,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(res.receipt.status, "passed");
        assert_eq!(res.receipt.retries_used, 1);
        assert_eq!(res.receipt.model, "strong-9b");
        assert_eq!(res.receipt.files_changed, vec!["src/svc.py".to_string()]);
        assert!(!res.worktree.path.join("default_1.sqlite3").exists());
    }

    #[tokio::test]
    async fn greetings_questions_with_edit_words_and_conversational_replies_never_fail() {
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
        std::fs::write(dir.path().join("src/app.py"), "def run():\n    return 1\n").unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        // 1) Intent classification: "Hello", "How do I add a route?", "Where do we update prices?"
        assert_eq!(
            classify_prompt_intent(&AgentRunRequest {
                task_prompt: "Hello".into(),
                interactive_chat_enabled: true,
                ..Default::default()
            }),
            PromptExecutionKind::InstantGreetingOrHelp
        );
        assert_eq!(
            classify_prompt_intent(&AgentRunRequest {
                task_prompt: "How do I add a new scraper module?".into(),
                interactive_chat_enabled: true,
                ..Default::default()
            }),
            PromptExecutionKind::FolderInquiry
        );
        assert_eq!(
            classify_prompt_intent(&AgentRunRequest {
                task_prompt: "Where do we update the user session".into(),
                interactive_chat_enabled: true,
                ..Default::default()
            }),
            PromptExecutionKind::FolderInquiry
        );
        assert_eq!(
            classify_prompt_intent(&AgentRunRequest {
                task_prompt: "Can you fix the off-by-one bug in @src/app.py?".into(),
                explicit_files: vec!["src/app.py".into()],
                interactive_chat_enabled: true,
                ..Default::default()
            }),
            PromptExecutionKind::CodeEdit
        );

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-chat", None),
        };

        // 2) "Hello" responds in 0 LLM tokens without touching the LLM provider or failing!
        let empty_llm = Arc::new(MockLlmProvider::with_outputs(vec![]));
        let hello_res = run_single_agent_pipeline(
            &deps,
            empty_llm,
            AgentRunRequest {
                session_id: "sess-chat".into(),
                agent_id: "main".into(),
                model_spec: "mock/fast".into(),
                task_prompt: "Hello!".into(),
                interactive_chat_enabled: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(hello_res.receipt.status, "answered");
        assert_eq!(hello_res.receipt.exit_code, 0);
        assert_eq!(hello_res.receipt.tokens.total_tokens(), 0);

        // 3) Ambiguous prompt with an edit word ("Hello, I want to build something here") where the LLM
        //    replies conversationally in prose instead of a patch MUST succeed as "answered", NOT fail!
        let prose_llm = Arc::new(MockLlmProvider::with_outputs(vec![
            "Sure! Tell me which feature or file in `src/app.py` you would like to build.".into(),
        ]));
        let fallback_res = run_single_agent_pipeline(
            &deps,
            prose_llm,
            AgentRunRequest {
                session_id: "sess-chat".into(),
                agent_id: "main".into(),
                model_spec: "mock/fast".into(),
                task_prompt: "Hello, I want to build something here".into(),
                interactive_chat_enabled: true,
                auto_dream_threshold: None,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(fallback_res.receipt.status, "answered");
        assert_eq!(fallback_res.receipt.exit_code, 0);
        assert_eq!(fallback_res.receipt.retries_used, 0);
    }

    #[tokio::test]
    async fn unprompted_multi_module_goal_autonomously_plans_subagents_merges_and_passes_combined_tests()
     {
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
        std::fs::create_dir_all(dir.path().join("pkg")).unwrap();
        std::fs::create_dir_all(dir.path().join("tests")).unwrap();
        std::fs::write(dir.path().join("pkg/__init__.py"), "").unwrap();
        std::fs::write(
            dir.path().join("pkg/discounts.py"),
            "def apply_discount(amount: float) -> float:\n    return amount\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("pkg/shipping.py"),
            "def shipping_fee(weight: float) -> float:\n    return 0.0\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tests/test_order.py"),
            "from pkg.discounts import apply_discount\nfrom pkg.shipping import shipping_fee\n\nassert apply_discount(100.0) == 90.0\nassert shipping_fee(3.0) == 15.0\n",
        )
        .unwrap();
        Command::new("git")
            .args(["add", "-A"])
            .current_dir(dir.path())
            .output()
            .unwrap();
        Command::new("git")
            .args(["commit", "-m", "init"])
            .current_dir(dir.path())
            .output()
            .unwrap();

        let idx = chamfer_context::RepoIndex::build(dir.path()).unwrap();
        // Single-symbol prompt must NOT trigger subagent planner
        assert!(!should_evaluate_autonomous_subagents(
            "Fix off-by-one rounding in apply_discount",
            &[],
            &idx,
            false
        ));
        // Natural multi-module prompt (zero "subagent" keyword, zero `@file` pins) MUST trigger planner!
        let natural_goal =
            "Implement 10 percent discount in discounts and 5 per kg shipping fee in shipping";
        assert!(should_evaluate_autonomous_subagents(
            natural_goal,
            &[],
            &idx,
            false
        ));

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-auto", None),
        };

        // Call 0: Architect Planner emits MODE: SUBAGENTS
        // Call 1: subagent-1 edits `pkg/discounts.py`
        // Call 2: subagent-2 edits `pkg/shipping.py`
        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            "MODE: SUBAGENTS\nCONTRACT: apply_discount(amount: float) -> float ; shipping_fee(weight: float) -> float\nSUBAGENT: wave=0 | files=pkg/discounts.py | Return amount * 0.9\nSUBAGENT: wave=0 | files=pkg/shipping.py | Return weight * 5.0\n".into(),
            "FILE: pkg/discounts.py\n```\ndef apply_discount(amount: float) -> float:\n    return amount * 0.9\n```\n".into(),
            "FILE: pkg/shipping.py\n```\ndef shipping_fee(weight: float) -> float:\n    return weight * 5.0\n```\n".into(),
        ]));

        let outcome = run_autonomous_agent_or_subagents(
            &deps,
            mock,
            AgentRunRequest {
                session_id: "sess-auto".into(),
                agent_id: "main".into(),
                role: "Main Agent".into(),
                model_spec: "mock/coder".into(),
                task_prompt: natural_goal.into(),
                verify_enabled: true,
                verify_command_override: Some("PYTHONPATH=. python3 tests/test_order.py".into()),
                lock_tests: true,
                max_retries: 1,
                auto_apply_to_main: true,
                interactive_chat_enabled: true,
                auto_dream_threshold: None,
                ..Default::default()
            },
            None,
            false,
        )
        .await
        .unwrap();

        assert_eq!(outcome.execution_mode, "subagents");
        assert_eq!(outcome.subagents.len(), 2);
        assert_eq!(
            outcome.receipt.status, "passed",
            "verification: {:?}",
            outcome.receipt.verification
        );
        assert_eq!(
            outcome.receipt.files_changed,
            vec![
                "pkg/discounts.py".to_string(),
                "pkg/shipping.py".to_string()
            ]
        );
    }

    #[test]
    fn adaptive_thinking_controller_and_numbered_or_json_planner_never_drop_m2_subagents() {
        use chamfer_core::{ThinkingMode, VerificationSummary};

        let ok_ver = VerificationSummary::default();
        // Simple single-file Turn 0 -> ThinkingMode::Off (0 wasted reasoning tokens!)
        assert_eq!(
            funnel::select_adaptive_thinking_budget(
                true,
                None,
                0,
                &["src/util.py".into()],
                "Add helper trim_spaces",
                false,
                &ok_ver,
                false,
            ),
            ThinkingMode::Off
        );
        // Multi-file or Rust borrow/lifetime synthesis Turn 0 -> Budget(256)
        assert_eq!(
            funnel::select_adaptive_thinking_budget(
                true,
                None,
                0,
                &["src/a.rs".into(), "src/b.rs".into()],
                "Implement lifetime-generic iterator adapter",
                false,
                &ok_ver,
                false,
            ),
            ThinkingMode::Budget(256)
        );
        // Turn 1 failing UT / borrow error -> Budget(1024)
        let fail_ver = VerificationSummary {
            syntax_ok: true,
            tests_passed: 2,
            tests_failed: 1,
            distilled_failure: Some("error[E0382]: use of moved value".into()),
            ..Default::default()
        };
        assert_eq!(
            funnel::select_adaptive_thinking_budget(
                true,
                None,
                1,
                &["src/a.rs".into()],
                "Fix moved value",
                false,
                &fail_ver,
                true,
            ),
            ThinkingMode::Budget(512)
        );

        // Default mode stays ultra-lean N=1; `--boost` (`boost_samples=3`) escalates continuous-batched `vllm/` to N=3
        let vllm_default = funnel::decide_turn_portfolio(
            "vllm",
            "vllm/mlx-community/Qwen3.5-4B-MLX-4bit",
            1,
            0.0,
            ThinkingMode::Budget(256),
            true,
            1,
            None,
        );
        assert_eq!(vllm_default.len(), 1);
        let vllm_boost = funnel::decide_turn_portfolio(
            "vllm",
            "vllm/mlx-community/Qwen3.5-4B-MLX-4bit",
            1,
            0.0,
            ThinkingMode::Budget(256),
            true,
            3,
            None,
        );
        assert_eq!(vllm_boost.len(), 3);

        // M2 regression: JSON planner output AND numbered-list planner output both parse into parallel subagents!
        let prod_files = vec![
            "pkg/discounts.py".to_string(),
            "pkg/shipping.py".to_string(),
            "pkg/tax.py".to_string(),
        ];

        let json_plan = r#"{"mode":"SUBAGENTS","shared_contract":"discounts, shipping, tax","subagents":[
            {"wave":0,"files":["pkg/discounts.py"],"objective":"Implement 10% discount"},
            {"wave":0,"files":["pkg/shipping.py"],"objective":"Implement shipping fee"},
            {"wave":1,"files":["pkg/tax.py"],"objective":"Implement regional tax"}
        ]}"#;
        let (contract_json, subs_json) = parse_planner_response(json_plan, &prod_files);
        assert!(contract_json.is_some());
        assert_eq!(subs_json.len(), 3);

        let numbered_plan = "1. `pkg/discounts.py`: Implement 10% discount logic\n2. `pkg/shipping.py`: Implement per-kg shipping fee\n";
        let (_contract_num, subs_num) = parse_planner_response(numbered_plan, &prod_files);
        assert_eq!(subs_num.len(), 2);
    }

    #[tokio::test]
    async fn multi_turn_plan_yes_confirmation_and_followup_qa_preserve_conversation() {
        let dir = tempdir().unwrap();
        for args in [
            vec!["init", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@local"],
            vec!["commit", "--allow-empty", "-m", "empty greenfield init"],
        ] {
            Command::new("git")
                .args(&args)
                .current_dir(dir.path())
                .output()
                .unwrap();
        }

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-shop-conv", None),
        };

        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            // Turn 1 ("create a webapp for a shop"): LLM proposes a plan & asks yes/no
            "Here is my plan for your shop webapp:\n1. `index.html` — catalog & cart UI\n2. `app.js` — cart state & checkout\n\nWould you like me to proceed and create these files? (yes/no)".into(),
            // Turn 2a ("yes", attempt 0): suppose model even tries to chat once more — Chamfer blocks prose exit & forces code!
            "Great, starting the implementation now!".into(),
            // Turn 2b ("yes", repair attempt 1): emits complete WholeFile webapp blocks!
            "FILE: index.html\n```\n<!doctype html><html><body><div id=\"catalog\"></div><script src=\"app.js\"></script></body></html>\n```\nFILE: app.js\n```\nexport function addToCart(item) { return [item]; }\n```\n".into(),
            // Turn 3 ("how does the cart work?"): multi-turn Q&A with prior history
            "As created in `app.js`, `addToCart(item)` returns the updated cart array wired to `index.html`.".into(),
        ]));

        // --- User Turn 1: "create a webapp for a shop" ---
        let req1 = AgentRunRequest {
            session_id: "sess-shop-conv".into(),
            agent_id: "main".into(),
            role: "Main Agent".into(),
            model_spec: "ollama/qwen3.5:4b".into(),
            task_prompt: "create a webapp for a shop".into(),
            interactive_chat_enabled: true,
            reuse_existing_worktree: true,
            max_retries: 1,
            ..Default::default()
        };
        assert_eq!(classify_prompt_intent(&req1), PromptExecutionKind::CodeEdit);
        let out1 = run_autonomous_agent_or_subagents(&deps, mock.clone(), req1, None, false)
            .await
            .unwrap();
        assert_eq!(out1.receipt.status, "answered");
        assert!(out1.receipt.files_changed.is_empty());

        let turn1_summary = build_conversation_turn_summary(
            "create a webapp for a shop",
            true,
            &out1.receipt.status,
            &out1.receipt.files_changed,
            out1.response_text.as_deref(),
            None,
        );
        assert!(turn1_summary.awaiting_code_action);
        assert!(
            !turn1_summary
                .assistant_reply
                .contains("(No files were modified")
        );
        assert!(turn1_summary.assistant_reply.contains("index.html"));

        // Pure "no" while plan is pending routes to conversational FolderInquiry (never edits files, never restarts greeting!)
        let reject_probe = AgentRunRequest {
            task_prompt: "no".into(),
            interactive_chat_enabled: true,
            conversation_history: vec![turn1_summary.clone()],
            ..Default::default()
        };
        assert_eq!(
            classify_prompt_intent(&reject_probe),
            PromptExecutionKind::FolderInquiry
        );

        // "ok" while plan is pending routes to CodeEdit (never InstantGreetingOrHelp!)
        let ok_probe = AgentRunRequest {
            task_prompt: "ok".into(),
            interactive_chat_enabled: true,
            conversation_history: vec![turn1_summary.clone()],
            ..Default::default()
        };
        assert_eq!(
            classify_prompt_intent(&ok_probe),
            PromptExecutionKind::CodeEdit
        );

        // --- User Turn 2: "yes" ---
        let req2 = AgentRunRequest {
            session_id: "sess-shop-conv".into(),
            agent_id: "main".into(),
            role: "Main Agent".into(),
            model_spec: "ollama/qwen3.5:4b".into(),
            task_prompt: "yes".into(),
            interactive_chat_enabled: true,
            reuse_existing_worktree: true,
            conversation_history: vec![turn1_summary.clone()],
            max_retries: 1,
            ..Default::default()
        };
        assert_eq!(classify_prompt_intent(&req2), PromptExecutionKind::CodeEdit);
        let out2 = run_autonomous_agent_or_subagents(&deps, mock.clone(), req2, None, false)
            .await
            .unwrap();
        assert_eq!(
            out2.receipt.files_changed,
            vec!["app.js".to_string(), "index.html".to_string()]
        );

        // Verify the wire payload sent on Turn 2 carried the prior Turn-1 goal & plan!
        let turns = deps.ledger.list_recent_turns(10).unwrap();
        let any_wire_has_plan = turns.iter().any(|t| {
            deps.ledger
                .get_wire_blob(&t.request_sha256)
                .ok()
                .flatten()
                .map(|req_body| {
                    req_body.contains("PRIOR_CONVERSATION_CONTEXT")
                        && req_body.contains("create a webapp for a shop")
                        && req_body.contains("Would you like me to proceed")
                })
                .unwrap_or(false)
        });
        assert!(
            any_wire_has_plan,
            "Turn 2 wire request must include Turn 1 plan context"
        );

        let turn2_summary = build_conversation_turn_summary(
            "yes",
            true,
            &out2.receipt.status,
            &out2.receipt.files_changed,
            out2.response_text.as_deref(),
            None,
        );
        assert!(!turn2_summary.awaiting_code_action);

        // --- User Turn 3: Follow-up Q&A ("how does the cart work?") ---
        let req3 = AgentRunRequest {
            session_id: "sess-shop-conv".into(),
            agent_id: "main".into(),
            role: "Main Agent".into(),
            model_spec: "ollama/qwen3.5:4b".into(),
            task_prompt: "how does the cart work?".into(),
            interactive_chat_enabled: true,
            reuse_existing_worktree: true,
            conversation_history: vec![turn1_summary, turn2_summary],
            max_retries: 1,
            ..Default::default()
        };
        assert_eq!(
            classify_prompt_intent(&req3),
            PromptExecutionKind::FolderInquiry
        );
        let out3 = run_autonomous_agent_or_subagents(&deps, mock, req3, None, false)
            .await
            .unwrap();
        assert_eq!(out3.receipt.status, "answered");
        assert!(out3.response_text.unwrap_or_default().contains("addToCart"));
    }

    #[tokio::test]
    async fn mid_file_truncation_auto_continues_seamlessly_and_greenfield_plan_scaffolds_waves() {
        let dir = tempdir().unwrap();
        for args in [
            vec!["init", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@local"],
            vec!["commit", "--allow-empty", "-m", "empty greenfield init"],
        ] {
            Command::new("git")
                .args(&args)
                .current_dir(dir.path())
                .output()
                .unwrap();
        }

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-trunc-fix", None),
        };

        // 1) Test Seamless Multi-Chunk Continuation when output truncates mid-file inside `app.js`!
        let mock_cont = Arc::new(MockLlmProvider::with_outputs(vec![
            // Chunk 1: completes `styles.css`, opens `app.js`, and cuts off mid-function before closing ```!
            "FILE: styles.css\n```\n.shop-grid { display: grid; gap: 1rem; }\n```\nFILE: app.js\n```\nexport function calcTotal(items) {\n  let sum = 0;\n".into(),
            // Continuation Chunk 2: echoes 1 boundary line `  let sum = 0;` and finishes `app.js` + `index.html`!
            "  let sum = 0;\n  for (const it of items) { sum += it.price; }\n  return sum;\n}\n```\nFILE: index.html\n```\n<!doctype html><html><body><div class=\"shop-grid\"></div><script type=\"module\" src=\"app.js\"></script></body></html>\n```\n".into(),
        ]));

        let req_direct = AgentRunRequest {
            session_id: "sess-trunc-fix".into(),
            agent_id: "direct-coder".into(),
            role: "Direct Coder".into(),
            model_spec: "ollama/qwen3.5:4b".into(),
            task_prompt: "Create shop files".into(),
            max_retries: 0,
            ..Default::default()
        };
        let res_direct = run_single_agent_pipeline(&deps, mock_cont, req_direct)
            .await
            .unwrap();
        assert_eq!(res_direct.receipt.status, "passed");
        assert_eq!(
            res_direct.receipt.files_changed,
            vec![
                "app.js".to_string(),
                "index.html".to_string(),
                "styles.css".to_string()
            ]
        );
        let disk_js = std::fs::read_to_string(res_direct.worktree.path.join("app.js")).unwrap();
        assert!(disk_js.contains("return sum;"));
        // Overlap deduplication ensured `let sum = 0;` was NOT duplicated!
        assert_eq!(disk_js.matches("let sum = 0;").count(), 1);

        // 2) Test Track 4 Greenfield Multi-File Subagent Wave Decomposition (`"create a full webapp for a shop"`)!
        assert!(is_greenfield_multi_file_app_goal(
            "create a full webapp for a shop"
        ));
        let mock_swarm = Arc::new(MockLlmProvider::with_outputs(vec![
            // Lead Architect greenfield wave plan: wave 0 builds styles.css + store.js in parallel; wave 1 builds index.html
            "MODE: SUBAGENTS\nCONTRACT: store.js exports getProducts() & addToCart(id); DOM id=#shop-root, class=.product-card\nSUBAGENT: wave=0 | files=styles.css | Shop layout & product card styles\nSUBAGENT: wave=0 | files=store.js | Product catalog & cart state helpers\nSUBAGENT: wave=1 | files=index.html | Entrypoint HTML wiring store.js & styles.css\n".into(),
            "FILE: styles.css\n```\n.product-card { padding: 12px; border: 1px solid #ddd; }\n```\n".into(),
            "FILE: store.js\n```\nexport function getProducts() { return [{ id: 1, name: 'Mug', price: 12 }]; }\nexport function addToCart(id) { return [id]; }\n```\n".into(),
            "FILE: index.html\n```\n<!doctype html><html><head><link rel=\"stylesheet\" href=\"styles.css\"></head><body><main id=\"shop-root\"></main><script type=\"module\" src=\"store.js\"></script></body></html>\n```\n".into(),
        ]));

        let req_greenfield = AgentRunRequest {
            session_id: "sess-greenfield-waves".into(),
            agent_id: "main".into(),
            role: "Main Agent".into(),
            model_spec: "ollama/qwen3.5:4b".into(),
            task_prompt: "create a full webapp for a shop".into(),
            interactive_chat_enabled: true,
            max_retries: 0,
            ..Default::default()
        };
        let auto_out =
            run_autonomous_agent_or_subagents(&deps, mock_swarm, req_greenfield, None, false)
                .await
                .unwrap();
        assert_eq!(auto_out.execution_mode, "subagents");
        assert_eq!(auto_out.subagents.len(), 3);
        assert_eq!(
            auto_out.receipt.files_changed,
            vec![
                "index.html".to_string(),
                "store.js".to_string(),
                "styles.css".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn default_modular_architecture_guidance_splits_vite_react_shop_app_across_modules() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("package.json"),
            r#"{"name":"shop-starter","private":true,"type":"module"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("vite.config.js"),
            "export default { server: { port: 5173 } };\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("index.html"),
            "<!doctype html><html><body><div id=\"root\"></div><script type=\"module\" src=\"/src/main.jsx\"></script></body></html>\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("src/main.jsx"),
            "import React from 'react';\nimport { createRoot } from 'react-dom/client';\nimport App from './App.jsx';\ncreateRoot(document.getElementById('root')).render(<App />);\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("src/App.jsx"),
            "export default function App() {\n  return <div>Vite Starter</div>;\n}\n",
        )
        .unwrap();

        for args in [
            vec!["init", "-b", "main"],
            vec!["config", "user.name", "Test"],
            vec!["config", "user.email", "test@local"],
            vec!["add", "-A"],
            vec!["commit", "-m", "vite react starter"],
        ] {
            Command::new("git")
                .args(&args)
                .current_dir(dir.path())
                .output()
                .unwrap();
        }

        let idx = chamfer_context::RepoIndex::build(dir.path()).unwrap();
        assert!(
            is_greenfield_scaffolding_goal("create a shopping web app", &idx),
            "5-file Vite React starter must be recognized as greenfield/starter scaffolding"
        );
        let guidance = default_modular_architecture_guidance(&idx, "create a shopping web app");
        assert!(guidance.contains("Detected React JSX workspace"));
        assert!(guidance.contains("NEVER put components, mocks, API logic"));

        let deps = RuntimeDeps {
            worktrees: WorktreeManager::discover(dir.path(), None).unwrap(),
            ledger: Arc::new(LedgerStore::open_in_repo(dir.path()).unwrap()),
            sandbox: Arc::new(NativeOsSandbox::new()),
            pricing: PricingRegistry::default(),
            bus: CoordinatorBus::new("sess-vite-modular", None),
        };

        let mock = Arc::new(MockLlmProvider::with_outputs(vec![
            concat!(
                "FILE: src/mocks/products.js\n```\nexport const MOCK_PRODUCTS = [{ id: 1, title: 'Keyboard', price: 99 }];\n```\n",
                "FILE: src/api/shopApi.js\n```\nimport { MOCK_PRODUCTS } from '../mocks/products.js';\nexport async function fetchProducts() { return MOCK_PRODUCTS; }\n```\n",
                "FILE: src/components/ProductList.jsx\n```\nexport function ProductList({ items, onAdd }) {\n  return <ul>{items.map(p => <li key={p.id}>{p.title} <button onClick={() => onAdd(p)}>Add</button></li>)}</ul>;\n}\n```\n",
                "FILE: src/components/CartSummary.jsx\n```\nexport function CartSummary({ cart }) {\n  return <aside>Items: {cart.length}</aside>;\n}\n```\n",
                "FILE: src/App.jsx\n```\nimport { useEffect, useState } from 'react';\nimport { fetchProducts } from './api/shopApi.js';\nimport { ProductList } from './components/ProductList.jsx';\nimport { CartSummary } from './components/CartSummary.jsx';\nexport default function App() {\n  const [items, setItems] = useState([]);\n  const [cart, setCart] = useState([]);\n  useEffect(() => { fetchProducts().then(setItems); }, []);\n  return <main><ProductList items={items} onAdd={(p) => setCart([...cart, p])} /><CartSummary cart={cart} /></main>;\n}\n```\n"
            )
            .into(),
        ]));

        let res = run_single_agent_pipeline(
            &deps,
            mock,
            AgentRunRequest {
                session_id: "sess-vite-modular".into(),
                agent_id: "main".into(),
                role: "Main Agent".into(),
                model_spec: "ollama/qwen3.5:4b".into(),
                task_prompt: "create a shopping web app".into(),
                verify_enabled: false,
                max_retries: 0,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(res.receipt.status, "passed");
        assert_eq!(
            res.receipt.files_changed,
            vec![
                "src/App.jsx".to_string(),
                "src/api/shopApi.js".to_string(),
                "src/components/CartSummary.jsx".to_string(),
                "src/components/ProductList.jsx".to_string(),
                "src/mocks/products.js".to_string(),
            ]
        );

        let turns = deps.ledger.list_recent_turns(5).unwrap();
        let sent_guidance = turns.iter().any(|t| {
            deps.ledger
                .get_wire_blob(&t.request_sha256)
                .ok()
                .flatten()
                .is_some_and(|w| {
                    w.contains("ARCHITECTURE_STANDARDS") && w.contains("src/components/")
                })
        });
        assert!(
            sent_guidance,
            "wire payload must inject default modular ARCHITECTURE_STANDARDS on starter app creation"
        );
    }
}
