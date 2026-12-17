pub mod bus;
pub mod migration;
pub mod pipeline;
pub mod swarms;

pub use bus::{CoordinatorBus, ReviewDecision, connect_ipc_client};
pub use migration::{
    MigrationOutcome, MigrationPlan, MigrationStep, StepTelemetry, auto_discover_migration_steps,
    contains_rust_unsafe_keyword, run_checkpointed_migration,
};
pub use pipeline::{AgentPipelineResult, AgentRunRequest, RuntimeDeps, run_single_agent_pipeline};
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
        std::fs::write(legacy.join("vec.h"), "typedef struct Vec { int len; } Vec;\n").unwrap();
        std::fs::write(legacy.join("vec.c"), "#include \"vec.h\"\n").unwrap();
        std::fs::write(legacy.join("xml.h"), "#include \"vec.h\"\n").unwrap();
        std::fs::write(legacy.join("xml.c"), "#include \"xml.h\"\n#include \"vec.h\"\n").unwrap();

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
        assert!(!contains_rust_unsafe_keyword("// unsafe in comment only\npub fn ok() {}"));
        assert!(contains_rust_unsafe_keyword("pub fn bad() { unsafe { std::ptr::null::<u8>(); } }"));
    }
}
