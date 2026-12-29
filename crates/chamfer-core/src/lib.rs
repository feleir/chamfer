pub mod ipc;
pub mod ledger;
pub mod spec;
pub mod traits;
pub mod types;

pub use ipc::{ControlCommand, ModelPickerItem, SessionEvent, decode_ndjson, encode_ndjson};
pub use ledger::{
    DEFAULT_MAX_DREAM_RULE_TOKENS, DreamJournalEntry, DreamRule, DreamScorecard, EpisodeRecord,
    LearnedAdapterRecord, LearnedModelProfile, LedgerStats, LedgerStore, RepoMapPrior,
    SharedRepoRule, SharedRulesFile, TurnRecord, TurnRewardAnnotation,
};
pub use spec::{SpecContract, SwarmManifest, TaskContract};
pub use traits::{
    ChangeRequestPayload, ChangeRequestReceipt, CompactForgeIssue, InlineReviewTask, LlmProvider,
    ModelInfo, SandboxBackend, SandboxOutput, SandboxPolicy, SandboxedCommand, StreamCallback,
    VcsForge,
};
pub use types::{
    AgentStage, ChatMessage, EditFormatKind, ExecutionReceipt, GenerateRequest, GenerateResponse,
    HeadlessExitCode, MessageRole, NativeToolCall, RawWireExchange, StreamChunk, ThinkingMode,
    TokenBreakdown, TokenUsage, VerificationSummary,
};

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use proptest::prelude::*;
    use tempfile::tempdir;

    #[test]
    fn spec_contract_parses_toml_and_ears_markdown() {
        let md = r#"# Safe Token Bucket Rate Limiter
## Intent
Provide deterministic token bucket rate limiting without mutex poisoning.

## Target Files
- `src/limiter.rs`

## Locked Tests
- `tests/limiter_spec.rs`

## Signatures
- `pub fn try_acquire(&mut self, cost: u32) -> bool`

## Invariants
- WHEN cost exceeds remaining capacity THE SYSTEM SHALL return false without mutating balance.

## Edge Cases
- Zero cost acquisition always succeeds.

## Verify Command
- `cargo test`
"#;
        let spec = SpecContract::from_markdown(md).expect("valid markdown spec");
        assert_eq!(spec.id, "safe-token-bucket-rate-limiter");
        assert_eq!(spec.target_files, vec!["src/limiter.rs"]);
        assert_eq!(spec.locked_test_files, vec!["tests/limiter_spec.rs"]);
        assert_eq!(spec.invariants.len(), 1);
        let block = spec.to_compact_prompt_block();
        assert!(block.contains("SPEC [safe-token-bucket-rate-limiter]"));
        assert!(block.contains("try_acquire"));
    }

    #[test]
    fn swarm_manifest_detects_cycles_and_computes_waves() {
        let toml_ok = r#"
swarm_name = "auth-refactor"
verify_command = "cargo test"

[[tasks]]
task_id = "types"
role = "Architect-Types"
objective = "Define TokenClaims"
owned_files = ["src/claims.rs"]

[[tasks]]
task_id = "jwt"
role = "Coder-JWT"
objective = "Implement verifier"
owned_files = ["src/jwt.rs"]
depends_on = ["types"]

[[tasks]]
task_id = "middleware"
role = "Coder-Middleware"
objective = "Axum layer"
owned_files = ["src/middleware.rs"]
depends_on = ["types"]
"#;
        let manifest = SwarmManifest::from_toml_str(toml_ok).expect("valid DAG");
        let waves = manifest.topological_waves().expect("waves");
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].len(), 1);
        assert_eq!(waves[1].len(), 2);

        let toml_cycle = r#"
swarm_name = "cyclic"
[[tasks]]
task_id = "a"
role = "A"
objective = "A"
owned_files = ["a.rs"]
depends_on = ["b"]
[[tasks]]
task_id = "b"
role = "B"
objective = "B"
owned_files = ["b.rs"]
depends_on = ["a"]
"#;
        assert!(SwarmManifest::from_toml_str(toml_cycle).is_err());
    }

    #[test]
    fn ledger_zstd_wire_roundtrip_and_strict_200_token_dream_cap() {
        let dir = tempdir().unwrap();
        let store = LedgerStore::open(dir.path().join("ledger.sqlite")).unwrap();

        let wire = RawWireExchange {
            provider: "ollama".into(),
            model: "qwen3.5:9b".into(),
            endpoint: "http://127.0.0.1:11434/api/chat".into(),
            request_payload: "{\"messages\":[{\"role\":\"user\",\"content\":\"fn add()\"}]}".into(),
            response_payload: "<<<<<<< SEARCH\n=======\nfn add() {}\n>>>>>>> REPLACE".into(),
            timestamp_utc: Utc::now().to_rfc3339(),
        };
        let bd = TokenBreakdown {
            system_tokens: 98,
            dream_rule_tokens: 45,
            repomap_tokens: 310,
            dependency_sig_tokens: 120,
            editable_slice_tokens: 240,
            spec_ut_tokens: 80,
        };
        let usage = TokenUsage {
            input_tokens: 893,
            cached_input_tokens: 400,
            reasoning_tokens: 0,
            code_output_tokens: 42,
            prefill_duration_ms: 110,
            eval_duration_ms: 420,
            cost_usd: 0.0,
            cloud_equiv_usd: 0.0021,
            accepted_diff_tokens: 38,
        };

        let turn = store
            .record_turn("sess-1", "coder-1", 0, "generating", &bd, &usage, &wire)
            .unwrap();
        let restored_req = store
            .get_wire_blob(&turn.request_sha256)
            .unwrap()
            .expect("blob present");
        assert_eq!(restored_req, wire.request_payload);

        // Insert 3 rules totaling 260 tokens for `src/**/*.rs` and verify the 200-token hard cap!
        let now = Utc::now().to_rfc3339();
        let r1 = DreamRule {
            id: "r1".into(),
            scope_glob: "src/**/*.rs".into(),
            rule_text: "Prefer thiserror::Error over anyhow in library modules.".into(),
            token_count: 90,
            utility_score: 0.95,
            match_count: 3,
            source_episode_ids: vec!["ep1".into()],
            active: true,
            updated_at: now.clone(),
        };
        let r2 = DreamRule {
            id: "r2".into(),
            scope_glob: "src/**/*.rs".into(),
            rule_text: "Never call unwrap() on user-supplied paths.".into(),
            token_count: 85,
            utility_score: 0.80,
            match_count: 1,
            source_episode_ids: vec!["ep2".into()],
            active: true,
            updated_at: now.clone(),
        };
        let r3 = DreamRule {
            id: "r3".into(),
            scope_glob: "src/**/*.rs".into(),
            rule_text: "Low utility rule that exceeds the 200-token ceiling.".into(),
            token_count: 85,
            utility_score: 0.20,
            match_count: 0,
            source_episode_ids: vec!["ep3".into()],
            active: true,
            updated_at: now.clone(),
        };
        store.upsert_dream_rule(&r1).unwrap();
        store.upsert_dream_rule(&r2).unwrap();
        store.upsert_dream_rule(&r3).unwrap();

        let (selected, used_tok) = store
            .select_scoped_rules_within_budget(&["src/api/handler.rs".into()], 200)
            .unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].id, "r1");
        assert_eq!(selected[1].id, "r2");
        assert_eq!(used_tok, 175);
        assert!(used_tok <= DEFAULT_MAX_DREAM_RULE_TOKENS);

        // Test journal rollback
        let before_snap = serde_json::to_string(&vec![r1.clone()]).unwrap();
        let after_snap = serde_json::to_string(&vec![r1, r2, r3]).unwrap();
        store
            .append_dream_journal(&DreamJournalEntry {
                id: "dj-1".into(),
                pass_name: "nrem_rules".into(),
                summary: "Added r2 and r3".into(),
                token_delta_est: -120,
                before_snapshot_json: before_snap,
                after_snapshot_json: after_snap,
                episode_ids: vec!["ep2".into()],
                reverted: false,
                created_at: now,
            })
            .unwrap();
        assert!(store.revert_dream_journal("dj-1").unwrap());
        let active_after_revert = store.list_active_dream_rules().unwrap();
        assert_eq!(active_after_revert.len(), 1);
        assert_eq!(active_after_revert[0].id, "r1");
    }

    #[test]
    fn v04_thinking_budget_lora_adapter_rollback_and_shared_repo_rules() {
        assert!(!ThinkingMode::Off.is_enabled());
        assert_eq!(ThinkingMode::Off.budget_tokens(512), 0);
        assert!(!ThinkingMode::Budget(0).is_enabled());
        assert!(ThinkingMode::Budget(384).is_enabled());
        assert_eq!(ThinkingMode::Budget(384).budget_tokens(512), 384);
        assert_eq!(ThinkingMode::On.budget_tokens(512), 512);

        let dir = tempdir().unwrap();
        let store = LedgerStore::open_in_repo(dir.path()).unwrap();
        let now = Utc::now().to_rfc3339();

        let rule = DreamRule {
            id: "r-grad".into(),
            scope_glob: "**/*.rs".into(),
            rule_text: "Use anyhow::Context on all file reads.".into(),
            token_count: 14,
            utility_score: 0.92,
            match_count: 5,
            source_episode_ids: vec!["ep-1".into()],
            active: true,
            updated_at: now.clone(),
        };
        store.upsert_dream_rule(&rule).unwrap();

        // Promote SQLite rule to git-tracked `.chamfer/rules.toml`
        assert!(
            store
                .promote_rule_to_repo_toml(dir.path(), "r-grad")
                .unwrap()
        );
        let shared = LedgerStore::load_shared_repo_rules(dir.path());
        assert_eq!(shared.len(), 1);
        assert_eq!(shared[0].id, "r-grad");

        // Record Tier-B MLX LoRA adapter + graduate `r-grad` + test <5s rollback
        let adapter = LearnedAdapterRecord {
            adapter_id: "lora-qwen35-4b-v1".into(),
            base_hf_model: "mlx-community/Qwen3.5-4B-MLX-4bit".into(),
            parent_adapter_id: None,
            tier: "tier_b".into(),
            adapter_dir: "/tmp/adapters/v1".into(),
            fused_cache_dir: Some("/tmp/fused/v1".into()),
            rank: 8,
            num_layers: 16,
            train_episodes_count: 64,
            anchor_kl_nats: 0.042,
            heldout_pass_before: 0.65,
            heldout_pass_after: 0.80,
            active: true,
            created_at: now.clone(),
        };
        store.upsert_learned_adapter(&adapter).unwrap();
        store
            .graduate_rules_to_adapter(&["r-grad".into()], "lora-qwen35-4b-v1")
            .unwrap();
        assert!(store.list_active_dream_rules().unwrap().is_empty());
        assert_eq!(
            store
                .get_active_learned_adapter(Some("mlx-community/Qwen3.5-4B-MLX-4bit"))
                .unwrap()
                .unwrap()
                .adapter_id,
            "lora-qwen35-4b-v1"
        );

        let sc = store.compute_dream_scorecard(Some(dir.path())).unwrap();
        assert!(sc.active_adapter.is_some());
        assert_eq!(sc.shared_repo_rules_count, 1);

        store
            .append_dream_journal(&DreamJournalEntry {
                id: "dj-lora-1".into(),
                pass_name: "lora_consolidation".into(),
                summary: "Promoted lora-qwen35-4b-v1".into(),
                token_delta_est: -14,
                before_snapshot_json: serde_json::json!({
                    "prev_adapter_id": null,
                    "base_hf_model": "mlx-community/Qwen3.5-4B-MLX-4bit",
                    "graduated_rule_ids": ["r-grad"]
                })
                .to_string(),
                after_snapshot_json: "{}".into(),
                episode_ids: vec!["ep-1".into()],
                reverted: false,
                created_at: now,
            })
            .unwrap();
        assert!(store.revert_dream_journal("dj-lora-1").unwrap());
        assert!(
            store
                .get_active_learned_adapter(Some("mlx-community/Qwen3.5-4B-MLX-4bit"))
                .unwrap()
                .is_none()
        );
        // Graduated prompt rule is restored on rollback!
        assert_eq!(store.list_active_dream_rules().unwrap().len(), 1);
    }

    proptest! {
        #[test]
        fn token_breakdown_sum_never_overflows(
            sys in 0u32..50_000,
            dream in 0u32..200,
            repo in 0u32..50_000,
            deps in 0u32..50_000,
            slices in 0u32..100_000,
            spec in 0u32..10_000,
        ) {
            let bd = TokenBreakdown {
                system_tokens: sys,
                dream_rule_tokens: dream,
                repomap_tokens: repo,
                dependency_sig_tokens: deps,
                editable_slice_tokens: slices,
                spec_ut_tokens: spec,
            };
            prop_assert_eq!(
                bd.total_estimated_input(),
                sys + dream + repo + deps + slices + spec
            );
        }
    }
}
