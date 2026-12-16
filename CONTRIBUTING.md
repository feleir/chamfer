# Contributing to Chamfer

Thank you for contributing to **Chamfer**! To keep the harness fast, maintainable, and ruthlessly token-efficient, all contributions follow three core engineering invariants:

## 1. The Zero-Prompt-Bloat Invariant

- **Never add JSON tool schemas to internal code-generation prompts.** All environment mechanics (AST indexing, file slicing, patch parsing, kernel-sandboxed test execution, and Git merges) belong in compiled Rust crates.
- Static `system_contract_for(...)` prompts in `crates/chamfer-patch` are guarded by automated CI word/token ceiling unit tests. Any PR increasing baseline prompt overhead without measurable `pass@1` improvement on `chamfer-bench` / `lm-evaluation-harness` will fail tests.
- Learned memory injected from `chamfer-dream` must never exceed `DEFAULT_MAX_DREAM_RULE_TOKENS` (`200` tokens per matched file scope).

## 2. Spec-Driven Development & Testing Requirements

1. Define or update a specification in `.chamfer/specs/` when adding new subsystem behaviors.
2. Every crate change must include unit tests (and `proptest` property tests for parsers, patchers, or token math) and pass:
   ```bash
   cargo test --workspace
   ```
3. Security boundaries in `crates/chamfer-sandbox` must verify kernel-level write denial on `.git` metadata, locked test files, and out-of-worktree paths.

## 3. Clean Extension Seams

Chamfer is organized into strictly layered Cargo workspace crates (`chamfer-core` has zero HTTP or UI dependencies):

- **Adding an LLM Provider:** Implement `chamfer_core::LlmProvider` in `crates/chamfer-llm` and register the prefix in `ProviderRouter::resolve`, ensuring `RawWireExchange` and exact `TokenUsage` fields are populated.
- **Adding a VCS Forge:** Implement `chamfer_core::VcsForge` in `crates/chamfer-vcs/src/forge.rs` (or ship a declarative `.chamfer/forges/<name>.toml` preset for `CustomCliForge`).
- **Adding Tree-sitter Language Support:** Register the grammar crate in `chamfer-patch` (0-ms syntax gate), `chamfer-context` (RepoMap symbol & reference extraction), and `chamfer-vcs` (`ast_three_way_merge`).

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Chamfer shall be dual-licensed under `MIT OR Apache-2.0`, without any additional terms or conditions.
