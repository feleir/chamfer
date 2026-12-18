# Contributing to Chamfer

Thank you for contributing to **Chamfer**! To keep the harness fast, maintainable, secure, and ruthlessly token-efficient, all contributions follow four core engineering invariants:

## 1. The Zero-Prompt-Bloat Invariant

- **Never add JSON tool schemas to internal code-generation prompts.** All environment mechanics (AST indexing, file slicing, patch parsing, kernel-sandboxed test execution, and Git merges) belong in compiled Rust crates.
- Static `system_contract_for(...)` prompts in `crates/chamfer-patch` are guarded by automated CI word/token ceiling unit tests (`<= 85` words). Any PR increasing baseline prompt overhead without measurable `Pass@1` / `Pass@2` improvement will fail CI.
- Learned memory injected from `chamfer-dream` must never exceed `DEFAULT_MAX_DREAM_RULE_TOKENS` (`200` tokens per matched file scope).

## 2. The Zero-Overfitting Evaluation Discipline

- **Never hardcode problem-specific, repository-specific, or benchmark-specific filenames, strings, or prompt hints.** Every change to `chamfer-context`, `chamfer-patch`, `chamfer-verify`, or `chamfer-swarm` must be a general language, AST, or protocol mechanism.
- Validate harness changes first on the **Zero-Overfitting Fast Dev Cycle** (which uses synthetic multi-file fixtures and out-of-slice tasks strictly disjoint from held-out evaluation slices):
  ```bash
  eval/.venv/bin/python eval/run_fast_dev_cycle.py
  ```
- Only run the full held-out suites (`docs/BENCHMARKS.md`) once the Fast Dev Cycle is `3/3` green.

## 3. Local Development, Testing & Sandbox Verification

1. **Prerequisites:** Rust `1.87+` (`edition = "2024"`), `git`, and (optionally, for live local evaluations) [Ollama](https://ollama.com/) `0.40+` (`ollama pull qwen3.5:4b && ollama pull qwen3.5:9b`).
2. **Pre-PR Verification Suite (matches `.github/workflows/ci.yml`):**
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   cargo build --release --bin chamfer --bin chamfer-dreamd
   ./target/release/chamfer bench repomap
   ```
3. **Spec-Driven & Sandbox Tests:**
   - Define or update a specification in `.chamfer/specs/` when adding major subsystem behaviors.
   - Include unit tests (and `proptest` property tests for parsers, patchers, or token math).
   - Security changes in `crates/chamfer-sandbox` must verify kernel-level write denial on `.git` metadata, locked test files (`TestTamperGuard`), and out-of-worktree paths.

## 4. Clean Extension Seams

Chamfer is organized into 12 strictly layered Cargo workspace crates (`chamfer-core` has zero HTTP or UI dependencies; see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):

- **Adding an LLM Provider:** Implement `chamfer_core::LlmProvider` in `crates/chamfer-llm` and register the prefix in `ProviderRouter::resolve`, ensuring `RawWireExchange` and exact `TokenUsage` fields are populated.
- **Adding a VCS Forge:** Implement `chamfer_core::VcsForge` in `crates/chamfer-vcs/src/forge.rs` (or ship a declarative `.chamfer/forges/<name>.toml` preset for `CustomCliForge`).
- **Adding Tree-sitter Language Support:** Register the grammar crate in `chamfer-patch` (`0-ms` syntax gate & `InterfaceSignatureGuard`), `chamfer-context` (`RepoMap` symbol/reference extraction & AST span slicer), and `chamfer-vcs` (`ast_three_way_merge`).

## 5. Cutting a Release

Tagging `vX.Y.Z` on `main` triggers `.github/workflows/release.yml`, which builds LTO-optimized, symbol-stripped archives (`chamfer` + `chamfer-dreamd` + `presets/` + `skills/` + `SHA256SUMS.txt`) for `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, and `aarch64-unknown-linux-gnu`.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Chamfer shall be dual-licensed under `MIT OR Apache-2.0`, without any additional terms or conditions.
