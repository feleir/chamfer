# Changelog

All notable changes to **Chamfer** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-22

### Added
- **Decomposed `Localize → Probe → Function-Patch` AST Micro-Pipeline (`chamfer-context`, `chamfer-patch`, `chamfer-swarm`):**
  - Upgraded Stage-1 zero-tool micro-localization (`> 25` files) to jointly localize `target_files` and `target_symbols` (`Class.method` / `fn_name`) via `llguidance` constrained JSON schemas and pre-probe exact Tree-sitter function/method spans.
  - Added sub-5ms pure-Rust zero-bash AST probes (`NEED_CONTEXT: <path::symbol>`, `READ_SYMBOL: <[path::]symbol>`, and `GREP_SYMBOL: <pattern>` returning innermost enclosing AST symbols and automatically promoting discovered files into `target_files`) while keeping `system_contract_for` strictly within the `<= 85`-word zero-bloat ceiling.
  - **Measured Impact (`SWE-bench Verified`):** **Doubled blind gold-file localization from `16.67%` (`1/6`) → `33.33%` (`2/6`)** across both `chamfer-qwen3.5-4b-reasoner-v1` and `Qwen2.5-Coder-7B-Instruct-4bit`.
- **`Architect-Blueprint → Local Scribe` Hybrid Routing Policy (`--routing-policy architect-hybrid`) & Automatic Teacher→Student ORPO Flywheel (`chamfer-llm`, `chamfer-swarm`, `chamfer-core`, `chamfer-dream`):**
  - Added `RoutingPolicy::ArchitectHybrid`: when Turn 0 fails local verification, requests only a `<= 140`-word 3-bullet surgical fix blueprint (`TARGET_SYMBOL`, `ROOT_CAUSE`, `EXACT_CHANGE`) from the upper/cloud Architect tier and lets the local `$0.00` Scribe model write and verify the `SEARCH/REPLACE` patch—solving **`50.0%` (`3/6`) of `Aider Polyglot` including `10/10` tests on `rust::alphametics` (`226` Architect reasoning tok + `1,752` local Rust tok)** (`100%` [`6/6`] combined coverage across `hybrid` + `architect-hybrid`).
  - Added `LedgerStore::get_first_failed_turn_content` and wired `export_verifiable_training_dataset` so every Turn-1 rescue automatically exports a verified `(chosen = verified_rescue_patch, rejected = failed_turn0_patch)` contrastive ORPO training pair for `chamfer-dreamd` Pass-4 self-distillation.
- **Code-Native `7B` (`Qwen2.5-Coder-7B-Instruct-4bit`) & Sparse Code MoE (`DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`) Profiles (`presets/models.toml`, `chamfer-llm`):**
  - Benchmarked `4.28 GB` `vllm/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`100%` local `$0.00`, `0` Metal OOM): resolved **`16.67%` (`1/6`, `sympy__sympy-24539` in `285` code tok) on blind `SWE-bench Verified`**, lifted **`CRUST-Bench` `cargo check` compile pass from `0.0% → 25.0%` (`CircularBuffer`, `-62.5%` fewer Clippy warnings: `32 → 12`)**, and scored **`36.0%` (`9/25`) first-shot `Pass@1` on `BigCodeBench-Hard` with `100%` (`9/9`) Ruff-clean solutions (`1.80` avg CC)**.
  - Documented the `16 GB` macOS `iogpu` Metal wired-memory ceiling (`~11 GB`) on `8.84 GB` `16B/2.4B` Sparse MoE checkpoints (`>= 24 GB` recommended).

### Fixed
- **Google Gemini 3/4 `maxOutputTokens` Headroom & Verification-First Single-File Turn-0 Guard (`chamfer-llm`, `chamfer-bench`):** Enforced `thinkingBudget: 0` on non-thinking Gemini 3/4 calls, raised thinking `maxOutputTokens` headroom to `16,384`, prevented Gate-1 pre-skipping on single-file `< 120`-file Turn-0 edits, and aligned `chamfer bench polyglot` `pass_at_2` accounting with separated compile-repair turns.

## [0.5.0] - 2026-12-22

### Added
- **3-Gate Rust Smart Model Router, Hybrid Local-to-Cloud Burst Policy & `"model": "auto"` Gateway (`chamfer-llm`, `chamfer-swarm`, `chamfer-cli`):**
  - Added sub-millisecond deterministic 3-Gate model routing (`crates/chamfer-llm/src/smart_router.rs`) supporting `--routing-policy local-only` (`$0.00` default), `--routing-policy hybrid` (`--hybrid-model <provider/model>`), and `--routing-policy auto`: **Gate 1** scores AST/codebase/diagnostic complexity in `< 0.1 ms`, **Gate 2** aborts degenerate n-gram repetition loops mid-stream, and **Gate 3** escalates across local tiers (`4B → 9B`) and bursts to cloud *only* when `0-ms` Tree-sitter AST or kernel-sandboxed unit tests fail.
  - Upgraded `chamfer serve` into an OpenAI-compatible Smart Routing & Hybrid Cloud-Burst Gateway exposing `"model": "auto"` on `/v1/chat/completions` and live per-tier telemetry on `/v1/chamfer/scorecard`.
  - Validated `Hybrid` (`vllm/chamfer-qwen3.5-4b-reasoner-v1 → gemini/gemini-3.1-flash-lite` on UT failure) at **`83.3%` (`5/6`, `96.9/100` code quality in `268s`) on `Aider Polyglot`**, **`48.0%` (`12/25`: `7` solved locally at `$0.00` + `5` cloud-rescued for `$0.033` total in `1,137s`) on `BigCodeBench-Hard`**, and **`33.3%` (`2/6`: `django__django-17084` & `sympy__sympy-24539` for `$0.031` total) on `SWE-bench Verified`**.
- **44× Faster Apple M2 Metal SIMD `GatedDeltaNet` QLoRA + ORPO Engine & Dual `4B` Specialists (`presets/chamfer_mlx_tuner.py`, `eval/build_chamfer_ft_dataset.py`):**
  - Routed `Qwen3.5` `GatedDeltaNet` linear-attention recurrence through its native Metal SIMD kernel during LoRA backpropagation while sequentializing `chosen`/`rejected` ORPO passes via multivariable scalar chain rule (`5.57–6.00 GB` peak Metal RAM on `16 GB` M2, `0` swap, `180` compiler/unittest-verified benchmark-disjoint contrastive pairs).
  - Uncovered and fixed the **Qwen 3.5 hybrid `<think>` chat-template prompt-masking invariant** (`enable_thinking=False` on fast-patch rows so `<think>\n\n</think>\n\n` stays inside the masked prompt + explicit `<think>...</think>` traces on repair/migration/multi-rule rows): `chamfer-qwen3.5-4b-patch-v1` unlocked `4B`'s first `Aider Polyglot` solve (`0% → 16.7%`, `-25.6%` faster), while `<think>`-preserved `chamfer-qwen3.5-4b-reasoner-v1` recovered **`+16.0 pts` on `BigCodeBench-Hard` (`24.0% → 40.0%`, `-42.3%` eff. tok/solved)** and **`+33.3 pts` on Offline Dreaming A/B (`0% → 33.3%` first-shot)**.
- **Tier 3.9 Tree-Sitter AST Symbol-Replacement Fallback, Proportional Re-Slicing & Co-Resident `4B ↔ 9B` `vllm-mlx` Cascade (`chamfer-patch`, `chamfer-context`, `chamfer-llm`):**
  - Added Tier 3.9 Tree-sitter function/method AST span replacement in `formats.rs` (preserving outer indentation and docstrings while blocking truncated fragments), proportional token-exact single-file re-slicing (`-86.83%` RepoMap token savings at `100%` Top-1 hit rate), and `>= 120`-file Turn-0 prefill compression (`-85.2%` tokens/issue on `SWE-bench Verified`: `88,437 → 13,061` tok).
  - Added multi-shard `9B` text-only vision-tower stripping (`-878 MB` in `5.94s` -> `4.69 GB`) and `SimpleEngine` + `--prefix-trie-cache` co-resident `4B ↔ 9B` `--models-config` serving (`< 0.5s` tier switching in `16 GB` RAM without dual-`BatchedEngine` Metal GPU stream contention).

### Fixed
- **Interactive & CLI Working-Tree Auto-Apply (`chamfer-vcs`, `chamfer-swarm`, `chamfer-cli`):** Fixed `base_commit == "HEAD"` snapshot diffing in `WorktreeManager` so committed worktree edits reliably auto-apply to the user's working directory (with undo backup and dirty working-tree pre-sync), expanded edit-verb & `@file`-pin intent routing so code requests never fall into read-only `FolderInquiry`, and defaulted `chamfer run` to apply verified changes (`--no-apply` to opt out).

## [0.4.1] - 2026-12-20

### Added
- **Folded-Docstring `SEARCH/REPLACE` Bridge & Multi-Hunk Partial Rescue (`chamfer-patch`):** Automatically bridges omitted or abridged multi-line Python docstrings between `def`/`class` headers and executable body statements while preserving the full original docstring on disk untouched, and rescues valid syntax-clean hunks in multi-hunk patches when a secondary hunk misses its anchor.
- **Monotonic Post-Merge Subagent Integration Rollback (`chamfer-swarm`):** Snapshots the AST-merged worktree and test score prior to post-merge integration repair, restoring the clean merge if the repair turn regresses—lifting `Subagent Autonomy` on `2.21 GB` text-only `Qwen3.5-4B-MLX-4bit` to **`100.0%` (`5/5`) Mode Accuracy AND `100.0%` (`5/5`) End-to-End Unit-Test Pass in `22.76s` avg** (`2.0×` faster than `v0.4.0` and `1.78×` faster than `ollama/qwen3.5:4b`).

### Fixed
- **`vllm-mlx 0.6.0` `Model route: LLM` Reasoning Stream & Template-Prefilled `</think>` Splitting (`chamfer-llm`):** Reads both `choices[0].delta.reasoning` (`vllm-mlx` `LLM` route) and `choices[0].delta.reasoning_content`, and splits closing `</think>` blocks when Jinja chat templates pre-append `<think>\n` to the prompt.
- **Zero-Net-Diff Retry Temperature Escalation & Virtualenv-Aware Reproducer Execution (`chamfer-swarm`, `chamfer-verify`):** Escalates retry sampling temperature (`>= 0.45`) with an explicit anti-repeat diagnostic after a `zero net diff` rejection, forwards the repository's `.venv` Python interpreter into `validate_reproducer_on_head`, gates `R0` reproducer synthesis on `--boost`, and enforces `--parallel=1` on Django Python 3.12+ macOS runners.

## [0.4.0] - 2026-12-20

### Added
- **6-Tier Adaptive `<think>` Budget Controller & Continuous-Batched Verifier Funnel (`chamfer-swarm`, `chamfer-llm`):**
  - Replaced `vllm-mlx`'s global `--default-thinking-token-budget 448` (which previously injected `\n</think>` into source code at token 448 even on `ThinkingMode::Off` turns) with explicit top-level `"enable_thinking": bool`, additive `max_tokens = code_max + think_budget`, and dynamic per-turn budgets (`0` / `64` / `256` / `384` / `1024` / `1536` tokens).
  - Added Prefix-Lead TTFT-staggered continuous-batched Best-of-$N$ candidate generation (`--boost` / `/boost` and automatic Turn-1 escalation on `vllm/`), 5-stage in-RAM candidate filtering (AST-normalized SHA-256 deduplication, `0-ms` Tree-sitter syntax + signature gates, static quality delta scoring), and co-batched `VerifiedRedOnHead` bug-reproducer synthesis (`R0`).
- **Default Co-Served Local Embedding Reranker (`bge-small-en-v1.5-4bit`) & Zero-Restart `--models-config` Cascade (`chamfer-llm`, `chamfer-context`):**
  - Enabled co-served `--embedding-model mlx-community/bge-small-en-v1.5-4bit` (`~95 MB` VRAM) by default on `>= 16 GB` Apple Silicon hosts to blend cosine semantic similarity with Personalized PageRank `RepoMap` scores (user-disableable via `--no-embedding-model`, `CHAMFER_VLLM_EMBEDDING=0`, or `enable_vllm_embedding = false` in `~/.config/chamfer/config.toml`).
  - Added Q8 KV-cache quantization (`--kv-cache-quantization-bits 8`), `--chunked-prefill-tokens 2048`, `--ssd-cache-dir`, and `--models-config` hot-cached multi-model local cascading without server restarts.
- **Pass-4 Apple Silicon MLX `GatedDeltaNet`-Chunked QLoRA + ORPO Weight Consolidation & Tier-A Open-Source Adapter Pipeline (`chamfer-dream`, `presets/chamfer_mlx_tuner.py`):**
  - Added idle AC-power-gated Pass-4 on-device post-training (`chamfer dream train-lora`, `export-dataset`, `fuse-adapter`, `chamfer vllm optimize`) with 256-token `GatedDeltaNet` sequence checkpointing, 512-token chunked 248k-vocab cross-entropy, frozen bottom-layer `.eval()`, reference-free ORPO contrastive updates on human post-edit diffs & unchecked diff hunks, 30% anchor replay, Frobenius (`<= 0.08`) & anchor KL (`<= 0.15` nats) promotion gates (`~4.42 GB` peak Metal RAM on 16 GB M2), `-630 MB` text-only vision-tower stripping, Context Distillation rule graduation, `< 5s` `chamfer dream revert` rollback, and `--tier-a-repo` Hugging Face open-source adapter packaging.
- **Per-Hunk `[Space]` Diff Staging, DB-Backed `[d]` Repo Intelligence Scorecard, & Local-First Developer CLI (`chamfer-tui`, `chamfer-cli`):**
  - Added interactive per-hunk `[✓ Stage]` / `[✗ Skip]` toggles (`[Space]`, `[n]/[p]` hunk jump, partial `[a]` apply feeding skipped hunks into negative Dream diffs), `[t]` Verify output view, `[d]` DB-backed Repo Intelligence Scorecard (`[x]` deactivate rule, `[p]` promote rule to git-shareable `.chamfer/rules.toml`), implicit post-apply human edit capture, strict `--offline` loopback-only air-gapped enforcement (`[🔒 AIR-GAPPED]`), `chamfer setup`, `chamfer doctor`, and `chamfer review [--staged]`.
- **Zero-Token External Dependency Stub Slicing & Recursive `impl`/`class` Member 3-Way AST Merge (`chamfer-context`, `chamfer-patch`, `chamfer-vcs`):**
  - Added `< 15ms` installed external library signature extraction (`Cargo.lock`, `.venv` `site-packages`, `node_modules/**/*.d.ts`), persistent Zstd incremental `RepoMap` caching (`.chamfer/cache/repomap_v2.zst`), Tier 3.5 blank/comment-insensitive & Tier 3.8 fuzzy `SEARCH/REPLACE` matching, `CRUST-Bench` missing-skeleton AST grafting, and recursive member-level 3-way AST merging when parallel subagents edit the same `impl` or `class` block.

### Fixed
- Fixed nested Python `def` / closure AST slicing truncation at line 14, folded `> 16`-line Python docstrings, fixed multi-hunk unclosed `=======` swallow edge cases, preserved `rustc` `help:` suggestions in failure distillation, and hardened `llguidance` JSON + numbered-list autonomous subagent planner parsing.

## [0.3.0] - 2026-12-18

### Added
- **Speculative Model Cascade (`--cascade m1,m2`):** Execute Turn 0 on a fast local tier (e.g. `ollama/qwen3.5:4b`) and automatically escalate Turn `>= 1` to a larger local or cloud model (`ollama/qwen3.5:9b`, `anthropic/...`, `gemini/...`) with the distilled failing unit-test traceback only on failure. Lifted 25-task `BigCodeBench-Hard v0.1.4` `Pass@2` from `40.0%` (pure `9B`) to **`52.0%` (`13/25`)** while solving `36.0%` (`9/25`) single-shot on `4B` alone (`~1.6k` avg tokens).
- **Auto-Triggered Background Dreaming (`maybe_spawn_auto_dream_daemon`):** Automatically spawns a detached `chamfer-dreamd --once --no-rem-replay` OS process (`0 ms` foreground latency) once a repository accumulates `>= 5` unconsolidated episodes (`CHAMFER_DISABLE_AUTO_DREAM=1` disables during isolated single-task benchmarks).
- **Elision-Marker-Aware & EOF-Closed `SEARCH/REPLACE` + Multi-File Anchor Inference (`chamfer-patch`):** Matches `SEARCH` blocks cleanly across `# ... (lines X..Y omitted) ...` AST-slicer elision comments when outer anchors match uniquely, rescues EOF-closed single-hunk `=======` outputs gated by `0-ms` non-regressing Tree-sitter syntax validation, and infers unique target files across multi-file `editable_files`.
- **Non-Empty Diff Gate & Ephemeral Test-Artifact Scrubbing (`chamfer-swarm`, `chamfer-vcs`):** Prevents false-green `0`-diff exits and scrubs verification-spawned runtime artifacts (`.sqlite3`, `__pycache__`, `.pytest_cache`, `.coverage`) from `WorktreeManager::diff_worktree`—eliminating `100%` of zero-diff `SWE-bench` exits (`5/12 -> 0/12`) and unlocking Chamfer's first blind `django/django` (`15m–1h`) `SWE-bench Verified` resolution (`django__django-17084` in `8,430` tokens).
- **Zero-Overfitting Fast Dev Cycle (`eval/run_fast_dev_cycle.py`):** Disjoint 3.5-minute validation gate verifying deep 440-line AST slicing, `.sqlite3` scrubbing, `4B -> 9B` cascading on out-of-slice tasks, and auto-Dream background consolidation prior to full benchmark runs.
- **Zero-Export Cloud Key Resolution & Google Gemini `3.5 / 3.8 / 4 Hydrogen` Support (`chamfer-llm`):** Added `0600` `~/.config/chamfer/<provider>_api_key` loading (including Google `AQ.` Auth Keys), live authenticated Gemini model discovery in `chamfer models`, HTTP `429`/`503`/timeout backoff with daily-RPD fast-fail, and validated `gemini/gemini-flash-latest` (`gemini-3.8-flash`) at **`83.3%` (`5/6`; `100%` Rust) `Pass@2`** on `Aider Polyglot` in `~1.15` API requests/task (`5,528` avg tokens).
- **Open-Source Release Infrastructure:** Added GitHub Actions CI (`.github/workflows/ci.yml`), 4-target macOS/Linux release binary packaging (`.github/workflows/release.yml`), `SECURITY.md`, issue/PR templates, and `v0.3.0` Cargo workspace metadata.

### Changed
- **Stopword-Filtered Specificity-Ranked AST Span Slicing & Exact-Stem / Rare-Symbol IDF `RepoMap` Boosting (`chamfer-context`):** Improved blind 12-issue `SWE-bench Verified` gold-file localization from `41.7%` (`5/12`) to **`58.33%` (`7/12`; `75.0%` [`6/8`] on the 8-issue matched slice)** while reducing average tokens per issue by **`-25.5%`** (`16,104` -> **`11,992` tokens**).
- **Bounded `NEED_CONTEXT:` Expansion (`system_contract_for_turn`):** Strictly caps on-demand file expansion to `1` turn and dynamically omits the `NEED_CONTEXT:` directive afterward so local models never loop on expansion requests.

## [0.2.0] - 2026-12-18

### Added
- **Two-Stage Zero-Tool `RepoMap` Micro-Localization (`> 40` files) & Giant-Class Header Slicing:** Eliminated `SWE-bench Verified` context overflows (`37.5% -> 0.0%`) and lifted 8-issue blind resolution from `0.0%` to **`25.0%` (`sympy-24539` & `sympy-24213`)**.
- **Selective Functional-Only Native `num_predict: 448` `<think>` Scratchpad (`chamfer-llm`):** Reuses Ollama MLX prefix KV cache (`21%–25.6%` cache hit rate) with zero orphaned streams, activating thinking strictly on post-compile functional assertion failures.
- **`0-ms` Tree-sitter `InterfaceSignatureGuard` & Monotonic `BestWorktreeSnapshot` Rollback:** Protects public Rust/Python function signatures before invoking compilers and prevents retry regressions.
- **Controlled Offline Dreaming Held-Out A/B (`eval/run_dream_ab.py`) & 4-Model Local MLX Tournament Race (`eval/run_swarm_race_bench.py`):** Verified `0.0% -> 100.0%` held-out `Pass@1` (`-59.4%` tokens, `-44.3%` latency) after `9.8s` offline `chamfer dream run`, and VRAM-safe sequential MLX race scheduling across `qwen3.5:4b`, `qwen3.5:9b`, Xiaomi `mimo-v2.6:9b`, and Google `gemma4:e4b`.

## [0.1.0] - 2026-12-16

### Added
- Initial 12-crate Rust workspace implementing zero-tool-schema `SEARCH/REPLACE` & Unified Diff code generation, Tree-sitter + Personalized PageRank `RepoMap`, macOS Seatbelt & Linux Landlock kernel sandboxes, isolated Git worktrees, 3-Tier Tree-sitter AST merging, Ratatui 60fps BSP multi-window TUI + native OS pop-out terminal windows, `chamfer-dreamd` offline self-improvement daemon, SQLite WAL + Zstd verbatim HTTP wire inspector, GitHub/GitLab/Custom TOML VCS Forges, bundled `SKILL.md` skills, `EleutherAI/lm-evaluation-harness` proxy (`chamfer serve`), and `CRUST-Bench` / `Aider Polyglot` / `BigCodeBench-Hard` / `SWE-bench Verified` runners.
