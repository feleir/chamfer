# Changelog

All notable changes to **Chamfer** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
