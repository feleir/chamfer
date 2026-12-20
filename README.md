# Chamfer

[![CI](https://github.com/feleir/chamfer/actions/workflows/ci.yml/badge.svg)](https://github.com/feleir/chamfer/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.3.0-blue.svg)](CHANGELOG.md)
[![Rust 2024](https://img.shields.io/badge/rust-1.87%2B%20(2024)-orange.svg)](Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](LICENSE-MIT)

**Chamfer** is an open-source, ultra-low-token, pure code-generation agentic harness written in **Rust**.

Instead of treating the LLM as an operating system—stuffing 15,000+ tokens of JSON tool schemas, MCP catalogs, embedded skills, and append-only bash transcripts into every prompt—**Chamfer moves all deterministic mechanics into compiled Rust** and lets the LLM do strictly one thing: **emit surgical plain-text code edits**.

---

## Core Capabilities

1. **Zero-Tool-Schema Token Minimalism:**
   - Plain-text `SEARCH/REPLACE` and context-anchored Unified Diff protocols avoid the 15%–25% JSON escaping tax and coding accuracy degradation of tool-call wrappers.
   - **Tree-sitter + Personalized PageRank (`petgraph`) RepoMap** and **AST Span Slicing** send only target symbol spans plus upstream type/function signatures—cutting input context tokens by **55%–80%**.
   - **Stateless Bounded-Context Micro-Turns** scale linearly $O(N)$ instead of quadratically $O(N^2)$.
2. **Multi-Window Visibility Without `tmux` or `zellij`:**
   - Built-in **60fps Ratatui Binary Space Partitioning (BSP) Tiling Window Manager** (`--tui`) displaying live streaming diffs, pre-flight/post-turn token gauges, and unit-test badges for every swarm agent simultaneously.
   - **Native OS Terminal Pop-Out Windows** (`[w]` key or `--os-windows`) spawning standalone Ghostty, WezTerm, Kitty, Alacritty, iTerm2, macOS `Terminal.app`, GNOME Terminal, or Windows Terminal windows synchronized over a local Unix Domain Socket (`.chamfer/run/<session>.sock`).
3. **Unprivileged OS Kernel Sandboxing & Isolated Git Worktrees:**
   - Every agent edits inside a dedicated, inspectable Git worktree folder (`.chamfer/worktrees/<session>/<agent>/`).
   - Compiler and unit-test verification runs inside **macOS Seatbelt** or **Linux Landlock** kernel sandboxes denying network access, protecting `~/.ssh` / `~/.aws` / `~/.gnupg`, and locking `.git` metadata Read-Only (preventing `core.fsmonitor` / hook escapes).
4. **Anti-Tampering Spec-Driven Development (SDD) & TDD Loop:**
   - Supports `.spec.toml` and EARS `.spec.md` contracts (`chamfer spec`).
   - Dual-Track **Red → Kernel-Locked Green** execution mounts standalone test files **Read-Only** at the OS sandbox boundary and hashes inline Rust `#[cfg(test)]` AST blocks so agents cannot weaken or delete assertions.
   - Rust `cargo test` and Python `pytest` failure distillers compress 10,000-token logs into ~100-token assertion spans.
5. **Zero-Chatter Swarms & 3-Tier Structural AST Merging:**
   - **Contract DAG Swarms (`chamfer swarm dag`)** coordinate parallel subagents via typed file-ownership contracts rather than verbose group chat, then combine branches via **Tier-1 Git Merge → Tier-2 Pure-Rust Tree-sitter 3-Way AST Merge → Tier-3 Sandboxed Integrator**.
   - **Multi-Model Tournament Races (`chamfer swarm race`) & Speculative Model Cascades (`--cascade`)** pit multiple models (e.g. `ollama/qwen3.5:4b` vs `ollama/qwen3.5:9b` vs `ollama/gemma4:e4b`) against the same unit tests or run Turn 0 on fast `4B` and automatically escalate Turn `>= 1` to `9B` (or cloud) only on failure.
6. **Offline & Auto-Triggered Self-Improvement "Dreaming" Daemon (`chamfer-dreamd`):**
   - Active coding (**Wake**) passively logs episodes, context hit-rates, and human post-edit diffs into a SQLite WAL + Zstd content-addressed store.
   - A separate background OS process **`chamfer-dreamd`** (`chamfer dream`, also auto-triggered in the background every `5` unconsolidated episodes) runs offline via local Ollama ($0.00 API cost) to perform **NREM Rule Consolidation** (strictly capped at **$\le 200$ tokens per file scope** with utility/decay eviction), **Context Diet PageRank Calibration**, and **REM Sandboxed Worktree Replay**, complete with 1-command rollback (`chamfer dream revert`).
7. **Radical Token, Cost & Raw Wire I/O Transparency:**
   - `<1ms` pre-flight BPE token breakdown bar (`Sys | Dream | RepoMap | Deps | Slices | Spec/UT`), exact cached/reasoning/code output accounting, USD + Cloud-Reference-Equivalent pricing, and a **Verbatim HTTP Wire I/O Inspector** (`[i]` in TUI or `chamfer ledger inspect <turn-id>`).
8. **Ollama-First Multi-LLM, GitHub/GitLab Forges, Agent Skills & `lm-evaluation-harness`:**
   - Native streaming adapters for **Ollama** (including Ollama 0.40+ `think` control & `prompt_eval_cached_count`), **OpenAI-compatible** (`vLLM`, `llama.cpp`, `OpenRouter`, `DeepSeek`, `OpenAI`), **Anthropic** (with `cache_control`), and **Google Gemini**.
   - Extensible `VcsForge` trait supporting **GitHub**, **GitLab**, and **Custom TOML CLI Forges**, embedding collapsible **Token & Verification Receipts** into PRs/MRs.
   - Bundled open-standard **`SKILL.md`** packages (`chamfer skill install`) + headless JSON/NDJSON receipts (`chamfer exec --output json`) so external orchestrator agents can invoke Chamfer directly.
   - Built-in **`EleutherAI/lm-evaluation-harness`** OpenAI-compatible proxy (`chamfer serve`).

---

## Installation & Quickstart

```bash
# Option A: Install both `chamfer` and `chamfer-dreamd` locally via Cargo (Rust 1.87+)
cargo install --path crates/chamfer-cli
cargo install --path crates/chamfer-dream

# Option B: Build workspace release binaries in `./target/release/`
cargo build --release --bin chamfer --bin chamfer-dreamd

# Interactive Multi-Window Workspace: just `cd` into ANY folder and run `chamfer`!
#   • Talk continuously to Window [1] `main` — `main` answers repository questions in formatted Markdown,
#     executes tasks directly, and spins up `subagent-1..N` (merging via 3-Tier AST merge) when parallelizable
#   • Type `/` for live Slash-Command Palette, `@` for fuzzy workspace file autocomplete, `Up/Down` for history,
#     and paste multi-line snippets cleanly (smart `Ctrl+C` clears input -> cancels active turn -> double-press exits)
#   • Click any subagent or task window with the mouse (or Tab / Alt+1-9) to steer it; `[ + New Task ]` / Ctrl+N opens a window
#   • Review Delta-style numbered diffs: `[u]` / `/undo` reverts applied patches, `[y]` / `/copy` yanks to clipboard,
#     `Alt+M` toggles native terminal text selection, `[i]` inspects raw HTTP wire JSON, and `[?]` / `F1` opens the cheatsheet
#   • Type `/model` (type-to-filter picker!) or `/vllm start` / `chamfer --vllm mlx-community/Qwen3.5-4B-MLX-4bit` to switch
#     Ollama, Cloud, or auto-start Apple Silicon `vllm-mlx` with continuous batching (`/vllm stop` to turn off)
cd /path/to/your/project
chamfer

# Manage Apple Silicon `vllm-mlx` directly from the CLI (`list`, `start [hf-model]`, `status`, `stop`)
chamfer vllm list
chamfer vllm start mlx-community/Qwen3.5-4B-MLX-4bit   # or mlx-community/Qwen3.5-9B-MLX-4bit (~5.6 GB)
chamfer vllm stop

# Inspect local Ollama models (VRAM, MLX/GGUF runner, thinking support) & live cloud profiles
chamfer models

# Run a surgical code-generation task in a sandboxed Git worktree
./target/release/chamfer run "Add saturating_mul helper and unit test" --model ollama/qwen3.5:9b

# Headless JSON mode with Speculative 4B -> 9B Model Cascade (`--cascade`)
./target/release/chamfer exec \
  --prompt "Implement clamp_u32" \
  --files src/lib.rs \
  --cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b \
  --output json

# Multi-model Tournament Race across isolated sandboxed Git worktrees
./target/release/chamfer swarm race \
  --models ollama/qwen3.5:4b,ollama/qwen3.5:9b \
  --prompt "Implement binary_search" \
  --files src/lib.rs

# Install bundled SKILL.md skills into .agents/skills/
./target/release/chamfer skill install

# Run offline Dreaming self-improvement consolidation
./target/release/chamfer dream run --model ollama/qwen3.5:4b

# Audit cumulative Tokenomics and verbatim HTTP wire payloads
./target/release/chamfer ledger stats
./target/release/chamfer ledger turns
```

## Cloud, Free-Tier & Hybrid Local→Cloud `--cascade` Setup

Chamfer supports **100% offline Ollama** (`ollama/...`), **Google Gemini** (`gemini/...`, including new `AQ.` Auth Keys), **OpenRouter** (`openrouter/...`, including `:free` models), **DeepSeek** (`deepseek/...`), **Anthropic** (`anthropic/...`), and **OpenAI-compatible** endpoints (`openai/...`, `vllm/...`, `llamacpp/...`, GitHub Models, Groq).

Keys can be passed via standard environment variables (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) **or** stored once outside Git in `~/.config/chamfer/<provider>_api_key` (`chmod 600`) with zero shell `export` needed:

```bash
# Save a Gemini or OpenRouter key once outside Git (owner-only 0600 permissions)
mkdir -p ~/.config/chamfer
(umask 077 && printf '%s' 'YOUR_KEY' > ~/.config/chamfer/gemini_api_key)

# List both local Ollama MLX/GGUF models and live authenticated Gemini models
./target/release/chamfer models

# Direct online generation (e.g. Google Gemini 3.8 Flash via `gemini-flash-latest`)
./target/release/chamfer run "Implement feature" --model gemini/gemini-flash-latest

# Hybrid Local -> Cloud Cascade: local 9B tries Turn 0 ($0.00); escalates to Gemini/DeepSeek ONLY on failure!
./target/release/chamfer exec \
  --prompt "Fix edge case" \
  --cascade ollama/qwen3.5:9b,gemini/gemini-flash-latest \
  --verify-cmd "pytest -q" \
  --output json
```

Because Chamfer averages **~4.8k–12k tokens** and **~1.15 API requests per task**, an entire 25-task `BigCodeBench-Hard` or 12-repo `SWE-bench Verified` evaluation costs **`$0.00` on Free Tiers** or **`~$0.04–$0.07` total** on paid DeepSeek / Qwen3-Coder / Gemini Flash / GPT-4.1-mini APIs.

## How Chamfer Compares Against Other Agentic Harnesses

| Dimension | `Claude Code` | `OpenHands` (`CodeAct`) | `Aider` | `SWE-agent` | **`Chamfer v0.3` (Rust)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **System Prompt + Tool Schema Tax** | `15,000 – 31,000+` tok | `6,000 – 14,000` tok | `2,500 – 5,000` tok | `1,500 – 7,000` tok | **`63 – 96` tok (`160×–490×` smaller, `0` JSON tools)** |
| **Avg Total Tokens / `SWE-bench` Issue** | `1,000,000 – 3,000,000+` | `1,000,000 – 2,500,000` | `800,000+` | `500,000 – 1,200,000` | **`11,992` tok (`83×–250×` fewer tokens)** |
| **LLM API Requests / Task** | `20 – 60+` tool turns | `25 – 80+` bash turns | `2 – 8` chat turns | `15 – 45` bash turns | **`1.0 – 2.1` stateless micro-turns (`~1.15` on Polyglot; fits `20 RPD` Free Tiers)** |
| **Turn Scaling Across Long Horizons** | Quadratic $O(N^2)$ | Quadratic $O(N^2)$ | Growing chat | Growing trajectory | **Stateless $O(1)$ per turn (`< 6.6k` peak migration wave)** |
| **Blind Fault Localization (`2,500+` files)** | Multi-turn `grep`/`bash` | Multi-turn `bash` | RepoMap + chat | Multi-turn `find` | **Zero-tool Tree-sitter PageRank (`58.3%–75.0%` exact gold file)** |
| **Verification Sandbox** | Optional OS sandbox | Docker daemon | Host shell | Docker container | **Zero-daemon OS kernel sandbox (Seatbelt / Landlock) + Read-Only `.git` & tests** |
| **Multi-Agent Visibility** | Terminal / `tmux` | Web UI | Single CLI stream | Single CLI log | **Built-in 60fps Ratatui BSP TUI + Native OS Pop-Out Windows + Raw Wire Inspector** |
| **Self-Improvement ("Dreaming")** | Manual `CLAUDE.md` | None built-in | Manual rules | None built-in | **Auto-triggered `chamfer-dreamd` (`0% → 100%` held-out A/B, `<= 200`-tok cap + `revert`)** |

## Empirical Benchmarks & Competitive Comparisons

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full methodology, static code-quality scoring (`cargo clippy`, `ruff`, McCabe Cyclomatic Complexity), zero-overfitting fast development validation, multi-model local evaluations (`ollama/qwen3.5:4b → qwen3.5:9b` Speculative Cascade, `ollama/qwen3.5:9b`, Xiaomi `ollama/mimo-v2.6:9b`, Google `ollama/gemma4:e4b`, and Raw Ollama), comparisons against **published leaderboards & SWE-bench harness token studies**, and Chamfer's **`v0.1 → v0.2 → v0.3` benchmark-driven upgrades**:

- **RepoMap + AST Span Slicing (`chamfer bench repomap`):** **`100%` (`4/4`) Top-1 localization** and **`-77.1%` input token reduction** (`2,867` vs. `12,512` tokens) across Chamfer's 43-file workspace at `0` LLM token cost.
- **`BigCodeBench-Hard v0.1.4` (`eval/run_bigcodebench_hard.py --use-exec`):** **`36.0%` Pass@1 (`qwen3.5:4b` alone!) / `52.0%` Pass@2 (`13/25` with `--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`)** and **`36.0%` Pass@2 (`9/25`, `1.92` avg CC) on `2.85 GB` 4-bit `vllm/mlx-community/Qwen3.5-4B-MLX-4bit`** (`$0.00` offline)—beating published `Qwen2.5-Coder-32B` (`30.8%`), `GPT-4o` (`~31%`), `DeepSeek-V3` (`34.5%`), and `Claude 3.7 Sonnet` (`35.8%`).
- **`SWE-bench Verified` (`django` & `sympy` 1,500–2,500+ file repos, zero file hints):** **`25.0%` (`2/8`) blind issues resolved** on the 8-issue matched slice (**`16.7%` [`2/12`]** single-run on `9B`, plus **`58.3%` [`7/12`] exact gold-file localization and blind `sympy__sympy-24539` resolution in `9,322` tok / `74.1s` even on `2.85 GB` 4-bit `vllm/mlx-community/Qwen3.5-4B-MLX-4bit`!**), resolving **`django__django-17084`**, **`sympy__sympy-24213`**, and **`sympy__sympy-24539`** across `v0.2`–`v0.3` with **`0/12` zero-diff or `.sqlite3`-polluted exits** and **`11,992` avg tokens/issue** on `9B`—**`83×–250×` fewer tokens/issue** than `Claude Code` (`1M–3M+`) and `OpenHands` (`1M–2.5M`).
- **`Aider Polyglot` (`Rust` + `Python`, `chamfer bench polyglot`):** Local `qwen3.5` achieved **`16.7%` Pass@1 / `33.3%` Pass@2** (`100.0 / 100` quality, `25.6%` MLX KV-cache reuse at `$0.00`), while online **Google `gemini-3.8-flash` (`gemini/gemini-flash-latest`, `$0.00` AI Studio Free Tier)** jumped from **`66.7%` Pass@1 → `83.3%` (`5/6`) Pass@2** (**`100.0%` [`3/3`] on Rust**, rescuing `rust::alphametics` via Chamfer's sandboxed `cargo test` repair turn and solving `python::book-store` single-shot in **`5,528` avg tokens / `~1.15` API requests per task**—completing an entire 6-repo benchmark well inside Google's `20` requests/day Free-Tier limit).
- **`CRUST-Bench` Multi-File C → Safe Rust Migration (`chamfer migrate` / `chamfer bench crust`):** **`100%` `0 unsafe` enforcement**, **`0-ms` Tree-sitter public signature protection**, **`-57.0%` repair token savings** via early compiler-stall stopping, strictly bounded **`O(1)` `< 6.6k` peak single-wave input tokens**, and crash-resumable `.chamfer/migrations/<id>.toml` Git wave checkpoints.
- **Offline & Auto-Triggered Dreaming Self-Improvement (`eval/run_dream_ab.py` / `chamfer-dreamd`):** Controlled held-out A/B on unseen tasks jumped from **`0.0%` (`0/3` Cold) → `100.0%` (`3/3` first-shot Pass@1, `0` retries)** after `9.8s` offline consolidation (`72` tokens of path-scoped rules, strictly under the `200`-token ceiling), cutting total tokens by **`-59.4%`** and wall-clock latency by **`-44.3%`**, with automatic detached background spawning verified at `5` unconsolidated episodes.
- **4-Model Local MLX Tournament Race (`eval/run_swarm_race_bench.py` / `chamfer swarm race`):** Pitting `qwen3.5:4b`, `qwen3.5:9b`, Xiaomi `mimo-v2.6:9b`, and Google `gemma4:e4b` solved **`75.0%` (`3/4`)** of tasks with `0` unified-memory swap thrashing, crowning `qwen3.5:4b` (`3.97 GB`) winner on `2/3` solved tasks in **`932–992` tokens** (`4.6×` fewer tokens than `9B`).

```bash
# Run Zero-Overfitting Fast Dev Cycle, RepoMap, BigCodeBench-Hard, Aider Polyglot, SWE-bench Verified, & CRUST-Bench
eval/.venv/bin/python eval/run_fast_dev_cycle.py
./target/release/chamfer bench repomap
eval/.venv/bin/python eval/run_bigcodebench_hard.py --model-tag ollama/qwen3.5:4b,ollama/qwen3.5:9b --limit 25 --ab-limit 0 --use-exec
./target/release/chamfer bench polyglot --model gemini/gemini-flash-latest --languages rust,python --limit-per-lang 3
eval/.venv/bin/python eval/run_swebench_verified.py --model ollama/qwen3.5:9b --limit 12
./target/release/chamfer bench crust --model ollama/qwen3.5:9b --projects leftpad,libbeaufort,CircularBuffer,bitset,chtrie
```

## Evaluating with `EleutherAI/lm-evaluation-harness`

```bash
chmod +x eval/lm_eval/run_lm_eval_ab.sh
./eval/lm_eval/run_lm_eval_ab.sh qwen3.5:4b mbpp 25
```

## Documentation & Community

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md):** 12-crate workspace architecture, BSP TUI + OS pop-out windows, Tree-sitter PageRank RepoMap, OS kernel sandboxing, and `chamfer-dreamd` NREM/REM consolidation design.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md):** Full `v0.1 → v0.2 → v0.3` benchmark tables, static code quality scoring, and external leaderboard & SWE-bench harness token comparisons.
- **[CONTRIBUTING.md](CONTRIBUTING.md):** Zero-Prompt-Bloat & Zero-Overfitting engineering invariants, local dev checks, and extension seams.
- **[SECURITY.md](SECURITY.md):** macOS Seatbelt / Linux Landlock defense-in-depth boundaries and private vulnerability reporting.
- **[CHANGELOG.md](CHANGELOG.md):** Semantic release history (`v0.1.0` → `v0.3.0`).

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
