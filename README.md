# Chamfer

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
   - **Multi-Model Tournament Races (`chamfer swarm race`)** pit multiple models (e.g. `ollama/qwen3.5:4b` vs `ollama/qwen3.5:9b` vs `ollama/gemma4:e4b`) against the same unit tests and select the lowest-token passing diff.
6. **Offline Self-Improvement & "Dreaming" Daemon (`chamfer-dreamd`):**
   - Active coding (**Wake**) passively logs episodes, context hit-rates, and human post-edit diffs into a SQLite WAL + Zstd content-addressed store.
   - A separate background OS process **`chamfer-dreamd`** (`chamfer dream`) runs offline via local Ollama ($0.00 API cost) to perform **NREM Rule Consolidation** (strictly capped at **$\le 200$ tokens per file scope** with utility/decay eviction), **Context Diet PageRank Calibration**, and **REM Sandboxed Worktree Replay**, complete with 1-command rollback (`chamfer dream revert`).
7. **Radical Token, Cost & Raw Wire I/O Transparency:**
   - `<1ms` pre-flight BPE token breakdown bar (`Sys | Dream | RepoMap | Deps | Slices | Spec/UT`), exact cached/reasoning/code output accounting, USD + Cloud-Reference-Equivalent pricing, and a **Verbatim HTTP Wire I/O Inspector** (`[i]` in TUI or `chamfer ledger inspect <turn-id>`).
8. **Ollama-First Multi-LLM, GitHub/GitLab Forges, Agent Skills & `lm-evaluation-harness`:**
   - Native streaming adapters for **Ollama** (including Ollama 0.40+ `think` control & `prompt_eval_cached_count`), **OpenAI-compatible** (`vLLM`, `llama.cpp`, `OpenRouter`, `DeepSeek`, `OpenAI`), **Anthropic** (with `cache_control`), and **Google Gemini**.
   - Extensible `VcsForge` trait supporting **GitHub**, **GitLab**, and **Custom TOML CLI Forges**, embedding collapsible **Token & Verification Receipts** into PRs/MRs.
   - Bundled open-standard **`SKILL.md`** packages (`chamfer skill install`) + headless JSON/NDJSON receipts (`chamfer exec --output json`) so external orchestrator agents can invoke Chamfer directly.
   - Built-in **`EleutherAI/lm-evaluation-harness`** OpenAI-compatible proxy (`chamfer serve`).

---

## Quickstart

```bash
# Build release binaries (`chamfer` and `chamfer-dreamd`)
cargo build --release

# Inspect local Ollama models (VRAM, MLX/GGUF runner, thinking support) & profiles
./target/release/chamfer models

# Run a surgical code-generation task in a sandboxed Git worktree
./target/release/chamfer run "Add saturating_mul helper and unit test" --model ollama/qwen3.5:9b

# Headless JSON mode for external AI agents & CI pipelines
./target/release/chamfer exec --prompt "Implement clamp_u32" --files src/lib.rs --output json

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

## Empirical Benchmarks & Competitive Comparisons

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full methodology, static code-quality scoring (`cargo clippy`, `ruff`, McCabe Cyclomatic Complexity), multi-model local evaluations (`ollama/qwen3.5:9b` vs. Xiaomi `ollama/mimo-v2.6:9b` vs. Raw Ollama), comparisons against **published leaderboards & SWE-bench harness token studies**, and Chamfer's **v0.2 benchmark-driven upgrades**:

- **RepoMap + AST Span Slicing (`chamfer bench repomap`):** **`100%` (`4/4`) Top-1 localization** and **`-77.1%` input token reduction** (`2,867` vs. `12,512` tokens) across Chamfer's 43-file workspace at `0` LLM token cost.
- **`BigCodeBench-Hard v0.1.4` (`eval/run_bigcodebench_hard.py --use-exec`):** **`36.0%` Pass@1 / `40.0%` Pass@2** (`50.0%` on the 10-task A/B slice vs. `20.0%` Raw Ollama) with local `ollama/qwen3.5:9b` (`$0.00`)—beating published `Qwen2.5-Coder-32B` (`30.8%`), `GPT-4o` (`~31%`), and `Gemini 2.5 Pro` (`~34%`), and matching `Claude 3.7 Sonnet` (`35.8%`) at Pass@1.
- **`SWE-bench Verified` (`django` & `sympy` 1,500–2,500+ file repos, zero file hints):** **`25.0%` (`2/8`) blind issues resolved** on the 8-issue matched slice (**`16.7%` [`2/12`]** across the expanded 12-issue set, up from `0.0%` in `v0.1`) and **`62.5%` (`5/8`; `41.7%` across 12) exact blind gold-file localization** while averaging **`12,922–16,104` total tokens/issue** (`8,946` & `9,351` tok on solved)—**`62×–230×` fewer tokens/issue** than `Claude Code` (`1M–3M+`), `OpenHands` (`1M–2.5M`), and `SWE-agent` (`500k–1.2M`).
- **`Aider Polyglot` (`Rust` + `Python`, `chamfer bench polyglot`):** **`16.7%` Pass@1 / `33.3%` Pass@2** on the 6-task slice with **`100.0 / 100` static code quality** on solved tasks (`rust::accumulate` & `python::affine-cipher`), **`0` edit-parse errors**, and **`21.0%` MLX KV-cache reuse** at `$0.00` offline.
- **`CRUST-Bench` Multi-File C → Safe Rust Migration (`chamfer migrate` / `chamfer bench crust`):** **`100%` `0 unsafe` enforcement**, **`0-ms` Tree-sitter public signature protection**, **`-57.0%` repair token savings** via early compiler-stall stopping, strictly bounded **`O(1)` `< 6.6k` peak single-wave input tokens**, and crash-resumable `.chamfer/migrations/<id>.toml` Git wave checkpoints.
- **Offline Dreaming Self-Improvement (`eval/run_dream_ab.py` / `chamfer-dreamd`):** Controlled held-out A/B on unseen tasks jumped from **`0.0%` (`0/3` Cold) → `100.0%` (`3/3` first-shot Pass@1, `0` retries)** after `9.8s` offline consolidation (`72` tokens of path-scoped rules, strictly under the `200`-token ceiling), cutting total tokens by **`-59.4%`** and wall-clock latency by **`-44.3%`**.
- **4-Model Local MLX Tournament Race (`eval/run_swarm_race_bench.py` / `chamfer swarm race`):** Pitting `qwen3.5:4b`, `qwen3.5:9b`, Xiaomi `mimo-v2.6:9b`, and Google `gemma4:e4b` solved **`75.0%` (`3/4`)** of tasks with `0` unified-memory swap thrashing, crowning `qwen3.5:4b` (`3.97 GB`) winner on `2/3` solved tasks in **`932–992` tokens** (`4.6×` fewer tokens than `9B`).

```bash
# Run built-in RepoMap, BigCodeBench-Hard, Aider Polyglot, SWE-bench Verified, & CRUST-Bench suites
./target/release/chamfer bench repomap
eval/.venv/bin/python eval/run_bigcodebench_hard.py --model qwen3.5:9b --limit 25
./target/release/chamfer bench polyglot --model ollama/qwen3.5:9b --languages rust,python --limit-per-lang 12
eval/.venv/bin/python eval/run_swebench_verified.py --model ollama/qwen3.5:9b --limit 8
./target/release/chamfer bench crust --model ollama/qwen3.5:9b --projects libbeaufort,CircularBuffer,bitset,chtrie
```

## Evaluating with `EleutherAI/lm-evaluation-harness`

```bash
chmod +x eval/lm_eval/run_lm_eval_ab.sh
./eval/lm_eval/run_lm_eval_ab.sh qwen3.5:4b mbpp 25
```

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
