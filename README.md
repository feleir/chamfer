# Chamfer

[![CI](https://github.com/feleir/chamfer/actions/workflows/ci.yml/badge.svg)](https://github.com/feleir/chamfer/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.7.0-blue.svg)](CHANGELOG.md)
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
6. **Offline & Auto-Triggered Self-Improvement "Dreaming" Daemon + Apple Silicon MLX QLoRA/ORPO (`chamfer-dreamd`):**
   - Active coding (**Wake**) passively logs verified turns, context hit-rates, per-hunk diff staging choices, and implicit human post-edit diffs into a SQLite WAL + Zstd content-addressed store.
   - A separate background OS process **`chamfer-dreamd`** (`chamfer dream`, auto-triggered every `5` unconsolidated episodes) runs offline ($0.00 API cost) to perform **Pass 1 NREM Rule Consolidation** ($\le 200$ tokens/scope, promotable to git-shared `.chamfer/rules.toml`), **Pass 2 Context Diet PageRank Calibration**, **Pass 3 REM Sandboxed Replay**, and **Pass 4 Apple Silicon MLX `GatedDeltaNet`-Chunked QLoRA + ORPO Weight Consolidation** (`~4.42 GB` peak Metal RAM on 16 GB Macs, `-630 MB` text-only vision-tower stripping, Context Distillation rule graduation, `--tier-a-repo` Hugging Face packaging, and `< 5s` `chamfer dream revert`).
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

# Zero-Config Local AI Onboarding, 6-Point Health Audit & Sandboxed Git Review
chamfer setup                  # Hardware auto-tune (~/.config/chamfer/config.toml)
chamfer doctor                 # 6-point Hardware, vLLM-MLX/Co-Embedder, Sandbox & MLX LoRA scorecard
chamfer review --staged        # Local-first pre-commit / PR review (with strict `--offline` air-gap option)

# Interactive Multi-Window Workspace: just `cd` into ANY folder and run `chamfer`!
#   • Talk continuously to Window [1] `main` — `main` answers repository questions in formatted Markdown,
#     executes tasks directly, and spins up `subagent-1..N` (merging via 3-Tier AST merge) when parallelizable
#   • Type `/` for live Slash-Command Palette (`/model`, `/boost`, `/doctor`, `/review`, `/dream`, `/vllm`),
#     `@` for fuzzy workspace file autocomplete, `Up/Down` for history, and paste multi-line snippets cleanly
#   • Click any subagent or task window with the mouse (or Tab / Alt+1-9) to steer it; `[ + New Task ]` / Ctrl+N opens a window
#   • Per-hunk interactive diff staging: `[Space]` toggles `[✓ Stage]` / `[✗ Skip]` per hunk (`[n]/[p]` jumps hunks,
#     `[a]` applies staged hunks while feeding skipped hunks into negative Dream learning!), `[t]` opens Verify view,
#     `[d]` opens the DB-backed Repo Intelligence Scorecard (`[x]` deactivate rule, `[p]` promote to `.chamfer/rules.toml`),
#     `[u]` / `/undo` reverts applied patches, `[y]` / `/copy` yanks to clipboard, `[i]` inspects raw HTTP wire JSON
#   • Co-served `bge-small-en-v1.5-4bit` (~95 MB) semantic RepoMap reranking is enabled by default on >=16 GB Apple Silicon Macs
#     (disable anytime with `--no-embedding-model`, `CHAMFER_VLLM_EMBEDDING=0`, or `chamfer setup --disable-embedding`)
#   • Pass `--offline` (`CHAMFER_OFFLINE=1`) for strict loopback-only air-gapped execution (`[🔒 AIR-GAPPED]`)
cd /path/to/your/project
chamfer

# Manage Apple Silicon `vllm-mlx` (`list`, `start [--speculative]`, `quantize-mixed`, `bench-speculative`, `optimize`, `status`, `stop`)
chamfer vllm list
chamfer vllm start chamfer-qwen2.5-coder-7b-v1 --speculative      # 35.3–40.6 tok/s (2.04x GEMV->GEMM, 4.72 GB Metal RAM)
chamfer vllm start chamfer-qwen2.5-coder-14b-mixed34 --speculative # 14.7B in 7.24 GB Metal RAM at 20.3–23.4 tok/s on 16 GB Macs!
chamfer vllm quantize-mixed mlx-community/Qwen2.5-Coder-14B-Instruct-4bit --recipe mixed_3_4 --alias my-coder-14b-mixed34
chamfer vllm bench-speculative chamfer-qwen2.5-coder-7b-v1
chamfer vllm optimize mlx-community/Qwen3.5-4B-MLX-4bit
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

# Run offline Dreaming NREM/REM consolidation, inspect Repo Intelligence Scorecard, or train MLX QLoRA+ORPO adapters
./target/release/chamfer dream scorecard
./target/release/chamfer dream run --model ollama/qwen3.5:4b
./target/release/chamfer dream train-lora --model vllm/mlx-community/Qwen3.5-4B-MLX-4bit --force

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

# Hybrid Local -> Cloud Smart Router (`hybrid` or minimal-token `architect-hybrid` blueprint -> local Scribe):
./target/release/chamfer --routing-policy hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  run "Fix edge case" --model vllm/chamfer-qwen3.5-4b-reasoner-v1
./target/release/chamfer --routing-policy architect-hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  run "Solve constraint puzzle" --model vllm/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit

# OpenAI-compatible 3-Gate Smart Routing Gateway (`"model": "auto"` + `/v1/chamfer/scorecard`)
./target/release/chamfer --routing-policy hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  serve --bind 127.0.0.1:8787 --model vllm/chamfer-qwen3.5-4b-reasoner-v1,vllm/mlx-community/Qwen3.5-9B-MLX-4bit
```

Because Chamfer averages **~4.8k–12k tokens** and **~1.15 API requests per task**, an entire 25-task `BigCodeBench-Hard` or 12-repo `SWE-bench Verified` evaluation costs **`$0.00` on Free Tiers** or **`~$0.04–$0.07` total** on paid DeepSeek / Qwen3-Coder / Gemini Flash / GPT-4.1-mini APIs.

## How Chamfer Compares Against Other Agentic Harnesses

| Dimension | `Claude Code` | `OpenHands` (`CodeAct`) | `Aider` | `SWE-agent` | **`Chamfer v0.4` (Rust)** |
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

See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for full methodology, static code-quality scoring (`cargo clippy`, `ruff`, McCabe Cyclomatic Complexity), zero-overfitting fast development validation, multi-model local evaluations (`2.205 GB` text-only `vllm/mlx-community/Qwen3.5-4B-MLX-4bit` + co-served `bge-small-en-v1.5-4bit`, `ollama/qwen3.5:4b → qwen3.5:9b` Speculative Cascade, `ollama/qwen3.5:9b`, Xiaomi `ollama/mimo-v2.6:9b`, Google `ollama/gemma4:e4b`, and Raw Ollama), comparisons against **published leaderboards & SWE-bench harness token studies**, and Chamfer's **`v0.1 → v0.2 → v0.3 → v0.4` benchmark-driven upgrades**:

- **RepoMap + AST Span Slicing (`chamfer bench repomap`):** **`100%` (`4/4`) Top-1 localization** and **`-86.83%` input token reduction** (`3,501` vs. `26,590` naive tokens) across Chamfer's Rust workspace at `0` LLM token cost.
- **Lossless `GEMV → GEMM` Speculative Decoding (`2.04×`), `14.7B` `mixed_3_4` in `16 GB` RAM, & `7.6B` Self-Architect ORPO (`v0.7.0`, [docs/FINE_TUNING.md](docs/FINE_TUNING.md)):** Pairing co-resident `0.5B` neural drafting + $O(1)$ LCP `ReusablePrefixKVCache` (`chamfer vllm start <model> --speculative`) lifted **`Feleir/chamfer-qwen2.5-coder-7b-v1` (`3.99 GiB`) from `17.35 → 35.32–40.57 tok/s` (`2.04×–2.26×`, `4.72 GB` Metal RAM, `2×` `CRUST-Bench` `libbeaufort` unit-tested module solves)** and ran **`14.7B` `Feleir/chamfer-qwen2.5-coder-14b-mixed34` (`6.41 GiB`) in `7.24 GB` Metal RAM at `20.32–23.43 tok/s` (`2.01×` — faster than stock `7B` `GEMV`, `0` OOMs up to `11.3k` tokens!)**, unlocking **`16.7%` first-shot `Pass@1` on `Aider Polyglot`** and a **`48.0%` (`12/25`) `$0.00` local `7B-v1 + 14B-mixed34` union (`52.0%–60.0%` with `4B`) on `BigCodeBench-Hard`**—matching Cloud Hybrid accuracy 100% offline. Native ARM64 NEON packed multi-weight single-op matmul kernels (`SDOT` & `T-MAC` 4-weights/byte `TBL` LUT, `eval/bench_packed_swar_lut_matmul.py`) verified **`5.95×–6.46×`** raw projection speedups on Apple M2, and `/plan` + 3-chunk `OUTPUT_WINDOW_CONTINUATION` (`~24k` output tokens) eliminated mid-file truncations on multi-file webapps.
- **3-Gate Verification-Gated Hybrid & `Architect-Scribe` Routing (`--routing-policy hybrid` / `architect-hybrid`):** Direct Hybrid (`4B-reasoner-v1 → gemini-3.1-flash-lite` on UT failure) reached **`83.3%` (`5/6`, `96.9/100` code quality in `268s`) on `Aider Polyglot`**, **`48.0%` (`12/25`: `58%` of wins solved 100% locally at `$0.00`, `$0.033` total cloud cost) on `BigCodeBench-Hard`**, and **`33.3%` (`2/6` for `$0.031`) on blind `SWE-bench Verified`**, while `Architect-Scribe Hybrid` (`140`-word blueprint → local `Qwen2.5-Coder-7B` Scribe) solved **`rust::alphametics` (`10/10` tests in `226` Architect reasoning tok)**—giving **`100%` (`6/6`) combined Polyglot coverage**.
- **Decomposed `Localize → Probe → Patch` Micro-Pipeline & Code-Native `7B` (`v0.6.0`):** Joint file+symbol micro-localization and `< 5 ms` pure-Rust `READ_SYMBOL:` / `GREP_SYMBOL:` AST probes **doubled blind `SWE-bench Verified` file localization (`16.7% → 33.3%`)**, while `4.28 GB` `vllm/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`100%` local `$0.00`) resolved **`16.7%` (`1/6`, `sympy-24539` in `285` code tok) on blind `SWE-bench Verified`**, lifted **`CRUST-Bench` compile pass to `25.0%` (`-62.5%` Clippy warnings)**, and achieved **`100%` (`9/9`) Ruff-clean first-shot solutions (`36.0%` `Pass@1`) on `BigCodeBench-Hard`**.
- **44× Faster On-Device Apple M2 QLoRA + ORPO (`presets/chamfer_mlx_tuner.py`, [docs/FINE_TUNING.md](docs/FINE_TUNING.md)):** Trained and published two benchmark-disjoint compiler/UT-verified `Qwen3.5-4B` specialists (`Apache-2.0` on Hugging Face Hub: [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1), [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1), [`Feleir/chamfer-qwen3.5-4b-reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora), [`Feleir/chamfer-qwen3.5-4b-patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora), and [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo)) locally in **`5.57–6.00 GB` peak Metal RAM (`0` swap, `0.0` anchor KL forgetting)**: zero-think `patch-v1` unlocked `4B`'s first `Aider Polyglot` solve (`0% → 16.7%`, `-25.6%` faster), while `<think>`-preserved `reasoner-v1` recovered **`+16.0 pts` on `BigCodeBench-Hard` (`24% → 40%`)** and **`+33.3 pts` on Offline Dreaming A/B (`0% → 33.3%` first-shot)**.
- **`BigCodeBench-Hard v0.1.4` (`eval/run_bigcodebench_hard.py --use-exec`):** **`40.0%` Pass@1 (`10/25`) / `44.0%` Pass@2 (`11/25`) in `2.25×` less time (`-55.6%` wall-clock) on `2.205 GB` text-only 4-bit `vllm/mlx-community/Qwen3.5-4B-MLX-4bit`** (up from `24.0%` / `36.0%` in `v0.3`!), and **`52.0%` Pass@2 (`13/25`) with `--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`** (`$0.00` offline)—meaning a **`2.21 GB` 4-bit local model beats `ollama/qwen3.5:9b` (`40.0%`), `Qwen2.5-Coder-32B` (`30.8%`), `GPT-4o` (`~31%`), `DeepSeek-V3` (`34.5%`), and `Claude 3.7 Sonnet` (`35.8%`) on first-shot `Pass@1`**.
- **`SWE-bench Verified` (`django` & `sympy` 1,500–2,500+ file repos, zero file hints):** **`16.67%` (`2/12`) blind issues resolved on BOTH `7.64 GB` `ollama/qwen3.5:9b` AND `2.205 GB` 4-bit `vllm/mlx-community/Qwen3.5-4B-MLX-4bit` (`2.0×` jump from `8.33%` in `v0.3`!)**, resolving **`4` distinct blind issues** across `v0.2`–`v0.4` (**`django__django-17084`**, **`sympy__sympy-24213`**, **`sympy__sympy-24539`**, and **`sympy__sympy-23950`** in **`5,278` tok / `42.5s`**!) at **`83×–250×` fewer tokens/issue** than `Claude Code` (`1M–3M+`) and `OpenHands` (`1M–2.5M`).
- **`Aider Polyglot` (`Rust` + `Python`, `chamfer bench polyglot`):** Local `qwen3.5` achieved **`16.7%` Pass@1 / `33.3%` Pass@2** (`100.0 / 100` quality, `25.6%` MLX KV-cache reuse at `$0.00`), while online **Google `gemini-3.8-flash` (`gemini/gemini-flash-latest`, `$0.00` AI Studio Free Tier)** jumped from **`66.7%` Pass@1 → `83.3%` (`5/6`) Pass@2** (**`100.0%` [`3/3`] on Rust**, rescuing `rust::alphametics` via Chamfer's sandboxed `cargo test` repair turn and solving `python::book-store` single-shot in **`5,528` avg tokens / `~1.15` API requests per task**).
- **`CRUST-Bench` Multi-File C → Safe Rust Migration (`chamfer migrate` / `chamfer bench crust`):** **`100%` `0 unsafe` enforcement**, **`20.0%` (`1/5`, `leftpad`) compile pass even on `2.21 GB` 4-bit `Qwen3.5-4B`** (up from `0/5` in `v0.3`, with `-49.2%` fewer Clippy warnings), **`0-ms` Tree-sitter public signature protection**, strictly bounded **`O(1)` `< 6.6k` peak single-wave input tokens**, and crash-resumable `.chamfer/migrations/<id>.toml` Git wave checkpoints.
- **Offline Dreaming + On-Device Apple Silicon MLX QLoRA/ORPO (`eval/run_dream_ab.py` / `chamfer-dreamd`):** Controlled held-out A/B jumped **`0.0%` (`0/3` Cold) → `100.0%` (`3/3` Pass@1, `-59.4%` tokens) on `9B`** and **`0.0%` → `33.3%` Pass@1 (`-8.0%` net token reduction in `6.77s`) on `2.21 GB` `4B`**, while Pass-4 `GatedDeltaNet`-chunked QLoRA + ORPO backpropagation trained live on `16 GB` Apple M2 in **`4.415 GB` peak Metal RAM** (`0.0` nats anchor KL drift, `< 5s` `chamfer dream revert`).
- **Autonomous Subagent Planning (`eval/run_subagent_autonomy_eval.py`) & 4-Model Tournament Race (`chamfer swarm race`):** Reached **`100.0%` (`5/5`) autonomous mode decision accuracy AND `100.0%` (`5/5`) end-to-end unit-test pass rate in `22.76s` avg** (`28.4–30.9 tok/s` pure decode, `1.78×` faster than `ollama/qwen3.5:4b`) on `2.21 GB` text-only `vllm/mlx-community/Qwen3.5-4B-MLX-4bit` (up from `80.0%` in `v0.3`, rescuing both 3-subagent `M2` and 2-subagent `M3`), and solved **`75.0%` (`3/4`)** in the 4-model MLX race (`0` unified-memory swap thrashing).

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
- **[docs/FINE_TUNING.md](docs/FINE_TUNING.md):** Generalizable model-creation cookbook (`chamfer vllm quantize-mixed`, multi-architecture QLoRA + ORPO `chamfer dream train-lora`, `GEMV → GEMM` `--speculative` serving/benchmarking across any model family), published `Feleir/*` `4B`/`7B`/`14B` Hugging Face checkpoints/adapters/datasets, and step-by-step reproduction guide.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md):** Full `v0.1 → v0.7` benchmark tables, static code quality scoring, packed NEON matrix-multiply microbenchmarks, and external leaderboard & SWE-bench harness token comparisons.
- **[CONTRIBUTING.md](CONTRIBUTING.md):** Zero-Prompt-Bloat & Zero-Overfitting engineering invariants, local dev checks, and extension seams.
- **[SECURITY.md](SECURITY.md):** macOS Seatbelt / Linux Landlock defense-in-depth boundaries and private vulnerability reporting.
- **[CHANGELOG.md](CHANGELOG.md):** Semantic release history (`v0.1.0` → `v0.7.0`).

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
