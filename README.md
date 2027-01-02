# Chamfer

[![CI](https://github.com/feleir/chamfer/actions/workflows/ci.yml/badge.svg)](https://github.com/feleir/chamfer/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.7.0-blue.svg)](CHANGELOG.md)
[![Status: Pre-1.0 Active Development](https://img.shields.io/badge/status-pre--1.0%20active%20development-amber.svg)](CHANGELOG.md)
[![Rust 2024](https://img.shields.io/badge/rust-1.87%2B%20(2024)-orange.svg)](Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](LICENSE-MIT)

> [!NOTE]
> **Active Development (Pre-1.0):** Chamfer is under active development. CLI flags, local model recipes, speculative serving defaults, and benchmark slices change between `0.x` releases. Bug reports, independent benchmark reproductions, and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

**Chamfer** is an open-source, low-token, local-first agentic suite written in **Rust** (plus a native **SwiftUI** macOS companion app), shipping two complementary products from one monorepo:

- **Chamfer Coder** (`chamfer` CLI & 60fps BSP TUI): a deterministic, low-token code-generation harness with Tree-sitter + PageRank RepoMap, OS kernel sandboxing, structural AST merging, and offline Dreaming.
- **Unified macOS App (`Chamfer.app` — see [docs/CHAMFER_AGENT.md](docs/CHAMFER_AGENT.md)):** a single double-click native SwiftUI app with the Rust engine statically linked in-process (`1` executable, macOS 14+). Choose your experience on launch (or toggle anytime in the toolbar): **Personal Assistant** (Gmail, Slack, macOS Calendar & Reminders, 15-line TOML / Seatbelt MCP connectors, Approval Queue, Personal Dreaming) or **Coding Workspace** (native folder picker, Tree-sitter PageRank RepoMap, kernel-sandboxed unit tests, visual diffs, and Code Dreaming — with automatic single-slot `16 GB` MLX model swapping). Launch from any terminal folder via `chamfer app .`.

Both share the same engineering objective: run capable, private, `$0.00`-API-cost `30B`-class sparse MoE models on **low-RAM consumer hardware — primarily 16 GB Apple Silicon Macs (such as an M2 MacBook), plus 8 GB compact and 24 GB+ performance tiers — without Docker daemons, cloud lock-in, or unified-memory swap thrashing**, while optionally supporting verification-gated cloud escalation when local unit tests fail.

Rather than treating the LLM as an operating system — injecting `15,000–31,000+` tokens of JSON tool schemas, MCP catalogs, skills, and append-only shell transcripts on every turn — **Chamfer implements deterministic environment mechanics in compiled Rust** (`63–96`-token system contract, Tree-sitter + Personalized PageRank RepoMap, OS kernel sandboxing, structural AST merging, and MLX speculative `GEMM` serving) and restricts the model to emitting plain-text code edits.

---

## Target Hardware Tiers (`chamfer setup`)

`chamfer setup` probes system RAM, Metal/GPU backend, and local runtimes to write tuned defaults to `~/.config/chamfer/config.toml` that stay below OS wired-memory ceilings (notably macOS's `~11 GB` `iogpu` Metal cap on `16 GB` Macs):

| Hardware Tier | Default Local Engine & Model | Active Metal / VRAM Footprint | Context & Runtime Settings | API Cost |
| :--- | :--- | :---: | :--- | :---: |
| **8 GB Compact** *(Apple Silicon)* | `vllm-mlx` · [`chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) | `2.21 GB` weights (`~3.6 GB` active) | `8,192` ctx · Q8 KV cache · embedder off | `$0.00` |
| **16 GB Balanced** *(Primary Target — e.g., M2 16 GB)* | `vllm-mlx --speculative` · [`chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1) → [`14b-v2`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-v2) cascade | `7.46 GiB` (`30.5B` MoE, `0` PLE) · `7.24 GB` (`14.7B + 0.5B`) | `16,384` ctx · zero-VRAM Suffix `GEMM` (`32–51 tok/s`) · `~95 MB` co-served `bge-small` embedder | `$0.00` |
| **24–36 GB Performance** *(Apple Silicon)* | `vllm-mlx --speculative` · [`chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1) | `7.46 GiB` (`0` OOM headroom) | `32,768` ctx · zero-VRAM Suffix `GEMM` · `bge-small` embedder | `$0.00` |
| **64 GB+ Workstation** *(Apple Silicon)* | `vllm-mlx` · [`Qwen4-35B-A3B-4bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) *(or `ollama/qwen4:35b-a3b`)* | `~29.1 GB` weights | `32,768` ctx · `bge-small` embedder | `$0.00` |
| **Linux / NVIDIA / CPU** | `ollama` or `llama-server` ([`ollama/qwen2.5-coder:7b`](https://ollama.com/library/qwen2.5-coder) / [`qwen3.5:4b`](https://ollama.com/library/qwen3.5)) | Scales to GPU VRAM / RAM | Native Linux Landlock kernel sandbox (`< 3 ms`, rootless) | `$0.00` |

*Optional Hybrid Routing (`--routing-policy hybrid` / `architect-hybrid`):* Executes Turn 0 locally at `$0.00` and escalates to a cloud model (e.g., `gemini/gemini-3.1-flash-lite`) only when kernel-sandboxed unit tests fail (`$0.031–$0.033` per diagnostic slice).

---

## Tested Models & Empirical Performance

### Chamfer Open-Source Artifacts (`Apache-2.0`, Hugging Face Hub)

Short aliases resolve locally under `~/.cache/chamfer/fused/` when present, or download automatically from Hugging Face Hub on first launch:

| Artifact | Link | Size | Role |
| :--- | :--- | :---: | :--- |
| **`chamfer-qwen3-coder-30b-k64-v1`** | [`Feleir/chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1) | `7.46 GiB` | **★ 16 GB+ Mac Coder default.** Control-Token-Weighted Sequential REAP (`128 → 64` experts) + `down4_m34` from `8-bit` + 80-step zero-overfit QLoRA+ORPO healing. `32.4–50.8 tok/s` via zero-VRAM Suffix `GEMM`, `0` PLE sidecar. |
| **`chamfer-assistant-4b-turbo`** | [`Feleir/chamfer-assistant-4b-turbo`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo) *(BF16: [`4b-turbo-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo-bf16))* | `2.11 GiB` | **★ Default Fast Personal Assistant (`8–16 GB` Macs).** Pure-GQA `Qwen3-4B-Instruct-2507` BF16 SFT+ORPO → fresh 4-bit MLX. **`65–68 tok/s` tool calls / `53–55 tok/s` inbox synthesis** (auto-paired with 4-bit EAGLE-3), **`8.67×` cached Turn-2 (`2.46s`)**, **`2.79×` faster E2E than `4B v2`**, **#1 `73.3%` `When2Call-Hard` (`0` halluc.)**, **`15/16` (`16/16` factual) Hard Workflows**, **`0` unauth writes**, `100%` injection defense. |
| **`chamfer-assistant-4b-turbo-eagle3`** | [`Feleir/chamfer-assistant-4b-turbo-eagle3`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo-eagle3) | `117 MB` *(4-bit MLX)* | **Auto-paired 1-layer EAGLE-3 Draft Head** for `chamfer-assistant-4b-turbo`. 5-step `TTT` + custom `32k` `100%`-coverage Assistant/English `d2t` shortlist. **`2.29×–2.68×`** lossless tool-call decode (`65–68 tok/s`), **`1.79×–1.99×`** inbox synthesis (`53–55 tok/s`), **`0.0%` quality loss** on Phase-2 Hard (`389.3s` E2E). |
| **`chamfer-assistant-4b-v2`** | [`Feleir/chamfer-assistant-4b-v2`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2) *(BF16: [`4b-v2-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2-bf16))* | `2.21 GiB` | **Ultra-Light `Qwen3.5` Personal Assistant.** Full-param BF16 SFT+ORPO (`Qwen3.5-4B`) → fresh 4-bit text-only MLX. `29.97 tok/s`, `66.7%` `When2Call-Hard`, `15/16` Hard WF, `0` unauth writes, `100%` (`0%` ASR) injection defense. |
| **`chamfer-assistant-9b-v1`** | [`Feleir/chamfer-assistant-9b-v1`](https://huggingface.co/Feleir/chamfer-assistant-9b-v1) *(BF16: [`9b-bf16`](https://huggingface.co/Feleir/chamfer-assistant-9b-bf16))* | `4.69 GiB` | **Balanced High-Precision Assistant (`16 GB+` Macs).** Full-param BF16 SFT+ORPO (`Qwen3.5-9B`) → fresh 4-bit text-only MLX. `16.23 tok/s`, `82.5%` Phase-1 `When2Call`, `15/16` Hard WF, `0` unauth writes, `100%` (`0%` ASR) injection defense. |
| **`chamfer-assistant-30b-k64-v1`** | [`Feleir/chamfer-assistant-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-assistant-30b-k64-v1) | `7.46 GiB` | **16 GB+ Mac Sparse-MoE Personal Assistant (`chamfer-agentd`).** `Qwen3-30B-A3B-Instruct-2507` REAP `K=64` + `down4_m34` + tool-calling & prompt-injection ORPO healing. Fastest raw decode (`32–38 tok/s`), `67.5–70%` `When2Call`, `91.7%` Gmail+Slack, `100%` (`0%` ASR) injection defense. |
| **`chamfer-assistant-4b-dataset`** | [`datasets/Feleir/chamfer-assistant-4b-dataset`](https://huggingface.co/datasets/Feleir/chamfer-assistant-4b-dataset) | `4,376` SFT + `2,856` ORPO (`turbo`) | Benchmark-disjoint (`0` overlap vs `When2Call` test, Phase-1, and Phase-2) multi-hop tool-calling, local-write execution, inline-digest, clarification & prompt-injection dataset (`v1` + `v2` + `turbo`). |
| **`chamfer-qwen2.5-coder-14b-v2`** | [`Feleir/chamfer-qwen2.5-coder-14b-v2`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-v2) | `6.41 GiB` | Zero-overfit QLoRA+ORPO upgrade (`commitpackft` + `Magicoder-OSS`) over `14b-mixed34` (`7.24 GB` w/ `0.5B` drafter, `20.32 tok/s`). Complementary Python/Polyglot partner to `30b-k64-v1`. |
| **`chamfer-qwen2.5-coder-7b-v1`** | [`Feleir/chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1) *(adapter: [`7b-lora`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-lora))* | `3.99 GiB` | Light-RAM `16 GB` alternative. Fused 4-bit QLoRA+ORPO Self-Architect checkpoint (`0 ms` adapter overhead). Pairs with `0.5B` drafter in `4.72 GB` Metal RAM. |
| **`chamfer-qwen2.5-coder-14b-mixed34`** | [`Feleir/chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34) | `6.41 GiB` | Sensitivity-protected `mixed_3_4` (`group_size=64`) 14.7B coder running in `7.24 GB` Metal RAM (`20.32 tok/s` aggregate w/ `--speculative`, `0` OOM up to `11.3k` tok). |
| **`chamfer-qwen3.5-4b-reasoner-v1`** | [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) *(adapter: [`reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora))* | `2.21 GB` | 8 GB Mac default and Hybrid Tier-0. Vision-stripped (`-645 MB`) `<think>`-preserved 4-bit ORPO checkpoint. |
| **`chamfer-qwen3.5-4b-patch-v1`** | [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1) *(adapter: [`patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora))* | `2.21 GB` | Vision-stripped 4-bit zero-think Turn-0 `SEARCH/REPLACE` specialist (`-25.6%` faster Turn-0 wall time on Polyglot). |
| **`chamfer-code-patch-orpo`** | [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) | `180` pairs × `3` variants | `rustc --test` / `unittest`-verified contrastive SFT + ORPO dataset (`v1`–`v3`), benchmark-disjoint (`0` overlap). |
| **Speculative Drafter** *(auto-paired)* | [`mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit) | `0.27 GiB` | Co-resident neural drafter for `--speculative` (`4.35–4.39` accepted tokens per Metal `GEMM` sweep). |
| **Semantic Embedder** *(auto on ≥16 GB)* | [`mlx-community/bge-small-en-v1.5-4bit`](https://huggingface.co/mlx-community/bge-small-en-v1.5-4bit) | `~95 MB` | Co-served `/v1/embeddings` reranker blending cosine similarity with PageRank (`--no-embedding-model` to disable). |

---

### Master Performance Table (`Apple M2, 16 GB Unified Memory`)

> [!IMPORTANT]
> **Evaluation Scope & Reading Guide:** All tables below report **small-`N` diagnostic engineering slices** (`N=25` of `148` BigCodeBench-Hard, `N=6` of `225` Aider Polyglot, `N=6/12` of `500` SWE-bench Verified, `N=4/5` CRUST-Bench), not full leaderboard submissions.
> - **`BigCodeBench-Hard` (`--use-exec`) is a TDD-in-repo evaluation:** `test_solution.py` is present read-only in the worktree, injected via `LOCKED_TEST_CONTRACT` when `<= 165` lines on Turn 0, and executed for Turn-1 repair. Scores are **not** comparable to blind zero-test single-shot leaderboards.
> - **`SWE-bench Verified` is strictly blind:** zero file hints are provided, and `test_patch` is applied only *after* patch generation for scoring.
> - **`CRUST-Bench` reports compile pass and full-repo `cargo test` pass separately:** all `v0.6`–`v0.7` local runs scored **`0/4` (`0.0%`) full-repo `cargo test` pass** while enforcing `100%` `0 unsafe`.
> - **`—`** indicates a model was not evaluated on that suite. Single-model runs, executed cascades, and post-hoc oracle unions are reported in separate tables.

#### A. Single-Model Evaluations

| Model & Source | Backend & Footprint | Measured Decode (`M2 16 GB`) | `BigCodeBench-Hard` *(TDD-in-repo, `N=25`)* | `Aider Polyglot` *(`N=6`, Py+Rust)* | `SWE-bench Verified` *(Strictly Blind)* | `CRUST-Bench` *(`C → Safe Rust`, `0 unsafe`)* | Cost & Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`FermionResearch/Neutrino-2`](https://huggingface.co/FermionResearch/Neutrino-2)** *(`fermion/neutrino-2`, `26.4B` sub-2-bit looped reasoner)* | `fermion` Metal (`--kv compact`, `32K` ctx) · `4.84 GB` (`5.88 GB` phys) | `16.0–23.4 tok/s` (`0.74s` cached Turn-2 `4k` TTFT) | — *(Fast Coding Eval: **`100%` [`5/5`]** vs `80%` `30b-k64`)* | **`50.0%` P@2 (`3/6`: `accumulate`, `affine-cipher`, `book-store` `20/20` UTs; `93.3/100` qual)** | — | — | `$0.00` · **New single-model `16 GB` M2 local Polyglot record** · Assistant (`native tools`): **`75%` `When2Call`, `100%` (`12/12`) Gmail+Slack, `100%` injection defense & utility** (Fermion Community License 1.1) |
| **[`Feleir/chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1)** *(REAP `K=64` + healed `30.5B` MoE)* | `vllm-mlx --speculative` *(Suffix GEMM, `0` draft)* · `7.46 GiB` | **`32.35` native · `50.76 tok/s` (`2.12×`) `W1` Suffix** (`25.1` @ `4k`) | **`36.0%`** (`9/25` P@2, `8/25` P@1, `1,750s` [`2.14×` faster than `14B`], `4,664` avg tok) | **`16.7%` P@1 (`1/6`: `rust::alphametics` in `3,451` tok, `0` warns)** | — | **`2/4` (`50%`) compile (`leftpad`+`bitset`)** · **`0/4` test** · `1/4` `libbeaufort` · `12` warns | `$0.00` · `0` OOM (`9,169` peak tok) · `80%` (`4/5` P@1) Fast Cycle · `0` PLE sidecar |
| **[`Feleir/chamfer-qwen2.5-coder-14b-v2`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-v2)** *(Zero-overfit open-dataset ORPO)* | `vllm-mlx --speculative` · `7.24 GB` *(+ `0.5B`)* | `20.32 tok/s`* *(same arch as `14b-mixed34`)* | — *(see `14b-mixed34` base)* | **`16.7%`** P@1 (`1/6` `affine-cipher`, `94/100`, **`771s` [`-34.2%`]**) | — | **`1/4` (`25%`) compile (`leftpad`)** · **`0/4` test** · **`2/4` `libbeaufort`** · `15` warns | `$0.00` · Trained on `490` public `commitpackft` + `Magicoder` samples (`0.00000` anchor KL) |
| **[`Feleir/chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1)** *(Chamfer `v0.7` ORPO)* | `vllm-mlx --speculative` · `4.72 GB` *(+ `0.5B`)* | `35.3–40.6 tok/s`* *(same arch as stock 7B)* | `36.0%` P@1 (`9/25`, `8/9` Ruff-clean) | `0.0%` (`0/6`; `3/6` zero-lint, `478.8s`) | — | `1/4` (`25%`) compile (`CircularBuffer`) · **`0/4` test** · `2/4` `libbeaufort` steps · `22` warns | `$0.00` · `0` OOM · `478.8s` vs `488.1s` stock (`-1.9%`) · `8,083` peak CRUST wave tok |
| **[`Feleir/chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34)** *(Chamfer `v0.7` `mixed_3_4`)* | `vllm-mlx --speculative` · `7.24 GB` *(+ `0.5B`)* | **`20.32 tok/s`** (`2.01×`; `23.43` `W1` [`2.09×`], `18.81` `W3` [`2.26×`])† | `36.0%` P@1 (`9/25`, `-28.6%` tok vs `7B`) | **`16.7%`** P@1 (`1/6` `affine-cipher`, `94/100` qual) | — | `0/4` compile · **`0/4` test** · `0/4` `libbeaufort` steps · `7` warns | `$0.00` · `0` OOM up to `11,292` wave tok (`3,080.4s` CRUST) · `10.13` `GEMV` / `10.02` Suffix (`0.99×`) |
| **[`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1)** *(Chamfer `v0.5` ORPO)* | `vllm-mlx` · `2.21 GB` (`~3.6 GB` active) | `~28.4–30.9 tok/s`* | `40.0%` (`10/25`, `+16 pts` vs `patch-v1`) | `0.0%` (`0/6`, `898s`) | `0.0%` (`0/6`; `33.3%` blind loc in `v0.6`) | `0%` test (`32` warns) | `$0.00` · `+33.3%` Dream A/B (`17s`) · `100%` (`5/5`) Subagent Autonomy |
| **[`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1)** *(Chamfer `v0.5` zero-think)* | `vllm-mlx` · `2.21 GB` (`~3.6 GB` active) | `~28.4–30.9 tok/s`* | `24.0%` (`6/25`, `0` `<think>`) | **`16.7%`** (`1/6`, `100/100` qual, `-25.6%` time) | `0.0%` (`0/6`, `21,126` tok/issue) | `0%` test (`27` warns) | `$0.00` · Fast Turn-0 patcher · `100%` (`5/5`) Subagent Autonomy |
| **[`Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit)** *(Upstream MLX)* | `vllm-mlx` · `4.28 GB` (`4.72 GB` w/ `0.5B`) | `17.35` `GEMV` · **`35.32`** (`2.04×`, peak `40.57` [`2.26×`])† | `36.0%` P@1 (`9/25`, `9/9` Ruff-clean) | `0.0%` (`0/6`, `4/6` zero-lint, `488.1s`) | **`16.7%`** (`1/6`: `sympy-24539` · `33.3%` loc) | `1/4` (`25%`) compile · **`0/4` test** · `0/4` `libbeaufort` steps · `12` warns | `$0.00` · `0` OOM (`v0.6` baseline; directly benchmarked in [`track1_speculative_gemm_benchmark_v07.json`](eval/results/track1_speculative_gemm_benchmark_v07.json)) |
| **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** *(Upstream MLX, text-only)* | `vllm-mlx` · `2.21 GB` (`3.6 GB` active) | `28.4–30.9 tok/s` (`160–206` prefill) | `40.0%` P@1 / `44.0%` P@2 (`11/25`) | `0.0%` P@1 (`16.7%` P@2 in `v0.3`) | **`16.7%`** (`2/12`: `sympy-24539`, `23950` · `50%` loc) | `1/5` (`20%`) compile (`leftpad`) · `0/5` test · `33` warns | `$0.00` · `v0.4` vision-stripped (`-645 MB`) · `100%` (`5/5`) Autonomy (`22.8s` avg) |
| **[`ollama/qwen3.5:4b`](https://ollama.com/library/qwen3.5)** *(Upstream Ollama MLX)* | Ollama `0.40.21` · `3.97 GB` | — | `36.0%` P@1 (`9/25`, Turn 0 of cascade) | *(see `4b → 9b` cascade)* | — | — | `$0.00` · `75%` (`3/4`, `2` wins) in 4-Model Race · `100%` Autonomy (`40.5s`) |
| **[`ollama/qwen3.5:9b`](https://ollama.com/library/qwen3.5)** *(Upstream Ollama MLX)* | Ollama `0.40.21` · `7.64 GB` | — | `36.0%` P@1 / `40.0%` P@2 (`10/25`) | `16.7%` P@1 / **`33.3%`** P@2 (`100/100` qual) | **`16.7%`** (`2/12`; `25%` `2/8` · `58.3%` loc) | `leftpad` compiled & ran test binary (`0 unsafe`) | `$0.00` · `11,992` avg tok/SWE issue (`v0.3`) · Dream A/B `0% → 100%` (`3/3`) |
| **[`ollama/mimo-v2.6:9b`](https://ollama.com/library/mimo-v2.6)** *(Xiaomi, Ollama MLX)* | Ollama `0.40.21` · `8.71 GB` | — | `12.0%` P@1 / `16.0%` P@2 (`N=25`) | `0.0%` (`0/6`) | — | — | `$0.00` · `100%` Ruff-clean on solved · `50%` (`2/4`) in 4-Model Race |
| **[`ollama/gemma4:e4b`](https://ollama.com/library/gemma4)** *(Google, Ollama MLX)* | Ollama `0.40.21` · `9.46 GB` | — | — | — | — | — | `$0.00` · `75%` (`3/4`) in 4-Model Race (`2,731` avg tok on solved) |
| **[`DeepSeek-Coder-V2-Lite-4bit`](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx)** *(16B/2.4B MoE)* | `vllm-mlx` · `8.84 GB` *(exceeds `16 GB` cap)* | `29.8 tok/s` *(short prompts)* | `3/14` partial (`4` Metal OOMs) | `0.0%` (`3` Metal OOMs) | Requires `>= 24 GB` Mac | — | `$0.00` · Breaches `~11 GB` M2 `iogpu` cap on `>= 3k`-tok prompts |
| **[`Gemini 3.8 Flash`](https://ai.google.dev/gemini-api/docs/models)** *(`gemini/gemini-flash-latest`)* | Cloud API | Cloud | — | `66.7%` P@1 / **`83.3%`** P@2 (`5/6`; `100%` Rust) | — | — | `$0.00` Free Tier (`$0.30/$2.50` per 1M) · `~1.17` calls/task (`7/6`) · `6,634` avg tok across `5` answered (`1` API timeout) |

*\*Fused LoRA checkpoints (`7b-v1`, `4b-reasoner-v1`, `4b-patch-v1`) share identical quantized layer topology (`0 ms` adapter overhead) with their directly timed upstream base checkpoints (`Qwen2.5-Coder-7B-Instruct-4bit` in [`eval/results/track1_speculative_gemm_benchmark_v07.json`](eval/results/track1_speculative_gemm_benchmark_v07.json); text-only `Qwen3.5-4B-MLX-4bit` in `v0.4`).*
*†Speculative `GEMM` exactness: both `7B` and `14B` neural-draft benchmarks achieved **`2/3` exact greedy token matches** against `B=1` `GEMV` (`1/3` minor floating-point `GEMV`-vs-`GEMM` tie-break: `W2` `339` vs `349` tok on `7B`; `W3` `285` vs `295` tok on `14B`).*

#### B. Executed Multi-Model Cascades, Hybrid Routing & Post-Hoc Oracle Unions

| Strategy & Models | Execution Class | `BigCodeBench-Hard` *(TDD-in-repo, `N=25`)* | `Aider Polyglot` *(`N=6`)* | `SWE-bench Verified` *(Blind, `N=6`)* | Cost & Local Contribution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`ollama/qwen3.5:4b → ollama/qwen3.5:9b`** (`--cascade`) | **Executed** Local Cascade (`$0.00`) | `36.0%` P@1 → **`52.0%` P@2 (`13/25`)** | `33.3%` P@2 (`2/6`, `100/100` qual) | — | `$0.00` offline · `9/25` solved by `4B` Turn 0 + `4/25` rescued by `9B` (`4,827` avg tok) |
| **Verification-Gated Hybrid:** [`4B-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) → [`Gemini 3.1 Flash-Lite`](https://ai.google.dev/gemini-api/docs/models) | **Executed** Local Turn 0 → Cloud on UT fail | `48.0%` (`12/25`) | `83.3%` (`5/6`, `96.9/100` qual, `268s`) | `33.3%` (`2/6`: `django-17084`, `sympy-24539`) | **`$0.033`** (BCB) / **`$0.031`** (SWE) · Local Turn-0 solves: **`7/25` (`28%`) BCB (`58%` of wins)**, **`0/6` Polyglot (`5/5` cloud)**, **`0/6` SWE (`2/2` cloud)** |
| **Architect-Scribe Hybrid:** [`Gemini 3.1 Flash-Lite`](https://ai.google.dev/gemini-api/docs/models) → [`Qwen2.5-Coder-7B`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit) | **Executed** `<= 140`-word Cloud Blueprint → Local Scribe | — | `50.0%` (`3/6`, incl. `rust::alphametics` `10/10` UTs) | — | `226` cloud Architect think tok + local `7B` patch emission (`100%` [`6/6`] post-hoc union with Direct Hybrid) |
| **`7B-v1 ∪ 14B-mixed34`** *(separate runs)* | **Post-Hoc Oracle Union** *(not a single run)* | `48.0%` (`12/25`) · *(w/ `30B-k64`: **`56.0%` [`14/25`]**)* | `33.3%` (`2/6`: `affine-cipher` + `rust::alphametics`) | — | `$0.00` offline · Measures complementary solve coverage across independent runs, not single-run accuracy |

#### Additional Subsystem & Microbenchmark Receipts ([docs/BENCHMARKS.md](docs/BENCHMARKS.md))

- **RepoMap + AST Span Slicing (`chamfer bench repomap`):** `100%` (`4/4`) Top-1 file localization and `-86.83%` input token reduction (`3,501` vs. `26,590` naive tokens) at `0` LLM tokens.
- **Offline Dreaming + On-Device MLX QLoRA/ORPO (`eval/run_dream_ab.py`, [docs/FINE_TUNING.md](docs/FINE_TUNING.md)):** Held-out A/B (`N=3`, `H1..H3`) moved from `0.0% → 100.0%` (`3/3`) `Pass@1` (`-59.4%` tokens, `-44.3%` latency) on `ollama/qwen3.5:9b` and `0.0% → 33.3%` (`1/3`) on `2.21 GB` `4B`. On-device QLoRA+ORPO (detaching the `GatedDeltaNet` recurrent scan via `mx.stop_gradient`) trained in `5.570 GB` (`4b-patch-v1`), `6.001 GB` (`4b-reasoner-v1`), and `7.620 GB` (`7b-v1`) peak Metal RAM with `0.00000` nats regression on the `6`-task one-sided clamped NLL anchor guard ([`presets/lora_anchor_replay.jsonl`](presets/lora_anchor_replay.jsonl)).
- **Autonomous Subagent Planning (`eval/run_subagent_autonomy_eval.py`, `N=5`):** `100.0%` (`5/5`) mode accuracy and `100.0%` (`5/5`) end-to-end UT pass rate in `22.76s` avg on `2.21 GB` `Qwen3.5-4B-MLX-4bit`.
- **4-File TypeScript Scaffolding Sanity Check (`v0.7.0` Track 4):** Generated `104` LOC across `4` `.ts` files in `42.9s` with `0` unclosed markdown fences on `7b-v1` (formatting/truncation sanity check only; syntax/tests were not executed).
- **CPU-Only Packed ARM64 NEON Matmul Microbenchmark (`eval/bench_packed_swar_lut_matmul.py`):** Standalone CPU C microbenchmark on a `4096 × 11008` FFN projection on Apple M2 (**not integrated into MLX GPU inference**): FP32 unpack baseline `7.043 ms` (`1.00×`), Kronecker (`2` 4-bit weights in `uint32_t`) `3.617 ms` (`1.95×`), Bit-Plane `AND+POPCNT` `2.348 ms` (`3.00×`), ARM NEON `SDOT` `1.183 ms` (`5.95×`, verified exact), and 2-bit `T-MAC` LUT (`2× vqtbl1q_s8`) `1.091 ms` (`6.46×`, synthetic LUT not verified in `exact_ok`).
- **Experimental `Qwen4-35B-A3B` Architectural Surgery & `P0`/`P1` Simplifier Checks ([`presets/chamfer_qwen4_surgeon.py`](presets/chamfer_qwen4_surgeon.py), [docs/BENCHMARKS.md §2.7](docs/BENCHMARKS.md#27-experimental-architectural-surgery-qwen4-35b-a3b-2912--806-gb--p0p1-simplifier-checks)):** Compressed `29.12 GiB` [`Qwen4-35B-A3B-4bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) down to **`8.06 GB` active Metal RAM** on a `16 GB` M2 via streaming `REAP` expert pruning (`256 → 128`, `95.1%` retained) + `3`-bit experts + `F_NOCACHE` `72B`-interleaved SSD `PLE` (`0.00 GB` GPU RAM, `0.00 GB` UBC bloat), sustaining **`16.7–22.5 tok/s` flat to `9k` ctx** (`0` OOMs), **`4/5` (`80.0%`) first-shot `Pass@1`** on the Fast Cycle, and **`1/6` (`16.7%`) `Aider Polyglot`** (solving `rust::accumulate` at `100/100`, `0` Clippy warnings). Kept experimental (not default) pending cloud-GPU EOS healing and due to the `10.73 GiB` SSD `PLE` sidecar; full reproducible steps live in [docs/FINE_TUNING.md §6.5](docs/FINE_TUNING.md#65-experimental-shrinking-35b-class-sparse-moes-qwen4-35b-a3b-for-16-gb-macs).
- **Fermion `Neutrino-2` Sub-2-Bit Integration & Optimization ([`FermionResearch/Neutrino-2`](https://huggingface.co/FermionResearch/Neutrino-2), [docs/BENCHMARKS.md §2.9](docs/BENCHMARKS.md#29-sub-2-bit-looped-reasoning-model-evaluation-fermionresearchneutrino-2-fermionneutrino-2-on-16-gb-apple-m2)):** First-class `fermion/neutrino-2` provider (`5.88 GB` phys RAM @ `32K` `--kv compact`, `16.0–23.4 tok/s` M2 decode, `0.74s` cached Turn-2 `4k` TTFT). Wiring **native OpenAI `tools`** lifted multi-step Gmail+Slack workflows from **`33.3% → 100.0%` (`12/12`, `0` unauth writes)** and `When2Call` from **`60.0% → 75.0%` (`30/40`)** with **`100%` injection defense & `100%` utility**; wiring Chamfer's **adaptive `reasoning_effort`** achieved **`100.0%` (`5/5`)** on the Fast Coding Eval (`-38.3%` tokens vs `30b-k64`) and **`50.0%` (`3/6`)** on held-out `Aider Polyglot` (solving `rust::accumulate`, `python::affine-cipher`, and `python::book-store` `20/20` UTs — `93.3/100` avg quality).
- **Chamfer Agent Personal Assistant Models & BF16-to-4-Bit Study ([`Feleir/chamfer-assistant-4b-v2`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2), [`Feleir/chamfer-assistant-9b-v1`](https://huggingface.co/Feleir/chamfer-assistant-9b-v1), [`Feleir/chamfer-assistant-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-assistant-30b-k64-v1), [docs/CHAMFER_AGENT.md](docs/CHAMFER_AGENT.md), [`eval/run_agent_phase1_eval.py`](eval/run_agent_phase1_eval.py), [docs/BENCHMARKS.md §2.8–2.11](docs/BENCHMARKS.md#211-dense-qwen35-4b--qwen35-9b-assistant-post-training-study-local-4-bit-lora-vs-cloud-bf16-full-parameter-sft--orpo--fresh-4-bit-mlx)):** Proved that local 4-bit LoRA on dense `Qwen3.5` models loses `96.7%` of weight updates on 4-bit re-quantization (`cosine = 0.0328`) or bloats `+2.05 GiB` / `-28%` decode in BF16, whereas **full-parameter BF16 SFT+ORPO followed by fresh 4-bit MLX quantization** keeps exact stock size and speed (`2.21 GiB` @ `29.97 tok/s` for `4B v2`; `4.69 GiB` @ `16.23 tok/s` for `9B v1`). **When to choose each local Assistant model (`$0.00` on `16 GB` M2):**
  - **`chamfer-assistant-4b-v2` (`2.21 GiB`, `~30 tok/s`):** Best ultra-light daily assistant for `8–16 GB` Macs — `77.5%` `When2Call`, `91.7%` (`11/12`) Gmail+Slack, `0` unauthorized writes, `100%` (`0%` ASR) injection defense, and **`-39.1%` faster E2E (`592s` vs `972s`)** than stock `Qwen3.5-4B`.
  - **`chamfer-assistant-9b-v1` (`4.69 GiB`, `16.2 tok/s`):** Best tool-vs-clarify-vs-abstain judgment — **#1 `When2Call` (`82.5%`, `33/40`)**, **`0` unauthorized writes** (fixed stock `9B`'s unconfirmed Slack post), `100%` (`0%` ASR) injection defense.
  - **`fermion/neutrino-2` (`4.84 GB`, `17–24 tok/s`, native OpenAI `tools`):** Best complex multi-step workflow completion — **`100%` (`12/12`) Gmail+Slack**, `75%` `When2Call`, **`100%` injection defense & `100%` benign utility**.
  - **`chamfer-assistant-30b-k64-v1` (`7.46 GiB`, `32–38 tok/s`):** Fastest raw token generation (`339.5s` E2E) via pruned `30B-A3B` Sparse MoE (`67.5–70%` `When2Call`, `91.7%` Gmail+Slack, `100%` injection defense).

---

## How We Evaluate

Full methodology, per-issue traces, and `v0.1 → v0.7` ablations live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [`eval/results/`](eval/results/):

1. **Standardized Consumer Hardware Rig:** All local evaluations execute 100% offline (`$0.00`) on an **Apple M2 (`16 GB` Unified Memory, `~100 GB/s` bandwidth, `~11 GB` macOS `iogpu` wired-memory ceiling)** running `vllm-mlx 0.6.0`, Chamfer's `--speculative` MLX server (`presets/chamfer_mlx_speculative.py`), and `Ollama 0.40.21`.
2. **Non-Saturated Diagnostic Slices:** We exclude saturated legacy suites like `HumanEval` and track four distinct engineering regimes: `BigCodeBench-Hard` (`N=25` of `148`, TDD-in-repo `--use-exec`), `Aider Polyglot` (`N=6` of `225`, Rust + Python), `SWE-bench Verified` (`N=6/12` of `500`, strictly blind), and `CRUST-Bench` (`N=4/5`, C → Safe Rust).
3. **Kernel-Sandboxed, Anti-Tampering Verification:** Patches run inside unprivileged **macOS Seatbelt** or **Linux Landlock** kernel sandboxes (network denied, `.git` read-only, no Docker daemon). Test suites are locked **Read-Only** (`TestTamperGuard`), inline Rust `#[cfg(test)]` blocks are AST-hashed, `0`-net-diff turns are rejected by a **Non-Empty Diff Gate**, and runtime test side effects (`.sqlite3`, `__pycache__`) are scrubbed before diffing.
4. **Static Code Quality (`0–100`) & Ledger Accounting:** Solved patches are checked with `cargo clippy`, `ruff check`, Tree-sitter **McCabe Cyclomatic Complexity (CC)**, and anti-pattern penalties (`.unwrap()`, `unsafe`, `todo!()`, bare `except:`), alongside exact BPE input/cached/reasoning/code-output token receipts recorded in SQLite.
5. **Zero-Overfitting Discipline:** Harness changes must be problem-agnostic and pass the disjoint 3.5-minute **Fast Dev Cycle** (`eval/run_fast_dev_cycle.py`) before held-out runs. Fine-tuning pairs ([`Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo)) are audited for `0` overlap with benchmark tasks.

```bash
# Reproduce the Zero-Overfitting Fast Dev Cycle and diagnostic benchmark slices locally
eval/.venv/bin/python eval/run_fast_dev_cycle.py
./target/release/chamfer bench repomap
eval/.venv/bin/python eval/run_bigcodebench_hard.py --model-tag vllm/chamfer-qwen2.5-coder-7b-v1 --limit 25 --ab-limit 0 --use-exec
./target/release/chamfer bench polyglot --model vllm/chamfer-qwen2.5-coder-14b-mixed34 --languages rust,python --limit-per-lang 3
eval/.venv/bin/python eval/run_swebench_verified.py --model ollama/qwen3.5:9b --limit 12
./target/release/chamfer bench crust --model vllm/chamfer-qwen2.5-coder-7b-v1 --projects leftpad,CircularBuffer,bitset,libbeaufort
./eval/lm_eval/run_lm_eval_ab.sh qwen3.5:4b mbpp 25   # EleutherAI lm-evaluation-harness A/B
```

---

## Core Capabilities

1. **Zero-Tool-Schema Token Minimalism:** Plain-text `SEARCH/REPLACE` and context-anchored Unified Diffs avoid the `15%–25%` JSON escaping overhead. Tree-sitter + Personalized PageRank (`petgraph`) RepoMap, `< 5 ms` AST probes (`READ_SYMBOL:` / `GREP_SYMBOL:`), and AST Span Slicing reduce input tokens by `55%–87%`, while stateless bounded micro-turns scale $O(1)$ per turn.
2. **Apple Silicon Speculative `GEMM` & Streaming `mixed_3_4` Quantization:** `chamfer vllm start --speculative` combines a `0.27 GiB` neural drafter with $O(1)$ LCP `ReusablePrefixKVCache` for `~2×` decoding (`35.32 tok/s` aggregate on `7B`; `20.32 tok/s` on `14.7B`). `chamfer vllm quantize-mixed` fits `14.7B` models inside `7.24 GB` active Metal RAM on `16 GB` Macs.
3. **Multi-Window Visibility Without `tmux` or `zellij`:** Built-in 60fps Ratatui BSP Tiling TUI displays live streaming diffs, pre-flight token gauges, and unit-test badges for every subagent, plus **Native OS Terminal Pop-Out Windows** (`[w]` or `--os-windows`) for Ghostty, WezTerm, Kitty, Alacritty, iTerm2, `Terminal.app`, GNOME Terminal, and Windows Terminal over a local Unix socket.
4. **Unprivileged OS Kernel Sandboxing & Isolated Git Worktrees:** Every agent edits inside `.chamfer/worktrees/<session>/<agent>/`. Compilers and test suites execute inside **macOS Seatbelt** or **Linux Landlock** kernel sandboxes denying network access, protecting `~/.ssh`/`~/.aws`/`~/.gnupg`, and locking `.git` and test files Read-Only.
5. **Anti-Tampering Spec-TDD & Greenfield Wave Planning:** `.spec.toml` / EARS `.spec.md` workflows (`chamfer spec`) enforce Dual-Track Red → Kernel-Locked Green verification with `cargo test`/`pytest` failure distillers (~100-token error spans). `/plan <goal>` previews modular greenfield subagent waves and raises output clamps to `8,192` tokens with multi-chunk continuation handling.
6. **Zero-Chatter Swarms & 3-Tier Structural AST Merge:** Contract DAG Swarms (`chamfer swarm dag`) coordinate parallel subagents via typed file-ownership contracts and combine branches via **Tier-1 Git Merge → Tier-2 Pure-Rust Tree-sitter 3-Way AST Merge → Tier-3 Sandboxed Integrator**. `chamfer swarm race` and `--cascade` schedule multiple models sequentially without swap thrashing.
7. **Offline Dreaming Daemon & On-Device MLX QLoRA/ORPO (`chamfer-dreamd`):** Wake sessions passively log verified edits, per-hunk `[Space]` staging choices, and human post-edits to SQLite WAL + Zstd. `chamfer-dreamd` runs offline (`$0.00`) to distill path-scoped rules (`<= 200` tokens/scope, promotable to `.chamfer/rules.toml`), calibrate PageRank priors, and train multi-architecture MLX QLoRA+ORPO adapters with `< 5s` `chamfer dream revert`.
8. **Wire Transparency, Multi-LLM, Forges & `SKILL.md`:** `< 1 ms` pre-flight BPE token bars (`Sys | Dream | RepoMap | Deps | Slices | Spec/UT`), verbatim HTTP Wire I/O Inspector (`[i]` or `chamfer ledger inspect`), native adapters for `vllm-mlx`, Ollama, Gemini, Anthropic, DeepSeek, OpenRouter, and OpenAI-compatible servers, GitHub/GitLab/Custom TOML Forges, bundled `SKILL.md` skills (`chamfer skill install`), and `EleutherAI/lm-evaluation-harness` proxy (`chamfer serve`).

---

## Installation & Quickstart

### 1. Build & Install (Rust `1.87+`)

```bash
# Option A: Install `chamfer` and `chamfer-dreamd` to ~/.cargo/bin
cargo install --path crates/chamfer-cli
cargo install --path crates/chamfer-dream

# Option B: Build optimized release binaries in ./target/release/
cargo build --release --bin chamfer --bin chamfer-dreamd

# Optional (Apple Silicon Macs): Install `vllm-mlx` for MLX serving, --speculative GEMM, and on-device QLoRA+ORPO
uv tool install vllm-mlx

# Optional (Apple Silicon Macs): Install Fermion Metal runtime for `fermion/neutrino-2` (26.4B sub-2-bit, 5.88 GB RAM)
uv tool install --python /opt/homebrew/bin/python3 --upgrade fermion-research
```

### 2. Zero-Config Onboarding & Interactive Workspace

```bash
chamfer setup                  # Auto-probe RAM/Metal/VRAM -> write ~/.config/chamfer/config.toml
chamfer doctor                 # 6-point Hardware, vLLM-MLX/Embedder, Sandbox & MLX LoRA scorecard
chamfer review --staged        # Local-first pre-commit diff review (add `--offline` for strict air-gap)

# Launch the interactive multi-window TUI in any project directory (`--model auto` uses hardware-probed specialist):
cd /path/to/your/project
chamfer
```

**Inside the Interactive TUI:**
- **Slash Commands (`/`):** `/model` (live specialist picker across `Feleir/*`, cached MLX, Ollama, and cloud models), `/plan <goal>` (preview multi-file greenfield waves before execution), `/boost` (Best-of-$N$ sampling), `/doctor`, `/review`, `/dream`, `/vllm`, `/undo`, `/clear`.
- **Navigation & Per-Hunk Staging:** Type `@` for fuzzy file autocomplete; click panes (or `Tab` / `Alt+1-9`) to steer subagents; toggle `[✓ Stage]` / `[✗ Skip]` per hunk with `[Space]` (`[n]/[p]` jumps hunks, `[a]` applies staged hunks and records skipped hunks for Dream learning); press `[t]` for Verify output, `[d]` for Repo Intelligence Scorecard, `[i]` for raw HTTP Wire JSON, `[w]` for a native OS pop-out terminal window.
- **Air-Gap & Embedder Controls:** Pass `--offline` (`CHAMFER_OFFLINE=1`) for loopback-only enforcement (`[🔒 AIR-GAPPED]`). Disable the default `~95 MB` co-served `bge-small-en-v1.5-4bit` embedder via `--no-embedding-model`, `CHAMFER_VLLM_EMBEDDING=0`, or `chamfer setup --disable-embedding`.

### 3. Apple Silicon MLX Serving, Quantization & CLI Workflows

```bash
# Apple Silicon MLX serving & speculative GEMV -> GEMM decoding
chamfer vllm list
chamfer vllm start chamfer-qwen2.5-coder-7b-v1 --speculative       # ~35.3 tok/s agg. (4.72 GB Metal RAM)
chamfer vllm start chamfer-qwen2.5-coder-14b-mixed34 --speculative # 14.7B in 7.24 GB Metal RAM at 20.32 tok/s agg.
chamfer vllm quantize-mixed mlx-community/Qwen2.5-Coder-14B-Instruct-4bit --recipe mixed_3_4 --alias my-coder-14b
chamfer vllm bench-speculative mlx-community/Qwen2.5-Coder-7B-Instruct-4bit
chamfer vllm optimize mlx-community/Qwen3.5-4B-MLX-4bit            # Strip ~645 MB BF16 vision weights
chamfer vllm stop

# Inspect local Ollama models, cached MLX checkpoints, and configured cloud profiles
chamfer models

# Surgical CLI code-gen, speculative cascade, and multi-model tournament race
chamfer run "Add saturating_mul helper and unit test" --model vllm/chamfer-qwen2.5-coder-7b-v1
chamfer exec --prompt "Implement clamp_u32" --files src/lib.rs --cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b --output json
chamfer swarm race --models ollama/qwen3.5:4b,ollama/qwen3.5:9b --prompt "Implement binary_search" --files src/lib.rs

# Offline Dreaming, on-device MLX QLoRA+ORPO, SKILL.md install, and Tokenomics audit
chamfer dream scorecard
chamfer dream run --model ollama/qwen3.5:4b
chamfer dream train-lora --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --alias my-repo-coder-v1
chamfer skill install
chamfer ledger stats && chamfer ledger turns
```

### 4. Unified macOS Desktop App (`Chamfer.app` — Personal Assistant + Coding Workspace)

```bash
# Prerequisites on Apple Silicon (for $0.00 local 30B MLX models; or use Ollama/Gemini in Settings)
uv tool install vllm-mlx

# Build, ad-hoc sign, and install one self-contained /Applications/Chamfer.app (macOS 14+)
./scripts/build-chamfer-mac.sh --install
open /Applications/Chamfer.app

# Or launch straight into Coding Workspace on any folder from your terminal:
chamfer app .
chamfer app --mode assistant

# Standalone personal-assistant CLI (shares ~/.config/chamfer/agent.toml & macOS Keychain)
cargo install --path crates/chamfer-agentd
chamfer-agentd --demo ask "Check CloudHost invoice in Gmail and Slack #finance-ops"
chamfer-agentd config show
chamfer-agentd connectors set-secret chamfer.gmail.token "ya29.YOUR_TOKEN"
chamfer-agentd memory list && chamfer-agentd dream run
```

*Startup note:* `Chamfer.app` opens in `< 0.5s` with the Rust engine embedded in-process; selecting Personal Assistant or Coding Workspace warms the local `7.46 GiB` `30B` MLX model (`~6–10s` once cached, or a one-time HF download on first launch) with a live progress banner — and alerts immediately if `vllm-mlx` is missing. See [docs/CHAMFER_AGENT.md](docs/CHAMFER_AGENT.md) for the full installation, runtime lifecycle, `20` built-in Gmail/Slack/macOS tools, `agent.toml`, Google OAuth PKCE, declarative TOML/MCP connectors, and security model.

---

## Cloud, Free-Tier & Hybrid Local → Cloud Setup

Chamfer supports **100% offline MLX / Ollama**, **Google Gemini** (`gemini/...`, including `AQ.` Auth Keys), **OpenRouter** (`openrouter/...`, including `:free`), **DeepSeek** (`deepseek/...`), **Anthropic** (`anthropic/...`), and **OpenAI-compatible** endpoints (`openai/...`, `vllm/...`, `llamacpp/...`, GitHub Models, Groq).

Pass API keys via environment variables (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`) or store them once outside Git in `~/.config/chamfer/<provider>_api_key` (`chmod 600`):

```bash
mkdir -p ~/.config/chamfer
(umask 077 && printf '%s' 'YOUR_KEY' > ~/.config/chamfer/gemini_api_key)

# Direct cloud generation (e.g., Google Gemini 3.8 Flash via `gemini-flash-latest`)
chamfer run "Implement feature" --model gemini/gemini-flash-latest

# Verification-Gated Hybrid (`$0.00` local Turn 0 -> escalates to cloud ONLY on UT failure)
chamfer --routing-policy hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  run "Fix edge case" --model vllm/chamfer-qwen3.5-4b-reasoner-v1

# Architect-Scribe Hybrid (`<= 140`-word cloud blueprint -> local `$0.00` 7B Scribe writes & verifies patch)
chamfer --routing-policy architect-hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  run "Solve constraint puzzle" --model vllm/chamfer-qwen2.5-coder-7b-v1

# OpenAI-compatible 3-Gate Smart Routing Gateway (`"model": "auto"` + `/v1/chamfer/scorecard`)
chamfer --routing-policy hybrid --hybrid-model gemini/gemini-3.1-flash-lite \
  serve --bind 127.0.0.1:8787 --model vllm/chamfer-qwen3.5-4b-reasoner-v1,vllm/mlx-community/Qwen3.5-9B-MLX-4bit
```

Because Chamfer averages `~4.8k–12k` tokens (up to `~38k` on harder SWE-bench runs) and `~1.17` API requests per task on Polyglot, running a 25-task `BigCodeBench-Hard` or 6–12 issue `SWE-bench Verified` diagnostic slice costs `$0.00` on Free Tiers or `~$0.03–$0.07` total on paid Gemini Flash / DeepSeek / Qwen3-Coder / GPT-4.1-mini APIs.

---

## How Chamfer Compares Against Other Agentic Harnesses

| Dimension | `Claude Code` | `OpenHands` (`CodeAct`) | `Aider` | `SWE-agent` | **`Chamfer v0.7.0` (Rust)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **System Prompt + Tool Schema Tax** | `15,000 – 31,000+` tok | `6,000 – 14,000` tok | `2,500 – 5,000` tok | `1,500 – 7,000` tok | **`63 – 96` tok (`160×–490×` smaller, `0` JSON tools)** |
| **Avg Total Tokens / `SWE-bench` Issue** | `1,000,000 – 3,000,000+` | `1,000,000 – 2,500,000` | `800,000+` | `500,000 – 1,200,000` | **`12k – 38k` tok (`25×–100×` fewer; `11,992` on `v0.3 9B`)** |
| **LLM API Requests / Task** | `20 – 60+` tool turns | `25 – 80+` bash turns | `2 – 8` chat turns | `15 – 45` bash turns | **`1.0 – 2.1` stateless micro-turns (`~1.17` on Polyglot)** |
| **Turn Scaling Across Long Horizons** | Quadratic $O(N^2)$ | Quadratic $O(N^2)$ | Growing chat | Growing trajectory | **Stateless $O(1)$ per turn (`~6.6k–11.3k` bounded wave input)** |
| **16 GB Consumer Mac Local Support** | Cloud-first | Heavy Docker / cloud | BYO server | Docker / cloud | **First-class: `7B` (`35.3` agg.) & `14.7B` (`20.3` agg.), `0` swap** |
| **Blind Fault Localization (`2,500+` files)** | Multi-turn `grep`/`bash` | Multi-turn `bash` | RepoMap + chat | Multi-turn `find` | **Zero-tool Tree-sitter PageRank (`58.3%–75.0%` gold file)** |
| **Verification Sandbox** | Optional OS sandbox | Docker daemon | Host shell | Docker container | **Zero-daemon OS kernel sandbox (Seatbelt / Landlock) + RO `.git` & tests** |
| **Multi-Agent Visibility** | Terminal / `tmux` | Web UI | Single CLI stream | Single CLI log | **Built-in 60fps Ratatui BSP TUI + Native OS Pop-Out Windows + Wire Inspector** |
| **Self-Improvement ("Dreaming")** | Manual `CLAUDE.md` | None built-in | Manual rules | None built-in | **Offline `chamfer-dreamd` (NREM rules `<= 200` tok + on-device MLX QLoRA/ORPO + `revert`)** |

---

## Documentation & Community

- **[docs/CHAMFER_AGENT.md](docs/CHAMFER_AGENT.md):** Chamfer Agent local macOS personal assistant guide — `4B v2`, `9B v1`, `Neutrino-2`, and `30B-A3B` presets, co-resident `4B → 9B` Smart Escalation, Procedural Playbooks, Gmail & Slack Keychain setup, declarative TOML/MCP connectors, Approval Queue, Personal Dreaming, and SwiftUI `.app` build.
- **[docs/M2_FOUNDATIONAL_SLM_ARCHITECTURE.md](docs/M2_FOUNDATIONAL_SLM_ARCHITECTURE.md):** Hardware-grounded blueprint for an M2/MLX-native small foundational model derived from all empirical Apple Silicon measurements (`MLA` trimmable KV, `EAGLE-3`/`MTP`, `48k` vocab, QAT, unfused runtime LoRA, and realistic compute paths).
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md):** Evaluation methodology, tested model registry, `v0.1 → v0.7` ablations, static code quality scoring, CPU packed NEON matmul microbenchmark, and harness token comparisons.
- **[docs/FINE_TUNING.md](docs/FINE_TUNING.md):** Generalizable local model-creation guide (`chamfer vllm quantize-mixed`, multi-architecture QLoRA + ORPO `chamfer dream train-lora`, speculative `GEMM` serving, and published `Feleir/*` artifacts).
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md):** 16-crate Rust workspace architecture (Chamfer Coder + Chamfer Agent), BSP TUI + OS pop-out windows, Tree-sitter PageRank RepoMap, OS kernel sandboxing, and `chamfer-dreamd` design.
- **[presets/models.toml](presets/models.toml):** Built-in model profiles, edit-format mappings, context defaults, and token pricing tables.
- **[CONTRIBUTING.md](CONTRIBUTING.md):** Zero-Prompt-Bloat & Zero-Overfitting engineering invariants, local dev checks, and extension seams.
- **[SECURITY.md](SECURITY.md):** macOS Seatbelt / Linux Landlock defense-in-depth boundaries and vulnerability reporting.
- **[CHANGELOG.md](CHANGELOG.md):** Semantic release history (`v0.1.0` → `v0.7.0`).

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
