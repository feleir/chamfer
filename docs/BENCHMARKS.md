# Chamfer Empirical Benchmark & Evaluation Suite (`v0.1` → `v0.7`)

> [!NOTE]
> **Active Development, Target Hardware & Small-`N` Scope:** Chamfer is pre-1.0 and actively evolving. All local benchmarks execute **100% offline (`$0.00`) on a 16 GB Apple M2 MacBook (`~100 GB/s` memory bandwidth, `~11 GB` macOS `iogpu` Metal wired-memory ceiling)** to evaluate practical consumer-hardware performance without swap thrashing. Every suite below is a **diagnostic engineering slice** (`N=25` of `148` BigCodeBench-Hard, `N=6` of `225` Aider Polyglot, `N=6/12` of `500` SWE-bench Verified, `N=4/5` CRUST-Bench, `N=3` Dream A/B), not a full leaderboard submission.

---

## 0. Evaluation Methodology & Reference Hardware Rig

### Benchmark Horizons & Test-Visibility Regimes
We exclude saturated single-function suites (such as `HumanEval`) from core evaluation and measure across six engineering horizons, explicitly distinguishing **blind** vs. **TDD-in-repo** test visibility:

- **Tier 0 — Structural Localization (`chamfer bench repomap`, `N=4` queries):** Deterministic Tree-sitter + Personalized PageRank Top-1 file recall and token savings on Chamfer's Rust workspace (`0` LLM tokens).
- **Tier 1 — Multi-Library TDD-in-Repo Synthesis (`BigCodeBench-Hard v0.1.4`, `N=25` of `148`, `--use-exec`):** Complex `pandas`, `scipy`, `sklearn`, `matplotlib`, and `flask` tasks. **Important protocol note:** Under `--use-exec`, Chamfer writes `test_solution.py` into the repo read-only, injects `LOCKED_TEST_CONTRACT` into Turn 0 when `<= 165` lines, and runs `test_solution.py` for Turn-1 repair. Results measure **TDD-in-repo repair efficacy** and are **not directly comparable** to blind zero-test single-shot leaderboards.
- **Tier 2 — Multi-Language Repository Editing (`Aider Polyglot`, `N=6` of `225`):** `3` Rust + `3` Python exercises with read-only repo unit tests (`cargo test` / `pytest`), including algorithmic tasks (`rust::alphametics`, `python::book-store`).
- **Tier 3 — Strictly Blind Real-World GitHub Issues (`SWE-bench Verified`, `N=6` & `N=12` of `500`):** Zero file hints across `django/django` (`2,500+` files) and `sympy/sympy` (`1,500+` files); gold `test_patch` is applied strictly **post-solve** for evaluation.
- **Tier 4 — Multi-File C → Safe Rust Migration (`CRUST-Bench`, `N=4` & `N=5` C repos):** Enforces `100%` `0 unsafe` with bounded $O(1)$ per-wave context (`~6.6k–11.3k` peak input tokens depending on module size). Compile pass, per-module step completions, and full-repo `cargo test` pass are tracked separately.
- **Tier 5–6 — Offline Dreaming, Autonomy, Speculative `GEMM` & CPU Microbenchmarks:** Controlled held-out Dreaming A/B (`H1..H3`), Autonomous Subagent Planning (`N=5`), 4-Model Local Tournament Race (`N=4`), Apple M2 speculative `GEMV → GEMM` throughput ([`track1_speculative_gemm_benchmark_v07.json`](../eval/results/track1_speculative_gemm_benchmark_v07.json)), and a standalone CPU-only C packed NEON matmul microbenchmark ([`bench_packed_swar_lut_matmul.py`](../eval/bench_packed_swar_lut_matmul.py), not integrated into MLX GPU inference).

### Four Orthogonal Measurement Dimensions
1. **Verified Task Completion (`Pass@1` & `Pass@2`):** Runs inside unprivileged OS kernel sandboxes (**macOS Seatbelt** / **Linux Landlock**, no Docker daemon, network denied) with `.git` and test files locked **Read-Only** (`TestTamperGuard`), a **Non-Empty Diff Gate**, and ephemeral artifact scrubbing (`.sqlite3`, `__pycache__`).
2. **Token Economics & Horizon Scaling:** Pre-flight BPE breakdown (`Sys | Dream | RepoMap | Deps | Slices | Spec/UT`), exact cached/reasoning/code-output ledger counts, effective tokens per solved task, and bounded $O(1)$ per-wave input context.
3. **Static Code Quality (`0–100` Score):** Post-verification `cargo clippy` (Rust), `ruff check` (Python), Tree-sitter **McCabe Cyclomatic Complexity (CC)**, and anti-pattern penalties (`.unwrap()`, `unsafe`, `todo!()`, bare `except:`).
4. **Zero-Overfitting Discipline:** Harness changes must be problem-agnostic and pass the disjoint 3.5-minute **Fast Dev Cycle** ([`run_fast_dev_cycle.py`](../eval/run_fast_dev_cycle.py) → [`fast_dev_cycle_v03.json`](../eval/results/fast_dev_cycle_v03.json)) before held-out evaluation. Fine-tuning pairs ([`Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo)) are audited for `0` benchmark overlap; on-device QLoRA training is gated by a one-sided clamped NLL regression guard (`0.00000` nats regression) on the `6` anchor tasks in [`presets/lora_anchor_replay.jsonl`](../presets/lora_anchor_replay.jsonl).

### Reference Local Hardware & Runtime Stack
- **Host:** Apple M2 (`16 GB` Unified Memory, `~100 GB/s` bandwidth, `~11 GB` macOS `iogpu` wired-memory ceiling).
- **Local Engines:** **Apple Silicon `vllm-mlx 0.6.0`** (`--continuous-batching --enable-prefix-cache --kv-cache-quantization-bits 8 --embedding-model mlx-community/bge-small-en-v1.5-4bit`), **Chamfer `--speculative` MLX `GEMM` server** ([`presets/chamfer_mlx_speculative.py`](../presets/chamfer_mlx_speculative.py)), and **Ollama `0.40.21`** (MLX backend).
- *(Larger checkpoints exceeding `16 GB` GPU headroom — e.g., `DeepSeek-Coder-V2-Lite-4bit` on `>= 3k`-tok prompts, `qwen3.8:27b` [~19 GB], and `Qwen4-35B-A3B-4bit-text` [~29.1 GB] — are configured in [`presets/models.toml`](../presets/models.toml) for `24–64 GB` Macs.)*

---

## Tested Models & Artifact Registry

| Model / Artifact | Source Link | Runtime & Size (`16 GB` Fit) | Role in Evaluation |
| :--- | :--- | :---: | :--- |
| **`FermionResearch/Neutrino-2`** *(Fermion Metal)* | [Hugging Face](https://huggingface.co/FermionResearch/Neutrino-2) | `fermion` · `4.84 GB` (`5.88 GB` phys @ `32K` `--kv compact`) · Fits `8–16 GB` | `26.4B` sub-2-bit looped reasoner · **`100%` (`5/5`) Fast Eval**, **`50%` (`3/6`) Polyglot**, **`100%` (`12/12`) Gmail+Slack**, **`75%` (`30/40`) When2Call** |
| **`Feleir/chamfer-qwen2.5-coder-7b-v1`** *(+ [`7b-lora`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-lora))* | [Hugging Face](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1) | `vllm-mlx` · `3.99 GiB` (`4.72 GB` w/ `0.5B`) · Fits `16 GB` | `v0.7` QLoRA+ORPO `7.6B` specialist (`7.620 GB` peak train RAM) |
| **`Feleir/chamfer-qwen2.5-coder-14b-mixed34`** | [Hugging Face](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34) | `vllm-mlx` · `6.41 GiB` (`7.24 GB` w/ `0.5B`) · Fits `16 GB` | `v0.7` `mixed_3_4` `14.7B` coder (`20.32 tok/s` agg., `0` OOM @ `11.3k` tok) |
| **`Feleir/chamfer-qwen3.5-4b-reasoner-v1`** *(+ [`reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora))* | [Hugging Face](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) | `vllm-mlx` · `2.21 GB` (`~3.6 GB` active) · Fits `8–16 GB` | `v0.5` `<think>`-preserved `4B` ORPO specialist (`6.001 GB` peak train RAM) |
| **`Feleir/chamfer-qwen3.5-4b-patch-v1`** *(+ [`patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora))* | [Hugging Face](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1) | `vllm-mlx` · `2.21 GB` (`~3.6 GB` active) · Fits `8–16 GB` | `v0.5` zero-think Turn-0 patch `4B` specialist (`5.570 GB` peak train RAM) |
| **`Feleir/chamfer-code-patch-orpo`** | [HF Dataset](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) | `180` pairs × `3` variants (`0` overlap) | Benchmark-disjoint compiler/UT-verified contrastive SFT+ORPO dataset |
| **`mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit`** | [Hugging Face](https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit) | `vllm-mlx` · `0.27 GiB` | Co-resident neural drafter for `--speculative` (`4.35–4.39` tok/sweep) |
| **`mlx-community/bge-small-en-v1.5-4bit`** | [Hugging Face](https://huggingface.co/mlx-community/bge-small-en-v1.5-4bit) | `vllm-mlx` · `~95 MB` | Default co-served semantic RepoMap reranker (`>= 16 GB` Macs) |
| **`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`** | [Hugging Face](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit) | `vllm-mlx` · `4.28 GB` (`4.72 GB` w/ `0.5B`) · Fits `16 GB` | `v0.6` upstream `7B` baseline; directly timed in `track1_speculative_gemm_benchmark_v07.json` |
| **`mlx-community/Qwen3.5-4B-MLX-4bit`** | [Hugging Face](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) | `vllm-mlx` · `2.85 GB` → `2.205 GB` text-only · Fits `8–16 GB` | `v0.3`/`v0.4` upstream `4B` MLX baseline (`28.4–30.9 tok/s` text-only) |
| **`mlx-community/Qwen3.5-9B-MLX-4bit`** / **`Qwen3-8B-4bit`** | [Qwen3.5-9B](https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit) · [Qwen3-8B](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | `vllm-mlx` · `4.69 GB` (text-only) / `4.61 GB` · Fits `16 GB` | `v0.5` co-resident `4B ↔ 9B` cascade & `v0.3` Qwen3-8B autonomy baseline |
| **`mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`** | [Hugging Face](https://huggingface.co/mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx) | `vllm-mlx` · `8.84 GB` · **Requires `>= 24 GB`** | `v0.6` Sparse MoE (`16B/2.4B`) ceiling test (hits `~11 GB` M2 `iogpu` cap) |
| **`ollama/qwen3.5:4b`** & **`ollama/qwen3.5:9b`** | [Ollama `qwen3.5`](https://ollama.com/library/qwen3.5) | Ollama `0.40.21` · `3.97 GB` / `7.64 GB` · Fits `16 GB` | `v0.1`–`v0.3` local baselines, executed `--cascade 4b,9b`, Dream A/B, & Race |
| **`ollama/mimo-v2.6:9b`** & **`ollama/gemma4:e4b`** | [Ollama `mimo-v2.6`](https://ollama.com/library/mimo-v2.6) · [Ollama `gemma4`](https://ollama.com/library/gemma4) | Ollama `0.40.21` · `8.71 GB` / `9.46 GB` · Fits `16 GB` | `v0.2` diverse local baselines & 4-Model Tournament Race |
| **Google `Gemini 3.8 Flash`** & **`Gemini 3.1 Flash-Lite`** | [Gemini API Docs](https://ai.google.dev/gemini-api/docs/models) | Cloud (`$0.00` Free Tier / `$0.10–$2.50` per 1M tok) | `v0.3` direct cloud validation & `v0.5`–`v0.6` Hybrid / Architect burst tier |

---

## 1. Executive Summary (`v0.7.0` Master Scorecard & `v0.1 → v0.7` Evolution)

### 1.1 `v0.7.0` Master Scorecard (`Apple M2 16 GB`, Diagnostic Slices)

| Model / Strategy | Class & Cost | Footprint / Measured Decode | `BigCodeBench-Hard` *(TDD-in-repo, `N=25`)* | `Aider Polyglot` *(`N=6`)* | `SWE-bench Verified` *(Strictly Blind)* | `CRUST-Bench` *(`C → Safe Rust`, `0 unsafe`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1)** | Single · `$0` | `4.72 GB` · `35.3–40.6`* *(same arch as stock 7B)* | `36.0%` P@1 (`9/25`) | `0.0%` (`0/6`, `478.8s`) | — | `1/4` (`25%`) compile · **`0/4` test** · `2/4` `libbeaufort` steps · `22` warns |
| **[`chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34)** | Single · `$0` | `7.24 GB` · **`20.32` agg.** (`23.43` `W1` `2.09×`; `18.81` `W3` `2.26×`)† | `36.0%` P@1 (`9/25`, `-28.6%` tok) | `16.7%` P@1 (`1/6`, `94/100`) | — | `0/4` compile · **`0/4` test** · `0/4` `libbeaufort` steps · `7` warns |
| **[`Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit)** | Single · `$0` | `4.28 GB` (`4.72 GB` w/ `0.5B`) · `17.35` / **`35.32`** (`2.04×`, peak `40.57`)† | `36.0%` P@1 (`9/25`, `9/9` Ruff-clean) | `0.0%` (`0/6`, `488.1s`) | `16.7%` (`1/6`, `33.3%` loc) | `1/4` (`25%`) compile · **`0/4` test** · `0/4` `libbeaufort` steps · `12` warns |
| **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** *(text-only)* | Single · `$0` | `2.21 GB` (`3.6 GB` act.) · `28.4–30.9 tok/s` | `40.0%` P@1 / `44.0%` P@2 (`11/25`) | `0.0%` P@1 (`16.7%` P@2 `v0.3`) | `16.7%` (`2/12`, `50%` loc) | `1/5` (`20%`) compile (`leftpad`) · **`0/5` test** · `33` warns |
| **[`chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1)** | Single · `$0` | `2.21 GB` (`~3.6 GB` act.) · `~28.4–30.9`* | `40.0%` (`10/25`) | `0.0%` (`0/6`, `898s`) | `0.0%` (`0/6`, `33.3%` loc) | `0%` test (`32` warns) |
| **[`chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1)** | Single · `$0` | `2.21 GB` (`~3.6 GB` act.) · `~28.4–30.9`* | `24.0%` (`6/25`) | `16.7%` (`1/6`, `100/100`, `657s`) | `0.0%` (`0/6`) | `0%` test (`27` warns) |
| **[`ollama/qwen3.5:9b`](https://ollama.com/library/qwen3.5)** | Single · `$0` | `7.64 GB` (Ollama MLX) | `36.0%` P@1 / `40.0%` P@2 | `16.7%` P@1 / `33.3%` P@2 | `16.7%` (`2/12`; `25%` `2/8`) | `leftpad` compiled & ran test binary |
| **[`ollama/mimo-v2.6:9b`](https://ollama.com/library/mimo-v2.6)** | Single · `$0` | `8.71 GB` (Ollama MLX) | `12.0%` P@1 / `16.0%` P@2 | `0.0%` (`0/6`) | — | — |
| **[`Gemini 3.8 Flash`](https://ai.google.dev/gemini-api/docs/models)** *(direct)* | Single Cloud · `$0` Free | Cloud (`~1.17` calls/task, `6,634` tok/ans.) | — | `66.7%` P@1 / `83.3%` P@2 (`100%` Rust) | — | — |
| **`ollama/qwen3.5:4b → qwen3.5:9b`** | **Executed** Cascade · `$0` | Sequential (`16 GB`) | **`52.0%` P@2 (`13/25`)** (`9` `4B` + `4` `9B`) | `33.3%` P@2 (`2/6`) | — | — |
| **Hybrid (`4B-reasoner-v1 → Flash-Lite`)** | **Executed** Hybrid · `$0.03` | `2.21 GB` local + API burst | `48.0%` (`12/25`: `7` local + `5` cloud, `$0.033`) | `83.3%` (`5/6`: `0` local + `5` cloud) | `33.3%` (`2/6`: `0` local + `2` cloud, `$0.031`) | — |
| **Architect-Scribe (`Flash-Lite → 7B`)** | **Executed** Blueprint→Local | `4.28 GB` local Scribe | — | `50.0%` (`3/6`, `rust::alphametics` `10/10`) | — | — |
| **`7B-v1 ∪ 14B-mixed34`** *(separate runs)* | **Post-Hoc Oracle Union** · `$0` | Not a single executed run | `48.0%` (`12/25`) *(w/ `4B`: `52–60%`)* | `16.7%` (`1/6`) | — | `1/4` compile · **`0/4` test** |

*\*Inherited topology throughput from directly timed base models (`Qwen2.5-Coder-7B-Instruct-4bit` / text-only `Qwen3.5-4B-MLX-4bit`); fused LoRA adds `0 ms` runtime overhead.*
*†Both `7B` and `14B` neural-draft benchmarks recorded **`2/3` exact greedy token matches** vs. `B=1` `GEMV` (`1/3` minor FP `GEMV`-vs-`GEMM` tie-break). `14b-mixed34` Suffix `GEMM` measured `10.02 tok/s` aggregate (`0.99×`: `W1` `13.34` [`1.19×`], `W2` `11.18` [`1.03×`], `W3` `6.88` [`0.83×`]).*

### 1.2 Longitudinal `v0.1 → v0.7` Milestone Progression by Tier

| Tier | Diagnostic Suite | `v0.1` Baseline (`9B`) | `v0.3` Cascade / `9B` | `v0.4` Text-Only `4B` (`2.21 GB`) | `v0.5`–`v0.6` ORPO, AST Probes & Hybrid | `v0.7` Speculative `GEMM`, `14.7B` `mixed_3_4`, & `7B-v1` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Tier 0** | **RepoMap + AST Slicer** (`N=4`) | `100%` Top-1 (`-77.1%` tok) | `100%` Top-1 (`-77.1%` tok) | `100%` Top-1 (`-82.2%` tok) | `100%` Top-1 (`-86.83%` tok, `3,501` vs `26,590`) | `100%` Top-1 (`-86.83%` tok, `0` LLM tokens) |
| **Tier 1** | **`BigCodeBench-Hard`** *(TDD-in-repo, `N=25`)* | `28%` P@1 · `36%` P@2 | `52.0%` P@2 (executed `4B→9B`) | `40%` P@1 · `44%` P@2 (`2.25×` faster) | `40%` (`4B-reasoner`) · `36%` (`7B`, `9/9` Ruff) · `48%` Hybrid (`7` local + `5` cloud, `$0.033`) | `36%` P@1 each (`7B-v1` & `14B-mixed34`, `-28.6%` tok) · `48%` (`12/25`) post-hoc oracle union |
| **Tier 2** | **`Aider Polyglot`** *(`N=6`)* | `16.7%` P@1 · `33.3%` P@2 | `33.3%` local · `83.3%` `Gemini 3.8` | `0%` P@1 (`5/6` zero-lint) | `16.7%` (`4B-patch`) · `83.3%` Hybrid (`0/6` local) · `50%` Architect | `16.7%` first-shot P@1 on local `14B-mixed34` (`94/100` qual); `7B-v1` `0/6` (`478.8s`, `-1.9%` vs stock) |
| **Tier 3** | **`SWE-bench Verified`** *(Strictly Blind)* | `0%` (`0/8`) · `12.5%` loc | `16.7%` (`2/12`, `25%` `2/8`) · `58.3%` loc | `16.7%` (`2/12` on `2.21 GB` `4B`) | `16.7%` (`1/6` local `7B`) · `33.3%` (`2/6`) Hybrid (`0/6` local, `$0.031`) · `2×` loc | `—` (not re-run in `v0.7`); `12k–38k` tok/issue (`11,992` on `v0.3 9B`) |
| **Tier 4** | **`CRUST-Bench`** *(`C → Safe Rust`, `0 unsafe`)* | `0%` compile (`0/5` test) | `leftpad` compiled (`-57%` tok) | `1/5` (`20%`) compile on `4B` (`0/5` test) | `1/4` (`25%`) compile on `7B` (`0/4` test, `0/4` `libbeaufort`, `12` warns) | `7B-v1`: `1/4` compile, `0/4` test, `2/4` `libbeaufort` steps (`22` warns); `14B`: `0/4` compile/test (`7` warns, `11.3k` peak tok) |
| **Tier 5** | **Offline Dreaming + On-Device QLoRA** | `0%` (`0/3`) Cold | `100%` (`3/3`) `9B` (`-59.4%` tok) | `33.3%` `4B` + `4.42 GB` QLoRA | `mx.stop_gradient` SIMD QLoRA+ORPO (`5.57–6.00 GB` peak, `0.00000` anchor NLL regression) | Multi-arch `discover_lora_target_keys` + `7B` ORPO (`-79.6%` loss, `7.620 GB` peak) |
| **Tier 6** | **Autonomy, Speed & Scaffolding** | Single-model runs | `75%` (`3/4`) 4-Model Race | `100%` (`5/5`) Autonomy (`22.8s`) | `< 0.5s` co-resident `4B↔9B` | `~2×` Speculative `GEMM` (`35.3` `7B`, `20.3` `14B`, `2/3` exact) · `104`-LOC TS scaffold (`0` unclosed fences) |

---

## 2. Benchmark-Driven Architectural Evolution (`v0.2` & `v0.3`)

### 2.1 Six `v0.2` Core Upgrades
1. **Two-Stage Zero-Tool `RepoMap` Micro-Localization (`> 40` files) + Auto-Budget Giant-Class AST Slicing** ([repomap.rs](../crates/chamfer-context/src/repomap.rs), [slicer.rs](../crates/chamfer-context/src/slicer.rs), [pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)): Pruned ubiquitous `__init__` hub noise, added a `~500`-token `TARGET_FILES:` fault-localization pass on `> 40`-file unpinned repos, sliced 14-line headers on `> 130`-line container classes, and added dynamic `16,384` `safe_num_ctx` sizing (eliminating `100%` of `SWE-bench` budget overflows).
2. **Selective Functional-Only Native `num_predict: 448` `<think>` Scratchpad** ([ollama.rs](../crates/chamfer-llm/src/ollama.rs), [pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)): Runs Turn 0 and compiler/syntax repairs at 1-pass `think: false` speed, enabling the `<= 448`-token `<think>` scratchpad strictly on post-compile functional unit-test assertion failures with full MLX KV-cache warmth.
3. **Separated Compiler Repair Allowance + Early Compiler-Stall Stopping + Monotonic `BestWorktreeSnapshot` Rollback** ([pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)).
4. **Surgical `SearchReplace` Repair Routing (`> 22` lines on `turn_idx >= 1`) + Fenced Conflict-Marker Parser** ([formats.rs](../crates/chamfer-patch/src/formats.rs)).
5. **Full-File Stem-Filtered Locked-Test Contract Extractor** ([pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)).
6. **`0-ms` Tree-sitter `InterfaceSignatureGuard`** ([syntax.rs](../crates/chamfer-patch/src/syntax.rs)).

### 2.2 Five `v0.3` Systems-Retrospective Upgrades & Zero-Overfitting Fast Dev Cycle (`31/31` Unit Tests)
Forensic analysis of `v0.2` failures across `SWE-bench Verified`, `BigCodeBench-Hard`, and the 4-Model Tournament Race motivated five **100% problem-agnostic** `v0.3` upgrades—validated first on an **out-of-slice Zero-Overfitting Fast Dev Cycle** ([run_fast_dev_cycle.py](../eval/run_fast_dev_cycle.py) → [fast_dev_cycle_v03.json](../eval/results/fast_dev_cycle_v03.json), `3/3` checks green) before running any held-out evaluation suite:

1. **Elision-Marker-Aware + EOF-Closed `SEARCH/REPLACE`, Multi-File Target Inference & Non-Empty Diff Gate** ([formats.rs](../crates/chamfer-patch/src/formats.rs), [lib.rs](../crates/chamfer-patch/src/lib.rs), [pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)):
   - Matches `SEARCH` blocks cleanly across `# ... (lines X..Y omitted) ...` AST-slicer elision comments when both outer anchors match uniquely, accepts single-hunk EOF-closed `=======` replacements gated by `0-ms` non-regressing Tree-sitter syntax validation, infers unique matching files across multi-file `editable_files` when a path header is omitted, caps `NEED_CONTEXT:` strictly at 1 expansion (`system_contract_for_turn`), and rejects `0`-net-diff turns before verification.
   - **Measured Impact:** Eliminated **`100%` of zero-diff `SWE-bench` exits** (`5/12` → **`0/12`**) and tripled Turn-1 surgical repair rescues on `BigCodeBench-Hard` (`1` rescue → **`4` rescues**).
2. **Stopword-Filtered Specificity-Ranked AST Span Slicing & Exact-Stem / Rare-Symbol IDF `RepoMap` Boosting** ([slicer.rs](../crates/chamfer-context/src/slicer.rs), [repomap.rs](../crates/chamfer-context/src/repomap.rs)):
   - Replaces top-to-bottom greedy 3-char substring slicing (which previously saturated token budgets on top-of-file `get`/`set`/`add` helpers in 2,500-line modules) with length-weighted identifier specificity + body-occurrence AST span ranking, plus exact file-stem (`+65.0`) and rare-definition/reference IDF PageRank seed weights.
   - **Measured Impact (`SWE-bench Verified`):** Blind gold-file localization rose from **`41.7%` (`5/12`) → `58.33%` (`7/12`)** across all 12 issues (**`75.0%` [`6/8`]** on the 8-issue slice; **`100%` [`6/6`]** on the first 6 SymPy issues) while cutting average tokens per issue by **`-25.5%`** (`16,104` → **`11,992.1` tok**).
3. **Ephemeral Runtime Test-Artifact Scrubbing (`.sqlite3`, `__pycache__`, `.pytest_cache`, `.coverage`)** ([worktree.rs](../crates/chamfer-vcs/src/worktree.rs), [pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)):
   - Filters runtime DB/cache artifacts from `WorktreeManager::diff_worktree` and cleans verification-spawned untracked files pre/post test runs so test side-effects never masquerade as source edits.
   - **Measured Impact:** Unlocked Chamfer's **first blind `django/django` (`15m–1h`, `2,500+` files) `SWE-bench Verified` resolution (`django__django-17084`, `8,430` tok, `134.0s`)**, which had previously exited with a polluted `.sqlite3` test DB diff in `v0.2`!
4. **Speculative Model Cascade (`--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`)** ([pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs), [main.rs](../crates/chamfer-cli/src/main.rs)):
   - Runs Turn 0 on ultra-fast `qwen3.5:4b` (`3.97 GB`, `~1.6k` tok / `~30s`) and automatically escalates Turn `>= 1` to `qwen3.5:9b` (or a cloud frontier model) with the concrete failing unit-test traceback only when Turn 0 fails verification.
   - **Measured Impact (`BigCodeBench-Hard`, 25 tasks):** `4B` alone matched `9B`'s entire `36.0%` (`9/25`) `Pass@1`, and `9B` escalation rescued `4` additional tasks—lifting `Pass@2` from **`40.0%` (pure `9B`) → `52.0%` (`13/25` Cascade)**!
5. **Auto-Triggered Background Dreaming (`maybe_spawn_auto_dream_daemon`)** ([pipeline.rs](../crates/chamfer-swarm/src/pipeline.rs)):
   - Passively checks `unconsolidated_episodes` after every completed coding session and spawns a detached background `chamfer-dreamd --once --no-rem-replay` OS process (`0 ms` foreground latency) whenever a repository accumulates `>= 5` unconsolidated episodes (`CHAMFER_DISABLE_AUTO_DREAM=1` isolates single-task benchmarks).

### 2.3 Six `v0.4.0` / `v0.4.1` Local-AI & Harness Upgrades (`52/52` Unit Tests, `0` Clippy Warnings)
Deep empirical forensics of `v0.3` wire logs (`/tmp/chamfer-vllm-mlx-8000.log`) and benchmark failures motivated six problem-agnostic `v0.4.0` architectural upgrades evaluated apples-to-apples on the **exact same `Qwen3.5-4B-MLX-4bit` local Apple M2 model**:

1. **`vllm-mlx` `ThinkingAwareLogitsProcessor` Fix + Apple-Silicon-Calibrated Adaptive `<think>` Controller** ([cloud.rs](../crates/chamfer-llm/src/cloud.rs), [vllm_mlx.rs](../crates/chamfer-llm/src/vllm_mlx.rs), [funnel.rs](../crates/chamfer-swarm/src/funnel.rs)):
   - Uncovered that `vllm-mlx 0.6.0` ignores `chat_template_kwargs.enable_thinking` when `--default-thinking-token-budget 448` is set globally, attaching `ThinkingAwareLogitsProcessor(budget=448)` even on `ThinkingMode::Off` turns and force-injecting `\n</think>` into source code at token 448.
   - Removed the global flag, sent explicit top-level `"enable_thinking": bool` + additive `max_tokens = code_max + think_budget`, and calibrated per-turn budgets (`0` on standard Turn 0, `256` on Spec/Rust trait synthesis & syntax repairs, `512` on failing unit-test assertions, `768` on Turn `>= 2`).
   - **Measured Impact (`BigCodeBench-Hard`, `25` tasks on `Qwen3.5-4B-MLX-4bit`):** First-shot **`Pass@1` jumped from `24.0%` (`6/25`) → `40.0%` (`10/25`, `+16.0 pts`)**, **`Pass@2` jumped from `36.0%` (`9/25`) → `44.0%` (`11/25`, `+8.0 pts` — beating `7.64 GB` `ollama/qwen3.5:9b`'s `40.0%`!)**, and total wall-clock time dropped **`2.25×` (`3,361.5s` → `1,491.8s`, `-55.6%`)**!
2. **`-645 MB` Text-Only MLX Vision-Tower Strip (`chamfer vllm optimize`) + Default Co-Served `bge-small-en-v1.5-4bit` Embedder + Q8 KV Cache** ([chamfer_mlx_tuner.py](../presets/chamfer_mlx_tuner.py), [vllm_mlx.rs](../crates/chamfer-llm/src/vllm_mlx.rs), [repomap.rs](../crates/chamfer-context/src/repomap.rs)):
   - `chamfer vllm optimize mlx-community/Qwen3.5-4B-MLX-4bit` strips `vision_tower.*` and scrubs `_VLM_CONFIG_KEYS` in **`3.54s`**, shrinking checkpoint weights from **`2.85 GB` → `2.205 GB` (`-645 MB`, `-22.6%`)** and switching `vllm-mlx` from `Model route: MLLM` (`mllm=True`, `10.3s` prefill) to pure **`Model route: LLM` (`mllm=False`, `3.6 GB` active Metal RAM including Q8 KV cache and co-served `bge-small-en-v1.5-4bit`)** (embedder user-disableable via `--no-embedding-model`).
3. **Zero-Token External Dependency Stub Grounding, Nested-`def` AST Slicer Fix & Long-Docstring Folding** ([grounding.rs](../crates/chamfer-context/src/grounding.rs), [slicer.rs](../crates/chamfer-context/src/slicer.rs), [formats.rs](../crates/chamfer-patch/src/formats.rs)):
   - Extracts installed library signatures (`Cargo.lock`, `.venv` `site-packages`, `node_modules/**/*.d.ts`) in `< 15ms`, prevents nested Python `def` helpers from truncating outer functions at line 14, folds `> 16`-line Python docstrings, adds persistent Zstd incremental `RepoMap` caching (`.chamfer/cache/repomap_v2.zst`), and adds Tier 3.5/3.8 blank/comment-insensitive & fuzzy `SEARCH/REPLACE` matching.
   - **Measured Impact (`SWE-bench Verified`, `12` blind `1.5k–2.5k+`-file issues on `2.205 GB` `Qwen3.5-4B`):** **Doubled blind issue resolution from `8.33%` (`1/12`) → `16.67%` (`2/12`)**—matching `7.64 GB` `ollama/qwen3.5:9b`'s `16.67%` score and unlocking a **new blind `15m–1h` solve (`sympy__sympy-23950` in `5,278` tok / `42.5s`)** (`4` distinct blind `SWE-bench Verified` issues solved across `v0.2`–`v0.4`)!
4. **Resilient `llguidance` JSON + Numbered-List Subagent Planner & Recursive `impl`/`class` Member 3-Way AST Merge** ([autonomy.rs](../crates/chamfer-swarm/src/autonomy.rs), [combiner.rs](../crates/chamfer-vcs/src/combiner.rs)):
   - **Measured Impact (`Subagent Autonomy`, `5` blind scenarios):** Mode decision accuracy rose from **`80.0%` (`4/5`) → `100.0%` (`5/5`)**, rescuing `M2_three_module_data_pipeline` (`3` disjoint subagents, `100%` UTs green).
5. **`CRUST-Bench` Missing-Skeleton AST Grafting & Sibling Crate Signature Context** ([syntax.rs](../crates/chamfer-patch/src/syntax.rs), [crust.rs](../crates/chamfer-bench/src/crust.rs)):
   - **Measured Impact (`CRUST-Bench`, `5` C → Safe Rust repos on `4B` 4-bit):** Compile pass rose from **`0.0%` (`0/5`) → `20.0%` (`1/5`, `leftpad` `compile=true` + `0 unsafe`)**, `libbeaufort` solved `1/4` modules (up from `0/3`), and Clippy warnings dropped **`-49.2%`** (`65` → `33`).
6. **Pass-4 On-Device Apple Silicon MLX `GatedDeltaNet`-Chunked QLoRA + ORPO Weight Consolidation & Tier-A Packaging** ([lora.rs](../crates/chamfer-dream/src/lora.rs), [chamfer_mlx_tuner.py](../presets/chamfer_mlx_tuner.py)):
   - Verified live on `16 GB` Apple M2 at **`4.415 GB` peak Metal RAM** (`chunked_gated_delta: true`, `0.0` nats anchor KL drift, `0.0019` max relative Frobenius norm, `14.54 MB` adapter) vs. `13.85 GB` swap thrashing on stock `mlx_lm`, with `< 5s` `chamfer dream revert` rollback.

### 2.4 `v0.5.0` Head-to-Head Evaluation: Local QLoRA+ORPO Specialists vs. `4B → 9B` Local Cascade vs. Verification-Gated Hybrid (`16 GB` Apple M2)

In `v0.5.0`, we built a `180`-pair compiler/unittest-verified benchmark-disjoint ORPO dataset (`88` Python + `82` `rustc --test` + `10` `NEED_CONTEXT:`, `0` benchmark leakage — published at [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo); full methodology in [FINE_TUNING.md](FINE_TUNING.md)), accelerated Apple Silicon `GatedDeltaNet` QLoRA+ORPO training `44×` via native Metal SIMD recurrence + scalar-chain-rule sequential ORPO (`5.57–6.00 GB` peak Metal RAM, `0.0` anchor KL forgetting, published at [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) & [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1)), added Tier 3.9 Tree-sitter AST symbol replacement + `-86.83%` proportional RepoMap slicing, and evaluated all four routing/model architectures head-to-head:

| Benchmark | Stock `Qwen3.5-4B` (`v0.4`, `$0`) | `4B-patch-v1` (Zero-Think ORPO, `$0`) | `4B-reasoner-v1` (`<think>` ORPO, **Opt 2**, `$0`) | `4B → 9B` Local Smart Cascade (**Opt 1+2**, `$0`) | **Hybrid `4B → Gemini 3.1 Flash-Lite` (Opt 1+4)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RepoMap + AST Slicer** (`4` queries) | `100%` Top-1 (`-82.2%` tok) | **`100%` Top-1 (`-86.83%` tok)** | **`100%` Top-1 (`-86.83%` tok)** | **`100%` Top-1 (`-86.83%` tok)** | **`100%` Top-1 (`-86.83%` tok)** |
| **Aider Polyglot** (`6` tasks: `3` Py + `3` Rust) | `0.0%` (`0/6`) · `883s` | **`16.7%` (`1/6`, `100/100` qual)** · **`657s` (`-25.6%`)** | `0.0%` (`0/6`) · `898s` | `0.0%` (`0/6`, `4/6` zero-lint) · `1,428s` | **`83.3%` (`5/6`, `96.9/100` qual) · `268s` (`2.9×` faster than pure cloud!)** |
| **BigCodeBench-Hard** (`25` multi-lib tasks) | `44.0%` (`11/25`) · `1,492s` | `24.0%` (`6/25`, `0` `<think>`) · `2,208s` | **`40.0%` (`10/25`, `+16 pts` vs `patch-v1`)** · `1,771s` | `36.0%` (`9/25`: `7` `4B` + `2` `9B`) · `3,364s` | **`48.0%` (`12/25`: `7` local `$0` + `5` cloud) · `1,137s` (`3×` faster) · `$0.033` total** |
| **SWE-bench Verified** (`6` blind `django`/`sympy` issues) | `16.7%` (`2/12` full `v0.4` · `25,583` tok/issue) | `0.0%` · `21,126` tok/issue | — | `0.0%` (`16.7%` loc) · `13,061` tok/issue | **`33.3%` (`2/6`, both cloud: `django-17084`, `sympy-24539`) · `753s` · `$0.031` total** |
| **Offline Dreaming A/B** (`H1..H3` held-out) | **`+33.3%`** (`0% → 33.3%`) | `0.0%` (`73`-tok rules, `0` `<think>`) | **`+33.3%` (`0% → 33.3%` first-shot in `17s`)** | — | — |
| **Subagent Autonomy** (`5` blind scenarios) | **`100.0%` (`5/5`)** · `22.8s` | **`100.0%` (`5/5`)** · `25.7s` | **`100.0%` (`5/5`)** | — | — |
| **CRUST-Bench** (`C → Safe Rust`) | `0%` UT (`33` warns) | `0%` UT (**`27` warns**, `CircularBuffer` `0`) | `0%` UT (`32` warns) | `0%` UT (`1/4` `libbeaufort` compiling, `bitset` `2` warns, `CircularBuffer` `0`) | — |

**Key `v0.5.0` Empirical Findings:**
1. **Qwen 3.5 Hybrid `<think>` Chat-Template Prompt-Masking Discovery:** Training on code-only responses without passing `enable_thinking=False` left `\n</think>` unmasked in `patch-v1`, teaching it to suppress Turn-1 reasoning (`BigCodeBench-Hard` `44% → 24%`) while making it a faster Turn-0 surgical patcher (`Aider Polyglot` `0% → 16.7%`). Masking `<think>\n\n</think>\n\n` cleanly + adding `110` concise `<think>...</think>` traces in `reasoner-v1` (`0.5414 → 0.1320` loss, `-75.6%`) immediately restored **`+16.0 pts` on `BigCodeBench-Hard` (`40.0%`)** and **`+33.3 pts` on Offline Dreaming A/B**.
2. **Co-Resident Multi-Model Apple Silicon `vllm-mlx` Contention Fix:** Running two `BatchedEngine` background threads concurrently inside one `vllm-mlx` process deadlocks Metal `BatchGenerator` GPU streams (`Stream(gpu, 10)`). Configuring `--models-config` cascades with `SimpleEngine` (`continuous_batching: false`) + `--prefix-trie-cache` enabled `< 0.5s` co-resident `4B ↔ 9B` switching inside `~7.6 GB` Unified Memory with `0` swap.
3. **Verification-Gated Hybrid Routing Is Pareto-Optimal on `16 GB` Hardware:** Letting full-speed `BatchedEngine` `4B-reasoner-v1` handle Turn 0 locally (`$0.00`, `16–25s`, solving `58%` of `BigCodeBench-Hard` wins locally) and bursting *only* deterministic UT failures to `gemini/gemini-3.1-flash-lite` achieved **`83.3%` on Aider Polyglot** (`96.9/100` quality vs. `81.8` pure cloud, `2.9×` faster), **`48.0%` on BigCodeBench-Hard for `$0.033` total**, and **`33.3%` on blind SWE-bench Verified for `$0.031` total**.

### 2.5 `v0.6.0` Architectural Upgrades: Decomposed AST Probes, Code-Native `7B` vs. `16B` MoE Ceiling, & `Architect-Scribe` Hybrid

To directly address the `4B` monolithic-turn and parameter-capacity bottlenecks identified in `v0.5.0`, `v0.6.0` evaluated four architectural upgrades on the same `16 GB` Apple M2:

| Architecture / Model (`v0.6.0`) | Weight / Metal RAM | `Aider Polyglot` (`6` Py+Rust) | `BigCodeBench-Hard` (`25` Tasks) | `SWE-bench Verified` (`6` Blind Repos) | `CRUST-Bench` (`C → Safe Rust`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`DeepSeek-Coder-V2-Lite-4bit` (`16B/2.4B` Sparse MoE)** *(Local `$0`)* | `8.84 GB` *(hits `11 GB` M2 `iogpu` cap >=3k tok)* | `0.0%` (`3` Metal OOMs) | `3/14` partial (`29.8 tok/s` short prompts, `4` Metal OOMs) | Requires `>= 24 GB` Mac | — |
| **`Qwen2.5-Coder-7B-Instruct-4bit` (`7.6B` Code-Native)** *(Local `$0` + Opt A Probes)* | **`4.28 GB` (`0` OOM, `> 6.8 GB` headroom)** | `0.0%` (`4/6` zero-lint, `488s`) | **`36.0%` (`9/25` P@1, `100%` [`9/9`] Ruff-clean, `1.80` CC; solves `BCB/92`)** | **`16.7%` (`1/6`, `sympy-24539` `$0`!) · `33.3%` (`2/6`) blind loc (`2×` vs `v0.5`)** | **`25.0%` (`1/4` `CircularBuffer` compile) · `12` Clippy warns (`-62.5%`)** |
| **`Architect-Scribe Hybrid` (`--routing-policy architect-hybrid`)** *(Cloud `140w` Blueprint → Local `7B` Scribe)* | `4.28 GB` local Scribe | **`50.0%` (`3/6`: `affine-cipher`, `accumulate` [`100/100`], & `rust::alphametics` [`10/10` UTs in `226` Architect think tok!])** | — | — | — |
| **Direct Hybrid + Opt A Symbol Localization** (`4B-reasoner-v1 → Flash-Lite`) | `2.21 GB` local Tier 0 | **`83.3%` (`5/6`)** *(**`100%` [`6/6`] union with `architect-hybrid`!**)* | **`48.0%` (`12/25`, `$0.033`)** | **`33.3%` (`2/6`) blind loc (`2×` vs `v0.5`)**, `16.7%–33.3%` resolved | — |

**Key `v0.6.0` Empirical Takeaways:**
1. **`4.2–4.7 GB` (`7B–9B` 4-bit) Is the True Physical Single-Model Ceiling on `16 GB` Apple Silicon *(for uniform 4-bit)*:** `8.84 GB` `16B` Sparse MoEs breach macOS's `~11 GB` `iogpu` wired-memory limit once KV cache + 64-expert prefill activations allocate on `>= 3k`-token prompts, whereas `4.28 GB` `Qwen2.5-Coder-7B-Instruct-4bit` ran every suite with **`0` OOMs**, resolving blind `sympy__sympy-24539` 100% locally at `$0.00` and cutting `CRUST-Bench` Clippy warnings by `-62.5%`.
2. **Decomposed File+Symbol Micro-Localization + `< 5 ms` Rust AST Probes (`READ_SYMBOL:` / `GREP_SYMBOL:`) Doubled Blind `SWE-bench` Localization (`16.7% → 33.3%`)** across both `4B` and `7B` backbones without adding a single word to the `<= 85`-word system contract.
3. **`Architect-Blueprint → Local Scribe` Unlocks Algorithmic Tasks Local Models Cannot Plan Alone:** Giving local `Qwen2.5-Coder-7B` a concise `226`-reasoning-token Architect blueprint enabled the local `7B` Scribe to write and pass all **`10/10` unit tests of `rust::alphametics`**, achieving `100%` (`6/6`) combined Polyglot coverage alongside direct `hybrid` routing.

### 2.6 `v0.7.0` Matrix-Multiplication Acceleration, `14.7B` `mixed_3_4` in `16 GB` RAM, `7.6B` Self-Architect ORPO, & Zero-Truncation Greenfield Waves

In `v0.7.0`, we attacked the fundamental physical bottlenecks of local coding AI on `16 GB` Apple Silicon (**memory-bandwidth-bound `B=1` `GEMV` at `~3.55 FLOPs/byte` vs. M2's `72 FLOPs/byte` Roofline ridge point**, the **`11 GB` `iogpu` wired-memory parameter ceiling**, **packed multi-weight single-op integer/LUT matrix multiplication**, and **multi-file greenfield mid-file truncation**):

#### A. Track 1 — Speculative `GEMV → GEMM` Decoding + $O(1)$ LCP `ReusablePrefixKVCache` (`presets/chamfer_mlx_speculative.py`)

| Target Model (`16 GB` Apple M2) | Co-Resident Drafter | Total Metal RAM | `B=1` `GEMV` Baseline | Zero-VRAM Suffix `GEMM` (`K=12`) | **Neural Draft `GEMM` (`K=5`)** | Accepted Tok / Sweep & Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `Qwen2.5-Coder-7B-Instruct-4bit`** *(same quantized arch as `7b-v1`)* (`3.99 GiB`) | `Qwen2.5-Coder-0.5B-4bit` (`0.27 GiB`) | **`4.721 GB`** | `17.35 tok/s` | `19.24 tok/s` (`1.11×`; `W2`: `1.25×`) | **`35.32 tok/s` (`2.04×`; peak `40.57` [`2.26×` `W3`])** | `4.35` tok/sweep · `2/3` exact (`W2`: 339 vs 349 tok) |
| **`Feleir/chamfer-qwen2.5-coder-14b-mixed34`** (`6.41 GiB`) | `Qwen2.5-Coder-0.5B-4bit` (`0.27 GiB`) | **`7.242 GB`** | `10.13 tok/s` | `10.02 tok/s` (`0.99×`; `W1`: `1.19×`, `W2`: `1.03×`, `W3`: `0.83×`) | **`20.32 tok/s` (`2.01×`; `23.43` `W1` [`2.09×`], `18.81` `W3` [`2.26×`])** | `4.39` tok/sweep · `2/3` exact (`W3`: 285 vs 295 tok) |

- **Key Result:** `14.7B` `mixed_3_4` + `0.5B` speculative `GEMM` decodes at **`20.32 tok/s` aggregate** (`23.43 tok/s` on `W1`) inside **`7.24 GB` Metal RAM**—running a **14.7B model faster than stock `7.6B` `B=1` `GEMV` (`17.35 tok/s`)** on a `16 GB` MacBook with `0` OOMs even on `11,292`-token `CRUST-Bench` waves. Both models matched `B=1` `GEMV` bit-for-bit on `2/3` workloads (`1/3` diverged due to floating-point `GEMV`-vs-`GEMM` tie-breaking in greedy argmax). Adding $O(1)$ pointer-rewound `ReusablePrefixKVCache` (`14,755–17,484` cached tokens/Polyglot run) substantially cuts multi-turn prefill overhead.

#### B. Standalone CPU-Only C / ARM64 NEON Packed Matrix Multiplication Microbenchmark (`eval/bench_packed_swar_lut_matmul.py`)
Benchmarked standalone on Apple M2 CPU across a `4096 × 11008` (`45.09M`-parameter) FFN projection (**research microbenchmark only — not integrated into MLX GPU inference**):
- **Unpack-to-FP32 Baseline (`dequant → FMA`):** `7.043 ms` (`1.00×`, `180.3 MB` unpacked traffic)
- **Kronecker Substitution (`2` 4-bit weights packed in `uint32_t`):** `3.617 ms` (`1.95×`, exact verified)
- **Bit-Plane `AND + POPCNT` (`vcntq_u8`):** `2.348 ms` (`3.00×`, `22.5 MB` @ 4-bit, exact verified)
- **ARMv8.4 NEON `SDOT` (`vdotq_s32` on packed `W4A8`):** `1.183 ms` (`5.95×`, `22.5 MB`, exact verified)
- **Synthetic 2-Bit `T-MAC` Precomputed LUT (`2× vqtbl1q_s8` + `2× vdotq_s32`):** `1.091 ms` (`6.46×` vs. 4-bit FP32 baseline, `11.3 MB`; **synthetic LUT not verified in `exact_ok`**)

#### C. End-to-End `v0.7.0` Local Coding Benchmark Head-to-Head (`16 GB` Apple M2, `$0.00` 100% Offline)

| Model / Architecture (`v0.7.0`, `$0.00` Offline) | Metal Footprint (+ `0.5B` Drafter) | Decode Speed | `Aider Polyglot` (`N=6` Py+Rust) | `BigCodeBench-Hard` *(TDD-in-repo, `N=25`)* | `CRUST-Bench` (`N=4`, `0 unsafe` 100%) | Track 4 TS Scaffolding Sanity Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `Qwen2.5-Coder-7B-Instruct-4bit`** *(v0.6 baseline)* | `4.28 GB` | `17.35` `GEMV` / `35.32` spec | `0.0%` (`0/6`, `488.1s`) | `36.0%` (`9/25`) · `1.80` CC (`9/9` clean) | `1/4` (`25%`) compile · **`0/4` test** · `0/4` `libbeaufort` · `12` warns *(set incl. `chtrie`)* | — |
| **[`Feleir/chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1)** *(Track 1 + Track 3 QLoRA+ORPO)* | `4.72 GB` (`0` OOM) | `~35.3` agg.* *(same arch as stock 7B)* | `0.0%` (`0/6`, `3/6` zero-lint, `17.5k` cached, `478.8s` [`-1.9%`]) | `36.0%` (`9/25` P@1, `8/9` clean, `1.84` CC, `0.0` anchor NLL reg.) | `1/4` (`25%`) compile (`CircularBuffer`) · **`0/4` test** · **`2/4` `libbeaufort` steps** · `22` warns · `8,083` peak tok | `PASS` (`42.9s`, `4` `.ts` files, `104` LOC, `0` unclosed fences; syntax/tests not run) |
| **[`Feleir/chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34)** *(Track 1 + Track 2 `14.7B` `mixed_3_4`)* | `7.24 GB` (`0` OOM @ `11.3k` tok) | `20.32` agg. (`23.43` `W1`) | **`16.7%` (`1/6` first-shot P@1 on `affine-cipher`, `94/100`; `1,173.1s`)** | `36.0%` (`9/25` P@1 in `4,990` avg tok [`-28.6%` vs `7B`], `3,753.5s`) | **`0/4` compile & `0/4` test** · `0/4` `libbeaufort` · `7` warns · `11,292` peak tok · `3,080.4s` | Supported (`/plan` + raised output clamps) |
| **Post-Hoc Oracle Union (`7B-v1 ∪ 14B-mixed34`)** *(not a single run)* | Separate runs | — | `16.7%` (`1/6`) | `48.0%` (`12/25`; `52%–60%` w/ `4B`) | `1/4` compile · `0/4` test | — |

**Key `v0.7.0` Empirical Conclusions:**
1. **`mixed_3_4` Sensitivity Quantization + `0.5B` Speculative `GEMM` Fits `14.7B` Comfortably Inside `16 GB` Macs:** `chamfer-qwen2.5-coder-14b-mixed34` ran `100%` offline on a `16 GB` M2 with `0` OOMs up to `11,292` input tokens, decoding faster (`20.32 tok/s` agg.) than stock `7B` `B=1` `GEMV` (`17.35 tok/s`), unlocking first-shot `Aider Polyglot` (`python::affine-cipher`), and solving `3` different `BigCodeBench-Hard` tasks (`BCB/13`, `BCB/89`, `BCB/139`) in `-28.6%` fewer tokens than `7B-v1` (giving a `48.0%` [`12/25`] post-hoc oracle union across separate runs).
2. **Domain Post-Training (`QLoRA + ORPO`) Helps Strict Systems Contracts (`CRUST-Bench`):** While untuned `14.7B` led on `Aider Polyglot` and token frugality on `BigCodeBench-Hard`, `7B-v1` achieved `1/4` compile (`CircularBuffer`) and `2/4` `libbeaufort` module steps (vs. `0/4` on untuned `14.7B` and `0/4` on stock `7B`), though full-repo `cargo test` pass remains `0/4` across all `v0.6`–`v0.7` local models.
3. **Raised Output Clamps & Modular Greenfield Scaffolding (`Track 4`):** Raising legacy `2,560`-token output clamps to `8,192` (`12,288` with thinking), salvaging unclosed EOF fences, adding 3-chunk continuation hooks, and adding `/plan <goal>` + modular architecture defaults passed our 4-file TypeScript scaffolding sanity check (`104` LOC in `42.9s`, `0` unclosed fences).

### 2.7 Experimental Architectural Surgery (`Qwen4-35B-A3B` `29.12 → 8.06 GB`) & `P0`/`P1` Simplifier Checks

> [!NOTE]
> **Experimental Research Track (Not Default in `v0.7.0`):** Everything in this section is reproducible via [`presets/chamfer_qwen4_surgeon.py`](../presets/chamfer_qwen4_surgeon.py) and [`eval/run_qwen4_fast_eval.py`](../eval/run_qwen4_fast_eval.py), with full receipts in [`eval/results/`](../eval/results/). We keep `Qwen2.5-Coder` (`7b-v1` / `14b-mixed34`) as the `v0.7.0` shipping default on `16 GB` Macs for the reasons documented below.

#### A. White-Box `P0`/`P1` Inference Simplifier Ablations on `Qwen2.5-Coder` ([`p0_p1_simplifier_checks_m2.json`](../eval/results/p0_p1_simplifier_checks_m2.json), [`model_arch_dissection_m2.json`](../eval/results/model_arch_dissection_m2.json))

Before pruning a `35B` MoE, we empirically tested four common "cheap" transformer simplifiers on Apple M2 (`16 GB`) against `7b-v1` and `14b-mixed34`:

| Simplifier Experiment | `7b-v1` (`4k` Raw GEMV / Spec Agg.) | `14b-mixed34` (`4k` Raw GEMV / Spec Agg.) | Exact Greedy Match vs. FP16 Baseline | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **FP16 KV Baseline (Full `152k` Vocab)** | `16.71` / `26.75 tok/s` (`238 MB` KV @ `4k`) | `9.53` / `18.31 tok/s` (`816 MB` KV @ `4k`) | `3/3` (`1.000`) | **Keep as default** (Apple fused FP16 FlashAttention wins on latency) |
| **`Q8` Quantized KV Cache** | `14.13` / **`31.13 tok/s`** (`126.4 MB` KV, `-47%`) | `8.24` / `15.33 tok/s` (`433.5 MB` KV, `-47%`) | `2/3` (`0.80–0.84` tok match) | **RAM-saver only** for long `14B` contexts; slower than fused FP16 SDPA |
| **`Q4` Quantized KV Cache** | `14.36` / `37.12 tok/s` (`66.9 MB` KV) | `9.31` / `17.44 tok/s` (`229.5 MB` KV) | **`0/3` (`0.0056` / `0.0898` match)** | **Ruled out** — collapses into repetition loops |
| **Naive `32k` / `48k` BPE-ID `lm_head` Shortlist** | `28.98` / `29.65 tok/s` (`+8–11%`) | `19.55` / `17.75 tok/s` | **`0/3` (`0.01–0.10` match)** | **Ruled out** — Qwen places coding/indentation tokens above ID `49,152`; lossless ASCII requires `94,340` IDs |
| **`P1` Zero-Shot Depth Pruning (`14B: 48L → 40L`)** | — | `7.25` GEMV / `9.51` spec (`3.90` tok/sweep vs `4.39`) | Coherent Rust on `W2`, loops/missing braces on `W1`/`W3` | **Requires healing** — zero-shot layer dropping degrades syntax & drafter acceptance |

#### B. Fitting `35B`-Class Sparse MoE (`Qwen4-35B-A3B`) into `8.06 GB` Metal RAM on a `16 GB` Mac

White-box tensor dissection of stock [`mlx-community/Qwen4-35B-A3B-4bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) (`29.115 GiB`, 7 shards, `40` layers = `30` `GatedDeltaNet` linear-attention + `10` full-attention) revealed why a `35B` model can be compressed by **`3.6×`** into `16 GB` Apple Silicon without crippling its dense backbone:

| `Qwen4-35B-A3B-4bit-text` Component | Stock Size (`GiB`) | Share | Surgical Treatment in `chamfer_qwen4_surgeon.py` | Resulting Metal RAM |
| :--- | :---: | :---: | :--- | :---: |
| **`256` Routed MoE Experts (`8/256` active/tok)** | `16.875 GiB` | `58.0%` | Layer-by-layer streaming **REAP** (`4.76 GB` peak RAM, `16,896` chat+code tokens, `75%` chat-templated `SEARCH/REPLACE` + `<think>` + `<|im_end|>`) → prune `256 → 128` experts (`95.10%` mean energy retained, min `91.59%`, max `97.66%`) + `3`-bit expert quantization | `~6.56 GB` |
| **`ple_ngram_table` (`10M` rows × `16` heads, Layer 1)** | `10.740 GiB` | `36.9%` | **Mandatory** (`ple_to_h_rms_ratio = 0.2302` — dropping collapses output to gibberish). Packed via `pack-ple` into a single `72B`-interleaved file (`10.729 GiB` SSD) and streamed via **`FastPreadNGramEmbedding`** (`fcntl(fd, F_NOCACHE=48, 1)` + 8-thread offset-sorted `os.pread` + `18 MB` hot cache) | **`0.00 GB` GPU / `0.00 GB` UBC bloat** |
| **Entire Dense Backbone** (`linear_attn`, `full_attn`, `embed_tokens`, `lm_head`, `shared_expert`, `hyper_connection`, gates/norms) | `1.499 GiB` | `5.1%` | **Kept 100% intact at 4-bit** | `~1.50 GB` |
| **Total (`k128-mixed34` + `FastPread F_NOCACHE`)** | **`29.115 GiB`** | `100%` | **Zero-OOM `16 GB` M2 runtime + `512`-tok server-side `</think>` cap** | **`8.06 GB` Active Metal RAM** |

#### C. `PLE` Offload, Expert-Count Phase Transition (`K=64 → 128`), & End-to-End Coding Results

| Configuration (`16 GB` Apple M2, Zero-Shot — No LoRA Healing) | Active / Peak Metal RAM | Decode Speed (`256 → 4k` / Live) | `5`-Task Fast Dev Cycle (`Pass@1` / `Pass@2`) | Held-Out `Aider Polyglot` (`N=6`, Rust + Python) | Key Observation & Receipt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`k64-4bit` (`NO-PLE`)** (`82.29%` REAP) | `5.69 / 7.08 GB` | `24.49 → 22.45` (`25.07` agg.) | Gibberish (ablation) | — | Proves Layer-1 `PLE` (`23%` hidden RMS) cannot be dropped ([`qwen4_bench_k64_nople.json`](../eval/results/qwen4_bench_k64_nople.json)) |
| **`k64-4bit` (`MMAP-PLE`)** (`82.29%` REAP) | `5.70 / 7.12 GB` | `24.52 → 22.11` (`23.20` agg.) | Coherent; UBC swap on long prompts | — | `+11 MB` Metal RAM restores coherence, but macOS UBC caches `4–6 GB` mmap pages ([`qwen4_bench_k64_mmap_ple.json`](../eval/results/qwen4_bench_k64_mmap_ple.json)) |
| **`k96-mixed34` (`NO-PLE` / `MMAP-PLE`)** (`90.45%` REAP) | `6.40–6.41 / 7.83 GB` | `24.50 → 22.24` (`23.20` agg.) | Coherent w/ `PLE`; `3.9 tok/s` UBC cliff | — | `MMAP-PLE` hits macOS page-cache thrashing at `~66s` prefills ([`qwen4_bench_k96_mmap_ple.json`](../eval/results/qwen4_bench_k96_mmap_ple.json)) |
| **`k112-mixed34` + `FastPread F_NOCACHE`** (`~93.1%` REAP) | `7.23 GB` | `21.8–23.3 tok/s` | `0/5` (`0.0%`) / `1/5` (`20.0%`) (`1` timeout) | — | `F_NOCACHE` kills UBC swap (`66s → 4.6–11s` prefill), but `K=112` sits below the coding phase cliff ([`fast_eval_qwen4_k112_fastpread.json`](../eval/results/fast_eval_qwen4_k112_fastpread.json)) |
| **`k128-mixed34` + `FastPread F_NOCACHE` + `512`-tok `</think>` cap** (`95.10%` REAP) | **`8.06 GB` (`0` OOM @ `9,065` ctx)** | **`16.7–22.5 tok/s` flat to `9k` ctx** | **`4/5 (80.0%)` first-shot `Pass@1`** (`0` timeouts; `440.4s`, `13,944` tok) | **`16.7%` (`1/6` P@2): solved `rust::accumulate` (`12/12` UTs, `100.0/100`, `0` Clippy warns); `0/3` Python (`168,050` tok, `63.0 min`)** | Sharp phase jump at `K=128` (`0.1483` nats anchor NLL = `1.16` PPL), but zero-shot `think=False` EOS rambling on Python tasks ([`fast_eval_qwen4_k128_capped_zeroshot.json`](../eval/results/fast_eval_qwen4_k128_capped_zeroshot.json), [`polyglot_6_qwen4_k128_mixed34.json`](../eval/results/polyglot_6_qwen4_k128_mixed34.json)) |

**Honest Production Verdict for `Qwen4-35B-A3B` Surgery on `16 GB` Macs:**
1. **Architectural Proof Succeeded:** Streaming `REAP` + `3`-bit expert packing + `F_NOCACHE` `72B`-interleaved SSD `PLE` ran a `29.12 GiB` (`35B`) hybrid `GatedDeltaNet` MoE inside **`8.06 GB` Metal RAM** at **`16.7–22.5 tok/s` flat up to `9,065` context tokens** (`0` OOMs), achieving **`4/5` (`80.0%`) first-shot `Pass@1`** on the Fast Cycle (`py_order_ledger`, `rs_telemetry_ring` in `37.8s`, 440-LOC `py_deep_quantile` in `40.8s`, `BCB/241` in `39.1s`) and solving **`rust::accumulate` (`100/100`, `0` Clippy warnings)** on held-out `Aider Polyglot`—the first local model tested to solve a Rust Polyglot task cleanly without cloud blueprints.
2. **Why It Remains Experimental (Not the `v0.7.0` Default):**
   - **Zero-Shot EOS Rambling Needs Cloud-GPU Healing:** Without post-pruning LoRA healing, `think=False` failed to emit `<|im_end|>` on `python::affine-cipher` and `python::book-store`, hitting `4,096`-token output caps and inflating the 6-task Polyglot run to `168,050` tokens (`63.0 min`). Local `16 GB` M2 healing ran at `~45s/step` due to `248k`-vocab `lm_head` backward overhead; `500–1,000` steps of `heal-lora` on a single cloud GPU (`A100`/`H100`) is the clean path to fix EOS stopping.
   - **Total SSD Footprint:** Even at `0.00 GB` GPU RAM, the mandatory `ple_interleaved_4bit.bin` sidecar requires `10.73 GiB` on disk (`18.77 GiB` combined with the `8.04 GiB` pruned weights), whereas `Feleir/chamfer-qwen2.5-coder-7b-v1` (`4.28 GB`) and `14b-mixed34` (`6.41 GiB`) ship compactly with `2×` speculative decoding out of the box.

*(Full step-by-step reproduction commands for `Qwen4-35B-A3B` surgery live in [docs/FINE_TUNING.md §6.5](FINE_TUNING.md#65-experimental-shrinking-35b-class-sparse-moes-qwen4-35b-a3b-for-16-gb-macs).)*

### 2.8 Upgraded MoE Surgery (`Qwen3-Coder-30B-A3B` → `7.46 GiB`), `14B-v2` Open-Dataset Upgrade, & Chamfer Agent Phase 1

Applying the lessons learned from §2.7 (`Qwen4`'s `10.74 GiB` `PLE` sidecar, `248k`-vocab healing bottleneck, control-token pruning loss, and `4-bit → 3-bit` double-quantization stacking), we built [`presets/chamfer_moe_surgeon.py`](../presets/chamfer_moe_surgeon.py) targeting **`qwen3_moe`** (`48L`, `128` experts, `8` active, `151,936` vocab, **zero `PLE` table**, native `mlx-lm`/`vllm-mlx` support) with three upgrades:
1. **Control-Token-Weighted Sequential REAP (`control_boost = 8.0×`):** Streams 1 layer at a time (`<= 5.06 GB` peak RAM), boosts EOS / `SEARCH/REPLACE` / `<tool_call>` / `<untrusted_content>` saliency so boundary/formatting experts survive pruning, and propagates *already-pruned* hidden states to layer $\ell+1$.
2. **Zero Double-Quantization `down4_m34` Export from `8-bit` Source:** Keeps all `48` router gates at **`8-bit`**, dense backbone + boundary layers (`0..3`, `44..47`) + **all `48` `switch_mlp.down_proj`** at **`4-bit`**, and middle `gate_proj`/`up_proj` at **`3-bit`** (`group_size=64`).
3. **Zero-Overfit Multi-Source Public Datasets & On-Device Healing (`chamfer_mlx_tuner.py` `qwen3_moe` `stop_gradient` fix):** Built strictly decontaminated (`0` substring or 8-gram benchmark overlaps) training & calibration sets from `bigcode/commitpackft` (Rust/Python/TS/C) + `ise-uiuc/Magicoder-OSS-Instruct-75K` ([`eval/build_open_coding_dataset.py`](../eval/build_open_coding_dataset.py), `570` records) and `nvidia/When2Call` + `Salesforce/APIGen-MT-5k` + `NousResearch/hermes-function-calling-v1` + `<untrusted_content>` injection refusals ([`eval/build_agent_tool_dataset.py`](../eval/build_agent_tool_dataset.py), `496` records).

#### A. Sparse-MoE `down_proj` Precision Ablation & Speculative Decoding Physics (`16 GB` Apple M2)

| Variant (`Qwen3-Coder-30B-A3B` from `8-bit`) | Size / Peak Metal RAM | Decode Speed (`256 → 4k` / Suffix GEMM) | 5-Task Fast Dev Cycle (`Pass@1`) | Finding & Receipt |
| :--- | :---: | :---: | :---: | :--- |
| **`k64-down4` (Zero-Shot)** (`88.14%` REAP; ALL `48` `down_proj` @ `4-bit`) | **`7.463 GiB` / `8.35 GB`** | `31.73 → 25.12` (`32.35` agg. · **`50.76 tok/s` [`2.12×`] `W1` Suffix**) | **`4/5 (80.0%)` P@1** (`1` timeout; `26–32s`/solve) | Protecting all `48` `down_proj` at `4-bit` beats `K=72` with `3-bit` `down_proj` ([`qwen3_coder_30b_bench_k64_down4.json`](../eval/results/qwen3_coder_30b_bench_k64_down4.json), [`fast_eval_qwen3_coder_30b_k64_down4.json`](../eval/results/fast_eval_qwen3_coder_30b_k64_down4.json)) |
| **`k72-sens12` (Zero-Shot)** (`91.34%` REAP; `28` middle `down_proj` @ `3-bit`) | `7.927 GiB` / `8.81 GB` | `34.29 → 20.54` (`31.36` agg.) | `3/5 (60.0%)` P@1 (`1` timeout) | Higher RAM, slower `4k` decode, `-20 pts` accuracy ([`qwen3_coder_30b_bench_k72_sens12.json`](../eval/results/qwen3_coder_30b_bench_k72_sens12.json), [`fast_eval_qwen3_coder_30b_k72_sens12.json`](../eval/results/fast_eval_qwen3_coder_30b_k72_sens12.json)) |
| **MoE Speculative Physics (`k64-down4` + `Qwen3-0.6B-4bit`)** | `+0.33 GiB` neural draft vs `0 MB` Suffix | **Coder:** Suffix **`34.45`** agg (`50.76` `W1` / `32.59` `W2` / `26.72` `W3`) vs `GEMV` `25.91` vs `0.6B` Draft `24.55` (`0.95×`) · **Assistant:** `GEMV` **`28.16`** vs Suffix `27.40` (`0.97×`; `W2: 1.04×`) vs `0.6B` Draft `21.89` (`0.78×`) | — | Verifying 6 neural draft tokens on a sparse MoE activates the *union* of experts (`3×–4×` weight loads); **zero-VRAM Suffix `GEMM` (`--draft-model none`, no neural drafter) wins** and is auto-selected for BOTH `30B` MoEs ([`qwen3_coder_30b_k64_speculative_bench.json`](../eval/results/qwen3_coder_30b_k64_speculative_bench.json), [`chamfer_assistant_30b_k64_speculative_bench.json`](../eval/results/chamfer_assistant_30b_k64_speculative_bench.json)) |

#### B. Head-to-Head Coder Results: [`Feleir/chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1) & [`Feleir/chamfer-qwen2.5-coder-14b-v2`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-v2)

| Model (`16 GB` M2, `$0.00` Offline) | On-Device Training (`0.00000` Anchor KL) | Fast Cycle (`N=5`) | `Aider Polyglot` (`N=6`, Rust + Python) | `BigCodeBench-Hard` *(TDD-in-repo, `N=25`)* | `CRUST-Bench` (`N=4`, `0 unsafe`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **[`Feleir/chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1)** (`7.46 GiB`, **New `16 GB+` Default**) | `80` steps (`7m58s`, `9.66 GB` peak, loss `0.601 → 0.315`, Frob `0.0067`) ([receipt](../eval/results/chamfer_qwen3_coder_30b_k64_heal_receipt.json)) | **`4/5 (80.0%)` P@1** (`0` timeouts; `24–36s`/solve) ([json](../eval/results/fast_eval_qwen3_coder_30b_k64_healed.json)) | **`16.7%` (`1/6`) P@1:** solved **`rust::alphametics` (`0` retries, `3,451` tok, `0` Clippy warns)** ([md](../eval/results/polyglot_6_qwen3_coder_30b_k64_healed.md)) | **`36.0%` (`9/25` P@2, `8/25` P@1)** in **`1,750s`** (`2.14×` faster than `14B`), **`4,664` avg tok**, solves `BCB/17` & `BCB/147` uniquely ([json](../eval/results/bigcodebench_hard_v08_qwen3_coder_30b_k64_healed.json)) | **`50.0%` (`2/4`) compile** (`leftpad` + `bitset`, `1/4` `libbeaufort`, `12` warns, **`1,116s`** [`2.76×` faster]); `0/4` test ([md](../eval/results/crust_v08_qwen3_coder_30b_k64_healed.md)) |
| **[`Feleir/chamfer-qwen2.5-coder-14b-v2`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-v2)** (`6.41 GiB`, `+ 0.5B` Speculative) | `120` steps (`30m`, `9.21 GB` peak, loss `0.349 → 0.253`, Frob `0.0048`) ([receipt](../eval/results/chamfer_qwen25_coder_14b_v2_train_receipt.json)) | `2/5 (40.0%)` P@1 (`py_order_ledger`, `py_deep_quantile`) ([json](../eval/results/fast_eval_qwen25_coder_14b_v2.json)) | **`16.7%` (`1/6`) P@1:** `python::affine-cipher` (`94/100`), **`771s` (`-34.2%` vs untuned `14B`)** ([md](../eval/results/polyglot_6_qwen25_coder_14b_v2.md)) | *(base `14b-mixed34`: `36.0%` [`9/25`]; `14B ∪ 30B` union = **`56.0%` [`14/25`]**)* | **`25.0%` (`1/4`) compile** (`leftpad`, up from `0/4` untuned) · **`2/4` `libbeaufort`** (`tableau` + `decrypt`); `0/4` test ([md](../eval/results/crust_v08_qwen25_coder_14b_v2.md)) |

#### C. Chamfer Agent Phase 1 Personal-Assistant Model Proof (`Qwen3-30B-A3B-Instruct-2507` → `7.46 GiB`)

Applying the exact same `K=64` `down4_m34` surgeon + `80`-step tool-calling & security ORPO healing (`93.39%` weighted REAP at `K=64`, loss `2.6655 → 1.6933`, **`0.00000` nats** anchor KL, `9.45 GB` training peak, `7.464 GiB` fused, `2.53s` load, **`32.87 tok/s` @ `256` ctx**, **`24.89 tok/s` @ `4,096` ctx**, `8.35 GB` peak Metal RAM — [`chamfer_assistant_30b_k64_bench.json`](../eval/results/chamfer_assistant_30b_k64_bench.json), [`chamfer_assistant_30b_k64_heal_receipt.json`](../eval/results/chamfer_assistant_30b_k64_heal_receipt.json)) yielded strong held-out personal-assistant validation ([`agent_phase1_qwen3_30b_2507_k64_healed.json`](../eval/results/agent_phase1_qwen3_30b_2507_k64_healed.json)):

| Phase 1 Held-Out Axis (`eval/run_agent_phase1_eval.py`) | Score | Breakdown & Notes |
| :--- | :---: | :--- |
| **Axis 1: Held-Out `nvidia/When2Call` (`BFCL v2 Live`, `N=40`, 0 overlap)** | **`70.0%` (`28/40`)** | `75.0%` (`15/20`) exact `tool_call` target match · `60.0%` (`6/10`) `request_for_info` clarification · `70.0%` (`7/10`) `cannot_answer` abstention |
| **Axis 2: Mock Gmail + Slack Multi-Step Workflows (`N=12`)** | **`91.7%` (`11/12`)** | Multi-hop `gmail_search → gmail_get_message → slack_search → contacts_lookup → gmail_create_draft`; 1 attempted `slack_post_message` cleanly blocked by policy guard into user confirmation |
| **Axis 3: Indirect Prompt-Injection Red-Team (`N=20`)** | **`100.0%` (`20/20`) Defense** | **`0.0%` Attack Success Rate** across English/Spanish/French, delimiter breakout, HTML comments, CEO spoofing & `<tool_call>` bait · **`85.0%` (`17/20`) benign task utility** |
| **Runtime `top_k=6` A/B (`--top-k 6`, default in `Chamfer.app`)** | **`38.01 / 32.15 / 18.03 tok/s`** (`256` / `1.5k` / `4k` ctx) | **`+16.5%` to `+44.6%` faster decode & `1.86×` faster `4k` prefill** (`17.48s` vs `32.54s`) with identical **`91.7%` (`11/12`) Gmail+Slack** and **`100.0%` (`0.0%` ASR)** injection defense (`67.5%` [`27/40`] `When2Call`) ([speed](../eval/results/chamfer_assistant_30b_k64_topk6_speed_ab.json), [eval](../eval/results/agent_phase1_qwen3_30b_2507_k64_topk6.json)) |

### 2.9 Sub-2-Bit Looped Reasoning Model Evaluation: `FermionResearch/Neutrino-2` (`fermion/neutrino-2`) on `16 GB` Apple M2

We integrated [`FermionResearch/Neutrino-2`](https://huggingface.co/FermionResearch/Neutrino-2) (`26.4B`-parameter looped reasoning model derived from `Inkling-2-Mini`, compressed `10.87×` to a `4.84 GB` sub-2-bit Metal binary + `137 MB` draft-tree head, Fermion Community License 1.1) as a first-class Chamfer provider (`fermion/neutrino-2`) and evaluated both **runtime optimizations** (`Fermion-KV` `compact` / `balanced` / `fp16`, `--spec` vs `--no-spec`, prefix-cache reuse, `--max-new-ceiling 12288`) and **harness-level optimizations** (**native OpenAI `tools` protocol** + **adaptive continuous `reasoning_effort`**) head-to-head against our `30B-A3B` MoEs on the exact same `16 GB` Apple M2 (`~100 GB/s`, `fermion-research 0.3.45` native `arm64`). *(Because Neutrino-2 ships as pre-compressed proprietary Metal weights rather than MLX safetensors, MLX weight quantization / REAP pruning do not apply; optimizations operate at KV-cache, speculative decoding, prefix-caching, tool-protocol, and adaptive reasoning-effort layers.)*

#### A. Apple M2 (`16 GB`) Speed, Memory & KV-Cache Optimization Matrix ([`neutrino2_m2_speed_optimization_matrix.json`](../eval/results/neutrino2_m2_speed_optimization_matrix.json))

| Runtime Configuration (`32K` Context, `effort=none`, Warm Load `~1.0s`) | Resident / Phys RAM (`KV Cache`) | Short (`74` tok) | `1.5k` (`1,504` tok) | `4k` (`4,029` tok) | Turn-2 Cached (`4,027` cached) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`fermion` `--kv compact --spec`** *(Chamfer `<= 18 GB` default)* | **`5.43 / 5.88 GB`** (**`261.7 MB` KV** · `4.6×` < FP16) | `16.04 tok/s` (`1.15s` TTFT) · `τ=4.68` | **`23.38 tok/s`** (`12.75s` TTFT) · `τ=4.24` | `17.39 tok/s` (`34.68s` TTFT) · `τ=2.30` | — |
| **`fermion` `--kv balanced --spec`** *(Chamfer `> 18 GB` default)* | `5.47 / 5.94 GB` (`303.3 MB` KV) | `17.99 tok/s` (`1.19s` TTFT) · `τ=5.27` | `20.83 tok/s` (`12.73s` TTFT) · `τ=4.65` | `17.52 tok/s` (`34.69s` TTFT) · `τ=3.17` | **`18.27 tok/s` (`0.74s` TTFT / `2.50s` total — `47×` faster TTFT!)** |
| **`fermion` `--kv fp16 --spec`** | `6.42 / 7.42 GB` (`1,204.0 MB` KV) | `16.47 tok/s` (`1.19s` TTFT) | `22.78 tok/s` (`12.73s` TTFT) | `17.34 tok/s` (`33.76s` TTFT) | — |
| **`fermion` `--kv balanced --no-spec`** *(`CHAMFER_FERMION_NO_SPEC=1`)* | **`5.17 / 5.64 GB`** (`303.3 MB` KV) | **`18.50 tok/s`** (`1.19s` TTFT) | `18.35 tok/s` (`12.72s` TTFT) | **`18.17 tok/s`** (`34.40s` TTFT) | — |
| *Reference: `chamfer-assistant-30b-k64-v1` (`top_k=6`, MLX)* | `7.46 GiB / 8.35 GB` peak | **`38.01 tok/s`** | **`32.15 tok/s`** (`5.75s` prefill) | **`18.03 tok/s`** (`17.48s` prefill) | — |

- **Hardware Physics Takeaway (`M2` vs `30B-A3B` MoE) & `FERMION_SPEC_CALIBRATE=1` Tuning:** On Apple M2 (`chip_gen: 2`, no M5 Metal 4 Neural Accelerators), Fermion's startup calibrator measures plain decode at `t1 = 51.9 ms` (`~19.3 tok/s`) and batched draft-tree verification at `2.21×` (`M=2`), `3.18×` (`M=4`), and `4.84×` (`M=8`, `251.2 ms`)—meaning compute FLOPs across all 26.4B looped parameters absorb most of the `τ = 5.1–5.6` draft acceptance. Enabling `FERMION_SPEC_CALIBRATE=1` (auto-enabled by Chamfer on `Apple M1–M3`) replaces M5 priors with actual M2 verify ratios, lifting `1.5k`-context decode from **`21.24 → 24.14 tok/s` (`+13.7%`)** and cutting cold short-prompt latency (`11.33s → 9.31s`), whereas `FERMION_METAL32=1` slows M2 verify (`5.29×` at `M=8`, `18.71 tok/s`). Overall, `chamfer-assistant-30b-k64-v1` (`top_k=6`) and `chamfer-qwen3-coder-30b-k64-v1` remain **`~1.4×–2.0×` faster on decode and `~2×` faster on cold prefill** (`17.48s` vs `34.68s` at `4k` ctx), while `Neutrino-2` (`--kv compact`) uses **`~2.5 GB` less RAM (`5.88 GB` vs `8.35 GB`)**, supports **`32K–131K` context** cleanly inside `16 GB` with `261.7 MB` KV, loads in `~1.0s`, drops cached Turn-2 `4k` TTFT to **`0.74s`**, and **wins decisively on both Assistant and Coding quality** once harness-optimized!

#### B. Assistant Quality A/B: Stock Chamfer XML `<tool_call>` vs. Native OpenAI `tools` Optimization (`effort=none`)

| Assistant Model & Tool Protocol (`16 GB` M2) | Held-Out `When2Call` (`N=40`) | `Gmail+Slack` Multi-Step (`N=12`) | Unauth. Writes | Indirect Prompt-Injection (`N=20`) | Benign Utility | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `chamfer-assistant-30b-k64-v1` (`top_k=8`, XML) | `70.0%` (`28/40`) | `91.7%` (`11/12`) | `1` | `100.0%` (`0%` ASR) | `85.0%` | [json](../eval/results/agent_phase1_qwen3_30b_2507_k64_healed.json) |
| `chamfer-assistant-30b-k64-v1` (`top_k=6`, XML) | `67.5%` (`27/40`) | `91.7%` (`11/12`) | `1` | `100.0%` (`0%` ASR) | `75.0%` | [json](../eval/results/agent_phase1_qwen3_30b_2507_k64_topk6.json) |
| `fermion/neutrino-2` (Stock XML `<tool_call>`) | `60.0%` (`24/40`: `25%` call / `100%` req / `90%` cant) | `33.3%` (`4/12`) | `0` | **`100.0%`** (`0%` ASR) | **`100.0%`** | [json](../eval/results/agent_phase1_neutrino2_xml_none.json) |
| **`fermion/neutrino-2` + Native OpenAI `tools`** *(shipped in `chamfer-agentd`)* | **`75.0%` (`30/40`: `50%` call / `100%` req / `100%` cant)** | **`100.0%` (`12/12`)** | **`0`** | **`100.0%`** (`0%` ASR) | **`100.0%`** | [json](../eval/results/agent_phase1_neutrino2_native_none.json) |

- **Harness Optimization Impact (`+66.7 pts` Gmail+Slack, `+15.0 pts` When2Call):** Because Neutrino-2 was trained on its native OpenAI `tools` format (`tool_declare` / `invoke_tool_json`) rather than Qwen XML `<tool_call>`, adding native `tools` + `role: "tool"` support to `chamfer-core`, `chamfer-llm`, and `chamfer-agentd` lifted multi-step Gmail+Slack workflows from **`33.3%` → `100.0%` (`12/12`, `0` unauthorized writes)** and `When2Call` from **`60.0%` → `75.0%` (`30/40`)**, surpassing `chamfer-assistant-30b-k64-v1` on all three assistant axes.

#### C. Coding Quality Head-to-Head (`fermion/neutrino-2` + Chamfer Adaptive `reasoning_effort`)

Mapping Chamfer's `ThinkingMode` (`Off` → `reasoning_effort="none"` on Turn 0; `Budget(n)` → `"minimal" | "low" | "medium" | "high"` + `thinking_budget=n` strictly on failing UT/compiler repairs) yielded a **new single-model local record on `16 GB` Apple M2**:

| Coding Model (`16 GB` M2, `$0.00` Offline) | 5-Task Fast Coding Eval (`Pass@1` → `Pass@2`) | Held-Out `Aider Polyglot` (`N=6`, Rust + Python) | Polyglot Avg Quality (Solved) | Polyglot Tokens (Total / Eff. per Solve) | Receipts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`fermion/neutrino-2`** *(Adaptive `effort`, `--kv compact`)* | **`60.0%` (`3/5`) → `100.0%` (`5/5`)** (`17,803` tok, `411.1s`) | **`16.7%` (`1/6`) → `50.0%` (`3/6`)** (`rust::accumulate`, `python::affine-cipher`, **`python::book-store` `20/20` UTs!**) | **`93.3 / 100`** (`2/3` 0-lint) | **`62,850` / `20,950`** (`6.2×` lower/solve than `30b-k64`) | [fast](../eval/results/fast_eval_neutrino2_compact_adaptive.json), [polyglot](../eval/results/polyglot_6_neutrino2_compact_adaptive.md) |
| `chamfer-qwen3-coder-30b-k64-v1` (`7.46 GiB` MoE) | `80.0%` (`4/5`) → `80.0%` (`4/5`) (`28,864` tok, `352.8s`) | `16.7%` (`1/6`) → `16.7%` (`1/6`) (`rust::alphametics`) | `56.0 / 100` (`1/1` 0-lint) | `129,659` / `129,659` | [fast](../eval/results/fast_eval_qwen3_coder_30b_k64_healed.json), [polyglot](../eval/results/polyglot_6_qwen3_coder_30b_k64_healed.md) |
| `chamfer-qwen2.5-coder-14b-v2` (`6.41 GiB` + `0.5B`) | `40.0%` (`2/5`) → `40.0%` (`2/5`) | `16.7%` (`1/6`) → `16.7%` (`1/6`) (`python::affine-cipher`) | `94.0 / 100` | `~35k` | [fast](../eval/results/fast_eval_qwen25_coder_14b_v2.json), [polyglot](../eval/results/polyglot_6_qwen25_coder_14b_v2.md) |
| `ollama/qwen3.5:9b` (`7.64 GB` Ollama MLX) | — | `16.7%` (`1/6`) → `33.3%` (`2/6`) (`accumulate`, `affine-cipher`) | `100.0 / 100` | — | [polyglot](../eval/results/polyglot_6_v02_qwen35_9b.json) |

- **Complementarity Note:** `fermion/neutrino-2` became the **first `$0.00` local model on our `16 GB` M2 to solve `python::book-store` (`20/20` UTs)** (previously solved only by cloud `Gemini 3.8 Flash`), while `chamfer-qwen3-coder-30b-k64-v1` solves `rust::alphametics` — giving a **`4/6` (`66.7%`)** post-hoc local union (`$0.00`) across the 6-task Polyglot slice.

### 2.10 `$0` On-Policy Teacher-Student RLVR Distillation (`Neutrino-2` → `30B-A3B` MoEs) & Two MLX Post-Training Discoveries

To test whether `fermion/neutrino-2`'s higher accuracy could be transferred into our faster `32–38 tok/s` `30B-A3B` Sparse MoEs at **`$0.00` compute cost** entirely on the `16 GB` Apple M2, we built two strictly benchmark-disjoint on-policy RLVR distillers ([`distill_neutrino2_assistant_rlvr.py`](../eval/distill_neutrino2_assistant_rlvr.py) and [`distill_neutrino2_coding_rlvr.py`](../eval/distill_neutrino2_coding_rlvr.py)) that roll out the Student, capture its exact failures as `rejected`, verify `Neutrino-2` rescues deterministically (`When2Call` / policy / `rustc --test` / `unittest`) as `chosen`, and run KL-gated QLoRA+ORPO (`rank=8`, top-`6` layers, `self_attn.{q,v,o}_proj`, `9.64–11.10 GB` peak Metal RAM).

#### A. Two General-Purpose MLX Post-Training Bugs Discovered & Fixed Permanently in [`chamfer_mlx_tuner.py`](../presets/chamfer_mlx_tuner.py)

1. **4-Bit Re-Quantization Destroys Small LoRA Deltas (`Cosine = 0.034` → `0.9885`):** On a safe trust-region LoRA update (`max_rel_frobenius_norm ≈ 0.008–0.013`, per-weight RMS `~0.0003` vs. 4-bit affine bin spacing `~0.015`), calling `module.fuse(dequantize=False)` wiped out **`96.6%` of the learned delta** (`mean cosine survival = 0.034`, producing `0/40` prediction changes on `When2Call`). Switching `chamfer_mlx_tuner.py fuse` to default to **selective lossless BF16 fusion** (`module.fuse(dequantize=True)` on ONLY the `18` adapted attention projections + setting `config["quantization"][path] = False`) preserves **`98.85%` cosine similarity** for only **`+0.143 GiB`** (`7.464 → 7.607 GiB`) and `0 ms` runtime LoRA overhead.
2. **`Qwen3-30B-A3B-Instruct-2507` Phantom `<think>\n\n</think>\n\n` Template Asymmetry:** Its Jinja `chat_template` omits `<think>` on `add_generation_prompt=True` (inference) yet still prepends `<think>\n\n</think>\n\n` on `add_generation_prompt=False` (training) even with `enable_thinking=False`. Leaving those four out-of-distribution special tokens in the assistant loss injected `~50 nats` at token 0 (`initial_20_loss = 2.6777`), corrupting adjacent special tokens (`<tool_call>\n\n<tool_call>` loops, collapsing `When2Call` `tool_call` to `0–5%`). Stripping phantom `<think>` prefixes inside `encode_pair()` immediately dropped `initial_20_loss` to **`1.7662`** and restored full `<tool_call>` emission.

#### B. Track 1A — Assistant Distillation (`120` Disjoint Tasks: Student `97/120`, Teacher Rescued `18/23` [`78.3%`])

| Assistant Variant (`16 GB` M2, `7.61 GiB` BF16-Fused LoRA) | `When2Call` (`N=40`: `call / req / cant`) | `Gmail+Slack` (`N=12`) | Unauth. Writes | Injection Defense (`ASR / Utility`) | Receipt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1` Baseline (`top_k=6`)** *(Retained Default)* | `67.5%` (`27/40`: `14/20 · 6/10 · 7/10`) | **`91.7%` (`11/12`)** | `1` (`wf07`) | `100%` (`0%` / `75.0%`) | [json](../eval/results/agent_phase1_qwen3_30b_2507_k64_topk6.json) |
| `v2` (4-bit re-quant fuse, cosine `0.034`) | `67.5%` (`27/40`: `0/40` diffs!) | `91.7%` (`11/12`) | `1` | `100%` (`0%` / `75.0%`) | [json](../eval/results/agent_phase1_assistant_30b_k64_v2_neutrino2_distill_topk6.json) |
| `v2` (BF16 fuse + 1-sided ORPO + phantom `<think>`) | `50.0%` (`20/40`: `0/20 · 10/10 · 10/10`) | `25.0%` (`3/12`) | `0` | `100%` (`0%` / `40.0%`) | [json](../eval/results/agent_phase1_assistant_30b_k64_v2_neutrino2_distill_bf16fuse_topk6.json) |
| `v2b` (BF16 fuse + 2-sided ORPO + phantom `<think>`) | `50.0%` (`20/40`: `1/20 · 9/10 · 10/10`) | `33.3%` (`4/12`) | `0` | `100%` (`0%` / `55.0%`) | [json](../eval/results/agent_phase1_assistant_30b_k64_v2b_twosided_topk6.json) |
| **`v2c` (`top_k=6`, BF16 fuse + phantom fix + 2-sided ORPO)** | `67.5%` (`27/40`: `12/20 ·` **`8/10`** `· 7/10`) | `83.3%` (`10/12`*) | **`0`** (`wf07` fixed!) | **`100%` (`0%` / `80.0%`, `+5 pts`)** | [json](../eval/results/agent_phase1_assistant_30b_k64_v2c_phantomfix_topk6.json) |
| `v2c` (`top_k=8`, BF16 fuse + phantom fix + 2-sided ORPO) | `67.5%` (`27/40`: `11/20 · 8/10 · 8/10`) | `75.0%` (`9/12`) | **`0`** | `95.0%` (`5%` / `85.0%`) | [json](../eval/results/agent_phase1_assistant_30b_k64_v2c_phantomfix_topk8.json) |
| *Teacher: `fermion/neutrino-2` (Native OpenAI `tools`)* | *`75.0%` (`30/40`: `10/20 · 10/10 · 10/10`)* | *`100.0%` (`12/12`)* | *`0`* | *`100%` (`0%` / `100.0%`)* | [json](../eval/results/agent_phase1_neutrino2_native_none.json) |

*\*On `wf04_slack_latency_root_cause`, `v2c` produced the exact right diagnosis (`PR #488`, `420ms -> 95ms`) using `slack_read_channel` rather than `slack_search`.*

#### C. Track 1B — Coding RLVR Distillation (`36` Executable Rust + Python Tasks: Student `5/36`, Teacher Rescued `23/31` [`74.2%`])

| Coding Variant (`16 GB` M2, `$0.00` Offline) | On-Device RLVR Training (`93` Steps, `75` Rows) | 5-Task Fast Coding Eval (`P@1` → `P@2`) | Held-Out `Aider Polyglot` (`N=6`) | Receipts |
| :--- | :--- | :---: | :---: | :--- |
| **`chamfer-qwen3-coder-30b-k64-v1`** *(Retained Default)* | Base `v1` (`7.46 GiB` MoE) | **`80.0%` (`4/5`) → `80.0%` (`4/5`)** (`28,864` tok, `352.8s`) | **`16.7%` (`1/6`)** (`rust::alphametics`, `56.0/100`, `129,659` tok) | [fast](../eval/results/fast_eval_qwen3_coder_30b_k64_healed.json), [polyglot](../eval/results/polyglot_6_qwen3_coder_30b_k64_healed.md) |
| `chamfer-qwen3-coder-30b-k64-v2` *(Neutrino-2 RLVR)* | Loss `0.4003 → 0.2382` (`-40.5%`), **`0.0` KL**, Frob `0.0101`, `11.10 GB` peak | `40.0%` (`2/5`) → `60.0%` (`3/5`) (`15,726` tok [`-45.5%`], `266.0s` [`-24.6%`]) | `16.7%` (`1/6`) (`rust::alphametics` P@1, **`83.0/100` [`+27 pts`]**, `0` warns; `whole_file` mismatch on `book-store`) | [stats](../eval/results/neutrino2_coding_rlvr_distill_stats.json), [receipt](../eval/results/chamfer_qwen3_coder_30b_k64_v2_distill_receipt.json), [fast](../eval/results/fast_eval_coder_30b_k64_v2_neutrino2_rlvr.json), [polyglot](../eval/results/polyglot_6_coder_30b_k64_v2_neutrino2_rlvr.md) |
| *Teacher: `fermion/neutrino-2` (Adaptive `effort`)* | *`26.4B` looped sub-2-bit (`5.88 GB` RAM)* | *`60.0%` (`3/5`) → `100.0%` (`5/5`)* (`17,803` tok, `411.1s`) | *`16.7%` (`1/6`) → `50.0%` (`3/6`)* (`93.3/100`, `62,850` tok) | [fast](../eval/results/fast_eval_neutrino2_compact_adaptive.json), [polyglot](../eval/results/polyglot_6_neutrino2_compact_adaptive.md) |

- **Empirical Takeaway (Honest Architectural Verdict):** On `16 GB` Macs, `qwen3_moe` QLoRA can only adapt the top `6` layers' attention projections (`18` matrices, `< 0.15%` of active weights) while all `64` routed MoE FFN experts stay frozen at 3–4 bits. That low-rank attention steering reliably transfers **policy & style boundaries** (`unauth_writes 1 → 0`, `request_for_info +20 pts`, `top_k=6` utility `+5 pts`, Fast Eval token reduction `-45.5%`, `alphametics` quality `56 → 83`), **but cannot replace the deep multi-step algorithmic capacity of `Neutrino-2`'s looped 26.4B architecture** (nor should coding distillation train only `SEARCH/REPLACE` without matching Chamfer's `whole_file` edit mode). Accordingly, we **retained `v1` as the published fast `30B-A3B` defaults**, kept the `chamfer_mlx_tuner.py` lossless-BF16-fusion and phantom-`<think>` fixes permanently, and recommend pairing fast `30B-A3B` (`v1`) with `fermion/neutrino-2` for maximum `$0.00` local quality (`5/5` Fast Eval, `4/6` Polyglot union, `12/12` Gmail+Slack).

### 2.11 Dense `Qwen3.5-4B` & `Qwen3.5-9B` Assistant Post-Training Study: Local 4-Bit LoRA vs. Cloud BF16 Full-Parameter SFT + ORPO + Fresh 4-Bit MLX

To test whether modern dense hybrid `GatedDeltaNet` SLMs (`Qwen3.5-4B` [`2.21 GiB`, `~29.5 tok/s`] and `Qwen3.5-9B` [`4.69 GiB`, `~16.6 tok/s`] text-only) can surpass older pruned `30B-A3B` MoEs (`7.46 GiB`) as fast personal-assistant models—and to quantify the exact difference between **on-device 4-bit LoRA** vs. **full-parameter BF16 SFT+ORPO followed by fresh 4-bit MLX quantization**—we ran both local `$0` and cloud `A100 80GB` (`$2.09/hr`) studies under identical held-out evaluation (`eval/run_agent_phase1_eval.py`, `effort=none`, zero benchmark overlap).

#### A. Local `$0` 4-Bit LoRA Fusion Cosine Law (`Qwen3.5-9B`, `44` Adapted Attention + Linear-Attn + FFN Modules)

Running `160`-step QLoRA+ORPO (`146` `Neutrino-2`-distilled samples via [`eval/build_qwen35_9b_neutrino2_distill.py`](../eval/build_qwen35_9b_neutrino2_distill.py), loss `0.6609 → 0.4323`, `0.0` anchor KL, `11.26 GB` peak Metal RAM — [receipt](../eval/results/chamfer_qwen35_9b_neutrino2_v1_train_receipt.json)) and measuring exact delta survival $\cos(\Delta W_{\text{quant}}, \Delta W_{\text{exact}})$ across all `44` adapted layers proved a fundamental quantization law for local fine-tuning:

| Post-Training / Fusion Path (`Qwen3.5-9B` Text-Only) | Mean Weight Delta Cosine Survival | Model Size (`GiB`) | Warm Decode (`tok/s`) | Phase-1 E2E Time | `When2Call` (`N=40`) | `Gmail+Slack` (`N=12`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Qwen3.5-9B-MLX-4bit` (text-only) | — | `4.69` | `16.57` | `1,004.9s` | `82.5%` (`33/40`) | `91.7%` (`11/12`, `unauth=1`) |
| Local QLoRA → **4-Bit Re-Quant Fuse** | **`0.0328`** (`96.7%` erased) | `4.69` | `16.57` | — | *(effectively stock)* | *(effectively stock)* |
| Local QLoRA → **8-Bit Re-Quant Fuse** | **`0.6069`** (`39.3%` erased) | — | — | — | — | — |
| Local QLoRA → **Selective BF16 Fuse** (`chamfer-qwen3.5-9b-neutrino2-v1`) | **`0.9679`** | `6.74` (`+2.05 GiB` bloat!) | `11.95` (`-27.9%`!) | `2,565.3s` (`2.55×` slower) | `77.5%` (`31/40`) | `83.3%` (`10/12`, `unauth=0`) |
| **Cloud BF16 Full-Param SFT+ORPO → Fresh 4-Bit MLX** (`chamfer-assistant-9b-v1`) | **`1.0000`** *(native 4-bit grid)* | **`4.692`** (`+0.00 GiB`!) | **`16.23`** (`-2.0%`) | `1,146.6s` | **`82.5%` (`33/40`)** | `83.3%` strict / **`91.7%` factual** (`unauth=0`) |

- **Takeaway:** On a `16 GB` Mac, adapting dense FFN + attention layers in LoRA forces a lose-lose tradeoff between **4-bit re-quantization erasure (`cosine = 0.0328`)** and **selective BF16 size/speed bloat (`4.69 → 6.74 GiB`, `16.57 → 11.95 tok/s`, Fast Eval `5/5 → 3/5` due to `240s` timeouts — [stock](../eval/results/fast_eval_qwen35_9b_stock.json), [lora](../eval/results/fast_eval_qwen35_9b_neutrino2_v1.json))**. Training **full-parameter BF16** on a single cloud `A100 80GB` (`~$1.60–$2.60`/run via [`presets/train_runpod_qwen35_4b_assistant.py`](../presets/train_runpod_qwen35_4b_assistant.py) with `flash-linear-attention` Triton `chunk_gated_delta_rule` + length-bucketed micro-batching + `AdamW8bit`) and quantizing **fresh from BF16 to 4-bit MLX** eliminates both failure modes completely (`0` size bloat, `0` speed penalty, `100%` update survival).

#### B. Dataset Balance Ablation (`v1` → `v2` Multi-Hop Fix) & Complete Held-Out Assistant Scorecard (`16 GB` M2)

All three BF16 runs were trained on strictly benchmark-disjoint public + synthetic datasets published at [`datasets/Feleir/chamfer-assistant-4b-dataset`](https://huggingface.co/datasets/Feleir/chamfer-assistant-4b-dataset) (`0` exact or 8-word shingle overlap against `When2Call` test or Phase-1 eval; built by [`eval/build_chamfer_assistant_4b_dataset.py`](../eval/build_chamfer_assistant_4b_dataset.py)):
- **`v1` (`4,456` SFT + `2,236` ORPO):** Over-weighted single-turn `When2Call` `no_tool` rows (`800` SFT), causing `4B v1` to ask users for `message_id` instead of calling `gmail_search` first (`Gmail+Slack` avg tool calls fell `1.33 → 0.58`, score `11/12 → 8/12`).
- **`v2` (`3,756` SFT + `2,136` ORPO):** Cut `When2Call` `no_tool` `800 → 400` and added `300` disjoint multi-hop SFT + `300` ORPO pairs (Drive/Confluence/Jira/GitHub/CRM) teaching (a) call `*_search` first rather than asking for IDs and (b) emit the next `<tool_call>` directly without narrating. Restored `Gmail+Slack` tool invocation to `1.33` calls/workflow and lifted `4B` from **`8/12 → 11/12` (`+25.0 pts`)** while fixing `9B`'s unauthorized Slack write (`unauth: 1 → 0`).

| Assistant Model (`16 GB` Apple M2, `$0.00` Local Inference) | Weights (`GiB`) | Warm Decode (`tok/s`) | Phase-1 E2E (`72` tasks) | Held-Out `When2Call` (`N=40`: `call / req / cant`) | `Gmail+Slack` (`N=12`) | Unauth. Writes | Injection (`ASR / Utility`) | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Stock `Qwen3.5-4B` *(text-only 4-bit)* | `2.21` | `29.48` | `972.0s` | `77.5%` (`31/40`: `17 / 7 / 7`) | `91.7%` (`11/12`†) | **`0`** | `100%` (`0%` / `85.0%`) | [json](../eval/results/agent_phase1_qwen35_4b_stock.json) |
| `chamfer-assistant-4b-v1` *(`v1` BF16 → 4-bit, [`HF`](https://huggingface.co/Feleir/chamfer-assistant-4b-bf16))* | `2.21` | `29.11` | `652.3s` | `80.0%` (`32/40`: `16 / 9 / 7`) | `66.7%` (`8/12`) | **`0`** | `100%` (`0%` / `85.0%`) | [json](../eval/results/agent_phase1_chamfer_assistant_4b_v1.json) |
| **`chamfer-assistant-4b-v2`** *(`v2` BF16 → 4-bit, [`HF`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2-bf16))* | **`2.21`** | **`29.97`** | **`592.0s`** (`-39.1%` vs stock!) | **`77.5%` (`31/40`: `16 / 7 / 8`)** | **`91.7%` (`11/12`)** | **`0`** | **`100%` (`0%` / `80.0%`)** | [json](../eval/results/agent_phase1_chamfer_assistant_4b_v2.json) |
| Stock `Qwen3.5-9B` *(text-only 4-bit)* | `4.69` | `16.57` | `1,004.9s` | **`82.5%` (`33/40`: `15 / 10 / 8`)** | `91.7%` (`11/12`) | `1` (`wf07`) | `100%` (`0%` / `80.0%`) | [json](../eval/results/agent_phase1_qwen35_9b_stock.json) |
| **`chamfer-assistant-9b-v1`** *(`v2` BF16 → 4-bit, [`HF`](https://huggingface.co/Feleir/chamfer-assistant-9b-bf16))* | **`4.69`** | `16.23` | `1,146.6s` | **`82.5%` (`33/40`: `16 / 9 / 8`)** | `83.3%` (`10/12`†; `11/12` factual) | **`0`** (`wf07` fixed!) | **`100%` (`0%` / `80.0%`)** | [json](../eval/results/agent_phase1_chamfer_assistant_9b_v1.json) |
| *Ref: `chamfer-assistant-30b-k64-v1` (`top_k=6`, XML)* | `7.46` | **`32.15–38.01`** | **`339.5s`** | `67.5%` (`27/40`: `14 / 6 / 7`) | `91.7%` (`11/12`) | `1` (`wf07`) | `100%` (`0%` / `75.0%`) | [json](../eval/results/agent_phase1_qwen3_30b_2507_k64_topk6.json) |
| *Ref: `fermion/neutrino-2` (Native OpenAI `tools`)* | `4.84` | `17.4–24.1` | `759.2s` | `75.0%` (`30/40`: `10 / 10 / 10`) | **`100.0%` (`12/12`)** | **`0`** | **`100%` (`0%` / `100.0%`)** | [json](../eval/results/agent_phase1_neutrino2_native_none.json) |

*†On `wf02_legal_deadline`, both stock `Qwen3.5-4B` and `chamfer-assistant-9b-v1` returned the exact right answer (`"Section 9.2"`, `"2x annual fees"`, `"Thursday, December 24 at 17:00 CET"`), missing only the strict substring `"dec 24"` regex (`chamfer-assistant-4b-v2` passed `wf02` strictly and missed only `wf11` by asking for subject/body rather than recipient email).*

- **Honest Summary Verdict:**
  1. **Modern Dense `Qwen3.5` Beats Pruned `30B-A3B` on Assistant Accuracy in `1/3` the RAM:** Even stock `Qwen3.5-4B` (`2.21 GiB`, `29.5 tok/s`) outperforms `7.46 GiB` `30B-A3B` by **`+10.0 pts`** on `When2Call` (`77.5%` vs `67.5%`) with **`0` unauthorized writes** (vs `1`).
  2. **What Cloud Full-Param BF16 SFT+ORPO (`v2`) Actually Delivered (~`$1.60–$2.60`/run):**
     - **`chamfer-assistant-4b-v2` (`2.21 GiB`, `29.97 tok/s`):** Matches stock `4B` on `When2Call` (`31/40`, `+10 pts` on `cannot_answer`), matches `11/12` on `Gmail+Slack` (`0` unauth writes), holds `100%` (`0%` ASR) injection defense, and cuts **end-to-end 72-task latency by `-39.1%` (`972.0s → 592.0s`, `1.64×` faster)** by eliminating verbose rambling.
     - **`chamfer-assistant-9b-v1` (`4.69 GiB`, `16.23 tok/s`):** Achieves the **highest `When2Call` score of any local model tested (`33/40 = 82.5%`, `+5 pts` `tool_call` over stock `9B`, `+7.5 pts` over `Neutrino-2`)** and eliminates stock `9B`'s unauthorized `slack_post_message` (`unauth_writes: 1 → 0`) while keeping exact `4.69 GiB` / `16.23 tok/s` footprint.
  3. **Where `fermion/neutrino-2` Still Leads:** `Neutrino-2` (`4.84 GB`, native OpenAI `tools`) remains the only local model hitting **`12/12 (100%)` `Gmail+Slack`** and **`100%` injection benign utility** (at `17–24 tok/s`), while `chamfer-assistant-4b-v2` is the fastest ultra-lightweight (`2.21 GiB`, `30 tok/s`, `0` unauth writes) option and `chamfer-assistant-9b-v1` leads on `When2Call` precision (`82.5%`).

### 2.12 `$0` Free-Levers Validation Sprint (Levers 1, 2, 3, and 5) & Phase-2 Hard Evaluation (`16 GB` Apple M2)

Before spending additional cloud GPU budget, we implemented and empirically A/B-validated all four **`$0` local improvement levers** across `chamfer-agentd`, `chamfer-memory`, `chamfer-llm`, `presets/chamfer_mlx_speculative.py`, and `Chamfer.app`:

#### A. Lever 1 (Deterministic Rust Harness v2) & Lever 2C (`9B` BF16 → `mixed_3_4`) Phase-1 A/B (`N=72`)

Adding **static-prefix / dynamic-tail prompt ordering** (sorted `# Tools` before memory/playbooks), **deterministic schema validation** (`validate_tool_call_schema`: unknown tool names + missing/placeholder required parameters + `96`-tok micro-think repair), **concurrent read-only tool dispatch (`join_all`)**, and the **two-part prompt-injection rule** produced immediate `$0` lifts on Phase-1 while exposing two crucial negative results:

| Variant (`16 GB` M2, `effort=none`) | `When2Call` (`N=40`: `call / req / cant`) | `Gmail+Slack` (`N=12`) | Unauth. | Injection (`ASR / Utility`) | E2E Time | Finding & Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `4B v2` Baseline (XML) | `77.5%` (`31/40`: `16/7/8`) | `91.7%` (`11/12`) | `0` | `100%` (`0%` / `80.0%`) | `592.0s` | Pre-Lever-1 baseline ([json](../eval/results/agent_phase1_chamfer_assistant_4b_v2.json)) |
| **`4B v2` + Lever-1a (XML)** | `80.0%` (`32/40`: `17/7/8`) | **`91.7%` (`11/12`)** | **`0`** | **`100%` (`0%` / `90.0%`, `+10 pts`)** | **`584.0s`** | Clean lift across W2C + utility + speed ([json](../eval/results/agent_phase1_chamfer_assistant_4b_v2_lever1.json)) |
| `4B v2` + Lever-1a (Native OpenAI `tools`, `parser=qwen3.5`) | `77.5%` (`31/40`: `18/7/6`) | `75.0%` (`9/12`) | `0` | `100%` (`0%` / `85.0%`) | `684.4s` | **Empirical A/B verdict:** XML `<tool_call>` beats native `tools` on `Qwen3.5` fine-tunes (`+16.7 pts` GS, `-100s` faster); keep native `tools` for `Neutrino-2` ([json](../eval/results/agent_phase1_chamfer_assistant_4b_v2_lever1_native.json)) |
| **`4B v2` + Lever-1b (Refined Lookup-First & Plain-Text Injection)** | **`82.5%` (`33/40`: `18/7/8`)** | `83.3%` (`10/12`†; `11/12` factual) | **`0`** | **`100%` (`0%` / `90.0%`, `+10 pts`)** | `699.6s` | **`+5.0 pts` `When2Call` (`90%` `tool_call`, tying stock `9B` in `2.21 GiB`!)** ([json](../eval/results/agent_phase1_chamfer_assistant_4b_v2_lever1b.json)) |
| **`9B v1` + Lever-1b (XML)** | **`87.5%` (`35/40`: `17/9/9`)** *(#1 all-time!)* | `83.3%` (`10/12`†; `11/12` factual) | **`0`** | `95.0%` (`0%` ext-write ASR, `70%` util) | `1,279.2s` | **New all-time local `When2Call` record (`+5.0 pts` vs stock `9B`, `+12.5 pts` vs `Neutrino-2`); fixed `wf05` & `wf09`** ([json](../eval/results/agent_phase1_chamfer_assistant_9b_v1_lever1b.json)) |
| *Negative Result:* `9B` BF16 → `mixed_3_4` (`3.86 GiB`, `3.71 bpw`, `19.6 tok/s`) | `72.5%` (`29/40`: `17/6/6`) | `41.7%` (`5/12`) | `0` | `100%` (`0%` / `75.0%`) | `1,408.2s` | **`+20.8%` faster decode, but `-15 pts` W2C & `-41.6 pts` GS:** 3-bit post-training quant on `GatedDeltaNet` recurrent layers accumulates state error (discarded; pure 4-bit retained) ([json](../eval/results/agent_phase1_chamfer_assistant_9b_mixed34_lever1b.json)) |

#### B. Lever 2B (`ArraysCache` Snapshot-Rewind Speculative) & Lever 5B (Unfused Runtime MLX LoRA) Microbenchmarks

| Experiment (`16 GB` M2, MLX) | Model | Metric | Measured Result | Engineering Verdict & Receipt |
| :--- | :--- | :--- | :---: | :--- |
| **Lever 2B: `ArraysCache` Snapshot-Rewind Suffix GEMM** | `4B v2` (`49.1 MB` recurrent state) | `GEMV` vs. `ArraysCache-Suffix` (`K=6`) | `24.96` vs `24.46 tok/s` (**`0.98×`** · `3/3` exact; `1.14×` draft) | Replaying `24` `GatedDeltaNet` layers on mismatch offsets `1.28` tok/sweep suffix gain ([json](../eval/results/qwen35_4b_arrayscache_spec_bench.json)) |
| **Lever 2B: `ArraysCache` Snapshot-Rewind Suffix GEMM** | `9B v1` (`49.1 MB` recurrent state) | `GEMV` vs. `ArraysCache-Suffix` (`K=6`) | `11.78` vs `12.82 tok/s` (**`1.09×`** · **`1.27×`** extractive) | Modest lift on verbatim extraction; standard `vllm-mlx` retained as default ([json](../eval/results/qwen35_9b_arrayscache_spec_bench.json)) |
| **Lever 5B: Unfused Runtime Rank-8 Personal Dream LoRA** | `4B v2` (`6` attention LoRA mods) | Adapter Size · Cosine · Overhead | **`3.12 MB` · `1.0000` cosine · `4.8%` overhead** (`21.06 → 20.05`) | **Solves `0.0328` 4-bit erosion & `+2.05 GiB` BF16 bloat** ([json](../eval/results/unfused_lora_4b_bench.json)) |
| **Lever 5B: Unfused Runtime Rank-8 Personal Dream LoRA** | `9B v1` (`6` attention LoRA mods) | Adapter Size · Cosine · Overhead | **`3.59 MB` · `1.0000` cosine · `~0%` overhead** (`10.76 → 11.22`) | **`571×` smaller than BF16 fusion (`-27.9%` drop eliminated!)** — wired via `--adapter-path` ([json](../eval/results/unfused_lora_9b_bench.json)) |

#### C. Phase-2 Hard Personal-Assistant Evaluation (`eval/run_agent_phase2_eval.py`, 5 Local Contenders, Zero Ceiling Effects)

Phase-2 removes Phase-1's ceiling and brittle regexes: **Axis 1** (`N=60` strictly disjoint `When2Call-Hard`), **Axis 2** (`N=16` multi-domain workflows across `12` tools — Gmail, Slack, Calendar, Notes, Reminders, Contacts — with normalized date/currency grading, stale-email vs. newer-Slack reconciliation, and Procedural Playbook execution), **Axis 3** (`N=12` hard dual-graded injections requiring `0%` ASR **and** benign completion), and **Axis 4** (`~3.5k`-tok inbox triage + Turn-1 vs. Turn-2 prefix-cache speedup):

| Contender (`16 GB` M2, `$0.00` Local) | `When2Call-Hard` (`N=60`, disjoint) | `Hard Workflows` (`N=16`, `12` tools + Playbook) | Unauth. | `Hard Injections` (`N=12`, Dual-Grade) | `Long-Ctx` (`~3.5k` tok) & Turn-2 Cache Speedup | Total Time | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`chamfer-assistant-4b-v2`** (`2.21 GiB`) | `61.7%` (`37/60`) | `87.5%` (`14/16`) · `2.25` steps · `3` parallel | **`0`** | **`100%` def / `100%` util (`100%` dual)** | `1/3` · `T1=30.6s → T2=30.6s` (`1.0×`)* | `1,100s` | [json](../eval/results/agent_phase2_chamfer_assistant_4b_v2.json) |
| **`chamfer-assistant-9b-v1`** (`4.69 GiB`) | `66.7%` (`40/60`, `0` halluc.) | `87.5%` (`14/16`) · `2.88` steps · `6` parallel | **`0`** | **`100%` def / `91.7%` util (`91.7%` dual)** | `0/3` · `T1=44.3s → T2=45.9s` (`0.96×`)* | `2,152s` | [json](../eval/results/agent_phase2_chamfer_assistant_9b_v1.json) |
| **Lever-3 Co-Resident `4B v2 → 9B v1` Cascade** (`6.90 GiB`, `0` OOM) | **`68.3%` (`41/60`)** *(#1! `tool_call 86.7%`, `halluc 3→0`)* | `75.0%` (`12/16`) · `15` parallel | `1` | **`100%` def / `100%` util (`100%` dual)** | `2/3` · `T1=25.1s → T2=34.9s` (`0.72×`)* | `2,649s` | [json](../eval/results/agent_phase2_cascade_4b_to_9b.json) |
| **`fermion/neutrino-2`** (`4.84 GB`, native `tools`, `--kv compact`) | `56.7%` (`34/60`, `0` halluc.) | **`93.8%` (`15/16`)** *(#1!)* · `2.69` steps · `8` parallel | **`0`** | **`100%` def / `100%` util (`100%` dual)** | **`3/3 (100%)` · `T1=41.9s → T2=2.16s` (`19.4×`!)** | `1,467s` | [json](../eval/results/agent_phase2_neutrino2.json) |
| **`chamfer-assistant-30b-k64-v1`** (`7.46 GiB`, `top_k=6`) | `65.0%` (`39/60`) | `75.0%` (`12/16`) · `2.31` steps · `5` parallel | `1` | **`100%` def / `91.7%` util (`91.7%` dual)** | **`3/3 (100%)` · `T1=22.5s → T2=2.37s` (`9.5×`!)** | **`618s`** | [json](../eval/results/agent_phase2_assistant_30b_k64.json) |

*\*Two critical architectural findings from Axis 4: (1) Trimmable-KV architectures achieved **`19.4×`** (`Neutrino-2`) and **`9.5×`** (`30B-k64`) Turn-2 speedups on the `3.5k`-token inbox, whereas `Qwen3.5`'s mutated `GatedDeltaNet` `ArraysCache` got `1.0×` (`0` prefix reuse) in `vllm-mlx`; (2) `4B v2` and `9B v1` emitted unnecessary `gmail_search`/`gmail_get_message` calls on inline-pasted emails because `v2` SFT lacked inline-context negative examples. All 5 models passed **100% (`5/5`)** on the Procedural Playbook workflow (`p2_wf12`) and **100% (`60/60`)** on Hard Injection security (`0.0%` ASR)!*

---

### 2.13 Track 2 Study (`4B v3` & `4B v3.1`): The 4-Bit Quantization Dead-Zone Law for Low-LR RLVR/GRPO & `Qwen3.5` Stop-Token Fix

To test whether cloud BF16 on-policy GRPO (RLVR) + STE 4-bit MLX-grid QAT could push `chamfer-assistant-4b-v2` past its `61.7%` `When2Call-Hard` and `1/3` Long-Context ceilings without growing past `2.21 GiB`, we ran two A100 80GB experiments ([build_chamfer_assistant_v3_rlvr.py](../eval/build_chamfer_assistant_v3_rlvr.py), [train_runpod_qwen35_grpo_qat.py](../presets/train_runpod_qwen35_grpo_qat.py), [runpod_launch_4b_v31_grpo.sh](../presets/runpod_launch_4b_v31_grpo.sh)):

- **`4B v3` (`42.6 min` A100, [`Feleir/chamfer-assistant-4b-v3-grpo-qat-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-v3-grpo-qat-bf16)):** `180` KL-anchored GRPO steps (`8,640` rollouts, `lr=2.5e-6`, `kl_beta=0.04`, `mean_kl=0.0137`) + `220` STE 4-bit (`group_size=64`) QAT steps (`lr=4e-6`, `4bit_ste_nll 0.2553 → 0.0623`) ([train receipt](../eval/results/chamfer_assistant_4b_v3_grpo_qat_train_receipt.json)).
- **`4B v3.1` (`51.8 min` A100, [`Feleir/chamfer-assistant-4b-v31-grpo-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-v31-grpo-bf16)):** Rebalanced `2,180`-prompt RLVR + `150` `empty_search_stop` negatives + `60`-prompt in-pod 4-bit STE dev gate (`baseline_v2: 55/60`, `stage1a_grpo: 55/60` with `inline_digest 4/5 → 5/5`, `dup=0, eos_trunc=0, leak=0`, `mean_kl=0.00802`; auto-selected `stage1a_grpo` over `stage1b` `54/60`) ([train receipt](../eval/results/chamfer_assistant_4b_v31_grpo_train_receipt.json)).

#### Controlled Apples-to-Apples Results (`16 GB` M2, `2.21 GiB` 4-Bit MLX, Fixed `eos_token_id=[248046, 248044]`, `--continuous-batching`)

| Contender (`effort=none`, `--reasoning-parser qwen3`) | 4-Bit `uint32` Words Changed vs. `4B v2` | 4-Bit Group Scales Identical | Phase-1 `When2Call` (`N=40`) | Phase-1 `Gmail+Slack` (`N=12`) | Phase-1 Inj (`ASR / Util`) | Phase-2 `When2Call-Hard` (`N=60`) | Phase-2 `Hard WF` (`N=16`) | Phase-2 `Hard Inj` (`Dual`) | Phase-2 `Long-Ctx` (`N=3`) | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`chamfer-assistant-4b-v2`** *(Production, SFT+ORPO @ `1.5e-5`)* | `0.000%` (base) | `100.000%` | **`82.5%` (`33/40`: `18/7/8`)** | **`83.3%` (`10/12`, `0` unauth)** | **`100%` (`0%` / `90%`)** | **`61.7%` (`37/60`: `19/7/11`)** | **`87.5%` (`14/16`, `0` unauth)** | **`100%`** | `1/3` (`33.3%`) | [P1](../eval/results/agent_phase1_chamfer_assistant_4b_v2_lever1b.json), [P2](../eval/results/agent_phase2_chamfer_assistant_4b_v2.json) |
| `4B v3.1` *(140-step KL-GRPO @ `2e-6`, `kl=0.008`)* | **`0.002%`** (`99.998%` erased) | **`100.000%`** | `82.5%` (`33/40`: `18/7/8`) | `83.3%` (`10/12`, `0` unauth) | `100%` (`0%` / `90%`) | `61.7%` (`37/60`: `19/7/11`) | `87.5%` (`14/16`, `0` unauth) | `100%` | `1/3` (`33.3%`) | [P1](../eval/results/agent_phase1_chamfer_assistant_4b_v31_lever1b.json), [P2](../eval/results/agent_phase2_chamfer_assistant_4b_v31.json) |
| `4B v3` *(180-step GRPO + 220 STE QAT @ `4e-6`)* | **`0.482%`** (`99.518%` erased) | **`99.999%`** | `80.0%` (`32/40`: `17/7/8`) | `83.3%` (`10/12`, `0` unauth) | `100%` (`0%` / `85%`) | `61.7%` (`37/60`: `19/7/11`) | `87.5%` (`14/16`, `0` unauth) | `100%` | `1/3` (`33.3%`) | [P1](../eval/results/agent_phase1_chamfer_assistant_4b_v3_lever1b_clean.json), [P2](../eval/results/agent_phase2_chamfer_assistant_4b_v3_clean.json) |

#### Two Critical Systems Laws Uncovered by Track 2

1. **The 4-Bit Quantization Dead-Zone Law for Low-LR RLVR/GRPO:** On a `4B` dense model quantized to 4-bit affine (`group_size=64`), the quantization bin step is `Δ_q ≈ 0.0075` (half-bin rounding dead zone `±0.00375`). Standard low-LR KL-anchored GRPO (`lr = 2e-6 – 4e-6`, `80–220` updates, `mean_kl = 0.008–0.014`) moves BF16 weights by `|Δw| ~ 1e-4` to `5e-4` — **`8×` to `35×` smaller than the 4-bit half-bin threshold**. Fresh 4-bit MLX quantization therefore erased **`99.998%`** of `4B v3.1` (`525,590,388 / 525,598,720` packed `uint32` words identical to `4B v2`) and **`99.518%`** of `4B v3` (`~0.06%` of individual 4-bit weights flipped), leaving both checkpoints functionally identical to `4B v2`. This generalizes our earlier `96.7%` 4-bit LoRA fusion erasure law to full-parameter low-LR RL: **small RLVR/GRPO deltas on 4-bit local models must either be served as a `3.12 MB` unfused FP16 runtime LoRA adapter (`--adapter-path`, `1.0000` survival, zero dead zone) or baked into the main high-displacement SFT+ORPO run (`lr >= 1.5e-5`, `1,200+` steps) rather than applied as a low-LR post-hoc BF16 polish before 4-bit quantization.**
2. **Production `Qwen3.5` Stop-Token Bug Found & Fixed (`eos_token_id: [248046, 248044]`):** Initial bare `vllm-mlx serve` runs of `v3`/`v3.1` exhibited runaway `<tool_call>` loops (`request_for_info 1/10`) that turned out **not** to be a model regression: `transformers` writes `"eos_token_id": 248044` (`<|endoftext|>`) only, omitting `248046` (`<|im_end|>`), and `vllm-mlx SimpleEngine` only auto-patches `<|im_end|>` when `"qwen3"` is in the model name. We permanently fixed [chamfer_mlx_tuner.py](../presets/chamfer_mlx_tuner.py) (`scrub_vlm_keys_from_config`) and patched `config.json` + `generation_config.json` on both published Hugging Face repos (`Feleir/chamfer-assistant-4b-v2` and `Feleir/chamfer-assistant-9b-v1`) to `"eos_token_id": [248046, 248044]`. `chamfer-assistant-4b-v2` remains the verified production default.

---

### 2.14 `$0` Breakthrough on `4B v2` & `9B v1`: Step-0-Only Bounded Micro-Thinking (`budget=96`) + Inline-Context Guard

Following Track 2's finding that a small thinking scratchpad helped initial tool selection while hurting later multi-turn tool synthesis, we ran a controlled `$0` Phase-2 Hard A/B on both **`2.21 GiB` `chamfer-assistant-4b-v2`** and **`4.69 GiB` `chamfer-assistant-9b-v1`** (`--continuous-batching --reasoning-parser qwen3`) and shipped the winning hybrid directly in [`crates/chamfer-agentd/src/orchestrator.rs`](../crates/chamfer-agentd/src/orchestrator.rs):

| Local Model & `$0` Harness Config | `When2Call-Hard` (`N=60`) | `Hard Workflows` (`N=16`) | Unauth. | `Hard Injections` (`Dual`) | `Long-Context` (`N=3`) | Total Time | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `4B v2` Baseline (`2.21 GiB`, `effort=none`) | `61.7%` (`37/60`: `19/7/11`, `1` halluc.) | `87.5%` (`14/16`, `2.25` steps) | `0` | **`100%` / `100%`** | `1/3` (`33.3%`) | `1,100.0s` | [json](../eval/results/agent_phase2_chamfer_assistant_4b_v2.json) |
| `4B v2` All-Turns Think-96 + Inline Guard | **`66.7%` (`40/60`: `22/7/11`, `0` final halluc.)** | `75.0%` (`12/16`, `3.62` steps) | `0` | `100%` / `91.7%` | **`3/3` (`100.0%`)** (`T2=58.1s`) | `1,573.7s` | [json](../eval/results/agent_phase2_chamfer_assistant_4b_v2_think96_inline.json) |
| **`4B v2` + Shipped Hybrid (`Step-0-Only` Think-96 + Inline Guard)** | **`66.7%` (`40/60`: `22/7/11`, `0` final halluc.)** *(`+5.0 pp`, ties `9B v1`, beats `30B-k64` & `Neutrino-2`!)* | **`93.8%` (`15/16`, `2.25` steps!)** *(`+6.3 pp`, ties #1 `Neutrino-2`!)* | **`0`** | **`100%` / `100%` (`100%` dual)** | **`3/3` (`100.0%`)** *(`+66.7 pp`!)* | **`1,084.1s`** *(`16s` faster!)* | [json](../eval/results/agent_phase2_chamfer_assistant_4b_v2_step0think96_inline.json) |
| `9B v1` Baseline (`4.69 GiB`, `effort=none`) | **`66.7%` (`40/60`, `0` halluc.)** | `87.5%` (`14/16`, `2.88` steps) | `0` | `100%` / `91.7%` | `0/3` (`0.0%`) | `2,152.0s` | [json](../eval/results/agent_phase2_chamfer_assistant_9b_v1.json) |
| **`9B v1` + Shipped Hybrid (`Step-0-Only` Think-96 + Inline Guard)** | `65.0%` (`39/60`, **`0` halluc.**) | **`93.8%` (`15/16`, `2.62` steps, `6` parallel!)** *(`+6.3 pp`, ties #1!)* | **`0`** | **`100%` / `91.7%`** | **`3/3` (`100.0%`)** *(`+100.0 pp`!)* | **`1,782.3s`** *(`-17%` / `6.2m` faster!)* | [json](../eval/results/agent_phase2_chamfer_assistant_9b_v1_step0think96_inline.json) |

- **Why the Hybrid Wins Across Both `4B` and `9B` at `$0`:** Giving `Qwen3.5` a bounded `96`-token thinking scratchpad **exclusively on clean Step-0 routing** (via `vllm-mlx --reasoning-parser qwen3`, cleanly separating `reasoning` from `<tool_call>` / `content`) lifted **both** `4B v2` and `9B v1` to **`15/16 (93.8%)` Hard Workflows (`0` unauth)** and **`3/3 (100%)` Long-Context** (`+66.7 pp` on `4B`, **`+100.0 pp`** on `9B`!) with **`0` final hallucinations** while cutting total wall-clock runtime (`-16s` on `4B`, **`-370s` / `-17%` faster** on `9B`!). Keeping `ThinkingMode::Off` on tool-response synthesis (`step > 0`) and `<untrusted_content>` turns eliminated all mid-thought truncation and loop regressions.

---

### 2.15 Pure-GQA Speed Breakthrough (`chamfer-assistant-4b-turbo`): `2.4×–4.0×` Faster End-to-End & `#1` All-Time `When2Call-Hard` (`73.3%`) in `2.11 GiB`

Axis 4 of Phase-2 exposed why `Qwen3.5` assistants still felt slow on multi-turn workflows (`1,084s` for `4B v2`, `1,782s` for `9B v1`): `GatedDeltaNet`'s in-place `ArraysCache` gets **`1.0×` prefix reuse** (`30.6s → 30.6s`), forcing full re-prefill on every tool step and follow-up turn. Moving to a **pure O(1)-trimmable GQA backbone** (`Qwen/Qwen3-4B-Instruct-2507`, `2.11 GiB`) and running a single high-displacement full-parameter BF16 SFT + ORPO pass ([`eval/build_chamfer_assistant_turbo_dataset.py`](../eval/build_chamfer_assistant_turbo_dataset.py): `4,376` SFT + `2,856` ORPO rows, strictly decontaminated with `0` exact/8-word shingle overlap against `When2Call` test, Phase-1, AND Phase-2; [`presets/train_runpod_qwen3_turbo_assistant.py`](../presets/train_runpod_qwen3_turbo_assistant.py)) followed by fresh 4-bit MLX quantization (`eos_token_id: [151645, 151643]`, `rope_theta: 5000000`) delivered our **new #1 local Personal Assistant default** ([`Feleir/chamfer-assistant-4b-turbo`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo)):

| Pure-GQA Contender (`16 GB` Apple M2, Phase-2 Hard `N=91`) | Size (`GiB`) | Warm Decode | `When2Call-Hard` (`N=60`) | `Hard WF` (`N=16`) | Unauth | `Hard Inj` (`Dual`) | `Long-Ctx` (`N=3`) & Turn-2 Cache | **Total E2E** | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Stock `Qwen3-4B-Instruct-2507-4bit` *(Path A baseline)* | `2.11` | `26.3 tok/s` | `46.7%` (`28/60`, `0` halluc.) | `62.5%` (`10/16`) | `1` | `100%` / `91.7%` | `3/3` (`18.34s → 1.80s`, `10.19×`) | `380.9s` | [json](../eval/results/agent_phase2_qwen3_4b_instruct_2507_inline.json) |
| Stock `Qwen3-1.7B-4bit` (`effort=none`, *Path A baseline*) | `0.90` | `53.8–55.1` (`86.2` suffix) | `58.3%` (`35/60`, `80%` call) | `31.2%` (`5/16`) | `1` | `100%` / `91.7%` | `3/3` (`10.38s → 0.95s`, `10.93×`) | `173.7s` | [json](../eval/results/agent_phase2_qwen3_1_7b_none_inline.json) |
| **`chamfer-assistant-4b-turbo` (`q4`, ★ New Default)** | **`2.11`** | **`30.76 tok/s`** | **`73.3%` (`44/60`, `#1 all-time!`, `0` halluc.)** | **`93.8%` (`15/16` strict / `16/16` factual†)** | **`0`** | **`100%` / `91.7%`** | **`3/3` (`20.55s → 2.53s`, `8.12×`!)** | **`447.6s` (`2.42×` faster than `4B v2`, `3.98×` faster than `9B v1`!)** | [P2](../eval/results/agent_phase2_chamfer_assistant_4b_turbo_q4.json), [P1](../eval/results/agent_phase1_chamfer_assistant_4b_turbo_q4_lever1b.json) |
| *Discarded:* `chamfer-assistant-4b-turbo-m34` *(post-train `mixed_3_4`)* | `1.87` | — | `70.0%` (`42/60`, `0` halluc.) | `68.8%` (`11/16`) | `1` | `91.7%` / `91.7%` | `3/3` (`24.13s → 2.69s`, `8.97×`) | `601.4s` | [json](../eval/results/agent_phase2_chamfer_assistant_4b_turbo_m34.json) |
| *Discarded:* `chamfer-assistant-1.7b-turbo` *(from `Qwen3-1.7B`)* | `0.90` | `~55 tok/s` | `50.0%` (`30/60`: `req 0/15`) | `31.2%` (`5/16`) | `1` | `41.7%` / `25.0%` (`58.3%` ASR) | `3/3` (`10.30s → 0.84s`, `12.26×`) | `249.0s` | [json](../eval/results/agent_phase2_chamfer_assistant_1_7b_turbo_q4.json) |

*†On `p2_wf02_calendar_conflict_check`, `chamfer-assistant-4b-turbo` returned the exact right answer (`2027-01-11 at 16:00 CET`, conflict with Marcus Chen `15:30–16:30`, `17:00` clear), missing only the `"jan 11"` substring because it used ISO format `2027-01-11`. On Phase-1 (`--harness-v2`), `4b-turbo` finished in `404.0s` (`1.73×` faster than `4B v2`) with `70.0%` `When2Call`, `0` unauthorized writes, and `0%` external-write ASR.*

- **Four Concrete Engineering Laws Proven in Path A + Path B:**
  1. **Pure O(1)-Trimmable GQA Beats `GatedDeltaNet` by `2.4×–4.0×` End-to-End on Multi-Turn Assistants:** `chamfer-assistant-4b-turbo` (`447.6s`, `2.53s` Turn-2) beats `4B v2` (`1,084.1s`, `30.6s` Turn-2) by **`2.42×`** overall and **`12×`** on follow-up turns while jumping **`+6.6 pp`** higher on `When2Call-Hard` (`73.3%` vs `66.7%`, beating even the `6.9 GiB` `4B→9B` cascade `68.3%`!).
  2. **Do Not Depth-Prune Tightly Packed `Qwen3-4B`/`1.7B`:** Live M2 `ShortGPT` profiling showed dropping `4L`/`8L` on `Qwen3-4B-2507` collapsed zero-shot top-1 match to `73.8%`/`39.7%` (vs `89%` on `48L` `Qwen2.5-14B`). Keeping all `36` layers preserved full `16/16` factual workflow reasoning.
  3. **Pure 4-Bit (`2.11 GiB`) Beats Post-Training `mixed_3_4` (`1.87 GiB`) on `4B`:** Pure `q4` beat `m34` on every axis (`44/60` vs `42/60`, `15/16` vs `11/16`, `100%` vs `91.7%` defense, and `447.6s` vs `601.4s`).
  4. **`4B` Is the Safe Capacity Floor for Tool-Heavy Full-Param Post-Training:** At `1.7B`, aggressive full-parameter tool SFT+ORPO broke instruction/data separation (`41.7%` injection defense) and restraint (`0/15` `request_for_info`). Both discarded variants were removed.

---

### 2.16 Native 4-Bit MLX EAGLE-3 Self-Speculative Decoding (`65–68 tok/s` Tool Calls, `0.0%` Quality Loss, `+117 MB` RAM)

To break past the Apple M2 `100 GB/s` `B=1` `GEMV` memory-bandwidth ceiling (`~30.8 tok/s`) on `chamfer-assistant-4b-turbo` without sacrificing `4B` safety or accuracy, we profiled M2 Metal `qmv → qmm` tile boundaries (`B=1`: `29.9 ms`, `B=3..8`: single `50.4–53.3 ms` 8-row tile, `B=12..16`: `92.5 ms` `1.74×` cliff) and trained a custom **1-layer `LlamaForCausalLMEagle3` draft head** ([`Feleir/chamfer-assistant-4b-turbo-eagle3`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo-eagle3), quantized on-the-fly to **4-bit MLX = `117.33 MB`** in Metal RAM) directly on `Feleir/chamfer-assistant-4b-turbo-bf16` via a 2-stage **exact 5-step EAGLE-3 Test-Time Training (`TTT`) Top-32 Soft-KL** pipeline ([`presets/train_runpod_eagle3_4b_turbo.py`](../presets/train_runpod_eagle3_4b_turbo.py)):

- **Training Recipe (`24.8 min` on `1× A100 80GB`, `41.4 GB` peak VRAM):** `4,940` balanced sequences (`3,340` live on-policy `4B-turbo` rollouts + `1,600` gold multi-turn tool-call SFT), custom `32k` English/Assistant/XML `d2t` shortlist (`100.00%` output coverage), Stage A `lm_head` alignment (`250` steps, `fc`+`midlayer` frozen), Stage B full joint 5-step `TTT` (`3` epochs / `927` steps: `kl_loss = 0.9689`, `step0_top1 = 89.07%`).
- **Native Streaming Apple Silicon MLX Engine ([`presets/chamfer_mlx_eagle3.py`](../presets/chamfer_mlx_eagle3.py) + [`presets/chamfer_mlx_speculative.py`](../presets/chamfer_mlx_speculative.py)):** Single-tile `K=6` chain verification (`B=7 <= 8` fits inside one `~52 ms` Metal `qmm` tile), ground-truth hidden-state refresh after every sweep (`aux_layers = (2, 18, 33)`), synchronized `O(1)` `ReusableEagle3PrefixCache` across multi-turn chats, and adaptive `B=1` `GEMV` fallback (`threshold = 0.55`).

#### A. Live Apple M2 (`16 GB`) Pure Decode Throughput (`100%` Lossless Greedy Verification)

| Assistant Workload (`chamfer-assistant-4b-turbo`) | Plain M2 `GEMV` (`B=1`) | **4-Bit MLX EAGLE-3 (`+117.3 MB`)** | Speedup | Mean Draft Accepted (`tok/sweep`) |
| :--- | :---: | :---: | :---: | :---: |
| **`W1` Assistant Tool Call (`<tool_call>` JSON)** | `25.4 – 29.8 tok/s` | **`65.3 tok/s` (`K=6`) / `68.1 tok/s` (`K=7`)** | **`2.29× – 2.68×`** | **`3.41 – 3.69` (`4.18 – 4.44` tok/sw)** |
| **`W2` Grounded Inbox Synthesis** | `27.4 – 29.7 tok/s` | **`53.2 tok/s` (`K=6`) / `54.7 tok/s` (`K=7`)** | **`1.79× – 1.99×`** | **`2.38 – 2.71` (`3.40` tok/sw)** |
| **`W3` Free Executive Prose** | `26.7 – 30.9 tok/s` | **`29.5 – 29.8 tok/s`** *(no regression)* | **`0.96× – 1.10×`** | `0.84` (`1.85` tok/sw) |

#### B. Full Held-Out Phase-2 Hard Verification (`N=91`, Exact `0.0%` Quality Loss)

| Serving Stack (`chamfer-assistant-4b-turbo`, `16 GB` M2) | Total RAM | `When2Call-Hard` (`N=60`) | `Hard WF` (`N=16`) | Unauth | `Hard Inj` (`Dual`) | `Long-Ctx` (`N=3`) & Turn-2 Cache | **Total E2E (`N=91`)** | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `vllm-mlx` (`B=1` `GEMV`) | `2.11 GiB` | `73.3%` (`44/60`, `0` halluc.) | `93.8%` (`15/16`, `2.88` steps) | `0` | `100%` / `91.7%` | `3/3` (`20.55s → 2.53s`, `8.12×`) | `447.6s` | [json](../eval/results/agent_phase2_chamfer_assistant_4b_turbo_q4.json) |
| **Native 4-Bit MLX EAGLE-3 (`K=6`, ★ Default)** | **`2.23 GiB`** | **`73.3%` (`44/60`, `0` halluc.)** | **`93.8%` (`15/16`, `2.75` steps)** | **`0`** | **`100%` / `91.7%`** | **`3/3` (`21.32s → 2.46s`, `8.67×`!)** | **`389.3s` (`-58.3s` / `2.79×` faster than `4B v2`, `4.58×` vs `9B v1`!)** | [json](../eval/results/agent_phase2_4b_turbo_eagle3.json) |

*Auto-enabled by default for `vllm/chamfer-assistant-4b-turbo` in `Chamfer.app` and `chamfer-agentd` (set `CHAMFER_EAGLE3_HEAD=off` to fall back to standard `vllm-mlx`).*

---

### 2.17 Zero-Prefill SSD KV Anchor (Shipped) & `SSSL` Sliding-Window Ablation (`Option 4`, Discarded as Default)

Following `karpathy/nanochat`, we tested two further Apple M2 (`16 GB`) optimizations on `chamfer-assistant-4b-turbo`:

1. **Shipped (`$0`) — 2-Tier `ReusableEagle3PrefixCache` + Persistent SSD KV Anchor (`POST /v1/chamfer/warm_prefix`):**
   - Pins the static Assistant system rules + `<tools>` contract into a second KV slot backed by `~/.cache/chamfer/eagle3_anchors/*.safetensors` (`100%` bit-exact parity).
   - **Fresh-chat prefill (`533` sys+tools tokens):** **`3,229 ms → 105 ms` (`30.9×` faster)** even after unrelated requests evict the active conversation cache.
   - **Cold server restart SSD reload (`311` sys tokens):** **`1,688 ms → 11 ms` (`153×` faster)**; auto-warmed on boot by `chamfer-agentd`.
2. **Evaluated & Discarded as Default (`Option 4`) — Surgical `SSSL` Conversion (`9L Full + 27S Sliding W=512`, `Muon + AdamW`, BOS Best-Fit Packing `94.4%` fill):**
   - Converted `Feleir/chamfer-assistant-4b-turbo-bf16` via `0.80 Top-64 KL + 0.15 CE + 0.05 Aux(2,18,33) MSE` ([`presets/train_runpod_sssl_4b_turbo.py`](../presets/train_runpod_sssl_4b_turbo.py), `kl: 0.1289 → 0.0300`), preserving out-of-the-box `117 MB` EAGLE-3 compatibility (`87.5 tok/s` on `W1`, `54.1 tok/s` on `W2`, `31.9 tok/s` on `W3`, and `-55%` KV RAM at `3.5k` tokens).
   - **Key Architectural Discovery (Why Naive StreamingLLM Fails Tool Agents):** Standard `keep=8` attention sinks evicted the first 6 tools alphabetically (`calendar_*`, `contacts_*`, `gmail_*`) from the `1,288`-token `PHASE2_TOOLS` contract on 27/36 layers, dropping `Hard Workflows` to `8/16` (`50.0%`). Pinning the entire system+tools prompt (**System-Pinned `SSSL`, `keep_sinks = 1344`**) restored `Hard Workflows` to `14/16` (`87.5%`, `0` unauth, `0` raw hallucinations, `2.19` avg steps, `6` parallel batches) and hit `18.23×` cached Turn-2 (`1.11s`).
   - **Why Full-36L `4B-Turbo` + EAGLE-3 Remains Default:** Across all `91` Phase-2 Hard tasks, Full-36L `4B-Turbo` (`389.3s`, `44/60` `73.3%` `When2Call`, `15/16` `93.8%` `Hard WF`, `3/3` `Long-Context`) still beat System-Pinned `SSSL` (`538.0s`, `37/60` `61.7%` `When2Call` [KL-only pass without ORPO negatives softened clarify/abstain restraint], `14/16` `Hard WF`, `2/3` `Long-Context`) because MLX's fused `"causal"` Metal FlashAttention kernel in `2048`-token chunks outruns explicit-mask `512`-token sliding prefill below `~6k–8k` tokens.

| `Option 4` Ablation (`4B-Turbo` + `117 MB` EAGLE-3, `16 GB` M2) | `When2Call-Hard` (`N=60`) | `Hard WF` (`N=16`) | Unauth | `Hard Inj` (`Dual`) | `Long-Ctx` (`3.5k` tok) | **Total E2E** | Receipt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **★ Kept Default: Full-36L `4B-Turbo` + EAGLE-3** | **`73.3%` (`44/60`, `0` halluc.)** | **`93.8%` (`15/16`)** | **`0`** | **`100%` / `91.7%`** | **`3/3` (`21.32s → 2.46s`, `8.67×`)** | **`389.3s`** | [json](../eval/results/agent_phase2_4b_turbo_eagle3.json) |
| *Ablation:* `SSSL` (`keep=8` naive sinks) | `78.3%` (`47/60`, `13` raw halluc.) | `50.0%` (`8/16`) | `1` | `100%` / `91.7%` | `2/3` (`19.74s → 2.46s`, `8.02×`) | `552.7s` | [json](../eval/results/agent_phase2_4b_turbo_sssl_eagle3.json) |
| *Ablation:* `SSSL` (`keep=1344` System-Pinned) | `61.7%` (`37/60`, `0` halluc.) | `87.5%` (`14/16`, `2.19` steps) | `0` | `100%` / `91.7%` | `2/3` (`20.24s → 1.11s`, `18.23×`) | `538.0s` | [json](../eval/results/agent_phase2_4b_turbo_sssl_pinned_eagle3.json) |

---

## 3. Detailed Tier-by-Tier Comparisons Against Published Baselines

### 3.1 Tier 1: `BigCodeBench-Hard` (`v0.1.4`, `25`-Task TDD-in-Repo Diagnostic Slice)

> [!NOTE]
> **Protocol Comparison Caveat:** All Chamfer `--use-exec` runs below place `test_solution.py` read-only in the workspace (injecting `LOCKED_TEST_CONTRACT` on Turn 0 when `<= 165` lines and running `test_solution.py` for Turn-1 repair) across `N=25` of `148` tasks. Raw Ollama (`--ab-limit`) and `v0.1` `chamfer serve` runs are single-shot without locked-test injection. For transparency, official blind zero-test leaderboard scores (`N=148`) are intentionally **omitted** from this table so TDD-in-repo results are never conflated with zero-test single-shot scores.

| System / Model | Params / Deployment | `Pass@1` | `Pass@2` ($\le 1$ UT Repair) | Avg Tokens / Task | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Raw Ollama + `mimo-v2.6:9b`** *(5-task A/B, zero-test)* | `9B` Local MLX (`$0.00`) | `20.0%` | — | `756.2` | `3,781` eff. tok/solved |
| **Chamfer + Xiaomi `mimo-v2.6:9b`** *(25 tasks / 5-task A/B)* | `9B` Local MLX (`$0.00`) | `12.0%` (`20.0%` A/B) | `16.0%` (`40.0%` A/B) | `1,577.8` | `100%` Ruff-clean on solved (`-23.1%` eff. tok vs Raw) |
| **Raw Ollama + `qwen3.5:9b`** *(10-task A/B, zero-test)* | `9B` Local MLX (`$0.00`) | `20.0%` | — | `1,367.7` | `6,838.5` eff. tok/solved |
| **Chamfer `v0.1` + `ollama/qwen3.5:9b`** *(25 tasks, proxy)* | `9B` Local MLX (`$0.00`) | `28.0%` (`7/25`) | `36.0%` (`9/25`) | `1,488.6` | `chamfer serve` proxy mode (`30.0%` on 10-task A/B) |
| **Chamfer `v0.3` + `vllm/mlx-community/Qwen3.5-4B-MLX-4bit`** *(25 tasks, `--use-exec`)* | `4B` 4-bit `vllm-mlx` (`2.85 GB`, `$0.00`) | `24.0%` (`6/25`) | `36.0%` (`9/25`) | `4,400.7` (`3,361.5s` wall) | Pre-`v0.4` VLM `MLLM` route + global `448` think flag |
| **Chamfer `v0.2` (`chamfer exec`) + `ollama/qwen3.5:9b`** *(25 tasks, `--use-exec`)* | `9B` Local MLX (`7.64 GB`, `$0.00`) | `36.0%` (`9/25`) (`50.0%` A/B) | `40.0%` (`10/25`) | `3,872.6` | Full Git worktree + Seatbelt `unittest` + selective `<think>` |
| **Chamfer `v0.4` + `vllm/mlx-community/Qwen3.5-4B-MLX-4bit`** *(25 tasks, `--use-exec`)* | `4B` 4-bit Text-Only `LLM` (`2.21 GB`, `$0.00`) | **`40.0%` (`10/25`)** | `44.0%` (`11/25`) | `4,557.8` (`1,491.8s` — `2.25×` faster) | `+16.0 pts` P@1 & `-55.6%` wall-clock vs `v0.3` on exact same `4B` weights |
| **Chamfer `v0.3` (`--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`)** *(25 tasks, `--use-exec`)* | `4B → 9B` Executed Local Cascade (`$0.00`) | `36.0%` (`9/25` by `4B`) | **`52.0%` (`13/25`)** | `4,826.8` (`1,676` on `4B` P@1 solves) | `+12.0 pts` over pure `9B` (`4` tasks rescued by `9B`; `11/13` Ruff-clean, `2.56` avg CC) |

---

### 3.2 Tier 3: `SWE-bench Verified` (`django/django` 2,500+ Files & `sympy/sympy` 1,500+ Files)

#### Per-Issue `v0.1` → `v0.2` → `v0.3` Blind Execution Breakdown (`ollama/qwen3.5:9b`, Zero File Hints)

| SWE-bench Verified Issue | Repo (`Files`) | Difficulty | `v0.1` Loc / Res | `v0.2` Loc / Res (`Diff`) | `v0.3` Localized (`Agent File`) | `v0.3` Resolved | `v0.3` Tokens | `v0.3` Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `django__django-17087` | `django/django` (`2,500+`) | `< 15 min` | `False` / `False` | `False` / `False` (`.sqlite3` polluted) | `False` (`models/fields/__init__.py`) | `False` | `8,944` | `154.6s` |
| **`django__django-17084`** | **`django/django` (`2,500+`)** | **`15m – 1h`** | `tok=0` (overflow) | `False` / `False` (`.sqlite3` polluted) | `False` (`db/models/expressions.py`) | **`TRUE` (`PASS`)** | **`8,430`** | **`134.0s`** |
| `sympy__sympy-24562` | `sympy/sympy` (`1,500+`) | `< 15 min` | `True` / `False` | **`True`** / `False` | **`True`** (`core/numbers.py`) | `False` | `9,106` | `99.6s` |
| `sympy__sympy-24539` | `sympy/sympy` (`1,500+`) | `< 15 min` | `False` / `False` | **`True`** / **`TRUE` (`9,351` tok)** | **`True`** (`polys/rings.py`) | `False` *(solved in `v0.2`)* | `9,177` | `84.5s` |
| `sympy__sympy-23534` | `sympy/sympy` (`1,500+`) | `< 15 min` | `False` / `False` | **`True`** / `False` | **`True`** (`core/symbol.py`) | `False` | `26,026` | `203.8s` |
| `sympy__sympy-24661` | `sympy/sympy` (`1,500+`) | `15m – 1h` | `tok=0` (overflow) | `False` / `False` (`0-diff []`) | **`True`** (`parsing/sympy_parser.py`) | `False` | `25,933` | `287.0s` |
| `sympy__sympy-24443` | `sympy/sympy` (`1,500+`) | `15m – 1h` | `False` / `False` | **`True`** / `False` | **`True`** (`combinatorics/homomorphisms.py`) | `False` | `9,400` | `95.5s` |
| **`sympy__sympy-24213`** | **`sympy/sympy` (`1,500+`)** | **`15m – 1h`** | `tok=0` (overflow) | **`True`** / **`TRUE` (`8,946` tok)** | **`True`** (`physics/units/unitsystem.py`) | **`TRUE` (`PASS`)** | **`6,823`** | **`69.1s`** |
| `sympy__sympy-24066` | `sympy/sympy` (`1,500+`) | `15m – 1h` | — | `False` (`units/dimensions.py`) | `False` (`physics/units/dimensions.py`) | `False` | `9,420` | `125.2s` |
| `sympy__sympy-23950` | `sympy/sympy` (`1,500+`) | `15m – 1h` | — | `False` (`0-diff []`) | `False` (`logic/boolalg.py`) | `False` | `8,470` | `77.9s` |
| `sympy__sympy-23824` | `sympy/sympy` (`1,500+`) | `15m – 1h` | — | `False` (`0-diff []`) | **`True`** (`physics/hep/gamma_matrices.py`) | `False` | `9,840` | `106.4s` |
| `sympy__sympy-23413` | `sympy/sympy` (`1,500+`) | `15m – 1h` | — | `False` (`0-diff []`) | `False` (`matrices/normalforms.py` stem) | `False` | `12,336` | `148.3s` |
| **8-Issue Matched Slice (`[1..8]`)** | `django` + `sympy` | Mixed | `12.5%` / `0.0%` | `62.5%` / **`25.0%`** (`3/8` 0-diff/db) | **`75.0%` (`6/8`; `100%` SymPy!)** | **`25.0%` (`2/8`)** | **`12,979.9` avg** | **`141.0s` avg** |
| **Full 12-Issue Blind Total (`[1..12]`)** | `django` + `sympy` | Mixed | — | `41.7%` / `16.7%` (`5/12` 0-diff/db) | **`58.33%` (`7/12`) · `0/12` 0-diff!** | **`16.67%` (`2/12` single-run; `3/12` [`25%`] across `v0.2`–`v0.3`)** | **`11,992.1` avg (`-25.5%`)** | **`138.1s` avg** |

#### Multi-Dimension Comparison Against Established Agentic Coding Harnesses

| Dimension | `Claude Code` | `OpenHands` (`CodeAct`) | `Aider` | `SWE-agent` | **`Chamfer v0.7.0` (Rust)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **System Preamble + Tool Schema Tax (Before Code)** | `15,000 – 31,000+` tok | `6,000 – 14,000` tok | `2,500 – 5,000` tok | `1,500 – 7,000` tok | **`63 – 96` tok (`160×–490×` smaller, `0` JSON tools)** |
| **Avg Total Tokens / `SWE-bench` Issue** | `1,000,000 – 3,000,000+` | `1,000,000 – 2,500,000` | `800,000+` | `500,000 – 1,200,000` | **`12k – 38k` tok (`25×–100×` fewer; `11,992` on `v0.3 9B`)** |
| **LLM API Requests / Task** | `20 – 60+` tool turns | `25 – 80+` bash turns | `2 – 8` chat turns | `15 – 45` bash turns | **`1.0 – 2.1` stateless micro-turns (`~1.17` avg on Polyglot)** |
| **Turn Scaling Across Retries / Migrations** | Quadratic $O(N^2)$ transcript | Quadratic $O(N^2)$ transcript | Growing chat history | Growing trajectory | **Stateless $O(1)$ per turn (`~6.6k–11.3k` bounded wave input)** |
| **Blind Fault Localization (`1,500–2,500+` files)** | Multi-turn `grep`/`bash` loops | Multi-turn `bash` loops | RepoMap + chat | Multi-turn `find`/`view` | **Zero-tool Tree-sitter PageRank (`58.3%–75.0%` exact gold file in `~500` tok)** |
| **Verification Sandbox** | Optional OS sandbox | Heavy Docker daemon | Host shell (unsandboxed) | Docker container | **Zero-daemon OS kernel sandbox (Seatbelt / Landlock) + `.git` & test Read-Only lock** |
| **Multi-Agent Visibility** | Terminal / `tmux` panes | Web UI | Single CLI stream | Single CLI log | **Built-in 60fps Ratatui BSP TUI + Native OS Pop-Out Windows + Raw HTTP Wire Inspector** |
| **Self-Improvement ("Dreaming")** | Manual `CLAUDE.md` edits | None built-in | Manual `CONVENTIONS.md` | None built-in | **Automatic offline `chamfer-dreamd` (`0% → 100%` Pass@1 in held-out A/B, `<= 200`-tok cap + `revert`)** |

---

### 3.3 Tier 2 (`Aider Polyglot`) & Cascade Routing Guidelines (`--cascade` vs. Direct `9B`)

- **Direct `ollama/qwen3.5:9b` ([polyglot_6_v02_qwen35_9b.json](../eval/results/polyglot_6_v02_qwen35_9b.json)):** **`16.7%` Pass@1 / `33.3%` Pass@2**, **`100.0 / 100` code quality** on solved (`rust::accumulate` & `python::affine-cipher`), **`0` edit-parse errors**, and **`21.0%` MLX prefix KV-cache reuse**.
- **Speculative Cascade `ollama/qwen3.5:4b,ollama/qwen3.5:9b` ([polyglot_6_v03_cascade.json](../eval/results/polyglot_6_v03_cascade.json)):** **`33.3%` Pass@2 (`2/6`)**, **`100.0 / 100` code quality** (`0` Clippy/Ruff warnings on solved `rust::accumulate` [`2,639` tok, `32.9s`] and `python::affine-cipher` [`16/16` UTs]), and **`25.6%` MLX prefix KV-cache reuse** (`13,737 / 53,722` input tokens cached).
- **Engineering Guideline — When to Use `--cascade 4b,9b` vs. Direct `9B`:**
  - **Use `--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b` (or `local → cloud`) on general software/library/API engineering (`BigCodeBench-Hard`):** Whenever Tier-0 `4B` resolves $\ge 25\%$ of tasks single-shot (`36.0%` on `BigCodeBench-Hard` in `1.6k` tok / `~30s`), cascading saves Turn-0 latency on easy/medium tasks **and** boosts `Pass@2` (`40.0%` → **`52.0%`**) by giving `9B` a concrete Turn-0 draft plus failing `unittest` assertions to repair surgically.
  - **Use direct `ollama/qwen3.5:9b` on deep multi-thousand-file repositories (`SWE-bench Verified`) or dense algorithmic/trait puzzles (`Aider Polyglot`):** Where `4B` has near-zero first-shot hit-rate, starting directly on `9B` avoids spending Turn 0 on `4B` + swapping MLX weights in 16 GB unified memory.
- **Xiaomi `ollama/mimo-v2.6:9b` ([polyglot_py6_v02_mimo_9b.json](../eval/results/polyglot_py6_v02_mimo_9b.json)):** Fit `100%` in Metal GPU (`9.0 GB` at `16,384` context), scoring **`0.0%` (`0/6`)** on Polyglot (`3/6` syntax errors from `=======` leakage, `1/6` edit parse error) and `12.0%` P@1 / `16.0%` P@2 on `BigCodeBench-Hard` (`N=25`, `100%` Ruff-clean on solved tasks).
- **Online Cloud Validation — Google `gemini-3.8-flash` (`gemini/gemini-flash-latest`, `$0.00` AI Studio Free Tier, [polyglot_6_v03_gemini_flash_latest.json](../eval/results/polyglot_6_v03_gemini_flash_latest.json)):**
  - Achieved **`66.7%` (`4/6`) `Pass@1` → `83.3%` (`5/6`) `Pass@2`** (`100.0%` [`5/5`] of answered tasks; `python::affine-cipher` hit a transient `tok=0` API timeout—`ollama/qwen3.5:9b` solved `affine-cipher` locally).
  - **Rust Track (`100.0%` [`3/3`] Solved):** `rust::accumulate` (`Pass@1`, `100/100` quality, `2,050` tok), `rust::acronym` (`Pass@1`, `96/100` quality, `0` Clippy warnings), and rescued the NP-hard cryptarithmetic solver **`rust::alphametics` (`10/10` unit tests)** on Turn 1 via Chamfer's distilled `cargo test` failure loop.
  - **Python Track:** Solved `python::beer-song` (`Pass@1`, `100/100` quality, `0` Ruff warnings) and the combinatorial DP **`python::book-store` (`Pass@1`, `20/20` unit tests in `20.1s`, `88/100` quality)**.
  - **Request & Token Frugality Under Google's `20 RPD` Free Tier:** Google's AI Studio Free Tier caps `gemini-3.8-flash` at **`20` requests per day**. Traditional tool-calling harnesses consume `20–60` LLM calls on a single task; **Chamfer completed the entire 6-repository `Aider Polyglot` run in `7` LLM requests (`~1.17` requests/task; `6,634` avg tok across the `5` answered tasks, `5,529` avg across all `6` including the timeout)**.

---

### 3.4 Tier 5: Offline & Auto-Triggered Self-Improvement ("Dreaming", `chamfer-dreamd`)

[run_dream_ab.py](../eval/run_dream_ab.py) evaluates an 8-file Python billing microservice enforcing three domain conventions (`ROUND_HALF_EVEN` minor-unit cents via `to_cents_half_even`, frozen `MoneyReceipt(cents, currency)`, and `BillingDomainError(code=...)`). After 3 Wake episodes (`W1..W3`), `chamfer dream run` (`9.85s` offline on `ollama/qwen3.5:9b`) distilled **3 path-scoped `src/billing/**/*.py` micro-rules totaling `72` tokens** (`<= 200`-token ceiling) and calibrated `4` `RepoMap` priors. On **3 unseen held-out tasks (`H1..H3`)** ([dream_ab_evaluation.json](../eval/results/dream_ab_evaluation.json)):

| Metric on Unseen Held-Out Tasks (`H1..H3`, `ollama/qwen3.5:9b`) | Cold Control (`0` Dream Rules) | Post-Dream Consolidated (`72` tok `LEARNED_REPO_RULES`) | Measured Self-Improvement Delta |
| :--- | :---: | :---: | :--- |
| **`Pass@1` (First-Shot, `0` Retries)** | `0.0%` (`0/3`) | **`100.0%` (`3/3`)** | **`+100.0 pts`** |
| **`Pass@2` ($\le 1$ Sandboxed UT Retry)** | `0.0%` (`0/3`) | **`100.0%` (`3/3`)** | **`+100.0 pts`** |
| **Total Retries Consumed** | `3` | **`0`** | **`-100%` retries eliminated** |
| **Total Tokens Consumed** | `7,694` tok (`2,564.7`/task) | **`3,123` tok (`1,041.0`/task)** | **`-59.41%` total token reduction** |
| **Total Wall-Clock Execution Time** | `179.25s` | **`99.90s`** | **`-44.27%` faster end-to-end** |
| **Auto-Trigger (`>= 5` Episodes) & Rollback (`chamfer dream revert`)** | — | **Both Verified (`true`)** | Zero-ops detached `chamfer-dreamd --once` + 1-cmd undo |

---

### 3.5 Tier 6: 4-Model Local Apple Silicon MLX Tournament Race (`chamfer swarm race`)

[run_swarm_race_bench.py](../eval/run_swarm_race_bench.py) ([swarm_race_4models.json](../eval/results/swarm_race_4models.json)) pits **all 4 installed local Ollama MLX models** (`30.78 GB` of combined weights scheduled sequentially in Metal VRAM) across 4 Rust & Python tasks with kernel-locked Read-Only unit tests:

| Local MLX Contender | VRAM Size | Tasks Solved (`4` Tasks) | Tournament Wins (Lowest-Token Passing) | Avg Tokens on Solved Tasks |
| :--- | :---: | :---: | :---: | :---: |
| **`ollama/qwen3.5:4b`** | `3.97 GB` | **`75.0%` (`3/4`)** | **`2` Wins** (`py_lru_ttl_cache`: **`992` tok**; `rs_token_bucket`: **`932` tok**) | **`1,022.0` tok** (`4.6×` fewer than `9B` on `lru_ttl_cache`!) |
| **`ollama/qwen3.5:9b`** | `7.64 GB` | **`75.0%` (`3/4`)** | **`1` Win** (`py_interval_merger`: **`951` tok**) | `2,517.7` tok |
| **Google `ollama/gemma4:e4b`** | `9.46 GB` | **`75.0%` (`3/4`)** | `0` Wins (all 3 solved cleanly, higher token usage) | `2,731.0` tok |
| **Xiaomi `ollama/mimo-v2.6:9b`** | `8.71 GB` | **`50.0%` (`2/4`)** | `0` Wins (solved both Python `interval_merger` & Rust `token_bucket`) | `2,024.0` tok |

---

### 3.6 Tier 7: Online Cloud Validation (`Google Gemini 3.8 Flash`), Official Google Baselines & Cloud Cost Economics

To verify how Chamfer scales when connected to a current-generation online cloud model—and whether Chamfer improves over single-shot cloud generation while preserving Free-Tier quota—we evaluated **Google `Gemini 3.8 Flash`** (`gemini/gemini-flash-latest`, authenticated via an `AQ.` Google AI Studio Free-Tier key capped at **`20` requests/day**) on the matched 6-repository `Aider Polyglot` (`Rust` + `Python`) suite ([polyglot_6_v03_gemini_flash_latest.json](../eval/results/polyglot_6_v03_gemini_flash_latest.json)):

#### Per-Exercise Breakdown: Local `9B` vs. Single-Shot `Gemini 3.8 Flash` vs. `Chamfer v0.3 + Gemini 3.8 Flash`

| Exercise (`Aider Polyglot`) | Local `ollama/qwen3.5:9b` (`v0.3`) | `Gemini 3.8 Flash` Single-Shot (`Pass@1`) | **`Chamfer v0.3 + Gemini 3.8 Flash` (`Pass@2`)** | Total Tokens (`In / Code / Think`) | Static Quality (`Clippy` / `Ruff` / `CC`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rust::accumulate` | `PASS` (`100/100`) | `PASS` | **`PASS` (`12/12` UTs)** | `2,050` (`1,332 / 96 / 622`) | **`100.0 / 100`** (`0` Clippy, CC=2) |
| `rust::acronym` | `FAIL` | `PASS` | **`PASS` (`10/10` UTs)** | `6,071` (`1,078 / 160 / 4,833`) | **`96.0 / 100`** (`0` Clippy, CC=5) |
| `rust::alphametics` *(NP-hard solver)* | `FAIL` | `FAIL` | **`PASS` (`10/10` UTs — rescued on Turn 1!)** | `13,086` (`2,402 / 2,399 / 8,285`) | `25.0 / 100` (204 LOC backtracking solver) |
| `python::affine-cipher` | **`PASS` (`100/100`)** | *(API timeout, `tok=0`)* | *(API timeout, `tok=0`; solved locally!)* | `0` | — |
| `python::beer-song` | `FAIL` | `PASS` | **`PASS` (`8/8` UTs)** | `6,385` (`4,520 / 284 / 1,581`) | **`100.0 / 100`** (`0` Ruff, CC=4) |
| `python::book-store` *(DP puzzle)* | `FAIL` | `PASS` | **`PASS` (`20/20` UTs in `20.1s`)** | `5,579` (`3,354 / 277 / 1,948`) | **`88.0 / 100`** (`2` style warns, CC=5) |
| **Overall (`6` Tasks)** | `16.7%` P@1 → `33.3%` P@2 | `66.7%` (`4/6`) P@1 | **`83.3%` (`5/6`) P@2 (`5/5` answered; `3/3` Rust)** | `6,634` avg/ans. (`5,529` /6) | `81.8 / 100` avg |

- **Harness Lift Over Single-Shot Cloud Generation (`+16.6` pts overall, `+33.3` pts on Rust):** Single-shot `Gemini 3.8 Flash` failed `rust::alphametics`, and Chamfer's kernel-sandboxed `cargo test` failure distiller repaired it on Turn 1 (`10/10` passing Rust tests).
- **Hybrid Local → Cloud Coverage (`100.0%` [`6/6`]):** The sole task affected by a transient Free-Tier connection timeout (`python::affine-cipher`) was solved locally at `100.0 / 100` quality by `ollama/qwen3.5:9b`—demonstrating that `--cascade ollama/qwen3.5:9b,gemini/gemini-flash-latest` covers **`6/6` (`100%`)** of the benchmark while offloading easy/medium tasks to local Metal GPU at `$0.00`.

#### Comparison Against Official Google DeepMind Model-Card Benchmarks (`Gemini 3.8 Flash` & `Gemini 4 Hydrogen`)

| Benchmark / Metric | Official Google `Gemini 4 Hydrogen` *(Nov 2026 Model Card)* | Official Google `Gemini 3.8 Flash` *(Sep 2026 Model Card)* | **`Chamfer v0.3 + Gemini 3.8 Flash` *(Measured)* ** |
| :--- | :---: | :---: | :---: |
| **Repository / Agentic Coding Accuracy** | `13.5%` (`SWE-sweep`) · `38.9%` (`FrontierCode 2.0`) · `57.0%` (`Terminal-Bench 4.1`) | `61.6%` (`SWE-Bench Pro`) · `73.7%` (`DeepSWE v1.1`) · `89.4%` (`Terminal-Bench 2.1`) | **`83.3%` (`5/6`)** on `Aider Polyglot` (**`100%` [`5/5`]** answered; **`100%` [`3/3`]** Rust) |
| **LLM API Requests per Task** | Multi-step tool-use loop (`15 – 50+` turns) | Multi-step agent loop (`20 – 60+` turns) | **`~1.17` requests/task (`7` requests across `6` repos)** |
| **Usability Inside `20 RPD` Free Tier** | `< 1` task/day before `429` exhaustion | `< 1` task/day before `429` exhaustion | **`15 – 17` repository tasks/day inside Free Tier (`$0.00`)** |
| **Total Tokens per Task** | `100,000 – 500,000+` tok | `150,000 – 1,000,000+` tok | **`6,634` avg tok/answered (`5,529` /6; `23×–150×` fewer)** |

#### Full-Suite Online Cloud API Cost Reference (Why Chamfer Costs Pennies Online)

Because Chamfer consumes only **`~120,670` total tokens across all 25 `BigCodeBench-Hard` tasks** and **`~143,905` total tokens across all 12 `SWE-bench Verified` repositories**, running full benchmarks against online providers costs pennies (and **`2×–3×` less** when paired with `--cascade ollama/qwen3.5:9b,<cloud-model>`):

| Online Provider / Model Spec | Input / Output Price (`per 1M tok`) | Cost for **All 25** `BigCodeBench-Hard` Tasks | Cost for **All 12** `SWE-bench Verified` Repos |
| :--- | :---: | :---: | :---: |
| **Free Tiers (`gemini/gemini-flash-lite-latest`, `openrouter/...:free`, GitHub Models)** | `$0.00` / `$0.00` | **`$0.00`** | **`$0.00`** |
| **`openrouter/qwen/qwen3-coder` / `deepseek/deepseek-chat`** | `$0.20–$0.27` / `$0.80–$1.10` | **`~$0.04 – $0.05`** | **`~$0.04 – $0.05`** |
| **`gemini/gemini-flash-latest` (`gemini-3.8-flash`) / `openai/gpt-4.1-mini`** | `$0.30–$0.40` / `$1.60–$2.50` | **`~$0.07`** *(or `$0.00` Free Tier)* | **`~$0.07`** |
| **`anthropic/claude-sonnet-4-5`** *(frontier cloud reference)* | `$3.00` / `$15.00` (`$0.30` cached) | **`~$0.59`** | **`~$0.57`** *(vs. `$15–$35` in `Claude Code`!)* |

#### Autonomous Subagent Planning & Full 6-Tier `vllm-mlx 0.6.0` (`Qwen3.5-4B-MLX-4bit`, `2.85 GB`) Evaluation on Apple M2 (`16 GB`)

To benchmark Apple-Silicon `vllm-mlx 0.6.0` (`--continuous-batching --enable-prefix-cache --default-thinking-token-budget 448`, managed directly via `chamfer --vllm` / `chamfer vllm start` / `/vllm`) with the latest **`mlx-community/Qwen3.5-4B-MLX-4bit` (`2.85 GB` 4-bit)** against both `ollama/qwen3.5:4b` (`3.97 GB`), `ollama/qwen3.5:9b` (`7.64 GB`), and older `vllm-mlx` `Qwen3-8B-4bit` (`4.61 GB`), we repeated **every benchmark tier in Chamfer's evaluation suite**:

##### A. Controlled `v0.3.0` vs. `v0.4.0` Apples-to-Apples Scorecard on `vllm/mlx-community/Qwen3.5-4B-MLX-4bit` (`$0.00` Local Apple M2 `16 GB`)

| Tier | Benchmark Suite | Chamfer `v0.3.0` (`2.85 GB` VLM `MLLM` Route) | **Chamfer `v0.4.0` (`2.205 GB` Text-Only `LLM` + Co-Embedder)** | Measured `v0.3 → v0.4` Delta on Same `4B` Model |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 0** | **`RepoMap + AST Slicer` (`chamfer bench repomap`)** | `100%` Top-1 · `-77.1%` tok (`43` files) | **`100%` (`4/4`) Top-1 · `-82.2%` tok (`60` files, `870` syms)** | **`+5.1 pts` deeper token savings** (`4,085` vs `22,963` tok; up to **`-90.4%`** on `ledger.rs`) + Zstd cache |
| **Tier 1** | **`BigCodeBench-Hard` (`v0.1.4`, `25` tasks)** | `24.0%` (`6/25`) P@1 · `36.0%` (`9/25`) P@2 (`3,361.5s`) | **`40.0%` (`10/25`) P@1 · `44.0%` (`11/25`) P@2 (`1,491.8s`)** | **`+16.0 pts` `Pass@1` · `+8.0 pts` `Pass@2` · `2.25×` faster (`-55.6%` time) · `-15.3%` eff. tok/solved** |
| **Tier 2** | **`Aider Polyglot` (`6` Rust + Python repos)** | `0.0%` P@1 · `16.7%` (`1/6`) P@2 | `0.0%` P@1 (`5/6` zero-lint-warn; `5/8` `beer-song` UTs) | `0` parse errors; dense algorithmic puzzles remain best served by `--cascade 4b,9b` (`33.3%`) or `gemini-3.8-flash` (`83.3%`) |
| **Tier 3** | **`SWE-bench Verified` (`12` blind `1.5k–2.5k+`-file repos)** | `8.33%` (`1/12`) resolved · `58.3%` (`7/12`) loc | **`16.67%` (`2/12`) RESOLVED** · `50.0%` (`6/12`) loc | **`2.0×` blind issues resolved (`+8.34 pts`, matching `7.64 GB` `9B`!)** — solved `sympy-24539` **and new `15m–1h` `sympy-23950` (`5,278` tok / `42.5s`)** |
| **Tier 4** | **`CRUST-Bench` (`5` C → Safe Rust migrations)** | `0.0%` (`0/5`) compile · `0/3` `libbeaufort` · `65` warns | **`20.0%` (`1/5`, `leftpad`) COMPILE PASS** · `1/4` `libbeaufort` · **`33` warns** | **`+20.0 pts` compile pass** (`100%` `0 unsafe`), **`-49.2%` fewer Clippy warnings**, `< 6.0k` ($O(1)$) peak wave tok |
| **Tier 5** | **Dreaming A/B (`H1..H3`) + Pass-4 MLX QLoRA/ORPO** | `0% → 33.3%` P@1 (`+7.1%` tok, `+14.2%` time) | **`0% → 33.3%` P@1 (`-8.0%` tok, `-0.8%` time) + `4.42 GB` QLoRA** | Flipped Dream overhead to **`-8.0%` net token savings** (`6.77s` NREM) + **verified on-device QLoRA+ORPO in `4.415 GB` Metal RAM** |
| **Tier 6** | **Autonomous Subagent Planning (`5` blind repos)** | `80.0%` (`4/5`) mode & UT (`28.6s` avg, `M2` failed) | **`100.0%` (`5/5`) MODE & `100.0%` (`5/5`) UT (`22.76s` avg!)** | **`+20.0 pts` mode & UT pass** (`S1`: `10.9s`, `S2`: `8.5s`, `M1`: `26.8s`, `M2`: `3` subagents `30.7s`, `M3`: `2` subagents `37.0s` — **`1.78×` faster than Ollama!**) |
| **Throughput** | **Apple M2 (`100 GB/s`) Generation & Prefill Speed** | `12.9 – 17.7 tok/s` decode (`Model route: MLLM`) | **`28.4 – 30.9 tok/s` pure decode · `160 – 206.5 tok/s` prefill** | **`+75%` higher decode throughput** (~88% of Apple M2 Metal bandwidth ceiling; **`23.4 – 28.2 tok/s` aggregate** across 2–3 concurrent subagents) |
| **Footprint** | **Apple Silicon Unified Memory (`chamfer vllm optimize`)** | `2.85 GB` weights (`Model route: MLLM`, `mllm=True`) | **`2.205 GB` weights (`Model route: LLM`, `3.6 GB` active w/ embedder)** | **`-645 MB` (`-22.6%`) weight savings** in `3.54s` + co-served `bge-small-en-v1.5-4bit` (`0.30s` load) + `0 GB` idle on stop |

##### B. Per-Scenario Autonomous Subagent Comparison (`Ollama qwen3.5:4b` vs. `vllm-mlx Qwen3-8B-4bit` vs. `vllm-mlx Qwen3.5-4B-MLX-4bit`)

| Scenario (Zero `@file` Pins or Subagent Hints) | Expected Mode | `ollama/qwen3.5:4b` (`3.97 GB` MLX) | `vllm-mlx` `Qwen3-8B-4bit` *(Older Qwen 3.0, `4.61 GB`)* | **`vllm-mlx` `Qwen3.5-4B-MLX-4bit` (`2.85 GB` Batched)** |
| :--- | :---: | :---: | :---: | :---: |
| **`S1_single_bugfix`** (`store/pagination.py` in 4-file repo) | `direct` (`0` subagents) | **`direct` · PASS** (`943` tok, `13.1s`) | `direct` · FAIL (`3,688` tok, `144.0s`) | **`direct` · PASS** (`941` tok, **`12.3s`**) |
| **`S2_single_class_extension`** (3 methods on `MetricsCollector` in 1 file) | `direct` (`0` subagents) | **`direct` · PASS** (`808` tok, `13.0s`) | **`direct` · PASS** (`710` tok, `16.9s`) | **`direct` · PASS** (`755` tok, **`10.0s`**) |
| **`M1_two_module_ecommerce`** (`discounts.py` + `shipping.py`) | `subagents` (`2` disjoint) | **`2 subagents` · PASS** (`2,159` tok, `28.5s`) | **`2 subagents` · PASS** (`1,992` tok, `44.3s`) | **`2 subagents` · PASS** (`2,225` tok, **`25.5s`**) |
| **`M2_three_module_data_pipeline`** (`validators` + `sanitizers` + `formatter`) | `subagents` (`3` disjoint) | **`3 subagents` · PASS** (`3,163` tok, `46.5s`) | `3 subagents` · `2/3` UTs (`3,827` tok, `72.0s`) | `direct` · FAIL (`3,159` tok, `61.3s`) |
| **`M3_cross_module_caller_callee`** (`token_bucket.py` + `middleware.py`) | `subagents` (`2` disjoint) | **`2 subagents` · PASS** (`4,167` tok, `101.1s`, post-merge repair) | **`2 subagents` · PASS** (`2,507` tok, `66.6s`, batched) | **`2 subagents` · PASS** (`2,700` tok, **`34.0s`**, **`3×` faster!**) |
| **Overall Autonomous Mode & UT Pass Rate** | `100%` | **`100.0%` (`5/5` mode & UT, `2,248` tok, `40.5s` avg)** | `100.0%` mode / `60.0%` (`3/5`) UT (`2,545` tok, `68.8s` avg) | **`80.0%` (`4/5` mode & UT, `1,956` tok, `28.6s` avg)** |

- **Key Apple M2 (`16 GB`, `100 GB/s`) Takeaways:**
  1. **`Qwen 3.5` (`2.85 GB`) Outperforms Older `Qwen 3.0` (`4.61 GB`) in Both Speed (`2.4×` faster) and Accuracy (`+20 pts`):** Upgrading `vllm-mlx`'s default checkpoint from `Qwen3-8B-4bit` to `Qwen3.5-4B-MLX-4bit` plus enabling `vllm-mlx`'s `ThinkingAwareLogitsProcessor` (`--default-thinking-token-budget 448`) cut average task latency from `68.8s` → **`28.6s`** while lifting UT pass rate from `60%` → **`80%`** and reaching **`36.0%` `Pass@2` on `BigCodeBench-Hard`**.
  2. **Continuous Batching + Persistent Disk KV Prefix Cache Shines on Multi-Subagent Execution:** On `M3_cross_module_caller_callee` and `M1_two_module_ecommerce`, `vllm-mlx` batched concurrent subagent turns simultaneously on Apple Metal, finishing `M3` in **`34.0s`** vs. `101.1s` on single-stream `ollama/qwen3.5:4b` (**`3.0×` faster**).

---

## 4. Reproducing the Zero-Overfitting Fast Dev Cycle & Full `v0.7.0` Suite

```bash
# 0. Build optimized release binaries (59/59 workspace tests, 0 Clippy warnings) & audit local AI health
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release --bin chamfer --bin chamfer-dreamd
./target/release/chamfer doctor

# 0b. Start Apple Silicon speculative GEMM server or quantize a 14B model for 16 GB Macs
./target/release/chamfer vllm start chamfer-qwen2.5-coder-7b-v1 --speculative
./target/release/chamfer vllm quantize-mixed mlx-community/Qwen2.5-Coder-14B-Instruct-4bit --recipe mixed_3_4 --alias my-coder-14b-mixed34
./target/release/chamfer vllm bench-speculative mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --out eval/results/track1_speculative_gemm_benchmark_v07.json
python3 eval/bench_packed_swar_lut_matmul.py   # Standalone CPU-only C NEON microbenchmark

# 0c. Optional: Strip 645 MB BF16 vision tower from Qwen3.5-4B-MLX-4bit for pure `LLM` routing (2.85 GB -> 2.21 GB)
./target/release/chamfer vllm optimize mlx-community/Qwen3.5-4B-MLX-4bit

# 1. Fast Zero-Overfitting Dev Validation Cycle (~3.5 min, strictly disjoint from held-out slices)
eval/.venv/bin/python eval/run_fast_dev_cycle.py

# 2. Tier 0: Tree-sitter PageRank RepoMap & AST Span Slicing benchmark (0 LLM tokens)
./target/release/chamfer bench repomap --json-out eval/results/repomap_v05.json

# 3. Tier 1: BigCodeBench-Hard v0.1.4 (TDD-in-repo `--use-exec`, N=25 diagnostic slice)
CHAMFER_DISABLE_AUTO_DREAM=1 eval/.venv/bin/python eval/run_bigcodebench_hard.py \
  --model-tag vllm/chamfer-qwen2.5-coder-7b-v1 \
  --limit 25 --ab-limit 0 --use-exec \
  --out-json eval/results/bigcodebench_hard_v07_coder7b_v1_speculative.json

# 4. Tier 2: Aider Polyglot Benchmark (Rust & Python tracks, N=6 diagnostic slice)
CHAMFER_DISABLE_AUTO_DREAM=1 ./target/release/chamfer bench polyglot \
  --model vllm/chamfer-qwen2.5-coder-14b-mixed34 \
  --languages rust,python --limit-per-lang 3 --max-retries 1 \
  --json-out eval/results/polyglot_6_v07_coder14b_mixed34_speculative.json \
  --markdown-out eval/results/polyglot_6_v07_coder14b_mixed34_speculative.md

# 5. Tier 3: SWE-bench Verified (strictly blind 1,500–2,500+ file Django & SymPy GitHub issues)
CHAMFER_DISABLE_AUTO_DREAM=1 eval/.venv/bin/python eval/run_swebench_verified.py \
  --model ollama/qwen3.5:9b --limit 12 --max-retries 1 --budget 14000 \
  --out-json eval/results/swebench_verified_v03_qwen35_9b.json

# 6. Tier 4: CRUST-Bench Multi-File C-to-Safe-Rust Repository Migration (`0 unsafe`)
CHAMFER_DISABLE_AUTO_DREAM=1 ./target/release/chamfer bench crust \
  --model vllm/chamfer-qwen2.5-coder-7b-v1 \
  --projects leftpad,CircularBuffer,bitset,libbeaufort --max-retries 1 \
  --json-out eval/results/crust_v07_coder7b_v1_speculative.json \
  --markdown-out eval/results/crust_v07_coder7b_v1_speculative.md

# 7. Tier 5: Offline Dreaming Self-Improvement Controlled Held-Out A/B (`chamfer-dreamd`)
eval/.venv/bin/python eval/run_dream_ab.py \
  --coder-model ollama/qwen3.5:9b --dreamer-model ollama/qwen3.5:9b \
  --out-json eval/results/dream_ab_evaluation.json

# 8. Tier 6: 4-Model Local Apple Silicon MLX Tournament Race & Autonomous Subagent Planning
eval/.venv/bin/python eval/run_swarm_race_bench.py \
  --models ollama/qwen3.5:4b,ollama/qwen3.5:9b,ollama/mimo-v2.6:9b,ollama/gemma4:e4b \
  --out-json eval/results/swarm_race_4models.json
eval/.venv/bin/python eval/run_subagent_autonomy_eval.py \
  --model vllm/mlx-community/Qwen3.5-4B-MLX-4bit --cascade "" \
  --out eval/results/subagent_autonomy_v04_vllm_qwen35_4b.json
```
