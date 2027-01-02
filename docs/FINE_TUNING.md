# Chamfer Model Creation, Mixed Quantization, Speculative `GEMM` & QLoRA + ORPO Guide

> [!NOTE]
> **Active Development (Pre-1.0):** Chamfer's training recipes, mixed-quantization presets, and speculative serving defaults are actively evolving across `0.x` releases. See [README.md](../README.md) and [BENCHMARKS.md](BENCHMARKS.md) for current `v0.7.0` evaluation results and methodology caveats.

Chamfer pairs its deterministic Rust harness (`<= 85`-word zero-tool-schema prompts, Tree-sitter + Personalized PageRank `RepoMap`, `< 5 ms` AST probes, and OS kernel-sandboxed unit-test verification) with **generalizable local model-creation pipelines**—covering **sensitivity-protected `mixed_3_4` quantization (`14B` in `16 GB` RAM)**, **multi-architecture QLoRA + ORPO post-training**, **speculative `GEMV → GEMM` decoding + $O(1)$ LCP prefix caching (`~2×` decode speedup)**, and **offline self-distillation (`chamfer-dreamd` Pass 4)**.

Every dataset builder, mixed-precision quantizer, multi-architecture QLoRA+ORPO trainer, LoRA fuser, and speculative `GEMM` server works out-of-the-box with **any compatible Hugging Face or local MLX base model** (`Qwen2.5`, `Qwen3`, `Qwen3.5`, `Llama-3.1/3.2/3.3`, `Gemma-3/4`, `Mistral`, `Phi-4`, `StarCoder2`, `DeepSeek-Coder-V2`) on a **single `16 GB` Apple Silicon Mac (`0` swap)** or any external CUDA GPU workstation.

---

## 1. Published Hugging Face Artifacts (`Apache-2.0`)

| Artifact | Hugging Face Repository | Size | Role & When to Use |
| :--- | :--- | :---: | :--- |
| **`4B` Pure-GQA Turbo Personal Assistant** *(★ Default Fast Assistant for `8–16 GB` Macs)* | [`Feleir/chamfer-assistant-4b-turbo`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo) *(BF16: [`4b-turbo-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo-bf16))* | `2.11 GiB` | Full-param BF16 SFT+ORPO (`Qwen3-4B-Instruct-2507`, pure O(1)-trimmable GQA) → fresh 4-bit MLX (`30.76 tok/s` plain → **`65–68 tok/s` tool calls / `53–55 tok/s` inbox synthesis w/ EAGLE-3**, **`8.67×` cached Turn-2 `2.46s`**, **`2.79×` faster E2E than `4B v2`**, **#1 `73.3%` `When2Call-Hard`**, **`15/16` (`16/16` factual) Hard Workflows**, `0` unauth writes, `100%` injection defense). |
| **`4B` Turbo EAGLE-3 Draft Head** *(Auto-paired 1-layer 4-bit MLX self-speculative head)* | [`Feleir/chamfer-assistant-4b-turbo-eagle3`](https://huggingface.co/Feleir/chamfer-assistant-4b-turbo-eagle3) | `417 MB` BF16 (**`117 MB` 4-bit MLX**) | Custom 1-layer `LlamaForCausalLMEagle3` head trained via 2-stage exact 5-step `TTT` Top-32 Soft-KL (`32k` `100%`-coverage English/Assistant `d2t` shortlist). Delivers **`2.29×–2.68×`** speedup on tool calls (`65–68 tok/s`), **`1.79×–1.99×`** on inbox synthesis (`53–55 tok/s`), and **`0.0%` quality loss** across all 91 Phase-2 Hard tasks (`389.3s` E2E). |
| **`4B` BF16→4-Bit Ultra-Light Personal Assistant** *(`Qwen3.5` Alternative)* | [`Feleir/chamfer-assistant-4b-v2`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2) *(BF16: [`4b-v2-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2-bf16))* | `2.21 GiB` | Full-param BF16 SFT+ORPO (`Qwen3.5-4B`) → fresh 4-bit text-only MLX (`29.97 tok/s`, `66.7%` `When2Call-Hard`, `15/16` Hard WF, `0` unauth writes, `100%` injection defense). |
| **`9B` BF16→4-Bit High-Precision Personal Assistant** *(Phase-1 `When2Call` `82.5%`)* | [`Feleir/chamfer-assistant-9b-v1`](https://huggingface.co/Feleir/chamfer-assistant-9b-v1) *(BF16: [`9b-bf16`](https://huggingface.co/Feleir/chamfer-assistant-9b-bf16))* | `4.69 GiB` | Full-param BF16 SFT+ORPO (`Qwen3.5-9B`, `AdamW8bit`) → fresh 4-bit text-only MLX (`16.23 tok/s`, `82.5%` Phase-1 `When2Call`, `15/16` Hard WF, `0` unauth writes, `100%` injection defense). |
| **Assistant Multi-Hop SFT + ORPO Dataset (`v1`/`v2`/`turbo`)** | [`datasets/Feleir/chamfer-assistant-4b-dataset`](https://huggingface.co/datasets/Feleir/chamfer-assistant-4b-dataset) | `4,376` SFT + `2,856` ORPO (`turbo`) | Benchmark-disjoint (`0` overlap vs `When2Call` test, Phase-1, and Phase-2) multi-hop tool-calling, local-write execution, inline-digest, clarification, and prompt-injection defense dataset. |
| **`14.7B` `mixed_3_4` Sensitivity-Quantized Coder** *(Highest Local Single-Model Capacity on `16 GB`)* | [`Feleir/chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34) | `6.41 GiB` | Sensitivity-protected `mixed_3_4` (`group_size=64`) 14.7B coder running in **`7.24 GB` Metal RAM** co-resident with [`mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit) (`20.32 tok/s` agg. [`2.01×`]; `23.43` `W1` [`2.09×`], `18.81` `W3` [`2.26×`], `2/3` exact greedy matches, `0` OOM up to `11.3k` tok; `16.7%` first-shot `Aider Polyglot`, `36.0%` TDD-in-repo `BigCodeBench-Hard` in `-28.6%` fewer tokens; `48.0%` [`12/25`] post-hoc oracle union with `7B-v1`). |
| **`7.6B` Self-Architect QLoRA+ORPO Specialist** *(Best Local Safe-Rust Compile/Step Progress & `7B` Speed)* | [`Feleir/chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1) | `3.99 GiB` | Fused 4-bit code-native `7.6B` specialist (`0 ms` LoRA overhead; same quantized topology as stock `7B` timed at `35.32 tok/s` agg. / `40.57` peak in `4.72 GB` Metal RAM with `--speculative`). Lifted `CRUST-Bench` `libbeaufort` module steps from `0/4 → 2/4` (`1/4` compile, `0/4` full-repo test pass), `36.0%` TDD-in-repo `BigCodeBench-Hard` (`8/9` Ruff-clean), and passed the 4-file TypeScript scaffolding check (`104` LOC in `42.9s`, `0` unclosed fences). |
| **`7.6B` Self-Architect LoRA Adapter** | [`Feleir/chamfer-qwen2.5-coder-7b-lora`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-lora) | `19.6 MB` | `bf16` rank-8 top-12-layer MLX QLoRA+ORPO adapter over [`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit) (`0.6784 → 0.1382` ORPO loss [`-79.6%`], `0.00000` nats clamped NLL anchor regression, `7.620 GB` peak training RAM). |
| **Dual-Mode `<think>` Fused `4B` Model** *(Lightest `2.21 GB` Tier-0 Reasoner)* | [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) | `2.21 GB` | Vision-stripped (`-645 MB`, `Model route: LLM`) 4-bit MLX checkpoint with `reasoner-lora` fused in (`0 ms` adapter overhead). `40.0%` TDD-in-repo `BigCodeBench-Hard`, `+33.3%` Dream A/B, and Tier-0 of `--routing-policy hybrid` (`48.0%` BCB [`7/25` local], `83.3%` Polyglot [`0/6` local], `33.3%` SWE-bench [`0/6` local]). |
| **Zero-Think Turn-0 Patch Fused `4B` Model** | [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1) | `2.21 GB` | Vision-stripped 4-bit MLX checkpoint optimized strictly for ultra-fast, zero-thinking Turn-0 `SEARCH/REPLACE` edits (`-25.6%` faster Turn-0 wall time, `16.7%` standalone `4B` Aider Polyglot). |
| **Dual-Mode `<think>` `4B` LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over [`mlx-community/Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) (`0.5414 → 0.1320` ORPO loss [`-75.6%`], `0.00000` nats clamped NLL anchor regression, `6.001 GB` peak training RAM). |
| **Zero-Think Patch `4B` LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over [`mlx-community/Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) (`0.2321 → 0.1444` ORPO loss [`-37.8%`], `0.00000` nats clamped NLL anchor regression, `5.570 GB` peak training RAM). |
| **Verified Contrastive SFT + ORPO Dataset (`v1`–`v3`)** | [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) | `180` pairs × `3` variants + `6` anchors | `chamfer_coder7b_architect_orpo_v3.jsonl` (`TARGET/CAUSE/CHANGE` Self-Architect blueprints), `chamfer_reasoner_orpo_v2.jsonl`, `chamfer_patch_orpo_v1.jsonl`, and `lora_anchor_replay.jsonl` (`6` anchor tasks) — `100%` `rustc --test` / `unittest` verified with **`0` benchmark leakage**. |

### Quickstart: Running Published Models in Chamfer

Chamfer automatically resolves short aliases (`chamfer-qwen2.5-coder-7b-v1`, `chamfer-qwen2.5-coder-14b-mixed34`, `chamfer-qwen3.5-4b-reasoner-v1`, `chamfer-qwen3.5-4b-patch-v1`)—or **any custom model you save under `~/.cache/chamfer/fused/<your-alias>`**—locally if present, or downloads directly from `Feleir/...` on Hugging Face Hub:

```bash
# 1. Fast 7.6B Self-Architect specialist at 35.3–40.6 tok/s (2.04x GEMV->GEMM speculative decoding, 4.72 GB Metal RAM)
chamfer vllm start chamfer-qwen2.5-coder-7b-v1 --speculative
chamfer --model vllm/chamfer-qwen2.5-coder-7b-v1

# 2. 14.7B mixed_3_4 specialist on a 16 GB Mac at 20.3–23.4 tok/s (7.24 GB Metal RAM, faster than stock 7B GEMV!)
chamfer vllm start chamfer-qwen2.5-coder-14b-mixed34 --speculative
chamfer --model vllm/chamfer-qwen2.5-coder-14b-mixed34

# 3. Lightest 2.21 GB Qwen3.5-4B reasoner (~3.6 GB active Metal RAM with Q8 KV cache + bge-small embedder)
chamfer --model vllm/chamfer-qwen3.5-4b-reasoner-v1

# 4. Verification-Gated Hybrid Routing ($0.00 Turn 0 locally -> bursts to cloud ONLY on UT failure)
chamfer --routing-policy hybrid \
  --hybrid-model gemini/gemini-3.1-flash-lite \
  --model vllm/chamfer-qwen3.5-4b-reasoner-v1
```

---

## 2. Two-Tier Post-Training Architecture

Chamfer separates weight adaptation into two complementary tiers so general harness coding discipline never tangles with private repository conventions:

1. **Tier A — Open-Source Base Harness Coding Specialists (`Feleir/chamfer-qwen2.5-coder-{7b,14b}-*` & `Feleir/chamfer-qwen3.5-4b-*`):**
   - Teaches small `4B–14B` local models Chamfer's exact production prompt/output contract: emitting zero-prose `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` patches over AST-elided `# ... [elided unchanged lines Lx-Ly] ...` file slices, issuing `NEED_CONTEXT:` / `READ_SYMBOL:` / `GREP_SYMBOL:` probes when symbols are elided, preserving public signatures on C-to-Safe-Rust (`#[forbid(unsafe_code)]`) migrations, and writing concise root-cause `<think>...</think>` repairs from distilled `rustc` / `pytest` diagnostics.
   - Trained strictly on synthetically authored, compiler/unittest-verified contrastive pairs (`eval/build_chamfer_ft_dataset.py`) audited against a strict benchmark-disjoint blacklist (`0` overlap with `BigCodeBench`, `SWE-bench`, `Aider Polyglot`, `CRUST-Bench`, `HumanEval`, or `MBPP`).

2. **Tier B — Repository-Local Self-Improvement & Teacher→Student ORPO Flywheel (`chamfer-dreamd` Pass 4):**
   - Runs offline on your machine (`crates/chamfer-dream/src/lora.rs`) once a repository accumulates `>= 60` verified green episodes or `>= 30` contrastive pairs (or on demand via `chamfer dream train-lora --model <base-model> --alias <alias>`).
   - Harvests three **verifiable contrastive `(chosen, rejected)` signals** directly from Chamfer's SQLite WAL + Zstd ledger without human annotation effort:
     - **Turn-1 Rescue Distillation (Automatic Teacher→Student Flywheel):** Whenever Turn 0 (`4B` student) fails kernel-sandboxed compilation/tests and Turn `>= 1` (local `7B`/`9B`, `Architect-Scribe` blueprint, or `--routing-policy hybrid` cloud burst) succeeds, `export_verifiable_training_dataset` pairs `chosen = verified_rescue_patch` (re-anchored cleanly against `git show <base_commit>:<path>`) against `rejected = failed_turn0_output` (`LedgerStore::get_first_failed_turn_content`).
     - **Per-Hunk TUI Staging (`[Space]`):** When a developer unchecks unwanted diff hunks in Chamfer's TUI before pressing `[a]` to apply, the staged subset becomes `chosen` and the full raw output becomes `rejected`.
     - **Implicit Human Post-Edit Capture:** Post-apply edits made by the developer on the same lines are synthesized into canonical `base → human_final` `chosen` patches paired against `agent_diff` as `rejected`.
   - **Context Distillation (Rule Graduation):** High-utility `DreamRule`s (`applied >= 5` times with high positive attribution) are omitted from the student prompt $x_0$ during Tier-B training so the adapter internalizes the rule into weights at **`0` runtime prompt tokens**.

---

## 3. Systems & Post-Training Engineering on `16 GB` Apple Silicon

Stock `mlx_lm.lora` cannot train `Qwen3.5` with `T = 2048–4096` context + contrastive preference pairs on a `16 GB` MacBook without hitting `13.85+ GB` unified-memory swap thrashing and `~80s/step` unrolled Python recurrence overhead. Chamfer's embedded trainer (`presets/chamfer_mlx_tuner.py`) introduces five targeted optimizations:

### 3.1 `44×` Faster Native Metal SIMD `GatedDeltaNet` Routing (`5.57–6.00 GB` Peak RAM)
- `Qwen3.5` alternates standard grouped-query self-attention layers with `GatedDeltaNet` linear-attention recurrence layers (`3:1` hybrid ratio). During standard autodiff, `mlx_lm` falls back from its compiled Metal kernel (`use_kernel=True`) to an unrolled Python token loop (`for t in range(T)`), exploding compute time and activation memory.
- `install_chunked_gated_delta_checkpoint()` detaches the recurrent state scan via `mx.stop_gradient` so it executes on MLX's **`O(1)`-memory native Metal SIMD kernel** (`use_kernel=True`) while training exact gradients through all residual streams, `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_z, out_proj}`, and `mlp.{gate,up,down}_proj` across the top `12–16` layers (`SAFE_QWEN35_LORA_KEYS`).
- Frozen bottom layers stay in `.eval()` and execute inside `forward_frozen_prefix()` **outside the autodiff tape**, immediately freeing prefix activations before differentiating the active top layers.

### 3.2 `512`-Token Chunked `248,320`-Vocab Cross-Entropy & Scalar Chain-Rule Sequential ORPO
- Materializing float32 logits over Qwen 3.5's `248,320`-token vocabulary across a `4,096`-token sequence consumes `~4.0 GB` for a single tensor. `active_tail_nll()` slices hidden states strictly to unmasked assistant tokens (`h[:, -y_ans.shape[1]:, :]`) *before* `lm_head` and evaluates cross-entropy in `512`-token chunks (`<= 0.5 GB` peak).
- Reference-free **Odds Ratio Preference Optimization (ORPO)** avoids holding a second `2.2 GB` frozen reference model in Metal RAM:
  $$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{NLL}}(y^+) - \lambda \log \sigma\!\left(\log \frac{P_\theta(y^+|x)}{1 - P_\theta(y^+|x)} - \log \frac{P_\theta(y^-|x)}{1 - P_\theta(y^-|x)}\right)$$
- Rather than concatenating `chosen` ($y^+$) and `rejected` ($y^-$) into a `batch=2` forward pass (which doubles activation memory), `chamfer_mlx_tuner.py` computes `(u, ∂u/∂θ)` on `chosen`, frees its graph, computes `(v, ∂v/∂θ)` on `rejected`, and combines exact parameter gradients via the two-scalar multivariable chain rule `(∂L/∂u)·(∂u/∂θ) + (∂L/∂v)·(∂v/∂θ)`.

### 3.3 Critical Qwen 3.5 Hybrid `<think>` Chat-Template Prompt-Masking Invariant
Qwen 3.5's Jinja `chat_template` pre-inserts `<think>\n\n</think>\n\n` into assistant turns whenever `enable_thinking` is left at its default `True`, **even if the training target `response_text` contains only code**.

- **Failure Mode (`patch-v1` Ablation):** If prompt length `p_len` is tokenized with `add_generation_prompt=True` (`...<|im_start|>assistant\n<think>\n`) while full text is tokenized with a code-only response (`...<|im_start|>assistant\n<think>\n\n</think>\n\n...`), the closing `\n</think>\n\n` tokens fall **inside the unmasked training loss (`loss_mask = 1`)**. The adapter learns to immediately close `</think>` (`0` reasoning tokens) even when Chamfer explicitly requests Turn-1 `<think>` reasoning on a failing unit test!
- **Fix (`encode_pair` in `presets/chamfer_mlx_tuner.py`):**
  1. When a training row's `chosen` response has **no** `<think>...</think>` block (`70` fast Turn-0 surgical patch rows in `chamfer_reasoner_orpo_v2.jsonl`), `encode_pair` passes `enable_thinking=False` to **both** prompt and full-sequence `apply_chat_template` calls—keeping `<think>\n\n</think>\n\n` 100% inside the masked prompt (`loss_mask = 0`).
  2. For non-thinking Qwen3 Instruct checkpoints whose Jinja `chat_template` omits `<think>` on `add_generation_prompt=True` yet still prepends a phantom `<think>\n\n</think>\n\n` on `add_generation_prompt=False` (e.g. `Qwen3-30B-A3B-Instruct-2507`), `encode_pair` automatically strips the phantom prefix so training targets match inference bit-for-bit without injecting spurious special-token loss into `<tool_call>`.
  3. For Turn-1 compiler/unittest repair, C-to-Safe-Rust migration, and multi-rule composition rows (`110` rows in `chamfer_reasoner_orpo_v2.jsonl`), `chosen` includes a concise `2–4` sentence root-cause `<think>...</think>` trace prior to the patch.

#### Empirical Ablation on `16 GB` Apple M2 (`eval/results/chamfer_qwen35_4b_*_train_receipt.json`)

| Metric | Stock `Qwen3.5-4B-MLX-4bit` | `chamfer-qwen3.5-4b-patch-v1` *(Zero-Think ORPO)* | `chamfer-qwen3.5-4b-reasoner-v1` *(`<think>`-Preserved ORPO)* |
| :--- | :---: | :---: | :---: |
| **ORPO Loss (`Initial 20 → Final 20`)** | — | `0.2321 → 0.1444` (`-37.8%`) | **`0.5414 → 0.1320` (`-75.6%`)** |
| **Peak Metal RAM (`16 GB` M2)** | — | **`5.570 GB`** (`0` swap) | **`6.001 GB`** (`0` swap) |
| **Clamped Anchor NLL Regression (`<= 0.15` gate, `6` anchors)** | `0.0` | **`0.00000` nats** | **`0.00000` nats** |
| **Max Relative Frobenius Norm (`<= 0.08` gate)** | `0.0` | `0.02281` | `0.02311` |
| **Aider Polyglot (`6` Py+Rust tasks)** | `0.0%` (`883s`) | **`16.7%` (`1/6`, `657s`, `-25.6%` faster)** | `0.0%` (`898s`) |
| **BigCodeBench-Hard (`25` multi-lib tasks)** | `44.0%` (`11/25`) | `24.0%` (`6/25`, `0` `<think>` tok) | **`40.0%` (`10/25`, `+16.0 pts`, `-42.3%` eff. tok/solved vs `patch-v1`)** |
| **Offline Dreaming A/B (`H1..H3` held-out)** | `+33.3%` | `0.0%` (`0` `<think>` tok) | **`+33.3%` (`0% → 33.3%` first-shot in `17.0s`)** |
| **Subagent Autonomy (`5` multi-file repos)** | `100.0%` (`5/5`) | **`100.0%` (`5/5`)** | **`100.0%` (`5/5`)** |

### 3.4 `-645 MB` / `-878 MB` Vision-Tower Stripping & Selective Lossless BF16 LoRA Fusion
Stock `mlx-community/Qwen3.5-{4B,9B}-MLX-4bit` packages ship ~645–878 MB of BF16 `vision_tower.*` tensors and VLM metadata (`vision_config`, `image_token_id`), causing `vllm-mlx` to boot its heavier multimodal `Model route: MLLM` runner. `chamfer_mlx_tuner.py fuse` (and `chamfer vllm optimize`):
1. Fuses ONLY the LoRA-adapted linear modules into **lossless BF16** (`module.fuse(dequantize=True)` + `config["quantization"][path] = False`, `0 ms` runtime adapter latency; opt-in `--requantize-lora` for strict 4-bit). Re-quantizing small trust-region LoRA updates (`~0.0003` RMS) back into 4-bit bins (`~0.015` spacing) destroys `96.6%` of the update (`cosine = 0.034`), whereas selective BF16 fusion preserves **`98.85%` cosine similarity** for only `~+0.14 GiB` on a `30B-A3B` MoE (`18` attention projections).
2. Strips `vision_tower.*` weights and rewrites `Qwen3_5ForConditionalGeneration` → `Qwen3_5ForCausalLM`, shrinking `4B` from **`2.85 GB` → `2.205 GB` (`-22.6%`)** and `9B` from **`5.57 GB` → `4.69 GB`** (`Model route: LLM`).

---

## 4. Step-by-Step Reproducible Fine-Tuning Recipe

### Prerequisites (Apple Silicon `16 GB+`)
Installing `vllm-mlx` automatically provisions `mlx` and `mlx-lm` in `~/.local/share/uv/tools/vllm-mlx`, which Chamfer's `find_mlx_python_binary()` discovers automatically:

```bash
uv tool install vllm-mlx
chamfer doctor
```

### Step 1: Build & Compiler-Verify the Contrastive ORPO Dataset
`eval/build_chamfer_ft_dataset.py` executes `rustc --edition 2021 --test` on every Rust pair (`82` pairs) and `unittest` on every Python pair (`88` pairs), plus `10` `NEED_CONTEXT:` protocol pairs, and runs an automated zero-benchmark-leakage audit before writing JSONL:

```bash
# A) Dual-mode `<think>`-preserved dataset (used for chamfer-qwen3.5-4b-reasoner-v1)
python3 eval/build_chamfer_ft_dataset.py \
  --with-think-traces \
  --out eval/datasets/chamfer_reasoner_orpo_v2.jsonl

# B) Zero-think Turn-0 fast-patch dataset (used for chamfer-qwen3.5-4b-patch-v1)
python3 eval/build_chamfer_ft_dataset.py \
  --out eval/datasets/chamfer_patch_orpo_v1.jsonl
```

*(To export a Tier-B dataset from your own repository's verified coding ledger instead, run: `chamfer dream export-dataset --out /tmp/my_repo_orpo.jsonl`.)*

### Step 2: Run `16 GB`-Safe QLoRA + ORPO Training
Stop any running `vllm-mlx` server first so Metal has full headroom (`chamfer vllm stop`), then launch training:

```bash
chamfer vllm stop

~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py train \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --dataset eval/datasets/chamfer_reasoner_orpo_v2.jsonl \
  --anchor-dataset presets/lora_anchor_replay.jsonl \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen3.5-4b-reasoner-lora \
  --rank 16 \
  --num-layers 12 \
  --scale 2.0 \
  --lr 4e-5 \
  --orpo-lambda 0.18 \
  --max-seq-len 2048 \
  --epochs 1 \
  --iters 180
```

Training enforces two hard **Trust-Region Promotion Gates** before returning exit code `0`:
- **`anchor_kl_nats <= 0.15`:** One-sided clamped NLL regression guard (`mean(max(0.0, NLL_post - NLL_base))`) evaluated over the `6` general coding anchors in [`presets/lora_anchor_replay.jsonl`](../presets/lora_anchor_replay.jsonl) interleaved at `25%` replay ratio (`0.00000` nats regression measured).
- **`max_rel_frobenius_norm <= 0.08`:** Maximum relative weight perturbation $\|\Delta W\|_F / \|W\|_F$ across all adapted projections (`0.02311` measured).

### Step 3: Fuse into a 4-Bit Text-Only MLX Checkpoint (`~4s`)

```bash
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py fuse \
  --model mlx-community/Qwen3.5-4B-MLX-4bit \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen3.5-4b-reasoner-lora \
  --output-dir ~/.cache/chamfer/fused/chamfer-qwen3.5-4b-reasoner-v1

# Test immediately in Chamfer!
chamfer run "Add saturating_sub helper and unit test" --model vllm/chamfer-qwen3.5-4b-reasoner-v1
```

*(Or run the entire Tier-B export → train → trust-region check → 4-bit fuse pipeline in one CLI command via `chamfer dream train-lora --model mlx-community/Qwen3.5-4B-MLX-4bit --alias my-repo-coder-v1`, with instant `< 5s` rollback anytime via `chamfer dream revert`.)*

---

## 5. Adapting Larger Backbones (`7B`–`9B`) & External CUDA GPU Training

### 5.1 Fine-Tuning `Qwen2.5-Coder-7B-Instruct-4bit` (`4.28 GB`) or `Qwen3.5-9B-MLX-4bit` (`4.69 GB` Text-Only) Locally
On `16 GB` Macs, macOS enforces an `~11.0 GB` `iogpu` Metal wired-memory ceiling. Both `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`4.28 GB`) and text-only `mlx-community/Qwen3.5-9B-MLX-4bit` (`4.69 GB`) fit comfortably inside `16 GB` for QLoRA+ORPO training (`~8.1–8.9 GB` peak Metal RAM) by setting `--rank 8 --num-layers 12 --max-seq-len 2048`:

```bash
# Use `chamfer_coder7b_architect_orpo_v3.jsonl` (`--with-architect-blueprints`) to reproduce `Feleir/chamfer-qwen2.5-coder-7b-v1`,
# or `chamfer_patch_orpo_v1.jsonl` for zero-think Turn-0 patching:
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py train \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --dataset eval/datasets/chamfer_coder7b_architect_orpo_v3.jsonl \
  --anchor-dataset presets/lora_anchor_replay.jsonl \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen25-coder-7b-lora \
  --rank 8 --num-layers 12 --lr 3e-5 --orpo-lambda 0.15 --max-seq-len 2048 --iters 180
```

*(Note: `16B` Sparse MoE checkpoints such as `DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` [`8.84 GB`] require `>= 24 GB` Apple Silicon Macs for `>= 3k`-token context and QLoRA training.)*

### 5.2 Training Externally on Linux CUDA GPUs & Importing Back into Chamfer
Because [`Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) uses standard Hugging Face chat-messages JSONL (`prompt_messages`, `chosen`, `rejected`), you can train larger `7B`–`32B` models on external cloud GPUs using `TRL` (`ORPOTrainer`), `Unsloth`, or `Axolotl`, merge the adapter into FP16/BF16, and quantize to 4-bit MLX for local execution:

```bash
# Convert & 4-bit quantize a merged Hugging Face checkpoint into Chamfer's local fused cache
~/.local/share/uv/tools/vllm-mlx/bin/python -m mlx_lm.convert \
  --hf-path <your-org>/<merged-hf-model> \
  -q --q-bits 4 --q-group-size 64 \
  --mlx-path ~/.cache/chamfer/fused/<your-custom-model-name>

chamfer --model vllm/<your-custom-model-name>
```

---

## 6. Using Chamfer's Model-Creation Pipelines with *Any* Other Model

Every mechanism used to build Chamfer's `4B`, `7B`, and `14B` models is fully parameterized and architecture-agnostic so you can create, quantize, fine-tune, fuse, speculatively serve, and evaluate **any** other open-weights model (`Llama-3.1/3.2/3.3`, `Qwen2.5/3/3.5`, `Gemma-3/4`, `Mistral`, `Phi-4`, `StarCoder2`, `DeepSeek-Coder-V2`, etc.).

### 6.1 Universal Multi-Architecture QLoRA + ORPO Fine-Tuning (`chamfer dream train-lora`)
`discover_lora_target_keys()` in [`presets/chamfer_mlx_tuner.py`](../presets/chamfer_mlx_tuner.py) dynamically inspects the loaded model's layers to attach LoRA adapters to every safe attention & FFN projection (`q/k/v/o_proj`, `qkv_proj`, `c_attn/c_proj/c_fc`, `gate/up/down_proj`, `gate_up_proj`, `q_a/q_b/kv_b_proj`, `switch_mlp`, `linear_attn.{in_proj_z,out_proj}`) while automatically freezing recurrent SSM scan gates (`conv1d`, `in_proj_a/b/qkv`) and scalar MoE router gates (`gate`).

```bash
# Step A: Build any of the 3 compiler/UT-verified ORPO dataset variants (or bring your own JSONL!)
python3 eval/build_chamfer_ft_dataset.py --with-architect-blueprints --out /tmp/chamfer_architect_orpo.jsonl
# (Alternative: export directly from your own repository's verified coding episodes):
chamfer dream export-dataset --out /tmp/my_repo_orpo.jsonl

# Step B: Train, verify KL/Frobenius trust-region gates, and fuse ANY base model in one CLI command!
# Example 1: Llama 3.2 / 3.1, Gemma 4, Mistral, Qwen3, or Phi-4
chamfer dream train-lora \
  --model mlx-community/Llama-3.1-8B-Instruct-4bit \
  --dataset /tmp/chamfer_architect_orpo.jsonl \
  --rank 8 --layers 12 --iters 180 \
  --alias my-llama31-8b-chamfer-v1

# Run your newly created model immediately (also auto-listed in `chamfer vllm list` and TUI `/model`!):
chamfer --model vllm/my-llama31-8b-chamfer-v1
```

*(For full hyperparameter control—including `--lr`, `--orpo-lambda`, `--scale`, `--max-seq-len`, `--epochs`, or custom `--lora-keys qkv_proj,o_proj,gate_up_proj,down_proj`—invoke `presets/chamfer_mlx_tuner.py train` followed by `presets/chamfer_mlx_tuner.py fuse --architect-blueprints` directly.)*

### 6.2 Fitting `14B–32B` Models into Smaller Unified Memory via Streaming `mixed_3_4` Quantization
`chamfer vllm quantize-mixed` streams layer-by-layer (`<= 8.35 GB` peak RAM for `14.7B`, dequantizing at most one layer at a time) from **either** a 4-bit MLX checkpoint or an unquantized BF16/FP16 Hugging Face checkpoint—protecting high-sensitivity boundary blocks, `mlp.down_proj`, `v_proj`/`o_proj`, and `embed_tokens`/`lm_head` at 4–6 bits while packing tolerant interior matrices to 3 bits:

```bash
# Fit ANY 14B model cleanly below macOS's ~11 GB Metal wired-memory ceiling on a 16 GB Mac (~18s):
chamfer vllm quantize-mixed mlx-community/Qwen2.5-Coder-14B-Instruct-4bit \
  --recipe mixed_3_4 \
  --alias my-coder-14b-mixed34

# Works equally on Qwen3-14B, Gemma-3-12B/27B, Phi-4-14B, or 32B models on 24–32 GB Macs:
chamfer vllm quantize-mixed mlx-community/Qwen3-14B-4bit \
  --recipe mixed_3_4 \
  --alias my-qwen3-14b-mixed34
```

### 6.3 Running & Benchmarking Speculative `GEMV → GEMM` Decoding on Any Model
Because single-stream `B=1` autoregressive decoding (`y = W x`) has arithmetic intensity `~3.55 FLOPs/byte` (`20×` below Apple M2's `72 FLOPs/byte` Roofline ridge point), verifying `K + 1 = 6` draft tokens in a single batched Metal `GEMM` sweep (`Y = W X`) costs nearly the same latency as 1 token (`2/3` exact greedy matches against `B=1` `GEMV`, `1/3` minor floating-point `GEMV`-vs-`GEMM` tie-break) with `O(1)` `KVCache.offset` rewind, `O(1)` Longest-Common-Prefix `ReusablePrefixKVCache` across multi-turn edits, and universal multi-architecture EOS discovery:

```bash
# A) With an explicit (or auto-inferred) same-family small neural drafter (2.01x - 2.26x speedup):
#    Auto-infers: Qwen2.5-Coder -> 0.5B, Qwen2.5 -> 0.5B, Qwen3 -> 0.6B, Llama-3 -> Llama-3.2-1B
chamfer vllm start my-coder-14b-mixed34 --speculative
#    Or pair ANY custom target + drafter explicitly:
chamfer vllm start my-llama31-8b-chamfer-v1 \
  --speculative \
  --draft-model mlx-community/Llama-3.2-1B-Instruct-4bit

# B) Zero-VRAM Suffix-Automaton GEMM mode (`0 MB` extra RAM — works on ANY trimmable-KVCache model
#    even when no small family drafter exists!):
chamfer vllm start my-custom-model --speculative --draft-model none

# C) Benchmark GEMV vs. Suffix GEMM vs. Neural Draft GEMM vs. Hybrid GEMM on your hardware:
chamfer vllm bench-speculative my-coder-14b-mixed34 \
  --draft-model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit \
  --out eval/results/my_speculative_bench.json

# D) Run the standalone CPU-only C / ARM64 NEON packed multi-weight matmul microbenchmark
#    (Kronecker 2x4-bit in u32, Bit-Plane AND+POPCNT, ARM NEON SDOT, synthetic 2-bit T-MAC LUT; not in MLX GPU):
python3 eval/bench_packed_swar_lut_matmul.py
```

### 6.4 Evaluating & Publishing Your Custom Model

```bash
# 1. Evaluate your custom model across Chamfer's zero-tamper coding benchmarks:
CHAMFER_DISABLE_AUTO_DREAM=1 chamfer bench polyglot --model vllm/<your-alias> --languages rust,python --limit-per-lang 3
CHAMFER_DISABLE_AUTO_DREAM=1 chamfer bench crust --model vllm/<your-alias> --projects leftpad,CircularBuffer,bitset,libbeaufort
CHAMFER_DISABLE_AUTO_DREAM=1 eval/.venv/bin/python eval/run_bigcodebench_hard.py --model-tag vllm/<your-alias> --limit 25 --ab-limit 0 --use-exec

# 2. Generate a standardized Apache-2.0 README.md model card & upload to Hugging Face Hub:
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py package-tier-a \
  --base-model <source-hf-model> \
  --adapter-dir <your-adapter-dir> \
  --repo-id <your-hf-username>/<your-adapter-repo>

~/.local/share/uv/tools/vllm-mlx/bin/hf auth login
~/.local/share/uv/tools/vllm-mlx/bin/hf upload \
  <your-hf-username>/<your-fused-model-repo> \
  ~/.cache/chamfer/fused/<your-alias> .
```

### 6.5 Experimental: Shrinking `35B`-Class Sparse MoEs (`Qwen4-35B-A3B`) for `16 GB` Macs

[`presets/chamfer_qwen4_surgeon.py`](../presets/chamfer_qwen4_surgeon.py) implements an end-to-end architectural surgery pipeline that compresses the `29.12 GiB` [`mlx-community/Qwen4-35B-A3B-4bit-text`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text) (`256` experts, `10.74 GiB` Layer-1 `PLE` n-gram table, `30` `GatedDeltaNet` + `10` full-attention layers) down to **`8.06 GB` active Metal RAM** on a `16 GB` Apple M2 (`16.7–22.5 tok/s` flat up to `9,065` context tokens, `0` OOMs). Full benchmark numbers and caveats are documented in [docs/BENCHMARKS.md §2.7](BENCHMARKS.md#27-experimental-architectural-surgery-qwen4-35b-a3b-2912--806-gb--p0p1-simplifier-checks).

> [!IMPORTANT]
> **Disk Space & Isolated Venv Requirement:** Running the full surgery requires `~49 GiB` of temporary SSD space (`29.1 GiB` source checkpoint + `10.73 GiB` packed `PLE` file + `8.04 GiB` pruned `k128-mixed34` export; after surgery you can delete `qwen4-src` to keep only `18.77 GiB`). Because `qwen4_exp` requires `mlx-lm` `main` (`>= 0.32.3.dev`) while `vllm-mlx 0.7.0` pins `mlx-lm < 0.32.0`, install into an isolated `uv` virtualenv so your standard `chamfer vllm` environment stays untouched.

```bash
# 1. Create an isolated Python venv with `mlx-lm` main (supports `model_type: "qwen4_exp"`)
uv venv ~/.cache/chamfer/qwen4-venv --python 3.12
uv pip install --python ~/.cache/chamfer/qwen4-venv/bin/python \
  "git+https://github.com/ml-explore/mlx-lm.git" huggingface_hub safetensors numpy

# 2. Download stock 4-bit text-only Qwen4-35B-A3B (~29.12 GiB)
~/.cache/chamfer/qwen4-venv/bin/python -c '
import os
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/Qwen4-35B-A3B-4bit-text", local_dir=os.path.expanduser("~/.cache/chamfer/qwen4-src"))
'

# 3. Layer-by-layer streaming REAP profiling (~4.5 min, 4.76 GB peak Metal RAM)
#    + stream-export pruned K=128 3-bit-expert / 4-bit-backbone checkpoint (8.04 GiB, 95.10% REAP retained)
~/.cache/chamfer/qwen4-venv/bin/python presets/chamfer_qwen4_surgeon.py profile-and-prune \
  --src ~/.cache/chamfer/qwen4-src \
  --seq-len 384 --num-seqs 44 --micro-batch 4 \
  --profile-out ~/.cache/chamfer/qwen4_reap_chat_code_profile.json \
  --exports 128:3:~/.cache/chamfer/fused/chamfer-qwen4-coder-k128-mixed34

# 4. Pack the 10.74 GiB Layer-1 PLE table into a single 72B-interleaved file (10.73 GiB)
#    so FastPreadNGramEmbedding can read it with F_NOCACHE (0.00 GB GPU RAM, 0.00 GB macOS UBC bloat)
~/.cache/chamfer/qwen4-venv/bin/python presets/chamfer_qwen4_surgeon.py pack-ple \
  --src ~/.cache/chamfer/qwen4-src \
  --out ~/.cache/chamfer/ple_interleaved_4bit.bin

# 5. (Optional) Verify context scaling (256 -> 4096 tok) and coding throughput
~/.cache/chamfer/qwen4-venv/bin/python presets/chamfer_qwen4_surgeon.py bench \
  --model ~/.cache/chamfer/fused/chamfer-qwen4-coder-k128-mixed34 \
  --mmap-ple ~/.cache/chamfer/ple_interleaved_4bit.bin \
  --out eval/results/my_qwen4_bench.json

# 6. Serve on OpenAI-compatible localhost:8000 (auto-applies 512-tok </think> cap + FastPread F_NOCACHE)
~/.cache/chamfer/qwen4-venv/bin/python presets/chamfer_qwen4_surgeon.py serve \
  --model ~/.cache/chamfer/fused/chamfer-qwen4-coder-k128-mixed34 \
  --mmap-ple ~/.cache/chamfer/ple_interleaved_4bit.bin \
  --served-model-name mlx-community/Qwen4-35B-A3B-4bit-text \
  --port 8000

# 7. In a second terminal: run the 5-task Fast Dev Cycle (4/5 = 80.0% P@1) and held-out Aider Polyglot
python3 eval/run_qwen4_fast_eval.py \
  --model vllm/mlx-community/Qwen4-35B-A3B-4bit-text \
  --out eval/results/my_fast_eval_qwen4.json

CHAMFER_DISABLE_AUTO_DREAM=1 ./target/release/chamfer bench polyglot \
  --model vllm/mlx-community/Qwen4-35B-A3B-4bit-text \
  --languages rust,python --limit-per-lang 3 --max-retries 1 \
  --json-out eval/results/my_polyglot_qwen4.json

# 8. Optional cloud-GPU healing (fixes zero-shot think=False EOS rambling; ~45s/step on M2,
#    so 500-1000 steps are best run on an A100/H100 or >= 48 GB Mac Studio):
~/.cache/chamfer/qwen4-venv/bin/python presets/chamfer_qwen4_surgeon.py heal-lora \
  --model ~/.cache/chamfer/fused/chamfer-qwen4-coder-k128-mixed34 \
  --mmap-ple ~/.cache/chamfer/ple_interleaved_4bit.bin \
  --dataset eval/datasets/chamfer_coder7b_architect_orpo_v3.jsonl \
  --output-dir ~/.cache/chamfer/fused/chamfer-qwen4-coder-k128-healed \
  --rank 8 --num-layers 8 --router-layers 8 --iters 500
```

### 6.6 Production `30.5B` MoE Compression (`Qwen3-Coder-30B-A3B` & `Qwen3-30B-A3B-Instruct-2507` → `7.46 GiB`, Zero `PLE`)

Unlike `Qwen4-35B-A3B`, **`qwen3_moe`** models (`Qwen3-Coder-30B-A3B-Instruct` and `Qwen3-30B-A3B-Instruct-2507`) have **no `10.74 GiB` `PLE` table**, use a `151,936` vocab, and load natively inside standard `vllm-mlx` / `mlx-lm` with zero custom runtime. [`presets/chamfer_moe_surgeon.py`](../presets/chamfer_moe_surgeon.py) reproduces both [`Feleir/chamfer-qwen3-coder-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-qwen3-coder-30b-k64-v1) (Chamfer Coder `16 GB+` default) and `chamfer-assistant-30b-k64-healed` (Chamfer Agent Phase 1) directly from lossless `8-bit` weights in **~13 minutes** on a `16 GB` Mac:

```bash
# 1. Build benchmark-disjoint public datasets (Coding: commitpackft + Magicoder-OSS; Agent: When2Call + APIGen-MT + Hermes-FC)
python3 eval/build_open_coding_dataset.py
python3 eval/build_agent_tool_dataset.py

# 2. Download lossless 8-bit source (reclaim ~30.2 GiB right after export!)
~/.local/share/uv/tools/vllm-mlx/bin/python -c '
import os
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit", local_dir=os.path.expanduser("~/.cache/chamfer/qwen3-coder-30b-8bit-src"))
'

# 3. Control-Token-Weighted Sequential REAP (<= 5.06 GB peak RAM, ~3.5 min) + zero-double-quant `down4_m34` export (7.46 GiB)
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_moe_surgeon.py profile-and-prune \
  --src ~/.cache/chamfer/qwen3-coder-30b-8bit-src \
  --calib-jsonl ~/.cache/chamfer/open_coding_calib_v1.jsonl \
  --seq-len 384 --num-seqs 64 --micro-batch 4 \
  --control-boost 8.0 --sequential-k 72 \
  --profile-out ~/.cache/chamfer/qwen3_coder_30b_reap_profile.json \
  --exports 64:down4_m34:~/.cache/chamfer/fused/chamfer-qwen3-coder-30b-k64-down4

rm -rf ~/.cache/chamfer/qwen3-coder-30b-8bit-src

# 4. 80-step on-device QLoRA+ORPO healing (~8 min, 9.66 GB peak RAM, 0.00000 anchor KL) & fusion
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py train \
  --model ~/.cache/chamfer/fused/chamfer-qwen3-coder-30b-k64-down4 \
  --dataset ~/.cache/chamfer/open_coding_orpo_v1.jsonl \
  --anchor-dataset presets/lora_anchor_replay.jsonl \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen3-coder-30b-k64-heal-lora \
  --lora-keys self_attn.q_proj,self_attn.v_proj,self_attn.o_proj \
  --rank 8 --num-layers 6 --scale 2.0 --lr 2.0e-5 --orpo-lambda 0.15 --max-seq-len 1024 --iters 80

~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py fuse \
  --model ~/.cache/chamfer/fused/chamfer-qwen3-coder-30b-k64-down4 \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen3-coder-30b-k64-heal-lora \
  --output-dir ~/.cache/chamfer/fused/chamfer-qwen3-coder-30b-k64-v1

# 5. Serve with zero-VRAM Suffix GEMM (auto-selected on sparse MoEs — 32–51 tok/s, 0 MB draft RAM!)
chamfer vllm start chamfer-qwen3-coder-30b-k64-v1 --speculative
```

*(For Chamfer Agent Phase 1, swap the source to `mlx-community/Qwen3-30B-A3B-Instruct-2507-8bit`, use `agent_tool_calib_v1.jsonl` / `agent_tool_orpo_v1.jsonl` / `agent_anchor_replay.jsonl`, and evaluate via `python3 eval/run_agent_phase1_eval.py`.)*

### 6.7 Full-Parameter Cloud BF16 SFT + ORPO → Fresh 4-Bit MLX Conversion (`Qwen3.5-4B` & `Qwen3.5-9B`, `~$1.60–$2.60`/Run)

As shown in [docs/BENCHMARKS.md §2.11](BENCHMARKS.md#211-dense-qwen35-4b--qwen35-9b-assistant-post-training-study-local-4-bit-lora-vs-cloud-bf16-full-parameter-sft--orpo--fresh-4-bit-mlx), local 4-bit LoRA on dense `Qwen3.5` models suffers either `96.7%` weight-delta erasure on 4-bit re-quantization (`cosine = 0.0328`) or `+2.05 GiB` / `-28%` decode slowdown on selective BF16 fusion. Training **full-parameter BF16** on a single cloud `A100 80GB` (`~46 min` for `4B`, `~75 min` for `9B`) and quantizing **fresh from BF16 to 4-bit MLX** eliminates both problems while keeping exact stock size (`2.205 GiB` `4B` @ `29.97 tok/s`; `4.692 GiB` `9B` @ `16.23 tok/s`).

- **Published `v1`/`v2` Benchmark-Disjoint Dataset:** [`datasets/Feleir/chamfer-assistant-4b-dataset`](https://huggingface.co/datasets/Feleir/chamfer-assistant-4b-dataset) (`3,756` SFT + `2,136` ORPO rows in `v2`, including `300` multi-hop `search_first` / `chain_without_narrating` trajectories).
- **Published Ready-to-Run 4-Bit MLX Checkpoints:** [`Feleir/chamfer-assistant-4b-v2`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2) (`2.21 GiB`, `29.97 tok/s`, auto-resolved by `vllm/chamfer-assistant-4b-v2`) and [`Feleir/chamfer-assistant-9b-v1`](https://huggingface.co/Feleir/chamfer-assistant-9b-v1) (`4.69 GiB`, `16.23 tok/s`, auto-resolved by `vllm/chamfer-assistant-9b-v1`).
- **Published Full-Parameter BF16 Checkpoints:** [`Feleir/chamfer-assistant-4b-v2-bf16`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2-bf16) (`4.21B`, `45.9 min`, `40.91 GB` VRAM, ORPO margin `+5.69`) and [`Feleir/chamfer-assistant-9b-bf16`](https://huggingface.co/Feleir/chamfer-assistant-9b-bf16) (`8.95B`, `74.5 min`, `55.57 GB` VRAM w/ `AdamW8bit`, ORPO margin `+5.89`).

```bash
# 1. Build the strictly benchmark-disjoint v2 Assistant dataset locally (0 overlap vs When2Call / Phase-1 eval)
python3 eval/build_chamfer_assistant_4b_dataset.py --out-dir /tmp/chamfer-assistant-v2-ds

# 2. On an A100/H100 80GB pod (CUDA 12.x): install flash-linear-attention (Triton chunk_gated_delta_rule, >15x faster)
#    and run full-parameter BF16 SFT -> ORPO -> smoke test -> Hugging Face upload:
export HF_TOKEN="<your-write-token>"
export BASE_MODEL="Qwen/Qwen3.5-4B"          # or "Qwen/Qwen3.5-9B" (uses --micro-batch 2 --optim-8bit)
export HF_DATASET_REPO="Feleir/chamfer-assistant-4b-dataset"
export HF_OUTPUT_REPO="<your-org>/chamfer-assistant-4b-v2-bf16"
bash presets/runpod_launch_4b_assistant.sh

# 3. Back on Apple Silicon (16 GB+): download BF16 to /tmp (avoids orphaned HF hub blobs),
#    quantize fresh to 4-bit MLX, strip unused vision tower, and benchmark:
MLX_PY=~/.local/share/uv/tools/vllm-mlx/bin/python
$MLX_PY -c "from huggingface_hub import snapshot_download; snapshot_download('Feleir/chamfer-assistant-4b-v2-bf16', local_dir='/tmp/chamfer-4b-v2-bf16')"
$MLX_PY -m mlx_lm convert --hf-path /tmp/chamfer-4b-v2-bf16 -q --q-bits 4 --q-group-size 64 --mlx-path /tmp/chamfer-4b-v2-raw
rm -rf /tmp/chamfer-4b-v2-bf16
$MLX_PY presets/chamfer_mlx_tuner.py fuse --model /tmp/chamfer-4b-v2-raw --output-dir ~/.cache/chamfer/fused/chamfer-assistant-4b-v2
rm -rf /tmp/chamfer-4b-v2-raw
```

### 6.8 Zero-Bloat Unfused Runtime Personal Dream LoRA (`--adapter-path`) & M2 Architecture Spec

For **on-device Personal Dreaming** on `16 GB` Macs, fusing a small rank-8 adapter into 4-bit weights destroys `96.7%` of the update (`cosine = 0.0328`), while selective BF16 fusion bloats `Qwen3.5-9B` by `+2.05 GiB` (`-27.9%` speed). Serving the rank-8 attention adapter **unfused at runtime** (`presets/chamfer_mlx_speculative.py serve --adapter-path <dir>` or `CHAMFER_MLX_ADAPTER_PATH=<dir>`) achieves **`1.0000` weight-delta cosine survival**, **`3.12–3.59 MB` footprint** (`571×` smaller than BF16 fusion), **`0%–4.8%` decode overhead**, and instant 1-click toggle/revert ([`eval/bench_unfused_lora_mlx.py`](../eval/bench_unfused_lora_mlx.py), [docs/BENCHMARKS.md §2.12](BENCHMARKS.md#212-0-free-levers-validation-sprint-levers-1-2-3-and-5--phase-2-hard-evaluation-16-gb-apple-m2)).

### 6.9 Track 2 Lesson: The 4-Bit Quantization Dead-Zone Law for Low-LR RLVR/GRPO & `Qwen3.5` `eos_token_id`

Our Track 2 `4B v3` & `4B v3.1` study ([`eval/build_chamfer_assistant_v3_rlvr.py`](../eval/build_chamfer_assistant_v3_rlvr.py), [`presets/train_runpod_qwen35_grpo_qat.py`](../presets/train_runpod_qwen35_grpo_qat.py), [docs/BENCHMARKS.md §2.13](BENCHMARKS.md#213-track-2-study-4b-v3--4b-v31-the-4-bit-quantization-dead-zone-law-for-low-lr-rlvrgrpo--qwen35-stop-token-fix)) established two strict engineering rules for `Qwen3.5` 4-bit MLX models:

1. **Low-LR KL-anchored BF16 GRPO gets erased by 4-bit quantization (`99.518%–99.998%` identical packed `uint32` words):** Because `lr = 2e-6 – 4e-6` over `80–220` updates moves weights by `~1e-4` to `5e-4` — `8×–35×` below the 4-bit affine half-bin threshold (`±0.00375`) — fresh 4-bit MLX conversion rounds the checkpoint straight back onto `4B v2`. To make RLVR/GRPO updates survive at 4-bit inference, either **(a)** train RLVR/GRPO as a **`3.12 MB` FP16 LoRA adapter served unfused via `--adapter-path`** (`1.0000` delta survival, zero 4-bit dead zone, trainable on a local RTX 5070 in `$0`!) or **(b)** fold the new data (`inline_digest`, `empty_search_stop`, 3-way `When2Call`) directly into a high-displacement full-param SFT+ORPO run (`lr >= 1.5e-5`, `1,200+` steps).
2. **Always set `"eos_token_id": [248046, 248044]` on `Qwen3.5` MLX exports:** `presets/chamfer_mlx_tuner.py` now writes both `<|im_end|>` (`248046`) and `<|endoftext|>` (`248044`) into `config.json` and `generation_config.json` so `mlx_lm.generate` and `vllm-mlx SimpleEngine` terminate turns cleanly regardless of model alias. `Feleir/chamfer-assistant-4b-v2` and `Feleir/chamfer-assistant-9b-v1` on Hugging Face are patched and remain our verified defaults.

For the full blueprint of an **M2/MLX-native small foundational model** derived from all of our empirical laws (including `EAGLE-3`/`MTP`, `MLA` trimmable KV, `48k` vocab pruning, and QAT), see [docs/M2_FOUNDATIONAL_SLM_ARCHITECTURE.md](M2_FOUNDATIONAL_SLM_ARCHITECTURE.md).
