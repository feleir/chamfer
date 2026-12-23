# Chamfer Model Creation, Mixed Quantization, Speculative `GEMM` & QLoRA + ORPO Guide

Chamfer pairs its deterministic Rust harness (`<= 85`-word zero-tool-schema prompts, Tree-sitter + Personalized PageRank `RepoMap`, `< 5 ms` AST probes, and OS kernel-sandboxed unit-test verification) with **generalizable local model-creation pipelines**—covering **sensitivity-protected `mixed_3_4` quantization (`14B` in `16 GB` RAM)**, **multi-architecture QLoRA + ORPO post-training**, **lossless `GEMV → GEMM` speculative decoding + $O(1)$ LCP prefix caching (`2.01×–2.26×` decode speedup)**, and **offline self-distillation (`chamfer-dreamd` Pass 4)**.

Every dataset builder, mixed-precision quantizer, multi-architecture QLoRA+ORPO trainer, LoRA fuser, and speculative `GEMM` server works out-of-the-box with **any compatible Hugging Face or local MLX base model** (`Qwen2.5`, `Qwen3`, `Qwen3.5`, `Llama-3.1/3.2/3.3`, `Gemma-3/4`, `Mistral`, `Phi-4`, `StarCoder2`, `DeepSeek-Coder-V2`) on a **single `16 GB` Apple Silicon Mac (`0` swap)** or any external CUDA GPU workstation.

---

## 1. Published Hugging Face Artifacts (`Apache-2.0`)

| Artifact | Hugging Face Repository | Size | Role & When to Use |
| :--- | :--- | :---: | :--- |
| **`14.7B` `mixed_3_4` Sensitivity-Quantized Coder** *(Highest Local Single-Model Capacity on `16 GB`)* | [`Feleir/chamfer-qwen2.5-coder-14b-mixed34`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-14b-mixed34) | `6.41 GiB` | Sensitivity-protected `mixed_3_4` (`group_size=64`) 14.7B coder running in **`7.24 GB` Metal RAM** co-resident with its `0.5B` speculative drafter (**`20.3–23.4 tok/s` [`2.01×–2.26×` speedup]**, `0` OOM up to `11.3k` tok; **`16.7%` first-shot `Aider Polyglot`**, **`36.0%` `BigCodeBench-Hard` in `-28.6%` fewer tokens**, **`48.0%` [`12/25`] `$0` local union with `7B-v1`**). |
| **`7.6B` Self-Architect QLoRA+ORPO Specialist** *(Best Local Safe-Rust & `35.3 tok/s` Speed)* | [`Feleir/chamfer-qwen2.5-coder-7b-v1`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-v1) | `3.99 GiB` | Fused 4-bit code-native `7.6B` specialist (`0 ms` LoRA overhead). Decodes at **`35.3–40.6 tok/s` (`2.04×–2.26×` speedup)** in `4.72 GB` Metal RAM with `--speculative`; **doubled `CRUST-Bench` `libbeaufort` unit-tested module solves (`1/4 → 2/4`)**, **`36.0%` `BigCodeBench-Hard` (`8/9` Ruff-clean)**, and generated a **4-module TypeScript shop webapp in `42.9s` (`0` mid-file truncations)**. |
| **`7.6B` Self-Architect LoRA Adapter** | [`Feleir/chamfer-qwen2.5-coder-7b-lora`](https://huggingface.co/Feleir/chamfer-qwen2.5-coder-7b-lora) | `19.6 MB` | `bf16` rank-8 top-12-layer MLX QLoRA+ORPO adapter over `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`0.6784 → 0.1382` ORPO loss [`-79.6%`], `0.00000` anchor KL drift, `7.62 GB` peak training RAM). |
| **Dual-Mode `<think>` Fused `4B` Model** *(Lightest `2.21 GB` Tier-0 Reasoner)* | [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) | `2.21 GB` | Vision-stripped (`-645 MB`, `Model route: LLM`) 4-bit MLX checkpoint with `reasoner-lora` fused in (`0 ms` adapter overhead). **`40.0%` `BigCodeBench-Hard`**, **`+33.3%` Dream A/B**, **`83.3%` Polyglot / `48.0%` BCB-Hard / `33.3%` SWE-bench** as Tier-0 of `--routing-policy hybrid`. |
| **Zero-Think Turn-0 Patch Fused `4B` Model** | [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1) | `2.21 GB` | Vision-stripped 4-bit MLX checkpoint optimized strictly for ultra-fast, zero-thinking Turn-0 `SEARCH/REPLACE` edits (**`-25.6%` faster Turn-0 wall time**, **`16.7%` standalone `4B` Aider Polyglot**). |
| **Dual-Mode `<think>` `4B` LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over `mlx-community/Qwen3.5-4B-MLX-4bit` (`0.5414 → 0.1320` ORPO loss [`-75.6%`], `0.00000` anchor KL drift). |
| **Zero-Think Patch `4B` LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over `mlx-community/Qwen3.5-4B-MLX-4bit` (`0.2321 → 0.1444` ORPO loss [`-37.8%`], `0.00000` anchor KL drift). |
| **Verified Contrastive SFT + ORPO Dataset (`v1`–`v3`)** | [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) | `180` pairs × `3` variants + `24` anchors | `chamfer_coder7b_architect_orpo_v3.jsonl` (`TARGET/CAUSE/CHANGE` Self-Architect blueprints), `chamfer_reasoner_orpo_v2.jsonl`, `chamfer_patch_orpo_v1.jsonl`, and `lora_anchor_replay.jsonl` — `100%` `rustc --test` / `unittest` verified with **`0` benchmark leakage**. |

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

1. **Tier A — Open-Source Base Harness Coding Specialists (`Feleir/chamfer-qwen3.5-4b-*`):**
   - Teaches small `4B–9B` local models Chamfer's exact production prompt/output contract: emitting zero-prose `<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE` patches over AST-elided `# ... [elided unchanged lines Lx-Ly] ...` file slices, issuing `NEED_CONTEXT:` / `READ_SYMBOL:` / `GREP_SYMBOL:` probes when symbols are elided, preserving public signatures on C-to-Safe-Rust (`#[forbid(unsafe_code)]`) migrations, and writing concise root-cause `<think>...</think>` repairs from distilled `rustc` / `pytest` diagnostics.
   - Trained strictly on synthetically authored, compiler/unittest-verified contrastive pairs (`eval/build_chamfer_ft_dataset.py`) audited against a strict benchmark-disjoint blacklist (`0` overlap with `BigCodeBench`, `SWE-bench`, `Aider Polyglot`, `CRUST-Bench`, `HumanEval`, or `MBPP`).

2. **Tier B — Repository-Local Self-Improvement & Teacher→Student ORPO Flywheel (`chamfer-dreamd` Pass 4):**
   - Runs offline on your machine (`crates/chamfer-dream/src/lora.rs`) once a repository accumulates `>= 60` verified green episodes or `>= 30` contrastive pairs (or on demand via `chamfer dream train-lora --force`).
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
- `install_chunked_gated_delta_checkpoint()` routes the recurrent state scan through MLX's **`O(1)`-memory native Metal SIMD kernel** while training full exact gradients through all residual streams, `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_z, out_proj}`, and `mlp.{gate,up,down}_proj` across the top `12–16` layers (`SAFE_QWEN35_LORA_KEYS`).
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
  2. For Turn-1 compiler/unittest repair, C-to-Safe-Rust migration, and multi-rule composition rows (`110` rows in `chamfer_reasoner_orpo_v2.jsonl`), `chosen` includes a concise `2–4` sentence root-cause `<think>...</think>` trace prior to the patch.

#### Empirical Ablation on `16 GB` Apple M2 (`eval/results/chamfer_qwen35_4b_*_train_receipt.json`)

| Metric | Stock `Qwen3.5-4B-MLX-4bit` | `chamfer-qwen3.5-4b-patch-v1` *(Zero-Think ORPO)* | `chamfer-qwen3.5-4b-reasoner-v1` *(`<think>`-Preserved ORPO)* |
| :--- | :---: | :---: | :---: |
| **ORPO Loss (`Initial 20 → Final 20`)** | — | `0.2321 → 0.1444` (`-37.8%`) | **`0.5414 → 0.1320` (`-75.6%`)** |
| **Peak Metal RAM (`16 GB` M2)** | — | **`5.568 GB`** (`0` swap) | **`5.999 GB`** (`0` swap) |
| **Anchor Forward-KL Drift (`<= 0.15` gate)** | `0.0` | **`0.00000` nats** | **`0.00000` nats** |
| **Max Relative Frobenius Norm (`<= 0.08` gate)** | `0.0` | `0.02281` | `0.02311` |
| **Aider Polyglot (`6` Py+Rust tasks)** | `0.0%` (`883s`) | **`16.7%` (`1/6`, `657s`, `-25.6%` faster)** | `0.0%` (`898s`) |
| **BigCodeBench-Hard (`25` multi-lib tasks)** | `44.0%` (`11/25`) | `24.0%` (`6/25`, `0` `<think>` tok) | **`40.0%` (`10/25`, `+16.0 pts`, `-42.3%` eff. tok/solved vs `patch-v1`)** |
| **Offline Dreaming A/B (`H1..H3` held-out)** | `+33.3%` | `0.0%` (`0` `<think>` tok) | **`+33.3%` (`0% → 33.3%` first-shot in `17.0s`)** |
| **Subagent Autonomy (`5` multi-file repos)** | `100.0%` (`5/5`) | **`100.0%` (`5/5`)** | **`100.0%` (`5/5`)** |

### 3.4 `-645 MB` / `-878 MB` Vision-Tower Stripping & 4-Bit Re-Quantized Fusion
Stock `mlx-community/Qwen3.5-{4B,9B}-MLX-4bit` packages ship ~645–878 MB of BF16 `vision_tower.*` tensors and VLM metadata (`vision_config`, `image_token_id`), causing `vllm-mlx` to boot its heavier multimodal `Model route: MLLM` runner. `chamfer_mlx_tuner.py fuse` (and `chamfer vllm optimize`):
1. Fuses all `66` trained LoRA linear modules directly into the 4-bit `QuantizedLinear` weights (`module.fuse(dequantize=False)`, `0 ms` runtime adapter latency).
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
- **`anchor_kl_nats <= 0.15`:** Forward-KL divergence on `presets/lora_anchor_replay.jsonl` (`24` general coding anchors interleaved at `25%` replay ratio) must remain near zero (`0.00000` measured).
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

*(Or run the entire Tier-B export → train → trust-region check → 4-bit fuse pipeline in one CLI command via `chamfer dream train-lora --model vllm/mlx-community/Qwen3.5-4B-MLX-4bit --force`, with instant `< 5s` rollback anytime via `chamfer dream revert`.)*

---

## 5. Adapting Larger Backbones (`7B`–`9B`) & External CUDA GPU Training

### 5.1 Fine-Tuning `Qwen2.5-Coder-7B-Instruct-4bit` (`4.28 GB`) or `Qwen3.5-9B-MLX-4bit` (`4.69 GB` Text-Only) Locally
On `16 GB` Macs, macOS enforces an `~11.0 GB` `iogpu` Metal wired-memory ceiling. Both `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` (`4.28 GB`) and text-only `mlx-community/Qwen3.5-9B-MLX-4bit` (`4.69 GB`) fit comfortably inside `16 GB` for QLoRA+ORPO training (`~8.1–8.9 GB` peak Metal RAM) by setting `--rank 8 --num-layers 12 --max-seq-len 2048`:

```bash
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py train \
  --model mlx-community/Qwen2.5-Coder-7B-Instruct-4bit \
  --dataset eval/datasets/chamfer_patch_orpo_v1.jsonl \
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
`discover_lora_target_keys()` in [chamfer_mlx_tuner.py](file:///Users/feleir/workspace/harness/presets/chamfer_mlx_tuner.py) dynamically inspects the loaded model's layers to attach LoRA adapters to every safe attention & FFN projection (`q/k/v/o_proj`, `qkv_proj`, `c_attn/c_proj/c_fc`, `gate/up/down_proj`, `gate_up_proj`, `q_a/q_b/kv_b_proj`, `switch_mlp`, `linear_attn.{in_proj_z,out_proj}`) while automatically freezing recurrent SSM scan gates (`conv1d`, `in_proj_a/b/qkv`) and scalar MoE router gates (`gate`).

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

### 6.3 Running & Benchmarking Lossless `GEMV → GEMM` Speculative Decoding on Any Model
Because single-stream `B=1` autoregressive decoding (`y = W x`) has arithmetic intensity `~3.55 FLOPs/byte` (`20×` below Apple M2's `72 FLOPs/byte` Roofline ridge point), verifying `K + 1 = 6` draft tokens in a single batched Metal `GEMM` sweep (`Y = W X`) costs nearly the same latency as 1 token while staying **100% mathematically lossless** (`O(1)` `KVCache.offset` rewind + `O(1)` Longest-Common-Prefix `ReusablePrefixKVCache` across multi-turn edits + universal multi-architecture EOS discovery):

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

# D) Run the native C / ARM64 NEON packed multi-weight single-op matrix multiplication benchmark
#    (Kronecker polynomial packing, Bit-Plane 64-weight AND+POPCNT, ARM NEON SDOT, T-MAC 4-weight/byte LUT):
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
