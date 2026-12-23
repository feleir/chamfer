# Chamfer Model Post-Training & Apple Silicon QLoRA + ORPO Guide

Chamfer pairs its deterministic Rust harness (`<= 85`-word zero-tool-schema prompts, Tree-sitter + Personalized PageRank `RepoMap`, `< 5 ms` AST probes, and OS kernel-sandboxed unit-test verification) with **purpose-trained local 4-bit coding specialists** and an **offline self-distillation flywheel (`chamfer-dreamd` Pass 4)**.

All training code, dataset builders, anchor replay sets, LoRA adapters, and pre-fused 4-bit text-only MLX checkpoints are open-source (`Apache-2.0`) and reproducible on a **single `16 GB` Apple Silicon Mac (`5.57–6.00 GB` peak Metal RAM, `0` swap)** or any external CUDA GPU workstation.

---

## 1. Published Hugging Face Artifacts (`Apache-2.0`)

| Artifact | Hugging Face Repository | Size | Role & When to Use |
| :--- | :--- | :---: | :--- |
| **Dual-Mode `<think>` Fused 4-Bit Model** *(Recommended Default)* | [`Feleir/chamfer-qwen3.5-4b-reasoner-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-v1) | `2.21 GB` | Vision-stripped (`-645 MB`, `Model route: LLM`) 4-bit MLX checkpoint with `reasoner-lora` fused in (`0 ms` adapter overhead). Fast zero-think Turn-0 `SEARCH/REPLACE` edits + `<think>` Turn-1 compiler/UT repair (**`40.0%` `BigCodeBench-Hard`**, **`+33.3%` Dream A/B**, **`83.3%` Polyglot / `48.0%` BCB-Hard / `33.3%` SWE-bench** as Tier-0 of `--routing-policy hybrid`). |
| **Zero-Think Turn-0 Patch Fused 4-Bit Model** | [`Feleir/chamfer-qwen3.5-4b-patch-v1`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-v1) | `2.21 GB` | Vision-stripped 4-bit MLX checkpoint optimized strictly for ultra-fast, zero-thinking Turn-0 `SEARCH/REPLACE` edits (**`-25.6%` faster Turn-0 wall time**, **`16.7%` standalone `4B` Aider Polyglot**). Pair with a larger Turn-1 reasoner in `--cascade`. |
| **Dual-Mode `<think>` LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-reasoner-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-reasoner-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over `mlx-community/Qwen3.5-4B-MLX-4bit` (`0.5414 → 0.1320` ORPO loss [`-75.6%`], `0.00000` anchor KL drift). |
| **Zero-Think Patch LoRA Adapter** | [`Feleir/chamfer-qwen3.5-4b-patch-lora`](https://huggingface.co/Feleir/chamfer-qwen3.5-4b-patch-lora) | `37.7 MB` | `bf16` rank-16 top-12-layer MLX QLoRA+ORPO adapter over `mlx-community/Qwen3.5-4B-MLX-4bit` (`0.2321 → 0.1444` ORPO loss [`-37.8%`], `0.00000` anchor KL drift). |
| **Verified Contrastive SFT + ORPO Dataset** | [`datasets/Feleir/chamfer-code-patch-orpo`](https://huggingface.co/datasets/Feleir/chamfer-code-patch-orpo) | `180` pairs + `24` anchors | `chamfer_reasoner_orpo_v2.jsonl`, `chamfer_patch_orpo_v1.jsonl`, and `lora_anchor_replay.jsonl` — `100%` `rustc --test` / `unittest` verified with **`0` benchmark leakage**. |

### Quickstart: Running Published Models in Chamfer

Chamfer automatically resolves short aliases (`vllm/chamfer-qwen3.5-4b-reasoner-v1` and `vllm/chamfer-qwen3.5-4b-patch-v1`) to a local `~/.cache/chamfer/fused/` directory if present, or pulls directly from `Feleir/...` on Hugging Face Hub on first launch:

```bash
# 1. Pure local ($0.00, ~3.6 GB active Metal RAM including 8-bit KV cache + bge-small embedder)
chamfer --model vllm/chamfer-qwen3.5-4b-reasoner-v1
# (Equivalent explicit Hugging Face repo ID):
chamfer --model vllm/Feleir/chamfer-qwen3.5-4b-reasoner-v1

# 2. Verification-Gated Hybrid Routing ($0.00 Turn 0 locally -> bursts to cloud ONLY on UT failure)
chamfer --routing-policy hybrid \
  --hybrid-model gemini/gemini-3.1-flash-lite \
  --model vllm/chamfer-qwen3.5-4b-reasoner-v1

# 3. Direct standalone OpenAI-compatible server via vllm-mlx
vllm-mlx serve Feleir/chamfer-qwen3.5-4b-reasoner-v1 \
  --continuous-batching --enable-prefix-cache \
  --kv-cache-quantization --kv-cache-quantization-bits 8 \
  --reasoning-parser qwen3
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

## 6. Packaging & Publishing Your Own Adapters to Hugging Face Hub

```bash
# 1. Generate a standardized Apache-2.0 README.md model card inside your adapter directory
~/.local/share/uv/tools/vllm-mlx/bin/python presets/chamfer_mlx_tuner.py package-tier-a \
  --base-model mlx-community/Qwen3.5-4B-MLX-4bit \
  --adapter-dir ~/.cache/chamfer/adapters/chamfer-qwen3.5-4b-reasoner-lora \
  --repo-id <your-hf-username>/chamfer-qwen3.5-4b-reasoner-lora

# 2. Authenticate once (token stays in ~/.cache/huggingface/token, outside Git) and upload
~/.local/share/uv/tools/vllm-mlx/bin/hf auth login
~/.local/share/uv/tools/vllm-mlx/bin/hf upload \
  <your-hf-username>/chamfer-qwen3.5-4b-reasoner-lora \
  ~/.cache/chamfer/adapters/chamfer-qwen3.5-4b-reasoner-lora .
```
