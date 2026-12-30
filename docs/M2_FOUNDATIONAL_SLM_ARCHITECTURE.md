# M2 / MLX-Native Small Foundational Model Architecture Blueprint

> [!NOTE]
> **Research & Design Specification (Derived Empirically from Apple M2 `16 GB` + MLX Benchmarks):** This document synthesizes the hardware-physics bottlenecks measured across `Qwen2.5`, `Qwen3`, `Qwen3.5`, `Qwen4-35B-A3B`, `Qwen3-30B-A3B`, and `FermionResearch/Neutrino-2` on a `16 GB` Apple M2 (`~100 GB/s` unified memory bandwidth, `~11 GB` macOS `iogpu` Metal wired ceiling, `~72 FLOPs/byte` Roofline ridge point) into a concrete architectural specification for a **small, fast, locally fine-tunable foundational model**, plus realistic compute-cost paths to build it.

---

## 1. Seven Empirical Laws Measured on Apple M2 + MLX

Every architectural constraint below maps directly to a bottleneck observed in [BENCHMARKS.md](BENCHMARKS.md):

1. **Active Bytes per Token Govern Decode Ceiling (`1.2–2.2 GB` Sweet Spot):**
   - Plain `B=1` autoregressive `GEMV` runs at `~3.55 FLOPs/byte` (`20×` below M2's `72 FLOPs/byte` compute ridge), making single-token decode purely bandwidth-bound.
   - Measured plain decode on M2 (`100 GB/s`): `2.21 GiB` (`4B`) → `~30 tok/s`; `4.69 GiB` (`9B`) → `~16.5 tok/s`; `7.46 GiB` sparse `30B-A3B` (`~1.8 GB` active) → `~32–38 tok/s`.
   - **Rule:** Keep active bytes read per token between **`1.2–2.2 GB`** (`~2.5B–3.5B` active weights at 4-bit, or `~4B` at QAT-native `3`-bit) to sustain **`45–75 tok/s`** natively.

2. **Weight-Tied Looping Multiplies Capacity Without RAM — Up to M2's Compute Ceiling:**
   - `FermionResearch/Neutrino-2` (`4.84 GB` weights, `26.4B` effective looped parameters) proved weight-tied depth dramatically improves reasoning (`12/12` Gmail+Slack, `3/6` Polyglot solving `book-store`), *but* `26.4B` effective FLOPs saturated M2 GPU compute (`17–24 tok/s`, batched draft-tree verify scaled `4.84×`).
   - **Rule:** Use **selective `2×` recurrence** on a `~2.5B` dense core (`~5B` effective compute while reading only `~1.5–1.8 GB` from RAM), staying strictly inside M2's free compute headroom (`~2×` FLOPs for `~0%` extra memory bandwidth).

3. **Dense/Looped Core + Built-In `EAGLE-3` / `MTP-3` Speculative Head Beats Sparse MoE:**
   - On sparse `30B-A3B` MoEs, verifying `K=6` neural draft tokens loads the *union* of routed experts across all 6 tokens (`3×–4×` weight loads → `0.78×–0.95×` *slower*). On dense `7B` and `14B`, `GEMV → GEMM` delivered **`2.04×–2.26×`** lossless speedup (`35–40 tok/s` on `7B`; `20–23 tok/s` on `14B`).
   - **Rule:** Pair a compact dense or `2×`-looped backbone with a built-in **`~100 MB` `EAGLE-3` / `MTP-3` draft head** attached directly to final hidden states for **`2.2×–3.0×` single-model self-speculation (`55–80+ tok/s` on M2)** without managing a second draft model.

4. **O(1)-Trimmable Low-KV Attention (`MLA` or `3:1` Sliding-Window + Global GQA) — NOT Non-Trimmable `ArraysCache`:**
   - Pure full attention bloats `32K` KV cache; `Qwen3.5`'s `GatedDeltaNet` (`ArraysCache`) keeps state tiny *but* mutates in place, breaking O(1) `KVCache.offset` rewind for prefix slicing and speculative rollback.
   - **Empirical Phase-2 Smoking Gun (`eval/run_agent_phase2_eval.py` Axis 4, `~3.5k`-tok inbox):** Trimmable-KV models achieved **`19.4×`** (`Neutrino-2`: `41.91s → 2.16s`) and **`9.5×`** (`30B-k64`: `22.51s → 2.37s`) Turn-2 follow-up speedups, whereas `Qwen3.5-4B` (`30.55s → 30.56s`, `1.0×`) and `Qwen3.5-9B` (`44.26s → 45.93s`, `0.96×`) re-prefilled the entire inbox on every turn (`0` prefix reuse), and suffix-only `ArraysCache` rollback only reached `0.98×` (`4B`) / `1.09×` (`9B`).
   - **Rule:** Use **Multi-Head Latent Attention (`MLA`)** or **`3:1` Sliding-Window (`W=2048`) + Global GQA with Q8 KV** → `< 250 MB` KV cache at `32K` context **and** 100% O(1) trimmable KV cache for instant prefix reuse (`9.5×–19.4×` Turn-2 speedup) and zero-copy speculative rollback.

5. **Compact `48k–64k` Tied Vocabulary (Eliminate `248k` Vocab & `10.7 GB` `PLE` Overhead):**
   - `248k` vocabularies (`Qwen3.5`/`Qwen4`) burn `~0.8–1.5 GB` in `embed_tokens`/`lm_head` and `~4 GB` in fp32 logit tensors during local fine-tuning; `Qwen4`'s `10.74 GB` Layer-1 `PLE` table broke 16 GB residency.
   - **Rule:** Use a tight **`48k–64k` code + English + multilingual BPE vocabulary** with tied `embed_tokens`/`lm_head` (`~120 MB` at 4-bit) — cuts `lm_head` decode cost and makes local fine-tuning **`4×` faster and lighter**.

6. **QAT-Native `3/4`-Bit Weights + Sensitivity-Protected `down_proj` & `QK-Norm`:**
   - Protecting `mlp.down_proj`, `v_proj`/`o_proj`, and boundary blocks at 4-bit while packing interior `gate`/`up` to 3-bit (`mixed_3_4` / `down4_m34`) beat uniform compression by `+20 pts` on pure attention/MoE models. **However, on `Qwen3.5-9B` (`GatedDeltaNet` recurrent layers), post-training `mixed_3_4` (`3.707 bpw`, `3.864 GiB`, `19.60 tok/s`) dropped `When2Call` `87.5% → 72.5%` and `Gmail+Slack` `83.3% → 41.7%`** because recurrent linear-attention projections accumulate 3-bit quantization error across sequence length.
   - **Rule:** Protect recurrent/attention projections at 4-bit OR train with **`group_size=64` fake-quant QAT + `QK-Norm`** so the foundational weights natively live on the MLX 3/4-bit quantization grid with near-BF16 accuracy.

7. **Designed for Zero-Erosion On-Device Fine-Tuning (`16 GB` Macs):**
   - Fusing small trust-region LoRA deltas back into 4-bit weights destroys **`96.7%` of the learned update (`cosine = 0.0328`)**, while selective BF16 fusion bloats `9B` by `+2.05 GiB` (`-27.9%` decode speed).
   - **Empirical Verification (`eval/bench_unfused_lora_mlx.py`):** Attaching an unfused rank-8 attention LoRA in MLX used only **`3.12 MB` (`4B`) / `3.59 MB` (`9B`)** with **`1.0000` cosine survival** and **`0%–4.8%` decode overhead** (vs `+2.05 GiB` and `-27.9%` speed when BF16-fused!).
   - **Rule:** Ship a **pure text-first causal backbone** (`0` dead vision tower), `48k–64k` vocab (`<= 4.5 GB` peak local Metal training RAM), and **native unfused BF16 runtime LoRA adapter slots** (`~3–20 MB`, `1.000` cosine survival, `0.00 GiB` weight bloat, instant toggle/revert).

---

## 2. Target Specification: "Chamfer-Core-3B" (M2/MLX-Native Base)

| Dimension | Target Choice | Expected Apple M2 (`16 GB`) Impact |
| :--- | :--- | :--- |
| **Unique Backbone Parameters** | `~2.5B–3.2B` dense (optional `2×` looped middle block → `~5B` effective depth) | `~1.5–1.9 GB` weights at QAT-native `mixed_3_4` (`group_size=64`) |
| **Attention & Context** | `MLA` (or `3:1` SWA `W=2048` + Global GQA, `QK-Norm`, Q8 KV) · `32K` ctx | `< 250 MB` KV @ `32K`; `O(1)` trimmable for prefix cache & speculative GEMM |
| **Vocabulary** | `48k–64k` code+text BPE, tied `embed_tokens` / `lm_head` | `~120 MB` @ 4-bit (`~600–1,300 MB` saved vs `248k`); `4×` cheaper local FT |
| **Built-In Speculation** | `~100 MB` `EAGLE-3` / `MTP-3` draft head over final hidden states | **`55–80+ tok/s`** single-model lossless decode on M2 (`2.2×–3.0×` over GEMV) |
| **Quantization** | QAT `mixed_3_4` (`down_proj`, `v/o_proj`, boundaries @ 4-bit; interior `gate/up` @ 3-bit) | Near-BF16 fidelity at `~3.5` avg bpw; zero post-training calibration cliff |
| **Local Fine-Tuning** | Unfused runtime BF16 rank-8 LoRA (`~10–20 MB`, `1.000` cosine) + full BF16 cloud SFT/GRPO compatibility | `<= 4.5 GB` peak local Metal training RAM; `0.00 GiB` disk bloat; `< 1s` revert |

---

## 3. Three Realistic Build Paths & Compute Economics

| Path | Strategy | Realistic GPU Cost | When to Choose |
| :--- | :--- | :---: | :--- |
| **Path A — From-Scratch Pretraining (`2.5B–3B`, `3T–5T` tokens)** | Train `MLA + 2× Looped + MTP-3 + QAT + 48k vocab` from random initialization (`~12k–25k` H100 hrs) | **`$25,000 – $60,000+`** | Funded startup / compute grant (TRC, academic cluster) aiming for a fully independent foundation |
| **Path B — Architectural Surgery + Distillation ("Franken-Foundation", *Indie Sweet Spot*)** | Start from an Apache-2.0 open base (`Qwen3-4B` [trimmable KV!] or `Qwen3.5-4B`/`9B` / `Llama-3.2-3B`) and graft M2 upgrades: **(1)** Vocab pruning (`152k–248k → 48k`, `-600 MB`, `4×` faster local FT); **(2)** Train a native **`EAGLE-3` / `MTP` speculative head** (`~$20–$50` on 1× H100 → `60–80 tok/s` on M2); **(3)** Short **`mixed_3_4` QAT** (`~$20–$40`); **(4)** Optional layer pruning/looping + `9B`/`Neutrino-2` logit distillation (`~$50–$200`) | **`$40 – $300`** *(Steps 1–3 alone: **`~$40–$80`**!)* | **Best ROI by 100×:** creates a genuinely new, super-fast, fine-tunable Apache-2.0 M2 base model without paying `$50k` to re-learn language and code from scratch |
| **Path C — Small From-Scratch Proof-of-Concept (`350M–500M`, `20B–50B` tokens)** | Train a clean-sheet mini prototype of `MLA + 2× Looped + MTP-3 + QAT + 48k vocab` in PyTorch/MLX | **`$200 – $1,000`** | Open-source architecture benchmark & grant proposal proof before scaling to `2.5B+` |

---

## 4. Recommended Decision Gate (After `$0` Harness & MLX Validation Completes)

Once the current `$0` validation sprint finishes (Levers 1, 2, 3, and 5), compare the two highest-ROI paid GPU next steps:
1. **Task-Accuracy Track (`~$6–$15`, 1× A100/H100):** On-policy multi-turn **GRPO / RLVR + QAT** on `chamfer-assistant-4b-v2` / `9b-v1` against our Phase-2 verifiable tool sandbox to push held-out accuracy toward `90%+`.
2. **Foundational Base Track (`~$40–$80`, Path B Steps 1–3 on 1× H100):** Build a **Vocab-Pruned (`48k`) + `EAGLE-3` Speculative Head + `mixed_3_4` QAT** Apache-2.0 `4B` base model running at **`~60–75 tok/s` in `~2.0 GB` RAM** on your Apple M2 — ready for anyone to fine-tune locally!
