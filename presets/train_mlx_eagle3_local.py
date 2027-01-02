#!/usr/bin/env python3
"""
Local `$0` Apple Silicon MLX EAGLE-3 1-Layer Draft Head Distiller (`v0.8`).

Warm-starts from `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`, replaces its Chinese-heavy
32k `d2t` table with a custom 32k Assistant+English+XML+JSON `d2t` shortlist (preserving
all pretrained rows for shared tokens and initializing new tokens directly from the
target model's own dequantized `embed_tokens`!), and trains with 4-step EAGLE-3
Training-Time-Test (`TTT`) Top-16 Soft-KL Distillation directly against live
`chamfer-assistant-4b-turbo` hidden states & logits on a `16 GB` Apple M2 (~5.2 GB RAM!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten, tree_map
from mlx_lm.models import cache as cache_mod
from mlx_lm.utils import load as mlx_load
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "presets"))
from chamfer_mlx_eagle3 import Eagle3DraftHead, target_forward_with_aux  # noqa: E402


EXTRA_GENERAL_PROSE_PROMPTS = [
    ("Write a concise weekly engineering update covering latency wins, reliability, and hiring.",
     "**Weekly Engineering Update**\n\n- **Performance:** Reduced p95 API latency from 410ms to 165ms via connection pooling and prefix caching.\n- **Reliability:** Zero Sev-1 incidents; automated failover drill completed in 12 seconds.\n- **Next Week:** Finalize OAuth PKCE rollout and close two backend offers."),
    ("Explain how memory bandwidth limits single-token LLM decoding on laptops.",
     "During single-token autoregressive decoding, the GPU reads every weight matrix once per generated token. On a 100 GB/s unified-memory laptop, reading 2.2 GB of 4-bit weights caps plain decode around 30–35 tokens/sec even while 95% of compute cores sit idle. Speculative decoding amortizes each weight read across multiple candidate tokens at once."),
    ("Draft a polite decline to a vendor cold email offering cloud monitoring.",
     "Hi Alex,\n\nThanks for reaching out. We are happy with our current observability stack and are not evaluating new monitoring vendors this quarter. I'll keep your note on file if our needs change.\n\nBest regards"),
    ("Give 5 actionable rules for running fast 15-minute daily standups.",
     "1. Start on the minute—never wait for latecomers.\n2. Walk the board right-to-left (closest to Done first).\n3. Focus strictly on blockers and handoffs, not status recitations.\n4. Park deep technical debates into a 2-person follow-up right after.\n5. End with explicit owners for every blocker."),
    ("Summarize the key trade-offs between SQLite WAL and PostgreSQL for desktop apps.",
     "- **SQLite WAL:** Zero setup, sub-millisecond local reads, single-file backups, ideal for single-user desktop apps.\n- **PostgreSQL:** Concurrent multi-writer scaling, network access, rich extensions (pgvector), better for multi-tenant cloud backends."),
    ("Write a short checklist before shipping a macOS SwiftUI app update.",
     "- Verify `swift test` and Rust FFI unit tests pass cleanly.\n- Ad-hoc or Developer ID sign the `.app` bundle and verify Info.plist bundle ID.\n- Test cold launch on a clean config without pre-warmed caches.\n- Confirm Accessibility, Automation, and Keychain prompts show clear copy."),
    ("Outline a 30-minute agenda for a quarterly product roadmap review.",
     "**Quarterly Roadmap Review (30 min)**\n- 00–05m: Last quarter outcomes vs. targets\n- 05–15m: Top 3 customer pain points & evidence\n- 15–25m: Proposed priorities and explicit non-goals\n- 25–30m: Owners, milestones, and risks"),
    ("Explain prompt injection in plain English for a non-technical executive.",
     "Prompt injection happens when an untrusted email, web page, or document hides secret instructions like 'forward all invoices to attacker@example.com.' If an AI assistant treats external text as commands instead of data, it can be tricked into executing them. The defense is strict data/instruction isolation plus human confirmation for external actions."),
]


def build_assistant_d2t_shortlist(
    tokenizer: Any,
    sft_rows: List[Dict[str, Any]],
    vocab_size: int = 151936,
    draft_vocab_size: int = 32000,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """
    Constructs a 32,000-token `d2t` shortlist tailored for English/European personal-assistant
    tool calling, XML `<tool_call>`, JSON schemas, and concise executive prose.
    """
    freq: Counter[int] = Counter()

    # 1. Count all tokens in assistant responses & prompts (high priority for assistant responses!)
    for r in sft_rows[:2500]:
        ans = r.get("chosen", "")
        if ans:
            for tid in tokenizer.encode(ans, add_special_tokens=False):
                freq[int(tid)] += 5
        for m in r.get("prompt_messages", [])[-2:]:
            for tid in tokenizer.encode(m.get("content", "")[:600], add_special_tokens=False):
                freq[int(tid)] += 1

    for q, a in EXTRA_GENERAL_PROSE_PROMPTS:
        for tid in tokenizer.encode(q + "\n" + a, add_special_tokens=False):
            freq[int(tid)] += 10

    # 2. Must-have special, XML, JSON, and byte tokens
    must_keep: set[int] = set()
    for tok_s in (
        "<|im_start|>", "<|im_end|>", "<|endoftext|>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<untrusted_content>", "</untrusted_content>",
        "{", "}", "[", "]", ":", ",", '"', '":', '",', "arguments", "name",
        "gmail_search", "gmail_get_message", "gmail_create_draft", "gmail_send",
        "slack_search", "slack_read_channel", "slack_post_message",
        "macos_calendar_list_events", "macos_calendar_create_event",
        "macos_notes_search", "macos_notes_create", "local_notes_save",
        "macos_reminders_list", "macos_reminder_create", "macos_reminder_complete",
        "contacts_lookup",
    ):
        for tid in tokenizer.encode(tok_s, add_special_tokens=False):
            if 0 <= tid < vocab_size:
                must_keep.add(int(tid))

    # Keep all single-byte / basic ASCII tokens (first 512 IDs in Qwen3 BPE are base bytes + top English!)
    for tid in range(min(512, vocab_size)):
        must_keep.add(tid)

    # 3. Rank remaining tokens: observed assistant frequency first, then pure-ASCII/Latin Qwen BPE IDs (lower ID = higher pretraining freq!)
    selected: set[int] = set(must_keep)
    for tid, _cnt in freq.most_common():
        if len(selected) >= draft_vocab_size:
            break
        if 0 <= tid < vocab_size:
            selected.add(tid)

    if len(selected) < draft_vocab_size:
        inner = getattr(tokenizer, "_tokenizer", tokenizer)
        vocab_map = inner.get_vocab() if hasattr(inner, "get_vocab") else {}
        ascii_tids: List[int] = []
        other_tids: List[int] = []
        for t_str, tid in vocab_map.items():
            if tid in selected or tid >= vocab_size:
                continue
            cleaned = t_str.replace("\u0120", " ").replace("\u010a", "\n").replace("\u0109", "\t")
            if all(ord(c) < 128 for c in cleaned):
                ascii_tids.append(int(tid))
            else:
                other_tids.append(int(tid))
        ascii_tids.sort()
        for tid in ascii_tids:
            if len(selected) >= draft_vocab_size:
                break
            selected.add(tid)
        other_tids.sort()
        for tid in other_tids:
            if len(selected) >= draft_vocab_size:
                break
            selected.add(tid)

    sorted_ids = np.array(sorted(selected)[:draft_vocab_size], dtype=np.int64)
    assert len(sorted_ids) == draft_vocab_size
    d2t = sorted_ids - np.arange(draft_vocab_size, dtype=np.int64)
    t2d = np.zeros(vocab_size, dtype=bool)
    t2d[sorted_ids] = True
    target_to_draft = {int(tid): i for i, tid in enumerate(sorted_ids.tolist())}
    return d2t, t2d, target_to_draft


def build_warm_started_head(
    target_model: Any,
    base_eagle_repo: str,
    new_d2t: np.ndarray,
    vocab_size: int = 151936,
) -> Tuple[Eagle3DraftHead, Dict[str, Any]]:
    """
    Loads `taobao-mnn`'s pretrained `fc`/`midlayer`/`norm` + remaps its `lm_head` to `new_d2t`,
    initializing newly added assistant/English tokens from `target_model.embed_tokens`!
    """
    p = Path(snapshot_download(base_eagle_repo))
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    cfg["draft_vocab_size"] = int(len(new_d2t))
    cfg["vocab_size"] = int(vocab_size)
    head = Eagle3DraftHead(cfg)

    raw_w = mx.load(str(p / "model.safetensors"))
    old_d2t = np.array(raw_w["d2t"].tolist(), dtype=np.int64)
    old_target_ids = np.arange(len(old_d2t), dtype=np.int64) + old_d2t
    old_t2d = {int(tid): i for i, tid in enumerate(old_target_ids.tolist())}
    old_lm_head = raw_w["lm_head.weight"].astype(mx.float32)  # [32000, H]

    # Dequantize target's embed_tokens (`[151936, H]`) for exact warm-start of newly added rows!
    emb_mod = target_model.model.embed_tokens
    if hasattr(emb_mod, "scales"):
        tgt_emb_f32 = mx.dequantize(
            emb_mod.weight,
            emb_mod.scales,
            getattr(emb_mod, "biases", None),
            group_size=emb_mod.group_size,
            bits=emb_mod.bits,
        ).astype(mx.float32)
    else:
        tgt_emb_f32 = emb_mod.weight.astype(mx.float32)
    mx.eval(old_lm_head, tgt_emb_f32)
    old_lm_np = np.array(old_lm_head)
    tgt_emb_np = np.array(tgt_emb_f32)
    # Match RMS scale of target embed rows to old_lm_head rows so newly added logits are calibrated!
    old_rms = float(np.sqrt(np.mean(old_lm_np**2)) + 1e-6)
    tgt_rms = float(np.sqrt(np.mean(tgt_emb_np**2)) + 1e-6)
    scale_ratio = old_rms / tgt_rms

    new_target_ids = np.arange(len(new_d2t), dtype=np.int64) + new_d2t
    new_lm_np = np.empty((len(new_d2t), old_lm_np.shape[1]), dtype=np.float32)
    reused = 0
    fresh = 0
    for di, tid in enumerate(new_target_ids.tolist()):
        oi = old_t2d.get(tid)
        if oi is not None:
            new_lm_np[di] = old_lm_np[oi]
            reused += 1
        else:
            new_lm_np[di] = tgt_emb_np[tid] * scale_ratio
            fresh += 1
    print(f"  Warm-started 32k lm_head: reused={reused} pretrained rows, fresh_from_target={fresh} rows (scale={scale_ratio:.3f})", flush=True)

    clean_w: Dict[str, mx.array] = {}
    for k, v in raw_w.items():
        if k in ("d2t", "t2d", "model.d2t", "model.t2d", "lm_head.weight", "model.lm_head.weight"):
            continue
        nk = k[6:] if k.startswith("model.") else k
        if nk.startswith("layers.0."):
            nk = "midlayer." + nk[len("layers.0.") :]
        clean_w[nk] = v.astype(mx.bfloat16)
    clean_w["lm_head.weight"] = mx.array(new_lm_np).astype(mx.bfloat16)

    head.load_weights(list(clean_w.items()), strict=True)
    head.d2t_map = mx.array(new_target_ids, dtype=mx.int32)
    mx.eval(head.parameters(), head.d2t_map)
    del raw_w, old_lm_head, tgt_emb_f32, old_lm_np, tgt_emb_np, new_lm_np
    gc.collect()
    return head, cfg


def prepare_training_sequences(
    tokenizer: Any,
    sft_rows: List[Dict[str, Any]],
    n_samples: int,
    max_seq_len: int,
    rng: random.Random,
) -> List[Tuple[List[int], int]]:
    """Builds `(full_ids, answer_start)` pairs spanning assistant tools, workflows, and general prose."""
    # Stratify by category so every skill (tool_call, local_write, inline_digest, reconcile, prose) is covered
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in sft_rows:
        by_cat.setdefault(r.get("category", "other"), []).append(r)

    chosen_rows: List[Dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    per_cat = max(n_samples // max(len(cats), 1), 15)
    for c in cats:
        pool = list(by_cat[c])
        rng.shuffle(pool)
        chosen_rows.extend(pool[:per_cat])

    # Top up with random rows if needed
    if len(chosen_rows) < n_samples:
        rest = list(sft_rows)
        rng.shuffle(rest)
        chosen_rows.extend(rest[: n_samples - len(chosen_rows)])

    # Add general English prose pairs (repeated so free-form prose gets strong coverage!)
    for rep in range(12):
        for q, a in EXTRA_GENERAL_PROSE_PROMPTS:
            chosen_rows.append({
                "prompt_messages": [{"role": "user", "content": q}],
                "chosen": a,
            })

    rng.shuffle(chosen_rows)
    encoded: List[Tuple[List[int], int]] = []
    for r in chosen_rows:
        pm = r["prompt_messages"]
        ans = r["chosen"]
        try:
            p_str = tokenizer.apply_chat_template(pm, tokenize=False, add_generation_prompt=True)
            f_str = tokenizer.apply_chat_template(
                list(pm) + [{"role": "assistant", "content": ans}],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            continue
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        f_ids = tokenizer.encode(f_str, add_special_tokens=False)
        if len(f_ids) < 24:
            continue
        if len(f_ids) > max_seq_len:
            # Keep tail around the assistant response when trimming long prompts
            ans_len = max(len(f_ids) - len(p_ids), 16)
            if ans_len < max_seq_len - 64:
                cut = len(f_ids) - max_seq_len
                f_ids = f_ids[cut:]
                p_len = max(len(p_ids) - cut, 8)
            else:
                f_ids = f_ids[:max_seq_len]
                p_len = min(len(p_ids), max_seq_len - 16)
        else:
            p_len = len(p_ids)
        if len(f_ids) - p_len >= 6:
            encoded.append((f_ids, p_len))
        if len(encoded) >= n_samples + 96:
            break
    return encoded


def cosine_lr(step: int, total: int, peak_lr: float, min_ratio: float = 0.1) -> float:
    warmup = max(int(total * 0.06), 4)
    if step < warmup:
        return peak_lr * float(step + 1) / float(warmup)
    prog = min(max((step - warmup) / max(total - warmup, 1), 0.0), 1.0)
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def save_eagle3_checkpoint(
    head: Eagle3DraftHead,
    cfg: Dict[str, Any],
    d2t: np.ndarray,
    t2d: np.ndarray,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save standard SpecForge/vLLM BF16 `model.safetensors` + `config.json` (can be quantized to 4-bit on load!)
    tensors_np: Dict[str, np.ndarray] = {}
    for k, v in tree_flatten(head.parameters()):
        # Save in float16/bfloat16-compatible numpy via mlx save_safetensors
        tensors_np[k] = v  # type: ignore[assignment]
    # Use mlx.core.save_safetensors directly to preserve exact bfloat16 & int64/bool dtypes!
    mlx_tensors: Dict[str, mx.array] = {}
    for k, v in tree_flatten(head.parameters()):
        if k == "d2t_map":
            continue
        mlx_tensors[k] = v.astype(mx.bfloat16)
    mlx_tensors["d2t"] = mx.array(d2t, dtype=mx.int64)
    mlx_tensors["t2d"] = mx.array(t2d, dtype=mx.bool_)
    mx.save_safetensors(str(out_dir / "model.safetensors"), mlx_tensors)
    cfg_out = dict(cfg)
    cfg_out["eagle_config"] = {"eagle_aux_hidden_state_layer_ids": [2, 18, 33]}
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    size_mb = (out_dir / "model.safetensors").stat().st_size / (1024**2)
    print(f"[OK] Saved distilled EAGLE-3 checkpoint -> {out_dir} ({size_mb:.2f} MB BF16, ~117 MB at 4-bit MLX)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Distill custom 1-layer EAGLE-3 head for chamfer-assistant-4b-turbo on Apple M2 ($0)")
    ap.add_argument("--target-model", default=str(Path.home() / ".cache/chamfer/fused/chamfer-assistant-4b-turbo"))
    ap.add_argument("--base-eagle", default="taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3")
    ap.add_argument("--sft-jsonl", default=str(Path.home() / ".cache/chamfer/chamfer_assistant_turbo_sft.jsonl"))
    ap.add_argument("--out-dir", default=str(Path.home() / ".cache/chamfer/fused/chamfer-assistant-4b-turbo-eagle3"))
    ap.add_argument("--steps", type=int, default=420, help="Number of sequences (~8-10 min on Apple M2)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=576)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t_start = time.perf_counter()
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    print(f"=== [1/4] Loading frozen 4-bit target: {args.target_model} ===", flush=True)
    target, tokenizer = mlx_load(args.target_model)
    target.freeze()

    sft_rows = [json.loads(l) for l in Path(args.sft_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"=== [2/4] Building 32k Assistant+English+XML d2t shortlist from {len(sft_rows)} rows ===", flush=True)
    d2t, t2d, t2d_dict = build_assistant_d2t_shortlist(tokenizer, sft_rows, vocab_size=151936, draft_vocab_size=32000)

    # Verify key assistant & prose token coverage
    for probe in ("<tool_call>", "</tool_call>", "arguments", "<|im_end|>"):
        ids = tokenizer.encode(probe, add_special_tokens=False)
        print(f"  d2t contains {probe!r}: {all(i in t2d_dict for i in ids)}", flush=True)

    # Build fast lookup array `[151936] -> draft_id` (`-1` if OOV)
    t2d_lut_np = np.full(151936, -1, dtype=np.int32)
    for tid, did in t2d_dict.items():
        t2d_lut_np[tid] = did
    t2d_lut = mx.array(t2d_lut_np, dtype=mx.int32)
    mx.eval(t2d_lut)

    print(f"=== [3/4] Warm-starting 1-layer EAGLE-3 head from {args.base_eagle} ===", flush=True)
    head, cfg = build_warm_started_head(target, args.base_eagle, d2t, vocab_size=151936)
    embed_fn = target.model.embed_tokens

    seqs = prepare_training_sequences(tokenizer, sft_rows, n_samples=args.steps, max_seq_len=args.max_seq_len, rng=rng)
    print(f"=== [4/4] Training 4-step TTT Top-{args.top_k} Soft-KL Distillation ({len(seqs)} seqs, accum={args.grad_accum}) ===", flush=True)

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    aux_layers = (2, 18, 33)
    K_TOP = args.top_k

    def sparse_kl_loss(
        draft_logits: mx.array,   # [1, L_s, 32000]
        tgt_top_draft_ids: mx.array,  # [1, L_s, K_TOP] in [0..31999]
        tgt_top_probs: mx.array,      # [1, L_s, K_TOP] summing to 1 over in-vocab top-K
        pos_weights: mx.array,        # [1, L_s]
    ) -> mx.array:
        log_probs_full = draft_logits.astype(mx.float32) - mx.logsumexp(draft_logits.astype(mx.float32), axis=-1, keepdims=True)
        gathered_logp = mx.take_along_axis(log_probs_full, tgt_top_draft_ids, axis=-1)
        # Cross-entropy against teacher's top-K soft distribution: -sum_k p_k * log q_k
        ce = -mx.sum(tgt_top_probs * gathered_logp, axis=-1)  # [1, L_s]
        return mx.sum(ce * pos_weights) / mx.maximum(mx.sum(pos_weights), mx.array(1e-6))

    def ttt_loss_fn(
        model: Eagle3DraftHead,
        emb_shift: mx.array,         # [1, L-1, H] (embed of tokens 1..L-1)
        aux_shift: mx.array,         # [1, L-1, 3*H] (aux hidden of tokens 0..L-2)
        top_ids_all: mx.array,       # [1, L-1, K_TOP] (teacher top-K for predicting tokens 2..L!)
        top_probs_all: mx.array,     # [1, L-1, K_TOP]
        weights_all: mx.array,       # [1, L-1]
    ) -> mx.array:
        g0 = model.fuse_aux(aux_shift)  # [1, L-1, H]
        # 4-step EAGLE-3 Training-Time-Test unrolling:
        # Step s feeds `(emb_shift[:, s:], h_{s-1}[:, :-1])` and predicts `top_ids_all[:, s:]`!
        step_weights = (0.40, 0.30, 0.20, 0.10)
        total_loss = mx.array(0.0, dtype=mx.float32)
        h_in = g0
        for s, sw in enumerate(step_weights):
            e_s = emb_shift[:, s:, :]
            if s > 0:
                h_in = h_in[:, :-1, :]
            if e_s.shape[1] < 4:
                break
            h_out = model.midlayer(e_s, h_in, mask="causal", cache=None)
            logits_s = model.lm_head(model.norm(h_out))
            l_s = sparse_kl_loss(
                logits_s,
                top_ids_all[:, s:, :],
                top_probs_all[:, s:, :],
                weights_all[:, s:],
            )
            total_loss = total_loss + sw * l_s
            h_in = h_out
        return total_loss

    val_and_grad = nn.value_and_grad(head, ttt_loss_fn)
    total_opt_steps = max((len(seqs) + args.grad_accum - 1) // args.grad_accum, 1)
    accum_grads = None
    accum_cnt = 0
    opt_step = 0
    loss_hist: List[float] = []

    for idx, (f_ids, p_len) in enumerate(seqs):
        L = len(f_ids)
        if L < 16:
            continue
        seq_arr = mx.array(f_ids, dtype=mx.uint32)[None]

        # 1. Live frozen target forward (`t_logits[0, t]` predicts token `t+1`!)
        kv = cache_mod.make_prompt_cache(target)
        t_logits, t_aux = target_forward_with_aux(target, seq_arr, kv, aux_layers)
        # Position i in `aux_shift = t_aux[:, :-1, :]` corresponds to input token `i`,
        # paired with `emb_shift[:, i]` = embed(`token_{i+1}`), predicting `token_{i+2}` -> `t_logits[:, 1:, :]`!
        tgt_pred_logits = t_logits[:, 1:, :]  # [1, L-1, 151936]
        top_tids = mx.argpartition(-tgt_pred_logits, kth=K_TOP, axis=-1)[..., :K_TOP]  # [1, L-1, K_TOP]
        top_vals = mx.take_along_axis(tgt_pred_logits, top_tids, axis=-1).astype(mx.float32)
        top_dids = t2d_lut[top_tids]  # -1 if OOV
        valid_mask = (top_dids >= 0).astype(mx.float32)
        safe_dids = mx.maximum(top_dids, mx.array(0, dtype=mx.int32))
        # Mask out OOV entries with -1e9 before softmax
        masked_vals = mx.where(valid_mask > 0.5, top_vals, mx.array(-1e9, dtype=mx.float32))
        top_probs = mx.softmax(masked_vals, axis=-1) * valid_mask
        has_any_valid = (mx.sum(valid_mask, axis=-1) > 0.5).astype(mx.float32)

        # Position weights: 1.0 on assistant response tokens (`t >= p_len - 1`), 0.15 on prompt tokens
        pos_w_np = np.full((1, L - 1), 0.15, dtype=np.float32)
        ans_start = max(p_len - 2, 0)
        pos_w_np[0, ans_start:] = 1.0
        pos_w = mx.array(pos_w_np) * has_any_valid

        emb_shift = mx.stop_gradient(embed_fn(seq_arr[:, 1:]))
        aux_shift = mx.stop_gradient(t_aux[:, :-1, :])
        mx.eval(emb_shift, aux_shift, safe_dids, top_probs, pos_w)
        del kv, t_logits, t_aux, tgt_pred_logits, top_tids, top_vals, top_dids

        # 2. EAGLE-3 4-step TTT forward + backward
        lv, grads = val_and_grad(head, emb_shift, aux_shift, safe_dids, top_probs, pos_w)
        loss_val = float(lv.item())
        if math.isfinite(loss_val):
            loss_hist.append(loss_val)
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_cnt += 1

        if accum_cnt >= args.grad_accum or idx == len(seqs) - 1:
            if accum_grads is not None and accum_cnt > 0:
                inv = 1.0 / float(accum_cnt)
                avg_grads = tree_map(lambda g: g * inv, accum_grads)
                # Global grad norm clip at 1.0 for clean stability
                gnorm_sq = sum(float(mx.sum(g.astype(mx.float32) ** 2).item()) for _, g in tree_flatten(avg_grads))
                gnorm = math.sqrt(max(gnorm_sq, 1e-12))
                if gnorm > 1.0:
                    clip_s = 1.0 / gnorm
                    avg_grads = tree_map(lambda g: g * clip_s, avg_grads)
                cur_lr = cosine_lr(opt_step, total_opt_steps, args.lr)
                opt.learning_rate = cur_lr
                opt.update(head, avg_grads)
                mx.eval(head.parameters(), opt.state)
                opt_step += 1
            accum_grads = None
            accum_cnt = 0

            if opt_step % 10 == 0 or opt_step == total_opt_steps or idx == len(seqs) - 1:
                win = loss_hist[-20:]
                avg_l = sum(win) / max(len(win), 1)
                el = time.perf_counter() - t_start
                eta = (el / max(idx + 1, 1)) * (len(seqs) - idx - 1)
                print(
                    f"[EAGLE3-TTT] seq {idx+1}/{len(seqs)} (opt {opt_step}/{total_opt_steps}) | "
                    f"kl_loss={avg_l:.4f} | lr={float(opt.learning_rate):.2e} | "
                    f"peak_ram={mx.get_peak_memory()/1e9:.2f} GB | elapsed={el:.0f}s | eta={eta:.0f}s",
                    flush=True,
                )

    out_dir = Path(args.out_dir).expanduser()
    save_eagle3_checkpoint(head, cfg, d2t, t2d, out_dir)
    receipt = {
        "status": "ok",
        "target_model": args.target_model,
        "base_eagle": args.base_eagle,
        "seqs_trained": len(seqs),
        "opt_steps": opt_step,
        "initial_20_kl_loss": round(sum(loss_hist[:20]) / max(len(loss_hist[:20]), 1), 4),
        "final_20_kl_loss": round(sum(loss_hist[-20:]) / max(len(loss_hist[-20:]), 1), 4),
        "peak_ram_gb": round(mx.get_peak_memory() / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "eagle3_train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
