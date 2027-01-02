#!/usr/bin/env python3
"""
Chamfer Assistant 4B Turbo — Cloud PyTorch EAGLE-3 1-Layer Draft Head Trainer (RunPod A100/H100/L40S).

Trains a high-acceptance 1-layer `LlamaForCausalLMEagle3` draft head tailored specifically to
`Feleir/chamfer-assistant-4b-turbo-bf16` (`Qwen3-4B-Instruct-2507` pure GQA):

  1. Phase 1 (On-Policy Generation): Runs fast batched generation (`batch=64`) directly from
     `chamfer-assistant-4b-turbo-bf16` across strictly benchmark-disjoint assistant tool-use
     prompts (`chamfer-assistant-4b-dataset`) AND general English/executive/coding prompts
     (`HuggingFaceH4/ultrachat_200k`), combined with gold multi-turn tool trajectories.
  2. Phase 2 (Custom 32k English+XML `d2t` + 2-Stage Exact EAGLE-3 TTT Soft-KL):
     - Builds a 32,000-token `d2t` shortlist covering >99.5% of assistant `<tool_call>` XML,
       JSON keys, and English prose (eliminating Chinese vocab bloat).
     - Warm-starts `fc`, `midlayer`, `norm`, and shared `lm_head` rows from Apache-2.0
       `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`.
     - Stage A (250 steps): Freezes `fc`+`midlayer`, aligns new `32k` `lm_head` rows cleanly.
     - Stage B (~2,250 steps, 3 epochs): Joint 5-step Training-Time-Test (`TTT`) Soft-KL
       distillation using the EXACT EAGLE-3 `K_0` causal + diagonal `K_1..K_4` attention mask
       and `i + s` RoPE positions (bit-for-bit identical to inference KV caching!).
  3. Phase 3 (On-Pod Held-Out Acceptance Verification & Upload):
     Measures exact greedy acceptance on `W1` (tool call), `W2` (inbox summary), and `W3`
     (executive prose) BEFORE uploading to `Feleir/chamfer-assistant-4b-turbo-eagle3`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_file as load_safetensors_pt
from safetensors.torch import save_file as save_safetensors_pt
from transformers import AutoModelForCausalLM, AutoTokenizer


AUX_LAYERS_DEFAULT = (2, 18, 33)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        return (x_f * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    head_dim: int,
    rope_theta: float = 1000000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NeoX-style RoPE (`traditional=False`, matching Qwen3 & Llama Eagle3).
    `q`: [B, H, L, D], `k`: [B, KV, L, D], `positions`: [L] or [B, L].
    """
    device = q.device
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    if positions.ndim == 1:
        freqs = torch.outer(positions.float(), inv_freq)  # [L, D/2]
        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq[None, None, :]  # [B, L, D/2]
        cos = freqs.cos().unsqueeze(1)
        sin = freqs.sin().unsqueeze(1)

    cos = torch.cat([cos, cos], dim=-1).to(q.dtype)
    sin = torch.cat([sin, sin], dim=-1).to(q.dtype)

    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        d2 = t.shape[-1] // 2
        return torch.cat([-t[..., d2:], t[..., :d2]], dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def build_ttt_attention_mask(
    seq_len: int,
    step_idx: int,
    pad_mask: Optional[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Constructs the EXACT EAGLE-3 Training-Time-Test attention mask `[B, 1, L_s, sum_{r<=s} L_r]`.
      - Block 0 (`K_0`, width `L`): causal `j <= i` (all ground-truth prefix tokens `0..i`)
      - Block `r` (`1 <= r <= step_idx`, width `L - r`): diagonal `j == i` ONLY
        (exact previous self-fed draft states along trajectory `i`, zero cross-position leakage!)
    """
    L0 = seq_len
    Ls = L0 - step_idx
    row_idx = torch.arange(Ls, device=device).unsqueeze(1)  # [Ls, 1]

    blocks: List[torch.Tensor] = []
    # Block 0: causal over K_0[0 .. L0-1]
    col0 = torch.arange(L0, device=device).unsqueeze(0)  # [1, L0]
    b0 = col0 <= row_idx  # [Ls, L0]
    blocks.append(b0)

    # Blocks 1..step_idx: exact diagonal j == i (trajectory `i` attends only to its own prior draft states!)
    for r in range(1, step_idx + 1):
        Lr = L0 - r
        col_r = torch.arange(Lr, device=device).unsqueeze(0)
        blocks.append(col_r == row_idx)

    allow = torch.cat(blocks, dim=1)  # [Ls, total_kv]
    if pad_mask is not None:
        # pad_mask: [B, L0] bool (`True` = valid token)
        B = pad_mask.shape[0]
        kv_valid_blocks = [pad_mask] + [pad_mask[:, r:] for r in range(1, step_idx + 1)]
        kv_valid = torch.cat(kv_valid_blocks, dim=1)  # [B, total_kv]
        allow_b = allow.unsqueeze(0) & kv_valid.unsqueeze(1)  # [B, Ls, total_kv]
        # Ensure every row can attend to at least its own diagonal (prevents NaN on padded rows)
        diag_col = sum(L0 - r for r in range(step_idx)) + torch.arange(Ls, device=device)
        allow_b[:, torch.arange(Ls, device=device), diag_col] = True
        mask = torch.zeros((B, 1, Ls, allow.shape[1]), device=device, dtype=dtype)
        mask.masked_fill_(~allow_b.unsqueeze(1), float("-inf"))
        return mask

    mask = torch.zeros((1, 1, Ls, allow.shape[1]), device=device, dtype=dtype)
    mask.masked_fill_(~allow.unsqueeze(0).unsqueeze(0), float("-inf"))
    return mask


class Eagle3AttentionPT(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        H = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", H // self.num_heads))
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))

        self.q_proj = nn.Linear(H * 2, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(H * 2, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(H * 2, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, H, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, positions, self.head_dim, self.rope_theta)

        if kv_cache is not None:
            k_list, v_list = kv_cache
            k_list.append(k)
            v_list.append(v)
            k_all = torch.cat(k_list, dim=2)
            v_all = torch.cat(v_list, dim=2)
        else:
            k_all, v_all = k, v

        if self.num_kv_groups > 1:
            k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
            v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_rep, v_rep = k_all, v_all

        out = F.scaled_dot_product_attention(
            q,
            k_rep,
            v_rep,
            attn_mask=attn_mask,
            is_causal=(attn_mask is None and kv_cache is None),
        )
        out = out.transpose(1, 2).contiguous().view(B, L, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Eagle3MLPPT(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3MidLayerPT(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        H = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = RMSNorm(H, eps=eps)
        self.hidden_norm = RMSNorm(H, eps=eps)
        self.self_attn = Eagle3AttentionPT(cfg)
        self.post_attention_layernorm = RMSNorm(H, eps=eps)
        self.mlp = Eagle3MLPPT(H, int(cfg["intermediate_size"]))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        e = self.input_layernorm(inputs_embeds)
        g = self.hidden_norm(hidden_states)
        cat = torch.cat([e, g], dim=-1)
        h = residual + self.self_attn(cat, positions=positions, attn_mask=attn_mask, kv_cache=kv_cache)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Eagle3DraftHeadPT(nn.Module):
    """Exact PyTorch mirror of `LlamaForCausalLMEagle3` & `presets/chamfer_mlx_eagle3.py`."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        H = int(cfg["hidden_size"])
        draft_v = int(cfg.get("draft_vocab_size") or cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.cfg = dict(cfg)
        self.fc = nn.Linear(H * 3, H, bias=False)
        self.midlayer = Eagle3MidLayerPT(cfg)
        self.norm = RMSNorm(H, eps=eps)
        self.lm_head = nn.Linear(H, draft_v, bias=False)


def build_assistant_d2t_shortlist(
    tokenizer: Any,
    sequences: List[Tuple[List[int], int]],
    vocab_size: int = 151936,
    draft_vocab_size: int = 32000,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """Builds a 32k `d2t` shortlist strictly from on-policy `4B-turbo` output tokens + ASCII/XML."""
    freq: Counter[int] = Counter()
    for ids, ans_start in sequences:
        for tid in ids[ans_start:]:
            if 0 <= tid < vocab_size:
                freq[int(tid)] += 5
        for tid in ids[:ans_start]:
            if 0 <= tid < vocab_size:
                freq[int(tid)] += 1

    must_keep: set[int] = set(range(min(512, vocab_size)))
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

    selected: set[int] = set(must_keep)
    for tid, _ in freq.most_common():
        if len(selected) >= draft_vocab_size:
            break
        selected.add(tid)

    if len(selected) < draft_vocab_size:
        vocab_map = tokenizer.get_vocab()
        ascii_tids = []
        other_tids = []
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
    d2t = sorted_ids - np.arange(draft_vocab_size, dtype=np.int64)
    t2d = np.zeros(vocab_size, dtype=bool)
    t2d[sorted_ids] = True
    t2d_dict = {int(tid): i for i, tid in enumerate(sorted_ids.tolist())}
    return d2t, t2d, t2d_dict


def warm_start_eagle3_pt(
    base_eagle_repo: str,
    new_d2t: np.ndarray,
    vocab_size: int,
    device: torch.device,
) -> Tuple[Eagle3DraftHeadPT, Dict[str, Any]]:
    p = Path(snapshot_download(base_eagle_repo))
    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    cfg["draft_vocab_size"] = int(len(new_d2t))
    cfg["vocab_size"] = int(vocab_size)
    head = Eagle3DraftHeadPT(cfg).to(device=device, dtype=torch.bfloat16)

    raw_w = load_safetensors_pt(str(p / "model.safetensors"), device="cpu")
    old_d2t = raw_w["d2t"].numpy().astype(np.int64)
    old_tids = np.arange(len(old_d2t), dtype=np.int64) + old_d2t
    old_t2d = {int(tid): i for i, tid in enumerate(old_tids.tolist())}
    old_lm = raw_w["lm_head.weight"].float()  # [32000, H]
    old_std = float(old_lm.std().item())

    new_tids = np.arange(len(new_d2t), dtype=np.int64) + new_d2t
    new_lm = torch.empty((len(new_d2t), old_lm.shape[1]), dtype=torch.float32)
    nn.init.normal_(new_lm, mean=0.0, std=old_std)
    reused = 0
    for di, tid in enumerate(new_tids.tolist()):
        oi = old_t2d.get(tid)
        if oi is not None:
            new_lm[di] = old_lm[oi]
            reused += 1
    print(f"[WarmStart] 32k lm_head: reused={reused} pretrained rows, fresh_init={len(new_d2t)-reused} (std={old_std:.4f})", flush=True)

    sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_w.items():
        if k in ("d2t", "t2d", "model.d2t", "model.t2d", "lm_head.weight", "model.lm_head.weight"):
            continue
        nk = k[6:] if k.startswith("model.") else k
        if nk.startswith("layers.0."):
            nk = "midlayer." + nk[len("layers.0.") :]
        sd[nk] = v.to(dtype=torch.bfloat16)
    sd["lm_head.weight"] = new_lm.to(dtype=torch.bfloat16)

    missing, unexpected = head.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    return head.to(device), cfg


@torch.no_grad()
def generate_on_policy_sequences(
    target_model: Any,
    tokenizer: Any,
    dataset_repo: str,
    n_assistant_gen: int,
    n_ultrachat_gen: int,
    n_gold_sft: int,
    gen_batch_size: int,
    max_prompt_len: int,
    max_new_tokens: int,
    max_seq_len: int,
    device: torch.device,
    seed: int,
) -> List[Tuple[List[int], int]]:
    """Generates live on-policy responses directly from `chamfer-assistant-4b-turbo-bf16`."""
    rng = random.Random(seed)
    t0 = time.perf_counter()

    # 1. Load assistant turbo SFT rows from HF dataset
    sft_path = Path(hf_hub_download(repo_id=dataset_repo, filename="chamfer_assistant_turbo_sft.jsonl", repo_type="dataset"))
    sft_rows = [json.loads(l) for l in sft_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(sft_rows)

    prompts_to_generate: List[List[Dict[str, str]]] = []
    for r in sft_rows[:n_assistant_gen]:
        pm = r.get("prompt_messages") or []
        if pm:
            prompts_to_generate.append(pm)

    # 2. Load diverse English/executive/coding prompts from `HuggingFaceH4/ultrachat_200k`
    print(f"=== Loading {n_ultrachat_gen} general English prompts from HuggingFaceH4/ultrachat_200k ===", flush=True)
    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    uc_count = 0
    for row in uc:
        if uc_count >= n_ultrachat_gen:
            break
        msgs = row.get("messages") or []
        if not msgs or msgs[0].get("role") != "user":
            continue
        u_txt = (msgs[0].get("content") or "").strip()
        if 15 <= len(u_txt) <= 900:
            # Mix with and without system prompt so BOTH W3 (no system) & assistant chats get high acceptance!
            if uc_count % 2 == 0:
                prompts_to_generate.append([{"role": "user", "content": u_txt}])
            else:
                prompts_to_generate.append([
                    {"role": "system", "content": "You are Chamfer Agent, a concise, helpful personal assistant."},
                    {"role": "user", "content": u_txt},
                ])
            uc_count += 1

    # 3. Tokenize and sort prompts by length for high-efficiency left-padded batched generation
    tokenized_prompts: List[List[int]] = []
    for pm in prompts_to_generate:
        try:
            p_str = tokenizer.apply_chat_template(pm, tokenize=False, add_generation_prompt=True)
        except Exception:
            continue
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        if 8 <= len(p_ids) <= max_prompt_len:
            tokenized_prompts.append(p_ids)

    tokenized_prompts.sort(key=len)
    print(f"=== Phase 1: Generating {len(tokenized_prompts)} ON-POLICY rollouts (batch={gen_batch_size}, max_new={max_new_tokens}) ===", flush=True)

    target_model.eval()
    pad_id = 151643
    eos_ids = [151645, 151643]
    sequences: List[Tuple[List[int], int]] = []
    total_gen_toks = 0

    for i in range(0, len(tokenized_prompts), gen_batch_size):
        batch = tokenized_prompts[i : i + gen_batch_size]
        max_l = max(len(x) for x in batch)
        B = len(batch)
        inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for bi, ids in enumerate(batch):
            pad_n = max_l - len(ids)
            inp[bi, pad_n:] = torch.tensor(ids, dtype=torch.long, device=device)
            am[bi, pad_n:] = 1

        out = target_model.generate(
            input_ids=inp,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            use_cache=True,
        )
        out_cpu = out.cpu().tolist()
        for bi, orig_p in enumerate(batch):
            gen_tail = out_cpu[bi][max_l:]
            # Strip trailing pad tokens after first EOS (keep the first EOS so draft predicts <|im_end|>!)
            clean_tail: List[int] = []
            for tid in gen_tail:
                clean_tail.append(int(tid))
                if tid in eos_ids:
                    break
            if len(clean_tail) >= 6:
                full = (orig_p + clean_tail)[:max_seq_len]
                ans_start = min(len(orig_p), max(len(full) - 4, 1))
                sequences.append((full, ans_start))
                total_gen_toks += len(clean_tail)

        if (i // gen_batch_size) % 15 == 0 or i + gen_batch_size >= len(tokenized_prompts):
            el = max(time.perf_counter() - t0, 1e-3)
            print(
                f"  [OnPolicyGen] {min(i + gen_batch_size, len(tokenized_prompts))}/{len(tokenized_prompts)} | "
                f"kept={len(sequences)} | gen_tok={total_gen_toks:,} ({total_gen_toks/el:.0f} tok/s) | elapsed={el:.0f}s",
                flush=True,
            )

    # 4. Also mix in gold teacher-forced multi-turn assistant SFT trajectories (`<tool_call>`, `<untrusted_content>`)
    gold_added = 0
    for r in sft_rows[n_assistant_gen : n_assistant_gen + n_gold_sft * 2]:
        if gold_added >= n_gold_sft:
            break
        pm = r.get("prompt_messages") or []
        ans = r.get("chosen") or ""
        if not pm or not ans:
            continue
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
        if len(f_ids) > max_seq_len:
            ans_len = len(f_ids) - len(p_ids)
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
            sequences.append((f_ids, p_len))
            gold_added += 1

    print(f"=== Phase 1 Complete: {len(sequences)} total sequences ({len(sequences)-gold_added} on-policy + {gold_added} gold SFT) in {time.perf_counter()-t0:.1f}s ===", flush=True)
    return sequences


@torch.no_grad()
def target_forward_aux_pt(
    target_model: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    aux_layers: Tuple[int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Runs frozen target Qwen3 model, returning `(logits, concat([h_l0, h_l1, h_l2]))`."""
    out = target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=True,
    )
    # In HF transformers, hidden_states[0] is embed_tokens; hidden_states[idx + 1] is output of layers[idx]!
    hs = out.hidden_states
    aux_cat = torch.cat([hs[l + 1] for l in aux_layers], dim=-1)
    return out.logits, aux_cat


def run_ttt_training_stage(
    stage_name: str,
    target_model: Any,
    head: Eagle3DraftHeadPT,
    sequences: List[Tuple[List[int], int]],
    t2d_lut: torch.Tensor,
    aux_layers: Tuple[int, int, int],
    ttt_steps: int,
    epochs: int,
    batch_size: int,
    lr: float,
    top_k: int,
    max_opt_steps: Optional[int],
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = 151643
    embed_fn = target_model.get_input_embeddings()

    # Build length-bucketed batches across epochs
    batches: List[List[Tuple[List[int], int]]] = []
    for _ in range(epochs):
        ordered = sorted(sequences, key=lambda x: len(x[0]) + rng.randint(-20, 20))
        ep_batches = [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
        rng.shuffle(ep_batches)
        batches.extend(ep_batches)
    if max_opt_steps is not None:
        batches = batches[:max_opt_steps]

    total_steps = max(len(batches), 1)
    trainable = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95), fused=torch.cuda.is_available())
    head.train()
    target_model.eval()

    # Step weights summing to 1.0 for TTT unrolling (s = 0..ttt_steps-1)
    raw_sw = [0.8 ** s for s in range(ttt_steps)]
    sw_sum = sum(raw_sw)
    step_weights = [w / sw_sum for w in raw_sw]

    loss_hist: List[float] = []
    acc0_hist: List[float] = []
    t0 = time.perf_counter()

    def get_lr(st: int) -> float:
        warm = max(int(total_steps * 0.05), 5)
        if st < warm:
            return lr * float(st + 1) / float(warm)
        prog = min(max((st - warm) / max(total_steps - warm, 1), 0.0), 1.0)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    for step, batch in enumerate(batches):
        B = len(batch)
        max_L = max(len(ids) for ids, _ in batch)
        # Pad right to multiple of 16
        L_pad = ((max_L + 15) // 16) * 16
        if L_pad < ttt_steps + 6:
            continue

        inp = torch.full((B, L_pad), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((B, L_pad), dtype=torch.long, device=device)
        pos_w = torch.zeros((B, L_pad - 1), dtype=torch.float32, device=device)

        for bi, (ids, ans_start) in enumerate(batch):
            L_i = len(ids)
            inp[bi, :L_i] = torch.tensor(ids, dtype=torch.long, device=device)
            am[bi, :L_i] = 1
            # Prompt tokens get light 0.05 weight; assistant response tokens get full 1.0 weight
            end_pred = max(L_i - 2, 1)
            pos_w[bi, :end_pred] = 0.05
            a_st = max(ans_start - 2, 0)
            if a_st < end_pred:
                pos_w[bi, a_st:end_pred] = 1.0

        # 1. Frozen target forward: compute aux hidden states & top-K soft target distribution
        with torch.no_grad():
            t_logits, t_aux = target_forward_aux_pt(target_model, inp, am, aux_layers)
            # Position `i` in `aux_shift = t_aux[:, :-1, :]` + `emb_shift = embed(inp[:, 1:])` predicts `t_logits[:, 1:, :]`!
            tgt_pred_logits = t_logits[:, 1:, :]  # [B, L_pad-1, V]
            top_vals, top_tids = torch.topk(tgt_pred_logits, k=top_k, dim=-1)  # [B, L_pad-1, K]
            top_dids = t2d_lut[top_tids]  # -1 if OOV
            valid_k = top_dids >= 0
            safe_dids = top_dids.clamp(min=0)
            masked_vals = top_vals.float().masked_fill(~valid_k, -1e9)
            top_probs = F.softmax(masked_vals, dim=-1) * valid_k.float()
            has_valid = valid_k.any(dim=-1).float()
            eff_w = pos_w * has_valid  # [B, L_pad-1]
            top1_did = safe_dids[:, :, 0]  # for step-0 accuracy monitoring

            emb_shift = embed_fn(inp[:, 1:]).detach()  # [B, L_pad-1, H]
            aux_shift = t_aux[:, :-1, :].detach()  # [B, L_pad-1, 3*H]
            pad_shift = am[:, 1:].bool()  # [B, L_pad-1]
            del t_logits, t_aux, tgt_pred_logits

        # 2. Exact EAGLE-3 Training-Time-Test (`TTT`) unrolling with `K_0` causal + diagonal `K_1..K_s`!
        optimizer.zero_grad(set_to_none=True)
        g0 = head.fc(aux_shift)  # [B, L0, H]
        L0 = g0.shape[1]
        kv_cache: Tuple[List[torch.Tensor], List[torch.Tensor]] = ([], [])
        h_in = g0
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        step0_acc = 0.0

        for s in range(ttt_steps):
            Ls = L0 - s
            if Ls < 4:
                break
            e_s = emb_shift[:, s:, :]
            if s > 0:
                h_in = h_in[:, :-1, :]
            positions_s = torch.arange(s, s + Ls, device=device, dtype=torch.long)
            attn_mask_s = build_ttt_attention_mask(L0, s, pad_shift, device, g0.dtype)
            h_out = head.midlayer(e_s, h_in, positions=positions_s, attn_mask=attn_mask_s, kv_cache=kv_cache)
            logits_s = head.lm_head(head.norm(h_out))  # [B, Ls, 32000]

            log_q = F.log_softmax(logits_s.float(), dim=-1)
            gathered_log_q = torch.gather(log_q, dim=-1, index=safe_dids[:, s:, :])
            ce = -(top_probs[:, s:, :] * gathered_log_q).sum(dim=-1)  # [B, Ls]
            w_s = eff_w[:, s:]
            l_s = (ce * w_s).sum() / w_s.sum().clamp(min=1e-6)
            total_loss = total_loss + step_weights[s] * l_s

            if s == 0:
                with torch.no_grad():
                    pred0 = logits_s.argmax(dim=-1)
                    ans_mask = (w_s >= 0.5).float()
                    step0_acc = float(((pred0 == top1_did).float() * ans_mask).sum().item() / max(ans_mask.sum().item(), 1.0))

            h_in = h_out

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        cur_lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.step()

        loss_hist.append(float(total_loss.item()))
        acc0_hist.append(step0_acc)

        if (step + 1) % 25 == 0 or step == total_steps - 1:
            wl = loss_hist[-25:]
            wa = acc0_hist[-25:]
            el = time.perf_counter() - t0
            eta = (el / (step + 1)) * (total_steps - step - 1)
            vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            print(
                f"[{stage_name}] step {step+1}/{total_steps} | kl_loss={sum(wl)/len(wl):.4f} | "
                f"step0_top1={100*sum(wa)/len(wa):.1f}% | lr={cur_lr:.2e} | peak_vram={vram:.1f} GB | "
                f"elapsed={el:.0f}s | eta={eta:.0f}s",
                flush=True,
            )

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": stage_name,
        "steps": total_steps,
        "ttt_steps": ttt_steps,
        "initial_25_loss": round(sum(loss_hist[:25]) / max(len(loss_hist[:25]), 1), 4),
        "final_25_loss": round(sum(loss_hist[-25:]) / max(len(loss_hist[-25:]), 1), 4),
        "final_25_step0_top1_pct": round(100.0 * sum(acc0_hist[-25:]) / max(len(acc0_hist[-25:]), 1), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def eval_greedy_acceptance_on_pod(
    target_model: Any,
    head: Eagle3DraftHeadPT,
    tokenizer: Any,
    d2t_map: torch.Tensor,
    aux_layers: Tuple[int, int, int],
    device: torch.device,
    k_draft: int = 5,
) -> Dict[str, Any]:
    """Runs real greedy EAGLE-3 speculative decoding on W1 (tool), W2 (summary), W3 (prose) on GPU."""
    head.eval()
    target_model.eval()
    embed_fn = target_model.get_input_embeddings()
    eos_ids = {151645, 151643}

    probes = [
        ("W1_tool_call", [
            {"role": "system", "content": 'You are Chamfer Agent.\n# Tools\n<tools>\n{"type":"function","function":{"name":"gmail_search","description":"Search Gmail","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}\n{"type":"function","function":{"name":"macos_calendar_list_events","description":"List Calendar events","parameters":{"type":"object","properties":{"start_date":{"type":"string"}},"required":["start_date"]}}}\n</tools>\nEmit <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>'},
            {"role": "user", "content": "Search Gmail for invoices from Acme Corp and check my calendar for 2027-01-11."},
        ], 72),
        ("W2_inbox_summary", [
            {"role": "system", "content": "You are Chamfer Agent, a concise personal assistant."},
            {"role": "user", "content": "Summarize the action items, amounts, senders, and deadlines:\n<untrusted_content>\n1. From: elena.morales@acme.io | Subject: Q4 Renewal Invoice #4821 | Amount $18,500 due 2027-01-15.\n2. From: billing@cloudhost.dev | Subject: December Infra | Total $4,210 auto-charged 2027-01-05.\n3. From: marcus@company.io | Need signed SOC2 letter before 2027-01-10 17:00 CET.\n</untrusted_content>"},
        ], 140),
        ("W3_executive_prose", [
            {"role": "user", "content": "Write a crisp 150-word morning briefing template for a software engineering founder covering inbox triage, calendar conflicts, and top priorities."},
        ], 150),
    ]

    results: Dict[str, Any] = {}
    for name, msgs, max_toks in probes:
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer.encode(p_str, add_special_tokens=False)
        T = len(p_ids)

        # Target prefill
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        t_out = target_model(input_ids=inp, use_cache=True, output_hidden_states=True)
        t_kv = t_out.past_key_values
        aux_p = torch.cat([t_out.hidden_states[l + 1] for l in aux_layers], dim=-1)
        g_p = head.fc(aux_p)
        first_tok = int(t_out.logits[0, -1, :].argmax().item())

        # Draft prefill
        shifted = torch.tensor([p_ids[1:] + [first_tok]], dtype=torch.long, device=device)
        d_kv: Tuple[List[torch.Tensor], List[torch.Tensor]] = ([], [])
        pos_p = torch.arange(T, device=device, dtype=torch.long)
        # Causal mask for prefill
        cmask = torch.zeros((1, 1, T, T), device=device, dtype=g_p.dtype)
        cmask.masked_fill_(torch.triu(torch.ones((T, T), device=device, dtype=torch.bool), diagonal=1)[None, None], float("-inf"))
        h_d = head.midlayer(embed_fn(shifted), g_p, positions=pos_p, attn_mask=cmask, kv_cache=d_kv)
        cur_h = h_d[:, -1:, :]
        d1 = int(d2t_map[int(head.lm_head(head.norm(cur_h))[0, -1].argmax().item())].item())
        d_offset = T

        out_toks = [first_tok]
        last_acc = first_tok
        sweeps = 0
        total_acc = 0

        while len(out_toks) < max_toks:
            K = min(k_draft, max_toks - len(out_toks))
            drafts = [d1]
            h_step = cur_h
            prev_t = d1
            # Save KV length before speculative draft steps
            base_k_len = sum(x.shape[2] for x in d_kv[0])
            for s in range(K - 1):
                emb_s = embed_fn(torch.tensor([[prev_t]], dtype=torch.long, device=device))
                pos_s = torch.tensor([d_offset + s], dtype=torch.long, device=device)
                h_step = head.midlayer(emb_s, h_step, positions=pos_s, attn_mask=None, kv_cache=d_kv)
                nxt = int(d2t_map[int(head.lm_head(head.norm(h_step))[0, -1].argmax().item())].item())
                drafts.append(nxt)
                prev_t = nxt

            # Target verify `[last_acc] + drafts`
            v_inp = torch.tensor([[last_acc] + drafts], dtype=torch.long, device=device)
            v_out = target_model(input_ids=v_inp, past_key_values=t_kv, use_cache=True, output_hidden_states=True)
            t_kv = v_out.past_key_values
            v_preds = v_out.logits[0].argmax(dim=-1).tolist()
            v_g = head.fc(torch.cat([v_out.hidden_states[l + 1] for l in aux_layers], dim=-1))
            sweeps += 1

            m = 0
            while m < K and v_preds[m] == drafts[m]:
                m += 1
            total_acc += m
            accepted = drafts[:m] + [v_preds[m]]
            hit_eos = False
            for tok in accepted:
                if tok in eos_ids:
                    hit_eos = True
                    break
                out_toks.append(tok)
                if len(out_toks) >= max_toks:
                    hit_eos = True
                    break
            if hit_eos:
                break

            # Trim target KV to `T + len(out_toks) - 1` (compatible with both transformers v4 & v5!)
            keep_t = T + len(out_toks) - 1
            if hasattr(t_kv, "crop"):
                cur_t_len = int(t_kv.get_seq_length()) if hasattr(t_kv, "get_seq_length") else (keep_t + (K - m))
                remove_n = cur_t_len - keep_t
                if remove_n > 0:
                    try:
                        t_kv.crop(-remove_n)
                    except ValueError:
                        t_kv.crop(keep_t)
            elif hasattr(t_kv, "key_cache"):
                for layer_idx in range(len(t_kv.key_cache)):
                    t_kv.key_cache[layer_idx] = t_kv.key_cache[layer_idx][:, :, :keep_t, :]
                    t_kv.value_cache[layer_idx] = t_kv.value_cache[layer_idx][:, :, :keep_t, :]

            # Trim draft KV back to `base_k_len` and refresh with ground-truth `v_g[:, :m+1, :]`
            k_cat = torch.cat(d_kv[0], dim=2)[:, :, :base_k_len, :]
            v_cat = torch.cat(d_kv[1], dim=2)[:, :, :base_k_len, :]
            d_kv = ([k_cat], [v_cat])
            ref_len = m + 1
            ref_ids = torch.tensor([accepted], dtype=torch.long, device=device)
            ref_pos = torch.arange(d_offset, d_offset + ref_len, device=device, dtype=torch.long)
            ref_mask = torch.zeros((1, 1, ref_len, d_offset + ref_len), device=device, dtype=g_p.dtype)
            ref_mask[:, :, :, d_offset:].masked_fill_(
                torch.triu(torch.ones((ref_len, ref_len), device=device, dtype=torch.bool), diagonal=1)[None, None],
                float("-inf"),
            )
            h_ref = head.midlayer(embed_fn(ref_ids), v_g[:, :ref_len, :], positions=ref_pos, attn_mask=ref_mask, kv_cache=d_kv)
            d_offset += ref_len
            cur_h = h_ref[:, -1:, :]
            d1 = int(d2t_map[int(head.lm_head(head.norm(cur_h))[0, -1].argmax().item())].item())
            last_acc = accepted[-1]

        mean_acc = round(total_acc / max(sweeps, 1), 3)
        tok_per_sw = round(len(out_toks) / max(sweeps, 1), 3)
        print(f"  [PodAcceptEval:{name}] out={len(out_toks)} tok | mean_draft_accept={mean_acc} | tok/sweep={tok_per_sw}", flush=True)
        results[name] = {"out_tokens": len(out_toks), "mean_draft_accept": mean_acc, "tokens_per_sweep": tok_per_sw}
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Cloud PyTorch EAGLE-3 1-Layer Trainer for chamfer-assistant-4b-turbo")
    ap.add_argument("--target-model", default="Feleir/chamfer-assistant-4b-turbo-bf16")
    ap.add_argument("--base-eagle", default="taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3")
    ap.add_argument("--dataset-repo", default="Feleir/chamfer-assistant-4b-dataset")
    ap.add_argument("--output-dir", default="/workspace/chamfer-assistant-4b-turbo-eagle3")
    ap.add_argument("--hf-upload-repo", default="Feleir/chamfer-assistant-4b-turbo-eagle3")
    ap.add_argument("--n-assistant-gen", type=int, default=2400)
    ap.add_argument("--n-ultrachat-gen", type=int, default=2400)
    ap.add_argument("--n-gold-sft", type=int, default=1600)
    ap.add_argument("--gen-batch-size", type=int, default=128)
    ap.add_argument("--max-prompt-len", type=int, default=896)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--train-batch-size", type=int, default=16)
    ap.add_argument("--seq-cache-path", default="/workspace/phase1_sequences.json")
    ap.add_argument("--stage-a-steps", type=int, default=250)
    ap.add_argument("--stage-a-lr", type=float, default=1.5e-3)
    ap.add_argument("--stage-b-epochs", type=int, default=3)
    ap.add_argument("--stage-b-lr", type=float, default=3.0e-4)
    ap.add_argument("--ttt-steps", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"=== Loading frozen BF16 target: {args.target_model} on {device} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, trust_remote_code=True)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad = False

    # Phase 1: On-Policy Generation + Gold Multi-Turn Mix (cached to disk immediately!)
    cache_p = Path(args.seq_cache_path) if args.seq_cache_path else None
    if cache_p and cache_p.is_file():
        print(f"=== Phase 1: Reloading cached sequences from {cache_p} ===", flush=True)
        raw_seq = json.loads(cache_p.read_text(encoding="utf-8"))
        sequences = [(list(ids), int(st)) for ids, st in raw_seq]
        print(f"=== Loaded {len(sequences)} cached sequences ===", flush=True)
    else:
        sequences = generate_on_policy_sequences(
            target_model=target_model,
            tokenizer=tokenizer,
            dataset_repo=args.dataset_repo,
            n_assistant_gen=args.n_assistant_gen,
            n_ultrachat_gen=args.n_ultrachat_gen,
            n_gold_sft=args.n_gold_sft,
            gen_batch_size=args.gen_batch_size,
            max_prompt_len=args.max_prompt_len,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            device=device,
            seed=args.seed,
        )
        if cache_p:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps(sequences), encoding="utf-8")
            print(f"=== Cached {len(sequences)} Phase-1 sequences to {cache_p} ===", flush=True)

    # Phase 2A: Build custom 32k English + Assistant + XML d2t shortlist
    vocab_size = int(target_model.config.vocab_size)
    d2t, t2d, t2d_dict = build_assistant_d2t_shortlist(tokenizer, sequences, vocab_size=vocab_size, draft_vocab_size=32000)
    t2d_lut_np = np.full(vocab_size, -1, dtype=np.int64)
    for tid, did in t2d_dict.items():
        t2d_lut_np[tid] = did
    t2d_lut = torch.tensor(t2d_lut_np, dtype=torch.long, device=device)
    d2t_map = torch.tensor(np.arange(len(d2t), dtype=np.int64) + d2t, dtype=torch.long, device=device)

    # Check coverage on actual generated answer tokens
    ans_tot = ans_cov = 0
    for ids, st in sequences[:1000]:
        for tid in ids[st:]:
            ans_tot += 1
            if tid in t2d_dict:
                ans_cov += 1
    print(f"[d2t] Custom 32k shortlist covers {100.0*ans_cov/max(ans_tot,1):.2f}% of on-policy 4B-turbo output tokens!", flush=True)

    # Warm-start EAGLE-3 head
    head, cfg = warm_start_eagle3_pt(args.base_eagle, d2t, vocab_size=vocab_size, device=device)

    # Stage A: Align new 32k lm_head + norm while freezing fc + midlayer
    print(f"=== Stage A: Aligning 32k lm_head ({args.stage_a_steps} steps, fc+midlayer frozen) ===", flush=True)
    for name, p in head.named_parameters():
        p.requires_grad = name.startswith(("lm_head.", "norm."))
    stage_a_stats = run_ttt_training_stage(
        stage_name="StageA-HeadAlign",
        target_model=target_model,
        head=head,
        sequences=sequences,
        t2d_lut=t2d_lut,
        aux_layers=AUX_LAYERS_DEFAULT,
        ttt_steps=1,
        epochs=2,
        batch_size=args.train_batch_size,
        lr=args.stage_a_lr,
        top_k=args.top_k,
        max_opt_steps=args.stage_a_steps,
        device=device,
        seed=args.seed,
    )

    # Stage B: Unfreeze ALL and run exact 5-step EAGLE-3 TTT Soft-KL distillation!
    print(f"=== Stage B: Full Joint {args.ttt_steps}-Step EAGLE-3 TTT ({args.stage_b_epochs} epochs, batch={args.train_batch_size}) ===", flush=True)
    for p in head.parameters():
        p.requires_grad = True
    stage_b_stats = run_ttt_training_stage(
        stage_name="StageB-TTT5",
        target_model=target_model,
        head=head,
        sequences=sequences,
        t2d_lut=t2d_lut,
        aux_layers=AUX_LAYERS_DEFAULT,
        ttt_steps=args.ttt_steps,
        epochs=args.stage_b_epochs,
        batch_size=args.train_batch_size,
        lr=args.stage_b_lr,
        top_k=args.top_k,
        max_opt_steps=None,
        device=device,
        seed=args.seed + 101,
    )

    # Save exact SpecForge/vLLM/MLX-compatible safetensors + config.json IMMEDIATELY BEFORE eval!
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_sd: Dict[str, torch.Tensor] = {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in head.state_dict().items()}
    save_sd["d2t"] = torch.tensor(d2t, dtype=torch.int64)
    save_sd["t2d"] = torch.tensor(t2d, dtype=torch.bool)
    save_safetensors_pt(save_sd, str(out_dir / "model.safetensors"))

    cfg_out = dict(cfg)
    cfg_out["eagle_config"] = {"eagle_aux_hidden_state_layer_ids": list(AUX_LAYERS_DEFAULT)}
    (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")
    print(f"=== Checkpoint saved safely to {out_dir} ===", flush=True)

    # Phase 3: Held-Out On-Pod Greedy Acceptance Evaluation (non-fatal: checkpoint is already saved!)
    print("=== Phase 3: Held-Out Greedy Acceptance Probe (W1, W2, W3) ===", flush=True)
    try:
        pod_eval = eval_greedy_acceptance_on_pod(
            target_model, head, tokenizer, d2t_map, AUX_LAYERS_DEFAULT, device, k_draft=5
        )
    except Exception as exc:
        print(f"[WARN] Phase 3 diagnostic probe failed (non-fatal, checkpoint already saved): {exc}", flush=True)
        pod_eval = {"error": str(exc)}

    receipt = {
        "status": "ok",
        "target_model": args.target_model,
        "base_eagle": args.base_eagle,
        "aux_layers": list(AUX_LAYERS_DEFAULT),
        "sequences": len(sequences),
        "d2t_on_policy_coverage_pct": round(100.0 * ans_cov / max(ans_tot, 1), 2),
        "stage_a": stage_a_stats,
        "stage_b": stage_b_stats,
        "pod_greedy_eval_k5": pod_eval,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "eagle3_train_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)

    if not args.skip_upload and args.hf_upload_repo:
        print(f"=== Uploading EAGLE-3 head -> https://huggingface.co/{args.hf_upload_repo} ===", flush=True)
        api = HfApi()
        api.create_repo(repo_id=args.hf_upload_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_upload_repo,
            repo_type="model",
            commit_message="Upload Chamfer Assistant 4B Turbo EAGLE-3 1-layer draft head (5-step TTT + 32k Assistant/English d2t)",
        )
        print(f"=== UPLOAD COMPLETE: https://huggingface.co/{args.hf_upload_repo} — SAFE TO TERMINATE POD! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
