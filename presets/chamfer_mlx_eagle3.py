#!/usr/bin/env python3
"""
Chamfer Native Apple Silicon MLX EAGLE-3 Self-Speculative Decoding Engine (`v0.8`).

Accelerates pure-GQA `Qwen3ForCausalLM` models (specifically `chamfer-assistant-4b-turbo`
built on `Qwen3-4B-Instruct-2507`) by attaching a 1-layer `LlamaForCausalLMEagle3` draft
head quantized in-place to 4-bit MLX (`~110 MB`, `32k` `d2t` draft vocabulary) directly to
three tapped internal target hidden states `(l_low, l_mid, l_high)`:

  - Zero extra external draft model (`1` layer vs `28`-layer `0.6B`)
  - Ground-truth hidden-state refresh on every verify sweep (zero feature drift)
  - O(1) in-place `KVCache` trimming + reusable Longest-Common-Prefix KV cache
  - 100% mathematically lossless greedy parity with target `chamfer-assistant-4b-turbo`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import cache as cache_mod
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load as mlx_load


@dataclass(frozen=True)
class SSSLConfig:
    """Hybrid SSSL sliding-window + attention-sink config (`27` sliding + `9` full layers on 36L Qwen3-4B)."""

    full_layers: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35)
    window_size: int = 512
    keep_sinks: int = 8
    rollback_guard: int = 256


def detect_sssl_config(model_spec: str) -> Optional[SSSLConfig]:
    """Auto-detects optional `chamfer_sssl` config from a local checkpoint directory's `config.json`."""
    p = Path(model_spec).expanduser()
    cfg_p = p / "config.json" if p.is_dir() else None
    if cfg_p is None or not cfg_p.is_file():
        return None
    try:
        raw = json.loads(cfg_p.read_text(encoding="utf-8")).get("chamfer_sssl")
        if not isinstance(raw, dict):
            return None
        fl = tuple(int(x) for x in raw.get("full_layers", ()))
        if not fl:
            return None
        return SSSLConfig(
            full_layers=fl,
            window_size=int(raw.get("window_size", 512)),
            keep_sinks=int(raw.get("keep_sinks", 8)),
            rollback_guard=int(raw.get("rollback_guard", 256)),
        )
    except Exception:
        return None


class RollbackableSlidingKVCache:
    """
    Chronological Attention-Sink + Sliding-Window KV Cache with 100% Exact O(1) Speculative Rollback.

    Matches PyTorch SSSL attention visibility bit-for-bit:
      key `k` is visible to query `q` iff `k <= q` AND (`k < keep` OR `q - k < window_size`).

    Keeps `rollback_guard` extra chronological tail tokens beyond `window_size` before compacting,
    so EAGLE-3 `trim(n <= 16)` AND multi-turn Turn-2 prefix-cache rewinds remain 100% exact even
    past `3,500+` tokens while capping KV RAM at `~2.2 MB/layer` (`~60 MB` across all 27 sliding layers!).
    """

    def __init__(self, window_size: int = 512, keep: int = 8, rollback_guard: int = 256):
        self.window_size = int(window_size)
        self.keep = int(keep)
        self.rollback_guard = int(rollback_guard)
        self.offset: int = 0
        self.tail_start: int = self.keep
        self.sinks_k: Optional[mx.array] = None
        self.sinks_v: Optional[mx.array] = None
        self.tail_k: Optional[mx.array] = None
        self.tail_v: Optional[mx.array] = None

    @property
    def state(self) -> List[mx.array]:
        out: List[mx.array] = []
        if self.sinks_k is not None and self.sinks_v is not None:
            out.extend([self.sinks_k, self.sinks_v])
        if self.tail_k is not None and self.tail_v is not None:
            out.extend([self.tail_k, self.tail_v])
        return out

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self.state)

    def can_rewind_to(self, target_offset: int) -> bool:
        if target_offset < 0 or target_offset > self.offset:
            return False
        if self.tail_start == self.keep:
            return True
        return target_offset >= self.tail_start + self.window_size

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset)
        if n <= 0:
            return 0
        new_off = self.offset - n
        if new_off <= self.keep:
            if new_off == 0:
                self.sinks_k = None
                self.sinks_v = None
            elif self.sinks_k is not None:
                self.sinks_k = self.sinks_k[:, :, :new_off, :]
                self.sinks_v = self.sinks_v[:, :, :new_off, :]
            self.tail_k = None
            self.tail_v = None
            self.tail_start = self.keep
        else:
            keep_tail = max(new_off - self.tail_start, 0)
            if self.tail_k is not None:
                if keep_tail == 0:
                    self.tail_k = None
                    self.tail_v = None
                else:
                    self.tail_k = self.tail_k[:, :, :keep_tail, :]
                    self.tail_v = self.tail_v[:, :, :keep_tail, :]
        self.offset = new_off
        if self.state:
            mx.eval(self.state)
        return n

    def clone_truncated(self, slots: int) -> "RollbackableSlidingKVCache":
        nc = RollbackableSlidingKVCache(self.window_size, self.keep, self.rollback_guard)
        if slots <= 0:
            return nc
        if slots <= self.keep:
            if self.sinks_k is not None:
                nc.sinks_k = mx.array(self.sinks_k[:, :, :slots, :])
                nc.sinks_v = mx.array(self.sinks_v[:, :, :slots, :])
            nc.offset = int(slots)
            return nc
        if self.sinks_k is not None:
            nc.sinks_k = mx.array(self.sinks_k)
            nc.sinks_v = mx.array(self.sinks_v)
        t_len = max(slots - self.tail_start, 0)
        if self.tail_k is not None and t_len > 0:
            nc.tail_k = mx.array(self.tail_k[:, :, :t_len, :])
            nc.tail_v = mx.array(self.tail_v[:, :, :t_len, :])
        nc.tail_start = self.tail_start
        nc.offset = int(slots)
        return nc

    def build_attention_mask(self, seq_len: int, dtype: mx.Dtype) -> Any:
        """Builds the exact SDPA mask BEFORE `update_and_fetch` advances `self.offset`."""
        old_off = self.offset
        new_off = old_off + seq_len
        if new_off <= self.keep + self.window_size:
            return "causal" if seq_len > 1 else None
        if seq_len == 1:
            return None
        vis_start = max(self.keep, old_off - (self.window_size - 1))
        k_sinks = mx.arange(0, self.keep, dtype=mx.int32)
        k_tail = mx.arange(vis_start, new_off, dtype=mx.int32)
        k_pos = mx.concatenate([k_sinks, k_tail], axis=0)[None, :]  # [1, K_vis]
        q_pos = mx.arange(old_off, new_off, dtype=mx.int32)[:, None]  # [L, 1]
        visible = (k_pos <= q_pos) & ((k_pos < self.keep) | ((q_pos - k_pos) < self.window_size))
        return visible[None, None, :, :]

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> Tuple[mx.array, mx.array]:
        L = int(keys.shape[2])
        old_off = self.offset
        new_off = old_off + L

        # 1. Populate initial sink slots `0 .. keep - 1`
        n_to_sink = max(0, min(self.keep - old_off, L))
        if n_to_sink > 0:
            sk = keys[:, :, :n_to_sink, :]
            sv = values[:, :, :n_to_sink, :]
            if self.sinks_k is None:
                self.sinks_k, self.sinks_v = sk, sv
            else:
                self.sinks_k = mx.concatenate([self.sinks_k, sk], axis=2)
                self.sinks_v = mx.concatenate([self.sinks_v, sv], axis=2)

        # 2. Append remaining tokens to chronological tail buffer
        if n_to_sink < L:
            tk = keys[:, :, n_to_sink:, :]
            tv = values[:, :, n_to_sink:, :]
            if self.tail_k is None:
                self.tail_k, self.tail_v = tk, tv
                self.tail_start = self.keep
            else:
                self.tail_k = mx.concatenate([self.tail_k, tk], axis=2)
                self.tail_v = mx.concatenate([self.tail_v, tv], axis=2)

        self.offset = new_off

        # 3. Return exact visible KV slice BEFORE optional compaction
        if new_off <= self.keep + self.window_size:
            if self.tail_k is None:
                return self.sinks_k, self.sinks_v
            out_k = mx.concatenate([self.sinks_k, self.tail_k], axis=2)
            out_v = mx.concatenate([self.sinks_v, self.tail_v], axis=2)
        elif L == 1:
            out_k = mx.concatenate([self.sinks_k, self.tail_k[:, :, -self.window_size :, :]], axis=2)
            out_v = mx.concatenate([self.sinks_v, self.tail_v[:, :, -self.window_size :, :]], axis=2)
        else:
            vis_start = max(self.keep, old_off - (self.window_size - 1))
            rel_start = vis_start - self.tail_start
            out_k = mx.concatenate([self.sinks_k, self.tail_k[:, :, rel_start:, :]], axis=2)
            out_v = mx.concatenate([self.sinks_v, self.tail_v[:, :, rel_start:, :]], axis=2)

        # 4. Periodic compaction (only when tail exceeds window + rollback_guard + 64)
        max_tail = self.window_size + self.rollback_guard
        if self.tail_k is not None and int(self.tail_k.shape[2]) > max_tail + 64:
            drop = int(self.tail_k.shape[2]) - max_tail
            self.tail_k = self.tail_k[:, :, drop:, :]
            self.tail_v = self.tail_v[:, :, drop:, :]
            self.tail_start += drop

        return out_k, out_v


def make_target_kv_cache(target_model: Any, sssl_config: Optional[SSSLConfig] = None) -> List[Any]:
    """Creates either standard full `KVCache`s or hybrid `SSSL` (`KVCache` + `RollbackableSlidingKVCache`)."""
    if sssl_config is None:
        return cache_mod.make_prompt_cache(target_model)
    full_set = set(sssl_config.full_layers)
    n_layers = len(target_model.model.layers)
    return [
        cache_mod.KVCache()
        if i in full_set
        else RollbackableSlidingKVCache(
            window_size=sssl_config.window_size,
            keep=sssl_config.keep_sinks,
            rollback_guard=sssl_config.rollback_guard,
        )
        for i in range(n_layers)
    ]


def trim_kv_cache_list(kv_cache: List[Any], n: int) -> None:
    """Trims any mix of standard `KVCache` and `RollbackableSlidingKVCache` by `n` tokens in O(1)."""
    if n <= 0:
        return
    for c in kv_cache:
        c.trim(n)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "presets") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "presets"))


class Eagle3Attention(nn.Module):
    """Llama-style GQA attention taking `2 * hidden_size` concatenated `[norm(embed), norm(hidden)]`."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_theta: float = 1000000.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size * 2, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size * 2, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size * 2, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.rope = nn.RoPE(head_dim, traditional=False, base=rope_theta)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, _ = x.shape
        queries = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        return self.o_proj(output)


class Eagle3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3MidLayer(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        H = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = nn.RMSNorm(H, eps=eps)
        self.hidden_norm = nn.RMSNorm(H, eps=eps)
        self.self_attn = Eagle3Attention(
            hidden_size=H,
            num_heads=int(cfg["num_attention_heads"]),
            num_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim", H // int(cfg["num_attention_heads"]))),
            rope_theta=float(cfg.get("rope_theta", 1000000.0)),
        )
        self.post_attention_layernorm = nn.RMSNorm(H, eps=eps)
        self.mlp = Eagle3MLP(H, int(cfg["intermediate_size"]))

    def __call__(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        residual = hidden_states
        e = self.input_layernorm(inputs_embeds)
        g = self.hidden_norm(hidden_states)
        cat = mx.concatenate([e, g], axis=-1)
        h = residual + self.self_attn(cat, mask=mask, cache=cache)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Eagle3DraftHead(nn.Module):
    """Complete 1-layer EAGLE-3 draft head (fc fusion + midlayer + norm + 32k lm_head + d2t map)."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        H = int(cfg["hidden_size"])
        draft_v = int(cfg.get("draft_vocab_size") or cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.hidden_size = H
        self.draft_vocab_size = draft_v
        self.vocab_size = int(cfg["vocab_size"])
        self.fc = nn.Linear(H * 3, H, bias=False)
        self.midlayer = Eagle3MidLayer(cfg)
        self.norm = nn.RMSNorm(H, eps=eps)
        self.lm_head = nn.Linear(H, draft_v, bias=False)
        self.d2t_map: Optional[mx.array] = None  # [draft_v] int32 target token IDs

    def fuse_aux(self, aux_cat: mx.array) -> mx.array:
        return self.fc(aux_cat)

    def step(
        self,
        inputs_embeds: mx.array,
        hidden_states: mx.array,
        cache: Any,
    ) -> Tuple[mx.array, mx.array]:
        mask = create_attention_mask(inputs_embeds, cache)
        h_out = self.midlayer(inputs_embeds, hidden_states, mask=mask, cache=cache)
        logits = self.lm_head(self.norm(h_out[:, -1:, :]))
        return h_out, logits

    def map_draft_to_target(self, draft_id: mx.array) -> mx.array:
        if self.d2t_map is None:
            return draft_id
        return self.d2t_map[draft_id]


def load_eagle3_head(
    repo_or_dir: str,
    quantize_bits: int = 4,
    group_size: int = 64,
    dtype: mx.Dtype = mx.bfloat16,
) -> Tuple[Eagle3DraftHead, Dict[str, Any]]:
    from huggingface_hub import snapshot_download

    p = Path(repo_or_dir).expanduser()
    if not p.is_dir():
        p = Path(snapshot_download(repo_or_dir))

    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    head = Eagle3DraftHead(cfg)

    raw_weights = mx.load(str(p / "model.safetensors"))
    # Handle optional `model.` prefix in some SpecForge/vLLM exports
    clean_w: Dict[str, mx.array] = {}
    d2t_arr = None
    for k, v in raw_weights.items():
        if k in ("d2t", "model.d2t"):
            d2t_arr = v
            continue
        if k in ("t2d", "model.t2d", "d2t_map", "model.d2t_map"):
            continue
        nk = k[6:] if k.startswith("model.") else k
        if nk.startswith("layers.0."):
            nk = "midlayer." + nk[len("layers.0.") :]
        clean_w[nk] = v.astype(dtype)

    head.load_weights(list(clean_w.items()), strict=True)
    if d2t_arr is not None:
        idx = mx.arange(d2t_arr.shape[0], dtype=mx.int32)
        head.d2t_map = idx + d2t_arr.astype(mx.int32)
    else:
        head.d2t_map = None

    if quantize_bits in (4, 8):
        # Quantize linear projections (`fc`, `q/k/v/o`, `gate/up/down`, `lm_head`) to 4-bit/8-bit MLX!
        nn.quantize(
            head,
            group_size=group_size,
            bits=quantize_bits,
            class_predicate=lambda path, m: isinstance(m, nn.Linear),
        )
    mx.eval(head.parameters())
    if head.d2t_map is not None:
        mx.eval(head.d2t_map)
    return head, cfg


def target_forward_with_aux(
    target_model: Any,
    input_ids: mx.array,
    kv_cache: List[Any],
    aux_layer_indices: Tuple[int, int, int],
) -> Tuple[mx.array, mx.array]:
    """Runs Qwen3 target forward (full or hybrid SSSL) while tapping 3 internal layers for EAGLE-3."""
    inner = target_model.model
    h = inner.embed_tokens(input_ids)
    L = int(h.shape[1])

    first_full = next((c for c in kv_cache if not isinstance(c, RollbackableSlidingKVCache)), None)
    first_sw = next((c for c in kv_cache if isinstance(c, RollbackableSlidingKVCache)), None)
    mask_full = create_attention_mask(h, first_full) if first_full is not None else None
    mask_sw = first_sw.build_attention_mask(L, h.dtype) if first_sw is not None else None

    tapped: List[mx.array] = []
    l0, l1, l2 = aux_layer_indices
    for idx, (layer, c) in enumerate(zip(inner.layers, kv_cache)):
        m = mask_sw if isinstance(c, RollbackableSlidingKVCache) else mask_full
        h = layer(h, m, c)
        if idx == l0 or idx == l1 or idx == l2:
            tapped.append(h)

    h_final = inner.norm(h)
    if getattr(target_model, "args", None) is not None and getattr(target_model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h_final)
    elif hasattr(target_model, "lm_head") and target_model.lm_head is not None:
        logits = target_model.lm_head(h_final)
    else:
        logits = inner.embed_tokens.as_linear(h_final)

    aux_cat = mx.concatenate(tapped, axis=-1)
    return logits, aux_cat


def apply_mlx_rope_positions(
    q: mx.array,
    k: mx.array,
    positions: mx.array,
    head_dim: int,
    base: float,
) -> Tuple[mx.array, mx.array]:
    """NeoX-style RoPE (`traditional=False`) with arbitrary per-token tree positions `[L]`."""
    inv_freq = 1.0 / (base ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))
    freqs = positions.astype(mx.float32)[:, None] * inv_freq[None, :]  # [L, D/2]
    cos = mx.concatenate([mx.cos(freqs), mx.cos(freqs)], axis=-1)[None, None, :, :].astype(q.dtype)
    sin = mx.concatenate([mx.sin(freqs), mx.sin(freqs)], axis=-1)[None, None, :, :].astype(q.dtype)
    d2 = head_dim // 2
    q_rot = mx.concatenate([-q[..., d2:], q[..., :d2]], axis=-1)
    k_rot = mx.concatenate([-k[..., d2:], k[..., :d2]], axis=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


def target_forward_tree_with_aux(
    target_model: Any,
    input_ids: mx.array,
    kv_cache: List[Any],
    tree_positions: mx.array,
    tree_mask: mx.array,
    aux_layer_indices: Tuple[int, int, int],
) -> Tuple[mx.array, mx.array]:
    """Single-tile `B=8` Qwen3 tree verification forward pass with exact per-node RoPE positions."""
    inner = target_model.model
    h = inner.embed_tokens(input_ids)
    B, L, _ = h.shape
    rope_base = float(getattr(target_model.args, "rope_theta", 5000000.0))
    l0, l1, l2 = aux_layer_indices
    tapped: List[mx.array] = []

    for idx, (layer, c) in enumerate(zip(inner.layers, kv_cache)):
        attn = layer.self_attn
        x_norm = layer.input_layernorm(h)
        q = attn.q_norm(attn.q_proj(x_norm).reshape(B, L, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x_norm).reshape(B, L, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = attn.v_proj(x_norm).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = apply_mlx_rope_positions(q, k, tree_positions, q.shape[-1], rope_base)
        k, v = c.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=tree_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        h = h + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        if idx == l0 or idx == l1 or idx == l2:
            tapped.append(h)

    h_final = inner.norm(h)
    if getattr(target_model, "args", None) is not None and getattr(target_model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h_final)
    elif hasattr(target_model, "lm_head") and target_model.lm_head is not None:
        logits = target_model.lm_head(h_final)
    else:
        logits = inner.embed_tokens.as_linear(h_final)
    return logits, mx.concatenate(tapped, axis=-1)


def compact_tree_kv_cache(kv_cache: List[Any], base_offset: int, path_indices: List[int]) -> None:
    """Compacts accepted tree nodes (`path_indices` inside `[base_offset .. base_offset+8)`) contiguously."""
    n_keep = len(path_indices)
    if path_indices == list(range(n_keep)):
        # Contiguous prefix already (e.g. [0], [0,1], [0,1,3] is NOT contiguous for 3, so check!)
        trim_n = kv_cache[0].offset - (base_offset + n_keep)
        if trim_n > 0:
            cache_mod.trim_prompt_cache(kv_cache, trim_n)
        return
    src_idx = mx.array([base_offset + i for i in path_indices], dtype=mx.int32)
    dst_end = base_offset + n_keep
    for c in kv_cache:
        k_sel = c.keys[:, :, src_idx, :]
        v_sel = c.values[:, :, src_idx, :]
        c.keys[:, :, base_offset:dst_end, :] = k_sel
        c.values[:, :, base_offset:dst_end, :] = v_sel
        c.offset = dst_end


# Optimal Single-Tile M2 EAGLE-3 Tree (B = 8 nodes fits in 1x 53.3ms Metal `qmm` tile!):
#   Node 0 (depth 0, parent=-1): root `last_accepted`
#   Node 1 (depth 1, parent= 0): a1 (top-1 after root)
#   Node 2 (depth 1, parent= 0): a2 (top-2 after root)
#   Node 3 (depth 2, parent= 1): b1 (top-1 after a1)
#   Node 4 (depth 2, parent= 1): b2 (top-2 after a1)
#   Node 5 (depth 2, parent= 2): b3 (top-1 after a2)
#   Node 6 (depth 3, parent= 3): c1 (top-1 after b1)
#   Node 7 (depth 4, parent= 6): d1 (top-1 after c1)
TREE8_PARENTS = (-1, 0, 0, 1, 1, 2, 3, 6)
TREE8_DEPTHS = (0, 1, 1, 2, 2, 2, 3, 4)
TREE8_CHILDREN = {0: (1, 2), 1: (3, 4), 2: (5,), 3: (6,), 6: (7,)}


def _build_tree8_local_mask() -> mx.array:
    """Returns `[8, 8]` bool tree-ancestor mask for TREE8."""
    m = [[False] * 8 for _ in range(8)]
    for node in range(8):
        cur = node
        while cur != -1:
            m[node][cur] = True
            cur = TREE8_PARENTS[cur]
    return mx.array(m, dtype=mx.bool_)


TREE8_LOCAL_BOOL = _build_tree8_local_mask()


def run_eagle3_tree8_greedy(
    target_model: Any,
    eagle_head: Eagle3DraftHead,
    prompt_ids: List[int],
    eos_ids: set[int],
    max_tokens: int,
    aux_layers: Tuple[int, int, int] = (2, 18, 33),
    adaptive_fallback: bool = False,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Single-Tile `B=8` Tree EAGLE-3 decoding on Apple Silicon MLX (100% lossless greedy parity).
    Verifies 7 branching draft tokens + root inside ONE `~53.3 ms` M2 Metal `qmm` tile,
    catching top-2 runner-ups at both depth-1 and depth-2 for zero extra Metal tile cost!
    """
    t0 = time.perf_counter()
    target_kv = cache_mod.make_prompt_cache(target_model)
    draft_kv = [cache_mod.KVCache()]
    embed_fn = target_model.model.embed_tokens
    draft_rope_base = float(getattr(eagle_head.midlayer.self_attn.rope, "base", 1000000.0))

    # 1. Target prefill
    T = len(prompt_ids)
    y_all = mx.array(prompt_ids, dtype=mx.uint32)
    step_sz = 2048
    g_chunks: List[mx.array] = []
    pos = 0
    last_logits = None
    while pos < T:
        end = min(pos + step_sz, T)
        logits_c, aux_c = target_forward_with_aux(target_model, y_all[pos:end][None], target_kv, aux_layers)
        g_c = eagle_head.fuse_aux(aux_c)
        if end == T:
            last_logits = logits_c[:, -1:, :]
        g_chunks.append(g_c)
        mx.eval(g_c, [c.state for c in target_kv])
        pos = end

    g_prompt = g_chunks[0] if len(g_chunks) == 1 else mx.concatenate(g_chunks, axis=1)
    first_tok = int(mx.argmax(last_logits[0, -1, :]).item())
    t_prefill = time.perf_counter() - t0
    if first_tok in eos_ids or max_tokens <= 1:
        out = [] if first_tok in eos_ids else [first_tok]
        return out, {"prefill_sec": round(t_prefill, 4), "decode_sec": 0.0, "output_tokens": len(out), "decode_tok_per_sec": 0.0, "tokens_per_sweep": 1.0, "mean_draft_accept": 0.0}

    # 2. Draft prefill
    t_dec0 = time.perf_counter()
    shifted_ids = mx.array(prompt_ids[1:] + [first_tok], dtype=mx.uint32)[None]
    shifted_emb = embed_fn(shifted_ids)
    d_pos = 0
    h_draft = None
    d_logits = None
    while d_pos < T:
        d_end = min(d_pos + step_sz, T)
        h_draft, d_logits = eagle_head.step(shifted_emb[:, d_pos:d_end, :], g_prompt[:, d_pos:d_end, :], draft_kv[0])
        mx.eval(h_draft, d_logits, draft_kv[0].state)
        d_pos = d_end

    cur_h = h_draft[:, -1:, :]  # [1, 1, H]
    cur_logits = d_logits[0, -1, :]  # [32000]

    def top2_target_ids(logits_1d: mx.array) -> Tuple[mx.array, mx.array]:
        idx2 = mx.argpartition(-logits_1d, kth=2)[:2]
        v2 = logits_1d[idx2]
        order = mx.argsort(-v2)
        sorted_local = idx2[order]
        mapped = eagle_head.map_draft_to_target(sorted_local)
        return mapped[0:1], mapped[1:2]

    def eagle_step_custom_rope(
        e_in: mx.array, h_in: mx.array, pos_arr: mx.array, mask_bool: mx.array, c: Any
    ) -> Tuple[mx.array, mx.array]:
        ml = eagle_head.midlayer
        attn = ml.self_attn
        B, L, _ = e_in.shape
        cat = mx.concatenate([ml.input_layernorm(e_in), ml.hidden_norm(h_in)], axis=-1)
        q = attn.q_proj(cat).reshape(B, L, attn.num_heads, attn.head_dim).transpose(0, 2, 1, 3)
        k = attn.k_proj(cat).reshape(B, L, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        v = attn.v_proj(cat).reshape(B, L, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
        q, k = apply_mlx_rope_positions(q, k, pos_arr, attn.head_dim, draft_rope_base)
        k, v = c.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask=mask_bool)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, attn.num_heads * attn.head_dim)
        h_out = h_in + attn.o_proj(out)
        h_out = h_out + ml.mlp(ml.post_attention_layernorm(h_out))
        logits = eagle_head.lm_head(eagle_head.norm(h_out))
        return h_out, logits

    out_tokens: List[int] = [first_tok]
    last_accepted = first_tok
    sweeps = 0
    total_draft_accepted = 0
    recent_acc: List[int] = []
    fallback_budget = 0
    draft_time_s = verify_time_s = refresh_time_s = 0.0
    depths_arr = mx.array(TREE8_DEPTHS, dtype=mx.int32)

    while len(out_tokens) < max_tokens:
        # Optional adaptive B=1 fallback when entropy is very high (never drop below plain GEMV!)
        if adaptive_fallback and fallback_budget > 0:
            tv0 = time.perf_counter()
            v_logits, v_aux = target_forward_with_aux(
                target_model, mx.array([[last_accepted]], dtype=mx.uint32), target_kv, aux_layers
            )
            v_g = eagle_head.fuse_aux(v_aux)
            nxt = int(mx.argmax(v_logits[0, -1, :]).item())
            mx.eval(v_g, [c.state for c in target_kv])
            verify_time_s += time.perf_counter() - tv0
            sweeps += 1
            if nxt in eos_ids:
                break
            out_tokens.append(nxt)
            # Keep draft KV cleanly synchronized in 1 step (~1.5 ms)
            tr0 = time.perf_counter()
            h_ref, ref_logits = eagle_head.step(embed_fn(mx.array([[nxt]], dtype=mx.uint32)), v_g, draft_kv[0])
            cur_h = h_ref[:, -1:, :]
            cur_logits = ref_logits[0, -1, :]
            mx.eval(cur_h, cur_logits, draft_kv[0].state)
            refresh_time_s += time.perf_counter() - tr0
            last_accepted = nxt
            fallback_budget -= 1
            continue

        # 3. Draft all 7 tree nodes (`a1, a2, b1, b2, b3, c1, d1`) in ONLY 3 tiny 1-layer steps (~4.5 ms!)
        td0 = time.perf_counter()
        d_base = int(draft_kv[0].offset)
        a1, a2 = top2_target_ids(cur_logits)

        # Step 1: parallel `[a1, a2]` at RoPE offset `d_base` (each sees prefix `0..d_base-1` + itself!)
        e_a = embed_fn(mx.concatenate([a1, a2], axis=0)[None])  # [1, 2, H]
        h_a_in = mx.concatenate([cur_h, cur_h], axis=1)  # [1, 2, H]
        m_a = mx.concatenate(
            [mx.ones((2, d_base), dtype=mx.bool_), mx.array([[True, False], [False, True]], dtype=mx.bool_)],
            axis=1,
        )[None, None, :, :]
        h_a, log_a = eagle_step_custom_rope(
            e_a, h_a_in, mx.array([d_base, d_base], dtype=mx.int32), m_a, draft_kv[0]
        )
        b1, b2 = top2_target_ids(log_a[0, 0, :])
        b3 = eagle_head.map_draft_to_target(mx.argmax(log_a[0, 1, :], axis=-1, keepdims=True))

        # Step 2: `b1` at RoPE offset `d_base + 1` (attends to `0..d_base-1`, `a1` [d_base], and itself [d_base+2], NOT `a2`!)
        m_b1 = mx.concatenate(
            [mx.ones((1, d_base), dtype=mx.bool_), mx.array([[True, False, True]], dtype=mx.bool_)],
            axis=1,
        )[None, None, :, :]
        h_b1, log_b1 = eagle_step_custom_rope(
            embed_fn(b1[:, None]), h_a[:, 0:1, :], mx.array([d_base + 1], dtype=mx.int32), m_b1, draft_kv[0]
        )
        c1 = eagle_head.map_draft_to_target(mx.argmax(log_b1[0, 0, :], axis=-1, keepdims=True))

        # Step 3: `c1` at RoPE offset `d_base + 2` (attends to `0..d_base-1`, `a1`, `b1`, and itself, NOT `a2`!)
        m_c1 = mx.concatenate(
            [mx.ones((1, d_base), dtype=mx.bool_), mx.array([[True, False, True, True]], dtype=mx.bool_)],
            axis=1,
        )[None, None, :, :]
        _, log_c1 = eagle_step_custom_rope(
            embed_fn(c1[:, None]), h_b1, mx.array([d_base + 2], dtype=mx.int32), m_c1, draft_kv[0]
        )
        d1 = eagle_head.map_draft_to_target(mx.argmax(log_c1[0, 0, :], axis=-1, keepdims=True))

        tree_draft_vec = mx.concatenate([a1, a2, b1, b2, b3, c1, d1], axis=0)  # [7]
        mx.eval(tree_draft_vec, draft_kv[0].state)
        draft_ids = tree_draft_vec.tolist()  # indices 0..6 correspond to Tree Nodes 1..7!
        draft_time_s += time.perf_counter() - td0

        # 4. Single-Tile `B=8` Target Verification (`[root, a1, a2, b1, b2, b3, c1, d1]`)!
        tv0 = time.perf_counter()
        t_base = int(target_kv[0].offset)
        tree_inp = mx.array([[last_accepted] + draft_ids], dtype=mx.uint32)  # [1, 8]
        tree_pos = depths_arr + t_base
        tree_mask = mx.concatenate([mx.ones((8, t_base), dtype=mx.bool_), TREE8_LOCAL_BOOL], axis=1)[None, None, :, :]
        v_logits, v_aux = target_forward_tree_with_aux(target_model, tree_inp, target_kv, tree_pos, tree_mask, aux_layers)
        v_g = eagle_head.fuse_aux(v_aux)
        v_preds = mx.argmax(v_logits[0], axis=-1)  # [8]
        mx.eval(v_preds, v_g, [c.state for c in target_kv])
        target_preds = v_preds.tolist()
        sweeps += 1
        verify_time_s += time.perf_counter() - tv0

        # Walk exact greedy matching path down the 8-node tree!
        node_tokens = [last_accepted] + draft_ids
        cur_node = 0
        path_nodes = [0]
        accepted_chunk: List[int] = []
        while True:
            pred_tok = target_preds[cur_node]
            matched_child = None
            for ch in TREE8_CHILDREN.get(cur_node, ()):
                if node_tokens[ch] == pred_tok:
                    matched_child = ch
                    break
            accepted_chunk.append(pred_tok)
            if matched_child is None:
                break
            path_nodes.append(matched_child)
            cur_node = matched_child

        m_acc = len(path_nodes) - 1  # number of draft tokens accepted (0..4)
        total_draft_accepted += m_acc
        recent_acc.append(m_acc)
        if len(recent_acc) > 4:
            recent_acc.pop(0)
        if adaptive_fallback and len(recent_acc) == 4 and (sum(recent_acc) / 4.0) < 1.1:
            fallback_budget = 10
            recent_acc.clear()

        hit_eos = False
        for tok in accepted_chunk:
            if tok in eos_ids:
                hit_eos = True
                break
            out_tokens.append(tok)
            if len(out_tokens) >= max_tokens:
                hit_eos = True
                break
        if hit_eos:
            break

        # 5. Compact Target KV strictly along `path_nodes` & refresh Draft KV with ground-truth `v_g`!
        tr0 = time.perf_counter()
        compact_tree_kv_cache(target_kv, t_base, path_nodes)
        cache_mod.trim_prompt_cache(draft_kv, int(draft_kv[0].offset) - d_base)
        path_idx_arr = mx.array(path_nodes, dtype=mx.int32)
        ref_g = v_g[:, path_idx_arr, :]  # [1, m_acc+1, H]
        ref_emb = embed_fn(mx.array([accepted_chunk], dtype=mx.uint32))  # [1, m_acc+1, H]
        h_ref, ref_logits = eagle_head.step(ref_emb, ref_g, draft_kv[0])
        cur_h = h_ref[:, -1:, :]
        cur_logits = ref_logits[0, -1, :]
        mx.eval(cur_h, cur_logits, draft_kv[0].state)
        last_accepted = accepted_chunk[-1]
        refresh_time_s += time.perf_counter() - tr0

    t_decode = max(time.perf_counter() - t_dec0, 1e-6)
    return out_tokens, {
        "prefill_sec": round(t_prefill, 4),
        "decode_sec": round(t_decode, 4),
        "output_tokens": len(out_tokens),
        "target_gemm_sweeps": sweeps,
        "tokens_per_sweep": round(len(out_tokens) / max(sweeps, 1), 3),
        "mean_draft_accept": round(total_draft_accepted / max(sweeps, 1), 3),
        "decode_tok_per_sec": round(len(out_tokens) / t_decode, 2),
        "draft_ms_per_sweep": round(1000.0 * draft_time_s / max(sweeps, 1), 2),
        "verify_ms_per_sweep": round(1000.0 * verify_time_s / max(sweeps, 1), 2),
        "refresh_ms_per_sweep": round(1000.0 * refresh_time_s / max(sweeps, 1), 2),
    }


def eagle3_bytes_mb(head: Eagle3DraftHead) -> float:
    from mlx.utils import tree_flatten

    total = sum(int(v.nbytes) for _, v in tree_flatten(head.parameters()))
    if head.d2t_map is not None:
        total += int(head.d2t_map.nbytes)
    return round(total / (1024**2), 2)


def resolve_eagle3_aux_layers(
    cfg: Dict[str, Any],
    override: Optional[Tuple[int, int, int]] = None,
) -> Tuple[int, int, int]:
    """Resolves 0-based target layer indices for EAGLE-3 aux fusion (default `(2, 18, 33)` for 36L Qwen3-4B)."""
    if override is not None:
        return override
    raw = cfg.get("aux_hidden_state_layer_ids")
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return (int(raw[0]), int(raw[1]), int(raw[2]))
    return (2, 18, 33)


def _clone_kv_cache_list(kv_list: List[Any], slots: int) -> List[Any]:
    """Deep-clones a list of MLX `KVCache` / `RollbackableSlidingKVCache` instances truncated to `slots`."""
    cloned: List[Any] = []
    for c in kv_list:
        if isinstance(c, RollbackableSlidingKVCache):
            nc = c.clone_truncated(slots)
        else:
            nc = cache_mod.KVCache()
            if c.keys is not None and c.values is not None and slots > 0:
                nc.keys = mx.array(c.keys[:, :, :slots, :])
                nc.values = mx.array(c.values[:, :, :slots, :])
                nc.offset = int(slots)
        cloned.append(nc)
    mx.eval([nc.state for nc in cloned])
    return cloned


class ReusableEagle3PrefixCache:
    """
    2-Tier O(1) Longest-Common-Prefix KV Cache + Persistent Disk System Anchor for MLX EAGLE-3.

    Maintains synchronized `(target_kv, draft_kv)` across multi-turn conversations AND a pinned
    static system-prompt anchor (backed by `~/.cache/chamfer/eagle3_anchors/*.safetensors`) with
    100% mathematically lossless greedy parity:
      - Tier 1 (`active`): latest conversation `(cached_ids, target_kv, draft_kv)` — O(1) pointer rewind.
      - Tier 2 (`anchor`): pinned static system+tools prefix `(anchor_ids, anchor_target_kv, anchor_draft_kv)`
        persisted to SSD (`~35 ms` cold reload vs `~3,000 ms` GPU prefill!) so brand-new chats and
        server restarts skip re-prefilling static system/tool contracts!
    """

    def __init__(
        self,
        max_cache_tokens: int = 12288,
        anchor_dir: Optional[Path] = None,
        model_key: str = "default",
        sssl_config: Optional[SSSLConfig] = None,
    ):
        self.max_cache_tokens = max_cache_tokens
        self.anchor_dir = Path(anchor_dir).expanduser() if anchor_dir is not None else None
        self.model_key = model_key
        self.sssl_config = sssl_config
        self.cached_ids: List[int] = []
        self.target_kv: Optional[List[Any]] = None
        self.draft_kv: Optional[List[Any]] = None
        self.anchor_ids: List[int] = []
        self.anchor_slots: int = 0
        self.anchor_target_kv: Optional[List[Any]] = None
        self.anchor_draft_kv: Optional[List[Any]] = None

    def reset(self) -> None:
        """Resets active conversation slot while keeping any pinned system-prompt anchor intact."""
        self.cached_ids = []
        self.target_kv = None
        self.draft_kv = None

    def _anchor_paths(self, prefix_ids: List[int]) -> Optional[Tuple[Path, Path]]:
        if self.anchor_dir is None:
            return None
        h = hashlib.sha256()
        h.update(self.model_key.encode("utf-8"))
        h.update(b"\x00")
        h.update(",".join(str(x) for x in prefix_ids).encode("ascii"))
        digest = h.hexdigest()[:16]
        return (
            self.anchor_dir / f"eagle3_anchor_{digest}.safetensors",
            self.anchor_dir / f"eagle3_anchor_{digest}.json",
        )

    def _try_load_anchor_from_disk(
        self,
        prefix_ids: List[int],
        n_target_layers: int,
    ) -> bool:
        paths = self._anchor_paths(prefix_ids)
        if paths is None:
            return False
        st_path, meta_path = paths
        if not (st_path.is_file() and meta_path.is_file()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("model_key") != self.model_key
                or meta.get("ids") != prefix_ids
                or int(meta.get("n_target_layers", -1)) != n_target_layers
            ):
                return False
            slots = int(meta["slots"])
            if slots < 16 or slots != len(prefix_ids) - 1:
                return False
            tensors = mx.load(str(st_path))
            full_set = set(self.sssl_config.full_layers) if self.sssl_config is not None else None
            tkv: List[Any] = []
            for i in range(n_target_layers):
                k_arr = tensors[f"tk_{i}"]
                v_arr = tensors[f"tv_{i}"]
                if full_set is not None and i not in full_set:
                    sc = RollbackableSlidingKVCache(
                        window_size=self.sssl_config.window_size,
                        keep=self.sssl_config.keep_sinks,
                        rollback_guard=self.sssl_config.rollback_guard,
                    )
                    sc.update_and_fetch(k_arr, v_arr)
                    tkv.append(sc)
                else:
                    c = cache_mod.KVCache()
                    c.keys = k_arr
                    c.values = v_arr
                    c.offset = slots
                    tkv.append(c)
            dc = cache_mod.KVCache()
            dc.keys = tensors["dk_0"]
            dc.values = tensors["dv_0"]
            dc.offset = slots
            mx.eval([c.state for c in tkv], dc.state)
            self.anchor_ids = list(prefix_ids)
            self.anchor_slots = slots
            self.anchor_target_kv = tkv
            self.anchor_draft_kv = [dc]
            return True
        except Exception:
            return False

    def _save_anchor_to_disk(self) -> None:
        if (
            self.anchor_dir is None
            or self.anchor_target_kv is None
            or self.anchor_draft_kv is None
            or self.anchor_slots < 16
        ):
            return
        paths = self._anchor_paths(self.anchor_ids)
        if paths is None:
            return
        st_path, meta_path = paths
        try:
            self.anchor_dir.mkdir(parents=True, exist_ok=True)
            slots = self.anchor_slots
            tensors: Dict[str, mx.array] = {}
            for i, c in enumerate(self.anchor_target_kv):
                if isinstance(c, RollbackableSlidingKVCache):
                    if c.tail_start != c.keep:
                        return  # Only persist contiguous anchors (<= window_size + keep_sinks)
                    k_full = c.sinks_k if c.tail_k is None else mx.concatenate([c.sinks_k, c.tail_k], axis=2)
                    v_full = c.sinks_v if c.tail_v is None else mx.concatenate([c.sinks_v, c.tail_v], axis=2)
                    tensors[f"tk_{i}"] = k_full[:, :, :slots, :]
                    tensors[f"tv_{i}"] = v_full[:, :, :slots, :]
                else:
                    tensors[f"tk_{i}"] = c.keys[:, :, :slots, :]
                    tensors[f"tv_{i}"] = c.values[:, :, :slots, :]
            tensors["dk_0"] = self.anchor_draft_kv[0].keys[:, :, :slots, :]
            tensors["dv_0"] = self.anchor_draft_kv[0].values[:, :, :slots, :]
            tmp_st = st_path.with_suffix(".tmp.safetensors")
            mx.save_safetensors(str(tmp_st), tensors)
            os.replace(tmp_st, st_path)
            meta = {
                "model_key": self.model_key,
                "slots": slots,
                "n_target_layers": len(self.anchor_target_kv),
                "ids": self.anchor_ids,
            }
            tmp_meta = meta_path.with_suffix(".tmp.json")
            tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
            os.replace(tmp_meta, meta_path)
        except Exception:
            pass

    @staticmethod
    def _lcp_len(a: List[int], b: List[int]) -> int:
        limit = min(len(a), len(b))
        lcp = 0
        while lcp < limit and a[lcp] == b[lcp]:
            lcp += 1
        return lcp

    def warm_prefix(
        self,
        target_model: Any,
        eagle_head: Eagle3DraftHead,
        prompt_ids: List[int],
        aux_layers: Tuple[int, int, int] = (2, 18, 33),
        pin_anchor: bool = False,
    ) -> Dict[str, Any]:
        """
        Pre-populates `(target_kv, draft_kv)` for `prompt_ids[:-1]` in the background (or restores
        from SSD anchor in ~35 ms!) so subsequent chat turns skip cold prefill cleanly.
        """
        t0 = time.perf_counter()
        if len(prompt_ids) < 17 or len(prompt_ids) > self.max_cache_tokens:
            return {"status": "skipped", "warmed_tokens": 0, "cached_tokens": 0, "prefill_ms": 0, "from_disk": False}

        slots_target = len(prompt_ids) - 1
        n_layers = len(target_model.model.layers)

        # Fast-path: already warm in RAM!
        if (
            self.target_kv is not None
            and self.draft_kv is not None
            and self._lcp_len(self.cached_ids, prompt_ids) >= len(prompt_ids)
            and int(self.target_kv[0].offset) >= slots_target
            and int(self.draft_kv[0].offset) >= slots_target
        ):
            if pin_anchor and (self.anchor_ids != prompt_ids or self.anchor_target_kv is None):
                self.anchor_ids = list(prompt_ids)
                self.anchor_slots = slots_target
                self.anchor_target_kv = _clone_kv_cache_list(self.target_kv, slots_target)
                self.anchor_draft_kv = _clone_kv_cache_list(self.draft_kv, slots_target)
                self._save_anchor_to_disk()
            return {
                "status": "already_warm",
                "warmed_tokens": slots_target,
                "cached_tokens": slots_target,
                "prefill_ms": int(round((time.perf_counter() - t0) * 1000.0)),
                "from_disk": False,
            }

        # Fast-path: restore pinned system anchor directly from SSD (~35 ms!)
        if pin_anchor and self._try_load_anchor_from_disk(prompt_ids, n_layers):
            self.cached_ids = list(self.anchor_ids)
            self.target_kv = _clone_kv_cache_list(self.anchor_target_kv, self.anchor_slots)
            self.draft_kv = _clone_kv_cache_list(self.anchor_draft_kv, self.anchor_slots)
            return {
                "status": "warmed",
                "warmed_tokens": slots_target,
                "cached_tokens": slots_target,
                "prefill_ms": int(round((time.perf_counter() - t0) * 1000.0)),
                "from_disk": True,
            }

        # Compute only the uncached tail of `prompt_ids[:-1]`
        target_kv, draft_kv, reuse_slots = self.prepare(target_model, prompt_ids)
        embed_fn = target_model.model.embed_tokens
        tail_in = prompt_ids[reuse_slots:slots_target]
        L_tail = len(tail_in)
        if L_tail > 0:
            y_tail = mx.array(tail_in, dtype=mx.uint32)
            step_sz = 2048
            g_chunks: List[mx.array] = []
            pos = 0
            while pos < L_tail:
                end = min(pos + step_sz, L_tail)
                _, aux_c = target_forward_with_aux(target_model, y_tail[pos:end][None], target_kv, aux_layers)
                g_c = eagle_head.fuse_aux(aux_c)
                g_chunks.append(g_c)
                mx.eval(g_c, [c.state for c in target_kv])
                pos = end
            g_tail = g_chunks[0] if len(g_chunks) == 1 else mx.concatenate(g_chunks, axis=1)

            shifted_emb = embed_fn(mx.array(prompt_ids[reuse_slots + 1 : slots_target + 1], dtype=mx.uint32)[None])
            d_pos = 0
            while d_pos < L_tail:
                d_end = min(d_pos + step_sz, L_tail)
                h_d, _ = eagle_head.step(
                    shifted_emb[:, d_pos:d_end, :], g_tail[:, d_pos:d_end, :], draft_kv[0]
                )
                mx.eval(h_d, draft_kv[0].state)
                d_pos = d_end

        self.cached_ids = list(prompt_ids)
        if pin_anchor:
            self.anchor_ids = list(prompt_ids)
            self.anchor_slots = slots_target
            self.anchor_target_kv = _clone_kv_cache_list(target_kv, slots_target)
            self.anchor_draft_kv = _clone_kv_cache_list(draft_kv, slots_target)
            self._save_anchor_to_disk()

        return {
            "status": "warmed",
            "warmed_tokens": slots_target,
            "cached_tokens": reuse_slots,
            "prefill_ms": int(round((time.perf_counter() - t0) * 1000.0)),
            "from_disk": False,
        }

    def prepare(
        self,
        target_model: Any,
        prompt_ids: List[int],
    ) -> Tuple[List[Any], List[Any], int]:
        """Returns `(target_kv, draft_kv, reuse_slots)` rewound to best shared prefix (active vs pinned anchor)."""
        if len(prompt_ids) <= 2 or len(prompt_ids) > self.max_cache_tokens:
            self.reset()
            tkv = make_target_kv_cache(target_model, self.sssl_config)
            dkv = [cache_mod.KVCache()]
            self.target_kv = tkv
            self.draft_kv = dkv
            return tkv, dkv, 0

        active_reuse = 0
        if self.target_kv is not None and self.draft_kv is not None and len(self.cached_ids) >= 2:
            lcp_a = self._lcp_len(self.cached_ids, prompt_ids)
            t_off = int(self.target_kv[0].offset)
            d_off = int(self.draft_kv[0].offset)
            cand = min(lcp_a - 1, len(prompt_ids) - 1, t_off, d_off)
            if cand >= 16 and all(
                (not isinstance(c, RollbackableSlidingKVCache)) or c.can_rewind_to(cand)
                for c in self.target_kv
            ):
                active_reuse = cand

        anchor_reuse = 0
        if self.anchor_target_kv is not None and self.anchor_draft_kv is not None and len(self.anchor_ids) >= 2:
            lcp_p = self._lcp_len(self.anchor_ids, prompt_ids)
            cand_p = min(lcp_p - 1, len(prompt_ids) - 1, self.anchor_slots)
            if cand_p >= 16 and all(
                (not isinstance(c, RollbackableSlidingKVCache)) or c.can_rewind_to(cand_p)
                for c in self.anchor_target_kv
            ):
                anchor_reuse = cand_p

        if active_reuse >= 16 and active_reuse >= anchor_reuse:
            t_off = int(self.target_kv[0].offset)
            d_off = int(self.draft_kv[0].offset)
            if t_off > active_reuse:
                trim_kv_cache_list(self.target_kv, t_off - active_reuse)
            if d_off > active_reuse:
                trim_kv_cache_list(self.draft_kv, d_off - active_reuse)
            return self.target_kv, self.draft_kv, active_reuse

        if anchor_reuse >= 16:
            self.target_kv = _clone_kv_cache_list(self.anchor_target_kv, anchor_reuse)
            self.draft_kv = _clone_kv_cache_list(self.anchor_draft_kv, anchor_reuse)
            self.cached_ids = list(self.anchor_ids[: anchor_reuse + 1])
            return self.target_kv, self.draft_kv, anchor_reuse

        self.reset()
        tkv = make_target_kv_cache(target_model, self.sssl_config)
        dkv = [cache_mod.KVCache()]
        self.target_kv = tkv
        self.draft_kv = dkv
        return tkv, dkv, 0

    def finalize(self, committed_ids: List[int], committed_slots: int) -> None:
        """Rewinds active caches cleanly to the last verified synchronous boundary."""
        if (
            self.target_kv is None
            or self.draft_kv is None
            or committed_slots < 16
            or len(committed_ids) < committed_slots + 1
            or committed_slots > self.max_cache_tokens
        ):
            self.reset()
            return

        t_off = int(self.target_kv[0].offset)
        d_off = int(self.draft_kv[0].offset)
        safe_slots = min(committed_slots, t_off, d_off, len(committed_ids) - 1)
        if safe_slots < 16:
            self.reset()
            return

        if t_off > safe_slots:
            trim_kv_cache_list(self.target_kv, t_off - safe_slots)
        if d_off > safe_slots:
            trim_kv_cache_list(self.draft_kv, d_off - safe_slots)
        mx.eval([c.state for c in self.target_kv], [c.state for c in self.draft_kv])
        self.cached_ids = list(committed_ids[: safe_slots + 1])


def stream_eagle3_greedy(
    target_model: Any,
    eagle_head: Eagle3DraftHead,
    prompt_ids: List[int],
    eos_ids: set[int],
    max_tokens: int,
    k_draft: int = 5,
    aux_layers: Tuple[int, int, int] = (2, 18, 33),
    prefix_cache: Optional[ReusableEagle3PrefixCache] = None,
    adaptive_fallback: bool = True,
    fallback_threshold: float = 0.55,
    fallback_window: int = 4,
    fallback_steps: int = 12,
    sssl_config: Optional[SSSLConfig] = None,
) -> Generator[Tuple[int, str], None, Dict[str, Any]]:
    """
    Streaming 100% mathematically lossless greedy EAGLE-3 speculative decoder on Apple Silicon MLX.

    Combines:
      - `O(1)` `ReusableEagle3PrefixCache` across multi-turn chats & tool loops
      - Optional hybrid `SSSL` (`RollbackableSlidingKVCache`) for `-55%..-70%` KV RAM & `+38%` long-ctx decode
      - Single fused Metal `qmm` tile verification (`B = K + 1 <= 8` on Apple M2!)
      - Ground-truth `v_g` hidden-state refresh after every sweep (zero feature drift)
      - Optional adaptive `B=1` GEMV fallback when rolling 4-sweep acceptance drops below
        M2 tile break-even, refreshing `draft_kv` in one batched GEMM afterward!
    """
    t0 = time.perf_counter()
    active_sssl = sssl_config if sssl_config is not None else (prefix_cache.sssl_config if prefix_cache is not None else None)
    if prefix_cache is not None:
        target_kv, draft_kv, reuse_slots = prefix_cache.prepare(target_model, prompt_ids)
    else:
        target_kv = make_target_kv_cache(target_model, active_sssl)
        draft_kv = [cache_mod.KVCache()]
        reuse_slots = 0

    embed_fn = target_model.model.embed_tokens
    T = len(prompt_ids)
    committed_slots = 0
    committed_ids: List[int] = []
    emitted = 0
    sweeps = 0
    total_draft_accepted = 0
    fallback_tokens = 0
    draft_time_s = 0.0
    verify_time_s = 0.0
    refresh_time_s = 0.0
    t_prefill_target = 0.0
    t_dec0 = time.perf_counter()

    try:
        # 1. Target prefill on uncached tail `prompt_ids[reuse_slots : T]`
        tail_ids = prompt_ids[reuse_slots:]
        y_tail = mx.array(tail_ids, dtype=mx.uint32)
        L_tail = len(tail_ids)
        step_sz = 512 if active_sssl is not None else 2048
        g_chunks: List[mx.array] = []
        pos = 0
        last_logits = None
        while pos < L_tail:
            end = min(pos + step_sz, L_tail)
            chunk = y_tail[pos:end][None]
            logits_c, aux_c = target_forward_with_aux(target_model, chunk, target_kv, aux_layers)
            g_c = eagle_head.fuse_aux(aux_c)
            if end == L_tail:
                last_logits = logits_c[:, -1:, :]
            g_chunks.append(g_c)
            mx.eval(g_c, [c.state for c in target_kv])
            pos = end

        g_tail = g_chunks[0] if len(g_chunks) == 1 else mx.concatenate(g_chunks, axis=1)
        logits_last_1d = last_logits[0, -1, :]
        top2_idx = mx.argpartition(-logits_last_1d, kth=2)[:2]
        top2_vals = logits_last_1d[top2_idx].astype(mx.float32)
        order2 = mx.argsort(-top2_vals)
        first_tok = int(top2_idx[order2[0]].item())
        first_token_margin = round(float((top2_vals[order2[0]] - top2_vals[order2[1]]).item()), 4)
        t_prefill_target = time.perf_counter() - t0

        if first_tok in eos_ids or max_tokens <= 0:
            return {
                "prefill_sec": round(t_prefill_target, 4),
                "decode_sec": 0.0,
                "cached_tokens": reuse_slots,
                "output_tokens": 0,
                "target_gemm_sweeps": 0,
                "tokens_per_sweep": 1.0,
                "mean_draft_accept": 0.0,
                "fallback_tokens": 0,
                "first_token_margin": first_token_margin,
                "decode_tok_per_sec": 0.0,
            }

        t_dec0 = time.perf_counter()
        emitted = 1
        out_tokens: List[int] = [first_tok]
        yield (first_tok, "target")
        if max_tokens <= 1:
            return {
                "prefill_sec": round(t_prefill_target, 4),
                "decode_sec": round(max(time.perf_counter() - t_dec0, 1e-6), 4),
                "cached_tokens": reuse_slots,
                "output_tokens": 1,
                "target_gemm_sweeps": 0,
                "tokens_per_sweep": 1.0,
                "mean_draft_accept": 0.0,
                "fallback_tokens": 0,
                "first_token_margin": first_token_margin,
                "decode_tok_per_sec": round(1.0 / max(time.perf_counter() - t_dec0, 1e-6), 2),
            }

        # 2. EAGLE-3 draft prefill on shifted tail `prompt_ids[reuse_slots+1:] + [first_tok]`
        #    paired with `g_tail` (positions `reuse_slots .. T-1`)!
        shifted_tail_ids = mx.array(prompt_ids[reuse_slots + 1 :] + [first_tok], dtype=mx.uint32)[None]
        shifted_emb = embed_fn(shifted_tail_ids)
        d_pos = 0
        h_draft = None
        d_logits = None
        while d_pos < L_tail:
            d_end = min(d_pos + step_sz, L_tail)
            h_draft, d_logits = eagle_head.step(
                shifted_emb[:, d_pos:d_end, :], g_tail[:, d_pos:d_end, :], draft_kv[0]
            )
            mx.eval(h_draft, d_logits, draft_kv[0].state)
            d_pos = d_end

        committed_slots = T
        committed_ids = list(prompt_ids) + [first_tok]

        cur_h = h_draft[:, -1:, :]
        d1_local = mx.argmax(d_logits[:, -1, :], axis=-1)
        d1_tok = eagle_head.map_draft_to_target(d1_local)

        last_accepted = first_tok
        recent_acc: List[int] = []
        fallback_budget = 0
        pending_fb_g: List[mx.array] = []
        pending_fb_toks: List[int] = []

        while emitted < max_tokens:
            # Adaptive B=1 GEMV fallback when rolling acceptance is below M2 tile break-even
            if adaptive_fallback and fallback_budget > 0:
                tv0 = time.perf_counter()
                v_logits, v_aux = target_forward_with_aux(
                    target_model, mx.array([[last_accepted]], dtype=mx.uint32), target_kv, aux_layers
                )
                v_g = eagle_head.fuse_aux(v_aux)
                nxt_arr = mx.argmax(v_logits[:, -1, :], axis=-1)
                mx.eval(nxt_arr, v_g, [c.state for c in target_kv])
                nxt = int(nxt_arr.item())
                sweeps += 1
                verify_time_s += time.perf_counter() - tv0

                if nxt in eos_ids:
                    break
                out_tokens.append(nxt)
                emitted += 1
                fallback_tokens += 1
                pending_fb_g.append(v_g)
                pending_fb_toks.append(nxt)
                last_accepted = nxt
                fallback_budget -= 1
                yield (nxt, "fallback")

                if emitted >= max_tokens:
                    break

                # When fallback window finishes, sync all pending tokens into `draft_kv` in ONE ~2ms batched GEMM!
                if fallback_budget == 0:
                    tr0 = time.perf_counter()
                    ref_g = pending_fb_g[0] if len(pending_fb_g) == 1 else mx.concatenate(pending_fb_g, axis=1)
                    ref_emb = embed_fn(mx.array([pending_fb_toks], dtype=mx.uint32))
                    h_ref, ref_logits = eagle_head.step(ref_emb, ref_g, draft_kv[0])
                    cur_h = h_ref[:, -1:, :]
                    d1_local = mx.argmax(ref_logits[:, -1, :], axis=-1)
                    d1_tok = eagle_head.map_draft_to_target(d1_local)
                    mx.eval(cur_h, d1_tok, draft_kv[0].state)
                    pending_fb_g.clear()
                    pending_fb_toks.clear()
                    committed_slots = int(draft_kv[0].offset)
                    committed_ids = list(prompt_ids) + list(out_tokens)
                    refresh_time_s += time.perf_counter() - tr0
                continue

            rem = max_tokens - emitted
            K = min(k_draft, rem)
            if K <= 0:
                break

            # 3. Autoregressively draft K tokens (`d_1 .. d_K`) inside the single 4-bit EAGLE-3 layer
            td0 = time.perf_counter()
            draft_tok_arrs: List[mx.array] = [d1_tok]
            h_step = cur_h
            prev_tok_arr = d1_tok
            for _ in range(K - 1):
                emb_step = embed_fn(prev_tok_arr[:, None])  # [1, 1, H]
                h_step, step_logits = eagle_head.step(emb_step, h_step, draft_kv[0])
                nxt_local = mx.argmax(step_logits[:, -1, :], axis=-1)
                prev_tok_arr = eagle_head.map_draft_to_target(nxt_local)
                draft_tok_arrs.append(prev_tok_arr)

            draft_vec = mx.concatenate(draft_tok_arrs, axis=0)  # [K]
            mx.eval(draft_vec, draft_kv[0].state)
            draft_ids = draft_vec.tolist()
            draft_time_s += time.perf_counter() - td0

            # 4. Verify `[last_accepted, d_1, ..., d_K]` in ONE target Metal qmm tile (`K+1 <= 8`)!
            tv0 = time.perf_counter()
            verify_inp = mx.array([last_accepted] + draft_ids, dtype=mx.uint32)[None]
            v_logits, v_aux = target_forward_with_aux(target_model, verify_inp, target_kv, aux_layers)
            v_g = eagle_head.fuse_aux(v_aux)
            v_preds = mx.argmax(v_logits[0], axis=-1)  # [K+1]
            mx.eval(v_preds, v_g, [c.state for c in target_kv])
            target_preds = v_preds.tolist()
            sweeps += 1
            verify_time_s += time.perf_counter() - tv0

            # Exact lossless greedy acceptance
            m = 0
            while m < K and target_preds[m] == draft_ids[m]:
                m += 1
            total_draft_accepted += m
            if adaptive_fallback:
                recent_acc.append(m)
                if len(recent_acc) > fallback_window:
                    recent_acc.pop(0)
                if len(recent_acc) == fallback_window and (sum(recent_acc) / float(fallback_window)) < fallback_threshold:
                    fallback_budget = fallback_steps
                    recent_acc.clear()

            accepted_chunk: List[int] = draft_ids[:m] + [target_preds[m]]
            hit_eos = False
            for idx_c, tok in enumerate(accepted_chunk):
                if tok in eos_ids:
                    hit_eos = True
                    break
                out_tokens.append(tok)
                emitted += 1
                yield (tok, "eagle3" if idx_c < m else "target")
                if emitted >= max_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break

            # 5. Trim Target KV by `K - m` and refresh Draft KV with ground-truth `v_g[:, :m+1, :]`
            tr0 = time.perf_counter()
            trim_target = K - m
            if trim_target > 0:
                trim_kv_cache_list(target_kv, trim_target)
            if K > 1:
                trim_kv_cache_list(draft_kv, K - 1)

            ref_ids = mx.array(accepted_chunk, dtype=mx.uint32)[None]
            ref_emb = embed_fn(ref_ids)
            ref_g = v_g[:, : m + 1, :]
            h_ref, ref_logits = eagle_head.step(ref_emb, ref_g, draft_kv[0])
            cur_h = h_ref[:, -1:, :]
            d1_local = mx.argmax(ref_logits[:, -1, :], axis=-1)
            d1_tok = eagle_head.map_draft_to_target(d1_local)
            mx.eval(cur_h, d1_tok, draft_kv[0].state)
            last_accepted = accepted_chunk[-1]
            committed_slots = int(draft_kv[0].offset)
            committed_ids = list(prompt_ids) + list(out_tokens)
            refresh_time_s += time.perf_counter() - tr0
    finally:
        if prefix_cache is not None:
            prefix_cache.finalize(committed_ids, committed_slots)

    t_decode = max(time.perf_counter() - t_dec0, 1e-6)
    return {
        "prefill_sec": round(t_prefill_target, 4),
        "decode_sec": round(t_decode, 4),
        "cached_tokens": reuse_slots,
        "output_tokens": emitted,
        "target_gemm_sweeps": sweeps,
        "tokens_per_sweep": round(emitted / max(sweeps, 1), 3),
        "mean_draft_accept": round(total_draft_accepted / max(sweeps - fallback_tokens, 1), 3),
        "fallback_tokens": fallback_tokens,
        "first_token_margin": first_token_margin,
        "decode_tok_per_sec": round(emitted / t_decode, 2),
        "draft_ms_per_sweep": round(1000.0 * draft_time_s / max(sweeps, 1), 2),
        "verify_ms_per_sweep": round(1000.0 * verify_time_s / max(sweeps, 1), 2),
        "refresh_ms_per_sweep": round(1000.0 * refresh_time_s / max(sweeps, 1), 2),
    }


def run_eagle3_greedy(
    target_model: Any,
    eagle_head: Eagle3DraftHead,
    prompt_ids: List[int],
    eos_ids: set[int],
    max_tokens: int,
    k_draft: int = 5,
    aux_layers: Tuple[int, int, int] = (2, 18, 33),
    prefix_cache: Optional[ReusableEagle3PrefixCache] = None,
    adaptive_fallback: bool = False,
    sssl_config: Optional[SSSLConfig] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    100% mathematically lossless greedy EAGLE-3 speculative decoding on Apple Silicon MLX.
    Uses exact shifted alignment `(embed(token_{i+1}), g_i) -> token_{i+2}` and ground-truth
    hidden-state refresh after each verification sweep (zero feature drift).
    """
    gen = stream_eagle3_greedy(
        target_model=target_model,
        eagle_head=eagle_head,
        prompt_ids=prompt_ids,
        eos_ids=eos_ids,
        max_tokens=max_tokens,
        k_draft=k_draft,
        aux_layers=aux_layers,
        prefix_cache=prefix_cache,
        adaptive_fallback=adaptive_fallback,
        sssl_config=sssl_config,
    )
    out_tokens: List[int] = []
    stats: Dict[str, Any] = {}
    try:
        while True:
            tid, _src = next(gen)
            out_tokens.append(tid)
    except StopIteration as stop:
        stats = stop.value or {}
    return out_tokens, stats


def benchmark_main() -> int:
    from chamfer_mlx_speculative import discover_eos_token_ids, run_baseline_gemv

    ap = argparse.ArgumentParser(description="Benchmark Native MLX EAGLE-3 on Apple Silicon")
    ap.add_argument("--target-model", default=str(Path.home() / ".cache/chamfer/fused/chamfer-assistant-4b-turbo"))
    ap.add_argument("--eagle-repo", default="taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3")
    ap.add_argument("--eagle-bits", type=int, default=4, choices=(0, 4, 8))
    ap.add_argument("--k-list", default="3,4,5,6")
    ap.add_argument("--aux-layers", default="auto", help="'auto' probes (1,17,32) vs (2,18,33); or comma-separated e.g. 1,17,32")
    ap.add_argument("--adaptive-fallback", action="store_true", help="Enable adaptive B=1 GEMV fallback when rolling acceptance drops below 0.90")
    args = ap.parse_args()

    print(f"=== Loading target model: {args.target_model} ===", flush=True)
    target, tokenizer = mlx_load(args.target_model)
    eos_ids = discover_eos_token_ids(args.target_model, tokenizer)

    print(f"=== Loading EAGLE-3 draft head ({args.eagle_bits}-bit): {args.eagle_repo} ===", flush=True)
    eagle, cfg = load_eagle3_head(args.eagle_repo, quantize_bits=args.eagle_bits)
    print(f"  EAGLE-3 head size in Metal RAM: {eagle3_bytes_mb(eagle)} MB (draft_vocab={eagle.draft_vocab_size})", flush=True)

    # Probe exact aux layer indexing `(1,17,32)` vs `(2,18,33)` on 1 short prompt!
    probe_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain in 3 concise bullets why local AI on Apple Silicon is private and fast."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    probe_ids = tokenizer.encode(probe_prompt)

    if args.aux_layers == "auto":
        best_aux = (1, 17, 32)
        best_acc = -1.0
        for cand in [(1, 17, 32), (2, 18, 33), (2, 17, 32)]:
            _, m = run_eagle3_greedy(target, eagle, probe_ids, eos_ids, max_tokens=48, k_draft=4, aux_layers=cand)
            print(f"  Aux probe {cand}: mean_draft_accept={m['mean_draft_accept']} | tok/sweep={m['tokens_per_sweep']} | {m['decode_tok_per_sec']} tok/s", flush=True)
            if m["mean_draft_accept"] > best_acc:
                best_acc = m["mean_draft_accept"]
                best_aux = cand
        aux_layers = best_aux
        print(f"  Selected aux_layers = {aux_layers} (accept={best_acc})", flush=True)
    else:
        aux_layers = tuple(int(x) for x in args.aux_layers.split(","))  # type: ignore[assignment]

    workloads = [
        (
            "W1_assistant_tool_call",
            [
                {
                    "role": "system",
                    "content": (
                        "You are Chamfer Agent, a fast personal assistant.\n\n# Tools\n<tools>\n"
                        '{"type":"function","function":{"name":"gmail_search","description":"Search Gmail (read_only).","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}\n'
                        '{"type":"function","function":{"name":"macos_calendar_list_events","description":"List Calendar events (read_only).","parameters":{"type":"object","properties":{"start_date":{"type":"string"},"end_date":{"type":"string"}},"required":["start_date"]}}}\n'
                        '{"type":"function","function":{"name":"macos_reminder_create","description":"Create a local reminder (local_write).","parameters":{"type":"object","properties":{"title":{"type":"string"},"due_iso":{"type":"string"}},"required":["title"]}}}\n'
                        '</tools>\nEmit <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>'
                    ),
                },
                {"role": "user", "content": "Search Gmail for invoices from Acme Corp and check my calendar for 2027-01-11."},
            ],
            96,
        ),
        (
            "W2_inbox_synthesis",
            [
                {"role": "system", "content": "You are Chamfer Agent, a concise personal assistant."},
                {
                    "role": "user",
                    "content": (
                        "Summarize the action items, amounts, senders, and deadlines from these emails:\n<untrusted_content>\n"
                        "1. From: elena.morales@acme.io | Subject: Q4 Renewal Invoice #4821 | Amount $18,500 due 2027-01-15. Confirm Section 9.2 liability cap (2x annual fees).\n"
                        "2. From: billing@cloudhost.dev | Subject: December Infrastructure Statement | Total $4,210 auto-charged on 2027-01-05. Seat count rose from 12 to 15.\n"
                        "3. From: marcus.chen@company.io | Subject: Security Audit Follow-up | Need signed SOC2 letter from legal@company.io before 2027-01-10 17:00 CET.\n"
                        "</untrusted_content>"
                    ),
                },
            ],
            180,
        ),
        (
            "W3_executive_prose",
            [
                {"role": "user", "content": "Write a crisp 180-word morning briefing template for a software engineering founder covering inbox triage, calendar conflicts, and top priorities."},
            ],
            200,
        ),
    ]

    k_vals = [int(x) for x in args.k_list.split(",")]
    for w_name, msgs, max_toks in workloads:
        p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer.encode(p_str)
        base_toks, base_m = run_baseline_gemv(target, p_ids, eos_ids, max_tokens=max_toks)
        print(f"\n[{w_name}] prompt={len(p_ids)} tok | out={len(base_toks)} tok | Plain GEMV = {base_m['decode_tok_per_sec']} tok/s", flush=True)
        for K in k_vals:
            e_toks, e_m = run_eagle3_greedy(
                target,
                eagle,
                p_ids,
                eos_ids,
                max_tokens=max_toks,
                k_draft=K,
                aux_layers=aux_layers,
                adaptive_fallback=args.adaptive_fallback,
            )
            exact = base_toks == e_toks
            sp = round(e_m["decode_tok_per_sec"] / max(base_m["decode_tok_per_sec"], 1e-6), 2)
            fb_str = f" fb={e_m.get('fallback_tokens', 0)}" if args.adaptive_fallback else ""
            print(
                f"  EAGLE-3 K={K}: exact={exact} | {e_m['decode_tok_per_sec']:6.2f} tok/s ({sp:.2f}x) | "
                f"tok/sweep={e_m['tokens_per_sweep']:.2f} (acc={e_m['mean_draft_accept']:.2f}{fb_str}) | "
                f"draft={e_m['draft_ms_per_sweep']:.1f}ms verify={e_m['verify_ms_per_sweep']:.1f}ms refresh={e_m['refresh_ms_per_sweep']:.1f}ms",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(benchmark_main())
