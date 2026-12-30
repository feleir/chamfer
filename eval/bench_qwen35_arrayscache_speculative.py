#!/usr/bin/env python3
"""
Chamfer Lever-2B Benchmark: `ArraysCache` Snapshot-Rewind Speculative Decoding on Qwen3.5 (`GatedDeltaNet`).

Qwen3.5 mixes 3:1 `GatedDeltaNet` linear-attention layers (`ArraysCache`, mutated in-place and
non-trimmable) with standard full-attention layers (`KVCache`). Standard `KVCache.offset -= k`
speculative verification fails on `ArraysCache`.

This benchmark implements exact `ArraysCache` state snapshot/restore + `KVCache` offset rewind
around `K+1`-token Suffix-Automaton GEMM verification and measures:
  1. Exact greedy token-for-token equivalence against `B=1` GEMV baseline.
  2. Cache snapshot memory overhead (`ArraysCache.nbytes`).
  3. Real Apple Silicon decode throughput (`tok/s`) across 3 assistant workloads
     (tool-JSON echo, multi-email extractive summary, cross-channel synthesis).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "presets"))
from chamfer_mlx_speculative import DynamicSuffixDraftIndex, discover_eos_token_ids


def snapshot_hybrid_cache(cache_list: List[Any]) -> List[Tuple[str, Any]]:
    """Snapshots `KVCache` (O(1) offset int) and `ArraysCache` (state list copy of small recurrent states)."""
    import mlx.core as mx

    snaps: List[Tuple[str, Any]] = []
    for c in cache_list:
        if hasattr(c, "is_trimmable") and c.is_trimmable():
            snaps.append(("kv", int(c.offset)))
        else:
            # ArraysCache: state is a small list of recurrent tensors (~2-4 MB per layer)
            st = [x if x is None else mx.array(x) for x in c.state]
            meta = getattr(c, "meta_state", None)
            snaps.append(("arrays", (st, meta)))
    return snaps


def restore_hybrid_cache(cache_list: List[Any], snaps: List[Tuple[str, Any]]) -> None:
    """Restores exact cache state (KVCache offset trim + ArraysCache state restore)."""
    for c, (kind, payload) in zip(cache_list, snaps):
        if kind == "kv":
            diff = int(c.offset) - int(payload)
            if diff > 0:
                c.trim(diff)
        else:
            st, meta = payload
            c.state = list(st)
            if meta is not None and hasattr(c, "meta_state"):
                try:
                    c.meta_state = meta
                except Exception:
                    pass


def run_gemv_baseline(model, prompt_ids: List[int], eos_ids: set[int], max_tokens: int) -> Tuple[List[int], Dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod

    t0 = time.perf_counter()
    kv = cache_mod.make_prompt_cache(model)
    y = mx.array(prompt_ids, dtype=mx.uint32)
    while y.size > 1:
        n_proc = min(1024, y.size - 1)
        model(y[:n_proc][None], cache=kv)
        mx.eval([c.state for c in kv])
        y = y[n_proc:]
    t_prefill = time.perf_counter() - t0

    arrays_bytes = sum(int(getattr(c, "nbytes", 0)) for c in kv if not (hasattr(c, "is_trimmable") and c.is_trimmable()))
    kv_bytes = sum(int(getattr(c, "nbytes", 0)) for c in kv if (hasattr(c, "is_trimmable") and c.is_trimmable()))

    t_dec0 = time.perf_counter()
    out: List[int] = []
    for _ in range(max_tokens):
        logits = model(y[None], cache=kv)
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(nxt)
        tid = int(nxt.item())
        if tid in eos_ids:
            break
        out.append(tid)
        y = mx.array([tid], dtype=mx.uint32)
    t_dec = max(time.perf_counter() - t_dec0, 1e-6)
    return out, {
        "prefill_sec": round(t_prefill, 4),
        "decode_sec": round(t_dec, 4),
        "output_tokens": len(out),
        "decode_tok_per_sec": round(len(out) / t_dec, 2),
        "arrays_cache_mb": round(arrays_bytes / (1024 * 1024), 2),
        "kv_cache_mb": round(kv_bytes / (1024 * 1024), 2),
    }


def run_suffix_arrayscache_gemm(
    model,
    prompt_ids: List[int],
    eos_ids: set[int],
    max_tokens: int,
    max_k: int = 8,
) -> Tuple[List[int], Dict[str, Any]]:
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod

    t0 = time.perf_counter()
    kv = cache_mod.make_prompt_cache(model)
    y = mx.array(prompt_ids, dtype=mx.uint32)
    while y.size > 1:
        n_proc = min(1024, y.size - 1)
        model(y[:n_proc][None], cache=kv)
        mx.eval([c.state for c in kv])
        y = y[n_proc:]
    t_prefill = time.perf_counter() - t0

    drafter = DynamicSuffixDraftIndex(prompt_ids, min_n=3, max_n=5)
    t_dec0 = time.perf_counter()
    out: List[int] = []
    cur_tok = int(y.item())
    sweeps = 0
    draft_proposals = 0
    draft_accepted = 0
    rollbacks = 0

    while len(out) < max_tokens:
        tail = drafter.corpus[-6:] + [cur_tok]
        draft = drafter.propose(tail, max_k=min(max_k, max_tokens - len(out) - 1))

        if not draft:
            logits = model(mx.array([[cur_tok]], dtype=mx.uint32), cache=kv)
            sweeps += 1
            nxt = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(nxt)
            tid = int(nxt.item())
            if tid in eos_ids:
                break
            out.append(tid)
            drafter.append_accepted([cur_tok])
            cur_tok = tid
            continue

        # Snapshot BEFORE speculative K+1 sweep so we can rewind both KVCache and ArraysCache
        snaps = snapshot_hybrid_cache(kv)
        verify_seq = [cur_tok] + draft
        logits = model(mx.array([verify_seq], dtype=mx.uint32), cache=kv)
        sweeps += 1
        preds = mx.argmax(logits[0], axis=-1)
        mx.eval(preds)
        pred_ids = [int(x) for x in preds.tolist()]

        draft_proposals += len(draft)
        accepted = 0
        for i, d_tok in enumerate(draft):
            if pred_ids[i] == d_tok:
                accepted += 1
            else:
                break
        draft_accepted += accepted

        # Emitted tokens from this verification step:
        # pred_ids[0..accepted] (the accepted draft tokens + 1 bonus/corrected token!)
        emitted = pred_ids[: accepted + 1]
        hit_eos = False
        kept: List[int] = []
        for tid in emitted:
            if tid in eos_ids:
                hit_eos = True
                break
            kept.append(tid)
            if len(out) + len(kept) >= max_tokens:
                break

        if hit_eos or len(out) + len(kept) >= max_tokens:
            out.extend(kept)
            break

        # If all `len(draft)` tokens were accepted, cache already holds `cur_tok + draft` (exact!)
        # Otherwise, restore pre-sweep snapshot and replay ONLY `cur_tok + draft[:accepted]`!
        if accepted < len(draft):
            rollbacks += 1
            restore_hybrid_cache(kv, snaps)
            replay = [cur_tok] + draft[:accepted]
            model(mx.array([replay], dtype=mx.uint32), cache=kv)
            mx.eval([c.state for c in kv])

        drafter.append_accepted([cur_tok] + draft[:accepted])
        out.extend(kept)
        cur_tok = kept[-1]

    t_dec = max(time.perf_counter() - t_dec0, 1e-6)
    return out, {
        "prefill_sec": round(t_prefill, 4),
        "decode_sec": round(t_dec, 4),
        "output_tokens": len(out),
        "target_sweeps": sweeps,
        "tokens_per_sweep": round(len(out) / max(sweeps, 1), 3),
        "draft_proposals": draft_proposals,
        "draft_accepted": draft_accepted,
        "rollbacks": rollbacks,
        "decode_tok_per_sec": round(len(out) / t_dec, 2),
    }


WORKLOADS = [
    (
        "W1_email_extractive_summary",
        "Summarize these exact details verbatim in bullet form (invoice number, amount, due date, approval status, section number, liability cap, deadline):\n"
        "Email 1: Invoice #INV-88412 totals $4,210.00 and is due Jan 15, 2027. GPU cluster usage rose 18% MoM. Slack #finance-ops confirmed CloudHost invoice #INV-88412 ($4,210.00) is already approved in Netsuite.\n"
        "Email 2: Priya Nair MSA Redline Section 9.2 raises liability cap to 2x annual fees. Sign-off deadline is Thursday, December 24 at 17:00 CET.\n",
    ),
    (
        "W2_json_tool_schema_synthesis",
        "Return a JSON summary containing exact fields copied from these records:\n"
        '{"contacts": [{"name": "Elena Vance", "email": "elena.vance@acme.io", "slack": "@elena", "role": "VP Product"}, '
        '{"name": "Marcus Chen", "email": "marcus.chen@acme.io", "slack": "@mchen", "role": "Staff Infra"}, '
        '{"name": "Priya Nair", "email": "priya.nair@northstar.co", "role": "External Legal Counsel"}]}\n'
        "Reformat this as a markdown table keeping every email address, Slack handle, and role exact.",
    ),
    (
        "W3_novel_draft_email",
        "Write a concise, polite email to Priya Nair acknowledging receipt of Section 9.2 redlines on the MSA, noting that our team is reviewing the 2x annual fees liability cap, and promising a response before Thursday Dec 24 at 17:00 CET.",
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--max-k", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load

    model_path = str(Path(args.model).expanduser())
    print(f"[ArraysCacheSpec] Loading {model_path} ...", flush=True)
    t_load0 = time.perf_counter()
    model, tok = load(model_path)
    eos_ids = discover_eos_token_ids(model_path, tok)
    t_load = round(time.perf_counter() - t_load0, 2)
    print(f"[ArraysCacheSpec] Loaded in {t_load}s | eos_ids={sorted(eos_ids)}", flush=True)

    # Warmup
    warm_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Say hi."}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    run_gemv_baseline(model, list(warm_ids), eos_ids, 16)

    results = []
    tot_base_tok, tot_base_sec = 0, 0.0
    tot_spec_tok, tot_spec_sec = 0, 0.0
    for wid, prompt in WORKLOADS:
        prompt_ids = list(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        base_out, base_m = run_gemv_baseline(model, prompt_ids, eos_ids, args.max_tokens)
        spec_out, spec_m = run_suffix_arrayscache_gemm(model, prompt_ids, eos_ids, args.max_tokens, max_k=args.max_k)
        exact = base_out == spec_out
        speedup = round(spec_m["decode_tok_per_sec"] / max(base_m["decode_tok_per_sec"], 1e-6), 3)
        tot_base_tok += base_m["output_tokens"]
        tot_base_sec += base_m["decode_sec"]
        tot_spec_tok += spec_m["output_tokens"]
        tot_spec_sec += spec_m["decode_sec"]
        print(
            f"  {wid:30s} | GEMV={base_m['decode_tok_per_sec']:5.2f} tok/s | "
            f"ArraysCache-Suffix={spec_m['decode_tok_per_sec']:5.2f} tok/s ({speedup:.2f}x) | "
            f"exact={exact} | tpsweep={spec_m['tokens_per_sweep']} | arrays_mb={base_m['arrays_cache_mb']}",
            flush=True,
        )
        results.append({
            "workload": wid,
            "prompt_tokens": len(prompt_ids),
            "exact_greedy_match": exact,
            "speedup_x": speedup,
            "gemv": base_m,
            "suffix_arrayscache_gemm": spec_m,
        })

    agg_base = round(tot_base_tok / max(tot_base_sec, 1e-6), 2)
    agg_spec = round(tot_spec_tok / max(tot_spec_sec, 1e-6), 2)
    agg_speedup = round(agg_spec / max(agg_base, 1e-6), 3)
    report = {
        "model": Path(model_path).name,
        "load_sec": t_load,
        "max_k": args.max_k,
        "peak_metal_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "aggregate_gemv_tok_per_sec": agg_base,
        "aggregate_suffix_arrayscache_tok_per_sec": agg_spec,
        "aggregate_speedup_x": agg_speedup,
        "all_exact_greedy_match": all(r["exact_greedy_match"] for r in results),
        "workloads": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[ArraysCacheSpec] Aggregate: GEMV={agg_base} vs Suffix={agg_spec} ({agg_speedup}x) | all_exact={report['all_exact_greedy_match']} | saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
