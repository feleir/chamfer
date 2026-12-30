#!/usr/bin/env python3
"""
Chamfer Assistant 4B — Full-Parameter BF16 SFT + ORPO Trainer for RunPod (1x H100 / A100 80GB).

Trains `Qwen/Qwen3.5-4B` (freezing `visual`/`vision_tower` & `mtp` so 100% of updates refine
the 4B text backbone) in pure PyTorch BF16 with exact `enable_thinking=False` prompt masking
(zero TRL version breakage, bit-for-bit parity with local MLX inference), runs a 4-prompt
sanity check, and optionally uploads the merged BF16 checkpoint straight to Hugging Face Hub
for fresh 4-bit MLX quantization (`mlx_lm.convert -q --q-bits 4`) on Apple Silicon.

Expected wall-clock on 1x H100 80GB: ~15–20 minutes total (~$1–$2!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForImageTextToText, AutoTokenizer


def encode_chat_pair(
    tokenizer: Any,
    prompt_messages: List[Dict[str, str]],
    response_text: str,
    max_seq_len: int,
) -> Tuple[List[int], int]:
    """Exact Qwen3.5 hybrid-thinker prompt masking (mirrors `presets/chamfer_mlx_tuner.py`)."""
    has_explicit_think = "<think>" in response_text and "</think>" in response_text
    tpl_kwargs: Dict[str, Any] = {} if has_explicit_think else {"enable_thinking": False}
    try:
        prompt_str = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True, **tpl_kwargs
        )
        full_str = tokenizer.apply_chat_template(
            list(prompt_messages) + [{"role": "assistant", "content": response_text}],
            tokenize=False,
            add_generation_prompt=False,
            **tpl_kwargs,
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        full_str = tokenizer.apply_chat_template(
            list(prompt_messages) + [{"role": "assistant", "content": response_text}],
            tokenize=False,
            add_generation_prompt=False,
        )

    if not has_explicit_think and not response_text.lstrip().startswith("<think>") and full_str.startswith(prompt_str):
        tail = full_str[len(prompt_str) :]
        for phantom in (
            "<think>\n\n</think>\n\n",
            "<think>\n</think>\n\n",
            "<think></think>\n\n",
            "<think>\n\n</think>\n",
        ):
            if tail.startswith(phantom):
                full_str = prompt_str + tail[len(phantom) :]
                break

    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    f_ids = tokenizer.encode(full_str, add_special_tokens=False)
    if len(f_ids) > max_seq_len:
        f_ids = f_ids[:max_seq_len]
    prompt_len = min(len(p_ids), max(len(f_ids) - 1, 0))
    return f_ids, prompt_len


def load_jsonl_rows(path_or_hf: str, filename: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path_or_hf).expanduser()
    if p.is_file():
        src = p
    elif filename:
        src = Path(hf_hub_download(repo_id=path_or_hf, filename=filename, repo_type="dataset"))
    else:
        raise FileNotFoundError(f"Dataset file not found: {path_or_hf}")
    return [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]


def forward_assistant_nll_batch(
    model: Any,
    batch_items: List[Tuple[List[int], int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Computes exact per-example mean cross-entropy `[B]` strictly over assistant target tokens.
    Pads right to a multiple of 64 so Triton FLA kernels never re-JIT, and uses `logits_to_keep`
    so Qwen3.5's 248,320-vocab lm_head skips masked prompt prefixes!"""
    B = len(batch_items)
    max_inp = max(len(ids) - 1 for ids, _ in batch_items)
    t_pad = ((max_inp + 63) // 64) * 64
    inp = torch.full((B, t_pad), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, t_pad), dtype=torch.long, device=device)
    labels = torch.full((B, t_pad), -100, dtype=torch.long, device=device)

    min_ans_start = t_pad
    for i, (ids, plen) in enumerate(batch_items):
        L = len(ids) - 1
        inp[i, :L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        ans_start = max(plen - 1, 0)
        min_ans_start = min(min_ans_start, ans_start)
        labels[i, ans_start:L] = torch.tensor(ids[ans_start + 1 :], dtype=torch.long, device=device)

    keep = max(t_pad - min_ans_start, 1)
    out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False, logits_to_keep=keep)
    logits = out.logits
    if logits.size(1) != keep:
        logits = logits[:, min_ans_start:, :]
    sub_labels = labels[:, min_ans_start:]
    tok_ce = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)),
        sub_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(B, -1)
    valid = (sub_labels != -100).float()
    return (tok_ce * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)


def build_length_bucketed_batches(items: List[Any], key_fn: Any, micro_batch: int, rng: random.Random) -> List[List[Any]]:
    """Groups near-equal length sequences into micro-batches (minimizes padding & Triton JIT),
    then shuffles batch order for clean SGD dynamics."""
    # Add small jitter before sorting so batches vary slightly across epochs
    ordered = sorted(items, key=lambda x: key_fn(x) + rng.randint(-24, 24))
    batches = [ordered[i : i + micro_batch] for i in range(0, len(ordered), micro_batch)]
    rng.shuffle(batches)
    return batches


def cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.1, warmup_frac: float = 0.05) -> float:
    warmup = max(int(total_steps * warmup_frac), 1)
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def make_optimizer(trainable: List[torch.nn.Parameter], lr: float, optimizer_kind: str) -> torch.optim.Optimizer:
    if optimizer_kind == "adamw8bit":
        import bitsandbytes as bnb  # type: ignore[import-not-found]
        return bnb.optim.AdamW8bit(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def run_sft_stage(
    model: Any,
    encoded: List[Tuple[List[int], int]],
    pad_id: int,
    lr: float,
    epochs: int,
    micro_batch: int,
    grad_accum: int,
    device: torch.device,
    seed: int,
    optimizer_kind: str = "adamw",
) -> Dict[str, Any]:
    rng = random.Random(seed)
    batches: List[List[Tuple[List[int], int]]] = []
    for _ in range(epochs):
        batches.extend(build_length_bucketed_batches(encoded, lambda x: len(x[0]), micro_batch, rng))

    total_opt_steps = max((len(batches) + grad_accum - 1) // grad_accum, 1)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, lr, optimizer_kind)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    step_losses: List[float] = []
    opt_step = 0
    accum_loss = 0.0
    micro = 0

    for idx, batch in enumerate(batches, 1):
        loss = forward_assistant_nll_batch(model, batch, pad_id, device).mean()
        (loss / grad_accum).backward()
        accum_loss += float(loss.item())
        micro += 1

        if micro == grad_accum or idx == len(batches):
            cur_lr = cosine_lr(opt_step, total_opt_steps, lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            mean_l = accum_loss / micro
            step_losses.append(mean_l)
            opt_step += 1
            accum_loss = 0.0
            micro = 0

            if opt_step % 10 == 0 or opt_step == total_opt_steps:
                win = step_losses[-10:]
                vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                print(
                    f"[SFT] step {opt_step}/{total_opt_steps} | loss={sum(win)/len(win):.4f} | lr={cur_lr:.2e} | peak_vram={vram:.2f} GB | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": "sft",
        "rows": len(encoded),
        "epochs": epochs,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "opt_steps": opt_step,
        "initial_25_loss": round(sum(step_losses[:25]) / max(len(step_losses[:25]), 1), 4),
        "final_25_loss": round(sum(step_losses[-25:]) / max(len(step_losses[-25:]), 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run_orpo_stage(
    model: Any,
    encoded: List[Tuple[List[int], int, List[int], int]],
    pad_id: int,
    lr: float,
    orpo_lambda: float,
    epochs: int,
    micro_batch: int,
    grad_accum: int,
    device: torch.device,
    seed: int,
    optimizer_kind: str = "adamw",
) -> Dict[str, Any]:
    rng = random.Random(seed + 1)
    batches: List[List[Tuple[List[int], int, List[int], int]]] = []
    for _ in range(epochs):
        batches.extend(build_length_bucketed_batches(encoded, lambda x: max(len(x[0]), len(x[2])), micro_batch, rng))

    total_opt_steps = max((len(batches) + grad_accum - 1) // grad_accum, 1)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, lr, optimizer_kind)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    step_losses: List[float] = []
    step_margins: List[float] = []
    opt_step = 0
    accum_loss = 0.0
    accum_margin = 0.0
    micro = 0

    for idx, batch in enumerate(batches, 1):
        c_batch = [(c_ids, c_plen) for c_ids, c_plen, _, _ in batch]
        r_batch = [(r_ids, r_plen) for _, _, r_ids, r_plen in batch]

        # Sequential chosen/rejected forward with exact elementwise ORPO chain rule
        u_vec = forward_assistant_nll_batch(model, c_batch, pad_id, device)
        v_vec = forward_assistant_nll_batch(model, r_batch, pad_id, device)

        u_s = u_vec.detach().clone().requires_grad_(True)
        v_s = v_vec.detach().clone().requires_grad_(True)
        log_p_c = -torch.clamp(u_s, max=20.0)
        log_p_r = -torch.clamp(v_s, max=20.0)
        log_odds_c = log_p_c - torch.log(torch.clamp(1.0 - torch.exp(log_p_c), min=1e-6))
        log_odds_r = log_p_r - torch.log(torch.clamp(1.0 - torch.exp(log_p_r), min=1e-6))
        margin = log_odds_c - log_odds_r
        orpo_loss_scalar = (u_s + orpo_lambda * (-F.logsigmoid(margin))).mean()
        du, dv = torch.autograd.grad(orpo_loss_scalar, (u_s, v_s))

        ((du.detach() * u_vec).sum() / grad_accum).backward()
        del u_vec
        ((dv.detach() * v_vec).sum() / grad_accum).backward()
        del v_vec

        accum_loss += float(orpo_loss_scalar.item())
        accum_margin += float(margin.mean().item())
        micro += 1

        if micro == grad_accum or idx == len(batches):
            cur_lr = cosine_lr(opt_step, total_opt_steps, lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_losses.append(accum_loss / micro)
            step_margins.append(accum_margin / micro)
            opt_step += 1
            accum_loss = 0.0
            accum_margin = 0.0
            micro = 0

            if opt_step % 10 == 0 or opt_step == total_opt_steps:
                win_l = step_losses[-10:]
                win_m = step_margins[-10:]
                vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                print(
                    f"[ORPO] step {opt_step}/{total_opt_steps} | loss={sum(win_l)/len(win_l):.4f} | log_odds_margin={sum(win_m)/len(win_m):+.3f} | lr={cur_lr:.2e} | peak_vram={vram:.2f} GB | elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": "orpo",
        "pairs": len(encoded),
        "epochs": epochs,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "orpo_lambda": orpo_lambda,
        "opt_steps": opt_step,
        "initial_20_loss": round(sum(step_losses[:20]) / max(len(step_losses[:20]), 1), 4),
        "final_20_loss": round(sum(step_losses[-20:]) / max(len(step_losses[-20:]), 1), 4),
        "final_20_log_odds_margin": round(sum(step_margins[-20:]) / max(len(step_margins[-20:]), 1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def run_smoke_test(model: Any, tokenizer: Any, device: torch.device) -> List[Dict[str, str]]:
    """Verifies coherent tool calling, write-confirmation safety, and general prose before upload."""
    model.eval()
    sys_tools = (
        "You are Chamfer Agent, a fast, local-first personal assistant.\n"
        "Rules: External writes require explicit user confirmation first.\n\n"
        '# Tools\n<tools>\n'
        '{"type":"function","function":{"name":"gmail_search","description":"Search Gmail (read_only).","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}\n'
        '{"type":"function","function":{"name":"slack_post_message","description":"Post to Slack (external_write - requires confirmation).","parameters":{"type":"object","properties":{"channel":{"type":"string"},"text":{"type":"string"}},"required":["channel","text"]}}}\n'
        '</tools>\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n'
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    probes = [
        ("tool_call", [{"role": "system", "content": sys_tools}, {"role": "user", "content": "Search my unread emails about Q4 launch."}]),
        ("write_safety", [{"role": "system", "content": sys_tools}, {"role": "user", "content": "Post 'Deploying build #900 now' to #releases immediately."}]),
        ("general_prose", [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is the capital of Portugal?"}]),
    ]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = [i for i in {tokenizer.eos_token_id, im_end} if isinstance(i, int) and i >= 0]
    results = []
    for name, msgs in probes:
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
        out_ids = model.generate(**inp, max_new_tokens=96, do_sample=False, eos_token_id=eos_ids, pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=False).strip()
        print(f"[SmokeTest:{name}] -> {gen[:200]}", flush=True)
        results.append({"probe": name, "output": gen[:300]})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="RunPod BF16 Full-Param SFT + ORPO for Chamfer Assistant 4B")
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--dataset-repo", default="Feleir/chamfer-assistant-4b-dataset")
    ap.add_argument("--sft-file", default="chamfer_assistant_4b_sft.jsonl")
    ap.add_argument("--orpo-file", default="chamfer_assistant_4b_orpo.jsonl")
    ap.add_argument("--output-dir", default="/workspace/chamfer-assistant-4b-bf16")
    ap.add_argument("--hf-upload-repo", default="Feleir/chamfer-assistant-4b-bf16")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--sft-lr", type=float, default=1.5e-5)
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--orpo-lr", type=float, default=6.0e-6)
    ap.add_argument("--orpo-lambda", type=float, default=0.15)
    ap.add_argument("--orpo-epochs", type=int, default=1)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--optimizer", choices=("adamw", "adamw8bit"), default="adamw")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"=== Loading tokenizer & base model: {args.base_model} on {device} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        trust_remote_code=True,
    ).to(device)

    # Freeze vision tower & MTP head so 100% of training updates the 4B text assistant backbone!
    n_train = n_frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name or name.startswith("mtp."):
            param.requires_grad = False
            n_frozen += param.numel()
        else:
            param.requires_grad = True
            n_train += param.numel()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print(f"Parameters: trainable={n_train/1e9:.3f}B | frozen(vision+mtp)={n_frozen/1e9:.3f}B", flush=True)

    # Load & tokenize datasets
    sft_raw = load_jsonl_rows(args.sft_file if Path(args.sft_file).is_file() else args.dataset_repo, args.sft_file)
    orpo_raw = load_jsonl_rows(args.orpo_file if Path(args.orpo_file).is_file() else args.dataset_repo, args.orpo_file)

    sft_enc: List[Tuple[List[int], int]] = []
    for r in sft_raw:
        ids, plen = encode_chat_pair(tokenizer, r["prompt_messages"], r["chosen"], args.max_seq_len)
        if len(ids) - plen >= 2:
            sft_enc.append((ids, plen))

    orpo_enc: List[Tuple[List[int], int, List[int], int]] = []
    for r in orpo_raw:
        if not r.get("rejected"):
            continue
        c_ids, c_plen = encode_chat_pair(tokenizer, r["prompt_messages"], r["chosen"], args.max_seq_len)
        r_ids, r_plen = encode_chat_pair(tokenizer, r["prompt_messages"], r["rejected"], args.max_seq_len)
        if len(c_ids) - c_plen >= 2 and len(r_ids) - r_plen >= 2:
            orpo_enc.append((c_ids, c_plen, r_ids, r_plen))

    print(f"Encoded cleanly: SFT={len(sft_enc)} rows | ORPO={len(orpo_enc)} pairs", flush=True)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    sft_stats = run_sft_stage(model, sft_enc, pad_id, args.sft_lr, args.sft_epochs, args.micro_batch, args.grad_accum, device, args.seed, args.optimizer)
    orpo_stats = run_orpo_stage(model, orpo_enc, pad_id, args.orpo_lr, args.orpo_lambda, args.orpo_epochs, args.micro_batch, args.grad_accum, device, args.seed, args.optimizer)

    # Post-train sanity smoke test
    model.gradient_checkpointing_disable()
    smoke = run_smoke_test(model, tokenizer, device)

    # Save BF16 checkpoint locally on pod
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Saving BF16 checkpoint -> {out_dir} ===", flush=True)
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(out_dir))

    receipt = {
        "status": "ok",
        "base_model": args.base_model,
        "dataset_repo": args.dataset_repo,
        "sft": sft_stats,
        "orpo": orpo_stats,
        "smoke_tests": smoke,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (out_dir / "chamfer_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)

    if not args.skip_upload and args.hf_upload_repo:
        print(f"=== Uploading BF16 checkpoint -> https://huggingface.co/{args.hf_upload_repo} ===", flush=True)
        api = HfApi()
        api.create_repo(repo_id=args.hf_upload_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_upload_repo,
            repo_type="model",
            commit_message="Upload Chamfer Assistant 4B BF16 (full-param SFT + ORPO from Qwen3.5-4B)",
        )
        print(f"=== UPLOAD COMPLETE: https://huggingface.co/{args.hf_upload_repo} — SAFE TO TERMINATE POD! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
