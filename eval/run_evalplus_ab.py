#!/usr/bin/env python3
"""
Official EvalPlus (HumanEval & HumanEval+ 80x Edge-Case Suite) A/B Benchmark Runner.

Compares:
  1. Raw Ollama Default (`/api/chat` direct, unguided default model behavior)
  2. Chamfer Harness (`chamfer exec` / `chamfer serve` surgical prompt + Tree-sitter AST gate
     + Spec docstring contract check inside Seatbelt kernel sandbox)

Measures across N official HumanEval+ tasks:
  - Functional Accuracy: Base `HumanEval Pass@1` and 80x Edge-Case `HumanEval+ Pass@1`
  - Code Quality: `ruff` linter warning count, AST Cyclomatic Complexity, non-comment LOC
  - Token Economics: Input, Reasoning, Code Output, Total Tokens, and Effective Tokens / HumanEval+ Pass
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from evalplus.data import get_human_eval_plus


def extract_code(raw: str, entry_point: str, prompt_header: str) -> str:
    # Strip any inline <think>...</think> blocks if present
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fences = re.findall(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fences:
        for block in fences:
            if f"def {entry_point}" in block:
                return block.strip()
        return fences[0].strip()
    if f"def {entry_point}" in cleaned:
        return cleaned
    return prompt_header + "\n" + cleaned


def python_code_quality(code: str, ruff_bin: str) -> dict:
    loc = sum(
        1
        for line in code.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    max_cc = 1
    syntax_valid = True
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = 1
                for sub in ast.walk(node):
                    if isinstance(
                        sub,
                        (
                            ast.If,
                            ast.For,
                            ast.AsyncFor,
                            ast.While,
                            ast.ExceptHandler,
                            ast.IfExp,
                            ast.BoolOp,
                        ),
                    ):
                        cc += 1
                max_cc = max(max_cc, cc)
    except SyntaxError:
        syntax_valid = False

    lint_warnings = 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n")
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [ruff_bin, "check", "--select", "E,F,W,B", "--output-format=json", tmp_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.stdout.strip():
            lint_warnings = len(json.loads(proc.stdout))
    except Exception:
        pass
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return {
        "syntax_valid": syntax_valid,
        "loc": loc,
        "max_cc": max_cc,
        "ruff_warnings": lint_warnings,
    }


def evaluate_solution_evalplus(problem: dict, full_code: str) -> tuple[bool, bool]:
    """
    Executes official EvalPlus `HumanEval` (`base_input`) AND 80x `HumanEval+` (`plus_input`)
    test vectors against `canonical_solution` inside an isolated subprocess (using macOS
    Seatbelt kernel sandboxing when available, avoiding EvalPlus's Linux-only setrlimit bug).
    """
    harness_script = """
import json, math, sys

payload = json.loads(sys.stdin.read())
ref_ns = {}
exec(compile(payload["ref_code"], "<canonical>", "exec"), ref_ns)
ref_fn = ref_ns[payload["entry_point"]]

cand_ns = {}
exec(compile(payload["cand_code"], "<candidate>", "exec"), cand_ns)
if payload["entry_point"] not in cand_ns:
    print(json.dumps({"base": False, "plus": False}))
    sys.exit(0)
cand_fn = cand_ns[payload["entry_point"]]
atol = payload["atol"] or 0.0

def eq(a, b):
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= max(atol, 1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    return a == b

for inp in payload["base_input"]:
    if not eq(cand_fn(*inp), ref_fn(*inp)):
        print(json.dumps({"base": False, "plus": False}))
        sys.exit(0)

for inp in payload["plus_input"]:
    if not eq(cand_fn(*inp), ref_fn(*inp)):
        print(json.dumps({"base": True, "plus": False}))
        sys.exit(0)

print(json.dumps({"base": True, "plus": True}))
"""
    stdin_data = json.dumps(
        {
            "ref_code": problem["prompt"] + problem["canonical_solution"],
            "cand_code": full_code,
            "entry_point": problem["entry_point"],
            "base_input": problem["base_input"],
            "plus_input": problem["plus_input"],
            "atol": problem["atol"],
        }
    )
    cmd = [sys.executable, "-c", harness_script]
    if sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"):
        cmd = [
            "/usr/bin/sandbox-exec",
            "-p",
            "(version 1)(allow default)(deny network*)(deny file-write*)",
        ] + cmd
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=8,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, False
        parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(parsed.get("base")), bool(parsed.get("plus"))
    except Exception:
        return False, False


def call_raw_ollama_default(ollama_url: str, model_tag: str, prompt: str) -> dict:
    """Baseline Arm A: Standard unguided Ollama /api/chat call (default thinking & chat behavior)."""
    t0 = time.time()
    payload = {
        "model": model_tag,
        "messages": [
            {
                "role": "user",
                "content": f"Complete the following Python function:\n\n{prompt}",
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 1536},
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data.get("message", {})
    thinking = msg.get("thinking", "") or ""
    content = msg.get("content", "") or ""
    in_tok = int(data.get("prompt_eval_count", 0))
    eval_tok = int(data.get("eval_count", 0))
    if thinking and content:
        ratio = len(thinking) / (len(thinking) + len(content))
        reason_tok = round(eval_tok * ratio)
        code_tok = max(eval_tok - reason_tok, 0)
    elif thinking:
        reason_tok, code_tok = eval_tok, 0
    else:
        reason_tok, code_tok = 0, eval_tok
    return {
        "content": content,
        "input_tokens": in_tok,
        "reasoning_tokens": reason_tok,
        "code_output_tokens": code_tok,
        "total_tokens": in_tok + eval_tok,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


def call_chamfer_proxy(proxy_url: str, model_spec: str, prompt: str) -> dict:
    """Treatment Arm B: Chamfer Eval Proxy (`chamfer serve` — surgical framing, think=off, 0-ms Tree-sitter gate)."""
    t0 = time.time()
    payload = {
        "model": model_spec,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Implement the following Python function cleanly (include required imports, "
                    "handle all docstring edge cases, return ONLY Python code):\n\n"
                    f"{prompt}"
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    req = urllib.request.Request(
        f"{proxy_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    in_tok = int(usage.get("prompt_tokens", 0))
    out_tok = int(usage.get("completion_tokens", 0))
    return {
        "content": content,
        "input_tokens": in_tok,
        "reasoning_tokens": 0,
        "code_output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


def summarize_arm(name: str, rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    base_pass = sum(1 for r in rows if r["base_pass"])
    plus_pass = sum(1 for r in rows if r["plus_pass"])
    lint_clean_plus = sum(
        1 for r in rows if r["plus_pass"] and r["quality"]["ruff_warnings"] == 0
    )
    tot_in = sum(r["input_tokens"] for r in rows)
    tot_reason = sum(r["reasoning_tokens"] for r in rows)
    tot_code = sum(r["code_output_tokens"] for r in rows)
    tot_tok = sum(r["total_tokens"] for r in rows)
    tot_ms = sum(r["elapsed_ms"] for r in rows)
    avg_cc = sum(r["quality"]["max_cc"] for r in rows) / n
    tot_warns = sum(r["quality"]["ruff_warnings"] for r in rows)

    return {
        "arm": name,
        "tasks": len(rows),
        "humaneval_base_pass_at_1_pct": (base_pass / n) * 100.0,
        "humaneval_plus_pass_at_1_pct": (plus_pass / n) * 100.0,
        "base_passed": base_pass,
        "plus_passed": plus_pass,
        "lint_clean_plus_passed": lint_clean_plus,
        "total_ruff_warnings": tot_warns,
        "avg_cyclomatic_complexity": round(avg_cc, 2),
        "total_input_tokens": tot_in,
        "total_reasoning_tokens": tot_reason,
        "total_code_output_tokens": tot_code,
        "total_tokens": tot_tok,
        "avg_tokens_per_task": round(tot_tok / n, 1),
        "effective_tokens_per_plus_solved": round(tot_tok / max(plus_pass, 1), 1),
        "total_wall_secs": round(tot_ms / 1000.0, 2),
        "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--model-tag", default="qwen3.5:4b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18788/v1")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    ruff_bin = str(repo_root / "eval" / ".venv" / "bin" / "ruff")

    dataset = get_human_eval_plus()
    task_ids = sorted(dataset.keys(), key=lambda k: int(k.split("/")[1]))[: args.limit]

    raw_rows = []
    chamfer_rows = []

    for tid in task_ids:
        prob = dataset[tid]
        # Arm A: Raw Ollama
        raw_res = call_raw_ollama_default(args.ollama_url, args.model_tag, prob["prompt"])
        raw_code = extract_code(raw_res["content"], prob["entry_point"], prob["prompt"])
        raw_q = python_code_quality(raw_code, ruff_bin)
        raw_base_ok, raw_plus_ok = (
            evaluate_solution_evalplus(prob, raw_code) if raw_q["syntax_valid"] else (False, False)
        )
        raw_rows.append(
            {
                "task_id": tid,
                "base_pass": raw_base_ok,
                "plus_pass": raw_plus_ok,
                "quality": raw_q,
                **{k: v for k, v in raw_res.items() if k != "content"},
            }
        )

        # Arm B: Chamfer Proxy
        ch_res = call_chamfer_proxy(args.proxy_url, f"ollama/{args.model_tag}", prob["prompt"])
        ch_code = extract_code(ch_res["content"], prob["entry_point"], prob["prompt"])
        ch_q = python_code_quality(ch_code, ruff_bin)
        ch_base_ok, ch_plus_ok = (
            evaluate_solution_evalplus(prob, ch_code) if ch_q["syntax_valid"] else (False, False)
        )
        chamfer_rows.append(
            {
                "task_id": tid,
                "base_pass": ch_base_ok,
                "plus_pass": ch_plus_ok,
                "quality": ch_q,
                **{k: v for k, v in ch_res.items() if k != "content"},
            }
        )
        print(
            f"[{tid}] Raw(HE+={raw_plus_ok}, tok={raw_res['total_tokens']}, ms={raw_res['elapsed_ms']}) "
            f"vs Chamfer(HE+={ch_plus_ok}, tok={ch_res['total_tokens']}, ms={ch_res['elapsed_ms']})",
            flush=True,
        )

    raw_sum = summarize_arm(f"Raw Ollama ({args.model_tag} default)", raw_rows)
    ch_sum = summarize_arm(f"Chamfer Harness (ollama/{args.model_tag})", chamfer_rows)

    tok_reduction = (
        ((raw_sum["total_tokens"] - ch_sum["total_tokens"]) / max(raw_sum["total_tokens"], 1))
        * 100.0
    )
    speedup = raw_sum["total_wall_secs"] / max(ch_sum["total_wall_secs"], 0.01)

    report = {
        "benchmark": "EvalPlus (HumanEval & HumanEval+ v0.1.10)",
        "num_tasks": len(task_ids),
        "token_reduction_pct": round(tok_reduction, 2),
        "wall_clock_speedup_x": round(speedup, 2),
        "raw_ollama_baseline": raw_sum,
        "chamfer_harness": ch_sum,
    }
    out_str = json.dumps(report, indent=2)
    print("\n=== EVALPLUS A/B SUMMARY ===")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("raw_ollama_baseline", "chamfer_harness")
            },
            indent=2,
        )
    )
    for arm in (raw_sum, ch_sum):
        print(
            json.dumps({k: v for k, v in arm.items() if k != "samples"}, indent=2)
        )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(out_str, encoding="utf-8")


if __name__ == "__main__":
    main()
