#!/usr/bin/env python3
"""
Official BigCodeBench-Hard (v0.1.4, 148 Multi-Library Real-World Tasks) Benchmark Runner.

Replaces legacy HumanEval with BigCode's modern multi-library API composition benchmark
(pandas, numpy, matplotlib, scipy, scikit-learn, flask, bs4, subprocess, sqlite3, etc.).

Measures:
  1. Single-Shot `Pass@1` (apples-to-apples with official BigCodeBench-Hard Instruct leaderboard)
  2. Chamfer Agentic `Pass@2` (<= 1 Seatbelt-sandboxed unittest distilled repair via `chamfer exec`)
  3. Matched Raw Ollama vs. Chamfer A/B token efficiency, latency, and `ruff` + McCabe CC code quality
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

from datasets import load_dataset


def extract_python_code(raw: str, entry_point: str, code_prompt: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    fences = re.findall(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    candidate = ""
    if fences:
        for block in fences:
            if f"def {entry_point}" in block:
                candidate = block.strip()
                break
        if not candidate:
            candidate = fences[0].strip()
    elif f"def {entry_point}" in cleaned:
        candidate = cleaned
    else:
        return code_prompt.rstrip() + "\n" + cleaned

    # Ensure required imports from code_prompt are preserved if the model omitted them
    prompt_imports = [
        line
        for line in code_prompt.splitlines()
        if line.strip().startswith(("import ", "from "))
        and line.strip() not in candidate
    ]
    if prompt_imports:
        return "\n".join(prompt_imports) + "\n" + candidate
    return candidate


def score_python_quality(code: str, ruff_bin: str) -> dict:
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
            [ruff_bin, "check", "--select", "E9,F63,F7,F82,B", "--output-format=json", tmp_path],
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


def run_bcb_unittest_sandboxed(cand_code: str, test_code: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        canon_td = os.path.realpath(td)
        full_script = (
            cand_code
            + "\n\n"
            + test_code
            + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=1)\n"
        )
        script_path = os.path.join(canon_td, "bcb_eval.py")
        Path(script_path).write_text(full_script, encoding="utf-8")

        cmd = [sys.executable, script_path]
        if sys.platform == "darwin" and os.path.exists("/usr/bin/sandbox-exec"):
            sbpl = (
                "(version 1)(allow default)(deny network*)(deny file-write*)"
                f'(allow file-write* (literal "/dev/null") (subpath "{canon_td}"))'
            )
            cmd = ["/usr/bin/sandbox-exec", "-p", sbpl] + cmd

        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=canon_td,
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=canon_td,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0:
                return True, ""
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            tail = "\n".join(combined.splitlines()[-12:])
            return False, tail[:600]
        except subprocess.TimeoutExpired:
            return False, "TimeoutExpired (20s)"
        except Exception as exc:
            return False, str(exc)[:300]


def call_raw_gemini(model_spec: str, instruct_prompt: str, code_prompt: str) -> dict:
    t0 = time.time()
    model_name = model_spec.split("/", 1)[-1]
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        key_file = Path.home() / ".config" / "chamfer" / "gemini_api_key"
        if key_file.is_file():
            key = key_file.read_text(encoding="utf-8").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:streamGenerateContent?alt=sse"
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": f"{instruct_prompt}\n\nStarter signature & imports:\n```python\n{code_prompt}\n```"
                    }
                ],
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 8192},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"x-goog-api-key": key or "", "Content-Type": "application/json"},
        method="POST",
    )
    raw = ""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            break
        except Exception:
            if attempt == 3:
                return {
                    "content": "",
                    "input_tokens": 0,
                    "reasoning_tokens": 0,
                    "code_output_tokens": 0,
                    "total_tokens": 0,
                    "elapsed_ms": int((time.time() - t0) * 1000),
                }
            time.sleep(6.0 * (attempt + 1))

    content_parts = []
    in_tok = reason_tok = code_tok = 0
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            try:
                frame = json.loads(line[5:].strip())
            except Exception:
                continue
            for p in (
                frame.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [])
            ):
                if not p.get("thought", False) and p.get("text"):
                    content_parts.append(p["text"])
            meta = frame.get("usageMetadata") or {}
            if meta:
                in_tok = int(meta.get("promptTokenCount", in_tok))
                reason_tok = int(meta.get("thoughtsTokenCount", reason_tok))
                code_tok = int(meta.get("candidatesTokenCount", code_tok))
    return {
        "content": "".join(content_parts),
        "input_tokens": in_tok,
        "reasoning_tokens": reason_tok,
        "code_output_tokens": code_tok,
        "total_tokens": in_tok + reason_tok + code_tok,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }


def call_raw_ollama(ollama_url: str, model_tag: str, instruct_prompt: str, code_prompt: str) -> dict:
    t0 = time.time()
    payload = {
        "model": model_tag,
        "messages": [
            {
                "role": "user",
                "content": f"{instruct_prompt}\n\nStarter signature & imports:\n```python\n{code_prompt}\n```",
            }
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 2048},
    }
    req = urllib.request.Request(
        f"{ollama_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 1:
                return {
                    "content": "",
                    "input_tokens": 0,
                    "reasoning_tokens": 0,
                    "code_output_tokens": 0,
                    "total_tokens": 0,
                    "elapsed_ms": int((time.time() - t0) * 1000),
                }
            time.sleep(1.0)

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


def run_chamfer_exec_bcb(
    chamfer_bin: str,
    py_bin: str,
    model_tag: str,
    instruct_prompt: str,
    code_prompt: str,
    test_code: str,
    max_retries: int = 1,
    routing_policy: str = "local-only",
    hybrid_model: str = "",
    no_smart_route: bool = False,
) -> tuple[str, bool, bool, dict]:
    with tempfile.TemporaryDirectory() as td:
        canon_td = os.path.realpath(td)
        sol_path = os.path.join(canon_td, "solution.py")
        tst_path = os.path.join(canon_td, "test_solution.py")
        Path(sol_path).write_text(code_prompt.rstrip() + "\n    pass\n", encoding="utf-8")
        Path(tst_path).write_text(
            "from solution import *\n\n"
            + test_code
            + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=1)\n",
            encoding="utf-8",
        )
        for gcmd in [
            ["git", "init", "--quiet", "-b", "main"],
            ["git", "config", "user.name", "BCB"],
            ["git", "config", "user.email", "bcb@chamfer.local"],
            ["git", "add", "-A"],
            ["git", "commit", "--quiet", "-m", "init"],
        ]:
            subprocess.run(gcmd, cwd=canon_td, check=True)

        verify_cmd = f"MPLBACKEND=Agg '{py_bin}' test_solution.py"
        task_prompt = (
            "Implement `solution.py` satisfying every library, return-type, and edge-case requirement below. "
            "Keep all required imports in `solution.py` and do NOT modify `test_solution.py`.\n\n"
            f"{instruct_prompt}"
        )
        t0 = time.time()
        receipt = {}
        model_arg = model_tag if "/" in model_tag else f"ollama/{model_tag}"
        cmd = [
            chamfer_bin,
            "--repo",
            canon_td,
            "--routing-policy",
            routing_policy,
        ]
        if hybrid_model.strip():
            cmd.extend(["--hybrid-model", hybrid_model.strip()])
        if no_smart_route:
            cmd.append("--no-smart-route")
        cmd.extend(
            [
                "exec",
                "--stdin",
                "--files",
                "solution.py",
                "--model",
                model_arg,
                "--verify-cmd",
                verify_cmd,
                "--max-retries",
                str(max_retries),
                "--apply",
                "--output",
                "json",
            ]
        )
        try:
            proc = subprocess.run(
                cmd,
                input=task_prompt,
                env=dict(os.environ, CHAMFER_DISABLE_AUTO_DREAM="1"),
                capture_output=True,
                text=True,
                timeout=420,
            )
            try:
                receipt = json.loads(proc.stdout)
            except Exception:
                pass
        except subprocess.TimeoutExpired:
            pass
        elapsed_ms = int((time.time() - t0) * 1000)

        final_code = Path(sol_path).read_text(encoding="utf-8", errors="ignore")
        # Double-verify against pristine test harness outside agent worktree
        verified_ok, _ = run_bcb_unittest_sandboxed(final_code, test_code)
        retries_used = int(receipt.get("retries_used", 0))
        p1 = verified_ok and retries_used == 0
        p2 = verified_ok
        tok = receipt.get("tokens", {})
        in_tok = int(tok.get("input_tokens", 0))
        reason_tok = int(tok.get("reasoning_tokens", 0))
        code_tok = int(tok.get("code_output_tokens", 0))
        return (
            final_code,
            p1,
            p2,
            {
                "input_tokens": in_tok,
                "reasoning_tokens": reason_tok,
                "code_output_tokens": code_tok,
                "total_tokens": in_tok + reason_tok + code_tok,
                "retries_used": retries_used,
                "elapsed_ms": elapsed_ms,
                "cost_usd": float(receipt.get("cost_usd", 0.0)),
                "cloud_equiv_usd": float(receipt.get("cloud_equiv_usd", 0.0)),
                "winning_model": f"{receipt.get('provider', '')}/{receipt.get('model', '')}".strip("/"),
            },
        )


def call_chamfer_proxy(proxy_url: str, model_spec: str, user_msg: str) -> dict:
    t0 = time.time()
    payload = {
        "model": model_spec,
        "messages": [{"role": "user", "content": user_msg}],
        "temperature": 0.0,
        "max_tokens": 1280,
    }
    req = urllib.request.Request(
        f"{proxy_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 1:
                return {
                    "content": "",
                    "input_tokens": 0,
                    "reasoning_tokens": 0,
                    "code_output_tokens": 0,
                    "total_tokens": 0,
                    "elapsed_ms": int((time.time() - t0) * 1000),
                }
            time.sleep(1.0)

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


def summarize_bcb(name: str, rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    p1 = sum(1 for r in rows if r["pass_at_1"])
    p2 = sum(1 for r in rows if r["pass_at_2"])
    clean_p2 = sum(
        1 for r in rows if r["pass_at_2"] and r["quality"]["ruff_warnings"] == 0
    )
    tot_in = sum(r["input_tokens"] for r in rows)
    tot_reason = sum(r["reasoning_tokens"] for r in rows)
    tot_code = sum(r["code_output_tokens"] for r in rows)
    tot_tok = sum(r["total_tokens"] for r in rows)
    tot_ms = sum(r["elapsed_ms"] for r in rows)
    tot_cost = sum(float(r.get("cost_usd", 0.0)) for r in rows)
    avg_cc = sum(r["quality"]["max_cc"] for r in rows) / n
    tot_warns = sum(r["quality"]["ruff_warnings"] for r in rows)
    tier_wins: dict[str, int] = {}
    for r in rows:
        if r["pass_at_2"]:
            wm = r.get("winning_model") or "unknown"
            tier_wins[wm] = tier_wins.get(wm, 0) + 1

    return {
        "arm": name,
        "tasks": len(rows),
        "pass_at_1_count": p1,
        "pass_at_1_pct": round((p1 / n) * 100.0, 2),
        "pass_at_2_count": p2,
        "pass_at_2_pct": round((p2 / n) * 100.0, 2),
        "lint_clean_solved": clean_p2,
        "total_ruff_warnings": tot_warns,
        "avg_cyclomatic_complexity": round(avg_cc, 2),
        "total_input_tokens": tot_in,
        "total_reasoning_tokens": tot_reason,
        "total_code_output_tokens": tot_code,
        "total_tokens": tot_tok,
        "avg_tokens_per_task": round(tot_tok / n, 1),
        "effective_tokens_per_solved": round(tot_tok / max(p2, 1), 1),
        "total_cost_usd": round(tot_cost, 6),
        "solved_by_tier": tier_wins,
        "total_wall_secs": round(tot_ms / 1000.0, 2),
        "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--ab-limit", type=int, default=15)
    parser.add_argument("--model-tag", default="qwen3.5:9b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--proxy-bind", default="127.0.0.1:18791")
    parser.add_argument("--auto-serve", action="store_true")
    parser.add_argument("--use-exec", action="store_true", help="Use full `chamfer exec` v0.2 worktree & sandboxed UT pipeline")
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--routing-policy", default="local-only")
    parser.add_argument("--hybrid-model", default="")
    parser.add_argument("--no-smart-route", action="store_true")
    parser.add_argument("--out-json", default="eval/results/bigcodebench_hard_qwen35_9b.json")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    chamfer_bin = str(repo_root / "target" / "release" / "chamfer")
    py_bin = str(repo_root / "eval" / ".venv" / "bin" / "python")
    ruff_bin = str(repo_root / "eval" / ".venv" / "bin" / "ruff")
    proxy_url = f"http://{args.proxy_bind}/v1"

    serve_proc = None
    if args.auto_serve and not args.use_exec:
        serve_proc = subprocess.Popen(
            [chamfer_bin, "serve", "--bind", args.proxy_bind, "--model", f"ollama/{args.model_tag}"],
            cwd=str(repo_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{proxy_url}/models", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)

    bcb = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    total_n = min(args.limit, len(bcb))

    raw_rows = []
    chamfer_rows = []

    try:
        for idx in range(total_n):
            row = bcb[idx]
            tid = row["task_id"]
            entry = row["entry_point"]
            instruct = row["instruct_prompt"]
            cprompt = row["code_prompt"]
            test_src = row["test"]

            raw_str = "skipped"
            if idx < args.ab_limit:
                first_tier = args.model_tag.split(",")[0].strip()
                if first_tier.startswith("gemini/"):
                    raw_res = call_raw_gemini(first_tier, instruct, cprompt)
                else:
                    raw_res = call_raw_ollama(args.ollama_url, first_tier.removeprefix("ollama/"), instruct, cprompt)
                raw_code = extract_python_code(raw_res["content"], entry, cprompt)
                raw_q = score_python_quality(raw_code, ruff_bin)
                raw_ok, _ = (
                    run_bcb_unittest_sandboxed(raw_code, test_src)
                    if raw_q["syntax_valid"]
                    else (False, "SyntaxError")
                )
                raw_rows.append(
                    {
                        "task_id": tid,
                        "pass_at_1": raw_ok,
                        "pass_at_2": raw_ok,
                        "quality": raw_q,
                        **{k: v for k, v in raw_res.items() if k != "content"},
                    }
                )
                raw_str = f"P@1={raw_ok}, tok={raw_res['total_tokens']}, ms={raw_res['elapsed_ms']}"

            if args.use_exec:
                final_code, p1_ok, p2_ok, stats = run_chamfer_exec_bcb(
                    chamfer_bin,
                    py_bin,
                    args.model_tag,
                    instruct,
                    cprompt,
                    test_src,
                    max_retries=args.max_retries,
                    routing_policy=args.routing_policy,
                    hybrid_model=args.hybrid_model,
                    no_smart_route=args.no_smart_route,
                )
                final_q = score_python_quality(final_code, ruff_bin)
                in_tok = stats["input_tokens"]
                reason_tok = stats["reasoning_tokens"]
                out_tok = stats["code_output_tokens"]
                elapsed_ms = stats["elapsed_ms"]
                cost_usd = stats.get("cost_usd", 0.0)
                win_model = stats.get("winning_model", args.model_tag)
            else:
                cost_usd = 0.0
                # Chamfer Attempt 1 (Pass@1)
                base_prompt = (
                    "Implement the complete Python solution satisfying all library, return-type, and edge-case requirements. "
                    "Return ONLY valid Python code including all imports:\n\n"
                    f"{instruct}\n\n```python\n{cprompt}\n```"
                )
                ch1 = call_chamfer_proxy(proxy_url, f"ollama/{args.model_tag}", base_prompt)
                code1 = extract_python_code(ch1["content"], entry, cprompt)
                q1 = score_python_quality(code1, ruff_bin)
                p1_ok, fail_diag = (
                    run_bcb_unittest_sandboxed(code1, test_src)
                    if q1["syntax_valid"]
                    else (False, "SyntaxError in generated Python code")
                )

                p2_ok = p1_ok
                final_q = q1
                in_tok = ch1["input_tokens"]
                reason_tok = 0
                out_tok = ch1["code_output_tokens"]
                elapsed_ms = ch1["elapsed_ms"]

                # Chamfer Attempt 2 (Stateless bounded unittest-distilled repair -> Pass@2)
                if not p1_ok:
                    repair_prompt = (
                        f"{base_prompt}\n\nPREVIOUS_IMPLEMENTATION:\n```python\n{code1}\n```\n\n"
                        f"FAILING_UNITTEST_DIAGNOSTIC:\n{fail_diag}\n\n"
                        "Return ONLY the corrected complete Python implementation."
                    )
                    ch2 = call_chamfer_proxy(proxy_url, f"ollama/{args.model_tag}", repair_prompt)
                    code2 = extract_python_code(ch2["content"], entry, cprompt)
                    q2 = score_python_quality(code2, ruff_bin)
                    ok2, _ = (
                        run_bcb_unittest_sandboxed(code2, test_src)
                        if q2["syntax_valid"]
                        else (False, "SyntaxError")
                    )
                    in_tok += ch2["input_tokens"]
                    out_tok += ch2["code_output_tokens"]
                    elapsed_ms += ch2["elapsed_ms"]
                    if ok2:
                        p2_ok = True
                        final_q = q2

            chamfer_rows.append(
                {
                    "task_id": tid,
                    "pass_at_1": p1_ok,
                    "pass_at_2": p2_ok,
                    "quality": final_q,
                    "input_tokens": in_tok,
                    "reasoning_tokens": reason_tok,
                    "code_output_tokens": out_tok,
                    "total_tokens": in_tok + reason_tok + out_tok,
                    "elapsed_ms": elapsed_ms,
                    "cost_usd": cost_usd,
                    "winning_model": win_model if args.use_exec else f"ollama/{args.model_tag}",
                }
            )
            print(
                f"[BCB-Hard {idx+1}/{total_n} {tid}] Raw({raw_str}) | "
                f"Chamfer(P@1={p1_ok}, P@2={p2_ok}, model={win_model if args.use_exec else args.model_tag}, tok={in_tok+reason_tok+out_tok}, ms={elapsed_ms})",
                flush=True,
            )
    finally:
        if serve_proc is not None:
            serve_proc.terminate()
            try:
                serve_proc.wait(timeout=5)
            except Exception:
                serve_proc.kill()

    label_spec = args.model_tag if "/" in args.model_tag else f"ollama/{args.model_tag}"
    ch_full = summarize_bcb(f"Chamfer ({label_spec}, {len(chamfer_rows)} BigCodeBench-Hard tasks)", chamfer_rows)
    ch_ab = summarize_bcb(f"Chamfer ({label_spec}, matched {len(raw_rows)}-task A/B)", chamfer_rows[: len(raw_rows)])
    raw_ab = summarize_bcb(f"Raw Ollama ({args.model_tag}, {len(raw_rows)}-task A/B)", raw_rows)

    report = {
        "benchmark": "BigCodeBench-Hard (v0.1.4)",
        "total_tasks": len(chamfer_rows),
        "ab_tasks": len(raw_rows),
        "chamfer_full": ch_full,
        "chamfer_ab_slice": ch_ab,
        "raw_ollama_ab_slice": raw_ab,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== BIGCODEBENCH-HARD SUMMARY ===")
    for k in ("chamfer_full", "chamfer_ab_slice", "raw_ollama_ab_slice"):
        print(k, json.dumps({x: v for x, v in report[k].items() if x != "samples"}, indent=2))


if __name__ == "__main__":
    main()
