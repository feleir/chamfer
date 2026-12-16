#!/usr/bin/env python3
"""
Self-contained HumanEval-style A/B Evaluation Suite exercising Chamfer's
`lm-evaluation-harness`-compatible `/v1/chat/completions` endpoint and verifying
generated code against deterministic Python unit tests.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request

PROBLEMS = [
    {
        "id": "HumanEval/fib_even_sum",
        "prompt": "Write a Python function `even_fib_sum(limit: int) -> int` returning the sum of even Fibonacci numbers <= limit (starting 1, 2, 3, 5, 8...).",
        "tests": "assert even_fib_sum(10) == 10\nassert even_fib_sum(34) == 44\nassert even_fib_sum(1) == 0\n",
    },
    {
        "id": "HumanEval/is_balanced_brackets",
        "prompt": "Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], and {} brackets in `s` are properly nested and balanced.",
        "tests": "assert is_balanced('([{}])') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced('') is True\n",
    },
    {
        "id": "HumanEval/merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges overlapping closed intervals sorted by start.",
        "tests": "assert merge_intervals([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]\nassert merge_intervals([]) == []\nassert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)]\n",
    },
]


def extract_python_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    return raw.strip()


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_unit_test(code: str, tests: str) -> bool:
    script = f"{code}\n\n{tests}\n"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return proc.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8787/v1")
    parser.add_argument("--model", default="ollama/qwen3.5:4b")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    passed = 0
    total_tokens = 0
    rows = []

    for prob in PROBLEMS:
        t0 = time.time()
        resp = post_json(
            f"{args.proxy_url}/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": prob["prompt"]}],
                "temperature": 0.0,
                "max_tokens": 384,
            },
        )
        elapsed_ms = int((time.time() - t0) * 1000)
        content = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        tok = usage.get("total_tokens", 0)
        total_tokens += tok
        code = extract_python_code(content)
        ok = run_unit_test(code, prob["tests"])
        if ok:
            passed += 1
        rows.append(
            {
                "id": prob["id"],
                "passed": ok,
                "total_tokens": tok,
                "elapsed_ms": elapsed_ms,
            }
        )

    with urllib.request.urlopen(
        f"{args.proxy_url}/chamfer/scorecard", timeout=10
    ) as sc_resp:
        scorecard = json.loads(sc_resp.read().decode("utf-8"))

    summary = {
        "model": args.model,
        "problems": len(PROBLEMS),
        "passed": passed,
        "pass_at_1": passed / len(PROBLEMS),
        "total_tokens": total_tokens,
        "tokens_per_passed_problem": total_tokens / max(passed, 1),
        "proxy_scorecard": scorecard,
        "details": rows,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(rendered)


if __name__ == "__main__":
    main()
