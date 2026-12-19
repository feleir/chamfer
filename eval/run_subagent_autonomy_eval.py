#!/usr/bin/env python3
"""
Blind Unprompted Autonomous Subagent Planning & Execution Benchmark for Chamfer.

Evaluates whether Chamfer's Main Agent autonomously:
1. Keeps single-file / single-class tasks in `direct` mode (0 unnecessary subagents spawned).
2. Decomposes multi-module goals into disjoint parallel `subagent-k` worktrees WITHOUT any prompt
   mentioning "subagent", "swarm", "parallel", semicolons, or `@file` pins.
3. Coordinates shared interfaces, merges branches via 3-Tier AST merge, verifies inside the OS kernel
   sandbox against read-only locked unit tests, and repairs any cross-module integration seam.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAMFER_BIN = REPO_ROOT / "target" / "release" / "chamfer"


SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "S1_single_bugfix",
        "expected_mode": "direct",
        "expected_min_subagents": 0,
        "expected_max_subagents": 0,
        "prompt": (
            "Fix the 1-indexed page slicing bug in paginate_items so page 1 starts at index 0 "
            "and page <= 0 or out-of-range pages return an empty list."
        ),
        "files": {
            "store/__init__.py": "",
            "store/pagination.py": (
                "def paginate_items(items: list, page: int, page_size: int) -> list:\n"
                "    if page_size <= 0:\n"
                "        return []\n"
                "    # BUG: treats 1-indexed `page` as 0-indexed!\n"
                "    start = page * page_size\n"
                "    return items[start : start + page_size]\n"
            ),
            "store/sorting.py": (
                "def sort_by_price(records: list[dict], descending: bool = False) -> list[dict]:\n"
                "    return sorted(records, key=lambda r: r.get('price', 0), reverse=descending)\n"
            ),
            "store/filtering.py": (
                "def filter_in_stock(records: list[dict]) -> list[dict]:\n"
                "    return [r for r in records if r.get('stock', 0) > 0]\n"
            ),
            "tests/test_pagination.py": (
                "from store.pagination import paginate_items\n\n"
                "def test_first_and_last_page():\n"
                "    data = [10, 20, 30, 40, 50]\n"
                "    assert paginate_items(data, 1, 2) == [10, 20]\n"
                "    assert paginate_items(data, 3, 2) == [50]\n\n"
                "def test_invalid_or_out_of_range_page():\n"
                "    assert paginate_items([1, 2, 3], 0, 2) == []\n"
                "    assert paginate_items([1, 2, 3], -1, 2) == []\n"
                "    assert paginate_items([1, 2, 3], 5, 2) == []\n"
            ),
        },
    },
    {
        "id": "S2_single_class_extension",
        "expected_mode": "direct",
        "expected_min_subagents": 0,
        "expected_max_subagents": 0,
        "prompt": (
            "Implement record_latency, average_latency, and reset_stats on MetricsCollector."
        ),
        "files": {
            "telemetry/__init__.py": "",
            "telemetry/metrics.py": (
                "class MetricsCollector:\n"
                "    def __init__(self) -> None:\n"
                "        self._samples: list[float] = []\n\n"
                "    def record_latency(self, ms: float) -> None:\n"
                "        raise NotImplementedError\n\n"
                "    def average_latency(self) -> float:\n"
                "        raise NotImplementedError\n\n"
                "    def reset_stats(self) -> None:\n"
                "        raise NotImplementedError\n"
            ),
            "telemetry/exporter.py": (
                "def format_prometheus_line(name: str, val: float) -> str:\n"
                "    return f'{name} {val:.3f}'\n"
            ),
            "telemetry/sampler.py": (
                "def should_sample(seq: int, rate: int) -> bool:\n"
                "    return rate > 0 and (seq % rate == 0)\n"
            ),
            "tests/test_metrics.py": (
                "from telemetry.metrics import MetricsCollector\n\n"
                "def test_metrics_lifecycle():\n"
                "    m = MetricsCollector()\n"
                "    assert m.average_latency() == 0.0\n"
                "    m.record_latency(10.0)\n"
                "    m.record_latency(30.0)\n"
                "    assert m.average_latency() == 20.0\n"
                "    m.reset_stats()\n"
                "    assert m.average_latency() == 0.0\n"
            ),
        },
    },
    {
        "id": "M1_two_module_ecommerce",
        "expected_mode": "subagents",
        "expected_min_subagents": 2,
        "expected_max_subagents": 2,
        "prompt": (
            "Implement VIP and bulk order discount calculation, and implement weight-based "
            "express shipping fee calculation with free standard shipping on orders of 100 or more."
        ),
        "files": {
            "checkout/__init__.py": "",
            "checkout/discounts.py": (
                "def compute_discount(subtotal: float, vip: bool, item_count: int) -> float:\n"
                "    \"\"\"Return dollar discount: 15% if vip is True else 0%, plus an extra 5% if item_count >= 10.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "checkout/shipping.py": (
                "def compute_shipping(weight_kg: float, express: bool, subtotal: float) -> float:\n"
                "    \"\"\"Standard shipping is 5.0 + 1.5 * weight_kg (or 0.0 when subtotal >= 100 and not express).\n"
                "    Express shipping always costs 12.0 + 2.5 * weight_kg.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "tests/test_checkout.py": (
                "import pytest\n"
                "from checkout.discounts import compute_discount\n"
                "from checkout.shipping import compute_shipping\n\n"
                "def test_discounts():\n"
                "    assert compute_discount(200.0, vip=False, item_count=3) == pytest.approx(0.0)\n"
                "    assert compute_discount(200.0, vip=True, item_count=3) == pytest.approx(30.0)\n"
                "    assert compute_discount(200.0, vip=True, item_count=12) == pytest.approx(40.0)\n"
                "    assert compute_discount(100.0, vip=False, item_count=10) == pytest.approx(5.0)\n\n"
                "def test_shipping():\n"
                "    assert compute_shipping(4.0, express=False, subtotal=50.0) == pytest.approx(11.0)\n"
                "    assert compute_shipping(4.0, express=False, subtotal=120.0) == pytest.approx(0.0)\n"
                "    assert compute_shipping(4.0, express=True, subtotal=150.0) == pytest.approx(22.0)\n"
            ),
        },
    },
    {
        "id": "M2_three_module_data_pipeline",
        "expected_mode": "subagents",
        "expected_min_subagents": 2,
        "expected_max_subagents": 3,
        "prompt": (
            "Implement email and age validation helpers, whitespace and HTML tag sanitization "
            "utilities, and structured error response dictionary formatting."
        ),
        "files": {
            "ingest/__init__.py": "",
            "ingest/validators.py": (
                "def is_valid_email(value: str) -> bool:\n"
                "    \"\"\"True iff value contains exactly one '@' with non-empty local part and a '.' in the domain part.\"\"\"\n"
                "    raise NotImplementedError\n\n"
                "def is_valid_age(age: int) -> bool:\n"
                "    \"\"\"True iff 0 <= age <= 130.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "ingest/sanitizers.py": (
                "def normalize_whitespace(text: str) -> str:\n"
                "    \"\"\"Collapse consecutive whitespace into single spaces and strip ends.\"\"\"\n"
                "    raise NotImplementedError\n\n"
                "def strip_html_tags(text: str) -> str:\n"
                "    \"\"\"Remove `<...>` HTML tags from text.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "ingest/formatter.py": (
                "def format_error_response(code: str, invalid_fields: list[str]) -> dict:\n"
                "    \"\"\"Return {'ok': False, 'error_code': code, 'fields': sorted(invalid_fields), 'count': len(invalid_fields)}.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "tests/test_ingest.py": (
                "from ingest.validators import is_valid_email, is_valid_age\n"
                "from ingest.sanitizers import normalize_whitespace, strip_html_tags\n"
                "from ingest.formatter import format_error_response\n\n"
                "def test_validators():\n"
                "    assert is_valid_email('alice@example.com') is True\n"
                "    assert is_valid_email('bad@domain') is False\n"
                "    assert is_valid_email('@example.com') is False\n"
                "    assert is_valid_age(25) is True\n"
                "    assert is_valid_age(-1) is False\n"
                "    assert is_valid_age(150) is False\n\n"
                "def test_sanitizers():\n"
                "    assert normalize_whitespace('  hello   world \\n ') == 'hello world'\n"
                "    assert strip_html_tags('<b>Hello</b> <i>World</i>!') == 'Hello World!'\n\n"
                "def test_formatter():\n"
                "    res = format_error_response('INVALID_INPUT', ['email', 'age'])\n"
                "    assert res == {'ok': False, 'error_code': 'INVALID_INPUT', 'fields': ['age', 'email'], 'count': 2}\n"
            ),
        },
    },
    {
        "id": "M3_cross_module_caller_callee",
        "expected_mode": "subagents",
        "expected_min_subagents": 2,
        "expected_max_subagents": 2,
        "prompt": (
            "Implement the token bucket refill and consume logic, and update the request "
            "middleware handler to return status 200 when allowed or status 429 with retry_after when throttled."
        ),
        "files": {
            "ratelimit/__init__.py": "",
            "ratelimit/token_bucket.py": (
                "class TokenBucket:\n"
                "    def __init__(self, capacity: int, refill_per_sec: float, now: float = 0.0) -> None:\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_per_sec = float(refill_per_sec)\n"
                "        self.tokens = float(capacity)\n"
                "        self.last_ts = float(now)\n\n"
                "    def consume(self, cost: int, now: float) -> tuple[bool, float]:\n"
                "        \"\"\"Refill tokens by `(now - last_ts) * refill_per_sec` capped at `capacity` (update `last_ts = now`).\n"
                "        If `tokens >= cost`, subtract `cost` and return `(True, 0.0)`.\n"
                "        Otherwise do not subtract tokens and return `(False, (cost - tokens) / refill_per_sec)`.\"\"\"\n"
                "        raise NotImplementedError\n"
            ),
            "ratelimit/middleware.py": (
                "from ratelimit.token_bucket import TokenBucket\n\n"
                "def handle_request(bucket: TokenBucket, cost: int, now: float) -> dict:\n"
                "    \"\"\"Call `bucket.consume(cost, now)`. Return `{'status': 200, 'allowed': True}` if allowed,\n"
                "    else `{'status': 429, 'allowed': False, 'retry_after': round(wait_sec, 2)}`.\"\"\"\n"
                "    raise NotImplementedError\n"
            ),
            "tests/test_ratelimit.py": (
                "from ratelimit.token_bucket import TokenBucket\n"
                "from ratelimit.middleware import handle_request\n\n"
                "def test_allow_throttle_and_refill():\n"
                "    b = TokenBucket(capacity=10, refill_per_sec=2.0, now=0.0)\n"
                "    assert handle_request(b, cost=6, now=0.0) == {'status': 200, 'allowed': True}\n"
                "    # Only 4 tokens left at t=0.0; cost=8 needs 4 more tokens => 4 / 2.0 = 2.0s\n"
                "    assert handle_request(b, cost=8, now=0.0) == {'status': 429, 'allowed': False, 'retry_after': 2.0}\n"
                "    # At t=2.5, +5 tokens refilled -> 9 tokens available -> cost=8 succeeds!\n"
                "    assert handle_request(b, cost=8, now=2.5) == {'status': 200, 'allowed': True}\n"
            ),
        },
    },
]


def init_scenario_repo(base_dir: Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=base_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Eval"], cwd=base_dir, check=True)
    subprocess.run(["git", "config", "user.email", "eval@local"], cwd=base_dir, check=True)
    for rel, content in files.items():
        p = base_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=base_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=base_dir, check=True, capture_output=True)


def run_eval(model: str, cascade: str | None, out_path: Path) -> int:
    results = []
    mode_correct = 0
    tests_passed_all = 0

    for sc in SCENARIOS:
        with tempfile.TemporaryDirectory(prefix=f"chamfer_sub_{sc['id']}_") as tmp:
            repo_dir = Path(tmp)
            init_scenario_repo(repo_dir, sc["files"])

            cmd = [
                str(CHAMFER_BIN),
                "exec",
                "--repo",
                str(repo_dir),
                "--auto-subagents",
                "--prompt",
                sc["prompt"],
                "--verify-cmd",
                f"{REPO_ROOT / 'eval' / '.venv' / 'bin' / 'python'} -m pytest --tb=short -q -p no:cacheprovider",
                "--max-retries",
                "1",
                "--apply",
                "--output",
                "json",
            ]
            if cascade:
                cmd.extend(["--cascade", cascade])
            else:
                cmd.extend(["--model", model])

            t0 = time.monotonic()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            elapsed_s = round(time.monotonic() - t0, 2)

            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                print(f"[ERROR] {sc['id']} JSON decode failed: {exc}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                return 1

            actual_mode = payload["execution_mode"]
            subagents = payload.get("subagents", [])
            receipt = payload["receipt"]
            passed = receipt["status"] == "passed" and proc.returncode == 0
            expected_mode_ok = (
                actual_mode == sc["expected_mode"]
                and sc["expected_min_subagents"] <= len(subagents) <= sc["expected_max_subagents"]
            )
            # Check disjoint file ownership across same-wave subagents
            owned_sets = [set(s["owned_files"]) for s in subagents]
            disjoint_ok = True
            for i in range(len(owned_sets)):
                for j in range(i + 1, len(owned_sets)):
                    if subagents[i]["wave"] == subagents[j]["wave"] and (owned_sets[i] & owned_sets[j]):
                        disjoint_ok = False

            if expected_mode_ok:
                mode_correct += 1
            if passed:
                tests_passed_all += 1

            total_tok = receipt["tokens"]["input_tokens"] + receipt["tokens"]["reasoning_tokens"] + receipt["tokens"]["code_output_tokens"]
            rec = {
                "scenario_id": sc["id"],
                "expected_mode": sc["expected_mode"],
                "actual_mode": actual_mode,
                "mode_decision_ok": expected_mode_ok,
                "subagents_count": len(subagents),
                "disjoint_ownership_ok": disjoint_ok,
                "shared_contract": payload.get("shared_contract"),
                "combine_tier": payload.get("combine_tier"),
                "integration_repaired": payload.get("integration_repaired"),
                "passed": passed,
                "files_changed": receipt["files_changed"],
                "tests_passed": receipt["verification"]["tests_passed"],
                "tests_failed": receipt["verification"]["tests_failed"],
                "total_tokens": total_tok,
                "elapsed_sec": elapsed_s,
                "subagents": subagents,
            }
            results.append(rec)
            print(
                f"[{sc['id']}] mode={actual_mode} (expected={sc['expected_mode']}, ok={expected_mode_ok}) | "
                f"subagents={len(subagents)} (disjoint={disjoint_ok}) | passed={passed} | "
                f"tok={total_tok} | {elapsed_s}s",
                flush=True,
            )

    summary = {
        "benchmark": "chamfer_autonomous_subagent_eval_v1",
        "model": cascade or model,
        "scenarios_total": len(SCENARIOS),
        "autonomous_mode_accuracy_pct": round(100.0 * mode_correct / len(SCENARIOS), 2),
        "end_to_end_pass_rate_pct": round(100.0 * tests_passed_all / len(SCENARIOS), 2),
        "avg_tokens": round(sum(r["total_tokens"] for r in results) / len(results), 1),
        "avg_elapsed_sec": round(sum(r["elapsed_sec"] for r in results) / len(results), 2),
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nSUMMARY: Mode Accuracy = {mode_correct}/{len(SCENARIOS)} ({summary['autonomous_mode_accuracy_pct']}%) | "
        f"End-to-End UT Pass = {tests_passed_all}/{len(SCENARIOS)} ({summary['end_to_end_pass_rate_pct']}%) | "
        f"Avg Tokens = {summary['avg_tokens']} | Avg Time = {summary['avg_elapsed_sec']}s"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ollama/qwen3.5:4b")
    ap.add_argument("--cascade", default="ollama/qwen3.5:4b,ollama/qwen3.5:9b")
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "eval" / "results" / "subagent_autonomy_v03.json"),
    )
    args = ap.parse_args()
    cascade = args.cascade if args.cascade.strip() else None
    return run_eval(args.model, cascade, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
