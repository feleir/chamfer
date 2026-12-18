#!/usr/bin/env python3
"""
4-Model Local Apple Silicon MLX Tournament Race Benchmark (`chamfer swarm race`).

Pits all 4 local Ollama MLX models head-to-head inside isolated OS-sandboxed Git worktrees:
  - `ollama/qwen3.5:4b` (3.97 GB)
  - `ollama/qwen3.5:9b` (7.64 GB)
  - `ollama/mimo-v2.6:9b` (8.71 GB, Xiaomi)
  - `ollama/gemma4:e4b` (9.46 GB, Google)

Evaluates 4 diverse Rust & Python software engineering tasks with kernel-locked Read-Only unit tests,
recording per-model accuracy, tokens, retries, and how Chamfer's Tournament Race selector combines
`4B` token efficiency on routine tasks with `9B` / `Gemma-4` / `MiMo-2.6` accuracy on harder tasks.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


RACE_TASKS = [
    {
        "id": "py_lru_ttl_cache",
        "lang": "python",
        "files": {"src/cache.py": "class LruTtlCache:\n    pass\n"},
        "test_file": (
            "tests/test_cache.py",
            "from src.cache import LruTtlCache\n\n"
            "def test_lru_eviction_and_ttl():\n"
            "    now = [100.0]\n"
            "    c = LruTtlCache(capacity=2, ttl_seconds=10.0, clock=lambda: now[0])\n"
            "    c.put('a', 1)\n"
            "    c.put('b', 2)\n"
            "    assert c.get('a') == 1  # refreshes 'a', so 'b' becomes LRU\n"
            "    c.put('c', 3)          # evicts 'b'\n"
            "    assert c.get('b') is None\n"
            "    assert c.get('c') == 3\n"
            "    now[0] = 111.0         # expires 'a' and 'c' (ttl=10.0)\n"
            "    assert c.get('a') is None\n"
            "    assert len(c) == 0\n",
        ),
        "prompt": (
            "Implement `LruTtlCache(capacity: int, ttl_seconds: float, clock=time.monotonic)` in `src/cache.py` "
            "supporting `get(key) -> value | None`, `put(key, value) -> None`, and `__len__() -> int` "
            "(returning count of non-expired items). Evict least-recently-used valid item when over capacity; "
            "treat items with `clock() - inserted_at >= ttl_seconds` as expired."
        ),
        "verify_kind": "pytest",
    },
    {
        "id": "py_interval_merger",
        "lang": "python",
        "files": {"src/intervals.py": "def merge_and_invert(intervals: list[tuple[int, int]], bounds: tuple[int, int]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:\n    pass\n"},
        "test_file": (
            "tests/test_intervals.py",
            "from src.intervals import merge_and_invert\n\n"
            "def test_merge_and_gaps():\n"
            "    merged, gaps = merge_and_invert([(1, 3), (2, 6), (8, 10), (10, 12)], (0, 15))\n"
            "    assert merged == [(1, 6), (8, 12)]\n"
            "    assert gaps == [(0, 1), (6, 8), (12, 15)]\n\n"
            "def test_outside_bounds_clipped():\n"
            "    merged, gaps = merge_and_invert([(-5, 2), (18, 25)], (0, 10))\n"
            "    assert merged == [(0, 2)]\n"
            "    assert gaps == [(2, 10)]\n",
        ),
        "prompt": (
            "Implement `merge_and_invert(intervals, bounds)` in `src/intervals.py` for half-open intervals `[start, end)`. "
            "Clip intervals to `bounds = (lo, hi)`, drop empty intervals (`start >= end`), merge overlapping or touching "
            "intervals (`[(1,3),(3,5)] -> [(1,5)]`), and return `(merged, gaps)` within `[lo, hi)`."
        ),
        "verify_kind": "pytest",
    },
    {
        "id": "rs_token_bucket",
        "lang": "rust",
        "files": {
            "Cargo.toml": (
                "[package]\nname = \"rate_bucket\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"
            ),
            "src/lib.rs": (
                "pub struct TokenBucket {\n"
                "    capacity: f64,\n"
                "    refill_per_sec: f64,\n"
                "    tokens: f64,\n"
                "    last_ts: f64,\n"
                "}\n"
            ),
        },
        "test_file": (
            "tests/bucket_test.rs",
            "use rate_bucket::TokenBucket;\n\n"
            "#[test]\n"
            "fn refills_and_clamps_to_capacity() {\n"
            "    let mut b = TokenBucket::new(10.0, 2.0, 0.0);\n"
            "    assert!(b.try_acquire(6.0, 0.0));\n"
            "    assert!(!b.try_acquire(5.0, 0.0));\n"
            "    // After 2.0s at 2.0/sec -> 4 + 4 = 8 tokens\n"
            "    assert!(b.try_acquire(8.0, 2.0));\n"
            "    // After 100.0s -> clamped to capacity 10.0\n"
            "    assert!(!b.try_acquire(10.5, 102.0));\n"
            "    assert!(b.try_acquire(10.0, 102.0));\n"
            "}\n",
        ),
        "prompt": (
            "Implement `TokenBucket::new(capacity: f64, refill_per_sec: f64, now_secs: f64) -> Self` (starting full at `capacity`) "
            "and `pub fn try_acquire(&mut self, amount: f64, now_secs: f64) -> bool` in `src/lib.rs`. "
            "Advance elapsed time `(now_secs - last_ts).max(0.0)`, clamp tokens to `capacity`, and consume `amount` only if enough tokens exist."
        ),
        "verify_kind": "cargo",
    },
    {
        "id": "rs_semver_sort",
        "lang": "rust",
        "files": {
            "Cargo.toml": (
                "[package]\nname = \"semver_sort\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"
            ),
            "src/lib.rs": "pub fn sort_versions(list: &[&str]) -> Result<Vec<String>, String> {\n    unimplemented!()\n}\n",
        },
        "test_file": (
            "tests/semver_test.rs",
            "use semver_sort::sort_versions;\n\n"
            "#[test]\n"
            "fn sorts_prerelease_before_release_and_numeric_identifiers() {\n"
            "    let raw = [\"1.0.0\", \"1.0.0-alpha.10\", \"1.0.0-alpha.2\", \"0.9.9\", \"1.0.0-beta\"];\n"
            "    let out = sort_versions(&raw).unwrap();\n"
            "    assert_eq!(out, vec![\"0.9.9\", \"1.0.0-alpha.2\", \"1.0.0-alpha.10\", \"1.0.0-beta\", \"1.0.0\"]);\n"
            "    assert!(sort_versions(&[\"1.2\"]).is_err());\n"
            "}\n",
        ),
        "prompt": (
            "Implement `pub fn sort_versions(list: &[&str]) -> Result<Vec<String>, String>` in `src/lib.rs` according to SemVer 2.0 precedence: "
            "parse `MAJOR.MINOR.PATCH` (returning `Err` if malformed), order normal releases after pre-releases (`1.0.0-alpha < 1.0.0`), "
            "and compare dot-separated pre-release identifiers numerically when both are ASCII digits (`alpha.2 < alpha.10`) or lexically otherwise."
        ),
        "verify_kind": "cargo",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        default="ollama/qwen3.5:4b,ollama/qwen3.5:9b,ollama/mimo-v2.6:9b,ollama/gemma4:e4b",
    )
    parser.add_argument("--task-filter", default="")
    parser.add_argument("--out-json", default="eval/results/swarm_race_4models.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    chamfer_bin = str(root / "target" / "release" / "chamfer")
    pytest_bin = str(root / "eval" / ".venv" / "bin" / "pytest")
    model_list = [m.strip() for m in args.models.split(",") if m.strip()]

    per_model = {
        m: {"solved": 0, "wins": 0, "total_tokens": 0, "total_retries": 0}
        for m in model_list
    }
    task_results = []
    suite_t0 = time.time()

    active_tasks = [
        t for t in RACE_TASKS if not args.task_filter or t["id"] == args.task_filter
    ]

    for idx, task in enumerate(active_tasks):
        with tempfile.TemporaryDirectory() as td:
            canon_td = Path(os.path.realpath(td))
            for rel, content in task["files"].items():
                fp = canon_td / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            t_rel, t_content = task["test_file"]
            tfp = canon_td / t_rel
            tfp.parent.mkdir(parents=True, exist_ok=True)
            tfp.write_text(t_content, encoding="utf-8")

            for gcmd in [
                ["git", "init", "--quiet", "-b", "main"],
                ["git", "config", "user.name", "RaceBench"],
                ["git", "config", "user.email", "race@chamfer.local"],
                ["git", "add", "-A"],
                ["git", "commit", "--quiet", "-m", "init"],
            ]:
                subprocess.run(gcmd, cwd=str(canon_td), check=True)

            target_file = [k for k in task["files"] if k.endswith((".py", ".rs"))][0]
            if task["verify_kind"] == "pytest":
                vcmd = f"PYTHONPATH=. '{pytest_bin}' -q --tb=short -p no:cacheprovider"
            else:
                vcmd = "cargo test --quiet"

            print(
                f"[Swarm-Race {idx+1}/{len(RACE_TASKS)}] Racing {len(model_list)} models on `{task['id']}` ...",
                flush=True,
            )
            t0 = time.time()
            proc = subprocess.run(
                [
                    chamfer_bin,
                    "--repo",
                    str(canon_td),
                    "swarm",
                    "race",
                    "--models",
                    ",".join(model_list),
                    "--prompt",
                    task["prompt"],
                    "--files",
                    target_file,
                    "--verify-cmd",
                    vcmd,
                    "--apply",
                    "--output",
                    "json",
                ],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            elapsed_ms = int((time.time() - t0) * 1000)
            outcome = json.loads(proc.stdout)
            winner_idx = outcome["winner_index"]
            contenders = outcome["contenders"]
            winner = contenders[winner_idx]
            race_passed = outcome["winner_receipt"]["status"] == "passed"

            for ci, c in enumerate(contenders):
                mspec = c["model"]
                if mspec in per_model:
                    if c["passed"]:
                        per_model[mspec]["solved"] += 1
                    if ci == winner_idx and c["passed"]:
                        per_model[mspec]["wins"] += 1
                    per_model[mspec]["total_tokens"] += int(c["total_tokens"])
                    per_model[mspec]["total_retries"] += int(c["retries"])

            task_results.append(
                {
                    "task_id": task["id"],
                    "language": task["lang"],
                    "race_passed": race_passed,
                    "winner_model": winner["model"] if race_passed else None,
                    "winner_tokens": winner["total_tokens"] if race_passed else None,
                    "elapsed_ms": elapsed_ms,
                    "contenders": contenders,
                }
            )
            print(
                f"  -> `{task['id']}` passed={race_passed} winner={winner['model']} "
                f"(winner_tok={winner['total_tokens']}) | contenders="
                + ", ".join(f"{c['model'].split('/')[-1]}:{'PASS' if c['passed'] else 'FAIL'}({c['total_tokens']}t)" for c in contenders),
                flush=True,
            )

    n = max(len(active_tasks), 1)
    ensemble_solved = sum(1 for r in task_results if r["race_passed"])
    summary = {
        "benchmark": "Chamfer 4-Model Local MLX Tournament Race (`chamfer swarm race`)",
        "models": model_list,
        "total_tasks": n,
        "tournament_ensemble_solved": ensemble_solved,
        "tournament_ensemble_pct": round((ensemble_solved / n) * 100.0, 2),
        "per_model_leaderboard": {
            m: {
                **stats,
                "solve_pct": round((stats["solved"] / n) * 100.0, 2),
                "avg_tokens_per_task": round(stats["total_tokens"] / n, 1),
            }
            for m, stats in per_model.items()
        },
        "total_elapsed_secs": round(time.time() - suite_t0, 2),
        "tasks": task_results,
    }

    out_p = root / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 4-MODEL TOURNAMENT RACE SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
