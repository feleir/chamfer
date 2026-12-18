#!/usr/bin/env python3
"""
Fast Zero-Overfitting Dev Validation Cycle (`v0.3` General Systems Check).

Strictly disjoint from all Full-Evaluation slices (`BigCodeBench-Hard[0..24]`, `SWE-bench` 12 issues,
`Aider Polyglot` top-12, `CRUST-Bench`):
  1. `dev_deep_slice_and_artifact`: 12-file repo with a 440-line module (8 top-of-file `get_*`/`set_*` methods
     + deep method `compute_weighted_quantile` at line 415) and a test suite that spawns `runtime_test.sqlite3`.
     Validates blind localization, specificity-ranked AST slicing, elision-safe patching, non-empty diff gate,
     runtime `.sqlite3` cleanup, and `--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`.
  2. `dev_bcb_30` & `dev_bcb_31`: Out-of-slice `BigCodeBench-Hard` tasks (indices 30 & 31, outside `[0..24]`)
     tested with `--cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b`.
  3. `dev_auto_dream_trigger`: Verifies automatic background `chamfer-dreamd --once` spawning upon reaching
     5 unconsolidated episodes.
"""
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from datasets import load_dataset


def build_440_line_module() -> str:
    lines = ['"""Analytics aggregation engine."""', "import math", ""]
    for k in range(1, 10):
        lines.append(f"def get_metric_slot_{k}(data):")
        for j in range(38):
            lines.append(f"    val_{j} = {k} + {j}")
        lines.append("    return val_0\n")
    # Deep target function around line 380-430
    lines.extend([
        "class QuantileAggregator:",
        "    def helper_noop(self):",
        "        return 0",
        "",
        "    def compute_weighted_quantile(self, values: list[float], weights: list[float], q: float) -> float:",
        "        if not values or len(values) != len(weights) or not (0.0 <= q <= 1.0):",
        "            raise ValueError('invalid quantile inputs')",
        "        # BUG: currently ignores weights and returns min(values)!",
        "        return float(min(values))",
        "",
    ])
    return "\n".join(lines)


def test_1_deep_slice_cascade_and_artifact_cleanup(chamfer_bin: str, pytest_bin: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(os.path.realpath(td))
        # Create 11 decoy modules + 1 deep 440-line target module
        for idx in range(11):
            p = root / "src" / "decoys" / f"service_{idx}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"def handle_request_{idx}(x):\n    return x + {idx}\n", encoding="utf-8")

        target = root / "src" / "analytics" / "aggregator.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(build_440_line_module(), encoding="utf-8")

        test_f = root / "tests" / "test_quantile.py"
        test_f.parent.mkdir(parents=True, exist_ok=True)
        test_f.write_text(
            "import sqlite3\n"
            "from src.analytics.aggregator import QuantileAggregator\n\n"
            "def test_weighted_median_and_sqlite_side_effect():\n"
            "    # Side-effect: test runner creates an untracked .sqlite3 file in worktree!\n"
            "    conn = sqlite3.connect('ephemeral_test_run.sqlite3')\n"
            "    conn.execute('CREATE TABLE IF NOT EXISTS t (x INT)')\n"
            "    conn.close()\n"
            "    agg = QuantileAggregator()\n"
            "    # values=[10, 20, 100], weights=[1, 1, 8], q=0.5 -> cumulative weight >= 5.0 hits 100.0\n"
            "    assert agg.compute_weighted_quantile([10.0, 20.0, 100.0], [1.0, 1.0, 8.0], 0.5) == 100.0\n"
            "    assert agg.compute_weighted_quantile([30.0, 10.0, 20.0], [1.0, 4.0, 1.0], 0.5) == 10.0\n",
            encoding="utf-8",
        )

        for cmd in [
            ["git", "init", "--quiet", "-b", "main"],
            ["git", "config", "user.name", "FastDev"],
            ["git", "config", "user.email", "dev@chamfer.local"],
            ["git", "add", "-A"],
            ["git", "commit", "--quiet", "-m", "init"],
        ]:
            subprocess.run(cmd, cwd=str(root), check=True)

        vcmd = f"PYTHONPATH=. '{pytest_bin}' -q --tb=short -p no:cacheprovider"
        prompt = (
            "Fix the bug in `QuantileAggregator.compute_weighted_quantile` so it sorts `(value, weight)` pairs "
            "by ascending value, accumulates positive weights, and returns the first `float(value)` whose cumulative "
            "weight is `>= q * total_weight` (rejecting non-positive total weight with `ValueError`)."
        )
        t0 = time.time()
        proc = subprocess.run(
            [
                chamfer_bin,
                "--repo",
                str(root),
                "exec",
                "--stdin",
                "--cascade",
                "ollama/qwen3.5:4b,ollama/qwen3.5:9b",
                "--verify-cmd",
                vcmd,
                "--max-retries",
                "1",
                "--budget",
                "12000",
                "--apply",
                "--output",
                "json",
            ],
            input=prompt,
            env=dict(os.environ, CHAMFER_DISABLE_AUTO_DREAM="1"),
            capture_output=True,
            text=True,
            timeout=240,
        )
        elapsed_ms = int((time.time() - t0) * 1000)
        receipt = json.loads(proc.stdout)
        files_changed = receipt.get("files_changed", [])
        tok = receipt.get("tokens", {})
        tot_tok = int(tok.get("input_tokens", 0)) + int(tok.get("reasoning_tokens", 0)) + int(tok.get("code_output_tokens", 0))
        sqlite_clean = all(not f.endswith(".sqlite3") for f in files_changed)
        return {
            "test": "dev_deep_slice_cascade_and_artifact_cleanup",
            "passed": receipt.get("status") == "passed" and sqlite_clean and files_changed == ["src/analytics/aggregator.py"],
            "winning_model_tier": f"{receipt.get('provider')}/{receipt.get('model')}",
            "retries_used": receipt.get("retries_used"),
            "files_changed": files_changed,
            "sqlite_polluted": not sqlite_clean,
            "total_tokens": tot_tok,
            "elapsed_ms": elapsed_ms,
        }


def test_2_out_of_slice_bcb_cascade(chamfer_bin: str, py_bin: str) -> list[dict]:
    bcb = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    out = []
    for idx in (30, 31):
        row = bcb[idx]
        with tempfile.TemporaryDirectory() as td:
            canon_td = Path(os.path.realpath(td))
            (canon_td / "solution.py").write_text(row["code_prompt"].rstrip() + "\n    pass\n", encoding="utf-8")
            (canon_td / "test_solution.py").write_text(
                "from solution import *\n\n"
                + row["test"]
                + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=1)\n",
                encoding="utf-8",
            )
            for cmd in [
                ["git", "init", "--quiet", "-b", "main"],
                ["git", "config", "user.name", "FastDev"],
                ["git", "config", "user.email", "dev@chamfer.local"],
                ["git", "add", "-A"],
                ["git", "commit", "--quiet", "-m", "init"],
            ]:
                subprocess.run(cmd, cwd=str(canon_td), check=True)

            t0 = time.time()
            proc = subprocess.run(
                [
                    chamfer_bin,
                    "--repo",
                    str(canon_td),
                    "exec",
                    "--stdin",
                    "--files",
                    "solution.py",
                    "--cascade",
                    "ollama/qwen3.5:4b,ollama/qwen3.5:9b",
                    "--verify-cmd",
                    f"MPLBACKEND=Agg '{py_bin}' test_solution.py",
                    "--max-retries",
                    "1",
                    "--apply",
                    "--output",
                    "json",
                ],
                input=(
                    "Implement `solution.py` satisfying all requirements below. Keep required imports and do NOT edit `test_solution.py`.\n\n"
                    + row["instruct_prompt"]
                ),
                env=dict(os.environ, CHAMFER_DISABLE_AUTO_DREAM="1"),
                capture_output=True,
                text=True,
                timeout=240,
            )
            elapsed_ms = int((time.time() - t0) * 1000)
            receipt = json.loads(proc.stdout)
            tok = receipt.get("tokens", {})
            tot_tok = int(tok.get("input_tokens", 0)) + int(tok.get("reasoning_tokens", 0)) + int(tok.get("code_output_tokens", 0))
            out.append({
                "task_id": row["task_id"],
                "passed": receipt.get("status") == "passed",
                "winning_model_tier": f"{receipt.get('provider')}/{receipt.get('model')}",
                "retries_used": receipt.get("retries_used"),
                "non_empty_diff": len(receipt.get("files_changed", [])) > 0,
                "total_tokens": tot_tok,
                "elapsed_ms": elapsed_ms,
            })
    return out


def test_3_auto_dream_trigger(chamfer_bin: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(os.path.realpath(td))
        (root / "src").mkdir(parents=True, exist_ok=True)
        (root / "src" / "util.py").write_text("def double(x: int) -> int:\n    return 0\n", encoding="utf-8")
        for cmd in [
            ["git", "init", "--quiet", "-b", "main"],
            ["git", "config", "user.name", "FastDev"],
            ["git", "config", "user.email", "dev@chamfer.local"],
            ["git", "add", "-A"],
            ["git", "commit", "--quiet", "-m", "init"],
        ]:
            subprocess.run(cmd, cwd=str(root), check=True)

        # Run 1 quick 4B task first to initialize `.chamfer/ledger/chamfer.sqlite`, then insert 4 historical unconsolidated episodes
        env_clean = {k: v for k, v in os.environ.items() if k != "CHAMFER_DISABLE_AUTO_DREAM"}
        subprocess.run(
            [
                chamfer_bin,
                "--repo",
                str(root),
                "exec",
                "--prompt",
                "Make double(x) return x * 2",
                "--files",
                "src/util.py",
                "--model",
                "ollama/qwen3.5:4b",
                "--no-verify",
                "--apply",
                "--output",
                "json",
            ],
            env=dict(env_clean, CHAMFER_DISABLE_AUTO_DREAM="1"),
            capture_output=True,
            text=True,
            check=True,
        )
        db_file = root / ".chamfer" / "ledger" / "chamfer.sqlite"
        conn = sqlite3.connect(str(db_file))
        for i in range(4):
            conn.execute(
                "INSERT INTO episodes (id, session_id, task_summary, base_commit, model, edit_format, prompt_files_json, modified_files_json, retry_count, syntax_errors, ut_passed, total_tokens, agent_diff, user_correction_diff, consolidated, created_at) "
                "VALUES (?, 's', 'Add helper', 'HEAD', 'ollama/qwen3.5:4b', 'search_replace', '[\"src/util.py\"]', '[\"src/util.py\"]', 1, 0, 1, 500, '+ return x * 2', '- assert x\n+ if x < 0: raise ValueError(\"neg\")', 0, '2026-12-18T00:00:00Z')",
                (f"seed-ep-{i}",),
            )
        conn.commit()
        conn.close()

        # Now run the 5th task WITHOUT `CHAMFER_DISABLE_AUTO_DREAM` -> must auto-spawn `chamfer-dreamd --once`!
        subprocess.run(["git", "add", "-A"], cwd=str(root), check=True)
        subprocess.run(["git", "commit", "--quiet", "-m", "step1"], cwd=str(root), check=True)
        subprocess.run(
            [
                chamfer_bin,
                "--repo",
                str(root),
                "exec",
                "--prompt",
                "Add triple(x: int) -> int returning x * 3 in src/util.py",
                "--files",
                "src/util.py",
                "--model",
                "ollama/qwen3.5:4b",
                "--no-verify",
                "--apply",
                "--output",
                "json",
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=True,
        )

        # Wait up to 25s for detached background `chamfer-dreamd --once` to mark episodes consolidated!
        consolidated_ok = False
        rules_count = 0
        for _ in range(25):
            time.sleep(1.0)
            conn = sqlite3.connect(str(db_file))
            rem = conn.execute("SELECT COUNT(*) FROM episodes WHERE consolidated = 0").fetchone()[0]
            rc = conn.execute("SELECT COUNT(*) FROM dream_rules WHERE active = 1").fetchone()[0]
            conn.close()
            if rem == 0:
                consolidated_ok = True
                rules_count = rc
                break
        return {
            "test": "dev_auto_dream_background_trigger",
            "background_consolidated": consolidated_ok,
            "active_rules_distilled": rules_count,
        }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    chamfer_bin = str(repo_root / "target" / "release" / "chamfer")
    py_bin = str(repo_root / "eval" / ".venv" / "bin" / "python")
    pytest_bin = str(repo_root / "eval" / ".venv" / "bin" / "pytest")

    print("[Fast-Dev 1/3] Validating blind localization, deep 440-line AST slicing, `.sqlite3` cleanup & 4B->9B cascade ...", flush=True)
    r1 = test_1_deep_slice_cascade_and_artifact_cleanup(chamfer_bin, pytest_bin)
    print("  ->", json.dumps(r1), flush=True)

    print("[Fast-Dev 2/3] Validating out-of-slice BigCodeBench-Hard [30, 31] with 4B->9B cascade ...", flush=True)
    r2 = test_2_out_of_slice_bcb_cascade(chamfer_bin, py_bin)
    for item in r2:
        print("  ->", json.dumps(item), flush=True)

    print("[Fast-Dev 3/3] Validating auto-triggered background `chamfer-dreamd --once` at 5 episodes ...", flush=True)
    r3 = test_3_auto_dream_trigger(chamfer_bin)
    print("  ->", json.dumps(r3), flush=True)

    summary = {"deep_slice_cascade": r1, "out_of_slice_bcb_cascade": r2, "auto_dream": r3}
    out_p = repo_root / "eval" / "results" / "fast_dev_cycle_v03.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FAST DEV CYCLE COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
