#!/usr/bin/env python3
"""
Fast Zero-Overfitting Qwen4 / Local-Model Sweet-Spot Evaluation Cycle (~2-3 min).

Strictly disjoint from held-out slices (`BigCodeBench-Hard[0..24]`, `Aider Polyglot`, `SWE-bench`, `CRUST-Bench`).
Tests 5 executable kernel-sandboxed coding tasks through `chamfer exec`:
  1. `py_order_ledger`: Multi-bug Python SEARCH/REPLACE (`unittest`)
  2. `py_deep_quantile`: 440-line multi-file blind localization + AST slicing (`pytest` + `.sqlite3` cleanup)
  3. `rs_telemetry_ring`: Rust bounded ring-buffer SEARCH/REPLACE (`cargo test`)
  4. `bcb_oos_30`: Out-of-slice BigCodeBench-Hard[30] (`unittest`)
  5. `bcb_oos_31`: Out-of-slice BigCodeBench-Hard[31] (`unittest`)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from datasets import load_dataset


def _git_init(root: Path) -> None:
    for cmd in [
        ["git", "init", "--quiet", "-b", "main"],
        ["git", "config", "user.name", "FastEval"],
        ["git", "config", "user.email", "eval@chamfer.local"],
        ["git", "add", "-A"],
        ["git", "commit", "--quiet", "-m", "init"],
    ]:
        subprocess.run(cmd, cwd=str(root), check=True)


def _run_chamfer_exec(chamfer_bin: str, root: Path, model: str, prompt: str, verify_cmd: str, files: list[str] | None = None) -> dict:
    cmd = [
        chamfer_bin,
        "--repo",
        str(root),
        "exec",
        "--stdin",
        "--model",
        model,
        "--verify-cmd",
        verify_cmd,
        "--max-retries",
        "1",
        "--budget",
        "12000",
        "--apply",
        "--output",
        "json",
    ]
    if files:
        for f in files:
            cmd.extend(["--files", f])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            env=dict(os.environ, CHAMFER_DISABLE_AUTO_DREAM="1"),
            capture_output=True,
            text=True,
            timeout=240,
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "pass_at_1": False, "error": "timeout_240s", "sec": round(time.perf_counter() - t0, 2), "total_tokens": 0, "retries": -1}
    sec = round(time.perf_counter() - t0, 2)
    try:
        receipt = json.loads(proc.stdout)
    except Exception:
        return {"passed": False, "error": proc.stderr[-300:], "sec": sec, "total_tokens": 0, "retries": -1}
    tok = receipt.get("tokens", {})
    tot = int(tok.get("input_tokens", 0)) + int(tok.get("reasoning_tokens", 0)) + int(tok.get("code_output_tokens", 0))
    return {
        "passed": receipt.get("status") == "passed",
        "pass_at_1": receipt.get("status") == "passed" and int(receipt.get("retries_used", 0)) == 0,
        "retries": int(receipt.get("retries_used", 0)),
        "files_changed": receipt.get("files_changed", []),
        "total_tokens": tot,
        "sec": sec,
    }


def task_py_order_ledger(chamfer_bin: str, py_bin: str, model: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(os.path.realpath(td))
        (root / "src").mkdir()
        (root / "src" / "order_ledger.py").write_text(
            "from dataclasses import dataclass, field\n"
            "from typing import Dict, List\n\n"
            "@dataclass\n"
            "class LineItem:\n"
            "    sku: str\n"
            "    quantity: int\n"
            "    unit_cents: int\n"
            "    discount_bps: int = 0\n\n"
            "    def subtotal_cents(self) -> int:\n"
            "        gross = self.quantity * self.unit_cents\n"
            "        discount = (gross * self.discount_bps) // 10000\n"
            "        return gross - discount\n\n"
            "@dataclass\n"
            "class OrderRecord:\n"
            "    order_id: str\n"
            "    customer_tier: str\n"
            "    items: List[LineItem] = field(default_factory=list)\n"
            "    refunded_cents: int = 0\n\n"
            "    def net_total_cents(self) -> int:\n"
            "        raw = sum(item.subtotal_cents() for item in self.items)\n"
            "        if self.customer_tier == 'vip':\n"
            "            raw = raw - (raw * 500) // 10000\n"
            "        return raw - self.refunded_cents\n\n"
            "class OrderLedger:\n"
            "    def __init__(self) -> None:\n"
            "        self._orders: Dict[str, OrderRecord] = {}\n\n"
            "    def record(self, order: OrderRecord) -> None:\n"
            "        self._orders[order.order_id] = order\n\n"
            "    def apply_partial_refund(self, order_id: str, amount_cents: int) -> int:\n"
            "        rec = self._orders[order_id]\n"
            "        rec.refunded_cents += amount_cents\n"
            "        return rec.net_total_cents()\n",
            encoding="utf-8",
        )
        (root / "test_order_ledger.py").write_text(
            "import unittest\n"
            "from src.order_ledger import LineItem, OrderRecord, OrderLedger\n\n"
            "class TestOrderLedger(unittest.TestCase):\n"
            "    def test_clamp_and_negative(self):\n"
            "        self.assertEqual(LineItem('A', 2, 500, 15000).subtotal_cents(), 0)\n"
            "        self.assertEqual(LineItem('A', 2, 500, -100).subtotal_cents(), 1000)\n"
            "        with self.assertRaises(ValueError):\n"
            "            LineItem('A', -1, 500).subtotal_cents()\n"
            "        with self.assertRaises(ValueError):\n"
            "            LineItem('A', 1, -5).subtotal_cents()\n"
            "    def test_net_and_refund(self):\n"
            "        o = OrderRecord('1', 'vip', [LineItem('A', 1, 1000)], refunded_cents=2000)\n"
            "        self.assertEqual(o.net_total_cents(), 0)\n"
            "        led = OrderLedger()\n"
            "        led.record(OrderRecord('2', 'std', [LineItem('A', 1, 1000)]))\n"
            "        self.assertEqual(led.apply_partial_refund('2', 400), 600)\n"
            "        with self.assertRaises(ValueError):\n"
            "            led.apply_partial_refund('2', 0)\n"
            "        with self.assertRaises(ValueError):\n"
            "            led.apply_partial_refund('2', 700)\n\n"
            "if __name__ == '__main__':\n    unittest.main()\n",
            encoding="utf-8",
        )
        _git_init(root)
        prompt = (
            "Fix three bugs in `src/order_ledger.py`: (1) clamp `discount_bps` to `[0, 10000]` and raise `ValueError` "
            "for negative `quantity` or `unit_cents` in `subtotal_cents`, (2) clamp `net_total_cents` so it never drops below `0`, "
            "and (3) raise `ValueError` in `apply_partial_refund` if `amount_cents <= 0` or exceeds remaining refundable balance."
        )
        r = _run_chamfer_exec(chamfer_bin, root, model, prompt, f"PYTHONPATH=. '{py_bin}' test_order_ledger.py", ["src/order_ledger.py"])
        return {"task": "py_order_ledger", **r}


def task_rs_telemetry_ring(chamfer_bin: str, model: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(os.path.realpath(td))
        (root / "Cargo.toml").write_text(
            '[package]\nname = "telemetry_ring"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8"
        )
        (root / "src").mkdir()
        (root / "src" / "lib.rs").write_text(
            "#[derive(Debug, Clone, PartialEq, Eq)]\n"
            "pub struct MetricSample {\n"
            "    pub timestamp_ms: u64,\n"
            "    pub latency_us: u32,\n"
            "    pub ok: bool,\n"
            "}\n\n"
            "pub struct TelemetryRing {\n"
            "    buf: Vec<Option<MetricSample>>,\n"
            "    head: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl TelemetryRing {\n"
            "    pub fn with_capacity(cap: usize) -> Self {\n"
            "        let actual = cap.max(1);\n"
            "        Self { buf: vec![None; actual], head: 0, len: 0 }\n"
            "    }\n\n"
            "    pub fn push(&mut self, sample: MetricSample) {\n"
            "        let _ = sample;\n"
            "        todo!()\n"
            "    }\n\n"
            "    pub fn error_rate_bps(&self) -> u32 {\n"
            "        todo!()\n"
            "    }\n\n"
            "    pub fn p95_latency_us(&self) -> Option<u32> {\n"
            "        todo!()\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        (root / "tests").mkdir()
        (root / "tests" / "ring_tests.rs").write_text(
            "use telemetry_ring::{MetricSample, TelemetryRing};\n\n"
            "#[test]\n"
            "fn ring_overwrite_error_and_p95() {\n"
            "    let mut r = TelemetryRing::with_capacity(4);\n"
            "    assert_eq!(r.error_rate_bps(), 0);\n"
            "    assert_eq!(r.p95_latency_us(), None);\n"
            "    for (i, (lat, ok)) in [(100, false), (200, true), (300, true), (400, false), (500, true)].into_iter().enumerate() {\n"
            "        r.push(MetricSample { timestamp_ms: i as u64, latency_us: lat, ok });\n"
            "    }\n"
            "    // Oldest (100, false) was overwritten; remaining 4 have 1 failed -> 2500 bps\n"
            "    assert_eq!(r.error_rate_bps(), 2500);\n"
            "    // Sorted latencies [200, 300, 400, 500]; nearest-rank ceil(0.95*4) = 4th -> 500\n"
            "    assert_eq!(r.p95_latency_us(), Some(500));\n"
            "}\n",
            encoding="utf-8",
        )
        _git_init(root)
        prompt = (
            "Implement `push` (overwriting oldest entry when full), `error_rate_bps` (0 when empty, "
            "integer basis points `failed * 10000 / len`), and `p95_latency_us` (nearest-rank 95th percentile "
            "sorted ascending, `None` when empty) in `src/lib.rs`."
        )
        r = _run_chamfer_exec(chamfer_bin, root, model, prompt, "cargo test --offline", ["src/lib.rs"])
        return {"task": "rs_telemetry_ring", **r}


def task_py_deep_quantile(chamfer_bin: str, pytest_bin: str, model: str) -> dict:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_fast_dev_cycle as fdc

    with tempfile.TemporaryDirectory() as td:
        root = Path(os.path.realpath(td))
        for idx in range(11):
            p = root / "src" / "decoys" / f"service_{idx}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"def handle_request_{idx}(x):\n    return x + {idx}\n", encoding="utf-8")
        target = root / "src" / "analytics" / "aggregator.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(fdc.build_440_line_module(), encoding="utf-8")
        test_f = root / "tests" / "test_quantile.py"
        test_f.parent.mkdir(parents=True, exist_ok=True)
        test_f.write_text(
            "from src.analytics.aggregator import QuantileAggregator\n"
            "def test_weighted_median():\n"
            "    agg = QuantileAggregator()\n"
            "    assert agg.compute_weighted_quantile([10.0, 20.0, 100.0], [1.0, 1.0, 8.0], 0.5) == 100.0\n"
            "    assert agg.compute_weighted_quantile([30.0, 10.0, 20.0], [1.0, 4.0, 1.0], 0.5) == 10.0\n",
            encoding="utf-8",
        )
        _git_init(root)
        prompt = (
            "Fix `QuantileAggregator.compute_weighted_quantile` so it sorts `(value, weight)` pairs by ascending value, "
            "accumulates positive weights, and returns the first `float(value)` whose cumulative weight is `>= q * total_weight` "
            "(raising `ValueError` if total weight <= 0)."
        )
        r = _run_chamfer_exec(chamfer_bin, root, model, prompt, f"PYTHONPATH=. '{pytest_bin}' -q --tb=short -p no:cacheprovider")
        return {"task": "py_deep_quantile", **r}


def tasks_bcb_oos(chamfer_bin: str, py_bin: str, model: str) -> list[dict]:
    bcb = load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
    res = []
    for idx in (30, 31):
        row = bcb[idx]
        with tempfile.TemporaryDirectory() as td:
            root = Path(os.path.realpath(td))
            (root / "solution.py").write_text(row["code_prompt"].rstrip() + "\n    pass\n", encoding="utf-8")
            (root / "test_solution.py").write_text(
                "from solution import *\n\n" + row["test"] + "\n\nif __name__ == '__main__':\n    unittest.main(verbosity=1)\n",
                encoding="utf-8",
            )
            _git_init(root)
            prompt = "Implement `solution.py` satisfying all requirements below. Keep required imports and do NOT edit `test_solution.py`.\n\n" + row["instruct_prompt"]
            r = _run_chamfer_exec(chamfer_bin, root, model, prompt, f"MPLBACKEND=Agg '{py_bin}' test_solution.py", ["solution.py"])
            res.append({"task": f"bcb_oos_{idx}_{row['task_id']}", **r})
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    chamfer_bin = str(repo / "target" / "release" / "chamfer")
    py_bin = str(repo / "eval" / ".venv" / "bin" / "python")
    pytest_bin = str(repo / "eval" / ".venv" / "bin" / "pytest")

    results = []
    for fn in (
        lambda: [task_py_order_ledger(chamfer_bin, py_bin, args.model)],
        lambda: [task_rs_telemetry_ring(chamfer_bin, args.model)],
        lambda: [task_py_deep_quantile(chamfer_bin, pytest_bin, args.model)],
        lambda: tasks_bcb_oos(chamfer_bin, py_bin, args.model),
    ):
        for item in fn():
            print(f"[FastEval] {item['task']}: passed={item['passed']} p@1={item.get('pass_at_1')} retries={item['retries']} tok={item['total_tokens']} sec={item['sec']}", flush=True)
            results.append(item)

    n = len(results)
    p2 = sum(1 for r in results if r["passed"])
    p1 = sum(1 for r in results if r.get("pass_at_1"))
    tot_tok = sum(r["total_tokens"] for r in results)
    tot_sec = round(sum(r["sec"] for r in results), 2)
    summary = {
        "model": args.model,
        "tasks": n,
        "pass_at_1": f"{p1}/{n} ({round(100*p1/n,1)}%)",
        "pass_at_2": f"{p2}/{n} ({round(100*p2/n,1)}%)",
        "total_tokens": tot_tok,
        "total_sec": tot_sec,
        "results": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FAST EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
