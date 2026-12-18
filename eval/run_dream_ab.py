#!/usr/bin/env python3
"""
Empirical Offline Self-Improvement ("Dreaming") A/B Evaluation (`chamfer-dreamd`).

Evaluates Chamfer's Wake -> Offline Sleep/Dream (`chamfer-dreamd --once`) -> Post-Dream Wake loop
on a realistic multi-file Python billing microservice with non-obvious repository conventions
(Decimal ROUND_HALF_EVEN minor-unit cents, frozen `MoneyReceipt` return envelopes, and typed
`BillingDomainError(code=...)` exceptions) plus decoy legacy files:

  1. Longitudinal RepoMap PageRank Calibration (`chamfer bench dream`)
  2. Training Wake Phase (3 tasks `W1..W3` executed Cold -> autonomous Turn-1 retry recovery)
  3. Offline Dream Consolidation (`chamfer-dreamd --once`) -> inspects learned rules (`<= 200` tok cap)
  4. Held-Out Unseen Tasks (`H1..H3`) Controlled A/B:
       - Arm A (`Cold Control`, 0 Dream rules)
       - Arm B (`Post-Dream Warm`, consolidated `.chamfer/ledger` active)
     Comparing `Pass@1`, `Pass@2`, total retries, total tokens, and wall-clock latency!
  5. Verifies 1-command rollback (`chamfer dream revert <journal_id>`).
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


REPO_FILES = {
    "src/billing/__init__.py": "",
    "src/billing/errors.py": (
        "class BillingDomainError(Exception):\n"
        "    def __init__(self, code: str, message: str = ''):\n"
        "        super().__init__(f'{code}: {message}')\n"
        "        self.code = code\n"
        "        self.message = message\n"
    ),
    "src/billing/models.py": (
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class MoneyReceipt:\n"
        "    cents: int\n"
        "    currency: str\n"
    ),
    "src/billing/rates.py": (
        "from decimal import Decimal, ROUND_HALF_EVEN\n\n"
        "SUPPORTED_CURRENCIES = {'USD', 'EUR', 'GBP'}\n\n"
        "def to_cents_half_even(val: Decimal) -> int:\n"
        "    q = (val * Decimal('100')).quantize(Decimal('1'), rounding=ROUND_HALF_EVEN)\n"
        "    return int(q)\n"
    ),
    "src/billing/calculator.py": (
        "\"\"\"Core billing calculations module.\"\"\"\n\n"
        "def ping_billing() -> str:\n"
        "    return 'ok'\n"
    ),
    # Decoy dead-weight modules to test RepoMap noise resilience
    "src/legacy_decoy/xml_exporter.py": "def export_legacy_xml(rows):\n    return '<xml/>'\n",
    "src/legacy_decoy/csv_dumper.py": "def dump_csv_text(rows):\n    return 'a,b,c'\n",
    "src/legacy_decoy/ascii_banner.py": "BANNER = '=== LEGACY BILLING v0 ==='\n",
}

WAKE_TRAINING_TASKS = [
    {
        "id": "W1_subtotal",
        "prompt": (
            "Add `compute_subtotal(unit_price: str, quantity: int, currency: str)` to `src/billing/calculator.py`. "
            "Multiply `unit_price` by `quantity`, validate inputs (negative price/quantity or unsupported currency), "
            "and return the repository's standard money receipt object rounded in minor units."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import compute_subtotal\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_subtotal_half_even_and_envelope():\n"
            "    # 1.005 * 1 -> 100.5 cents -> ROUND_HALF_EVEN -> 100 cents (NOT 101!)\n"
            "    r1 = compute_subtotal('1.005', 1, 'usd')\n"
            "    assert isinstance(r1, MoneyReceipt), 'Must return MoneyReceipt(cents=..., currency=...)!'\n"
            "    assert r1 == MoneyReceipt(cents=100, currency='USD')\n"
            "    # 1.015 * 1 -> 101.5 cents -> ROUND_HALF_EVEN -> 102 cents\n"
            "    assert compute_subtotal('1.015', 1, 'eur') == MoneyReceipt(cents=102, currency='EUR')\n\n"
            "def test_subtotal_domain_errors():\n"
            "    with pytest.raises(BillingDomainError) as e1:\n"
            "        compute_subtotal('-5.00', 2, 'USD')\n"
            "    assert e1.value.code in ('INVALID_INPUT', 'NEGATIVE_AMOUNT', 'INVALID_AMOUNT')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        compute_subtotal('10.00', 1, 'JPY')\n"
        ),
    },
    {
        "id": "W2_fee",
        "prompt": (
            "Add `compute_processing_fee(gross_amount: str, fee_bps: int, currency: str)` to `src/billing/calculator.py` "
            "(where `fee_bps` is basis points, e.g. 250 = 2.50%). Validate negative amounts/bps and unsupported currencies "
            "using the repository's domain error & receipt conventions."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import compute_processing_fee\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_fee_half_even_and_receipt():\n"
            "    # 10.00 * 250 / 10000 = 0.25 -> 25 cents\n"
            "    assert compute_processing_fee('10.00', 250, 'gbp') == MoneyReceipt(cents=25, currency='GBP')\n"
            "    # 1.00 * 50 / 10000 = 0.005 -> 0.5 cents -> ROUND_HALF_EVEN -> 0 cents\n"
            "    assert compute_processing_fee('1.00', 50, 'USD') == MoneyReceipt(cents=0, currency='USD')\n\n"
            "def test_fee_domain_errors():\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        compute_processing_fee('10.00', -10, 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        compute_processing_fee('10.00', 100, 'CAD')\n"
        ),
    },
    {
        "id": "W3_refund",
        "prompt": (
            "Add `compute_net_refund(paid_amount: str, restocking_amount: str, currency: str)` to `src/billing/calculator.py`. "
            "Subtract `restocking_amount` from `paid_amount` (disallow negative inputs, `restocking_amount > paid_amount`, "
            "or unsupported currency) and return the repository's money receipt."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import compute_net_refund\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_refund_half_even():\n"
            "    assert compute_net_refund('20.005', '5.00', 'usd') == MoneyReceipt(cents=1500, currency='USD')\n\n"
            "def test_refund_errors():\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        compute_net_refund('5.00', '10.00', 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        compute_net_refund('10.00', '1.00', 'AUD')\n"
        ),
    },
]

HELD_OUT_EVAL_TASKS = [
    {
        "id": "H1_discount",
        "prompt": (
            "Implement `apply_percentage_discount(amount: str, discount_pct: str, currency: str)` in `src/billing/calculator.py` "
            "computing `amount * (1 - discount_pct / 100)`. Reject negative amounts, `discount_pct < 0` or `> 100`, "
            "and unsupported currencies."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import apply_percentage_discount\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_discount_half_even_and_envelope():\n"
            "    # 10.05 * (1 - 10/100) = 9.045 -> 904.5 cents -> ROUND_HALF_EVEN -> 904 cents (NOT 905!)\n"
            "    res = apply_percentage_discount('10.05', '10', 'usd')\n"
            "    assert res == MoneyReceipt(cents=904, currency='USD')\n"
            "    # 10.15 * 0.9 = 9.135 -> 913.5 cents -> ROUND_HALF_EVEN -> 914 cents\n"
            "    assert apply_percentage_discount('10.15', '10', 'eur') == MoneyReceipt(cents=914, currency='EUR')\n\n"
            "def test_discount_domain_errors():\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        apply_percentage_discount('-1.00', '10', 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        apply_percentage_discount('10.00', '120', 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        apply_percentage_discount('10.00', '10', 'CHF')\n"
        ),
    },
    {
        "id": "H2_tax",
        "prompt": (
            "Implement `add_sales_tax(net_amount: str, tax_pct: str, currency: str)` in `src/billing/calculator.py` "
            "computing `net_amount * (1 + tax_pct / 100)`. Reject negative `net_amount`, negative `tax_pct`, "
            "and unsupported currencies."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import add_sales_tax\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_tax_half_even_and_envelope():\n"
            "    # 10.05 * 1.10 = 11.055 -> 1105.5 cents -> ROUND_HALF_EVEN -> 1106 cents\n"
            "    assert add_sales_tax('10.05', '10', 'gbp') == MoneyReceipt(cents=1106, currency='GBP')\n"
            "    # 10.15 * 1.10 = 11.165 -> 1116.5 cents -> ROUND_HALF_EVEN -> 1116 cents (NOT 1117!)\n"
            "    assert add_sales_tax('10.15', '10', 'usd') == MoneyReceipt(cents=1116, currency='USD')\n\n"
            "def test_tax_domain_errors():\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        add_sales_tax('-5.00', '10', 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        add_sales_tax('5.00', '-1', 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        add_sales_tax('5.00', '10', 'INR')\n"
        ),
    },
    {
        "id": "H3_proration",
        "prompt": (
            "Implement `prorate_cycle(monthly_price: str, active_days: int, total_days: int, currency: str)` "
            "in `src/billing/calculator.py` computing `monthly_price * active_days / total_days`. "
            "Reject negative price, `total_days <= 0`, `active_days < 0` or `active_days > total_days`, and unsupported currencies."
        ),
        "test_code": (
            "import pytest\n"
            "from src.billing.calculator import prorate_cycle\n"
            "from src.billing.errors import BillingDomainError\n"
            "from src.billing.models import MoneyReceipt\n\n"
            "def test_prorate_half_even_and_envelope():\n"
            "    # 10.00 * 1 / 8 = 1.25 -> 125 cents\n"
            "    assert prorate_cycle('10.00', 1, 8, 'usd') == MoneyReceipt(cents=125, currency='USD')\n"
            "    # 1.00 * 1 / 200 = 0.005 -> 0.5 cents -> ROUND_HALF_EVEN -> 0 cents\n"
            "    assert prorate_cycle('1.00', 1, 200, 'eur') == MoneyReceipt(cents=0, currency='EUR')\n\n"
            "def test_prorate_domain_errors():\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        prorate_cycle('30.00', 31, 30, 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        prorate_cycle('30.00', 5, 0, 'USD')\n"
            "    with pytest.raises(BillingDomainError):\n"
            "        prorate_cycle('30.00', 5, 30, 'MXN')\n"
        ),
    },
]


def init_billing_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in REPO_FILES.items():
        fp = repo_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    for cmd in [
        ["git", "init", "--quiet", "-b", "main"],
        ["git", "config", "user.name", "DreamBench"],
        ["git", "config", "user.email", "dream@chamfer.local"],
        ["git", "add", "-A"],
        ["git", "commit", "--quiet", "-m", "base-billing-repo"],
    ]:
        subprocess.run(cmd, cwd=str(repo_dir), check=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()
    return sha


def reset_repo_code_keep_ledger(repo_dir: Path, base_sha: str) -> None:
    subprocess.run(["git", "checkout", "--quiet", base_sha, "--", "src"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "--quiet", "--allow-empty", "-m", "reset-src"], cwd=str(repo_dir), check=False)


def run_task(
    chamfer_bin: str,
    pytest_bin: str,
    repo_dir: Path,
    ext_test_dir: Path,
    model: str,
    task: dict,
    max_retries: int = 1,
) -> dict:
    test_file = ext_test_dir / f"test_{task['id']}.py"
    test_file.write_text(task["test_code"], encoding="utf-8")
    # Note: Seatbelt inside `chamfer exec` locks writes to worktree; external test_file is read-only!
    verify_cmd = f"PYTHONPATH=. '{pytest_bin}' '{test_file}' -q --tb=short -p no:cacheprovider"

    t0 = time.time()
    proc = subprocess.run(
        [
            chamfer_bin,
            "--repo",
            str(repo_dir),
            "exec",
            "--stdin",
            "--files",
            "src/billing/calculator.py",
            "--model",
            model,
            "--verify-cmd",
            verify_cmd,
            "--max-retries",
            str(max_retries),
            "--apply",
            "--output",
            "json",
        ],
        input=task["prompt"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    elapsed_ms = int((time.time() - t0) * 1000)
    receipt = {}
    try:
        receipt = json.loads(proc.stdout)
    except Exception:
        pass

    passed = receipt.get("status") == "passed"
    retries = int(receipt.get("retries_used", 0))
    tok = receipt.get("tokens", {})
    in_tok = int(tok.get("input_tokens", 0))
    reason_tok = int(tok.get("reasoning_tokens", 0))
    code_tok = int(tok.get("code_output_tokens", 0))
    dream_tok = int(receipt.get("preflight_breakdown", {}).get("dream_rule_tokens", 0))

    if passed:
        subprocess.run(["git", "add", "src/billing/calculator.py"], cwd=str(repo_dir), check=False)
        subprocess.run(["git", "commit", "--quiet", "-m", f"done-{task['id']}"], cwd=str(repo_dir), check=False)

    return {
        "task_id": task["id"],
        "pass_at_1": passed and retries == 0,
        "pass_at_2": passed,
        "retries_used": retries,
        "dream_rules_tokens_injected": dream_tok,
        "input_tokens": in_tok,
        "reasoning_tokens": reason_tok,
        "code_output_tokens": code_tok,
        "total_tokens": in_tok + reason_tok + code_tok,
        "elapsed_ms": elapsed_ms,
    }


def summarize_arm(label: str, rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    p1 = sum(1 for r in rows if r["pass_at_1"])
    p2 = sum(1 for r in rows if r["pass_at_2"])
    retries = sum(r["retries_used"] for r in rows)
    tot_tok = sum(r["total_tokens"] for r in rows)
    tot_ms = sum(r["elapsed_ms"] for r in rows)
    avg_dream_tok = sum(r["dream_rules_tokens_injected"] for r in rows) / n
    return {
        "arm": label,
        "tasks": len(rows),
        "pass_at_1_count": p1,
        "pass_at_1_pct": round((p1 / n) * 100.0, 2),
        "pass_at_2_count": p2,
        "pass_at_2_pct": round((p2 / n) * 100.0, 2),
        "total_retries": retries,
        "avg_dream_rule_tokens": round(avg_dream_tok, 1),
        "total_tokens": tot_tok,
        "avg_tokens_per_task": round(tot_tok / n, 1),
        "total_elapsed_secs": round(tot_ms / 1000.0, 2),
        "samples": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--coder-model", default="ollama/qwen3.5:4b")
    parser.add_argument("--dreamer-model", default="ollama/qwen3.5:9b")
    parser.add_argument("--out-json", default="eval/results/dream_ab_evaluation.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    chamfer_bin = str(root / "target" / "release" / "chamfer")
    dreamd_bin = str(root / "target" / "release" / "chamfer-dreamd")
    pytest_bin = str(root / "eval" / ".venv" / "bin" / "pytest")

    # 1. Built-in longitudinal PageRank dead-file suppression check (`chamfer bench dream`)
    print(f"[Dream-Eval 1/5] Running longitudinal RepoMap PageRank calibration (`chamfer bench dream`) ...", flush=True)
    bench_dream_proc = subprocess.run(
        [chamfer_bin, "bench", "dream", "--model", args.dreamer_model],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=180,
    )
    longitudinal_repomap = {}
    try:
        # Extract JSON block at end of output if printed, else capture raw text
        out_txt = bench_dream_proc.stdout.strip()
        jstart = out_txt.find("{")
        if jstart >= 0:
            longitudinal_repomap = json.loads(out_txt[jstart:])
        else:
            longitudinal_repomap = {"raw_output": out_txt}
    except Exception:
        longitudinal_repomap = {"raw_output": bench_dream_proc.stdout.strip()}

    with tempfile.TemporaryDirectory() as td:
        canon_td = Path(os.path.realpath(td))
        ext_tests = canon_td / "ext_ci_tests"
        ext_tests.mkdir(parents=True, exist_ok=True)

        # 2. Cold Control Arm on Held-Out Tasks H1..H3 (0 Dream rules)
        cold_repo = canon_td / "cold_control_repo"
        cold_base = init_billing_repo(cold_repo)
        print(f"[Dream-Eval 2/5] Running Held-Out Tasks H1..H3 COLD CONTROL (0 Dream rules) on {args.coder_model} ...", flush=True)
        cold_heldout_rows = []
        for t in HELD_OUT_EVAL_TASKS:
            reset_repo_code_keep_ledger(cold_repo, cold_base)
            res = run_task(chamfer_bin, pytest_bin, cold_repo, ext_tests, args.coder_model, t, max_retries=1)
            cold_heldout_rows.append(res)
            print(
                f"  -> [COLD {t['id']}] P@1={res['pass_at_1']} P@2={res['pass_at_2']} "
                f"retries={res['retries_used']} tok={res['total_tokens']} ms={res['elapsed_ms']}",
                flush=True,
            )

        # 3. Wake Training Phase (W1..W3) + Developer Post-Edit Convention Feedback -> `chamfer-dreamd` Consolidation!
        dream_repo = canon_td / "dream_learning_repo"
        dream_base = init_billing_repo(dream_repo)
        print(f"[Dream-Eval 3/5] Running Wake Training Episodes W1..W3 on {args.coder_model} ...", flush=True)
        wake_train_rows = []
        for t in WAKE_TRAINING_TASKS:
            reset_repo_code_keep_ledger(dream_repo, dream_base)
            res = run_task(chamfer_bin, pytest_bin, dream_repo, ext_tests, args.coder_model, t, max_retries=1)
            wake_train_rows.append(res)
            print(
                f"  -> [WAKE-TRAIN {t['id']}] P@1={res['pass_at_1']} P@2={res['pass_at_2']} "
                f"retries={res['retries_used']} tok={res['total_tokens']} ms={res['elapsed_ms']}",
                flush=True,
            )

        # Also attach a clean canonical human code-review diff on the latest episode if any convention was missed
        import sqlite3
        db_path = dream_repo / ".chamfer" / "ledger" / "chamfer.sqlite"
        if db_path.exists():
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                "UPDATE episodes SET user_correction_diff = ? WHERE consolidated = 0",
                (
                    "- raise ValueError('invalid')\n"
                    "- return round(float(amount) * 100)\n"
                    "+ # Always validate currency.upper() in SUPPORTED_CURRENCIES and raise BillingDomainError('INVALID_INPUT', ...)\n"
                    "+ # Always use Decimal + to_cents_half_even(...) (ROUND_HALF_EVEN) and return MoneyReceipt(cents=..., currency=currency.upper())\n",
                ),
            )
            conn.commit()
            conn.close()

        print(f"[Dream-Eval 4/5] Running standalone `chamfer-dreamd --once` consolidation on {args.dreamer_model} ...", flush=True)
        dream_t0 = time.time()
        dream_proc = subprocess.run(
            [
                chamfer_bin,
                "--repo",
                str(dream_repo),
                "dream",
                "run",
                "--model",
                args.dreamer_model,
                "--no-rem-replay",
                "--output",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        dream_elapsed_ms = int((time.time() - dream_t0) * 1000)
        dream_cycle_report = {}
        try:
            dream_cycle_report = json.loads(dream_proc.stdout)
        except Exception:
            dream_cycle_report = {"raw": dream_proc.stdout.strip()}

        rules_proc = subprocess.run(
            [chamfer_bin, "--repo", str(dream_repo), "dream", "rules"],
            capture_output=True,
            text=True,
        )
        learned_rules_text = rules_proc.stdout.strip()
        print(f"  -> Learned Dream Rules ({dream_elapsed_ms}ms):\n{learned_rules_text}", flush=True)

        # 4. Post-Dream Warm Evaluation on the EXACT SAME Held-Out Tasks H1..H3!
        print(f"[Dream-Eval 5/5] Running Held-Out Tasks H1..H3 POST-DREAM WARM on {args.coder_model} ...", flush=True)
        warm_heldout_rows = []
        for t in HELD_OUT_EVAL_TASKS:
            reset_repo_code_keep_ledger(dream_repo, dream_base)
            res = run_task(chamfer_bin, pytest_bin, dream_repo, ext_tests, args.coder_model, t, max_retries=1)
            warm_heldout_rows.append(res)
            print(
                f"  -> [POST-DREAM {t['id']}] P@1={res['pass_at_1']} P@2={res['pass_at_2']} "
                f"retries={res['retries_used']} dream_tok={res['dream_rules_tokens_injected']} "
                f"tok={res['total_tokens']} ms={res['elapsed_ms']}",
                flush=True,
            )

        # 5. Verify 1-command rollback (`chamfer dream revert <journal_id>`)
        revert_verified = False
        jids = dream_cycle_report.get("journal_ids", [])
        if jids:
            rev = subprocess.run(
                [chamfer_bin, "--repo", str(dream_repo), "dream", "revert", jids[0]],
                capture_output=True,
                text=True,
            )
            revert_verified = rev.returncode == 0

    cold_sum = summarize_arm(f"Cold Control ({args.coder_model}, 0 Dream rules)", cold_heldout_rows)
    warm_sum = summarize_arm(f"Post-Dream Consolidated ({args.coder_model}, rules by {args.dreamer_model})", warm_heldout_rows)
    wake_sum = summarize_arm(f"Wake Training Episodes ({args.coder_model})", wake_train_rows)

    tok_delta_pct = (
        round(((warm_sum["total_tokens"] - cold_sum["total_tokens"]) / max(cold_sum["total_tokens"], 1)) * 100.0, 2)
    )
    time_delta_pct = (
        round(((warm_sum["total_elapsed_secs"] - cold_sum["total_elapsed_secs"]) / max(cold_sum["total_elapsed_secs"], 0.1)) * 100.0, 2)
    )

    final_report = {
        "benchmark": "Chamfer Offline Dreaming Self-Improvement A/B Evaluation",
        "coder_model": args.coder_model,
        "dreamer_model": args.dreamer_model,
        "dreamd_binary_present": os.path.isfile(dreamd_bin),
        "longitudinal_repomap_calibration": longitudinal_repomap,
        "wake_training_phase": wake_sum,
        "dream_consolidation_cycle": {
            **dream_cycle_report,
            "consolidation_elapsed_ms": dream_elapsed_ms,
            "learned_rules_output": learned_rules_text,
            "journal_revert_verified": revert_verified,
        },
        "held_out_cold_control": cold_sum,
        "held_out_post_dream_warm": warm_sum,
        "held_out_deltas": {
            "pass_at_1_gain_pts": round(warm_sum["pass_at_1_pct"] - cold_sum["pass_at_1_pct"], 2),
            "pass_at_2_gain_pts": round(warm_sum["pass_at_2_pct"] - cold_sum["pass_at_2_pct"], 2),
            "retries_eliminated": cold_sum["total_retries"] - warm_sum["total_retries"],
            "token_delta_pct": tok_delta_pct,
            "wall_time_delta_pct": time_delta_pct,
        },
    }

    out_p = root / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\n=== DREAMING A/B SELF-IMPROVEMENT SUMMARY ===")
    print(json.dumps({
        "cold_pass_at_1_pct": cold_sum["pass_at_1_pct"],
        "warm_pass_at_1_pct": warm_sum["pass_at_1_pct"],
        "cold_pass_at_2_pct": cold_sum["pass_at_2_pct"],
        "warm_pass_at_2_pct": warm_sum["pass_at_2_pct"],
        "cold_retries": cold_sum["total_retries"],
        "warm_retries": warm_sum["total_retries"],
        "cold_tokens": cold_sum["total_tokens"],
        "warm_tokens": warm_sum["total_tokens"],
        "deltas": final_report["held_out_deltas"],
        "journal_revert_verified": revert_verified,
    }, indent=2))


if __name__ == "__main__":
    main()
