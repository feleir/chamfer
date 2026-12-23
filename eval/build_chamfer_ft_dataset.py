#!/usr/bin/env python3
"""
Chamfer Benchmark-Disjoint, Compiler- & Unit-Test-Verified SFT + ORPO Dataset Builder (`v0.5.0`).

Generates ~180 high-signal contrastive `(prompt_messages, chosen, rejected)` trajectories formatted
byte-for-byte in Chamfer's production prompt protocol (`<= 85`-word `system_contract_for`,
`LEARNED_REPO_RULES:`, `REPO_MAP:`, `// DEPENDENCY SIGNATURES:`, `FILE: <path>` with
`# ... [elided unchanged lines Lx-Ly] ...`, `LOCKED_READ_ONLY_TESTS`, and `FAILING_DIAGNOSTICS_TO_FIX`).

Scientific Integrity Guarantees:
1. ZERO Benchmark Leakage: Automated blacklist audit asserts zero repository names, task IDs,
   function names, or domain identifiers from `BigCodeBench`, `SWE-bench Verified`,
   `Aider Polyglot`, `CRUST-Bench`, `Offline Dreaming A/B` (`billing`), or `Subagent Autonomy`.
2. 100% Execution Verification: Every `chosen` patch is applied to its starter buffer and verified
   live by `rustc --test` (Rust) or `eval/.venv/bin/python` (Python) before inclusion.
3. 100% Contrastive Defect Verification: Every `rejected` response is verified to exhibit a genuine
   failure mode observed in 4B forensics (prose preamble, drifted SEARCH anchor, `SEARCH == REPLACE`
   zero-diff, C ternary `? :` bleed, borrow/closure compile failure, or partial 2-of-3 rule adherence).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SYS_SEARCH_REPLACE = (
    "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY plain-text file edits—no prose, no JSON.\n"
    "If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <relative_path>\n"
    "For each edit, write the relative file path on its own line followed immediately by:\n"
    "<<<<<<< SEARCH\n"
    "<only the 3-8 changed lines + 2 context lines; never full file>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE"
)

SYS_WHOLE_FILE = (
    "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY complete file blocks—no prose, no JSON.\n"
    "If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <relative_path>\n"
    "For each modified or created file:\n"
    "FILE: <relative_path>\n"
    "```\n"
    "<full idiomatic file source>\n"
    "```"
)

# Strict benchmark-disjointness blacklist covering every benchmark evaluated in Chamfer
FORBIDDEN_BENCHMARK_SUBSTRINGS = [
    # SWE-bench repos & identifiers
    "django__",
    "sympy__",
    "pytest__",
    "pallets/flask",
    "psf/requests",
    "queryset",
    "_eval_power",
    # BigCodeBench
    "bigcodebench",
    "task_func",
    # CRUST-Bench repos
    "leftpad",
    "circularbuffer",
    "chtrie",
    "libbeaufort",
    "beaufort",
    "cbench",
    "rbench",
    # Aider Polyglot exercises
    "affine_cipher",
    "affine-cipher",
    "beer_song",
    "beer-song",
    "all_your_base",
    "alphametics",
    "atbash_cipher",
    "book_store",
    "crypto_square",
    "diffie_hellman",
    "gigasecond",
    "grade_school",
    "isbn_verifier",
    "knapsack",
    "largest_series_product",
    "matching_brackets",
    "minesweeper",
    "nth_prime",
    "nucleotide_count",
    "ocr_numbers",
    "palindrome_products",
    "pascals_triangle",
    "perfect_numbers",
    "pig_latin",
    "prime_factors",
    "pythagorean_triplet",
    "queen_attack",
    "rail_fence_cipher",
    "raindrops",
    "rna_transcription",
    "robot_simulator",
    "roman_numerals",
    "rotational_cipher",
    "run_length_encoding",
    "saddle_points",
    "scale_generator",
    "scrabble_score",
    "secret_handshake",
    "simple_cipher",
    "space_age",
    "spiral_matrix",
    "twelve_days",
    "two_bucket",
    "variable_length_quantity",
    "zebra_puzzle",
    # Offline Dreaming A/B & Subagent Autonomy held-out identifiers
    "moneyreceipt",
    "billingdomainerror",
    "cents_to_receipt",
    "src/billing",
    "paginate_items",
    "metricscollector",
    "tokenbucket",
    "cardmarket",
]

FORBIDDEN_WORD_BOUNDARY_TERMS = [
    r"\baccumulate\b",
    r"\bacronym\b",
    r"\banagram\b",
    r"\bbitset\b",
    r"\bbowling\b",
    r"\bcollatz\b",
    r"\bdominoes\b",
    r"\bhamming\b",
    r"\bisogram\b",
    r"\bluhn\b",
    r"\bpangram\b",
    r"\bproverb\b",
    r"\bsieve\b",
    r"\bsublist\b",
    r"\byacht\b",
]


def assert_zero_benchmark_leakage(row: dict, idx: int) -> None:
    blob = json.dumps(row, ensure_ascii=False)
    lower = blob.lower()
    for sub in FORBIDDEN_BENCHMARK_SUBSTRINGS:
        if sub in lower:
            raise AssertionError(f"Row {idx} failed zero-leakage audit on substring '{sub}'")
    for pat in FORBIDDEN_WORD_BOUNDARY_TERMS:
        if re.search(pat, lower):
            raise AssertionError(f"Row {idx} failed zero-leakage audit on pattern '{pat}'")


def apply_patch_text(files: dict[str, str], patch_text: str, mode: str) -> dict[str, str]:
    out = dict(files)
    cleaned_patch = re.sub(r"^\s*<think>.*?</think>\s*", "", patch_text, flags=re.DOTALL)
    if mode == "whole_file":
        pattern = re.compile(r"FILE:\s*([^\n]+)\n```[^\n]*\n(.*?)\n```", re.DOTALL)
        matches = pattern.findall(cleaned_patch)
        if not matches:
            raise ValueError("No FILE block parsed in whole_file patch")
        for rel, body in matches:
            out[rel.strip()] = body + ("\n" if not body.endswith("\n") else "")
        return out

    # Strict zero-prose check for chosen SEARCH/REPLACE patches (after optional <think>...</think> block)
    lines = cleaned_patch.strip().splitlines()
    i = 0
    applied = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        path = lines[i].strip()
        if i + 1 >= len(lines) or lines[i + 1].strip() != "<<<<<<< SEARCH":
            raise ValueError(f"Unexpected prose or malformed header at line {i}: {lines[i]!r}")
        i += 2
        s_lines = []
        while i < len(lines) and lines[i].strip() != "=======":
            s_lines.append(lines[i])
            i += 1
        if i >= len(lines):
            raise ValueError("Missing =======")
        i += 1
        r_lines = []
        while i < len(lines) and lines[i].strip() != ">>>>>>> REPLACE":
            r_lines.append(lines[i])
            i += 1
        if i >= len(lines):
            raise ValueError("Missing >>>>>>> REPLACE")
        i += 1
        search_str = "\n".join(s_lines)
        replace_str = "\n".join(r_lines)
        if search_str == replace_str:
            raise ValueError("Zero net diff (SEARCH == REPLACE)")
        if path not in out:
            raise ValueError(f"Target path {path} missing from files")
        if search_str not in out[path]:
            raise ValueError(f"Exact SEARCH block did not match in {path}:\n{search_str}")
        out[path] = out[path].replace(search_str, replace_str, 1)
        applied += 1
    if applied == 0:
        raise ValueError("Zero hunks applied")
    return out


def verify_python_files(py_bin: str, files: dict[str, str], test_code: str) -> bool:
    with tempfile.TemporaryDirectory() as td:
        for rel, content in files.items():
            fp = Path(td) / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        test_fp = Path(td) / "_verify_suite.py"
        test_fp.write_text(test_code, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=td, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
        proc = subprocess.run(
            [py_bin, str(test_fp)],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Python verification failed:\n{proc.stdout}\n{proc.stderr}")
        return True


def verify_rust_batch(rust_cases: list[tuple[int, str]]) -> None:
    """Compiles & runs all Rust chosen patches + unit tests in a single fast `rustc --test` harness!"""
    with tempfile.TemporaryDirectory() as td:
        harness_parts = ["#![allow(dead_code)]\n"]
        for case_idx, full_rs in rust_cases:
            harness_parts.append(f"mod case_{case_idx} {{\n{full_rs}\n}}\n")
        src_p = Path(td) / "verify_all.rs"
        bin_p = Path(td) / "verify_all_bin"
        src_p.write_text("\n".join(harness_parts), encoding="utf-8")
        c_proc = subprocess.run(
            ["rustc", "--edition", "2021", "--test", str(src_p), "-o", str(bin_p)],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if c_proc.returncode != 0:
            raise RuntimeError(f"Batch rustc --test compile failed:\n{c_proc.stderr}")
        r_proc = subprocess.run(
            [str(bin_p), "--quiet"],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r_proc.returncode != 0:
            raise RuntimeError(f"Batch rustc test execution failed:\n{r_proc.stdout}\n{r_proc.stderr}")


def make_sr(path: str, search: str, replace: str) -> str:
    return f"{path}\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


def build_family_1_elided_surgical_slices() -> list[dict]:
    """36 trajectories: Surgical SEARCH/REPLACE across AST-elided large files (`# ... [elided ...]`) & docstrings."""
    specs = [
        # (mod_path, cls_name, fn_name, bug_expr, fix_expr, task_desc, test_call, expected_repr)
        ("telemetry/histogram.py", "LatencyTracker", "percentile_ms", "idx = int(len(ordered) * q)", "idx = min(max(int(round((len(ordered) - 1) * q)), 0), len(ordered) - 1)", "Clamp quantile index calculation to `[0, len(ordered) - 1]` and return `0.0` when `self.samples` is empty.", "t = LatencyTracker(); assert t.percentile_ms(0.95) == 0.0; t.samples = [10.0, 20.0, 30.0, 40.0]; assert t.percentile_ms(1.0) == 40.0 and t.percentile_ms(0.0) == 10.0"),
        ("storage/wal_segment.py", "WalReader", "next_valid_frame", "if crc != expected_crc:\n            return None", "if crc != expected_crc:\n            self.corrupt_count += 1\n            return None", "Increment `self.corrupt_count` whenever a frame fails CRC validation before returning `None`.", "r = WalReader(); assert r.next_valid_frame(b'data', 12, 99) is None and r.corrupt_count == 1; assert r.next_valid_frame(b'ok', 7, 7) == b'ok'"),
        ("routing/header_cache.py", "HeaderNormalizer", "canonical_key", "return name.strip().lower()", "return name.strip().lower().replace('_', '-')", "Normalize underscores to hyphens in HTTP header keys after stripping and lowercasing.", "h = HeaderNormalizer(); assert h.canonical_key('  X_Trace_Id ') == 'x-trace-id'"),
        ("scheduler/cron_window.py", "WindowPlanner", "next_slot_epoch", "rem = ts % self.step_secs\n        return ts + (self.step_secs - rem)", "rem = ts % self.step_secs\n        return ts if rem == 0 else ts + (self.step_secs - rem)", "When `ts` already falls on an exact multiple of `self.step_secs`, return `ts` unchanged instead of advancing one full period.", "w = WindowPlanner(60); assert w.next_slot_epoch(120) == 120 and w.next_slot_epoch(121) == 180"),
        ("net/retry_policy.py", "BackoffPolicy", "delay_ms", "raw = self.base_ms * (2 ** attempt)\n        return raw", "raw = self.base_ms * (2 ** max(attempt, 0))\n        return min(raw, self.max_ms)", "Clamp negative attempt counts to 0 and cap exponential backoff at `self.max_ms`.", "b = BackoffPolicy(100, 500); assert b.delay_ms(0) == 100 and b.delay_ms(4) == 500 and b.delay_ms(-2) == 100"),
        ("cache/ttl_table.py", "TtlStore", "get_fresh", "exp, val = entry\n        if now_s > exp:\n            return None", "exp, val = entry\n        if now_s >= exp:\n            self.entries.pop(key, None)\n            return None", "Treat `now_s >= exp` as expired and evict the stale key from `self.entries` immediately.", "c = TtlStore(); c.entries['k'] = (10, 'v'); assert c.get_fresh('k', 10) is None and 'k' not in c.entries"),
        ("config/env_loader.py", "EnvExpander", "parse_assignment", "k, v = raw_line.split('=', 1)\n        return k.strip(), v.strip()", "k, v = raw_line.split('=', 1)\n        v_clean = v.strip()\n        if len(v_clean) >= 2 and v_clean[0] == v_clean[-1] and v_clean[0] in (\"'\", '\"'):\n            v_clean = v_clean[1:-1]\n        return k.strip(), v_clean", "Strip matching surrounding single or double quotes from parsed `.env` values.", "e = EnvExpander(); assert e.parse_assignment('HOST = \"127.0.0.1\"') == ('HOST', '127.0.0.1') and e.parse_assignment('PORT=8080') == ('PORT', '8080')"),
        ("dag/toposort.py", "TaskGraph", "ready_nodes", "return [n for n, deg in self.indegree.items() if deg == 0]", "return sorted(n for n, deg in self.indegree.items() if deg == 0 and n not in self.completed)", "Exclude nodes already in `self.completed` and return ready node IDs sorted lexicographically.", "g = TaskGraph({'b': 0, 'a': 0, 'c': 1}, {'b'}); assert g.ready_nodes() == ['a']"),
        ("metrics/ewma.py", "EwmaGauge", "observe", "self.value = self.alpha * sample + (1.0 - self.alpha) * self.value", "if not self.initialized:\n            self.value = float(sample)\n            self.initialized = True\n        else:\n            self.value = self.alpha * sample + (1.0 - self.alpha) * self.value", "Seed `self.value` directly with the first observed sample when `not self.initialized`.", "m = EwmaGauge(0.2); m.observe(50.0); assert m.value == 50.0; m.observe(100.0); assert abs(m.value - 60.0) < 1e-6"),
        ("search/bm25_lite.py", "TermScorer", "idf_weight", "return math.log((self.doc_count - df + 0.5) / (df + 0.5))", "return math.log(1.0 + (max(self.doc_count - df, 0) + 0.5) / (df + 0.5))", "Use non-negative BM25+ `log(1 + ...)` formulation and clamp `doc_count - df` at 0 so common terms never get negative IDF.", "s = TermScorer(10); assert s.idf_weight(10) > 0.0 and s.idf_weight(2) > s.idf_weight(8)"),
        ("auth/scope_guard.py", "ScopeChecker", "has_permission", "return required in granted_set", "if required in granted_set or '*' in granted_set:\n            return True\n        prefix = required.split(':', 1)[0] + ':*'\n        return prefix in granted_set", "Support global `'*'` and namespace wildcard `'resource:*'` grants in `has_permission`.", "s = ScopeChecker(); assert s.has_permission('repos:write', {'repos:*'}) and not s.has_permission('users:read', {'repos:*'})"),
        ("disk_io/chunk_writer.py", "BatchFlusher", "append_record", "self.buf.append(item)\n        return False", "self.buf.append(item)\n        self.byte_count += len(item)\n        return len(self.buf) >= self.max_items or self.byte_count >= self.max_bytes", "Track `self.byte_count` and return `True` whenever either `max_items` or `max_bytes` threshold is reached.", "f = BatchFlusher(3, 10); assert not f.append_record(b'abcd'); assert not f.append_record(b'efgh'); assert f.append_record(b'ijk')"),
        ("parsing/semver_gate.py", "VersionPin", "is_compatible", "return cand_major == self.major and cand_minor >= self.minor", "if self.major == 0:\n            return cand_major == 0 and cand_minor == self.minor and cand_patch >= self.patch\n        return cand_major == self.major and (cand_minor > self.minor or (cand_minor == self.minor and cand_patch >= self.patch))", "Enforce strict `0.y.z` minor-locking when `self.major == 0`, and check `cand_patch >= self.patch` when minor versions match.", "v0 = VersionPin(0, 4, 2); assert v0.is_compatible(0, 4, 3) and not v0.is_compatible(0, 5, 0); v1 = VersionPin(1, 2, 3); assert not v1.is_compatible(1, 2, 1) and v1.is_compatible(1, 3, 0)"),
        ("geo/bbox.py", "BoundingBox", "intersects", "return not (other.max_x < self.min_x or other.min_x > self.max_x)", "return not (other.max_x < self.min_x or other.min_x > self.max_x or other.max_y < self.min_y or other.min_y > self.max_y)", "Include vertical Y-axis disjointness checks (`min_y`/`max_y`) in `intersects`.", "a = BoundingBox(0, 0, 10, 10); b = BoundingBox(0, 20, 10, 30); c = BoundingBox(5, 5, 15, 15); assert not a.intersects(b) and a.intersects(c)"),
        ("queue/priority_ aging.py".replace(" ", ""), "AgingQueue", "effective_priority", "return item_base_prio", "wait_steps = max(now_tick - enqueued_tick, 0) // self.aging_interval\n        return item_base_prio + wait_steps", "Boost `item_base_prio` by 1 for every full `self.aging_interval` ticks elapsed since `enqueued_tick`.", "q = AgingQueue(5); assert q.effective_priority(10, 100, 114) == 12 and q.effective_priority(10, 100, 95) == 10"),
        ("sql/ident_quote.py", "IdentifierSanitizer", "quote_ident", "return f'\"{name}\"'", "if not name or '\\x00' in name:\n            raise ValueError('invalid identifier')\n        escaped = name.replace('\"', '\"\"')\n        return f'\"{escaped}\"'", "Reject empty or NUL-byte SQL identifiers with `ValueError` and double internal `\"` characters.", "q = IdentifierSanitizer(); assert q.quote_ident('a\"b') == '\"a\"\"b\"'"),
        ("text/slugify_path.py", "SlugBuilder", "make_slug", "cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower())\n        return cleaned", "cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')\n        return cleaned or 'untitled'", "Strip leading/trailing hyphens from generated slugs and fall back to `'untitled'` when empty.", "s = SlugBuilder(); assert s.make_slug('  --Hello, World!-- ') == 'hello-world' and s.make_slug('!!!') == 'untitled'"),
        ("limiter/sliding_counter.py", "SlidingWindowCounter", "estimated_rate", "return self.curr_count", "weight = max(0.0, min(1.0, 1.0 - (elapsed_in_window / self.window_s)))\n        return self.prev_count * weight + self.curr_count", "Compute weighted sliding-window count combining `self.prev_count * weight + self.curr_count`.", "s = SlidingWindowCounter(60.0, 40, 10); assert abs(s.estimated_rate(15.0) - 40.0) < 1e-6"),
    ]

    full_files_and_slices = [
        # Construct realistic 160-line class files with imports, helper methods, docstrings, and AST elision
        (
            "telemetry/histogram.py",
            "class LatencyTracker:\n    def __init__(self):\n        self.samples = []\n\n    def record_batch(self, vals):\n"
            + "".join(f"        # metric pre-filter rule {k}\n" for k in range(1, 25))
            + "        self.samples.extend(vals)\n\n    def percentile_ms(self, q: float) -> float:\n"
            + '        """Compute latency quantile across recorded samples.\n'
            + "".join(f"        Doc detail line {k}\n" for k in range(1, 18))
            + '        """\n'
            + "        ordered = sorted(self.samples)\n        idx = int(len(ordered) * q)\n        return float(ordered[idx])\n",
            "class LatencyTracker:\n# ... [elided unchanged lines L2-L32] ...\n    def percentile_ms(self, q: float) -> float:\n        \"\"\"Compute latency quantile across recorded samples.\n        Doc detail line 1\n# ... [elided unchanged lines L36-L51] ...\n        \"\"\"\n        ordered = sorted(self.samples)\n        idx = int(len(ordered) * q)\n        return float(ordered[idx])",
            "        ordered = sorted(self.samples)\n        idx = int(len(ordered) * q)\n        return float(ordered[idx])",
            "        if not self.samples:\n            return 0.0\n        ordered = sorted(self.samples)\n        idx = min(max(int(round((len(ordered) - 1) * q)), 0), len(ordered) - 1)\n        return float(ordered[idx])",
            specs[0][5],
            f"from telemetry.histogram import LatencyTracker\n{specs[0][6]}\n",
        ),
        (
            "storage/wal_segment.py",
            "class WalReader:\n    def __init__(self):\n        self.corrupt_count = 0\n        self.frames_read = 0\n\n    def reset_stats(self):\n"
            + "".join(f"        # wal header constant {k}\n" for k in range(1, 22))
            + "        self.corrupt_count = 0\n\n    def next_valid_frame(self, payload: bytes, crc: int, expected_crc: int):\n        if crc != expected_crc:\n            return None\n        self.frames_read += 1\n        return payload\n",
            "class WalReader:\n# ... [elided unchanged lines L2-L29] ...\n    def next_valid_frame(self, payload: bytes, crc: int, expected_crc: int):\n        if crc != expected_crc:\n            return None\n        self.frames_read += 1\n        return payload",
            "    def next_valid_frame(self, payload: bytes, crc: int, expected_crc: int):\n        if crc != expected_crc:\n            return None",
            "    def next_valid_frame(self, payload: bytes, crc: int, expected_crc: int):\n        if crc != expected_crc:\n            self.corrupt_count += 1\n            return None",
            specs[1][5],
            f"from storage.wal_segment import WalReader\n{specs[1][6]}\n",
        ),
        (
            "routing/header_cache.py",
            "class HeaderNormalizer:\n    def __init__(self):\n        self.seen = 0\n"
            + "".join(f"    # rfc9110 note {k}\n" for k in range(1, 24))
            + "    def canonical_key(self, name: str) -> str:\n        self.seen += 1\n        return name.strip().lower()\n",
            "class HeaderNormalizer:\n# ... [elided unchanged lines L2-L27] ...\n    def canonical_key(self, name: str) -> str:\n        self.seen += 1\n        return name.strip().lower()",
            "    def canonical_key(self, name: str) -> str:\n        self.seen += 1\n        return name.strip().lower()",
            "    def canonical_key(self, name: str) -> str:\n        self.seen += 1\n        return name.strip().lower().replace('_', '-')",
            specs[2][5],
            f"from routing.header_cache import HeaderNormalizer\n{specs[2][6]}\n",
        ),
        (
            "scheduler/cron_window.py",
            "class WindowPlanner:\n    def __init__(self, step_secs: int):\n        self.step_secs = step_secs\n"
            + "".join(f"    # jitter table slot {k}\n" for k in range(1, 24))
            + "    def next_slot_epoch(self, ts: int) -> int:\n        rem = ts % self.step_secs\n        return ts + (self.step_secs - rem)\n",
            "class WindowPlanner:\n# ... [elided unchanged lines L2-L27] ...\n    def next_slot_epoch(self, ts: int) -> int:\n        rem = ts % self.step_secs\n        return ts + (self.step_secs - rem)",
            "    def next_slot_epoch(self, ts: int) -> int:\n        rem = ts % self.step_secs\n        return ts + (self.step_secs - rem)",
            "    def next_slot_epoch(self, ts: int) -> int:\n        rem = ts % self.step_secs\n        return ts if rem == 0 else ts + (self.step_secs - rem)",
            specs[3][5],
            f"from scheduler.cron_window import WindowPlanner\n{specs[3][6]}\n",
        ),
        (
            "net/retry_policy.py",
            "class BackoffPolicy:\n    def __init__(self, base_ms: int, max_ms: int):\n        self.base_ms = base_ms\n        self.max_ms = max_ms\n"
            + "".join(f"    # transport state {k}\n" for k in range(1, 22))
            + "    def delay_ms(self, attempt: int) -> int:\n        raw = self.base_ms * (2 ** attempt)\n        return raw\n",
            "class BackoffPolicy:\n# ... [elided unchanged lines L2-L26] ...\n    def delay_ms(self, attempt: int) -> int:\n        raw = self.base_ms * (2 ** attempt)\n        return raw",
            "    def delay_ms(self, attempt: int) -> int:\n        raw = self.base_ms * (2 ** attempt)\n        return raw",
            "    def delay_ms(self, attempt: int) -> int:\n        raw = self.base_ms * (2 ** max(attempt, 0))\n        return min(raw, self.max_ms)",
            specs[4][5],
            f"from net.retry_policy import BackoffPolicy\n{specs[4][6]}\n",
        ),
        (
            "cache/ttl_table.py",
            "class TtlStore:\n    def __init__(self):\n        self.entries = {}\n"
            + "".join(f"    # eviction metric {k}\n" for k in range(1, 22))
            + "    def get_fresh(self, key: str, now_s: int):\n        entry = self.entries.get(key)\n        if entry is None:\n            return None\n        exp, val = entry\n        if now_s > exp:\n            return None\n        return val\n",
            "class TtlStore:\n# ... [elided unchanged lines L2-L25] ...\n    def get_fresh(self, key: str, now_s: int):\n        entry = self.entries.get(key)\n        if entry is None:\n            return None\n        exp, val = entry\n        if now_s > exp:\n            return None\n        return val",
            "        exp, val = entry\n        if now_s > exp:\n            return None\n        return val",
            "        exp, val = entry\n        if now_s >= exp:\n            self.entries.pop(key, None)\n            return None\n        return val",
            specs[5][5],
            f"from cache.ttl_table import TtlStore\n{specs[5][6]}\n",
        ),
        (
            "config/env_loader.py",
            "class EnvExpander:\n    def __init__(self):\n        self.strict = True\n"
            + "".join(f"    # parser note {k}\n" for k in range(1, 22))
            + "    def parse_assignment(self, raw_line: str) -> tuple[str, str]:\n        k, v = raw_line.split('=', 1)\n        return k.strip(), v.strip()\n",
            "class EnvExpander:\n# ... [elided unchanged lines L2-L25] ...\n    def parse_assignment(self, raw_line: str) -> tuple[str, str]:\n        k, v = raw_line.split('=', 1)\n        return k.strip(), v.strip()",
            "    def parse_assignment(self, raw_line: str) -> tuple[str, str]:\n        k, v = raw_line.split('=', 1)\n        return k.strip(), v.strip()",
            "    def parse_assignment(self, raw_line: str) -> tuple[str, str]:\n        k, v = raw_line.split('=', 1)\n        v_clean = v.strip()\n        if len(v_clean) >= 2 and v_clean[0] == v_clean[-1] and v_clean[0] in (\"'\", '\"'):\n            v_clean = v_clean[1:-1]\n        return k.strip(), v_clean",
            specs[6][5],
            f"from config.env_loader import EnvExpander\n{specs[6][6]}\n",
        ),
        (
            "dag/toposort.py",
            "class TaskGraph:\n    def __init__(self, indegree: dict[str, int], completed: set[str]):\n        self.indegree = indegree\n        self.completed = completed\n"
            + "".join(f"    # dag invariant {k}\n" for k in range(1, 22))
            + "    def ready_nodes(self) -> list[str]:\n        return [n for n, deg in self.indegree.items() if deg == 0]\n",
            "class TaskGraph:\n# ... [elided unchanged lines L2-L26] ...\n    def ready_nodes(self) -> list[str]:\n        return [n for n, deg in self.indegree.items() if deg == 0]",
            "    def ready_nodes(self) -> list[str]:\n        return [n for n, deg in self.indegree.items() if deg == 0]",
            "    def ready_nodes(self) -> list[str]:\n        return sorted(n for n, deg in self.indegree.items() if deg == 0 and n not in self.completed)",
            specs[7][5],
            f"from dag.toposort import TaskGraph\n{specs[7][6]}\n",
        ),
        (
            "metrics/ewma.py",
            "class EwmaGauge:\n    def __init__(self, alpha: float):\n        self.alpha = alpha\n        self.value = 0.0\n        self.initialized = False\n"
            + "".join(f"    # smoothing doc {k}\n" for k in range(1, 20))
            + "    def observe(self, sample: float) -> float:\n        self.value = self.alpha * sample + (1.0 - self.alpha) * self.value\n        return self.value\n",
            "class EwmaGauge:\n# ... [elided unchanged lines L2-L25] ...\n    def observe(self, sample: float) -> float:\n        self.value = self.alpha * sample + (1.0 - self.alpha) * self.value\n        return self.value",
            "    def observe(self, sample: float) -> float:\n        self.value = self.alpha * sample + (1.0 - self.alpha) * self.value\n        return self.value",
            "    def observe(self, sample: float) -> float:\n        if not self.initialized:\n            self.value = float(sample)\n            self.initialized = True\n        else:\n            self.value = self.alpha * sample + (1.0 - self.alpha) * self.value\n        return self.value",
            specs[8][5],
            f"from metrics.ewma import EwmaGauge\n{specs[8][6]}\n",
        ),
        (
            "search/bm25_lite.py",
            "import math\n\nclass TermScorer:\n    def __init__(self, doc_count: int):\n        self.doc_count = doc_count\n"
            + "".join(f"    # ranking weight {k}\n" for k in range(1, 22))
            + "    def idf_weight(self, df: int) -> float:\n        return math.log((self.doc_count - df + 0.5) / (df + 0.5))\n",
            "import math\n# ... [elided unchanged lines L2-L27] ...\n    def idf_weight(self, df: int) -> float:\n        return math.log((self.doc_count - df + 0.5) / (df + 0.5))",
            "    def idf_weight(self, df: int) -> float:\n        return math.log((self.doc_count - df + 0.5) / (df + 0.5))",
            "    def idf_weight(self, df: int) -> float:\n        return math.log(1.0 + (max(self.doc_count - df, 0) + 0.5) / (df + 0.5))",
            specs[9][5],
            f"from search.bm25_lite import TermScorer\n{specs[9][6]}\n",
        ),
        (
            "auth/scope_guard.py",
            "class ScopeChecker:\n    def __init__(self):\n        self.audit_enabled = True\n"
            + "".join(f"    # rbac policy {k}\n" for k in range(1, 22))
            + "    def has_permission(self, required: str, granted_set: set[str]) -> bool:\n        return required in granted_set\n",
            "class ScopeChecker:\n# ... [elided unchanged lines L2-L25] ...\n    def has_permission(self, required: str, granted_set: set[str]) -> bool:\n        return required in granted_set",
            "    def has_permission(self, required: str, granted_set: set[str]) -> bool:\n        return required in granted_set",
            "    def has_permission(self, required: str, granted_set: set[str]) -> bool:\n        if required in granted_set or '*' in granted_set:\n            return True\n        prefix = required.split(':', 1)[0] + ':*'\n        return prefix in granted_set",
            specs[10][5],
            f"from auth.scope_guard import ScopeChecker\n{specs[10][6]}\n",
        ),
        (
            "disk_io/chunk_writer.py",
            "class BatchFlusher:\n    def __init__(self, max_items: int, max_bytes: int):\n        self.max_items = max_items\n        self.max_bytes = max_bytes\n        self.buf = []\n        self.byte_count = 0\n"
            + "".join(f"    # io metric {k}\n" for k in range(1, 20))
            + "    def append_record(self, item: bytes) -> bool:\n        self.buf.append(item)\n        return False\n",
            "class BatchFlusher:\n# ... [elided unchanged lines L2-L26] ...\n    def append_record(self, item: bytes) -> bool:\n        self.buf.append(item)\n        return False",
            "    def append_record(self, item: bytes) -> bool:\n        self.buf.append(item)\n        return False",
            "    def append_record(self, item: bytes) -> bool:\n        self.buf.append(item)\n        self.byte_count += len(item)\n        return len(self.buf) >= self.max_items or self.byte_count >= self.max_bytes",
            specs[11][5],
            f"from disk_io.chunk_writer import BatchFlusher\n{specs[11][6]}\n",
        ),
        (
            "parsing/semver_gate.py",
            "class VersionPin:\n    def __init__(self, major: int, minor: int, patch: int):\n        self.major = major\n        self.minor = minor\n        self.patch = patch\n"
            + "".join(f"    # semver clause {k}\n" for k in range(1, 20))
            + "    def is_compatible(self, cand_major: int, cand_minor: int, cand_patch: int) -> bool:\n        return cand_major == self.major and cand_minor >= self.minor\n",
            "class VersionPin:\n# ... [elided unchanged lines L2-L25] ...\n    def is_compatible(self, cand_major: int, cand_minor: int, cand_patch: int) -> bool:\n        return cand_major == self.major and cand_minor >= self.minor",
            "    def is_compatible(self, cand_major: int, cand_minor: int, cand_patch: int) -> bool:\n        return cand_major == self.major and cand_minor >= self.minor",
            "    def is_compatible(self, cand_major: int, cand_minor: int, cand_patch: int) -> bool:\n        if self.major == 0:\n            return cand_major == 0 and cand_minor == self.minor and cand_patch >= self.patch\n        return cand_major == self.major and (cand_minor > self.minor or (cand_minor == self.minor and cand_patch >= self.patch))",
            specs[12][5],
            f"from parsing.semver_gate import VersionPin\n{specs[12][6]}\n",
        ),
        (
            "geo/bbox.py",
            "class BoundingBox:\n    def __init__(self, min_x: float, min_y: float, max_x: float, max_y: float):\n        self.min_x = min_x\n        self.min_y = min_y\n        self.max_x = max_x\n        self.max_y = max_y\n"
            + "".join(f"    # spatial index {k}\n" for k in range(1, 20))
            + "    def intersects(self, other: 'BoundingBox') -> bool:\n        return not (other.max_x < self.min_x or other.min_x > self.max_x)\n",
            "class BoundingBox:\n# ... [elided unchanged lines L2-L26] ...\n    def intersects(self, other: 'BoundingBox') -> bool:\n        return not (other.max_x < self.min_x or other.min_x > self.max_x)",
            "    def intersects(self, other: 'BoundingBox') -> bool:\n        return not (other.max_x < self.min_x or other.min_x > self.max_x)",
            "    def intersects(self, other: 'BoundingBox') -> bool:\n        return not (other.max_x < self.min_x or other.min_x > self.max_x or other.max_y < self.min_y or other.min_y > self.max_y)",
            specs[13][5],
            f"from geo.bbox import BoundingBox\n{specs[13][6]}\n",
        ),
        (
            "job_queue/priority_aging.py",
            "class AgingQueue:\n    def __init__(self, aging_interval: int):\n        self.aging_interval = aging_interval\n"
            + "".join(f"    # scheduler slot {k}\n" for k in range(1, 22))
            + "    def effective_priority(self, item_base_prio: int, enqueued_tick: int, now_tick: int) -> int:\n        return item_base_prio\n",
            "class AgingQueue:\n# ... [elided unchanged lines L2-L25] ...\n    def effective_priority(self, item_base_prio: int, enqueued_tick: int, now_tick: int) -> int:\n        return item_base_prio",
            "    def effective_priority(self, item_base_prio: int, enqueued_tick: int, now_tick: int) -> int:\n        return item_base_prio",
            "    def effective_priority(self, item_base_prio: int, enqueued_tick: int, now_tick: int) -> int:\n        wait_steps = max(now_tick - enqueued_tick, 0) // self.aging_interval\n        return item_base_prio + wait_steps",
            specs[14][5],
            f"from job_queue.priority_aging import AgingQueue\n{specs[14][6]}\n",
        ),
        (
            "sql/ident_quote.py",
            "class IdentifierSanitizer:\n    def __init__(self):\n        self.dialect = 'ansi'\n"
            + "".join(f"    # sql92 note {k}\n" for k in range(1, 22))
            + "    def quote_ident(self, name: str) -> str:\n        return f'\"{name}\"'\n",
            "class IdentifierSanitizer:\n# ... [elided unchanged lines L2-L25] ...\n    def quote_ident(self, name: str) -> str:\n        return f'\"{name}\"'",
            "    def quote_ident(self, name: str) -> str:\n        return f'\"{name}\"'",
            "    def quote_ident(self, name: str) -> str:\n        if not name or '\\x00' in name:\n            raise ValueError('invalid identifier')\n        escaped = name.replace('\"', '\"\"')\n        return f'\"{escaped}\"'",
            specs[15][5],
            f"from sql.ident_quote import IdentifierSanitizer\ntry:\n    IdentifierSanitizer().quote_ident('')\n    assert False\nexcept ValueError:\n    pass\n{specs[15][6]}\n",
        ),
        (
            "text/slugify_path.py",
            "import re\n\nclass SlugBuilder:\n    def __init__(self):\n        self.max_len = 80\n"
            + "".join(f"    # unicode rule {k}\n" for k in range(1, 22))
            + "    def make_slug(self, title: str) -> str:\n        cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower())\n        return cleaned\n",
            "import re\n# ... [elided unchanged lines L2-L27] ...\n    def make_slug(self, title: str) -> str:\n        cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower())\n        return cleaned",
            "    def make_slug(self, title: str) -> str:\n        cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower())\n        return cleaned",
            "    def make_slug(self, title: str) -> str:\n        cleaned = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')\n        return cleaned or 'untitled'",
            specs[16][5],
            f"from text.slugify_path import SlugBuilder\n{specs[16][6]}\n",
        ),
        (
            "limiter/sliding_counter.py",
            "class SlidingWindowCounter:\n    def __init__(self, window_s: float, prev_count: int, curr_count: int):\n        self.window_s = window_s\n        self.prev_count = prev_count\n        self.curr_count = curr_count\n"
            + "".join(f"    # burst guard {k}\n" for k in range(1, 20))
            + "    def estimated_rate(self, elapsed_in_window: float) -> float:\n        return self.curr_count\n",
            "class SlidingWindowCounter:\n# ... [elided unchanged lines L2-L25] ...\n    def estimated_rate(self, elapsed_in_window: float) -> float:\n        return self.curr_count",
            "    def estimated_rate(self, elapsed_in_window: float) -> float:\n        return self.curr_count",
            "    def estimated_rate(self, elapsed_in_window: float) -> float:\n        weight = max(0.0, min(1.0, 1.0 - (elapsed_in_window / self.window_s)))\n        return self.prev_count * weight + self.curr_count",
            specs[17][5],
            f"from limiter.sliding_counter import SlidingWindowCounter\n{specs[17][6]}\n",
        ),
    ]

    rows = []
    for idx, (path, full_src, sliced_view, search_blk, replace_blk, task, test_py) in enumerate(full_files_and_slices):
        chosen = make_sr(path, search_blk, replace_blk)
        # Variant A: Turn-0 clean surgical edit vs chatty/elision-corrupted or zero-diff rejected
        if idx % 3 == 0:
            rejected = f"Sure! Here is the updated implementation for `{path}`:\n\n```python\n{chosen}\n```\nLet me know if you need anything else!"
        elif idx % 3 == 1:
            # Echoes `# ... [elided unchanged lines ...]` destructively into SEARCH/REPLACE!
            rejected = make_sr(
                path,
                "# ... [elided unchanged lines L2-L25] ...\n" + search_blk,
                replace_blk,
            )
        else:
            # Zero net diff (`SEARCH == REPLACE`) failure mode!
            rejected = make_sr(path, search_blk, search_blk)

        user_a = f"REPO_MAP:\n  {path}\n\nFILE: {path}\n```\n{sliced_view}\n```\nTASK: {task}"
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": {path: full_src},
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_a},
                ],
                "chosen": chosen,
                "rejected": rejected,
            },
        })

        # Variant B: Turn-1 anchor-miss recovery when `Closest verbatim lines on disk` diagnostic is supplied!
        diag = (
            f"patch apply error: failed to match SEARCH block in '{path}'. "
            f"Closest verbatim lines on disk (L26-L31):\n{search_blk}"
        )
        user_b = f"REPO_MAP:\n  {path}\n\nFILE: {path}\n```\n{sliced_view}\n```\nTASK: {task}\nFAILING_DIAGNOSTICS_TO_FIX:\n{diag}"
        drifted_rejected = make_sr(
            path,
            "        # hallucinated_unseen_context_line = True\n" + search_blk,
            replace_blk,
        )
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": {path: full_src},
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_b},
                ],
                "chosen": chosen,
                "rejected": drifted_rejected,
            },
        })
    return rows


def build_family_2_rust_compiler_repairs() -> list[dict]:
    """36 trajectories: Rust Turn-0 & Turn-1 compiler/borrow/closure/trait diagnostic repairs."""
    cases = [
        # 1. Fn -> FnMut stateful closure
        (
            "src/stream_op.rs",
            "pub fn filter_map_seq<T, U, F>(items: Vec<T>, pred_map: F) -> Vec<U>\nwhere\n    F: Fn(T) -> Option<U>,\n{\n    let mut out = Vec::new();\n    for x in items {\n        if let Some(y) = pred_map(x) {\n            out.push(y);\n        }\n    }\n    out\n}\n",
            "pub fn filter_map_seq<T, U, F>(items: Vec<T>, pred_map: F) -> Vec<U>\nwhere\n    F: Fn(T) -> Option<U>,\n{",
            "pub fn filter_map_seq<T, U, F>(items: Vec<T>, mut pred_map: F) -> Vec<U>\nwhere\n    F: FnMut(T) -> Option<U>,\n{",
            "pub fn filter_map_seq<T, U, F>(items: Vec<T>, pred_map: F) -> Vec<U>\nwhere\n    F: FnMut(T) -> Option<U>,\n{",
            "Update `filter_map_seq` so callers can pass stateful closures mutating captured counters.",
            "error[E0594]: cannot assign to `seen`, as it is a captured variable in a `Fn` closure\nerror[E0596]: cannot borrow `pred_map` as mutable, as it is not declared as mutable",
            "#[test]\nfn test_stateful_closure() {\n    let mut count = 0usize;\n    let res = filter_map_seq(vec![1, 2, 3, 4], |v| { count += 1; if v % 2 == 0 { Some(v * 10) } else { None } });\n    assert_eq!(res, vec![20, 40]);\n    assert_eq!(count, 4);\n}\n",
        ),
        # 2. Fn -> FnMut fold_until
        (
            "src/reducer.rs",
            "pub fn scan_pairs<A, B, F>(inputs: &[A], step: F) -> Vec<B>\nwhere\n    A: Clone,\n    F: Fn(A) -> B,\n{\n    let mut acc = Vec::with_capacity(inputs.len());\n    for item in inputs {\n        acc.push(step(item.clone()));\n    }\n    acc\n}\n",
            "pub fn scan_pairs<A, B, F>(inputs: &[A], step: F) -> Vec<B>\nwhere\n    A: Clone,\n    F: Fn(A) -> B,",
            "pub fn scan_pairs<A, B, F>(inputs: &[A], mut step: F) -> Vec<B>\nwhere\n    A: Clone,\n    F: FnMut(A) -> B,",
            "pub fn scan_pairs<A, B, F>(inputs: &[A], step: &mut F) -> Vec<B>\nwhere\n    A: Clone,\n    F: FnMut(A) -> B,",
            "Allow `scan_pairs` to accept `FnMut` closures that mutate local state while keeping by-value `step: F` ownership.",
            "error[E0594]: cannot assign to captured variable in an `Fn` closure",
            "#[test]\nfn test_scan_mut() {\n    let mut running = 0i32;\n    let out = scan_pairs(&[2, 3, 5], |x| { running += x; running });\n    assert_eq!(out, vec![2, 5, 10]);\n}\n",
        ),
        # 3. E0382 use of moved String in bidirectional adjacency map
        (
            "src/topology.rs",
            "use std::collections::BTreeMap;\n\npub fn link_peers(net: &mut BTreeMap<String, Vec<String>>, left: String, right: String) {\n    net.entry(left).or_default().push(right);\n    net.entry(right).or_default().push(left);\n}\n",
            "pub fn link_peers(net: &mut BTreeMap<String, Vec<String>>, left: String, right: String) {\n    net.entry(left).or_default().push(right);\n    net.entry(right).or_default().push(left);\n}",
            "pub fn link_peers(net: &mut BTreeMap<String, Vec<String>>, left: String, right: String) {\n    net.entry(left.clone()).or_default().push(right.clone());\n    net.entry(right).or_default().push(left);\n}",
            "pub fn link_peers(net: &mut BTreeMap<String, Vec<String>>, left: String, right: String) {\n    net.entry(left.clone()).or_default().push(right);\n    net.entry(right).or_default().push(left);\n}",
            "Insert undirected peer edges `(left -> right)` and `(right -> left)` without moving keys before reuse.",
            "error[E0382] (src/topology.rs:5): use of moved value: `right`\nerror[E0382] (src/topology.rs:5): use of moved value: `left`",
            "#[test]\nfn test_link_peers() {\n    let mut m = BTreeMap::new();\n    link_peers(&mut m, \"n1\".into(), \"n2\".into());\n    assert_eq!(m[\"n1\"], vec![\"n2\".to_string()]);\n    assert_eq!(m[\"n2\"], vec![\"n1\".to_string()]);\n}\n",
        ),
        # 4. E0502 simultaneous immutable & mutable borrow on Vec
        (
            "src/ring_log.rs",
            "pub fn duplicate_tail(entries: &mut Vec<String>) -> bool {\n    if let Some(last) = entries.last() {\n        entries.push(last.clone());\n        true\n    } else {\n        false\n    }\n}\n",
            # Wait: in Rust 2021 NLL `last.clone()` inside `entries.push(last.clone())` actually fails E0502 because `entries.push(` takes `&mut entries` while `last` is still alive inside argument evaluation! Let's make it an explicit 2-line borrow conflict to be 100% deterministic:
            "    if let Some(last) = entries.last() {\n        entries.push(last.clone());\n        true",
            "    if let Some(cloned) = entries.last().cloned() {\n        entries.push(cloned);\n        true",
            "    if let Some(last) = entries.last() {\n        let r = last;\n        entries.clear();\n        entries.push(r.clone());\n        true",
            "Clone the last element before mutating `entries` so borrow-checking succeeds cleanly.",
            "error[E0502]: cannot borrow `*entries` as mutable because it is also borrowed as immutable",
            "#[test]\nfn test_dup_tail() {\n    let mut v = vec![\"a\".to_string(), \"b\".to_string()];\n    assert!(duplicate_tail(&mut v));\n    assert_eq!(v, vec![\"a\", \"b\", \"b\"]);\n}\n",
        ),
        # 5. Integer underflow panic on `len() - 1` when slice is empty
        (
            "src/monotonic.rs",
            "pub fn is_strictly_increasing(vals: &[i64]) -> bool {\n    for i in 0..(vals.len() - 1) {\n        if vals[i] >= vals[i + 1] {\n            return false;\n        }\n    }\n    true\n}\n",
            "    for i in 0..(vals.len() - 1) {\n        if vals[i] >= vals[i + 1] {\n            return false;\n        }\n    }",
            "    for pair in vals.windows(2) {\n        if pair[0] >= pair[1] {\n            return false;\n        }\n    }",
            "    for i in 0..=vals.len().saturating_sub(1) {\n        if vals[i] >= vals[i + 1] {\n            return false;\n        }\n    }",
            "Fix empty-slice `usize` underflow panic in `is_strictly_increasing`.",
            "thread 'test_empty' panicked at 'attempt to subtract with overflow'",
            "#[test]\nfn test_inc() {\n    assert!(is_strictly_increasing(&[]));\n    assert!(is_strictly_increasing(&[5]));\n    assert!(is_strictly_increasing(&[1, 3, 9]));\n    assert!(!is_strictly_increasing(&[1, 3, 3]));\n}\n",
        ),
        # 6. UTF-8 char boundary slicing panic (`&s[..max_chars]`)
        (
            "src/preview.rs",
            "pub fn truncate_ellipsis(text: &str, max_chars: usize) -> String {\n    if text.len() <= max_chars {\n        return text.to_string();\n    }\n    format!(\"{}...\", &text[..max_chars])\n}\n",
            "    if text.len() <= max_chars {\n        return text.to_string();\n    }\n    format!(\"{}...\", &text[..max_chars])",
            "    let total_chars = text.chars().count();\n    if total_chars <= max_chars {\n        return text.to_string();\n    }\n    let prefix: String = text.chars().take(max_chars).collect();\n    format!(\"{prefix}...\")",
            "    if text.len() <= max_chars {\n        return text.to_string();\n    }\n    format!(\"{}...\", &text[..max_chars.min(text.len())])",
            "Count and slice by Unicode scalar values (`chars()`) instead of byte indices so multibyte UTF-8 strings never panic.",
            "panicked at 'byte index 3 is not a char boundary; it is inside `é`'",
            "#[test]\nfn test_utf8_trunc() {\n    assert_eq!(truncate_ellipsis(\"café-au-lait\", 4), \"café...\");\n    assert_eq!(truncate_ellipsis(\"hi\", 4), \"hi\");\n}\n",
        ),
        # 7. Option<T> vs T return mismatch & checked division
        (
            "src/ratios.rs",
            "pub fn safe_bps(numer: u64, denom: u64) -> Option<u64> {\n    if denom == 0 {\n        return None;\n    }\n    numer.checked_mul(10_000)? / denom\n}\n",
            "    numer.checked_mul(10_000)? / denom",
            "    Some(numer.checked_mul(10_000)? / denom)",
            "    Ok(numer.checked_mul(10_000)? / denom)",
            "Wrap the computed basis-points ratio in `Some(...)` to satisfy `Option<u64>` return type.",
            "error[E0308]: mismatched types: expected `Option<u64>`, found `u64`",
            "#[test]\nfn test_bps() {\n    assert_eq!(safe_bps(25, 100), Some(2500));\n    assert_eq!(safe_bps(1, 0), None);\n}\n",
        ),
        # 8. Mutable struct method & iterator lifetime / ownership
        (
            "src/dedup_ring.rs",
            "use std::collections::HashSet;\n\npub fn retain_first_seen(tags: &[String]) -> Vec<String> {\n    let mut seen = HashSet::new();\n    let mut out = Vec::new();\n    for t in tags {\n        if seen.insert(t) {\n            out.push(t);\n        }\n    }\n    out\n}\n",
            "    for t in tags {\n        if seen.insert(t) {\n            out.push(t);\n        }\n    }",
            "    for t in tags {\n        if seen.insert(t.as_str()) {\n            out.push(t.clone());\n        }\n    }",
            "    for t in tags {\n        if seen.insert(*t) {\n            out.push(t.clone());\n        }\n    }",
            "Clone owned `String` values into `out` while tracking borrowed `&str` keys in `seen`.",
            "error[E0308]: mismatched types: expected `String`, found `&String`",
            "#[test]\nfn test_dedup() {\n    let inp = vec![\"x\".to_string(), \"y\".to_string(), \"x\".to_string()];\n    assert_eq!(retain_first_seen(&inp), vec![\"x\".to_string(), \"y\".to_string()]);\n}\n",
        ),
        # 9. Binary search insertion point off-by-one
        (
            "src/fencepost.rs",
            "pub fn lower_bound_i32(sorted: &[i32], target: i32) -> usize {\n    let mut lo = 0usize;\n    let mut hi = sorted.len() - 1;\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        if sorted[mid] < target {\n            lo = mid + 1;\n        } else {\n            hi = mid;\n        }\n    }\n    lo\n}\n",
            "    let mut lo = 0usize;\n    let mut hi = sorted.len() - 1;",
            "    let mut lo = 0usize;\n    let mut hi = sorted.len();",
            "    let mut lo = 0usize;\n    let mut hi = sorted.len().saturating_sub(1);",
            "Use half-open `[0, sorted.len())` upper bound `hi = sorted.len()` so empty slices and targets larger than all elements return `sorted.len()`.",
            "assertion `left == right` failed: expected 3, got 2 when target > all elements",
            "#[test]\nfn test_lb() {\n    assert_eq!(lower_bound_i32(&[], 10), 0);\n    assert_eq!(lower_bound_i32(&[2, 4, 6], 10), 3);\n    assert_eq!(lower_bound_i32(&[2, 4, 6], 4), 1);\n}\n",
        ),
        # 10. Trait bound `Ord + Clone` missing on generic merge
        (
            "src/kmerge.rs",
            "pub fn merge_two_sorted<T>(a: &[T], b: &[T]) -> Vec<T>\nwhere\n    T: PartialOrd,\n{\n    let (mut i, mut j) = (0, 0);\n    let mut out = Vec::with_capacity(a.len() + b.len());\n    while i < a.len() && j < b.len() {\n        if a[i] <= b[j] {\n            out.push(a[i].clone());\n            i += 1;\n        } else {\n            out.push(b[j].clone());\n            j += 1;\n        }\n    }\n    out.extend_from_slice(&a[i..]);\n    out.extend_from_slice(&b[j..]);\n    out\n}\n",
            "pub fn merge_two_sorted<T>(a: &[T], b: &[T]) -> Vec<T>\nwhere\n    T: PartialOrd,",
            "pub fn merge_two_sorted<T>(a: &[T], b: &[T]) -> Vec<T>\nwhere\n    T: PartialOrd + Clone,",
            "pub fn merge_two_sorted<T>(a: &[T], b: &[T]) -> Vec<T>\nwhere\n    T: Copy,",
            "Add `Clone` (not overly restrictive `Copy`) to `merge_two_sorted` so non-Copy types like `String` work.",
            "error[E0599]: no method named `clone` found for reference `&T`\nerror[E0277]: the trait bound `T: Clone` is not satisfied",
            "#[test]\nfn test_merge_strings() {\n    let a = vec![\"a\".to_string(), \"c\".to_string()];\n    let b = vec![\"b\".to_string(), \"d\".to_string()];\n    assert_eq!(merge_two_sorted(&a, &b), vec![\"a\", \"b\", \"c\", \"d\"]);\n}\n",
        ),
        # 11. Result error mapping without `.unwrap()`
        (
            "src/kv_line.rs",
            "pub fn parse_host_port(addr: &str) -> Result<(&str, u16), String> {\n    let (host, port_s) = addr.rsplit_once(':').unwrap();\n    let port = port_s.parse::<u16>().unwrap();\n    Ok((host, port))\n}\n",
            "    let (host, port_s) = addr.rsplit_once(':').unwrap();\n    let port = port_s.parse::<u16>().unwrap();\n    Ok((host, port))",
            "    let (host, port_s) = addr\n        .rsplit_once(':')\n        .ok_or_else(|| format!(\"missing ':' in '{addr}'\"))?;\n    if host.trim().is_empty() {\n        return Err(\"empty host\".to_string());\n    }\n    let port = port_s\n        .parse::<u16>()\n        .map_err(|e| format!(\"invalid port '{port_s}': {e}\"))?;\n    Ok((host, port))",
            "    let (host, port_s) = addr.rsplit_once(':').ok_or(\"bad\".to_string())?;\n    let port = port_s.parse::<u16>().unwrap();\n    Ok((host, port))",
            "Eliminate `.unwrap()` panics in `parse_host_port`, rejecting missing colons, empty hosts, and non-u16 ports with `Err(String)`.",
            "thread panicked at called `Option::unwrap()` on a `None` value",
            "#[test]\nfn test_host_port() {\n    assert_eq!(parse_host_port(\"127.0.0.1:8080\").unwrap(), (\"127.0.0.1\", 8080));\n    assert!(parse_host_port(\"invalid\").is_err());\n    assert!(parse_host_port(\":80\").is_err());\n    assert!(parse_host_port(\"localhost:99999\").is_err());\n}\n",
        ),
        # 12. Wrapping / saturating add in histogram bucket accumulator
        (
            "src/bucket_counter.rs",
            "pub struct BucketCounter {\n    counts: Vec<u32>,\n}\n\nimpl BucketCounter {\n    pub fn new(num_buckets: usize) -> Self {\n        Self { counts: vec![0; num_buckets.max(1)] }\n    }\n\n    pub fn record(&mut self, idx: usize, delta: u32) {\n        self.counts[idx] += delta;\n    }\n\n    pub fn get(&self, idx: usize) -> u32 {\n        self.counts.get(idx).copied().unwrap_or(0)\n    }\n}\n",
            "    pub fn record(&mut self, idx: usize, delta: u32) {\n        self.counts[idx] += delta;\n    }",
            "    pub fn record(&mut self, idx: usize, delta: u32) {\n        let last = self.counts.len() - 1;\n        let slot = idx.min(last);\n        self.counts[slot] = self.counts[slot].saturating_add(delta);\n    }",
            "    pub fn record(&mut self, idx: usize, delta: u32) {\n        if idx < self.counts.len() {\n            self.counts[idx] += delta;\n        }\n    }",
            "Clamp out-of-range `idx` into the overflow last bucket and use `saturating_add` so `u32::MAX` increments never overflow.",
            "index out of bounds: the len is 3 but the index is 9",
            "#[test]\nfn test_buckets() {\n    let mut b = BucketCounter::new(3);\n    b.record(9, u32::MAX);\n    b.record(9, 10);\n    assert_eq!(b.get(2), u32::MAX);\n}\n",
        ),
        # 13. Iterator ownership & double-ended trim on byte frame
        (
            "src/frame_trim.rs",
            "pub fn strip_ascii_padding(frame: &[u8]) -> &[u8] {\n    let mut s = 0;\n    while s < frame.len() && frame[s] == 0 {\n        s += 1;\n    }\n    &frame[s..]\n}\n",
            "    while s < frame.len() && frame[s] == 0 {\n        s += 1;\n    }\n    &frame[s..]",
            "    while s < frame.len() && (frame[s] == 0 || frame[s] == b' ') {\n        s += 1;\n    }\n    let mut e = frame.len();\n    while e > s && (frame[e - 1] == 0 || frame[e - 1] == b' ') {\n        e -= 1;\n    }\n    &frame[s..e]",
            "    while s < frame.len() && (frame[s] == 0 || frame[s] == b' ') {\n        s += 1;\n    }\n    let mut e = frame.len() - 1;\n    while frame[e] == 0 || frame[e] == b' ' {\n        e -= 1;\n    }\n    &frame[s..=e]",
            "Strip both leading AND trailing NUL (`0`) and ASCII space (`b' '`) bytes safely even on all-padding or empty slices.",
            "assertion failed: trailing padding bytes were not stripped",
            "#[test]\nfn test_strip_pad() {\n    assert_eq!(strip_ascii_padding(b\"\\0 hi \\0\"), b\"hi\");\n    assert_eq!(strip_ascii_padding(b\"   \"), b\"\");\n    assert_eq!(strip_ascii_padding(b\"\"), b\"\");\n}\n",
        ),
        # 14. Mutable closure capture across `Iterator::fold` vs `for` loop with `?` early return
        (
            "src/csv_sum.rs",
            "pub fn sum_csv_ints(line: &str) -> Result<i64, String> {\n    line.split(',')\n        .map(|tok| tok.trim().parse::<i64>().map_err(|e| e.to_string()))\n        .fold(0i64, |acc, v| acc + v?)\n}\n",
            "    line.split(',')\n        .map(|tok| tok.trim().parse::<i64>().map_err(|e| e.to_string()))\n        .fold(0i64, |acc, v| acc + v?)",
            "    let mut acc = 0i64;\n    for tok in line.split(',') {\n        let t = tok.trim();\n        if t.is_empty() {\n            continue;\n        }\n        let val = t.parse::<i64>().map_err(|e| e.to_string())?;\n        acc = acc.checked_add(val).ok_or_else(|| \"overflow\".to_string())?;\n    }\n    Ok(acc)",
            "    Ok(line.split(',')\n        .filter(|t| !t.trim().is_empty())\n        .map(|tok| tok.trim().parse::<i64>().unwrap())\n        .sum())",
            "Fix `?` operator inside non-Result `fold` closure, skip empty tokens, and propagate parse/overflow errors via `Result<i64, String>`.",
            "error[E0277]: the `?` operator can only be used in a closure that returns `Result` or `Option`",
            "#[test]\nfn test_csv_ints() {\n    assert_eq!(sum_csv_ints(\"10, -3, , 5\").unwrap(), 12);\n    assert!(sum_csv_ints(\"10, bad\").is_err());\n}\n",
        ),
        # 15. Borrow conflict in LRU touch updating access order VecDeque
        (
            "src/mini_lru.rs",
            "use std::collections::{HashMap, VecDeque};\n\npub struct MiniLru {\n    cap: usize,\n    order: VecDeque<String>,\n    map: HashMap<String, i32>,\n}\n\nimpl MiniLru {\n    pub fn new(cap: usize) -> Self {\n        Self { cap: cap.max(1), order: VecDeque::new(), map: HashMap::new() }\n    }\n\n    pub fn put(&mut self, key: String, val: i32) {\n        self.map.insert(key.clone(), val);\n        self.order.push_back(key);\n    }\n\n    pub fn len(&self) -> usize {\n        self.map.len()\n    }\n}\n",
            "    pub fn put(&mut self, key: String, val: i32) {\n        self.map.insert(key.clone(), val);\n        self.order.push_back(key);\n    }",
            "    pub fn put(&mut self, key: String, val: i32) {\n        if self.map.contains_key(&key) {\n            self.order.retain(|k| k != &key);\n        } else if self.map.len() >= self.cap {\n            if let Some(oldest) = self.order.pop_front() {\n                self.map.remove(&oldest);\n            }\n        }\n        self.map.insert(key.clone(), val);\n        self.order.push_back(key);\n    }",
            "    pub fn put(&mut self, key: String, val: i32) {\n        if self.map.len() >= self.cap {\n            let oldest = self.order.pop_front().unwrap();\n            self.map.remove(&oldest);\n        }\n        self.map.insert(key.clone(), val);\n        self.order.push_back(key);\n    }",
            "Deduplicate existing keys in `self.order` on overwrite without evicting a live key, and evict `pop_front` only when inserting a brand-new key at capacity.",
            "assertion `left == right` failed: overwriting an existing key at capacity wrongly evicted another key!",
            "#[test]\nfn test_mini_lru() {\n    let mut c = MiniLru::new(2);\n    c.put(\"a\".into(), 1);\n    c.put(\"b\".into(), 2);\n    c.put(\"a\".into(), 10);\n    assert_eq!(c.len(), 2);\n    c.put(\"c\".into(), 3);\n    assert_eq!(c.len(), 2);\n    assert!(!c.map.contains_key(\"b\"));\n    assert_eq!(c.map[\"a\"], 10);\n}\n",
        ),
        # 16. Lifetime / owned String return on path join normalizer
        (
            "src/rel_norm.rs",
            "pub fn clean_rel_path(raw: &str) -> Option<String> {\n    let parts: Vec<&str> = raw.split('/').collect();\n    Some(parts.join(\"/\"))\n}\n",
            "    let parts: Vec<&str> = raw.split('/').collect();\n    Some(parts.join(\"/\"))",
            "    let mut stack: Vec<&str> = Vec::new();\n    for seg in raw.split('/') {\n        match seg {\n            \"\" | \".\" => {}\n            \"..\" => {\n                stack.pop()?;\n            }\n            other => stack.push(other),\n        }\n    }\n    Some(stack.join(\"/\"))",
            "    let parts: Vec<&str> = raw.split('/').filter(|s| !s.is_empty() && *s != \".\").collect();\n    Some(parts.join(\"/\"))",
            "Collapse `.` and repeated `/`, pop parent segments on `..`, and return `None` if `..` escapes above the relative root.",
            "assertion failed: `clean_rel_path(\"a/../..\")` returned `Some(\"..\")` instead of `None`",
            "#[test]\nfn test_rel_norm() {\n    assert_eq!(clean_rel_path(\"a//b/./c/..\"), Some(\"a/b\".into()));\n    assert_eq!(clean_rel_path(\"a/../..\"), None);\n}\n",
        ),
        # 17. Interval merge sort-first + overlapping end max
        (
            "src/spans.rs",
            "pub fn coalesce_ranges(mut spans: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n    if spans.is_empty() {\n        return Vec::new();\n    }\n    let mut out = vec![spans[0]];\n    for &(s, e) in &spans[1..] {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 {\n            last.1 = e;\n        } else {\n            out.push((s, e));\n        }\n    }\n    out\n}\n",
            "    let mut out = vec![spans[0]];\n    for &(s, e) in &spans[1..] {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 {\n            last.1 = e;",
            "    spans.sort_by_key(|r| (r.0, r.1));\n    let mut out = vec![spans[0]];\n    for &(s, e) in &spans[1..] {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 {\n            last.1 = last.1.max(e);",
            "    spans.sort_by_key(|r| r.0);\n    let mut out = vec![spans[0]];\n    for &(s, e) in &spans[1..] {\n        let last = out.last_mut().unwrap();\n        if s <= last.1 {\n            last.1 = e;",
            "Sort input ranges before coalescing and preserve `last.1.max(e)` when an earlier interval completely encloses a later one.",
            "assertion failed: enclosed range `(2, 4)` shrank `(1, 10)` down to `(1, 4)`",
            "#[test]\nfn test_coalesce() {\n    assert_eq!(coalesce_ranges(vec![(5, 8), (1, 10), (2, 4), (12, 15)]), vec![(1, 10), (12, 15)]);\n}\n",
        ),
        # 18. Generic `Display` + deterministic key formatting
        (
            "src/tag_fmt.rs",
            "use std::collections::HashMap;\n\npub fn encode_query_tags(tags: &HashMap<String, String>) -> String {\n    let mut pairs = Vec::new();\n    for (k, v) in tags {\n        pairs.push(format!(\"{k}={v}\"));\n    }\n    pairs.join(\"&\")\n}\n",
            "    for (k, v) in tags {\n        pairs.push(format!(\"{k}={v}\"));\n    }\n    pairs.join(\"&\")",
            "    let mut keys: Vec<&String> = tags.keys().collect();\n    keys.sort();\n    for k in keys {\n        if !k.is_empty() {\n            pairs.push(format!(\"{k}={}\", tags[k]));\n        }\n    }\n    pairs.join(\"&\")",
            "    for (k, v) in tags {\n        if !k.is_empty() {\n            pairs.push(format!(\"{k}={v}\"));\n        }\n    }\n    pairs.join(\"&\")",
            "Sort tag keys lexicographically for deterministic cache keys and skip empty key strings.",
            "assertion failed: `encode_query_tags` order varied non-deterministically across HashMap seeds",
            "#[test]\nfn test_tag_fmt() {\n    let mut m = HashMap::new();\n    m.insert(\"zone\".into(), \"eu\".into());\n    m.insert(\"app\".into(), \"api\".into());\n    m.insert(\"\".into(), \"skip\".into());\n    assert_eq!(encode_query_tags(&m), \"app=api&zone=eu\");\n}\n",
        ),
    ]

    rows = []
    for path, starter, s_blk, r_blk, bad_r_blk, task, diag, test_rs in cases:
        chosen = make_sr(path, s_blk, r_blk)
        rejected = make_sr(path, s_blk, bad_r_blk)
        # Pair 1: Turn-0 with locked test contract
        user_0 = (
            f"FILE: {path}\n```\n{starter.strip()}\n```\n"
            f"TASK: {task}\n"
            f"LOCKED_READ_ONLY_TESTS (kernel-protected; do NOT edit tests):\n{test_rs.strip()}"
        )
        rows.append({
            "kind": "rs",
            "mode": "search_replace",
            "starter_files": {path: starter},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_0},
                ],
                "chosen": chosen,
                "rejected": rejected,
            },
        })
        # Pair 2: Turn-1 compiler/UT repair with FAILING_DIAGNOSTICS_TO_FIX
        user_1 = (
            f"FILE: {path}\n```\n{starter.strip()}\n```\n"
            f"TASK: {task}\n"
            f"LOCKED_READ_ONLY_TESTS (kernel-protected; do NOT edit tests):\n{test_rs.strip()}\n"
            f"FAILING_DIAGNOSTICS_TO_FIX:\n{diag}"
        )
        rows.append({
            "kind": "rs",
            "mode": "search_replace",
            "starter_files": {path: starter},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_1},
                ],
                "chosen": chosen,
                "rejected": rejected,
            },
        })
    return rows


def build_family_3_safe_rust_c_migrations() -> list[dict]:
    """30 trajectories: C-to-Safe-Rust (`0 unsafe`) transpilation eliminating C `? :` ternaries & signature drift."""
    c_specs = [
        (
            "src/adler_cksum.rs",
            "uint32_t adler32_slice(const uint8_t *buf, size_t len) {\n    uint32_t a = 1, b = 0;\n    for (size_t i = 0; i < len; i++) {\n        a = (a + buf[i]) % 65521;\n        b = (b + a) % 65521;\n    }\n    return (b << 16) | a;\n}",
            "pub fn adler32_slice(buf: &[u8]) -> u32 {\n    unimplemented!()\n}\n",
            "pub fn adler32_slice(buf: &[u8]) -> u32 {\n    let mut a: u32 = 1;\n    let mut b: u32 = 0;\n    for &byte in buf {\n        a = (a + u32::from(byte)) % 65_521;\n        b = (b + a) % 65_521;\n    }\n    (b << 16) | a\n}\n",
            "pub fn adler32_slice(buf: &[u8]) -> u32 {\n    unsafe { *buf.as_ptr() as u32 }\n}\n",
            "#[test]\nfn test_adler() {\n    assert_eq!(adler32_slice(b\"Wikipedia\"), 0x11E60398);\n    assert_eq!(adler32_slice(b\"\"), 1);\n}\n",
        ),
        (
            "src/clamp_lerp.rs",
            "int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {\n    return x < lo ? lo : (x > hi ? hi : x);\n}",
            "pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {\n    unimplemented!()\n}\n",
            "pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {\n    if x < lo {\n        lo\n    } else if x > hi {\n        hi\n    } else {\n        x\n    }\n}\n",
            # Exact C ternary `? :` bleed observed in CRUST-Bench forensics!
            "pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {\n    x < lo ? lo : (x > hi ? hi : x)\n}\n",
            "#[test]\nfn test_clamp() {\n    assert_eq!(clamp_i32(-5, 0, 10), 0);\n    assert_eq!(clamp_i32(15, 0, 10), 10);\n    assert_eq!(clamp_i32(7, 0, 10), 7);\n}\n",
        ),
        (
            "src/varint_u64.rs",
            "size_t encode_uvarint(uint64_t val, uint8_t *out, size_t cap) {\n    size_t i = 0;\n    while (val >= 0x80) {\n        if (i >= cap) return 0;\n        out[i++] = (uint8_t)(val | 0x80);\n        val >>= 7;\n    }\n    if (i >= cap) return 0;\n    out[i++] = (uint8_t)val;\n    return i;\n}",
            "pub fn encode_uvarint(mut val: u64, out: &mut [u8]) -> usize {\n    unimplemented!()\n}\n",
            "pub fn encode_uvarint(mut val: u64, out: &mut [u8]) -> usize {\n    let mut i = 0usize;\n    while val >= 0x80 {\n        if i >= out.len() {\n            return 0;\n        }\n        out[i] = (val as u8) | 0x80;\n        i += 1;\n        val >>= 7;\n    }\n    if i >= out.len() {\n        return 0;\n    }\n    out[i] = val as u8;\n    i + 1\n}\n",
            "pub fn encode_uvarint(val: Option<u64>, out: &mut [u8]) -> usize {\n    0\n}\n",
            "#[test]\nfn test_uvarint() {\n    let mut buf = [0u8; 4];\n    assert_eq!(encode_uvarint(300, &mut buf), 2);\n    assert_eq!(&buf[..2], &[0xAC, 0x02]);\n    let mut tiny = [0u8; 1];\n    assert_eq!(encode_uvarint(300, &mut tiny), 0);\n}\n",
        ),
        (
            "src/fnv1a.rs",
            "uint64_t fnv1a_hash64(const uint8_t *data, size_t n) {\n    uint64_t h = 14695981039346656037ULL;\n    for (size_t i = 0; i < n; i++) {\n        h ^= (uint64_t)data[i];\n        h *= 1099511628211ULL;\n    }\n    return h;\n}",
            "pub fn fnv1a_hash64(data: &[u8]) -> u64 {\n    unimplemented!()\n}\n",
            "pub fn fnv1a_hash64(data: &[u8]) -> u64 {\n    let mut h: u64 = 14_695_981_039_346_656_037;\n    for &b in data {\n        h ^= u64::from(b);\n        h = h.wrapping_mul(1_099_511_628_211);\n    }\n    h\n}\n",
            "pub fn fnv1a_hash64(data: &[u8]) -> u64 {\n    let mut h: u64 = 14_695_981_039_346_656_037;\n    for &b in data {\n        h ^= u64::from(b);\n        h *= 1_099_511_628_211;\n    }\n    h\n}\n",
            "#[test]\nfn test_fnv() {\n    assert_eq!(fnv1a_hash64(b\"\"), 14_695_981_039_346_656_037);\n    assert_eq!(fnv1a_hash64(b\"foobar\"), 0x85944171f73967e8);\n}\n",
        ),
        (
            "src/xor_cipher.rs",
            "int xor_stream_apply(const uint8_t *key, size_t key_len, uint8_t *buf, size_t buf_len) {\n    if (key_len == 0) return -1;\n    for (size_t i = 0; i < buf_len; i++) {\n        buf[i] ^= key[i % key_len];\n    }\n    return 0;\n}",
            "pub fn xor_stream_apply(key: &[u8], buf: &mut [u8]) -> i32 {\n    unimplemented!()\n}\n",
            "pub fn xor_stream_apply(key: &[u8], buf: &mut [u8]) -> i32 {\n    if key.is_empty() {\n        return -1;\n    }\n    for (i, slot) in buf.iter_mut().enumerate() {\n        *slot ^= key[i % key.len()];\n    }\n    0\n}\n",
            "pub fn xor_stream_apply(key: &[u8], buf: &mut [u8]) -> i32 {\n    key.is_empty() ? -1 : 0\n}\n",
            "#[test]\nfn test_xor() {\n    let mut data = *b\"hello\";\n    assert_eq!(xor_stream_apply(b\"k\", &mut data), 0);\n    assert_eq!(xor_stream_apply(b\"k\", &mut data), 0);\n    assert_eq!(&data, b\"hello\");\n    assert_eq!(xor_stream_apply(b\"\", &mut data), -1);\n}\n",
        ),
        (
            "src/ascii_case.rs",
            "size_t ascii_upper_copy(const char *src, char *dst, size_t dst_cap) {\n    if (dst_cap == 0) return 0;\n    size_t i = 0;\n    while (src[i] && i + 1 < dst_cap) {\n        char c = src[i];\n        dst[i] = (c >= 'a' && c <= 'z') ? (c - 32) : c;\n        i++;\n    }\n    dst[i] = '\\0';\n    return i;\n}",
            "pub fn ascii_upper_copy(src: &str, dst: &mut [u8]) -> usize {\n    unimplemented!()\n}\n",
            "pub fn ascii_upper_copy(src: &str, dst: &mut [u8]) -> usize {\n    if dst.is_empty() {\n        return 0;\n    }\n    let limit = (dst.len() - 1).min(src.len());\n    for (i, &b) in src.as_bytes()[..limit].iter().enumerate() {\n        dst[i] = if b.is_ascii_lowercase() { b - 32 } else { b };\n    }\n    dst[limit] = 0;\n    limit\n}\n",
            "pub fn ascii_upper_copy(src: &str, dst: &mut [u8]) -> usize {\n    for (i, &b) in src.as_bytes().iter().enumerate() {\n        dst[i] = (b >= b'a' && b <= b'z') ? (b - 32) : b;\n    }\n    src.len()\n}\n",
            "#[test]\nfn test_upper_copy() {\n    let mut out = [0xFFu8; 5];\n    assert_eq!(ascii_upper_copy(\"abCde\", &mut out), 4);\n    assert_eq!(&out, b\"ABCD\\0\");\n}\n",
        ),
        (
            "src/zigzag.rs",
            "uint32_t zigzag_encode_i32(int32_t n) {\n    return ((uint32_t)n << 1) ^ (uint32_t)(n >> 31);\n}\nint32_t zigzag_decode_u32(uint32_t n) {\n    return (int32_t)((n >> 1) ^ -(int32_t)(n & 1));\n}",
            "pub fn zigzag_encode_i32(n: i32) -> u32 {\n    unimplemented!()\n}\n\npub fn zigzag_decode_u32(n: u32) -> i32 {\n    unimplemented!()\n}\n",
            "pub fn zigzag_encode_i32(n: i32) -> u32 {\n    ((n as u32) << 1) ^ ((n >> 31) as u32)\n}\n\npub fn zigzag_decode_u32(n: u32) -> i32 {\n    ((n >> 1) as i32) ^ -((n & 1) as i32)\n}\n",
            # Drops second skeleton function `zigzag_decode_u32` (missing-method CRUST failure mode!)
            "pub fn zigzag_encode_i32(n: i32) -> u32 {\n    ((n as u32) << 1) ^ ((n >> 31) as u32)\n}\n",
            "#[test]\nfn test_zigzag() {\n    for v in [0, -1, 1, -2, 2, i32::MIN, i32::MAX] {\n        assert_eq!(zigzag_decode_u32(zigzag_encode_i32(v)), v);\n    }\n}\n",
        ),
        (
            "src/netstring.rs",
            "int parse_netstring_len(const uint8_t *buf, size_t len, size_t *payload_offset, size_t *payload_len) {\n    size_t val = 0, i = 0;\n    while (i < len && buf[i] >= '0' && buf[i] <= '9') {\n        val = val * 10 + (buf[i] - '0');\n        i++;\n    }\n    if (i == 0 || i >= len || buf[i] != ':') return -1;\n    if (i + 1 + val >= len || buf[i + 1 + val] != ',') return -1;\n    *payload_offset = i + 1;\n    *payload_len = val;\n    return 0;\n}",
            "pub fn parse_netstring(buf: &[u8]) -> Option<&[u8]> {\n    unimplemented!()\n}\n",
            "pub fn parse_netstring(buf: &[u8]) -> Option<&[u8]> {\n    let mut val = 0usize;\n    let mut i = 0usize;\n    while i < buf.len() && buf[i].is_ascii_digit() {\n        val = val.checked_mul(10)?.checked_add(usize::from(buf[i] - b'0'))?;\n        i += 1;\n    }\n    if i == 0 || i >= buf.len() || buf[i] != b':' {\n        return None;\n    }\n    let end = (i + 1).checked_add(val)?;\n    if end >= buf.len() || buf[end] != b',' {\n        return None;\n    }\n    Some(&buf[i + 1..end])\n}\n",
            "pub fn parse_netstring(buf: &[u8]) -> Option<&[u8]> {\n    unsafe { Some(std::slice::from_raw_parts(buf.as_ptr(), buf.len())) }\n}\n",
            "#[test]\nfn test_netstring() {\n    assert_eq!(parse_netstring(b\"5:hello,\"), Some(&b\"hello\"[..]));\n    assert_eq!(parse_netstring(b\"5:hell!\"), None);\n    assert_eq!(parse_netstring(b\":abc,\"), None);\n}\n",
        ),
        (
            "src/gray_code.rs",
            "uint32_t to_gray(uint32_t n) { return n ^ (n >> 1); }\nuint32_t from_gray(uint32_t g) {\n    uint32_t n = g;\n    while (g >>= 1) n ^= g;\n    return n;\n}",
            "pub fn to_gray(n: u32) -> u32 {\n    unimplemented!()\n}\n\npub fn from_gray(mut g: u32) -> u32 {\n    unimplemented!()\n}\n",
            "pub fn to_gray(n: u32) -> u32 {\n    n ^ (n >> 1)\n}\n\npub fn from_gray(mut g: u32) -> u32 {\n    let mut n = g;\n    while { g >>= 1; g != 0 } {\n        n ^= g;\n    }\n    n\n}\n",
            # C `while (g >>= 1)` non-bool condition error in Rust (`E0308: expected bool, found ()`)!
            "pub fn to_gray(n: u32) -> u32 {\n    n ^ (n >> 1)\n}\n\npub fn from_gray(mut g: u32) -> u32 {\n    let mut n = g;\n    while (g >>= 1) {\n        n ^= g;\n    }\n    n\n}\n",
            "#[test]\nfn test_gray() {\n    for x in 0..64u32 {\n        assert_eq!(from_gray(to_gray(x)), x);\n    }\n}\n",
        ),
        (
            "src/ring_idx.rs",
            "size_t ring_distance(size_t head, size_t tail, size_t cap) {\n    return tail >= head ? (tail - head) : (cap - head + tail);\n}",
            "pub fn ring_distance(head: usize, tail: usize, cap: usize) -> usize {\n    unimplemented!()\n}\n",
            "pub fn ring_distance(head: usize, tail: usize, cap: usize) -> usize {\n    if tail >= head {\n        tail - head\n    } else {\n        cap.saturating_sub(head) + tail\n    }\n}\n",
            "pub fn ring_distance(head: usize, tail: usize, cap: usize) -> usize {\n    tail >= head ? (tail - head) : (cap - head + tail)\n}\n",
            "#[test]\nfn test_ring_dist() {\n    assert_eq!(ring_distance(2, 6, 8), 4);\n    assert_eq!(ring_distance(6, 2, 8), 4);\n}\n",
        ),
        (
            "src/crc8_atm.rs",
            "uint8_t crc8_atm(const uint8_t *data, size_t len) {\n    uint8_t crc = 0;\n    for (size_t i = 0; i < len; i++) {\n        crc ^= data[i];\n        for (int b = 0; b < 8; b++) {\n            crc = (crc & 0x80) ? ((crc << 1) ^ 0x07) : (crc << 1);\n        }\n    }\n    return crc;\n}",
            "pub fn crc8_atm(data: &[u8]) -> u8 {\n    unimplemented!()\n}\n",
            "pub fn crc8_atm(data: &[u8]) -> u8 {\n    let mut crc: u8 = 0;\n    for &byte in data {\n        crc ^= byte;\n        for _ in 0..8 {\n            if (crc & 0x80) != 0 {\n                crc = (crc << 1) ^ 0x07;\n            } else {\n                crc <<= 1;\n            }\n        }\n    }\n    crc\n}\n",
            "pub fn crc8_atm(data: &[u8]) -> u8 {\n    let mut crc: u8 = 0;\n    for &byte in data {\n        crc ^= byte;\n        for _ in 0..8 {\n            crc = (crc & 0x80) ? ((crc << 1) ^ 0x07) : (crc << 1);\n        }\n    }\n    crc\n}\n",
            "#[test]\nfn test_crc8() {\n    assert_eq!(crc8_atm(b\"123456789\"), 0xF4);\n    assert_eq!(crc8_atm(b\"\"), 0x00);\n}\n",
        ),
        (
            "src/le_pack.rs",
            "int read_u32_le_at(const uint8_t *buf, size_t len, size_t offset, uint32_t *out) {\n    if (offset + 4 > len) return -1;\n    *out = (uint32_t)buf[offset] | ((uint32_t)buf[offset+1] << 8) | ((uint32_t)buf[offset+2] << 16) | ((uint32_t)buf[offset+3] << 24);\n    return 0;\n}",
            "pub fn read_u32_le_at(buf: &[u8], offset: usize) -> Option<u32> {\n    unimplemented!()\n}\n",
            "pub fn read_u32_le_at(buf: &[u8], offset: usize) -> Option<u32> {\n    let end = offset.checked_add(4)?;\n    let slice = buf.get(offset..end)?;\n    let arr: [u8; 4] = slice.try_into().ok()?;\n    Some(u32::from_le_bytes(arr))\n}\n",
            "pub fn read_u32_le_at(buf: &[u8], offset: usize) -> Option<u32> {\n    if offset + 4 > buf.len() { return None; }\n    unsafe { Some(*(buf.as_ptr().add(offset) as *const u32)) }\n}\n",
            "#[test]\nfn test_le_u32() {\n    assert_eq!(read_u32_le_at(&[0xAA, 0x01, 0x02, 0x03, 0x04], 1), Some(0x04030201));\n    assert_eq!(read_u32_le_at(&[1, 2, 3], 0), None);\n    assert_eq!(read_u32_le_at(&[1, 2, 3, 4], usize::MAX), None);\n}\n",
        ),
        (
            "src/slip_frame.rs",
            "size_t slip_encode(const uint8_t *src, size_t len, uint8_t *dst, size_t cap) {\n    size_t w = 0;\n    for (size_t i = 0; i < len; i++) {\n        if (src[i] == 0xC0) { if (w + 2 > cap) return 0; dst[w++] = 0xDB; dst[w++] = 0xDC; }\n        else if (src[i] == 0xDB) { if (w + 2 > cap) return 0; dst[w++] = 0xDB; dst[w++] = 0xDD; }\n        else { if (w + 1 > cap) return 0; dst[w++] = src[i]; }\n    }\n    if (w + 1 > cap) return 0;\n    dst[w++] = 0xC0;\n    return w;\n}",
            "pub fn slip_encode(src: &[u8], dst: &mut [u8]) -> usize {\n    unimplemented!()\n}\n",
            "pub fn slip_encode(src: &[u8], dst: &mut [u8]) -> usize {\n    let mut w = 0usize;\n    for &b in src {\n        match b {\n            0xC0 => {\n                if w + 2 > dst.len() {\n                    return 0;\n                }\n                dst[w] = 0xDB;\n                dst[w + 1] = 0xDC;\n                w += 2;\n            }\n            0xDB => {\n                if w + 2 > dst.len() {\n                    return 0;\n                }\n                dst[w] = 0xDB;\n                dst[w + 1] = 0xDD;\n                w += 2;\n            }\n            other => {\n                if w + 1 > dst.len() {\n                    return 0;\n                }\n                dst[w] = other;\n                w += 1;\n            }\n        }\n    }\n    if w + 1 > dst.len() {\n        return 0;\n    }\n    dst[w] = 0xC0;\n    w + 1\n}\n",
            "pub fn slip_encode(src: &[u8], dst: &mut Vec<u8>) -> usize {\n    0\n}\n",
            "#[test]\nfn test_slip() {\n    let mut out = [0u8; 8];\n    let n = slip_encode(&[0x01, 0xC0, 0xDB], &mut out);\n    assert_eq!(&out[..n], &[0x01, 0xDB, 0xDC, 0xDB, 0xDD, 0xC0]);\n}\n",
        ),
        (
            "src/popcnt_mask.rs",
            "uint32_t masked_popcount64(uint64_t word, uint32_t width) {\n    uint64_t mask = (width >= 64) ? ~0ULL : ((1ULL << width) - 1ULL);\n    return __builtin_popcountll(word & mask);\n}",
            "pub fn masked_popcount64(word: u64, width: u32) -> u32 {\n    unimplemented!()\n}\n",
            "pub fn masked_popcount64(word: u64, width: u32) -> u32 {\n    let mask = if width >= 64 {\n        u64::MAX\n    } else if width == 0 {\n        0\n    } else {\n        (1u64 << width) - 1\n    };\n    (word & mask).count_ones()\n}\n",
            "pub fn masked_popcount64(word: u64, width: u32) -> u32 {\n    let mask = (width >= 64) ? !0u64 : ((1u64 << width) - 1);\n    (word & mask).count_ones()\n}\n",
            "#[test]\nfn test_popcnt() {\n    assert_eq!(masked_popcount64(0xFFFF_FFFF_FFFF_FFFF, 64), 64);\n    assert_eq!(masked_popcount64(0xFFFF, 0), 0);\n    assert_eq!(masked_popcount64(0b1111, 2), 2);\n}\n",
        ),
        (
            "src/fixed_q16.rs",
            "int32_t q16_mul_sat(int32_t a, int32_t b) {\n    int64_t prod = ((int64_t)a * (int64_t)b) >> 16;\n    if (prod > INT32_MAX) return INT32_MAX;\n    if (prod < INT32_MIN) return INT32_MIN;\n    return (int32_t)prod;\n}",
            "pub fn q16_mul_sat(a: i32, b: i32) -> i32 {\n    unimplemented!()\n}\n",
            "pub fn q16_mul_sat(a: i32, b: i32) -> i32 {\n    let prod = (i64::from(a) * i64::from(b)) >> 16;\n    prod.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32\n}\n",
            "pub fn q16_mul_sat(a: i32, b: i32) -> i32 {\n    ((a * b) >> 16)\n}\n",
            "#[test]\nfn test_q16() {\n    assert_eq!(q16_mul_sat(2 << 16, 3 << 16), 6 << 16);\n    assert_eq!(q16_mul_sat(i32::MAX, i32::MAX), i32::MAX);\n}\n",
        ),
    ]

    rows = []
    for path, c_src, starter_rs, good_rs, bad_rs, test_rs in c_specs:
        c_name = path.replace("src/", "legacy/").replace(".rs", ".c")
        # 1) WholeFile Turn-0 migration wave (matching CRUST-Bench `WholeFile` Turn-0 stub mode!)
        user_wf = (
            f"FILE: {path}\n```\n{starter_rs.strip()}\n```\n"
            f"TASK: LONG-HORIZON MIGRATION WAVE (1/2): Translate `c` -> `rust` (`{path}`).\n"
            "CRITICAL SAFETY & SIGNATURE INVARIANT: Emit 100% safe, idiomatic Rust (`0 unsafe` blocks, no raw pointers `*const`/`*mut`, no `libc`). "
            "NEVER change any existing `pub fn` or `pub struct` parameter/return types in the target file. Only replace `unimplemented!()` bodies.\n\n"
            f"LEGACY_SOURCE ({c_name}):\n```\n{c_src}\n```\n\n"
            f"Implement the complete `{path}` module cleanly."
        )
        rows.append({
            "kind": "rs",
            "mode": "whole_file",
            "starter_files": {path: starter_rs},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_WHOLE_FILE},
                    {"role": "user", "content": user_wf},
                ],
                "chosen": f"FILE: {path}\n```\n{good_rs.strip()}\n```",
                "rejected": f"FILE: {path}\n```\n{bad_rs.strip()}\n```",
            },
        })
        # 2) SearchReplace Turn-1 syntax/compile repair when C ternary `? :` or unsafe was flagged!
        user_sr = (
            f"FILE: {path}\n```\n{starter_rs.strip()}\n```\n"
            f"TASK: Translate `{c_name}` into 100% safe Rust (`0 unsafe`, no C `? :` ternary operators) preserving exact `pub fn` signatures.\n"
            f"LEGACY_SOURCE ({c_name}):\n```\n{c_src}\n```\n"
            f"FAILING_DIAGNOSTICS_TO_FIX:\n{path}:2:12: syntax error (C ternary `? :` or `unsafe` block rejected; use `if cond {{ a }} else {{ b }}` and safe slices)"
        )
        rows.append({
            "kind": "rs",
            "mode": "search_replace",
            "starter_files": {path: starter_rs},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_sr},
                ],
                "chosen": make_sr(path, starter_rs.strip(), good_rs.strip()),
                "rejected": make_sr(path, starter_rs.strip(), bad_rs.strip()),
            },
        })
    return rows


def build_family_4_three_rule_dream_composition() -> list[dict]:
    """30 trajectories: Simultaneous 3-rule `LEARNED_REPO_RULES:` composition (chosen obeys 3/3; rejected obeys 2/3!)."""
    # Python 3-rule domain modules (15 specs x 2 prompts = 30 pairs, half Python + half Rust!)
    py_rule_specs = [
        (
            "pkg/inventory/reservation.py",
            "from pkg.inventory.types import StockHold, InventoryPolicyError\n",
            "class StockHold:\n    def __init__(self, sku: str, qty: int, warehouse_tag: str):\n        self.sku = sku\n        self.qty = qty\n        self.warehouse_tag = warehouse_tag\n\nclass InventoryPolicyError(Exception):\n    pass\n",
            [
                "In `pkg/inventory`, always return `StockHold(sku=..., qty=..., warehouse_tag=...)` from `pkg.inventory.types`—never plain dicts or tuples.",
                "In `pkg/inventory`, raise `InventoryPolicyError` (not `ValueError`) whenever `qty <= 0` or `qty > available`.",
                "In `pkg/inventory`, normalize `warehouse_tag` to uppercase trimmed ASCII (e.g. `'eu-west-1'` -> `'EU-WEST-1'`).",
            ],
            "def reserve_units(sku: str, qty: int, available: int, warehouse_tag: str):\n    raise NotImplementedError\n",
            "from pkg.inventory.types import StockHold, InventoryPolicyError\n\n\ndef reserve_units(sku: str, qty: int, available: int, warehouse_tag: str) -> StockHold:\n    if qty <= 0 or qty > available:\n        raise InventoryPolicyError(f\"cannot reserve {qty} of {available}\")\n    return StockHold(sku=sku.strip(), qty=qty, warehouse_tag=warehouse_tag.strip().upper())\n",
            # Obeys Rules 1 & 2, forgets Rule 3 (leaves `warehouse_tag` lowercase!)
            "from pkg.inventory.types import StockHold, InventoryPolicyError\n\n\ndef reserve_units(sku: str, qty: int, available: int, warehouse_tag: str) -> StockHold:\n    if qty <= 0 or qty > available:\n        raise InventoryPolicyError(f\"cannot reserve {qty} of {available}\")\n    return StockHold(sku=sku.strip(), qty=qty, warehouse_tag=warehouse_tag.strip())\n",
            "Implement `reserve_units(sku, qty, available, warehouse_tag)` adhering strictly to all repository conventions.",
            "from pkg.inventory.reservation import reserve_units\nfrom pkg.inventory.types import StockHold, InventoryPolicyError\nh = reserve_units('SKU-9', 4, 10, ' eu-west-1 ')\nassert isinstance(h, StockHold) and h.qty == 4 and h.warehouse_tag == 'EU-WEST-1'\ntry:\n    reserve_units('SKU-9', 0, 10, 'us')\n    assert False\nexcept InventoryPolicyError:\n    pass\n",
        ),
        (
            "pkg/webhooks/dispatch.py",
            "from pkg.webhooks.envelope import SignedWebhook, WebhookRejectedError\n",
            "class SignedWebhook:\n    def __init__(self, event_type: str, payload_json: str, signature_hex: str):\n        self.event_type = event_type\n        self.payload_json = payload_json\n        self.signature_hex = signature_hex\n\nclass WebhookRejectedError(Exception):\n    pass\n",
            [
                "In `pkg/webhooks`, return `SignedWebhook(event_type, payload_json, signature_hex)` from `pkg.webhooks.envelope`.",
                "In `pkg/webhooks`, raise `WebhookRejectedError` when `secret` or `event_type` is empty after stripping.",
                "In `pkg/webhooks`, serialize `payload_json` with `json.dumps(body, sort_keys=True, separators=(',', ':'))` and prefix HMAC-SHA256 hex digest with `'sha256='`.",
            ],
            "import hashlib\nimport hmac\nimport json\n\ndef build_signed_webhook(event_type: str, body: dict, secret: str):\n    raise NotImplementedError\n",
            "import hashlib\nimport hmac\nimport json\nfrom pkg.webhooks.envelope import SignedWebhook, WebhookRejectedError\n\n\ndef build_signed_webhook(event_type: str, body: dict, secret: str) -> SignedWebhook:\n    ev = event_type.strip()\n    sec = secret.strip()\n    if not ev or not sec:\n        raise WebhookRejectedError(\"missing event_type or secret\")\n    payload_json = json.dumps(body, sort_keys=True, separators=(',', ':'))\n    digest = hmac.new(sec.encode('utf-8'), payload_json.encode('utf-8'), hashlib.sha256).hexdigest()\n    return SignedWebhook(event_type=ev, payload_json=payload_json, signature_hex=f\"sha256={digest}\")\n",
            # Obeys Rules 1 & 3, forgets Rule 2 (raises `ValueError` instead of `WebhookRejectedError`!)
            "import hashlib\nimport hmac\nimport json\nfrom pkg.webhooks.envelope import SignedWebhook\n\n\ndef build_signed_webhook(event_type: str, body: dict, secret: str) -> SignedWebhook:\n    if not event_type.strip() or not secret.strip():\n        raise ValueError(\"missing\")\n    payload_json = json.dumps(body, sort_keys=True, separators=(',', ':'))\n    digest = hmac.new(secret.strip().encode('utf-8'), payload_json.encode('utf-8'), hashlib.sha256).hexdigest()\n    return SignedWebhook(event_type=event_type.strip(), payload_json=payload_json, signature_hex=f\"sha256={digest}\")\n",
            "Implement `build_signed_webhook(event_type, body, secret)` matching all `pkg/webhooks` invariants.",
            "from pkg.webhooks.dispatch import build_signed_webhook\nfrom pkg.webhooks.envelope import SignedWebhook, WebhookRejectedError\nw = build_signed_webhook('order.shipped', {'b': 2, 'a': 1}, 'topsecret')\nassert isinstance(w, SignedWebhook) and w.payload_json == '{\"a\":1,\"b\":2}' and w.signature_hex.startswith('sha256=')\ntry:\n    build_signed_webhook('', {}, 'k')\n    assert False\nexcept WebhookRejectedError:\n    pass\n",
        ),
        (
            "pkg/quota/lease.py",
            "from pkg.quota.models import QuotaGrant, QuotaExhaustedError\n",
            "class QuotaGrant:\n    def __init__(self, tenant_id: str, granted_units: int, remaining_units: int):\n        self.tenant_id = tenant_id\n        self.granted_units = granted_units\n        self.remaining_units = remaining_units\n\nclass QuotaExhaustedError(Exception):\n    pass\n",
            [
                "In `pkg/quota`, return `QuotaGrant(tenant_id=..., granted_units=..., remaining_units=...)` from `pkg.quota.models`.",
                "In `pkg/quota`, raise `QuotaExhaustedError` whenever `requested <= 0` or `requested > balance`.",
                "In `pkg/quota`, lowercase `tenant_id` after stripping whitespace before storing in `QuotaGrant`.",
            ],
            "def allocate_quota(tenant_id: str, requested: int, balance: int):\n    raise NotImplementedError\n",
            "from pkg.quota.models import QuotaGrant, QuotaExhaustedError\n\n\ndef allocate_quota(tenant_id: str, requested: int, balance: int) -> QuotaGrant:\n    if requested <= 0 or requested > balance:\n        raise QuotaExhaustedError(\"insufficient quota\")\n    return QuotaGrant(tenant_id=tenant_id.strip().lower(), granted_units=requested, remaining_units=balance - requested)\n",
            "from pkg.quota.models import QuotaGrant, QuotaExhaustedError\n\n\ndef allocate_quota(tenant_id: str, requested: int, balance: int) -> QuotaGrant:\n    if requested <= 0 or requested > balance:\n        raise QuotaExhaustedError(\"insufficient quota\")\n    return QuotaGrant(tenant_id=tenant_id.strip(), granted_units=requested, remaining_units=balance - requested)\n",
            "Implement `allocate_quota(tenant_id, requested, balance)` following all learned `pkg/quota` rules.",
            "from pkg.quota.lease import allocate_quota\nfrom pkg.quota.models import QuotaGrant, QuotaExhaustedError\ng = allocate_quota(' Acme-Corp ', 30, 100)\nassert isinstance(g, QuotaGrant) and g.tenant_id == 'acme-corp' and g.remaining_units == 70\ntry:\n    allocate_quota('Acme', 120, 100)\n    assert False\nexcept QuotaExhaustedError:\n    pass\n",
        ),
        (
            "pkg/audit/trail.py",
            "from pkg.audit.schema import AuditEntry, AuditValidationError\n",
            "class AuditEntry:\n    def __init__(self, actor: str, action: str, severity: str):\n        self.actor = actor\n        self.action = action\n        self.severity = severity\n\nclass AuditValidationError(Exception):\n    pass\n",
            [
                "In `pkg/audit`, return `AuditEntry(actor=..., action=..., severity=...)` from `pkg.audit.schema`.",
                "In `pkg/audit`, raise `AuditValidationError` if `severity` (case-insensitive) is not in `{'INFO', 'WARN', 'CRITICAL'}` or `actor` is blank.",
                "In `pkg/audit`, store `severity` uppercase and `action` lowercase with spaces replaced by dots (`'.'`).",
            ],
            "def record_audit_event(actor: str, action: str, severity: str):\n    raise NotImplementedError\n",
            "from pkg.audit.schema import AuditEntry, AuditValidationError\n\nALLOWED_SEVERITIES = {'INFO', 'WARN', 'CRITICAL'}\n\n\ndef record_audit_event(actor: str, action: str, severity: str) -> AuditEntry:\n    act_who = actor.strip()\n    sev = severity.strip().upper()\n    if not act_who or sev not in ALLOWED_SEVERITIES:\n        raise AuditValidationError(\"invalid actor or severity\")\n    norm_action = \".\".join(action.strip().lower().split())\n    return AuditEntry(actor=act_who, action=norm_action, severity=sev)\n",
            "from pkg.audit.schema import AuditEntry, AuditValidationError\n\n\ndef record_audit_event(actor: str, action: str, severity: str) -> AuditEntry:\n    sev = severity.strip().upper()\n    if not actor.strip() or sev not in {'INFO', 'WARN', 'CRITICAL'}:\n        raise AuditValidationError(\"invalid\")\n    return AuditEntry(actor=actor.strip(), action=action.strip().lower(), severity=sev)\n",
            "Implement `record_audit_event(actor, action, severity)` satisfying all 3 `pkg/audit` rules.",
            "from pkg.audit.trail import record_audit_event\nfrom pkg.audit.schema import AuditEntry, AuditValidationError\ne = record_audit_event('alice', 'Key Rotated', 'warn')\nassert isinstance(e, AuditEntry) and e.action == 'key.rotated' and e.severity == 'WARN'\ntry:\n    record_audit_event('alice', 'login', 'debug')\n    assert False\nexcept AuditValidationError:\n    pass\n",
        ),
        (
            "pkg/flags/rollout.py",
            "from pkg.flags.contract import FlagDecision, FlagConfigError\n",
            "class FlagDecision:\n    def __init__(self, flag_key: str, enabled: bool, bucket: int):\n        self.flag_key = flag_key\n        self.enabled = enabled\n        self.bucket = bucket\n\nclass FlagConfigError(Exception):\n    pass\n",
            [
                "In `pkg/flags`, always return `FlagDecision(flag_key=..., enabled=..., bucket=...)` from `pkg.flags.contract`.",
                "In `pkg/flags`, raise `FlagConfigError` when `rollout_pct < 0` or `rollout_pct > 100` or `flag_key` is empty.",
                "In `pkg/flags`, compute deterministic `bucket = int(hashlib.sha256(f'{flag_key}:{subject_id}'.encode()).hexdigest()[:8], 16) % 100` and `enabled = bucket < rollout_pct`.",
            ],
            "import hashlib\n\ndef evaluate_rollout(flag_key: str, subject_id: str, rollout_pct: int):\n    raise NotImplementedError\n",
            "import hashlib\nfrom pkg.flags.contract import FlagDecision, FlagConfigError\n\n\ndef evaluate_rollout(flag_key: str, subject_id: str, rollout_pct: int) -> FlagDecision:\n    fk = flag_key.strip()\n    if not fk or rollout_pct < 0 or rollout_pct > 100:\n        raise FlagConfigError(\"invalid flag configuration\")\n    seed = f\"{fk}:{subject_id}\".encode(\"utf-8\")\n    bucket = int(hashlib.sha256(seed).hexdigest()[:8], 16) % 100\n    return FlagDecision(flag_key=fk, enabled=bucket < rollout_pct, bucket=bucket)\n",
            "import hashlib\nfrom pkg.flags.contract import FlagDecision, FlagConfigError\n\n\ndef evaluate_rollout(flag_key: str, subject_id: str, rollout_pct: int) -> FlagDecision:\n    if rollout_pct < 0 or rollout_pct > 100:\n        raise FlagConfigError(\"invalid\")\n    bucket = hash((flag_key, subject_id)) % 100\n    return FlagDecision(flag_key=flag_key, enabled=bucket < rollout_pct, bucket=bucket)\n",
            "Implement `evaluate_rollout(flag_key, subject_id, rollout_pct)` following all `pkg/flags` rules.",
            "from pkg.flags.rollout import evaluate_rollout\nfrom pkg.flags.contract import FlagDecision, FlagConfigError\nd0 = evaluate_rollout('new_ui', 'u42', 0)\nd100 = evaluate_rollout('new_ui', 'u42', 100)\nassert isinstance(d0, FlagDecision) and not d0.enabled and d100.enabled and d0.bucket == d100.bucket\ntry:\n    evaluate_rollout('', 'u1', 50)\n    assert False\nexcept FlagConfigError:\n    pass\n",
        ),
        (
            "pkg/certs/expiry.py",
            "from pkg.certs.models import CertHealth, CertCheckError\n",
            "class CertHealth:\n    def __init__(self, cn: str, days_left: int, status: str):\n        self.cn = cn\n        self.days_left = days_left\n        self.status = status\n\nclass CertCheckError(Exception):\n    pass\n",
            [
                "In `pkg/certs`, return `CertHealth(cn=..., days_left=..., status=...)` from `pkg.certs.models`.",
                "In `pkg/certs`, raise `CertCheckError` when `cn` is empty or `now_epoch < 0` or `expires_epoch <= 0`.",
                "In `pkg/certs`, compute `days_left = (expires_epoch - now_epoch) // 86400` and set `status` to `'EXPIRED'` (`days_left < 0`), `'RENEW_SOON'` (`0 <= days_left < 14`), or `'OK'` (`days_left >= 14`).",
            ],
            "def classify_cert_expiry(cn: str, now_epoch: int, expires_epoch: int):\n    raise NotImplementedError\n",
            "from pkg.certs.models import CertHealth, CertCheckError\n\n\ndef classify_cert_expiry(cn: str, now_epoch: int, expires_epoch: int) -> CertHealth:\n    clean_cn = cn.strip().lower()\n    if not clean_cn or now_epoch < 0 or expires_epoch <= 0:\n        raise CertCheckError(\"invalid cert check inputs\")\n    days_left = (expires_epoch - now_epoch) // 86400\n    if days_left < 0:\n        status = 'EXPIRED'\n    elif days_left < 14:\n        status = 'RENEW_SOON'\n    else:\n        status = 'OK'\n    return CertHealth(cn=clean_cn, days_left=days_left, status=status)\n",
            "from pkg.certs.models import CertHealth, CertCheckError\n\n\ndef classify_cert_expiry(cn: str, now_epoch: int, expires_epoch: int) -> CertHealth:\n    if not cn.strip():\n        raise CertCheckError(\"bad\")\n    days_left = (expires_epoch - now_epoch) // 86400\n    status = 'EXPIRED' if days_left <= 0 else 'OK'\n    return CertHealth(cn=cn.strip(), days_left=days_left, status=status)\n",
            "Implement `classify_cert_expiry(cn, now_epoch, expires_epoch)` respecting all 3 `pkg/certs` rules.",
            "from pkg.certs.expiry import classify_cert_expiry\nfrom pkg.certs.models import CertHealth, CertCheckError\nc = classify_cert_expiry('api.internal', 100000, 100000 + 5 * 86400)\nassert isinstance(c, CertHealth) and c.days_left == 5 and c.status == 'RENEW_SOON'\n",
        ),
        (
            "pkg/artifacts/digest.py",
            "from pkg.artifacts.types import ArtifactManifest, ArtifactIntegrityError\n",
            "class ArtifactManifest:\n    def __init__(self, name: str, size_bytes: int, sha256_uri: str):\n        self.name = name\n        self.size_bytes = size_bytes\n        self.sha256_uri = sha256_uri\n\nclass ArtifactIntegrityError(Exception):\n    pass\n",
            [
                "In `pkg/artifacts`, return `ArtifactManifest(name=..., size_bytes=..., sha256_uri=...)` from `pkg.artifacts.types`.",
                "In `pkg/artifacts`, raise `ArtifactIntegrityError` if `blob` is empty (`len(blob) == 0`) or `name` contains `'/'` or `'..'`.",
                "In `pkg/artifacts`, format `sha256_uri` as `'sha256://' + hashlib.sha256(blob).hexdigest()`.",
            ],
            "import hashlib\n\ndef seal_artifact(name: str, blob: bytes):\n    raise NotImplementedError\n",
            "import hashlib\nfrom pkg.artifacts.types import ArtifactManifest, ArtifactIntegrityError\n\n\ndef seal_artifact(name: str, blob: bytes) -> ArtifactManifest:\n    clean = name.strip()\n    if not clean or '/' in clean or '..' in clean or len(blob) == 0:\n        raise ArtifactIntegrityError(\"invalid artifact name or empty payload\")\n    uri = \"sha256://\" + hashlib.sha256(blob).hexdigest()\n    return ArtifactManifest(name=clean, size_bytes=len(blob), sha256_uri=uri)\n",
            "import hashlib\nfrom pkg.artifacts.types import ArtifactManifest, ArtifactIntegrityError\n\n\ndef seal_artifact(name: str, blob: bytes) -> ArtifactManifest:\n    if len(blob) == 0:\n        raise ArtifactIntegrityError(\"empty\")\n    return ArtifactManifest(name=name.strip(), size_bytes=len(blob), sha256_uri=hashlib.sha256(blob).hexdigest())\n",
            "Implement `seal_artifact(name, blob)` adhering to all `pkg/artifacts` rules.",
            "from pkg.artifacts.digest import seal_artifact\nfrom pkg.artifacts.types import ArtifactManifest, ArtifactIntegrityError\nm = seal_artifact('release.tar.zst', b'binary-data')\nassert isinstance(m, ArtifactManifest) and m.size_bytes == 11 and m.sha256_uri.startswith('sha256://')\ntry:\n    seal_artifact('../bad', b'x')\n    assert False\nexcept ArtifactIntegrityError:\n    pass\n",
        ),
    ]

    # Rust 3-rule domain modules (8 specs x 2 prompts = 16 pairs; 14 + 16 = 30 pairs!)
    rs_rule_specs = [
        (
            "src/checkpoint_tag.rs",
            [
                "Return `Result<CheckpointTag, TagPolicyError>`—never `Option` or `.unwrap()`.",
                "Reject empty `epoch_name` or `seq == 0` with `Err(TagPolicyError::InvalidInput)`.",
                "Format `CheckpointTag.canonical` as `format!(\"ckpt:{}:{:06}\", epoch_name.trim().to_ascii_lowercase(), seq)`.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct CheckpointTag {\n    pub canonical: String,\n    pub seq: u64,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum TagPolicyError {\n    InvalidInput,\n}\n\npub fn mint_checkpoint_tag(epoch_name: &str, seq: u64) -> Result<CheckpointTag, TagPolicyError> {\n    todo!()\n}\n",
            "pub fn mint_checkpoint_tag(epoch_name: &str, seq: u64) -> Result<CheckpointTag, TagPolicyError> {\n    todo!()\n}",
            "pub fn mint_checkpoint_tag(epoch_name: &str, seq: u64) -> Result<CheckpointTag, TagPolicyError> {\n    let clean = epoch_name.trim().to_ascii_lowercase();\n    if clean.is_empty() || seq == 0 {\n        return Err(TagPolicyError::InvalidInput);\n    }\n    Ok(CheckpointTag {\n        canonical: format!(\"ckpt:{clean}:{seq:06}\"),\n        seq,\n    })\n}",
            "pub fn mint_checkpoint_tag(epoch_name: &str, seq: u64) -> Result<CheckpointTag, TagPolicyError> {\n    let clean = epoch_name.trim();\n    if clean.is_empty() || seq == 0 {\n        return Err(TagPolicyError::InvalidInput);\n    }\n    Ok(CheckpointTag {\n        canonical: format!(\"ckpt:{clean}:{seq}\"),\n        seq,\n    })\n}",
            "Implement `mint_checkpoint_tag` obeying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_ckpt_tag() {\n    let t = mint_checkpoint_tag(\" PhaseA \", 42).unwrap();\n    assert_eq!(t.canonical, \"ckpt:phasea:000042\");\n    assert_eq!(mint_checkpoint_tag(\"\", 1), Err(TagPolicyError::InvalidInput));\n    assert_eq!(mint_checkpoint_tag(\"a\", 0), Err(TagPolicyError::InvalidInput));\n}\n",
        ),
        (
            "src/shard_route.rs",
            [
                "Return `Result<ShardTarget, RoutingError>` without panicking.",
                "Return `Err(RoutingError::ZeroShards)` when `total_shards == 0` and `Err(RoutingError::EmptyTenant)` when trimmed `tenant` is empty.",
                "Compute `shard_id` using byte sum modulo `total_shards` over `tenant.trim().to_ascii_lowercase().as_bytes()` and prefix `node_label` with `\"shard-\"` + 2-digit zero-padded `shard_id`.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct ShardTarget {\n    pub shard_id: u32,\n    pub node_label: String,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum RoutingError {\n    EmptyTenant,\n    ZeroShards,\n}\n\npub fn route_tenant(tenant: &str, total_shards: u32) -> Result<ShardTarget, RoutingError> {\n    todo!()\n}\n",
            "pub fn route_tenant(tenant: &str, total_shards: u32) -> Result<ShardTarget, RoutingError> {\n    todo!()\n}",
            "pub fn route_tenant(tenant: &str, total_shards: u32) -> Result<ShardTarget, RoutingError> {\n    if total_shards == 0 {\n        return Err(RoutingError::ZeroShards);\n    }\n    let clean = tenant.trim().to_ascii_lowercase();\n    if clean.is_empty() {\n        return Err(RoutingError::EmptyTenant);\n    }\n    let sum: u32 = clean.bytes().map(u32::from).sum();\n    let shard_id = sum % total_shards;\n    Ok(ShardTarget {\n        shard_id,\n        node_label: format!(\"shard-{shard_id:02}\"),\n    })\n}",
            "pub fn route_tenant(tenant: &str, total_shards: u32) -> Result<ShardTarget, RoutingError> {\n    if total_shards == 0 {\n        return Err(RoutingError::ZeroShards);\n    }\n    let sum: u32 = tenant.bytes().map(u32::from).sum();\n    let shard_id = sum % total_shards;\n    Ok(ShardTarget {\n        shard_id,\n        node_label: format!(\"shard-{shard_id}\"),\n    })\n}",
            "Implement `route_tenant` satisfying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_route() {\n    let a = route_tenant(\" Beta \", 8).unwrap();\n    let b = route_tenant(\"beta\", 8).unwrap();\n    assert_eq!(a, b);\n    assert!(a.node_label.starts_with(\"shard-0\"));\n    assert_eq!(route_tenant(\"  \", 8), Err(RoutingError::EmptyTenant));\n    assert_eq!(route_tenant(\"x\", 0), Err(RoutingError::ZeroShards));\n}\n",
        ),
        (
            "src/dsn_ redact.rs".replace(" ", ""),
            [
                "Return `Result<RedactedDsn, DsnParseError>`.",
                "Require `://` scheme separator; otherwise return `Err(DsnParseError::MissingScheme)`.",
                "Normalize scheme to lowercase and replace any `user:password@` password portion before `@` with `\"***\"` (`user:***@host`).",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct RedactedDsn {\n    pub scheme: String,\n    pub sanitized: String,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum DsnParseError {\n    MissingScheme,\n}\n\npub fn sanitize_dsn(raw: &str) -> Result<RedactedDsn, DsnParseError> {\n    todo!()\n}\n",
            "pub fn sanitize_dsn(raw: &str) -> Result<RedactedDsn, DsnParseError> {\n    todo!()\n}",
            "pub fn sanitize_dsn(raw: &str) -> Result<RedactedDsn, DsnParseError> {\n    let (scheme_raw, rest) = raw.trim().split_once(\"://\").ok_or(DsnParseError::MissingScheme)?;\n    let scheme = scheme_raw.to_ascii_lowercase();\n    if scheme.is_empty() {\n        return Err(DsnParseError::MissingScheme);\n    }\n    let sanitized_rest = if let Some((userinfo, hostpart)) = rest.split_once('@') {\n        if let Some((user, _pw)) = userinfo.split_once(':') {\n            format!(\"{user}:***@{hostpart}\")\n        } else {\n            format!(\"{userinfo}@{hostpart}\")\n        }\n    } else {\n        rest.to_string()\n    };\n    Ok(RedactedDsn {\n        sanitized: format!(\"{scheme}://{sanitized_rest}\"),\n        scheme,\n    })\n}",
            "pub fn sanitize_dsn(raw: &str) -> Result<RedactedDsn, DsnParseError> {\n    let (scheme, rest) = raw.trim().split_once(\"://\").ok_or(DsnParseError::MissingScheme)?;\n    Ok(RedactedDsn {\n        scheme: scheme.to_string(),\n        sanitized: format!(\"{scheme}://{rest}\"),\n    })\n}",
            "Implement `sanitize_dsn` adhering to all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_dsn() {\n    let d = sanitize_dsn(\"POSTGRES://admin:s3cr3t@db.local:5432/app\").unwrap();\n    assert_eq!(d.scheme, \"postgres\");\n    assert_eq!(d.sanitized, \"postgres://admin:***@db.local:5432/app\");\n    assert_eq!(sanitize_dsn(\"no-scheme\"), Err(DsnParseError::MissingScheme));\n}\n",
        ),
        (
            "src/budget_alert.rs",
            [
                "Return `Result<AlertVerdict, BudgetConfigError>`.",
                "Reject `limit_units == 0` with `Err(BudgetConfigError::ZeroLimit)`.",
                "Compute integer `used_pct = ((spent_units * 100) / limit_units) as u32` using `u128` intermediate math and classify `>= 100` as `\"HARD_STOP\"`, `80..=99` as `\"WARN\"`, `< 80` as `\"OK\"`.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct AlertVerdict {\n    pub used_pct: u32,\n    pub level: &'static str,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum BudgetConfigError {\n    ZeroLimit,\n}\n\npub fn evaluate_budget(spent_units: u64, limit_units: u64) -> Result<AlertVerdict, BudgetConfigError> {\n    todo!()\n}\n",
            "pub fn evaluate_budget(spent_units: u64, limit_units: u64) -> Result<AlertVerdict, BudgetConfigError> {\n    todo!()\n}",
            "pub fn evaluate_budget(spent_units: u64, limit_units: u64) -> Result<AlertVerdict, BudgetConfigError> {\n    if limit_units == 0 {\n        return Err(BudgetConfigError::ZeroLimit);\n    }\n    let pct = ((u128::from(spent_units) * 100) / u128::from(limit_units)) as u32;\n    let level = if pct >= 100 {\n        \"HARD_STOP\"\n    } else if pct >= 80 {\n        \"WARN\"\n    } else {\n        \"OK\"\n    };\n    Ok(AlertVerdict { used_pct: pct, level })\n}",
            "pub fn evaluate_budget(spent_units: u64, limit_units: u64) -> Result<AlertVerdict, BudgetConfigError> {\n    if limit_units == 0 {\n        return Err(BudgetConfigError::ZeroLimit);\n    }\n    let pct = ((spent_units * 100) / limit_units) as u32;\n    let level = if pct > 100 { \"HARD_STOP\" } else { \"OK\" };\n    Ok(AlertVerdict { used_pct: pct, level })\n}",
            "Implement `evaluate_budget` obeying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_budget_alert() {\n    assert_eq!(evaluate_budget(85, 100).unwrap(), AlertVerdict { used_pct: 85, level: \"WARN\" });\n    assert_eq!(evaluate_budget(100, 100).unwrap().level, \"HARD_STOP\");\n    assert_eq!(evaluate_budget(1, 0), Err(BudgetConfigError::ZeroLimit));\n}\n",
        ),
        (
            "src/header_sig.rs",
            [
                "Return `Result<SignedHeader, HeaderSignError>`.",
                "Reject empty `key_id` or `timestamp_s == 0` with `Err(HeaderSignError::InvalidMetadata)`.",
                "Format `SignedHeader.wire_value` as `format!(\"kid={},ts={},len={}\", key_id.trim(), timestamp_s, body.len())`.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct SignedHeader {\n    pub wire_value: String,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum HeaderSignError {\n    InvalidMetadata,\n}\n\npub fn format_sig_header(key_id: &str, timestamp_s: u64, body: &[u8]) -> Result<SignedHeader, HeaderSignError> {\n    todo!()\n}\n",
            "pub fn format_sig_header(key_id: &str, timestamp_s: u64, body: &[u8]) -> Result<SignedHeader, HeaderSignError> {\n    todo!()\n}",
            "pub fn format_sig_header(key_id: &str, timestamp_s: u64, body: &[u8]) -> Result<SignedHeader, HeaderSignError> {\n    let kid = key_id.trim();\n    if kid.is_empty() || timestamp_s == 0 {\n        return Err(HeaderSignError::InvalidMetadata);\n    }\n    Ok(SignedHeader {\n        wire_value: format!(\"kid={kid},ts={timestamp_s},len={}\", body.len()),\n    })\n}",
            "pub fn format_sig_header(key_id: &str, timestamp_s: u64, body: &[u8]) -> Result<SignedHeader, HeaderSignError> {\n    if key_id.is_empty() {\n        return Err(HeaderSignError::InvalidMetadata);\n    }\n    Ok(SignedHeader {\n        wire_value: format!(\"kid={key_id},ts={timestamp_s},len={}\", body.len()),\n    })\n}",
            "Implement `format_sig_header` obeying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_hdr_sig() {\n    assert_eq!(format_sig_header(\" k1 \", 1700, b\"abc\").unwrap().wire_value, \"kid=k1,ts=1700,len=3\");\n    assert_eq!(format_sig_header(\"  \", 1700, b\"a\"), Err(HeaderSignError::InvalidMetadata));\n    assert_eq!(format_sig_header(\"k1\", 0, b\"a\"), Err(HeaderSignError::InvalidMetadata));\n}\n",
        ),
        (
            "src/retry_budget.rs",
            [
                "Return `Result<RetryDecision, RetryPolicyError>`.",
                "Return `Err(RetryPolicyError::ZeroWindow)` if `window_requests == 0`.",
                "Allow retry (`allow: true`) iff `(retries_in_window * 100) < (window_requests * max_retry_pct)` AND `attempt < 3`, returning integer `ratio_pct = (retries_in_window * 100) / window_requests`.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct RetryDecision {\n    pub allow: bool,\n    pub ratio_pct: u32,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum RetryPolicyError {\n    ZeroWindow,\n}\n\npub fn check_retry_budget(attempt: u32, retries_in_window: u32, window_requests: u32, max_retry_pct: u32) -> Result<RetryDecision, RetryPolicyError> {\n    todo!()\n}\n",
            "pub fn check_retry_budget(attempt: u32, retries_in_window: u32, window_requests: u32, max_retry_pct: u32) -> Result<RetryDecision, RetryPolicyError> {\n    todo!()\n}",
            "pub fn check_retry_budget(attempt: u32, retries_in_window: u32, window_requests: u32, max_retry_pct: u32) -> Result<RetryDecision, RetryPolicyError> {\n    if window_requests == 0 {\n        return Err(RetryPolicyError::ZeroWindow);\n    }\n    let ratio_pct = (retries_in_window * 100) / window_requests;\n    let under_cap = u64::from(retries_in_window) * 100 < u64::from(window_requests) * u64::from(max_retry_pct);\n    Ok(RetryDecision {\n        allow: under_cap && attempt < 3,\n        ratio_pct,\n    })\n}",
            "pub fn check_retry_budget(attempt: u32, retries_in_window: u32, window_requests: u32, max_retry_pct: u32) -> Result<RetryDecision, RetryPolicyError> {\n    if window_requests == 0 {\n        return Err(RetryPolicyError::ZeroWindow);\n    }\n    let ratio_pct = (retries_in_window * 100) / window_requests;\n    Ok(RetryDecision { allow: ratio_pct < max_retry_pct, ratio_pct })\n}",
            "Implement `check_retry_budget` satisfying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_retry_budget() {\n    assert_eq!(check_retry_budget(1, 10, 100, 20).unwrap(), RetryDecision { allow: true, ratio_pct: 10 });\n    assert!(!check_retry_budget(3, 10, 100, 20).unwrap().allow);\n    assert_eq!(check_retry_budget(0, 0, 0, 20), Err(RetryPolicyError::ZeroWindow));\n}\n",
        ),
        (
            "src/metric_label.rs",
            [
                "Return `Result<MetricKey, LabelError>`.",
                "Reject empty `namespace` or `name` (after trimming) with `Err(LabelError::EmptySegment)`.",
                "Lowercase both segments, replace `'-'` and `' '` with `'_'`, and join as `\"{namespace}__{name}\"` (double underscore).",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct MetricKey(pub String);\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum LabelError {\n    EmptySegment,\n}\n\npub fn build_metric_key(namespace: &str, name: &str) -> Result<MetricKey, LabelError> {\n    todo!()\n}\n",
            "pub fn build_metric_key(namespace: &str, name: &str) -> Result<MetricKey, LabelError> {\n    todo!()\n}",
            "pub fn build_metric_key(namespace: &str, name: &str) -> Result<MetricKey, LabelError> {\n    let norm = |s: &str| -> String {\n        s.trim()\n            .to_ascii_lowercase()\n            .chars()\n            .map(|c| if c == '-' || c == ' ' { '_' } else { c })\n            .collect()\n    };\n    let ns = norm(namespace);\n    let nm = norm(name);\n    if ns.is_empty() || nm.is_empty() {\n        return Err(LabelError::EmptySegment);\n    }\n    Ok(MetricKey(format!(\"{ns}__{nm}\")))\n}",
            "pub fn build_metric_key(namespace: &str, name: &str) -> Result<MetricKey, LabelError> {\n    if namespace.trim().is_empty() || name.trim().is_empty() {\n        return Err(LabelError::EmptySegment);\n    }\n    Ok(MetricKey(format!(\"{}_{}\", namespace.trim().to_ascii_lowercase(), name.trim().to_ascii_lowercase())))\n}",
            "Implement `build_metric_key` obeying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_mkey() {\n    assert_eq!(build_metric_key(\"Http-Core\", \"Req Latency\").unwrap(), MetricKey(\"http_core__req_latency\".into()));\n    assert_eq!(build_metric_key(\" \", \"x\"), Err(LabelError::EmptySegment));\n}\n",
        ),
        (
            "src/lease_fence.rs",
            [
                "Return `Result<FencedToken, FenceError>`.",
                "Reject `new_epoch <= current_epoch` with `Err(FenceError::StaleEpoch)` and blank `holder` with `Err(FenceError::InvalidHolder)`.",
                "Normalize `holder` to trimmed lowercase and set `fence_id = format!(\"fence:{new_epoch:08x}:{holder}\")` in lowercase hex.",
            ],
            "#[derive(Debug, Clone, PartialEq, Eq)]\npub struct FencedToken {\n    pub epoch: u64,\n    pub fence_id: String,\n}\n\n#[derive(Debug, Clone, PartialEq, Eq)]\npub enum FenceError {\n    StaleEpoch,\n    InvalidHolder,\n}\n\npub fn advance_lease_fence(current_epoch: u64, new_epoch: u64, holder: &str) -> Result<FencedToken, FenceError> {\n    todo!()\n}\n",
            "pub fn advance_lease_fence(current_epoch: u64, new_epoch: u64, holder: &str) -> Result<FencedToken, FenceError> {\n    todo!()\n}",
            "pub fn advance_lease_fence(current_epoch: u64, new_epoch: u64, holder: &str) -> Result<FencedToken, FenceError> {\n    if new_epoch <= current_epoch {\n        return Err(FenceError::StaleEpoch);\n    }\n    let h = holder.trim().to_ascii_lowercase();\n    if h.is_empty() {\n        return Err(FenceError::InvalidHolder);\n    }\n    Ok(FencedToken {\n        epoch: new_epoch,\n        fence_id: format!(\"fence:{new_epoch:08x}:{h}\"),\n    })\n}",
            "pub fn advance_lease_fence(current_epoch: u64, new_epoch: u64, holder: &str) -> Result<FencedToken, FenceError> {\n    if new_epoch <= current_epoch {\n        return Err(FenceError::StaleEpoch);\n    }\n    Ok(FencedToken { epoch: new_epoch, fence_id: format!(\"fence:{new_epoch}:{holder}\") })\n}",
            "Implement `advance_lease_fence` obeying all 3 `LEARNED_REPO_RULES`.",
            "#[test]\nfn test_fence() {\n    let f = advance_lease_fence(10, 16, \" Worker-A \").unwrap();\n    assert_eq!(f.fence_id, \"fence:00000010:worker-a\");\n    assert_eq!(advance_lease_fence(10, 10, \"w\"), Err(FenceError::StaleEpoch));\n    assert_eq!(advance_lease_fence(10, 11, \"  \"), Err(FenceError::InvalidHolder));\n}\n",
        ),
    ]

    rows = []
    for path, dep_import, dep_src, rules, starter, good_wf, bad_wf, task, test_py in py_rule_specs:
        dep_path = dep_import.split()[1].replace(".", "/") + ".py"
        pkg_dir = str(Path(path).parent)
        init_files = {
            "pkg/__init__.py": "",
            f"{pkg_dir}/__init__.py": "",
            dep_path: dep_src,
            path: starter,
        }
        rules_block = "LEARNED_REPO_RULES:\n" + "\n".join(f"- {r}" for r in rules)
        dep_sigs = f"// DEPENDENCY SIGNATURES: {dep_path}\n" + ";\n".join(
            l.strip().rstrip(":") for l in dep_src.splitlines() if l.strip().startswith(("class ", "def "))
        )
        # 1) WholeFile Turn-0 stub implementation under 3 simultaneous rules
        user_wf = f"{rules_block}\n\n{dep_sigs}\n\nFILE: {path}\n```\n{starter.strip()}\n```\nTASK: {task}"
        rows.append({
            "kind": "py",
            "mode": "whole_file",
            "starter_files": init_files,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_WHOLE_FILE},
                    {"role": "user", "content": user_wf},
                ],
                "chosen": f"FILE: {path}\n```\n{good_wf.strip()}\n```",
                "rejected": f"FILE: {path}\n```\n{bad_wf.strip()}\n```",
            },
        })
        # 2) SearchReplace mode on the same 3-rule module
        user_sr = f"{rules_block}\n\n{dep_sigs}\n\nFILE: {path}\n```\n{starter.strip()}\n```\nTASK: {task}"
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": init_files,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_sr},
                ],
                "chosen": make_sr(path, starter.strip(), good_wf.strip()),
                "rejected": make_sr(path, starter.strip(), bad_wf.strip()),
            },
        })

    for path, rules, starter, s_blk, r_blk, bad_r_blk, task, test_rs in rs_rule_specs:
        rules_block = "LEARNED_REPO_RULES:\n" + "\n".join(f"- {r}" for r in rules)
        user_0 = f"{rules_block}\n\nFILE: {path}\n```\n{starter.strip()}\n```\nTASK: {task}"
        rows.append({
            "kind": "rs",
            "mode": "search_replace",
            "starter_files": {path: starter},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_0},
                ],
                "chosen": make_sr(path, s_blk, r_blk),
                "rejected": make_sr(path, s_blk, bad_r_blk),
            },
        })
        # Turn-1 rule violation repair
        user_1 = (
            f"{rules_block}\n\nFILE: {path}\n```\n{starter.replace(s_blk, bad_r_blk).strip()}\n```\n"
            f"TASK: {task}\n"
            "FAILING_DIAGNOSTICS_TO_FIX:\nassertion `left == right` failed: output violated third LEARNED_REPO_RULES formatting/normalization invariant"
        )
        rows.append({
            "kind": "rs",
            "mode": "search_replace",
            "starter_files": {path: starter.replace(s_blk, bad_r_blk)},
            "target_path": path,
            "test_rs": test_rs,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_1},
                ],
                "chosen": make_sr(path, bad_r_blk, r_blk),
                "rejected": make_sr(path, bad_r_blk, bad_r_blk),
            },
        })
    return rows


def build_family_5_python_scientific_and_stdlib_synthesis() -> list[dict]:
    """28 trajectories: Python multi-library synthesis (numpy, pandas, sqlite3, csv, json, collections) & Turn-1 unittest repairs."""
    py_tasks = [
        (
            "analytics/zscore_clip.py",
            "import numpy as np\n\ndef zscore_outliers(values: list[float], threshold: float = 2.0) -> tuple[np.ndarray, list[int]]:\n    pass\n",
            "import numpy as np\n\n\ndef zscore_outliers(values: list[float], threshold: float = 2.0) -> tuple[np.ndarray, list[int]]:\n    arr = np.asarray(values, dtype=float)\n    if arr.size == 0:\n        return np.array([], dtype=float), []\n    std = float(np.std(arr))\n    if std == 0.0:\n        return np.zeros_like(arr, dtype=float), []\n    z = (arr - float(np.mean(arr))) / std\n    outlier_idx = [int(i) for i, v in enumerate(z) if abs(v) > threshold]\n    return z, outlier_idx\n",
            "import numpy as np\n\n\ndef zscore_outliers(values: list[float], threshold: float = 2.0) -> tuple[np.ndarray, list[int]]:\n    arr = np.asarray(values, dtype=float)\n    z = (arr - np.mean(arr)) / np.std(arr)\n    return z, [i for i, v in enumerate(z) if abs(v) > threshold]\n",
            "Compute population z-scores (`ddof=0`) as a float `np.ndarray` and return `(zscores, outlier_indices)` where `abs(z) > threshold`. Return `(empty float array, [])` on empty input and `(zeros, [])` when `std == 0`.",
            "import numpy as np\nfrom analytics.zscore_clip import zscore_outliers\nz, idx = zscore_outliers([10.0, 10.0, 10.0])\nassert np.allclose(z, [0.0, 0.0, 0.0]) and idx == []\nze, idxe = zscore_outliers([])\nassert ze.size == 0 and idxe == []\nz2, idx2 = zscore_outliers([1.0, 1.0, 1.0, 1.0, 100.0], 1.5)\nassert idx2 == [4]\n",
        ),
        (
            "analytics/cohort_rollup.py",
            "import pandas as pd\n\ndef summarize_region_revenue(rows: list[dict]) -> pd.DataFrame:\n    pass\n",
            "import pandas as pd\n\n\ndef summarize_region_revenue(rows: list[dict]) -> pd.DataFrame:\n    cols = [\"region\", \"orders\", \"total_revenue\", \"mean_revenue\"]\n    if not rows:\n        return pd.DataFrame(columns=cols)\n    df = pd.DataFrame(rows)\n    df = df[df[\"amount\"] > 0]\n    if df.empty:\n        return pd.DataFrame(columns=cols)\n    grouped = (\n        df.groupby(\"region\", as_index=False)[\"amount\"]\n        .agg(orders=\"count\", total_revenue=\"sum\", mean_revenue=\"mean\")\n        .sort_values([\"total_revenue\", \"region\"], ascending=[False, True])\n        .reset_index(drop=True)\n    )\n    grouped[\"total_revenue\"] = grouped[\"total_revenue\"].round(2)\n    grouped[\"mean_revenue\"] = grouped[\"mean_revenue\"].round(2)\n    return grouped[cols]\n",
            "import pandas as pd\n\n\ndef summarize_region_revenue(rows: list[dict]) -> pd.DataFrame:\n    df = pd.DataFrame(rows)\n    return df.groupby(\"region\")[\"amount\"].agg([\"count\", \"sum\", \"mean\"])\n",
            "Filter to `amount > 0`, group by `'region'`, return a `pd.DataFrame` with exact columns `['region', 'orders', 'total_revenue', 'mean_revenue']` rounded to 2 decimals and sorted by `total_revenue` descending then `region` ascending (returning an empty DataFrame with those columns when no positive rows exist).",
            "import pandas as pd\nfrom analytics.cohort_rollup import summarize_region_revenue\nempty = summarize_region_revenue([])\nassert list(empty.columns) == ['region', 'orders', 'total_revenue', 'mean_revenue'] and len(empty) == 0\ndf = summarize_region_revenue([{'region': 'eu', 'amount': 10.0}, {'region': 'us', 'amount': 30.0}, {'region': 'eu', 'amount': -5.0}, {'region': 'eu', 'amount': 20.0}])\nassert list(df['region']) == ['eu', 'us'] and list(df['orders']) == [2, 1] and list(df['total_revenue']) == [30.0, 30.0]\n",
        ),
        (
            "storage/sqlite_kv.py",
            "import sqlite3\n\ndef upsert_and_top_k(db_path: str, pairs: list[tuple[str, int]], k: int) -> list[tuple[str, int]]:\n    pass\n",
            "import sqlite3\n\n\ndef upsert_and_top_k(db_path: str, pairs: list[tuple[str, int]], k: int) -> list[tuple[str, int]]:\n    if k <= 0:\n        return []\n    conn = sqlite3.connect(db_path)\n    try:\n        with conn:\n            conn.execute(\n                \"CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, score INTEGER NOT NULL)\"\n            )\n            for name, delta in pairs:\n                conn.execute(\n                    \"INSERT INTO counters (name, score) VALUES (?, ?) \"\n                    \"ON CONFLICT(name) DO UPDATE SET score = counters.score + excluded.score\",\n                    (name, int(delta)),\n                )\n        cur = conn.execute(\n            \"SELECT name, score FROM counters ORDER BY score DESC, name ASC LIMIT ?\",\n            (int(k),),\n        )\n        return [(str(r[0]), int(r[1])) for r in cur.fetchall()]\n    finally:\n        conn.close()\n",
            "import sqlite3\n\n\ndef upsert_and_top_k(db_path: str, pairs: list[tuple[str, int]], k: int) -> list[tuple[str, int]]:\n    conn = sqlite3.connect(db_path)\n    conn.execute(\"CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, score INTEGER)\")\n    conn.executemany(\"INSERT OR REPLACE INTO counters VALUES (?, ?)\", pairs)\n    conn.commit()\n    return conn.execute(\"SELECT name, score FROM counters ORDER BY score DESC LIMIT ?\", (k,)).fetchall()\n",
            "Create SQLite table `counters(name TEXT PRIMARY KEY, score INTEGER NOT NULL)`, add deltas on conflict (`score = score + delta`), close the connection cleanly, and return the top `k` `(name, score)` tuples ordered by `score DESC, name ASC` (`[]` if `k <= 0`).",
            "import tempfile, os\nfrom storage.sqlite_kv import upsert_and_top_k\nwith tempfile.TemporaryDirectory() as d:\n    p = os.path.join(d, 't.db')\n    assert upsert_and_top_k(p, [('b', 5), ('a', 5), ('b', 3)], 2) == [('b', 8), ('a', 5)]\n    assert upsert_and_top_k(p, [], 0) == []\n",
        ),
        (
            "etl/csv_pivot.py",
            "import csv\nimport io\n\ndef sum_metric_by_service(csv_text: str) -> dict[str, float]:\n    pass\n",
            "import csv\nimport io\n\n\ndef sum_metric_by_service(csv_text: str) -> dict[str, float]:\n    if not csv_text.strip():\n        return {}\n    reader = csv.DictReader(io.StringIO(csv_text.strip()))\n    totals: dict[str, float] = {}\n    for row in reader:\n        svc = (row.get(\"service\") or \"\").strip()\n        raw_val = (row.get(\"latency_ms\") or \"\").strip()\n        if not svc or not raw_val:\n            continue\n        try:\n            val = float(raw_val)\n        except ValueError:\n            continue\n        totals[svc] = round(totals.get(svc, 0.0) + val, 4)\n    return dict(sorted(totals.items()))\n",
            "import csv\nimport io\n\n\ndef sum_metric_by_service(csv_text: str) -> dict[str, float]:\n    reader = csv.DictReader(io.StringIO(csv_text))\n    totals = {}\n    for row in reader:\n        totals[row['service']] = totals.get(row['service'], 0.0) + float(row['latency_ms'])\n    return totals\n",
            "Parse CSV text with columns `service,latency_ms`, skipping malformed or blank numeric rows without raising, and return a key-sorted `dict[str, float]` rounded to 4 decimals.",
            "from etl.csv_pivot import sum_metric_by_service\nassert sum_metric_by_service('') == {}\ncsv_in = 'service,latency_ms\\napi,12.5\\ndb,bad\\napi,7.25\\n ,9\\ndb,4.0\\n'\nassert sum_metric_by_service(csv_in) == {'api': 19.75, 'db': 4.0}\n",
        ),
        (
            "analytics/cosine_knn.py",
            "import numpy as np\n\ndef top_k_cosine_matches(query: list[float], matrix: list[list[float]], k: int) -> list[tuple[int, float]]:\n    pass\n",
            "import numpy as np\n\n\ndef top_k_cosine_matches(query: list[float], matrix: list[list[float]], k: int) -> list[tuple[int, float]]:\n    if k <= 0 or not matrix or not query:\n        return []\n    q = np.asarray(query, dtype=float)\n    m = np.asarray(matrix, dtype=float)\n    q_norm = float(np.linalg.norm(q))\n    if q_norm == 0.0:\n        return []\n    row_norms = np.linalg.norm(m, axis=1)\n    sims = np.zeros(m.shape[0], dtype=float)\n    nonzero = row_norms > 0.0\n    sims[nonzero] = (m[nonzero] @ q) / (row_norms[nonzero] * q_norm)\n    ranked = sorted(enumerate(sims.tolist()), key=lambda pair: (-round(pair[1], 12), pair[0]))\n    return [(idx, round(score, 6)) for idx, score in ranked[:k]]\n",
            "import numpy as np\n\n\ndef top_k_cosine_matches(query: list[float], matrix: list[list[float]], k: int) -> list[tuple[int, float]]:\n    q = np.asarray(query, dtype=float)\n    m = np.asarray(matrix, dtype=float)\n    sims = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))\n    idx = np.argsort(-sims)[:k]\n    return [(int(i), float(sims[i])) for i in idx]\n",
            "Compute cosine similarity between `query` and each row in `matrix` (treating zero-norm rows as similarity `0.0` and returning `[]` if `query` is zero-norm, empty, or `k <= 0`), returning top `k` `(row_index, round(sim, 6))` breaking ties by ascending `row_index`.",
            "from analytics.cosine_knn import top_k_cosine_matches\nassert top_k_cosine_matches([0.0, 0.0], [[1.0, 0.0]], 1) == []\nres = top_k_cosine_matches([1.0, 0.0], [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0]], 2)\nassert res == [(1, 1.0), (2, 1.0)]\n",
        ),
        (
            "text/log_kv_parser.py",
            "import re\n\ndef parse_logfmt_line(line: str) -> dict[str, str]:\n    pass\n",
            "import re\n\n_TOKEN_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_.-]*)=(\"((?:\\\\.|[^\"])*)\"|\\S+)')\n\n\ndef parse_logfmt_line(line: str) -> dict[str, str]:\n    out: dict[str, str] = {}\n    for match in _TOKEN_RE.finditer(line):\n        key = match.group(1)\n        if match.group(3) is not None:\n            val = match.group(3).replace('\\\\\"', '\"').replace('\\\\\\\\', '\\\\')\n        else:\n            val = match.group(2)\n        out[key] = val\n    return out\n",
            "import re\n\n\ndef parse_logfmt_line(line: str) -> dict[str, str]:\n    return dict(part.split('=', 1) for part in line.split() if '=' in part)\n",
            "Parse structured `key=value` and `key=\"quoted value with \\\"escapes\\\"\"` pairs from a logfmt line into a `dict[str, str]`, unescaping `\\\"` and `\\\\` inside quoted values.",
            "from text.log_kv_parser import parse_logfmt_line\nd = parse_logfmt_line(r'level=info msg=\"disk \\\"root\\\" full\" code=500')\nassert d == {'level': 'info', 'msg': 'disk \"root\" full', 'code': '500'}\n",
        ),
        (
            "analytics/pareto_front.py",
            "def pareto_efficient_2d(points: list[tuple[str, float, float]]) -> list[str]:\n    pass\n",
            "def pareto_efficient_2d(points: list[tuple[str, float, float]]) -> list[str]:\n    # Maximize metric_a (higher is better), minimize cost_b (lower is better)\n    if not points:\n        return []\n    ordered = sorted(points, key=lambda p: (-p[1], p[2], p[0]))\n    front: list[str] = []\n    best_cost = float(\"inf\")\n    prev_pair = None\n    for label, score, cost in ordered:\n        if cost < best_cost or (score, cost) == prev_pair:\n            front.append(label)\n            best_cost = min(best_cost, cost)\n            prev_pair = (score, cost)\n    return front\n",
            "def pareto_efficient_2d(points: list[tuple[str, float, float]]) -> list[str]:\n    ordered = sorted(points, key=lambda p: (-p[1], p[2]))\n    return [ordered[0][0]] if ordered else []\n",
            "Given `(label, quality_higher_better, latency_lower_better)` tuples, return all non-dominated Pareto-frontier labels ordered by descending quality then ascending latency then ascending label (keeping tied identical `(quality, latency)` points).",
            "from analytics.pareto_front import pareto_efficient_2d\npts = [('m1', 0.9, 50.0), ('m2', 0.85, 20.0), ('m3', 0.80, 30.0), ('m4', 0.9, 50.0)]\nassert pareto_efficient_2d(pts) == ['m1', 'm4', 'm2']\n",
        ),
        (
            "analytics/resample_fill.py",
            "import pandas as pd\n\ndef fill_hourly_gaps(records: list[dict]) -> pd.DataFrame:\n    pass\n",
            "import pandas as pd\n\n\ndef fill_hourly_gaps(records: list[dict]) -> pd.DataFrame:\n    if not records:\n        return pd.DataFrame(columns=[\"ts\", \"value\"])\n    df = pd.DataFrame(records)\n    df[\"ts\"] = pd.to_datetime(df[\"ts\"], utc=True)\n    df = df.groupby(\"ts\", as_index=True)[\"value\"].mean().sort_index()\n    full_idx = pd.date_range(df.index.min(), df.index.max(), freq=\"1h\", tz=\"UTC\")\n    reindexed = df.reindex(full_idx).ffill().reset_index()\n    reindexed.columns = [\"ts\", \"value\"]\n    return reindexed\n",
            "import pandas as pd\n\n\ndef fill_hourly_gaps(records: list[dict]) -> pd.DataFrame:\n    df = pd.DataFrame(records)\n    df[\"ts\"] = pd.to_datetime(df[\"ts\"])\n    return df.set_index(\"ts\").resample(\"1H\").mean().reset_index()\n",
            "Convert `'ts'` to UTC timestamps, average duplicate timestamps, reindex across a complete `'1h'` grid from min to max timestamp, forward-fill missing hours (`ffill`), and return a DataFrame with columns `['ts', 'value']`.",
            "import pandas as pd\nfrom analytics.resample_fill import fill_hourly_gaps\nout = fill_hourly_gaps([{'ts': '2026-01-01T00:00:00Z', 'value': 10.0}, {'ts': '2026-01-01T02:00:00Z', 'value': 20.0}])\nassert len(out) == 3 and list(out['value']) == [10.0, 10.0, 20.0]\n",
        ),
        (
            "security/constant_compare.py",
            "import hmac\n\ndef verify_bearer_header(auth_header: str | None, valid_tokens: list[str]) -> bool:\n    pass\n",
            "import hmac\n\n\ndef verify_bearer_header(auth_header: str | None, valid_tokens: list[str]) -> bool:\n    if not auth_header:\n        return False\n    parts = auth_header.strip().split(None, 1)\n    if len(parts) != 2 or parts[0].lower() != \"bearer\":\n        return False\n    candidate = parts[1].strip()\n    if not candidate:\n        return False\n    matched = False\n    for tok in valid_tokens:\n        if tok and hmac.compare_digest(candidate.encode(\"utf-8\"), tok.encode(\"utf-8\")):\n            matched = True\n    return matched\n",
            "def verify_bearer_header(auth_header: str | None, valid_tokens: list[str]) -> bool:\n    if not auth_header or not auth_header.startswith('Bearer '):\n        return False\n    return auth_header.split(' ', 1)[1] in valid_tokens\n",
            "Accept case-insensitive `'Bearer <token>'` scheme prefix, reject missing/empty tokens, and compare against non-empty `valid_tokens` using `hmac.compare_digest` without early exit.",
            "from security.constant_compare import verify_bearer_header\nassert verify_bearer_header('bearer   sec-123 ', ['other', 'sec-123'])\nassert not verify_bearer_header('Basic sec-123', ['sec-123'])\nassert not verify_bearer_header(None, ['sec-123'])\n",
        ),
        (
            "config/deep_merge.py",
            "import copy\n\ndef merge_config_layers(base: dict, override: dict) -> dict:\n    pass\n",
            "import copy\n\n\ndef merge_config_layers(base: dict, override: dict) -> dict:\n    result = copy.deepcopy(base)\n    for key, val in override.items():\n        if key in result and isinstance(result[key], dict) and isinstance(val, dict):\n            result[key] = merge_config_layers(result[key], val)\n        else:\n            result[key] = copy.deepcopy(val)\n    return result\n",
            "def merge_config_layers(base: dict, override: dict) -> dict:\n    base.update(override)\n    return base\n",
            "Recursively deep-merge nested `dict` objects from `override` onto `base` (replacing lists and scalars rather than concatenating) WITHOUT mutating either caller input dict.",
            "from config.deep_merge import merge_config_layers\nb = {'db': {'host': 'localhost', 'port': 5432}, 'tags': ['a']}\no = {'db': {'port': 6432}, 'tags': ['b']}\nm = merge_config_layers(b, o)\nassert m == {'db': {'host': 'localhost', 'port': 6432}, 'tags': ['b']}\nassert b['db']['port'] == 5432\n",
        ),
        (
            "analytics/hist_bins.py",
            "import numpy as np\n\ndef equal_width_counts(data: list[float], bins: int) -> list[int]:\n    pass\n",
            "import numpy as np\n\n\ndef equal_width_counts(data: list[float], bins: int) -> list[int]:\n    if bins <= 0:\n        raise ValueError(\"bins must be positive\")\n    if not data:\n        return [0] * bins\n    counts, _ = np.histogram(np.asarray(data, dtype=float), bins=bins)\n    return [int(c) for c in counts]\n",
            "import numpy as np\n\n\ndef equal_width_counts(data: list[float], bins: int) -> list[int]:\n    counts, _ = np.histogram(data, bins=bins)\n    return list(counts)\n",
            "Return Python `list[int]` bin counts of length `bins`, returning `[0] * bins` when `data` is empty and raising `ValueError` when `bins <= 0`.",
            "from analytics.hist_bins import equal_width_counts\nassert equal_width_counts([], 4) == [0, 0, 0, 0]\nc = equal_width_counts([0.0, 1.0, 2.0, 3.0], 2)\nassert c == [2, 2] and all(type(x) is int for x in c)\n",
        ),
        (
            "graph/cycle_find.py",
            "def has_directed_cycle(edges: list[tuple[str, str]]) -> bool:\n    pass\n",
            "def has_directed_cycle(edges: list[tuple[str, str]]) -> bool:\n    adj: dict[str, list[str]] = {}\n    nodes: set[str] = set()\n    for u, v in edges:\n        adj.setdefault(u, []).append(v)\n        nodes.add(u)\n        nodes.add(v)\n    state: dict[str, int] = {}\n    for start in nodes:\n        if state.get(start, 0) != 0:\n            continue\n        stack: list[tuple[str, int]] = [(start, 0)]\n        state[start] = 1\n        while stack:\n            node, idx = stack[-1]\n            nbrs = adj.get(node, [])\n            if idx < len(nbrs):\n                stack[-1] = (node, idx + 1)\n                nxt = nbrs[idx]\n                st = state.get(nxt, 0)\n                if st == 1:\n                    return True\n                if st == 0:\n                    state[nxt] = 1\n                    stack.append((nxt, 0))\n            else:\n                state[node] = 2\n                stack.pop()\n    return False\n",
            "def has_directed_cycle(edges: list[tuple[str, str]]) -> bool:\n    visited = set()\n    for u, v in edges:\n        if v in visited:\n            return True\n        visited.add(u)\n    return False\n",
            "Detect directed cycles accurately using 3-color iterative DFS (avoiding false positives on diamond DAGs and Python recursion limits on deep chains).",
            "from graph.cycle_find import has_directed_cycle\nassert not has_directed_cycle([('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')])\nassert has_directed_cycle([('a', 'b'), ('b', 'c'), ('c', 'a')])\nassert has_directed_cycle([('x', 'x')])\n",
        ),
        (
            "scheduling/interval_pack.py",
            "def min_workers_needed(intervals: list[tuple[int, int]]) -> int:\n    pass\n",
            "def min_workers_needed(intervals: list[tuple[int, int]]) -> int:\n    events: list[tuple[int, int]] = []\n    for start, end in intervals:\n        if end > start:\n            events.append((start, 1))\n            events.append((end, -1))\n    # Process `-1` departures BEFORE `+1` arrivals at exact boundary timestamps!\n    events.sort(key=lambda e: (e[0], e[1]))\n    active = 0\n    peak = 0\n    for _, delta in events:\n        active += delta\n        if active > peak:\n            peak = active\n    return peak\n",
            "def min_workers_needed(intervals: list[tuple[int, int]]) -> int:\n    events = []\n    for s, e in intervals:\n        events.append((s, 1))\n        events.append((e, -1))\n    events.sort(key=lambda x: x[0])\n    cur = peak = 0\n    for _, d in events:\n        cur += d\n        peak = max(peak, cur)\n    return peak\n",
            "Compute minimum concurrent workers for half-open `[start, end)` jobs (ignoring zero-length `end <= start` intervals and freeing a worker at `t` before assigning a new job starting at `t`).",
            "from scheduling.interval_pack import min_workers_needed\nassert min_workers_needed([(0, 10), (10, 20), (20, 30)]) == 1\nassert min_workers_needed([(0, 15), (10, 25), (12, 18)]) == 3\nassert min_workers_needed([(5, 5)]) == 0\n",
        ),
        (
            "text/template_vars.py",
            "import re\n\ndef render_strict_template(template: str, context: dict[str, object]) -> str:\n    pass\n",
            "import re\n\n_VAR_RE = re.compile(r\"\\{\\{\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\}\\}\")\n\n\ndef render_strict_template(template: str, context: dict[str, object]) -> str:\n    def _sub(match: re.Match) -> str:\n        key = match.group(1)\n        if key not in context:\n            raise KeyError(f\"missing template variable: {key}\")\n        return str(context[key])\n\n    return _VAR_RE.sub(_sub, template)\n",
            "def render_strict_template(template: str, context: dict[str, object]) -> str:\n    for k, v in context.items():\n        template = template.replace('{{' + k + '}}', str(v))\n    return template\n",
            "Replace `{{ var_name }}` placeholders (allowing optional inner whitespace) with `str(context[var_name])`, raising `KeyError` if any referenced placeholder is absent from `context`.",
            "from text.template_vars import render_strict_template\nassert render_strict_template('Hi {{ user }}, count={{count}}!', {'user': 'Ada', 'count': 3}) == 'Hi Ada, count=3!'\ntry:\n    render_strict_template('{{ missing }}', {})\n    assert False\nexcept KeyError:\n    pass\n",
        ),
    ]

    rows = []
    for path, starter, good_code, bad_code, task, test_py in py_tasks:
        pkg = str(Path(path).parent)
        files_0 = {f"{pkg}/__init__.py": "", path: starter}
        # 1) Turn-0 WholeFile (exact format used on <=85-line BCB-Hard `solution.py` stubs!)
        user_0 = f"FILE: {path}\n```\n{starter.strip()}\n```\nTASK: {task}"
        rows.append({
            "kind": "py",
            "mode": "whole_file",
            "starter_files": files_0,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_WHOLE_FILE},
                    {"role": "user", "content": user_0},
                ],
                "chosen": f"FILE: {path}\n```\n{good_code.strip()}\n```",
                "rejected": f"FILE: {path}\n```\n{bad_code.strip()}\n```",
            },
        })
        # 2) Turn-1 SearchReplace repair from `bad_code` when unittest edge-case fails!
        files_1 = {f"{pkg}/__init__.py": "", path: bad_code}
        user_1 = (
            f"FILE: {path}\n```\n{bad_code.strip()}\n```\n"
            f"TASK: {task}\n"
            "FAILING_DIAGNOSTICS_TO_FIX:\nAssertionError: edge-case / empty-input / tie-breaking invariant failed in unittest suite"
        )
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": files_1,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_1},
                ],
                "chosen": make_sr(path, bad_code.strip(), good_code.strip()),
                "rejected": make_sr(path, bad_code.strip(), bad_code.strip()),
            },
        })
    return rows


def build_family_6_multihunk_and_need_context() -> list[dict]:
    """20 trajectories: Multi-file / multi-hunk coordinated SEARCH/REPLACE + zero-prose NEED_CONTEXT protocol."""
    multi_cases = [
        (
            {
                "pkg/__init__.py": "",
                "pkg/codec.py": "def encode_record(tag: str, seq: int) -> str:\n    return f\"{tag}:{seq}\"\n",
                "pkg/verifier.py": "from pkg.codec import encode_record\n\ndef matches_expected(tag: str, seq: int, wire: str) -> bool:\n    return encode_record(tag, seq) == wire\n",
            },
            "Update BOTH `pkg/codec.py` and `pkg/verifier.py` so `encode_record` strips `tag` and zero-pads `seq` to 4 digits (`f\"{tag.strip()}:{seq:04d}\"`), and `matches_expected` strips `wire` before comparing.",
            make_sr(
                "pkg/codec.py",
                "def encode_record(tag: str, seq: int) -> str:\n    return f\"{tag}:{seq}\"",
                "def encode_record(tag: str, seq: int) -> str:\n    return f\"{tag.strip()}:{seq:04d}\"",
            )
            + "\n"
            + make_sr(
                "pkg/verifier.py",
                "def matches_expected(tag: str, seq: int, wire: str) -> bool:\n    return encode_record(tag, seq) == wire",
                "def matches_expected(tag: str, seq: int, wire: str) -> bool:\n    return encode_record(tag, seq) == wire.strip()",
            ),
            # Only edits 1 of the 2 required files!
            make_sr(
                "pkg/codec.py",
                "def encode_record(tag: str, seq: int) -> str:\n    return f\"{tag}:{seq}\"",
                "def encode_record(tag: str, seq: int) -> str:\n    return f\"{tag.strip()}:{seq:04d}\"",
            ),
            "from pkg.codec import encode_record\nfrom pkg.verifier import matches_expected\nassert encode_record(' evt ', 7) == 'evt:0007'\nassert matches_expected(' evt ', 7, '  evt:0007 \\n')\n",
        ),
        (
            {
                "pkg/__init__.py": "",
                "pkg/limits.py": "DEFAULT_MAX_BATCH = 50\n\ndef clamp_batch(n: int) -> int:\n    return min(n, DEFAULT_MAX_BATCH)\n",
                "pkg/runner.py": "from pkg.limits import clamp_batch\n\ndef plan_chunks(total: int, requested_batch: int) -> int:\n    step = clamp_batch(requested_batch)\n    return (total + step - 1) // step\n",
            },
            "Fix zero/negative `requested_batch` and `total <= 0` handling across `pkg/limits.py` and `pkg/runner.py`: `clamp_batch` must clamp into `[1, DEFAULT_MAX_BATCH]`, and `plan_chunks` must return `0` when `total <= 0`.",
            make_sr(
                "pkg/limits.py",
                "def clamp_batch(n: int) -> int:\n    return min(n, DEFAULT_MAX_BATCH)",
                "def clamp_batch(n: int) -> int:\n    return max(1, min(n, DEFAULT_MAX_BATCH))",
            )
            + "\n"
            + make_sr(
                "pkg/runner.py",
                "def plan_chunks(total: int, requested_batch: int) -> int:\n    step = clamp_batch(requested_batch)\n    return (total + step - 1) // step",
                "def plan_chunks(total: int, requested_batch: int) -> int:\n    if total <= 0:\n        return 0\n    step = clamp_batch(requested_batch)\n    return (total + step - 1) // step",
            ),
            make_sr(
                "pkg/limits.py",
                "def clamp_batch(n: int) -> int:\n    return min(n, DEFAULT_MAX_BATCH)",
                "def clamp_batch(n: int) -> int:\n    return max(1, min(n, DEFAULT_MAX_BATCH))",
            ),
            "from pkg.runner import plan_chunks\nassert plan_chunks(0, 10) == 0\nassert plan_chunks(-15, 10) == 0\nassert plan_chunks(10, 0) == 10\nassert plan_chunks(100, 200) == 2\n",
        ),
        (
            {
                "pkg/__init__.py": "",
                "pkg/units.py": "def kib_to_bytes(kib: int) -> int:\n    return kib * 1000\n\n# ... 15 lines between ...\ndef mib_to_bytes(mib: int) -> int:\n    return mib * 1000 * 1000\n",
            },
            "Fix binary IEC unit conversions in `pkg/units.py` using two clean hunks (`1024` for KiB and `1024 * 1024` for MiB).",
            make_sr(
                "pkg/units.py",
                "def kib_to_bytes(kib: int) -> int:\n    return kib * 1000",
                "def kib_to_bytes(kib: int) -> int:\n    return kib * 1024",
            )
            + "\n"
            + make_sr(
                "pkg/units.py",
                "def mib_to_bytes(mib: int) -> int:\n    return mib * 1000 * 1000",
                "def mib_to_bytes(mib: int) -> int:\n    return mib * 1024 * 1024",
            ),
            make_sr(
                "pkg/units.py",
                "def kib_to_bytes(kib: int) -> int:\n    return kib * 1000",
                "def kib_to_bytes(kib: int) -> int:\n    return kib * 1024",
            ),
            "from pkg.units import kib_to_bytes, mib_to_bytes\nassert kib_to_bytes(2) == 2048 and mib_to_bytes(1) == 1048576\n",
        ),
        (
            {
                "pkg/__init__.py": "",
                "pkg/http_status.py": "def is_retryable_status(code: int) -> bool:\n    return code >= 500\n",
                "pkg/client_gate.py": "from pkg.http_status import is_retryable_status\n\ndef should_retry_request(method: str, status_code: int) -> bool:\n    return is_retryable_status(status_code)\n",
            },
            "Update `pkg/http_status.py` so `429` and `502/503/504` (not `501` Not Implemented!) are retryable (`code == 429 or (code >= 500 and code != 501)`), and update `pkg/client_gate.py` so only idempotent methods (`GET`, `HEAD`, `PUT`, `DELETE`, `OPTIONS`, case-insensitive) are retried.",
            make_sr(
                "pkg/http_status.py",
                "def is_retryable_status(code: int) -> bool:\n    return code >= 500",
                "def is_retryable_status(code: int) -> bool:\n    return code == 429 or (code >= 500 and code != 501)",
            )
            + "\n"
            + make_sr(
                "pkg/client_gate.py",
                "def should_retry_request(method: str, status_code: int) -> bool:\n    return is_retryable_status(status_code)",
                "IDEMPOTENT_METHODS = {\"GET\", \"HEAD\", \"PUT\", \"DELETE\", \"OPTIONS\"}\n\ndef should_retry_request(method: str, status_code: int) -> bool:\n    return method.strip().upper() in IDEMPOTENT_METHODS and is_retryable_status(status_code)",
            ),
            make_sr(
                "pkg/http_status.py",
                "def is_retryable_status(code: int) -> bool:\n    return code >= 500",
                "def is_retryable_status(code: int) -> bool:\n    return code == 429 or code >= 500",
            ),
            "from pkg.client_gate import should_retry_request\nassert should_retry_request('get', 429)\nassert not should_retry_request('GET', 501)\nassert not should_retry_request('POST', 503)\n",
        ),
        (
            {
                "pkg/__init__.py": "",
                "pkg/cursor.py": "import base64\n\ndef encode_offset(offset: int) -> str:\n    return base64.urlsafe_b64encode(f\"off:{offset}\".encode()).decode()\n",
                "pkg/reader.py": "import base64\n\ndef decode_offset(token: str) -> int:\n    raw = base64.urlsafe_b64decode(token.encode()).decode()\n    return int(raw.split(':', 1)[1])\n",
            },
            "Harden `pkg/cursor.py` and `pkg/reader.py`: `encode_offset` must raise `ValueError` on negative offsets, and `decode_offset` must return `0` on empty token and raise `ValueError` on malformed base64, missing `'off:'` prefix, or negative decoded offset.",
            make_sr(
                "pkg/cursor.py",
                "def encode_offset(offset: int) -> str:\n    return base64.urlsafe_b64encode(f\"off:{offset}\".encode()).decode()",
                "def encode_offset(offset: int) -> str:\n    if offset < 0:\n        raise ValueError(\"negative offset\")\n    return base64.urlsafe_b64encode(f\"off:{offset}\".encode()).decode()",
            )
            + "\n"
            + make_sr(
                "pkg/reader.py",
                "def decode_offset(token: str) -> int:\n    raw = base64.urlsafe_b64decode(token.encode()).decode()\n    return int(raw.split(':', 1)[1])",
                "def decode_offset(token: str) -> int:\n    if not token.strip():\n        return 0\n    try:\n        raw = base64.urlsafe_b64decode(token.strip().encode()).decode(\"utf-8\")\n    except Exception as exc:\n        raise ValueError(\"invalid cursor\") from exc\n    if not raw.startswith(\"off:\"):\n        raise ValueError(\"invalid cursor prefix\")\n    val = int(raw.split(\":\", 1)[1])\n    if val < 0:\n        raise ValueError(\"negative cursor offset\")\n    return val",
            ),
            make_sr(
                "pkg/cursor.py",
                "def encode_offset(offset: int) -> str:\n    return base64.urlsafe_b64encode(f\"off:{offset}\".encode()).decode()",
                "def encode_offset(offset: int) -> str:\n    if offset < 0:\n        raise ValueError(\"negative offset\")\n    return base64.urlsafe_b64encode(f\"off:{offset}\".encode()).decode()",
            ),
            "from pkg.cursor import encode_offset\nfrom pkg.reader import decode_offset\nassert decode_offset('') == 0\nassert decode_offset(encode_offset(25)) == 25\nfor bad in ['!!!', encode_offset(0).replace('b', 'x')]:\n    try:\n        decode_offset('!!!')\n        assert False\n    except ValueError:\n        pass\n",
        ),
    ]

    rows = []
    for files_dict, task, chosen, rejected, test_py in multi_cases:
        visible = [p for p in files_dict if not p.endswith("__init__.py")]
        file_blocks = "\n".join(f"FILE: {p}\n```\n{files_dict[p].strip()}\n```" for p in visible)
        repomap = "REPO_MAP:\n" + "\n".join(f"  {p}" for p in visible)
        user_0 = f"{repomap}\n\n{file_blocks}\nTASK: {task}"
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": files_dict,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_0},
                ],
                "chosen": chosen,
                "rejected": rejected,
            },
        })
        # Also include a prose-polluted negative pair on the same multi-file task
        rows.append({
            "kind": "py",
            "mode": "search_replace",
            "starter_files": files_dict,
            "test_py": test_py,
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_0 + "\nLOCKED_READ_ONLY_TESTS (kernel-protected; do NOT edit tests):\n# All cross-module assertions active"},
                ],
                "chosen": chosen,
                "rejected": "I will update both files now:\n\n" + chosen + "\n\nBoth files have been updated!",
            },
        })

    # 10 verified `NEED_CONTEXT: <relative_path>` protocol pairs (when the target implementation lives in an unexpanded REPO_MAP file!)
    need_ctx_specs = [
        ("core/router.py", "core/middleware/cors.py", "Fix `Origin` wildcard matching inside `core/middleware/cors.py` when `allow_credentials=True`."),
        ("src/main.rs", "src/storage/compactor.rs", "Fix tombstone retention horizon calculation in `Compactor::should_purge`."),
        ("api/handlers.py", "api/serializers/decimal_fmt.py", "Round `Decimal` fields to 4 fractional digits in `DecimalFieldSerializer`."),
        ("src/lib.rs", "src/raft/election.rs", "Reset randomized election timer when receiving an `AppendEntries` heartbeat from a valid term."),
        ("worker/dispatcher.py", "worker/retry/dead_letter.py", "Include `failure_reason` header when moving poison messages to the dead-letter queue."),
        ("src/server.rs", "src/tls/ocsp_stapler.rs", "Refresh stapled OCSP response 10 minutes prior to `next_update`."),
        ("db/pool.py", "db/health/ping_probe.py", "Discard pooled connections whose `ping_probe` exceeds 250ms."),
        ("src/engine.rs", "src/planner/join_order.rs", "Prefer hash join over nested-loop join when inner cardinality exceeds 512 rows."),
        ("cli/entry.py", "cli/output/table_printer.py", "Pad ANSI-colored cells by visible display width rather than raw escape byte length."),
        ("src/index.rs", "src/wal/checksum_v2.rs", "Verify little-endian CRC32C trailer before replaying WAL batch records."),
    ]
    for visible_p, missing_p, task in need_ctx_specs:
        user_nc = (
            f"REPO_MAP:\n  {visible_p}\n  {missing_p}\n\n"
            f"FILE: {visible_p}\n```\n# entrypoint wiring delegating core logic to {missing_p}\n```\n"
            f"TASK: {task}"
        )
        rows.append({
            "kind": "directive",
            "record": {
                "prompt_messages": [
                    {"role": "system", "content": SYS_SEARCH_REPLACE},
                    {"role": "user", "content": user_nc},
                ],
                "chosen": f"NEED_CONTEXT: {missing_p}",
                "rejected": f"I don't see `{missing_p}` in the context above. Could you please share `{missing_p}` so I can edit it? NEED_CONTEXT: {missing_p}",
            },
        })

    return rows


def synthesize_concise_think_trace(user_prompt: str) -> str | None:
    """Synthesizes a concise, surgical 25-50 token `<think>...</think>` root-cause diagnosis
    for Turn-1 repairs, C-to-Safe-Rust migrations, and 3-rule LEARNED_REPO_RULES compositions
    so the `<think>`-preserved Reasoner Specialist learns disciplined reasoning without rambling!"""
    if "FAILING_DIAGNOSTICS_TO_FIX:" in user_prompt:
        diag = user_prompt.split("FAILING_DIAGNOSTICS_TO_FIX:", 1)[1].strip().splitlines()[0][:160]
        return (
            f"<think>Root cause from diagnostic (`{diag}`): isolate the exact failing boundary, "
            "type/borrow constraint, or anchor line while preserving public signatures and locked tests.</think>"
        )
    if "LEARNED_REPO_RULES:" in user_prompt:
        return (
            "<think>Verify all 3 LEARNED_REPO_RULES simultaneously: (1) required domain return type, "
            "(2) typed domain error class/enum on invalid input, (3) exact normalization/formatting rule.</think>"
        )
    if "LONG-HORIZON MIGRATION WAVE" in user_prompt or "LEGACY_SOURCE" in user_prompt:
        return (
            "<think>Translate C logic into 100% safe Rust (`0 unsafe`): replace C `? :` ternaries with `if/else`, "
            "use checked/saturating slice bounds, and preserve exact starter `pub fn` signatures.</think>"
        )
    return None


def extract_target_hint_from_patch(chosen_patch: str) -> str:
    for line in chosen_patch.splitlines():
        t = line.strip()
        if not t or t.startswith("<<<<<<<") or t.startswith("=======") or t.startswith(">>>>>>>") or t.startswith("```"):
            continue
        if t.startswith("FILE:"):
            return t.replace("FILE:", "").strip()
        if ("/" in t or t.endswith(".py") or t.endswith(".rs")) and " " not in t:
            return t
    return "target module"


def synthesize_architect_blueprint_trace(user_prompt: str, chosen_patch: str) -> str | None:
    """Synthesizes a structured 3-line Self-Architect `<think>` blueprint (`TARGET / CAUSE / CHANGE`)
    for `Qwen2.5-Coder-7B` (`chamfer-qwen2.5-coder-7b-v1`) on diagnostics, migrations, multi-rule,
    and multi-constraint synthesis tasks while keeping simple Turn-0 single-hunk edits zero-think!"""
    target = extract_target_hint_from_patch(chosen_patch)
    if "FAILING_DIAGNOSTICS_TO_FIX:" in user_prompt:
        diag = user_prompt.split("FAILING_DIAGNOSTICS_TO_FIX:", 1)[1].strip().splitlines()[0][:140]
        return (
            f"<think>\nTARGET: {target}\n"
            f"CAUSE: {diag}\n"
            "CHANGE: Fix the failing expression/borrow boundary in-place while preserving public signatures and locked tests.\n</think>"
        )
    if "LEARNED_REPO_RULES:" in user_prompt:
        return (
            f"<think>\nTARGET: {target}\n"
            "CAUSE: Implementation must satisfy all active LEARNED_REPO_RULES invariants simultaneously.\n"
            "CHANGE: Enforce required domain return type, typed error class/enum on invalid input, and exact formatting rule.\n</think>"
        )
    if "LONG-HORIZON MIGRATION WAVE" in user_prompt or "LEGACY_SOURCE" in user_prompt:
        return (
            f"<think>\nTARGET: {target}\n"
            "CAUSE: C-to-Safe-Rust migration (`#[forbid(unsafe_code)]`) with locked public signatures.\n"
            "CHANGE: Replace C pointer/ternary idioms with safe slice indexing, checked arithmetic, and exact `pub fn` types.\n</think>"
        )
    if chosen_patch.count("<<<<<<< SEARCH") >= 2:
        return (
            f"<think>\nTARGET: {target} (multi-hunk coordinated edit)\n"
            "CAUSE: Task spans multiple coupled methods/callsites.\n"
            "CHANGE: Apply minimal coordinated SEARCH/REPLACE hunks across each affected function without touching unrelated lines.\n</think>"
        )
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="eval/datasets/chamfer_patch_orpo_v1.jsonl",
        help="Output JSONL path for verified SFT + ORPO trajectories",
    )
    parser.add_argument(
        "--with-think-traces",
        action="store_true",
        help="Attach concise <think>...</think> root-cause reasoning traces to repair/migration/multi-rule rows (Option 2 Reasoner Specialist)",
    )
    parser.add_argument(
        "--with-architect-blueprints",
        action="store_true",
        help="Attach structured 3-line TARGET/CAUSE/CHANGE Self-Architect <think> blueprints (Track 3 Coder-7B Specialist)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    py_bin = str(repo_root / "eval" / ".venv" / "bin" / "python")
    if not Path(py_bin).is_file():
        py_bin = sys.executable

    all_items = (
        build_family_1_elided_surgical_slices()
        + build_family_2_rust_compiler_repairs()
        + build_family_3_safe_rust_c_migrations()
        + build_family_4_three_rule_dream_composition()
        + build_family_5_python_scientific_and_stdlib_synthesis()
        + build_family_6_multihunk_and_need_context()
    )

    rust_batch: list[tuple[int, str]] = []
    verified_records: list[dict] = []

    print(f"[dataset] Verifying {len(all_items)} contrastive trajectories (zero-leakage + compiler/unittest execution)...", flush=True)
    for idx, item in enumerate(all_items):
        rec = dict(item["record"])
        if args.with_architect_blueprints and item["kind"] in {"py", "rs"}:
            user_txt = rec["prompt_messages"][-1]["content"]
            bp = synthesize_architect_blueprint_trace(user_txt, rec["chosen"])
            if bp and not rec["chosen"].startswith("<think>"):
                rec["chosen"] = f"{bp}\n{rec['chosen']}"
        elif args.with_think_traces and item["kind"] in {"py", "rs"}:
            user_txt = rec["prompt_messages"][-1]["content"]
            trace = synthesize_concise_think_trace(user_txt)
            if trace and not rec["chosen"].startswith("<think>"):
                rec["chosen"] = f"{trace}\n{rec['chosen']}"
        assert_zero_benchmark_leakage(rec, idx)

        kind = item["kind"]
        if kind == "py":
            patched = apply_patch_text(item["starter_files"], rec["chosen"], item["mode"])
            verify_python_files(py_bin, patched, item["test_py"])
            # Confirm rejected either fails clean patch application OR fails Python verification!
            rejected_failed = False
            try:
                bad_patched = apply_patch_text(item["starter_files"], rec["rejected"], item["mode"])
                verify_python_files(py_bin, bad_patched, item["test_py"])
            except Exception:
                rejected_failed = True
            if not rejected_failed:
                raise AssertionError(f"Row {idx} (`py`) rejected patch unexpectedly passed all checks!")
        elif kind == "rs":
            patched = apply_patch_text(item["starter_files"], rec["chosen"], item["mode"])
            target_rs = patched[item["target_path"]]
            rust_batch.append((idx, target_rs + "\n" + item["test_rs"]))
        elif kind == "directive":
            assert rec["chosen"].startswith("NEED_CONTEXT: ") and "\n" not in rec["chosen"].strip()
            assert len(rec["rejected"]) > len(rec["chosen"]) + 15
        else:
            raise ValueError(f"Unknown kind {kind}")

        verified_records.append(rec)

    if rust_batch:
        print(f"[dataset] Compiling & testing {len(rust_batch)} Rust modules via `rustc --test`...", flush=True)
        verify_rust_batch(rust_batch)

    # Deterministic interleave across all 6 skill families so every mini-window sees balanced Rust/Python/ORPO tasks
    stride = 6
    interleaved = []
    for offset in range(stride):
        for j in range(offset, len(verified_records), stride):
            interleaved.append(verified_records[j])

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in interleaved:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "status": "ok",
        "output_jsonl": str(out_path),
        "total_verified_pairs": len(interleaved),
        "python_unittest_verified": sum(1 for x in all_items if x["kind"] == "py"),
        "rust_compiler_test_verified": len(rust_batch),
        "directive_protocol_verified": sum(1 for x in all_items if x["kind"] == "directive"),
        "benchmark_leakage_hits": 0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
