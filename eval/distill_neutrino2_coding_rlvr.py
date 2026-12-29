#!/usr/bin/env python3
"""
Chamfer Path-1 Zero-Cost On-Policy Teacher-Student RLVR Distillation (Coding).

Distills compiler- and unit-test-verified `SEARCH/REPLACE` coding trajectories from
`FermionResearch/Neutrino-2` (Teacher, with adaptive `reasoning_effort`) into
`chamfer-qwen3-coder-30b-k64-v1` (Student, `32-51 tok/s` Suffix GEMM):

  1. 36 strictly benchmark-disjoint executable coding tasks (18 Rust `rustc --test` +
     18 Python `unittest`) with realistic buggy/stub starter files requiring exact
     `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` edits. Zero overlap with Aider Polyglot,
     BigCodeBench-Hard, SWE-bench Verified, CRUST-Bench, or Fast Coding Eval.
  2. Stage 1 (On-Policy Student Rollout): Runs `chamfer-qwen3-coder-30b-k64-v1` on all
     36 tasks, applies its patch, and executes `rustc --test` / `unittest`. Every failing
     patch (syntax error, malformed SEARCH/REPLACE, compiler error, or assertion fail)
     is captured as `rejected`.
  3. Stage 2 (Verified Teacher RLVR Rollout): Runs `fermion/neutrino-2` (`effort=none`,
     escalating to `effort=low` -> `effort=medium` with real compiler/UT diagnostics on
     failure!). Accepts ONLY patches that apply cleanly AND pass 100% of unit tests as
     `chosen`!
  4. Emits an on-policy ORPO + verified SFT-anchor JSONL dataset ready for
     `presets/chamfer_mlx_tuner.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SYS_SEARCH_REPLACE = (
    "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY plain-text file edits—no prose, no JSON.\n"
    "If a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\n"
    "For each edit, write the relative file path on its own line followed immediately by:\n"
    "<<<<<<< SEARCH\n"
    "<exact lines to replace>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE"
)


def build_coding_rlvr_tasks() -> List[Dict[str, Any]]:
    """36 strictly benchmark-disjoint executable tasks (18 Rust + 18 Python)."""
    tasks: List[Dict[str, Any]] = []

    # ---------------- 18 RUST TASKS (`rustc --test`) ----------------
    tasks.append({
        "id": "rs_01_map_stateful",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `map_stateful` in `src/lib.rs` so it accepts any `FnMut(&mut S, T) -> U` closure, threads mutable state across `items`, and collects mapped outputs without requiring `Copy` or `Clone` on `T` or `U`.",
        "starter": (
            "pub fn map_stateful<T, U, S, F>(items: Vec<T>, init: S, f: F) -> Vec<U>\n"
            "where\n"
            "    F: FnMut(&mut S, T) -> U,\n"
            "{\n"
            "    let _ = (items, init, f);\n"
            "    Vec::new()\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn running_prefix_and_move_only() {\n"
            "        struct Boxed(i32);\n"
            "        let out = map_stateful(vec![Boxed(2), Boxed(5), Boxed(3)], 0i32, |acc, b| {\n"
            "            *acc += b.0;\n"
            "            *acc\n"
            "        });\n"
            "        assert_eq!(out, vec![2, 7, 10]);\n"
            "    }\n"
            "    #[test]\n    fn empty_input() {\n"
            "        let out: Vec<i32> = map_stateful(Vec::<i32>::new(), 10, |s, x| { *s += x; *s });\n"
            "        assert!(out.is_empty());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_02_interval_merge",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Fix `merge_intervals` in `src/lib.rs` to normalize inverted `(a, b)` where `a > b` by swapping, sort ascending, and merge overlapping or immediately adjacent (`end + 1 >= next_start`) inclusive intervals.",
        "starter": (
            "pub fn merge_intervals(intervals: &[(i64, i64)]) -> Vec<(i64, i64)> {\n"
            "    intervals.to_vec()\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn merges_overlap_adjacent_and_inverted() {\n"
            "        assert_eq!(merge_intervals(&[(5, 3), (6, 8), (10, 12), (1, 2)]), vec![(1, 8), (10, 12)]);\n"
            "        assert_eq!(merge_intervals(&[]), vec![] as Vec<(i64, i64)>);\n"
            "        assert_eq!(merge_intervals(&[(-5, -3), (-2, 0)]), vec![(-5, 0)]);\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_03_rle_codec",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `rle_encode` (consecutive runs of length > 1 prefixed with decimal count, length 1 emitted bare; works on UTF-8 chars) and `rle_decode` (returning `Err` on trailing digits without char or zero count) in `src/lib.rs`.",
        "starter": (
            "pub fn rle_encode(input: &str) -> String {\n"
            "    input.to_string()\n"
            "}\n\n"
            "pub fn rle_decode(input: &str) -> Result<String, &'static str> {\n"
            "    Ok(input.to_string())\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn roundtrip_and_errors() {\n"
            "        assert_eq!(rle_encode(\"AAABBC\"), \"3A2BC\");\n"
            "        assert_eq!(rle_encode(\"\"), \"\");\n"
            "        assert_eq!(rle_decode(\"3A2BC\").unwrap(), \"AAABBC\");\n"
            "        assert_eq!(rle_decode(\"12a\").unwrap(), \"aaaaaaaaaaaa\");\n"
            "        assert!(rle_decode(\"3\").is_err());\n"
            "        assert!(rle_decode(\"0A\").is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_04_token_bucket",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `TokenBucket::try_acquire(&mut self, now_ms: u64, cost: u64) -> bool` in `src/lib.rs`. Refill at `refill_per_sec` tokens per 1000ms (integer floor), cap at `capacity`, ignore backwards timestamps, and deduct `cost` only if available.",
        "starter": (
            "pub struct TokenBucket {\n"
            "    capacity: u64,\n"
            "    tokens: u64,\n"
            "    refill_per_sec: u64,\n"
            "    last_ms: u64,\n"
            "}\n\n"
            "impl TokenBucket {\n"
            "    pub fn new(capacity: u64, refill_per_sec: u64, start_ms: u64) -> Self {\n"
            "        Self { capacity, tokens: capacity, refill_per_sec, last_ms: start_ms }\n"
            "    }\n"
            "    pub fn try_acquire(&mut self, now_ms: u64, cost: u64) -> bool {\n"
            "        let _ = (now_ms, cost);\n"
            "        false\n"
            "    }\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn refill_and_cap() {\n"
            "        let mut b = TokenBucket::new(10, 5, 1000);\n"
            "        assert!(b.try_acquire(1000, 8));\n"
            "        assert!(!b.try_acquire(1100, 5));\n"
            "        assert!(b.try_acquire(2000, 7));\n"
            "        assert!(!b.try_acquire(1500, 1));\n"
            "        assert!(b.try_acquire(9000, 10));\n"
            "        assert!(!b.try_acquire(9000, 1));\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_05_semver_parse",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `SemVer::parse` in `src/lib.rs` accepting strictly `MAJOR.MINOR.PATCH` non-negative integers with NO leading zeros (except single `'0'`), no whitespace, and no `+`/`-` signs.",
        "starter": (
            "#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]\n"
            "pub struct SemVer { pub major: u64, pub minor: u64, pub patch: u64 }\n\n"
            "impl SemVer {\n"
            "    pub fn parse(s: &str) -> Result<Self, &'static str> {\n"
            "        let _ = s;\n"
            "        Err(\"unimplemented\")\n"
            "    }\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn valid_and_invalid_semver() {\n"
            "        assert_eq!(SemVer::parse(\"0.1.2\").unwrap(), SemVer { major: 0, minor: 1, patch: 2 });\n"
            "        assert!(SemVer::parse(\"1.10.0\").unwrap() > SemVer::parse(\"1.2.9\").unwrap());\n"
            "        assert!(SemVer::parse(\"01.2.3\").is_err());\n"
            "        assert!(SemVer::parse(\"1.2\").is_err());\n"
            "        assert!(SemVer::parse(\"+1.2.3\").is_err());\n"
            "        assert!(SemVer::parse(\"1.2.3 \").is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_06_rpn_eval",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `eval_rpn(expr: &str) -> Result<i64, &'static str>` supporting whitespace-separated signed integers and `+`, `-`, `*`, `/` (truncating toward zero). Return `Err` on division by zero, unknown token, underflow, or leftover stack items.",
        "starter": (
            "pub fn eval_rpn(expr: &str) -> Result<i64, &'static str> {\n"
            "    let _ = expr;\n"
            "    Err(\"unimplemented\")\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn rpn_cases() {\n"
            "        assert_eq!(eval_rpn(\"3 4 + 2 * 7 /\").unwrap(), 2);\n"
            "        assert_eq!(eval_rpn(\"-10 3 /\").unwrap(), -3);\n"
            "        assert!(eval_rpn(\"4 0 /\").is_err());\n"
            "        assert!(eval_rpn(\"1 2\").is_err());\n"
            "        assert!(eval_rpn(\"+\").is_err());\n"
            "        assert!(eval_rpn(\"\").is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_07_sliding_max",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `sliding_window_max(nums: &[i32], k: usize) -> Vec<i32>` in `src/lib.rs` returning the maximum of each contiguous window of length `k` (empty vec if `k == 0` or `k > nums.len()`).",
        "starter": (
            "pub fn sliding_window_max(nums: &[i32], k: usize) -> Vec<i32> {\n"
            "    let _ = (nums, k);\n"
            "    Vec::new()\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn window_max_cases() {\n"
            "        assert_eq!(sliding_window_max(&[1, 3, -1, -3, 5, 3, 6, 7], 3), vec![3, 3, 5, 5, 6, 7]);\n"
            "        assert_eq!(sliding_window_max(&[4, 2], 0), vec![] as Vec<i32>);\n"
            "        assert_eq!(sliding_window_max(&[4, 2], 5), vec![] as Vec<i32>);\n"
            "        assert_eq!(sliding_window_max(&[-5, -2, -8], 2), vec![-2, -2]);\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_08_csv_line",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `parse_csv_line(line: &str) -> Result<Vec<String>, &'static str>` in `src/lib.rs` handling commas inside double-quoted fields, escaped `\"\"` inside quotes, empty fields (including trailing comma), and returning `Err` on unclosed quotes.",
        "starter": (
            "pub fn parse_csv_line(line: &str) -> Result<Vec<String>, &'static str> {\n"
            "    Ok(line.split(',').map(|s| s.to_string()).collect())\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn csv_parsing() {\n"
            "        assert_eq!(parse_csv_line(r#\"a,\"b,c\",\"d\"\"e\",\"#).unwrap(), vec![\"a\", \"b,c\", \"d\\\"e\", \"\"]);\n"
            "        assert_eq!(parse_csv_line(\"\").unwrap(), vec![\"\"]);\n"
            "        assert!(parse_csv_line(r#\"a,\"unclosed\"#).is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_09_min_coins_dp",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `min_coins(coins: &[u32], amount: u32) -> Option<usize>` in `src/lib.rs` using dynamic programming to return the fewest coins summing to `amount` (`Some(0)` for `amount == 0`, ignoring `0`-value coins, `None` if impossible).",
        "starter": (
            "pub fn min_coins(coins: &[u32], amount: u32) -> Option<usize> {\n"
            "    let _ = (coins, amount);\n"
            "    None\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn dp_coin_change() {\n"
            "        assert_eq!(min_coins(&[1, 3, 4], 6), Some(2));\n"
            "        assert_eq!(min_coins(&[2, 5], 3), None);\n"
            "        assert_eq!(min_coins(&[0, 5], 0), Some(0));\n"
            "        assert_eq!(min_coins(&[0, 5], 10), Some(2));\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_10_topo_sort",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `topo_sort(nodes: &[&str], edges: &[(&str, &str)]) -> Result<Vec<String>, &'static str>` where `(a, b)` means `a` must come before `b`. Break ties lexicographically ascending and return `Err` if a cycle exists.",
        "starter": (
            "pub fn topo_sort(nodes: &[&str], edges: &[(&str, &str)]) -> Result<Vec<String>, &'static str> {\n"
            "    let _ = (nodes, edges);\n"
            "    Err(\"unimplemented\")\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn lex_order_and_cycle() {\n"
            "        let res = topo_sort(&[\"c\", \"a\", \"b\", \"d\"], &[(\"b\", \"d\"), (\"a\", \"d\")]).unwrap();\n"
            "        assert_eq!(res, vec![\"a\", \"b\", \"c\", \"d\"]);\n"
            "        assert!(topo_sort(&[\"a\", \"b\"], &[(\"a\", \"b\"), (\"b\", \"a\")]).is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_11_balanced_quotes",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `is_balanced_code(src: &str) -> bool` checking balanced `()`, `[]`, `{}` while ignoring any brackets inside single `'...'` or double `\"...\"` string literals (respecting `\\` escapes). Unclosed quotes return `false`.",
        "starter": (
            "pub fn is_balanced_code(src: &str) -> bool {\n"
            "    let _ = src;\n"
            "    false\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn ignores_quoted_brackets() {\n"
            "        assert!(is_balanced_code(r#\"fn f() { let s = \"([{\\\"]\"; let c = '['; }\"#));\n"
            "        assert!(!is_balanced_code(\"fn f() { ( ] }\"));\n"
            "        assert!(!is_balanced_code(\"let s = \\\"unclosed;\"));\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_12_lru_cache",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement a fixed-capacity `LruCache<K, V>` (`new`, `get(&mut self, k: &K) -> Option<&V>`, `put(&mut self, k: K, v: V)`) in `src/lib.rs` evicting the least-recently-used key when full (capacity 0 stores nothing).",
        "starter": (
            "pub struct LruCache<K, V> {\n"
            "    cap: usize,\n"
            "    items: Vec<(K, V)>,\n"
            "}\n\n"
            "impl<K: Eq, V> LruCache<K, V> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        Self { cap, items: Vec::new() }\n"
            "    }\n"
            "    pub fn get(&mut self, _k: &K) -> Option<&V> {\n"
            "        None\n"
            "    }\n"
            "    pub fn put(&mut self, _k: K, _v: V) {}\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn lru_eviction() {\n"
            "        let mut c = LruCache::new(2);\n"
            "        c.put(\"a\", 1);\n"
            "        c.put(\"b\", 2);\n"
            "        assert_eq!(c.get(&\"a\"), Some(&1));\n"
            "        c.put(\"c\", 3);\n"
            "        assert_eq!(c.get(&\"b\"), None);\n"
            "        assert_eq!(c.get(&\"a\"), Some(&1));\n"
            "        assert_eq!(c.get(&\"c\"), Some(&3));\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_13_matrix_transpose",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `transpose<T: Clone>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, &'static str>` in `src/lib.rs`. Return `Ok(vec![])` for empty input or empty rows, and `Err` if rows have unequal lengths.",
        "starter": (
            "pub fn transpose<T: Clone>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, &'static str> {\n"
            "    let _ = mat;\n"
            "    Err(\"unimplemented\")\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn transpose_rect_and_jagged() {\n"
            "        assert_eq!(transpose(&[vec![1, 2, 3], vec![4, 5, 6]]).unwrap(), vec![vec![1, 4], vec![2, 5], vec![3, 6]]);\n"
            "        assert!(transpose(&[vec![1, 2], vec![3]]).is_err());\n"
            "        assert_eq!(transpose::<i32>(&[]).unwrap(), Vec::<Vec<i32>>::new());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_14_slugify",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `slugify(s: &str) -> String` in `src/lib.rs`: lowercase ASCII alphanumerics kept, insert `-` between camelCase transitions (`aB` -> `a-b`), replace runs of non-alphanumerics with a single `-`, and trim leading/trailing `-`.",
        "starter": (
            "pub fn slugify(s: &str) -> String {\n"
            "    s.to_lowercase()\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn slug_cases() {\n"
            "        assert_eq!(slugify(\"  HelloWorld__v2!  \"), \"hello-world-v2\");\n"
            "        assert_eq!(slugify(\"parseHTTPUrl\"), \"parse-http-url\");\n"
            "        assert_eq!(slugify(\"---\"), \"\");\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_15_circuit_breaker",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `CircuitBreaker` (`Closed`, `Open`, `HalfOpen`) in `src/lib.rs`. After `fail_threshold` consecutive failures in `Closed`, switch to `Open` until `cooldown_ms` has elapsed (`allow(now_ms)` transitions to `HalfOpen` and allows 1 probe). Success in `HalfOpen` resets to `Closed`; failure re-opens.",
        "starter": (
            "#[derive(Debug, PartialEq, Eq, Clone, Copy)]\n"
            "pub enum State { Closed, Open, HalfOpen }\n\n"
            "pub struct CircuitBreaker {\n"
            "    pub state: State,\n"
            "    fail_threshold: u32,\n"
            "    cooldown_ms: u64,\n"
            "    failures: u32,\n"
            "    opened_at_ms: u64,\n"
            "}\n\n"
            "impl CircuitBreaker {\n"
            "    pub fn new(fail_threshold: u32, cooldown_ms: u64) -> Self {\n"
            "        Self { state: State::Closed, fail_threshold: fail_threshold.max(1), cooldown_ms, failures: 0, opened_at_ms: 0 }\n"
            "    }\n"
            "    pub fn allow(&mut self, _now_ms: u64) -> bool { true }\n"
            "    pub fn record_success(&mut self) {}\n"
            "    pub fn record_failure(&mut self, _now_ms: u64) {}\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn transitions() {\n"
            "        let mut cb = CircuitBreaker::new(2, 500);\n"
            "        assert!(cb.allow(100));\n"
            "        cb.record_failure(100);\n"
            "        assert_eq!(cb.state, State::Closed);\n"
            "        cb.record_failure(120);\n"
            "        assert_eq!(cb.state, State::Open);\n"
            "        assert!(!cb.allow(400));\n"
            "        assert!(cb.allow(620));\n"
            "        assert_eq!(cb.state, State::HalfOpen);\n"
            "        cb.record_success();\n"
            "        assert_eq!(cb.state, State::Closed);\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_16_top_k_words",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `top_k_words(text: &str, k: usize) -> Vec<(String, usize)>` in `src/lib.rs`: split on non-alphanumeric chars, lowercase words, count frequencies, sort by count descending then word ascending, and return up to `k` entries.",
        "starter": (
            "pub fn top_k_words(text: &str, k: usize) -> Vec<(String, usize)> {\n"
            "    let _ = (text, k);\n"
            "    Vec::new()\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn frequency_and_ties() {\n"
            "        let res = top_k_words(\"Rust, rust! beta alpha Alpha beta.\", 2);\n"
            "        assert_eq!(res, vec![(\"alpha\".into(), 2), (\"beta\".into(), 2)]);\n"
            "        assert!(top_k_words(\"a b\", 0).is_empty());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_17_cron_field",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `cron_field_matches(spec: &str, val: u32, min: u32, max: u32) -> Result<bool, &'static str>` in `src/lib.rs` supporting comma-separated items of `*`, `*/step`, `N`, `A-B`, and `A-B/step`. Validate bounds `[min, max]` and `step > 0`.",
        "starter": (
            "pub fn cron_field_matches(spec: &str, val: u32, min: u32, max: u32) -> Result<bool, &'static str> {\n"
            "    let _ = (spec, val, min, max);\n"
            "    Err(\"unimplemented\")\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn cron_specs() {\n"
            "        assert!(cron_field_matches(\"*/15\", 30, 0, 59).unwrap());\n"
            "        assert!(!cron_field_matches(\"*/15\", 10, 0, 59).unwrap());\n"
            "        assert!(cron_field_matches(\"1,5-9/2\", 7, 0, 59).unwrap());\n"
            "        assert!(!cron_field_matches(\"1,5-9/2\", 6, 0, 59).unwrap());\n"
            "        assert!(cron_field_matches(\"*/0\", 0, 0, 59).is_err());\n"
            "        assert!(cron_field_matches(\"70\", 10, 0, 59).is_err());\n"
            "    }\n}\n"
        ),
    })

    tasks.append({
        "id": "rs_18_prefix_trie",
        "lang": "rust",
        "path": "src/lib.rs",
        "prompt": "Implement `PrefixTrie` (`new`, `insert(&mut self, word: &str)`, `contains(&self, word: &str) -> bool`, `count_prefix(&self, prefix: &str) -> usize`) in `src/lib.rs`. Inserting the same word twice must not double-count `count_prefix`.",
        "starter": (
            "#[derive(Default)]\n"
            "pub struct PrefixTrie {\n"
            "    words: Vec<String>,\n"
            "}\n\n"
            "impl PrefixTrie {\n"
            "    pub fn new() -> Self { Self::default() }\n"
            "    pub fn insert(&mut self, _word: &str) {}\n"
            "    pub fn contains(&self, _word: &str) -> bool { false }\n"
            "    pub fn count_prefix(&self, _prefix: &str) -> usize { 0 }\n"
            "}\n"
        ),
        "test": (
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn trie_counts() {\n"
            "        let mut t = PrefixTrie::new();\n"
            "        t.insert(\"app\");\n"
            "        t.insert(\"apple\");\n"
            "        t.insert(\"apple\");\n"
            "        t.insert(\"apt\");\n"
            "        assert!(t.contains(\"app\"));\n"
            "        assert!(!t.contains(\"ap\"));\n"
            "        assert_eq!(t.count_prefix(\"ap\"), 3);\n"
            "        assert_eq!(t.count_prefix(\"app\"), 2);\n"
            "    }\n}\n"
        ),
    })

    # ---------------- 18 PYTHON TASKS (`unittest`) ----------------
    tasks.append({
        "id": "py_01_bundle_pricing_dp",
        "lang": "python",
        "path": "src/pricing.py",
        "prompt": "Implement `min_bundle_cost(unit_prices, bundles, needs)` in `src/pricing.py` using memoized DP to find the minimum total cost to purchase EXACTLY `needs[i]` of each item `i`, where each bundle is `(*counts, bundle_price)` and you may buy any bundle multiple times or individual items at `unit_prices`.",
        "starter": (
            "from typing import List, Tuple\n\n"
            "def min_bundle_cost(unit_prices: List[int], bundles: List[Tuple[int, ...]], needs: List[int]) -> int:\n"
            "    return sum(p * n for p, n in zip(unit_prices, needs))\n"
        ),
        "test": (
            "import unittest\nfrom src.pricing import min_bundle_cost\n"
            "class T(unittest.TestCase):\n"
            "    def test_dp_optimal_combo(self):\n"
            "        # Greedy picking biggest bundle fails here; two (1,1,0->14) beats (2,1,0->20)+1\n"
            "        self.assertEqual(min_bundle_cost([10, 10], [(2, 1, 22), (1, 1, 14)], [2, 2]), 28)\n"
            "        self.assertEqual(min_bundle_cost([2, 5], [(3, 0, 5), (1, 2, 10)], [3, 2]), 14)\n"
            "        self.assertEqual(min_bundle_cost([5, 5], [(2, 2, 50)], [1, 1]), 10)\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_02_free_slots",
        "lang": "python",
        "path": "src/schedule.py",
        "prompt": "Implement `find_free_slots(workday, busy, min_minutes)` in `src/schedule.py` where `workday` is `('HH:MM', 'HH:MM')` and `busy` is a list of `('HH:MM', 'HH:MM')` intervals (possibly unsorted/overlapping/outside workday). Return sorted free `('HH:MM', 'HH:MM')` gaps of length >= `min_minutes`.",
        "starter": (
            "from typing import List, Tuple\n\n"
            "def find_free_slots(workday: Tuple[str, str], busy: List[Tuple[str, str]], min_minutes: int) -> List[Tuple[str, str]]:\n"
            "    return []\n"
        ),
        "test": (
            "import unittest\nfrom src.schedule import find_free_slots\n"
            "class T(unittest.TestCase):\n"
            "    def test_gaps(self):\n"
            "        busy = [('10:00', '11:00'), ('10:30', '12:00'), ('08:00', '09:15'), ('14:00', '14:20')]\n"
            "        self.assertEqual(find_free_slots(('09:00', '17:00'), busy, 45), [('09:15', '10:00'), ('12:00', '14:00'), ('14:20', '17:00')])\n"
            "        self.assertEqual(find_free_slots(('09:00', '10:00'), [('09:00', '10:00')], 1), [])\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_03_log_deduper",
        "lang": "python",
        "path": "src/logfmt.py",
        "prompt": "Implement `compress_logs(lines)` in `src/logfmt.py`: collapse consecutive identical non-empty lines into `f'{line} (x{count})'` when `count >= 2`, emit single lines unchanged, and preserve empty lines `''` verbatim without collapsing counts on them.",
        "starter": (
            "from typing import List\n\n"
            "def compress_logs(lines: List[str]) -> List[str]:\n"
            "    return list(lines)\n"
        ),
        "test": (
            "import unittest\nfrom src.logfmt import compress_logs\n"
            "class T(unittest.TestCase):\n"
            "    def test_collapse(self):\n"
            "        inp = ['err', 'err', 'err', '', '', 'ok', 'err', 'err']\n"
            "        self.assertEqual(compress_logs(inp), ['err (x3)', '', '', 'ok', 'err (x2)'])\n"
            "        self.assertEqual(compress_logs([]), [])\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_04_vigenere_cipher",
        "lang": "python",
        "path": "src/vigenere.py",
        "prompt": "Implement `vigenere_encode(text, key)` and `vigenere_decode(text, key)` in `src/vigenere.py`: shift only ASCII letters preserving original case, advance key index ONLY on letters (non-letters unchanged), and raise `ValueError` if `key` is empty or contains non-ASCII-letters.",
        "starter": (
            "def vigenere_encode(text: str, key: str) -> str:\n"
            "    return text\n\n"
            "def vigenere_decode(text: str, key: str) -> str:\n"
            "    return text\n"
        ),
        "test": (
            "import unittest\nfrom src.vigenere import vigenere_encode, vigenere_decode\n"
            "class T(unittest.TestCase):\n"
            "    def test_cipher(self):\n"
            "        enc = vigenere_encode('Hello, World! 123', 'Key')\n"
            "        self.assertEqual(enc, 'Rijvs, Uyvjn! 123')\n"
            "        self.assertEqual(vigenere_decode(enc, 'Key'), 'Hello, World! 123')\n"
            "        with self.assertRaises(ValueError):\n            vigenere_encode('abc', '')\n"
            "        with self.assertRaises(ValueError):\n            vigenere_encode('abc', 'k3y')\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_05_template_render",
        "lang": "python",
        "path": "src/tpl.py",
        "prompt": "Implement `render_template(tpl, ctx)` in `src/tpl.py` resolving `{{ a.b }}` dotted paths and `{{ a.b | fallback }}` defaults (trimming whitespace inside braces). Raise `KeyError` if a path is missing and has no default.",
        "starter": (
            "from typing import Any, Dict\n\n"
            "def render_template(tpl: str, ctx: Dict[str, Any]) -> str:\n"
            "    return tpl\n"
        ),
        "test": (
            "import unittest\nfrom src.tpl import render_template\n"
            "class T(unittest.TestCase):\n"
            "    def test_render(self):\n"
            "        ctx = {'user': {'name': 'Ada', 'count': 0}}\n"
            "        self.assertEqual(render_template('Hi {{ user.name }} ({{ user.count }}, {{ user.role | guest }})', ctx), 'Hi Ada (0, guest)')\n"
            "        with self.assertRaises(KeyError):\n            render_template('{{ missing.key }}', ctx)\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_06_json_patch",
        "lang": "python",
        "path": "src/jpatch.py",
        "prompt": "Implement `apply_patch(doc, ops)` in `src/jpatch.py` supporting `add`, `replace`, and `remove` with `/a/b/0` JSON-pointer paths (and `-` to append to lists) on a deep copy without mutating `doc`. Raise `ValueError` on invalid paths or replacing/removing missing keys.",
        "starter": (
            "from typing import Any, Dict, List\n\n"
            "def apply_patch(doc: Any, ops: List[Dict[str, Any]]) -> Any:\n"
            "    return doc\n"
        ),
        "test": (
            "import unittest\nfrom src.jpatch import apply_patch\n"
            "class T(unittest.TestCase):\n"
            "    def test_ops_and_immutability(self):\n"
            "        orig = {'a': {'x': 1}, 'arr': [10, 20]}\n"
            "        res = apply_patch(orig, [\n"
            "            {'op': 'replace', 'path': '/a/x', 'value': 9},\n"
            "            {'op': 'add', 'path': '/arr/-', 'value': 30},\n"
            "            {'op': 'remove', 'path': '/arr/0'},\n"
            "        ])\n"
            "        self.assertEqual(res, {'a': {'x': 9}, 'arr': [20, 30]})\n"
            "        self.assertEqual(orig['a']['x'], 1)\n"
            "        with self.assertRaises(ValueError):\n"
            "            apply_patch(orig, [{'op': 'replace', 'path': '/nope', 'value': 1}])\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_07_dag_makespan",
        "lang": "python",
        "path": "src/dag.py",
        "prompt": "Implement `critical_path_makespan(durations, deps)` in `src/dag.py` where `durations` maps task -> positive int duration and `deps` maps task -> list of prerequisite task names. Return `(makespan, earliest_start_dict)`, raising `ValueError` on cycles or unknown deps.",
        "starter": (
            "from typing import Dict, List, Tuple\n\n"
            "def critical_path_makespan(durations: Dict[str, int], deps: Dict[str, List[str]]) -> Tuple[int, Dict[str, int]]:\n"
            "    return 0, {}\n"
        ),
        "test": (
            "import unittest\nfrom src.dag import critical_path_makespan\n"
            "class T(unittest.TestCase):\n"
            "    def test_dag(self):\n"
            "        dur = {'a': 3, 'b': 5, 'c': 2, 'd': 4}\n"
            "        deps = {'a': [], 'b': ['a'], 'c': ['a'], 'd': ['b', 'c']}\n"
            "        ms, starts = critical_path_makespan(dur, deps)\n"
            "        self.assertEqual(ms, 12)\n"
            "        self.assertEqual(starts, {'a': 0, 'b': 3, 'c': 3, 'd': 8})\n"
            "        with self.assertRaises(ValueError):\n"
            "            critical_path_makespan({'x': 1, 'y': 1}, {'x': ['y'], 'y': ['x']})\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_08_roman_strict",
        "lang": "python",
        "path": "src/roman.py",
        "prompt": "Implement `to_roman(n)` (valid `1..3999`, else `ValueError`) and `from_roman(s)` (strict canonical Roman numerals only; reject `'IIII'`, `'VX'`, `'IC'`, lowercase, or empty strings with `ValueError`) in `src/roman.py`.",
        "starter": (
            "def to_roman(n: int) -> str:\n"
            "    return ''\n\n"
            "def from_roman(s: str) -> int:\n"
            "    return 0\n"
        ),
        "test": (
            "import unittest\nfrom src.roman import to_roman, from_roman\n"
            "class T(unittest.TestCase):\n"
            "    def test_strict_roman(self):\n"
            "        self.assertEqual(to_roman(1994), 'MCMXCIV')\n"
            "        self.assertEqual(from_roman('MCMXCIV'), 1994)\n"
            "        for bad in ('', 'IIII', 'VX', 'IC', 'iv'):\n"
            "            with self.assertRaises(ValueError):\n                from_roman(bad)\n"
            "        with self.assertRaises(ValueError):\n            to_roman(0)\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_09_bill_splitter",
        "lang": "python",
        "path": "src/split.py",
        "prompt": "Implement `split_cents(total_cents, weights)` in `src/split.py` distributing `total_cents >= 0` across positive float/int `weights` using largest-remainder method so `sum(result) == total_cents` always (tie-break larger remainder by lower index; raise `ValueError` on negative total or empty/non-positive weights).",
        "starter": (
            "from typing import List\n\n"
            "def split_cents(total_cents: int, weights: List[float]) -> List[int]:\n"
            "    return [0 for _ in weights]\n"
        ),
        "test": (
            "import unittest\nfrom src.split import split_cents\n"
            "class T(unittest.TestCase):\n"
            "    def test_largest_remainder(self):\n"
            "        self.assertEqual(split_cents(100, [1, 1, 1]), [34, 33, 33])\n"
            "        self.assertEqual(split_cents(10, [1, 2, 5]), [1, 3, 6])\n"
            "        self.assertEqual(sum(split_cents(999, [2, 3, 7, 11])), 999)\n"
            "        with self.assertRaises(ValueError):\n            split_cents(-1, [1])\n"
            "        with self.assertRaises(ValueError):\n            split_cents(10, [1, 0])\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_10_semver_range",
        "lang": "python",
        "path": "src/vercheck.py",
        "prompt": "Implement `matches_range(version, expr)` in `src/vercheck.py` where `expr` is space-separated comparators (`>=1.2.0 <2.0.0`, `^1.4.2`, `~1.4.2`, `=1.0.0`, `>0.5.0`). `^M.m.p` allows `>= M.m.p` and `< (M+1).0.0` (if `M==0`, `< 0.(m+1).0`; if `M==m==0`, `== 0.0.p`); `~M.m.p` allows `>= M.m.p` and `< M.(m+1).0`.",
        "starter": (
            "def matches_range(version: str, expr: str) -> bool:\n"
            "    return False\n"
        ),
        "test": (
            "import unittest\nfrom src.vercheck import matches_range\n"
            "class T(unittest.TestCase):\n"
            "    def test_ranges(self):\n"
            "        self.assertTrue(matches_range('1.9.3', '^1.4.2'))\n"
            "        self.assertFalse(matches_range('2.0.0', '^1.4.2'))\n"
            "        self.assertTrue(matches_range('0.2.9', '^0.2.3'))\n"
            "        self.assertFalse(matches_range('0.3.0', '^0.2.3'))\n"
            "        self.assertTrue(matches_range('1.4.9', '~1.4.2'))\n"
            "        self.assertFalse(matches_range('1.5.0', '~1.4.2'))\n"
            "        self.assertTrue(matches_range('1.5.0', '>=1.2.0 <2.0.0'))\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_11_word_wrap",
        "lang": "python",
        "path": "src/wrap.py",
        "prompt": "Implement `wrap_paragraphs(text, width)` in `src/wrap.py`: preserve paragraph breaks (`'\\n\\n'`), collapse internal whitespace within each paragraph, greedily wrap lines to `<= width`, and hard-split any single word longer than `width` into `width`-char chunks. Raise `ValueError` if `width < 1`.",
        "starter": (
            "def wrap_paragraphs(text: str, width: int) -> str:\n"
            "    return text\n"
        ),
        "test": (
            "import unittest\nfrom src.wrap import wrap_paragraphs\n"
            "class T(unittest.TestCase):\n"
            "    def test_wrap(self):\n"
            "        self.assertEqual(wrap_paragraphs('one two three\\n\\nfour abcdefgh', 7), 'one two\\nthree\\n\\nfour\\nabcdefg\\nh')\n"
            "        with self.assertRaises(ValueError):\n            wrap_paragraphs('hi', 0)\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_12_ini_parser",
        "lang": "python",
        "path": "src/iniparse.py",
        "prompt": "Implement `parse_ini(text)` in `src/iniparse.py` returning `{section: {key: value}}`: strip `#`/`;` full-line comments, trim keys/values, merge repeated `[section]` headers, coerce `'true'`/`'false'` (case-insensitive) to `bool` and integer strings to `int`, and raise `ValueError` on key-value lines outside a section or malformed lines.",
        "starter": (
            "from typing import Any, Dict\n\n"
            "def parse_ini(text: str) -> Dict[str, Dict[str, Any]]:\n"
            "    return {}\n"
        ),
        "test": (
            "import unittest\nfrom src.iniparse import parse_ini\n"
            "class T(unittest.TestCase):\n"
            "    def test_ini(self):\n"
            "        raw = '# comment\\n[db]\\nhost = localhost\\nport = 5432\\nssl = True\\n[db]\\nretries = 3\\n'\n"
            "        self.assertEqual(parse_ini(raw), {'db': {'host': 'localhost', 'port': 5432, 'ssl': True, 'retries': 3}})\n"
            "        with self.assertRaises(ValueError):\n            parse_ini('orphan = 1\\n')\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_13_autocomplete",
        "lang": "python",
        "path": "src/auto.py",
        "prompt": "Implement `Autocomplete` (`add(word, weight)` accumulating weights on duplicate words, `suggest(prefix, limit=5)` returning words starting with `prefix` case-insensitively sorted by `(-weight, word.lower())`) in `src/auto.py`.",
        "starter": (
            "from typing import List\n\n"
            "class Autocomplete:\n"
            "    def __init__(self) -> None:\n"
            "        self._weights = {}\n"
            "    def add(self, word: str, weight: int = 1) -> None:\n"
            "        pass\n"
            "    def suggest(self, prefix: str, limit: int = 5) -> List[str]:\n"
            "        return []\n"
        ),
        "test": (
            "import unittest\nfrom src.auto import Autocomplete\n"
            "class T(unittest.TestCase):\n"
            "    def test_suggest(self):\n"
            "        ac = Autocomplete()\n"
            "        ac.add('alpha', 2); ac.add('alpine', 5); ac.add('alpha', 3); ac.add('beta', 9)\n"
            "        self.assertEqual(ac.suggest('AL', 2), ['alpha', 'alpine'])\n"
            "        self.assertEqual(ac.suggest('z', 3), [])\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_14_edit_distance",
        "lang": "python",
        "path": "src/edist.py",
        "prompt": "Implement `edit_distance(a, b)` (Levenshtein distance: insert, delete, substitute each cost 1) and `within_distance(a, b, max_d)` in `src/edist.py`.",
        "starter": (
            "def edit_distance(a: str, b: str) -> int:\n"
            "    return 0\n\n"
            "def within_distance(a: str, b: str, max_d: int) -> bool:\n"
            "    return False\n"
        ),
        "test": (
            "import unittest\nfrom src.edist import edit_distance, within_distance\n"
            "class T(unittest.TestCase):\n"
            "    def test_dist(self):\n"
            "        self.assertEqual(edit_distance('kitten', 'sitting'), 3)\n"
            "        self.assertEqual(edit_distance('', 'abc'), 3)\n"
            "        self.assertTrue(within_distance('flaw', 'lawn', 2))\n"
            "        self.assertFalse(within_distance('flaw', 'lawn', 1))\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_15_markdown_table",
        "lang": "python",
        "path": "src/mdtable.py",
        "prompt": "Implement `format_md_table(headers, rows)` in `src/mdtable.py` escaping `|` as `\\|` in cells, computing each column width as `max(3, max_cell_len)`, left-padding cells cleanly, and joining header, separator (`---`), and data rows with `\\n`.",
        "starter": (
            "from typing import List, Sequence\n\n"
            "def format_md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:\n"
            "    return ''\n"
        ),
        "test": (
            "import unittest\nfrom src.mdtable import format_md_table\n"
            "class T(unittest.TestCase):\n"
            "    def test_table(self):\n"
            "        out = format_md_table(['K', 'Val'], [['a|b', 42]])\n"
            "        lines = out.splitlines()\n"
            "        self.assertEqual(len(lines), 3)\n"
            "        self.assertEqual(lines[0], '| K    | Val |')\n"
            "        self.assertEqual(lines[1], '| ---- | --- |')\n"
            "        self.assertEqual(lines[2], '| a\\\\|b | 42  |')\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_16_rate_limiter",
        "lang": "python",
        "path": "src/ratelimit.py",
        "prompt": "Implement `SlidingWindowLimiter(limit, window_sec)` with `allow(key, now_sec) -> bool` in `src/ratelimit.py`: evict entries with `ts <= now_sec - window_sec` before checking if `len < limit`; only record `now_sec` if allowed.",
        "starter": (
            "class SlidingWindowLimiter:\n"
            "    def __init__(self, limit: int, window_sec: float) -> None:\n"
            "        self.limit = limit\n"
            "        self.window_sec = window_sec\n"
            "    def allow(self, key: str, now_sec: float) -> bool:\n"
            "        return True\n"
        ),
        "test": (
            "import unittest\nfrom src.ratelimit import SlidingWindowLimiter\n"
            "class T(unittest.TestCase):\n"
            "    def test_window(self):\n"
            "        rl = SlidingWindowLimiter(2, 10.0)\n"
            "        self.assertTrue(rl.allow('u1', 1.0))\n"
            "        self.assertTrue(rl.allow('u1', 5.0))\n"
            "        self.assertFalse(rl.allow('u1', 9.0))\n"
            "        self.assertTrue(rl.allow('u2', 9.0))\n"
            "        self.assertTrue(rl.allow('u1', 11.0))\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_17_peak_concurrency",
        "lang": "python",
        "path": "src/overlap.py",
        "prompt": "Implement `peak_concurrency(intervals)` in `src/overlap.py` for half-open `[start, end)` integer intervals (ignoring `start >= end`): return `(max_concurrent, earliest_peak_start)` or `(0, None)` if no valid intervals.",
        "starter": (
            "from typing import List, Optional, Tuple\n\n"
            "def peak_concurrency(intervals: List[Tuple[int, int]]) -> Tuple[int, Optional[int]]:\n"
            "    return 0, None\n"
        ),
        "test": (
            "import unittest\nfrom src.overlap import peak_concurrency\n"
            "class T(unittest.TestCase):\n"
            "    def test_sweep(self):\n"
            "        # [1,5) ends at 5 right as [5,8) starts -> not overlapping at 5!\n"
            "        self.assertEqual(peak_concurrency([(1, 5), (5, 8), (2, 6), (3, 4)]), (3, 3))\n"
            "        self.assertEqual(peak_concurrency([(5, 5), (9, 2)]), (0, None))\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    tasks.append({
        "id": "py_18_url_query_merge",
        "lang": "python",
        "path": "src/urlmerge.py",
        "prompt": "Implement `merge_query(url, updates)` in `src/urlmerge.py`: parse `url`, replace keys present in `updates` (preserving original key order for existing keys and appending new keys in `updates` order), remove keys whose value in `updates` is `None`, and preserve scheme/host/path/fragment cleanly.",
        "starter": (
            "from typing import Dict, Optional\n\n"
            "def merge_query(url: str, updates: Dict[str, Optional[str]]) -> str:\n"
            "    return url\n"
        ),
        "test": (
            "import unittest\nfrom src.urlmerge import merge_query\n"
            "class T(unittest.TestCase):\n"
            "    def test_merge(self):\n"
            "        out = merge_query('https://ex.io/s?a=1&b=2#top', {'b': None, 'a': '9', 'c': 'hi there'})\n"
            "        self.assertEqual(out, 'https://ex.io/s?a=9&c=hi+there#top')\n"
            "        self.assertEqual(merge_query('https://ex.io/s?a=1', {'a': None}), 'https://ex.io/s')\n"
            "if __name__ == '__main__': unittest.main()\n"
        ),
    })

    return tasks


def apply_search_replace(original: str, model_output: str) -> Tuple[Optional[str], str, str]:
    """Applies Chamfer SEARCH/REPLACE blocks and returns (patched, status, canonical_block)."""
    blocks = re.findall(
        r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
        model_output,
        re.DOTALL,
    )
    if blocks:
        updated = original
        canon_parts: List[str] = []
        for s_blk, r_blk in blocks:
            if s_blk in updated:
                updated = updated.replace(s_blk, r_blk, 1)
                canon_parts.append(
                    f"<<<<<<< SEARCH\n{s_blk}\n=======\n{r_blk}\n>>>>>>> REPLACE"
                )
            elif s_blk.strip() and s_blk.strip() in updated:
                updated = updated.replace(s_blk.strip(), r_blk.strip(), 1)
                canon_parts.append(
                    f"<<<<<<< SEARCH\n{s_blk.strip()}\n=======\n{r_blk.strip()}\n>>>>>>> REPLACE"
                )
            else:
                return None, "search_block_not_found", ""
        if updated == original:
            return None, "zero_net_diff", ""
        if "<<<<<<< SEARCH" in updated or ">>>>>>> REPLACE" in updated or "\n=======\n" in updated:
            return None, "conflict_marker_leak", ""
        return updated, "ok", "\n".join(canon_parts)
    return None, "no_search_replace_block", ""


def verify_code_task(task: Dict[str, Any], patched_code: str) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        if task["lang"] == "rust":
            src = root / "lib.rs"
            src.write_text(patched_code + "\n\n" + task["test"], encoding="utf-8")
            bin_p = root / "test_bin"
            c = subprocess.run(
                ["rustc", "--edition=2021", "--test", str(src), "-o", str(bin_p)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if c.returncode != 0:
                return False, (c.stderr or c.stdout)[-700:]
            r = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=15)
            if r.returncode != 0:
                return False, (r.stdout + "\n" + r.stderr)[-700:]
            return True, "ok"
        else:
            p = root / task["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            (root / "src" / "__init__.py").write_text("", encoding="utf-8")
            p.write_text(patched_code, encoding="utf-8")
            t_file = root / "test_mod.py"
            t_file.write_text(task["test"], encoding="utf-8")
            r = subprocess.run(
                ["python3", str(t_file)],
                cwd=str(root),
                env=dict(os.environ, PYTHONPATH=str(root)),
                capture_output=True,
                text=True,
                timeout=15,
            )
            if r.returncode != 0:
                return False, (r.stderr + "\n" + r.stdout)[-700:]
            return True, "ok"


def make_user_prompt(task: Dict[str, Any]) -> str:
    return (
        f"FILE: {task['path']}\n"
        f"```\n{task['starter']}```\n\n"
        f"TASK:\n{task['prompt']}"
    )


def chat_complete(
    endpoint: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1400,
    reasoning_effort: Optional[str] = None,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
        if reasoning_effort == "none":
            payload["enable_thinking"] = False
        else:
            payload["enable_thinking"] = True
            payload["thinking_budget"] = 512 if reasoning_effort == "low" else 1024
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"].get("content") or "").strip()


def wait_server_ready(endpoint: str, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Server at {endpoint} not ready within {timeout_s}s")


def stop_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=6)
    except Exception:
        proc.kill()
        proc.wait(timeout=3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Path-1 On-Policy Neutrino-2 -> 30B-A3B Coding RLVR Distiller")
    ap.add_argument("--student-model", default="~/.cache/chamfer/fused/chamfer-qwen3-coder-30b-k64-v1")
    ap.add_argument("--student-alias", default="chamfer-qwen3-coder-30b-k64-v1")
    ap.add_argument("--mlx-python", default="~/.local/share/uv/tools/vllm-mlx/bin/python")
    ap.add_argument("--fermion-bin", default="~/.local/bin/fermion")
    ap.add_argument("--open-coding-jsonl", default="~/.cache/chamfer/open_coding_orpo_v1.jsonl")
    ap.add_argument("--out-jsonl", default="~/.cache/chamfer/neutrino2_distill_coding_orpo.jsonl")
    ap.add_argument("--summary-json", default="eval/results/neutrino2_coding_rlvr_distill_stats.json")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    student_dir = Path(args.student_model).expanduser()
    mlx_py = Path(args.mlx_python).expanduser()
    fermion_bin = Path(args.fermion_bin).expanduser()
    spec_server = repo_root / "presets" / "chamfer_mlx_speculative.py"
    endpoint = f"http://127.0.0.1:{args.port}/v1"

    tasks = build_coding_rlvr_tasks()
    print(f"[Coding-RLVR] Built {len(tasks)} strictly benchmark-disjoint executable tasks (18 Rust + 18 Python).", flush=True)

    subprocess.run(["pkill", "-f", "fermion serve"], stderr=subprocess.DEVNULL)
    subprocess.run(["pkill", "-f", "chamfer_mlx_speculative.py"], stderr=subprocess.DEVNULL)
    time.sleep(1.0)

    # --- STAGE 1: ON-POLICY STUDENT ROLLOUT (`chamfer-qwen3-coder-30b-k64-v1`) ---
    print(f"[Stage 1/2] Starting Student ({args.student_alias}) on :{args.port}...", flush=True)
    s_log = open("/tmp/distill-student-coder.log", "w")
    s_proc = subprocess.Popen(
        [
            str(mlx_py),
            str(spec_server),
            "serve",
            "--model",
            str(student_dir),
            "--served-model-name",
            args.student_alias,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        stdout=s_log,
        stderr=subprocess.STDOUT,
    )
    outcomes: List[Dict[str, Any]] = []
    t_s0 = time.perf_counter()
    try:
        wait_server_ready(endpoint, s_proc, timeout_s=180)
        for idx, task in enumerate(tasks, 1):
            p_msgs = [
                {"role": "system", "content": SYS_SEARCH_REPLACE},
                {"role": "user", "content": make_user_prompt(task)},
            ]
            out = chat_complete(endpoint, args.student_alias, p_msgs, max_tokens=1400)
            patched, patch_err, canon_blk = apply_search_replace(task["starter"], out)
            if patched is None:
                ok, diag = False, patch_err
            else:
                ok, diag = verify_code_task(task, patched)
            outcomes.append({
                "task": task,
                "prompt_messages": p_msgs,
                "student_ok": ok,
                "student_diag": diag,
                "student_out": out,
                "student_canon": f"{task['path']}\n{canon_blk}" if canon_blk else out,
            })
            print(
                f"  [Student {idx}/{len(tasks)}] {task['id']}: ok={ok} ({diag[:60] if not ok else 'PASS'}) t={time.perf_counter()-t_s0:.1f}s",
                flush=True,
            )
    finally:
        stop_proc(s_proc)
        s_log.close()
        time.sleep(1.5)

    failures = [o for o in outcomes if not o["student_ok"]]
    passes = [o for o in outcomes if o["student_ok"]]
    print(f"[Stage 1 Done] Student pass: {len(passes)}/{len(tasks)} | Failures for Teacher RLVR: {len(failures)}", flush=True)

    # --- STAGE 2: VERIFIED TEACHER RLVR ROLLOUT (`fermion/neutrino-2`) ---
    # Query Teacher on ALL Student failures (+ up to 12 Student passes as verified SFT anchors)
    rng = random.Random(2026)
    rng.shuffle(passes)
    teacher_targets = failures + passes[:12]

    print(f"[Stage 2/2] Starting Teacher (fermion/neutrino-2, M2 calibrated) for {len(teacher_targets)} tasks...", flush=True)
    t_env = dict(os.environ, FERMION_SPEC_CALIBRATE="1")
    t_log = open("/tmp/distill-teacher-coder.log", "w")
    t_proc = subprocess.Popen(
        [
            str(fermion_bin),
            "serve",
            "neutrino-2",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--kv",
            "compact",
            "--ctx",
            "32k",
            "--effort",
            "none",
            "--max-new-ceiling",
            "8192",
        ],
        env=t_env,
        stdout=t_log,
        stderr=subprocess.STDOUT,
    )

    orpo_rows: List[Dict[str, Any]] = []
    sft_rows: List[Dict[str, Any]] = []
    teacher_rescued = 0
    teacher_missed = 0
    t_t0 = time.perf_counter()
    try:
        wait_server_ready(endpoint, t_proc, timeout_s=120)
        for idx, item in enumerate(teacher_targets, 1):
            task = item["task"]
            p_msgs = item["prompt_messages"]
            verified_out: Optional[str] = None
            last_diag = ""
            prev_cand = ""
            for attempt_idx, effort in enumerate(("none", "low", "medium")):
                msgs = list(p_msgs)
                if attempt_idx > 0 and last_diag:
                    if prev_cand:
                        msgs.append({"role": "assistant", "content": prev_cand})
                    msgs.append({
                        "role": "user",
                        "content": f"Previous attempt failed verification:\n{last_diag}\nEmit ONLY the corrected `{task['path']}` SEARCH/REPLACE block against the original starter file.",
                    })
                cand = chat_complete(endpoint, "neutrino-2", msgs, max_tokens=2048, reasoning_effort=effort)
                prev_cand = cand
                patched, patch_err, canon_blk = apply_search_replace(task["starter"], cand)
                if patched is None:
                    last_diag = patch_err
                    continue
                ok, diag = verify_code_task(task, patched)
                if ok:
                    verified_out = f"{task['path']}\n{canon_blk}"
                    break
                last_diag = diag

            if not item["student_ok"]:
                if verified_out is not None:
                    teacher_rescued += 1
                    orpo_rows.append({
                        "id": task["id"],
                        "lang": task["lang"],
                        "source": "neutrino2_coding_onpolicy_rlvr_orpo",
                        "prompt_messages": p_msgs,
                        "chosen": verified_out,
                        "rejected": item["student_out"] or "pass",
                    })
                    print(f"  [Teacher {idx}/{len(teacher_targets)}] {task['id']}: RESCUED (ORPO pair #{teacher_rescued}) t={time.perf_counter()-t_t0:.1f}s", flush=True)
                else:
                    teacher_missed += 1
                    print(f"  [Teacher {idx}/{len(teacher_targets)}] {task['id']}: missed ({last_diag[:60]})", flush=True)
            else:
                chosen = verified_out if verified_out is not None else item["student_canon"]
                if chosen:
                    sft_rows.append({
                        "id": task["id"],
                        "lang": task["lang"],
                        "source": "neutrino2_coding_verified_sft_anchor",
                        "prompt_messages": p_msgs,
                        "chosen": chosen,
                    })
    finally:
        stop_proc(t_proc)
        t_log.close()

    # Add 24 benchmark-disjoint general SEARCH/REPLACE retention anchors from open_coding_orpo_v1.jsonl
    open_p = Path(args.open_coding_jsonl).expanduser()
    extra_anchors: List[Dict[str, Any]] = []
    if open_p.exists():
        raw_open = [json.loads(l) for l in open_p.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        rng.shuffle(raw_open)
        for row in raw_open[:24]:
            extra_anchors.append(row)

    # Upsample verified on-policy ORPO pairs 2x alongside verified anchors so Student learns every failure fix
    final_rows = list(orpo_rows) + list(orpo_rows) + sft_rows + extra_anchors
    rng.shuffle(final_rows)

    out_p = Path(args.out_jsonl).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "student_model": args.student_alias,
        "teacher_model": "fermion/neutrino-2 (adaptive effort)",
        "total_executable_tasks": len(tasks),
        "student_passed": len(passes),
        "student_failed": len(failures),
        "student_by_lang": {
            "rust": f"{sum(1 for o in outcomes if o['task']['lang']=='rust' and o['student_ok'])}/18",
            "python": f"{sum(1 for o in outcomes if o['task']['lang']=='python' and o['student_ok'])}/18",
        },
        "teacher_orpo_rescued": teacher_rescued,
        "teacher_missed_on_fail": teacher_missed,
        "verified_sft_anchors": len(sft_rows),
        "open_coding_retention_anchors": len(extra_anchors),
        "total_dataset_rows": len(final_rows),
        "dataset_path": str(out_p),
    }
    sum_p = Path(args.summary_json)
    sum_p.parent.mkdir(parents=True, exist_ok=True)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CODING RLVR DISTILLATION DATASET COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
