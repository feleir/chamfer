## Summary

Briefly describe the problem and the general systems mechanism added or fixed.

## Chamfer Engineering Invariant Checklist

- [ ] **Zero-Prompt-Bloat Invariant:** No JSON tool schemas added to internal code-generation prompts; `system_contract_for(...)` passes the `<= 85`-word unit-test ceiling and Dream rules stay `<= 200` tokens per scope.
- [ ] **Zero Benchmark Overfitting:** No repo-specific, problem-specific, or benchmark-specific strings or heuristics introduced.
- [ ] **Kernel Sandbox & Worktree Safety:** Verified `.git` Read-Only protection, `TestTamperGuard`, and isolated worktree boundaries remain intact.
- [ ] **Tests & Static Analysis:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` pass cleanly.
- [ ] **Token & Benchmark Impact (if touching context/patch/pipeline):** Evaluated on the disjoint Fast Dev Cycle (`eval/.venv/bin/python eval/run_fast_dev_cycle.py`) before any held-out benchmark run.
