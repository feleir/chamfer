---
name: chamfer-codegen
description: Delegate bounded single-file or multi-file code generation, bug fixes, and refactors to the Chamfer Rust engine for minimal token consumption, kernel-sandboxed unit-test verification, and isolated Git worktree safety.
license: MIT OR Apache-2.0
metadata:
  version: "0.3.0"
  binary: chamfer
---

# Chamfer Surgical Code Generation Skill

Use `chamfer exec` whenever you need to write, modify, or refactor source files without burning large context windows on full-file reads or JSON tool-call escaping. Chamfer slices AST spans with Tree-sitter, emits plain-text patches inside an isolated Git worktree, validates syntax in 0ms, and runs unit tests inside an unprivileged OS kernel sandbox.

## Headless Invocation for Agents & Scripts

```bash
# Single model (local Ollama or cloud Gemini / DeepSeek / Anthropic / OpenRouter)
chamfer exec \
  --prompt "Implement exponential backoff in RetryPolicy::next_delay" \
  --files src/retry.rs \
  --model ollama/qwen3.5:9b \
  --verify \
  --apply \
  --output json

# Speculative Model Cascade: fast Turn-0 tier -> stronger local or cloud escalation only on test failure
chamfer exec \
  --prompt "Implement exponential backoff in RetryPolicy::next_delay" \
  --files src/retry.rs \
  --cascade ollama/qwen3.5:4b,ollama/qwen3.5:9b \
  --verify \
  --apply \
  --output json
```

## Interpreting Exit Codes & JSON Receipt

- `0`: Patch compiled, AST validated, and all sandboxed unit tests passed.
- `2`: Syntax or unit-test verification failed after bounded retries (`verification.distilled_failure` contains the exact compact failure).
- `3`: Pre-flight input token budget cap exceeded (`--budget` to raise).
- `4`: Unresolved semantic merge conflict in swarm integration.

Inspect `worktree_path`, `files_changed`, `tokens`, and `cost_usd` in the returned JSON receipt. Omit `--apply` if you want to review `chamfer worktree diff` before merging into the main working tree.
