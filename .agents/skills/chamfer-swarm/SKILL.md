---
name: chamfer-swarm
description: Orchestrate parallel, zero-chatter multi-agent coding swarms across isolated OS-sandboxed Git worktrees with Tree-sitter structural AST branch merging or multi-model Tournament Races.
license: MIT OR Apache-2.0
metadata:
  version: "0.1.0"
  binary: chamfer
---

# Chamfer Multi-Agent Swarm & Tournament Race Skill

Chamfer eliminates the 3x-15x conversational token tax of group-chat agent frameworks by coordinating subagents strictly via typed `SwarmManifest` TOML contracts and Git branches.

## 1. Contract-Driven Parallel DAG Swarm

Write a compact manifest (`swarm.toml`) assigning owned files and required signatures per task:

```toml
swarm_name = "feature-rollout"
verify_command = "cargo test --quiet"

[[tasks]]
task_id = "domain-types"
role = "Types Architect"
objective = "Add AuditEvent struct and Display impl"
owned_files = ["src/audit.rs"]
interface_signatures = ["pub struct AuditEvent { pub actor: String, pub action: String }"]

[[tasks]]
task_id = "emitter"
role = "Emitter Coder"
objective = "Format AuditEvent as JSON line"
owned_files = ["src/sink.rs"]
readonly_context_files = ["src/audit.rs"]
depends_on = ["domain-types"]
```

Run headlessly (or pass `--os-windows` / `--tui` for live multi-window supervision without `tmux`):

```bash
chamfer swarm dag --manifest swarm.toml --model ollama/qwen3.5:9b --apply --output json
```

Chamfer merges subagent branches via its **3-Tier Combiner** (Git fast merge → pure-Rust Tree-sitter structural AST 3-way merge → Sandboxed Integrator) and verifies the combined workspace against the unit-test suite.

## 2. Multi-Model Tournament Race (`race`)

Run multiple local or cloud models side-by-side on tricky bugs and automatically pick the lowest-token passing patch:

```bash
chamfer swarm race \
  --models ollama/qwen3.5:4b,ollama/qwen3.5:9b \
  --prompt "Fix off-by-one boundary check in binary_search" \
  --files src/search.rs \
  --apply \
  --output json
```

## 3. Long-Horizon Wave-Checkpointed Multi-File Migration (`migrate`)

For multi-file language or architecture migrations (e.g., C/Python → Safe Rust) without $O(N^2)$ `read`/`bash` chat bloat, use `chamfer migrate`. It topologically sorts `#include` / module dependencies bottom-up, bounds each wave to $O(1)$ tokens (injecting only upstream Tree-sitter public signatures), enforces `0 unsafe` blocks, and saves crash-resumable checkpoints to `.chamfer/migrations/<id>.toml`:

```bash
chamfer migrate \
  --id c-to-rust-v1 \
  --source-dir legacy_c \
  --targets src/tableau.rs,src/encrypt.rs,src/decrypt.rs \
  --source-lang c \
  --target-lang rust \
  --forbid-unsafe \
  --locked-tests src/bin/test_suite.rs \
  --model ollama/qwen3.5:9b \
  --output json
```
