---
name: chamfer-spec-tdd
description: Execute anti-tampering Spec-Driven Development (SDD) and Dual-Track Red-Green Test-Driven Development using Chamfer specs and kernel read-only locked unit tests.
license: MIT OR Apache-2.0
metadata:
  version: "0.1.0"
  binary: chamfer
---

# Chamfer Spec-Driven Development & Anti-Tampering TDD Skill

Use `chamfer spec` to prevent ambiguous "vibe coding" and block agents from weakening or deleting unit tests to fake passing builds.

## Workflow

1. **Create or Validate a Compact Spec (`.spec.toml` or EARS `.spec.md`):**
   ```bash
   chamfer spec new --id rate-limiter --title "Token Bucket Limiter" --out .chamfer/specs/limiter.spec.toml
   chamfer spec validate .chamfer/specs/limiter.spec.toml
   ```
2. **Execute Dual-Track Red → Locked Green Pipeline:**
   ```bash
   chamfer spec run \
     --spec .chamfer/specs/limiter.spec.toml \
     --model ollama/qwen3.5:9b \
     --generate-tests \
     --apply \
     --output json
   ```

## Security & Quality Guarantees

- **Track 1 (Red):** Unit tests are authored strictly from `public_signatures`, `invariants`, and `edge_cases` without exposing implementation internals.
- **Track 2 (Green):** Test files (`tests/**`, `*_test.*`) are mounted **Read-Only** by the OS kernel sandbox (macOS Seatbelt / Linux Landlock), and inline Rust `#[cfg(test)]` blocks are protected by Tree-sitter AST SHA-256 guards.
