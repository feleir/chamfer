---
name: chamfer-dream-ops
description: Run offline Sleep/Dream self-improvement passes (chamfer-dreamd), audit Zstd verbatim wire payloads and token yield receipts, and inspect or roll back learned repository rules.
license: MIT OR Apache-2.0
metadata:
  version: "0.1.0"
  binary: chamfer
---

# Chamfer Dreaming Self-Improvement & Token Ledger Ops Skill

Chamfer separates active coding (**Wake**) from offline memory consolidation (**Dream**) so prompts actively *shrink* over time under a hard `<= 200` token rule budget per file scope.

## Commands

- **Run an Offline Dream Cycle (NREM Rules + Context Diet + REM Sandbox Replay):**
  ```bash
  chamfer dream run --model ollama/qwen3.5:4b
  ```
- **Launch Background Daemon (`chamfer-dreamd`):**
  ```bash
  chamfer-dreamd --repo . --interval-secs 180
  ```
- **Inspect Active Scoped Rules, Provenance Journal, or Roll Back:**
  ```bash
  chamfer dream rules
  chamfer dream log
  chamfer dream revert <journal-id>
  ```
- **Audit Exact Token Ledger & Verbatim HTTP Wire Payloads:**
  ```bash
  chamfer ledger stats
  chamfer ledger turns --limit 10
  chamfer ledger inspect <turn-id>
  ```
