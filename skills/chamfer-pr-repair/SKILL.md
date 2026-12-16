---
name: chamfer-pr-repair
description: Fetch GitHub Issues/PRs, GitLab Issues/MRs, or custom TOML Forge review threads and CI failures, resolve them in sandboxed Git worktrees, and publish Change Requests with Token Receipts.
license: MIT OR Apache-2.0
metadata:
  version: "0.1.0"
  binary: chamfer
---

# Chamfer GitHub / GitLab Forge & PR Repair Skill

Use `chamfer forge` to bridge repository issues, inline code-review threads, and CI failures directly into surgical worktree fixes without bloated HTML/JSON payloads.

## Commands

1. **Implement a GitHub or GitLab Issue in a Worktree:**
   ```bash
   chamfer forge solve-issue --id 42 --model ollama/qwen3.5:9b --output json
   ```
2. **Repair Inline PR/MR Review Threads & CI Failures:**
   ```bash
   chamfer forge repair --change 108 --model ollama/qwen3.5:9b --output json
   ```
3. **Open a Pull Request / Merge Request with Embedded Token Receipt:**
   ```bash
   chamfer forge pr \
     --branch chamfer/s-91a/coder-1 \
     --base main \
     --title "Fix parser edge case"
   ```
