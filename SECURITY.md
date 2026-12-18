# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.3.x` | Yes |
| `< 0.3.0` | No |

## Chamfer's Defense-in-Depth Security Architecture

Chamfer executes untrusted LLM-generated code and unit-test commands inside layered OS and repository boundaries (`crates/chamfer-sandbox`, `crates/chamfer-vcs`, and `crates/chamfer-patch`):

1. **Unprivileged OS Kernel Sandboxing:**
   - **macOS (`Seatbelt` / `sandbox-exec`):** Denies outbound/inbound network access during verification, blocks reads/writes to sensitive user credential directories (`~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config/gcloud`), and restricts filesystem writes strictly to the isolated agent Git worktree and temporary scratch paths.
   - **Linux (`Landlock` ABI v1–v4):** Restricts process filesystem mutation rights at the kernel VFS layer without requiring `root` or `CAP_SYS_ADMIN`.
2. **Git Metadata & Hook Escape Prevention:**
   - `.git` directories and worktree gitdir pointers are mounted/guarded **Read-Only** inside verification sandboxes so generated code or build scripts (`build.rs`, `setup.py`, `conftest.py`) cannot install malicious Git hooks or hijack `core.fsmonitor` / `core.sshCommand`.
3. **Anti-Tampering Test Integrity (`TestTamperGuard`):**
   - Standalone unit-test suites and `.chamfer/specs/` contract files are locked **Read-Only** at the kernel sandbox boundary, and inline Rust `#[cfg(test)]` AST blocks are cryptographically hashed via Tree-sitter before and after patching so agents cannot weaken or delete assertions.
4. **Local Unix Domain Socket & Ledger Privacy:**
   - Multi-window IPC sockets (`.chamfer/run/<session>.sock`) and verbatim Zstd wire logs (`.chamfer/ledger/`) stay strictly local on disk (`0` telemetry). API keys (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`) are read from environment variables and redacted from recorded HTTP request headers.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (such as sandbox escapes, `.git` metadata write bypasses, credential leakage in wire logs, or path-traversal flaws in patch application).

Instead, report vulnerabilities privately via **GitHub Private Vulnerability Reporting** (`Security -> Report a vulnerability` on the repository). Include:
- Affected OS, kernel version, and Chamfer version (`chamfer --version`)
- Minimal reproduction command or PoC patch payload
- Expected vs. observed sandbox / worktree behavior

We aim to acknowledge reports within **48 hours** and ship a tested fix + regression unit test in `crates/chamfer-sandbox` or `crates/chamfer-patch` within **7 days**.
