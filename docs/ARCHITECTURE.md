# Chamfer (`v0.7.0`): Pure Code-Generation Agentic Harness in Rust — System Architecture

> [!NOTE]
> **Active Development (Pre-1.0):** Chamfer is under active pre-1.0 development targeting low-RAM consumer hardware (primarily `16 GB` Apple Silicon Macs such as an M2 MacBook, plus `8 GB` and `24 GB+` tiers). See [README.md](../README.md) and [BENCHMARKS.md](BENCHMARKS.md) for current empirical metrics.

> [!IMPORTANT]
> **Core Thesis:** Most agentic coding harnesses treat the LLM as an operating system—stuffing 15k–31k tokens of JSON tool schemas, skill catalogs, MCP definitions, and append-only bash transcripts into every turn. **Chamfer** inverts this: **the compiled Rust harness owns all deterministic mechanics** (Tree-sitter AST indexing, specificity-ranked context slicing, OS kernel-sandboxed test execution, elision-safe diff parsing, git worktree isolation & AST merging, speculative local→cloud model cascading, and forge sync), while **the LLM only ever sees surgical code context + compact specs (`63–96` token preamble) and emits plain-text code/diffs**. Externally, Chamfer ships an optimized **Skills pack (`SKILL.md`) and headless JSON CLI protocol** so both human developers and outer agentic orchestrators can drive the harness at peak token efficiency.

---

## 1. Literature Review & Research Foundations

To ground every subsystem in empirical computer science rather than ad-hoc prompting, we synthesized twelve research threads from 2024–2026 across software engineering agents, token economics, sandboxing, Spec-TDD, and offline "dreaming" consolidation:

| Research Area | Key Papers, Standards & Benchmarks | Key Quantitative / Security Finding | Architectural Implication for Our Harness |
| :--- | :--- | :--- | :--- |
| **Workflow vs. Tool-Loop Agents** | **Agentless** (*Xia et al., UIUC, 2024/2025*); **mini-swe-agent** (*Yang et al.*) | Hierarchical *Localize → Patch → Validate* matches or beats heavy autonomous tool-loop agents on SWE-bench at **$0.34–$0.70/issue** (5×–15× cheaper). | Replace open-ended ReAct tool wandering with a deterministic Rust **Spec → Localize → Slice → Generate Diff → Sandboxed UT Verify** pipeline. |
| **JSON Tool Schema Degradation** | **Aider Polyglot & Edit-Format Benchmarks** (*Gauthier, 2024–2025*); **CodeAct** (*Wang et al., ICML 2024*) | Wrapping code edits inside JSON tool-call schemas degrades coding logic accuracy and burns **15%–25% extra tokens** on escaping (`\n`, `\"`) and schema definitions. | **Zero JSON tool calls inside code-gen prompts.** Models emit native plain-text fenced `SEARCH/REPLACE` or line-anchored unified diffs directly. |
| **AST Structural Repo Mapping** | **Tree-sitter + Personalized PageRank RepoMaps** (*Aider / Graph-RAG code indexing*) | Ranking symbol reference graphs compresses 100k+ token repositories into **500–2,000 tokens** of high-centrality type/function signatures. | Build a pure-Rust `tree-sitter` + `petgraph` PageRank engine that feeds dependency signatures instead of raw whole files. |
| **Task-Aware Context Pruning** | **SWE-Pruner** (*Jan 2026*); **ACON: Agent Context Optimization** (*ICML 2026*); **EMNLP 2026 Compression Survey** | AST/block-level goal-directed skimming cuts peak tokens by **23%–54%** while *improving* smaller local model accuracy by reducing context distraction. | Never pass whole 2,000-line files when editing one function; slice target AST nodes + referenced struct/trait headers, and run **stateless bounded turns** ($O(N)$ vs $O(N^2)$ chat history). |
| **Swarm Token Economics** | **Tokenomics** (*arXiv:2601.14470, Jan 2026*); **S1-MAS** (*Oct 2026*); **CodeAgents** (*July 2025*); **Co-Saving** (*2025*) | Unconstrained multi-agent group chat costs **2.9×–15× tokens** (59.4% burned on conversational critique). Replacing prose chatter with typed contracts + System-1 routing cuts tokens by **45%–97%**. | **Ban free-form inter-agent prose chat.** Subagents coordinate exclusively through typed **Code Contracts** (file ownership + signatures + isolated Git branches) over a DAG. |
| **Spec-Driven Dev (SDD) & Anti-Tampering TDD** | **GitHub Spec Kit / EARS Specs**; **TDD-Agent** (*2025–2026*); **Read-Only Test Sandbox Studies** | Unconstrained coding agents frequently "reward-hack" failing TDD loops by weakening, deleting, or tautologically rewriting unit tests instead of fixing bugs. | Enforce **Dual-Track Spec-TDD**: derive Unit Tests from a compact Spec first, then lock test files **Read-Only at the OS sandbox & Git hash level** during implementation. |
| **Kernel Sandboxing & AST Git Merging** | **macOS Seatbelt (`sandbox_init`) & Linux `landlock` LSM**; **Mergiraf** (*GumTree Tree-sitter 3-way AST Merge*) | Git worktrees alone do not block writes to `.git/config` (`core.fsmonitor` escape), `~/.ssh`, or parent files; line-based git merge creates false conflicts on adjacent AST nodes. | Enforce sub-5ms unprivileged kernel sandboxes (Seatbelt/Landlock) with read-only `.git`, and combine subagent branches via **Tree-sitter structural AST merge** before spending LLM tokens. |
| **Progressive-Disclosure Agent Skills** | **Open `SKILL.md` Specification** (*agentskills.io, 2025–2026*) | Externalizing workflows into progressive-disclosure `SKILL.md` packages (~60 tokens discovery) avoids permanent system-prompt bloat while enabling cross-agent interoperability. | Keep internal code-gen prompts skill-free, while shipping an official **`skills/` suite + headless `--json` CLI mode** for developers and external orchestrator agents. |
| **Offline Sleep & Dreaming** | **Sleep-time Compute** (*Lin et al., Letta & UC Berkeley, 2025*); **Auto-Dreamer** (*2026*); **Language Models Need Sleep** (*2026*); **Darwin Gödel Machine** (*Sakana AI, 2025*) | Shifting memory consolidation, RepoMap weight tuning, and counterfactual failure replay to idle background compute slashes test-time tokens and raises solve rates. | Decouple **Wake** (passive SQLite trace capture) from a separate **Dream Daemon (`chamfer-dreamd`)** that consolidates rules, prunes dead context, and benchmarks prompt/format mutations offline via local Ollama. |
| **Multi-Tier Code & Harness Evaluation** | **EleutherAI `lm-evaluation-harness`**; **EvalPlus** (*HumanEval+/MBPP+*); **MultiPL-E**; **SWE-bench Verified** | `lm-eval` excels at standardized single-turn completion/chat benchmarks (`local-chat-completions`), whereas repo-level agent efficacy requires multi-file patch + test execution suites. | Ship a native `lm-evaluation-harness` proxy & task pack (**Raw Model vs. Chamfer-Assisted Pass@1 & Token Delta**) paired with `chamfer-bench` for multi-file RepoMap, Polyglot diff, and SWE-bench runs. |

---

## 2. High-Level System Architecture

To support both interactive multi-window human supervision (without `tmux`/`zellij`) and headless invocation by external agentic processes or evaluation harnesses, the system uses an **Embedded Client-Coordinator Architecture over a Local IPC Bus**.

```mermaid
flowchart TD
    subgraph EntryPoints["Human & External Agent Entrypoints"]
        TUI["Primary CLI TUI Window Manager (ratatui + BSP Tiling Panes)"]
        Pop["Pop-Out Native OS Terminal Windows (chamfer watch agent-k)"]
        Skills["Shipped Agent Skills Pack (SKILL.md) & Developer CLI Recipes"]
        Headless["Headless Machine CLI & Eval Proxy (chamfer exec --json / serve)"]
    end

    subgraph CoreDaemon["Chamfer Coordinator Runtime (Async Tokio)"]
        IPC["Local IPC Event & Control Bus (Unix Socket / NDJSON Stream)"]
        Spec["Spec-TDD Engine (Compact Spec -> Immutable Red UTs)"]
        Swarm["DAG Swarm Scheduler (Typed Code Contracts, Zero Prose Chatter)"]
        Ctx["AST Context Engine (tree-sitter + petgraph PageRank + AST Slicer)"]
        Budget["Token & Cost Gatekeeper (tiktoken-rs / tokenizers + Pricing)"]
        Patch["Edit Format Parser & UT Distiller (Search/Replace, UDiff, JSON Test Parser)"]
    end

    subgraph SandboxedExecution["OS-Sandboxed Subagent Workspaces & Combiner"]
        SB["Kernel Sandbox Layer (macOS Seatbelt / Linux Landlock / Container)"]
        WT["Subagent Git Worktrees (RW Source, Read-Only .git & Locked Tests)"]
        Comb["3-Tier Workspace Combiner (gix Tree-Merge -> Mergiraf AST -> Integrator)"]
    end

    subgraph StorageAndVCS["Forges, Ledger & Sleep Daemon"]
        Forge["Extensible VcsForge Trait (GitHub Octocrab / GitLab REST / Custom)"]
        DB[("SQLite WAL Ledger: Raw Wire I/O, Token Receipts, UT & Episode Traces")]
        Dream["Separate Process: chamfer-dreamd (NREM Rules, Context Diet, REM Replay)"]
    end

    subgraph Providers["Pluggable LLM Layer (Thin Streaming HTTP)"]
        Ollama["Ollama Native Adapter (First-Class Local Target)"]
        Cloud["OpenAI-Compat / Anthropic / Gemini / llama.cpp Adapters"]
    end

    TUI <--> IPC
    Pop <--> IPC
    Skills --> Headless
    Headless <--> IPC

    IPC <--> Spec
    Spec --> Swarm
    Swarm --> Ctx
    Ctx --> Budget
    Budget --> Ollama
    Budget --> Cloud
    Ollama --> Patch
    Cloud --> Patch
    Patch --> SB
    SB --> WT
    WT --> Comb
    Comb --> Forge

    Budget --> DB
    Patch --> DB
    Comb --> DB
    DB <--> Dream
    Dream -. "Scoped Rules (<= 200 tok) & PageRank Priors" .-> Ctx
```

---

## 3. Core Subsystem Designs

### 3.1 Token-Minimal Code-Only Execution Pipeline
Why do existing agents burn 80,000+ tokens on a 30-line change? Because they send 15,000 tokens of tool schemas + system prompts on *every* turn and accumulate an append-only conversation history ($O(N^2)$ token scaling).

Our execution loop uses **Stateless Bounded-Context Micro-Turns** ($O(N)$ scaling) with **Zero Tool Schemas**:

1. **Deterministic RepoMap Indexing (0 LLM Tokens):**
   - `chamfer-context` parses tracked files incrementally with `tree-sitter`, extracts symbol definitions and cross-file references, and builds an in-memory `petgraph` dependency graph.
   - Personalized PageRank extracts a **150–1,200 token RepoMap skeleton** containing *only* relevant file paths and public signatures.
2. **Stage 1 — Surgical Span Localization (< 300 Tokens):**
   - Target spans (`path/to/file.rs::SymbolName`) are resolved via user pins (`@src/auth.rs`), deterministic AST lookup (0 tokens), or a micro-localization prompt over the RepoMap.
   - **User Control Hook:** In *Supervised Mode*, the user sees the exact selected slices and pre-flight token count before generation fires, toggling files in/out with one keystroke.
3. **Stage 2 — Pure Code / Diff Emission:**
   - Prompt assembly contains strictly five metered blocks:
     1. `System Contract` (~120 tokens: edit-block syntax rules only).
     2. `Scoped Dream Memory` (0–200 tokens: *only* rules matching the active file path/language).
     3. `Dependency Signatures` (AST-extracted signatures of referenced types/functions—no bodies!).
     4. `Target Editable Slices` (exact AST blocks or line-numbered spans to modify).
     5. `Compact Spec & Failing UT Contract` (structured requirements + target unit test assertions).
   - The LLM streams back **plain-text edit blocks** (`SearchReplace`, `AnchoredUnifiedDiff`, or `WholeFile`—auto-matched to the model profile, zero JSON string escaping).
4. **Stage 3 — Deterministic Sandboxed Validation & Bounded Repair:**
   - Instant **0-ms `tree-sitter` syntax check** validates AST well-formedness before invoking disk build tools.
   - Sandboxed compiler & Unit Test execution runs inside the subagent's worktree; if a repair retry is needed, the harness constructs a **fresh stateless repair prompt** containing *only* the modified hunk + compact distilled failure span (~80–150 tokens).

---

### 3.2 Subagent OS Sandboxing, Git Workspaces & 3-Tier Combination

> [!CAUTION]
> **Why Git Worktrees Alone Are Not a Security Sandbox:** If a subagent executes `cargo test`, `pytest`, or build scripts inside an unsandboxed `git worktree`, generated code or hallucinated tests can still write outside the worktree, read `~/.ssh` / API keys, open outbound network sockets, or mutate `.git/config` (e.g., `core.fsmonitor` / Git hooks) to achieve arbitrary host execution.

We combine **unprivileged OS kernel sandboxing (`crates/chamfer-sandbox`)** with **isolated Git workspaces (`crates/chamfer-vcs`)** and a **deterministic 3-tier branch combiner**:

```mermaid
flowchart LR
    Coord["Trusted Coordinator (Outside Sandbox)"] -->|"git worktree add"| W1["Worktree A (branch: agent-a)"]
    Coord -->|"git worktree add"| W2["Worktree B (branch: agent-b)"]

    subgraph KernelSandboxA["OS Kernel Sandbox A (Seatbelt / Landlock)"]
        W1
        NoteA["RW: worktree src + ephemeral target | RO: .git, locked UTs, toolchain | Net: DENY"]
    end

    subgraph KernelSandboxB["OS Kernel Sandbox B (Seatbelt / Landlock)"]
        W2
        NoteB["RW: worktree src + ephemeral target | RO: .git, locked UTs, toolchain | Net: DENY"]
    end

    W1 --> T1["Tier 1: gix In-Memory Tree Merge (0 tokens)"]
    W2 --> T1
    T1 -->|"Adjacent file overlap?"| T2["Tier 2: Mergiraf Tree-sitter AST 3-Way Merge (0 tokens)"]
    T1 -->|"Clean"| Verify["Sandboxed Integration Worktree: Full UT + Spec Gate"]
    T2 -->|"Clean AST Merge"| Verify
    T2 -->|"True Semantic Conflict"| T3["Tier 3: Integrator Agent (Conflict Hunks Only)"]
    T3 --> Verify
    Verify --> UserBranch["Present Unified Diff / Apply / Open PR-MR"]
```

1. **Zero-Docker Native OS Sandboxing (`SandboxBackend` Trait):**
   - **macOS (`SeatbeltSandbox`):** Invokes Apple's `sandbox_init` via FFI with a dynamically generated, canonicalized SBPL profile: `(deny default)`, `(deny network*)` during build/test runs, read-only system/compiler toolchains, read-write **strictly** limited to `<canonical_worktree_src>` and an isolated build cache directory, and explicit **deny-write** on `.git`, locked test files, and `$HOME` credential paths (`~/.ssh`, `~/.aws`, `~/.gnupg`).
   - **Linux (`LandlockSandbox`):** Uses the official `landlock` crate (ABI v4+ filesystem + TCP network restriction) + `PR_SET_NO_NEW_PRIVS` + process group `rlimit`/timeout enforcement—requiring **zero root privileges** and starting in **< 3ms**.
   - **Container Backend (`ContainerSandbox`):** Optional `--sandbox docker|podman` backend implementing the exact same trait for CI runners, Windows hosts, or untrusted dependency installation.
2. **Git Workspace Ownership Boundary:**
   - Subagents *never* execute `git commit`, `git push`, or mutate `.git/refs`. Only the trusted parent Coordinator snapshots validated worktree states onto subagent branches (`chamfer/<session>/<agent-id>`).
3. **3-Tier Workspace Combination Pipeline (Minimizing Merge Tokens):**
   - **Tier 1 — Disjoint Tree Merge (`gix` / `git merge-tree`):** When subagents touch disjoint files (enforced by `TaskContract`), the Coordinator merges trees in memory in milliseconds (0 LLM tokens).
   - **Tier 2 — Structural AST Merge (`mergiraf` / GumTree AST driver):** When two subagents both register exports in `lib.rs`/`mod.rs`, add dependencies to `Cargo.toml`, or add separate functions to the same file, syntax-aware Tree-sitter 3-way merging resolves structural non-conflicts deterministically with **0 LLM tokens**.
   - **Tier 3 — Scoped Conflict & Integration Gate:** Only genuine semantic collisions or cross-module compile/test failures trigger the Integrator agent (fed *only* the conflict markers + compiler/UT errors), followed by a mandatory full Unit Test pass inside an `integration` sandbox worktree.

---

### 3.3 Spec-Driven Development (SDD) & Anti-Tampering Unit-Test Loop

Testing is not an afterthought—it is the deterministic oracle that allows our harness to use small prompts and local Ollama models with high confidence. We build testing into **two levels**:

#### A. Runtime Spec-Driven & Unit-Test Loop (`crates/chamfer-verify`)
To eliminate ambiguous "vibe coding" retries and prevent LLM **test tampering** (modifying or deleting assertions to force a green status):

1. **Compact Specification Artifact (`.chamfer/specs/<task>.spec.toml` or EARS Markdown):**
   - Captures *Intent*, *Target Signatures/Types*, *Pre/Post-Conditions & Invariants* (`WHEN ... THE SYSTEM SHALL ...`), and *Edge-Case Matrix* in **150–400 tokens**.
   - Can be written by the developer, passed in by an external agent via skill CLI, or drafted via `chamfer spec new "..."` with human sign-off before coding starts.
2. **Dual-Track Red → Locked Green Execution:**
   - **Track 1 — Spec-to-Test Authoring (`Red`):** A dedicated Test-Author step writes Unit Tests (and property tests where applicable) strictly from the Spec + public signatures *without seeing implementation internals* (preventing tautological tests!). The harness runs them to confirm compilation and expected initial failure (`Red`).
   - **Track 2 — Test-Locked Implementation (`Green`):** The OS Sandbox mounts all test files (`tests/**`, `*_test.*`, spec fixtures) **Read-Only**, and the Coordinator verifies AST/blob hashes of inline `#[cfg(test)]` blocks before accepting any patch. The Coder agent **must** satisfy the immutable tests by fixing production code.
3. **Zero-Bloat Test Output Distiller:**
   - Raw `cargo test` or `pytest` logs routinely dump 5,000–15,000 tokens of noise.
   - `chamfer-verify` natively parses structured outputs (`cargo nextest` / `cargo test` JSON, `pytest` JUnit/short-tb, `vitest`/`jest` JSON, `go test -json`) in Rust and emits **only ~60–150 tokens** of failing test identifiers, assertion left/right diffs, and exact source line numbers.

#### B. Spec-Driven Testing of the Harness Codebase Itself
Every crate in our open-source Rust workspace will enforce:
- **Fast Unit & Integration Suites (`cargo nextest`)** across every parser, scheduler, and adapter.
- **Property-Based Testing (`proptest`)** on fuzzy `SearchReplace`/`UDiff` patching, AST span slicing boundaries, token ledger arithmetic, and sandbox path-traversal canonicalization.
- **Snapshot & Token-Budget Regression Tests (`insta`)**: Snapshot tests not only verify `ratatui` multi-window layouts, they **assert exact token counts on all internal prompt templates** in CI—guaranteeing no future contributor PR accidentally bloats our prompts!

---

### 3.4 Shipped Optimized Skills (`SKILL.md`) & Headless Agent-Callable Protocol

While the harness avoids embedding bloated skills *inside* its internal code-gen prompts, we **ship an official external `skills/` suite** following the open **`SKILL.md` Agent Skills standard** (`agentskills.io`) plus a first-class **headless CLI protocol**. This serves two audiences simultaneously:
1. **Developers** get turnkey, best-practice workflows (`chamfer skill list`, `/spec`, `/race`, `/fix-ci`) tuned for minimum token waste.
2. **External Agentic Orchestrators** (Antigravity, Claude Code, Codex, Cursor, OpenHands, CI bots) can install our skills via `chamfer skill install` and **call `chamfer` directly as their surgical code-generation & verification engine** instead of burning 80k frontier tokens editing files line-by-line via tool calls!

#### Official Shipped Skills Bundle (`skills/`)

| Shipped Skill Directory | Purpose & When Activated | Underlying Headless CLI Invocation |
| :--- | :--- | :--- |
| `skills/chamfer-codegen/SKILL.md` | Delegate bounded single- or multi-file code implementation/refactoring with minimal token burn. | `chamfer exec --files ... --prompt "..." --verify --output json` |
| `skills/chamfer-spec-tdd/SKILL.md` | Drive full Spec-Driven Development: draft/validate spec → lock Red unit tests → sandboxed Green implementation. | `chamfer spec run --spec <path> --lock-tests --output json` |
| `skills/chamfer-swarm/SKILL.md` | Partition multi-module features into disjoint `TaskContract` manifests, execute parallel sandboxed worktree agents, and AST-merge. | `chamfer swarm run --contracts <manifest.toml> --headless --output ndjson` |
| `skills/chamfer-pr-repair/SKILL.md` | Pull GitHub PR / GitLab MR review threads or failing CI logs and produce verified worktree fixes. | `chamfer forge repair --change <id> --verify --output json` |
| `skills/chamfer-dream-ops/SKILL.md` | Trigger offline sleep consolidation, inspect token/yield analytics, or audit learned repo micro-rules. | `chamfer dream run --budget-tokens 200 --output json` |

#### Machine-Callable Headless Receipt (`--output json | ndjson`)
When an external agent calls `chamfer exec --headless --output json`, stdout emits a deterministic, compact JSON receipt (and deterministic semantic exit codes: `0` = Green, `2` = UT/Compile Fail, `3` = Budget Cap Hit, `4` = Unresolved Merge Conflict):
```json
{
  "status": "passed",
  "worktree_path": ".chamfer/worktrees/s-91a/integrator",
  "branch": "chamfer/s-91a/combined",
  "files_changed": ["src/parser.rs", "tests/parser_spec.rs"],
  "verification": { "syntax_ok": true, "tests_passed": 14, "tests_failed": 0 },
  "tokens": { "input": 1840, "cached_input": 620, "reasoning": 210, "code_output": 395 },
  "cost_usd": 0.0,
  "provider": "ollama/qwen2.5-coder:14b"
}
```

---

### 3.5 Multi-Window CLI Visibility Without a Multiplexer (Requirement 2)

Users never have to configure `tmux` or `zellij` to supervise an agent swarm. We provide **two native windowing modes** synchronized over the local Unix Socket IPC bus:

1. **Built-in TUI Tiling & Floating Window Manager (`ratatui` + BSP Tiling Engine):**
   - Full-screen 60fps terminal workspace where every subagent gets a live **Agent Window** showing:
     - Header: `[coder-2 | ollama/qwen2.5-coder:14b | SANDBOXED-UT | 1,420 in / 318 out | 48.2 tok/s | $0.00]`
     - Body: Live syntax-highlighted streaming diff + compact unit-test badge (`Red 0/4 → Green 4/4`).
     - Controls: `[Space] Pause  [a] Approve  [r] Reject/Steer  [i] Raw Wire I/O  [t] UT Output  [z] Zoom  [w] Pop-Out OS Window`.
2. **Native OS Multi-Window "Pop-Out" Mode (Zero Multiplexer):**
   - Pressing `w` (or passing `--os-windows`) spawns **real, independent native OS terminal windows** (auto-detecting Ghostty, WezTerm, Kitty, Alacritty, iTerm2, macOS `Terminal.app`, GNOME Terminal, Windows Terminal) attached via `chamfer watch --session <id> --agent <agent-id>`—draggable across multi-monitor setups with live bidirectional control!

---

### 3.6 Multi-LLM Engine (Ollama-First) & Exact Token/Cost UX (Requirements 3 & 7)

Implemented via a thin, zero-magic `LlmProvider` trait directly over `reqwest` + async streaming parsers (`eventsource-stream` / NDJSON):
- **Ollama Native Adapter (Phase 1 First-Class Target):** Auto-discovers local models (`/api/tags`, `/api/show`, `/api/ps`), separates `<think>` reasoning tokens from code tokens, and records exact `prompt_eval_count`, `eval_count`, `tok/s`, and VRAM load.
- **Cloud & Local Server Adapters:** OpenAI-compatible (`llama.cpp`, `vLLM`, `LM Studio`, `OpenRouter`, `DeepSeek`, `OpenAI`), native Anthropic (with `cache_control` prompt-cache token accounting), and native Gemini.
- **Radical Token & Raw I/O Transparency:**
  - **<2ms Pre-Flight Token Breakdown Bar** (`tokenizers` / `tiktoken-rs`): `[Sys: 118 | Dream: 84 | RepoMap: 540 | Slices: 910 | Spec/UT: 145] => 1,797 Input Tok` with hard per-turn/per-swarm budget gates.
  - **Verbatim Wire Inspector (`[i]` key):** Side-by-side view of exact UTF-8 HTTP request payload and raw streamed output stored in local Zstd content-addressed blobs.

---

### 3.7 Self-Improvement & The "Dreaming" Daemon (Requirement 6)

> [!WARNING]
> **Hard Anti-Bloat Invariant:** Self-improvement must **shrink** cumulative tokens per solved task over time. Any learned memory tier is strictly token-capped ($\le 200$ tokens per matched file scope) with automatic utility-and-decay eviction.

Split into zero-latency **Wake Capture** (SQLite WAL episodic store recording context hit-rate, UT failure deltas, edit-parse retries, and `diff(agent_patch, user_final_commit)`) and a separate low-priority background OS process **`chamfer-dreamd`** (`chamfer dream`, powered by local Ollama at $0.00 cost):

1. **Pass 1 — NREM Scoped Rule Consolidation:** Distills recurring user post-edits and UT/compiler mistakes into path-scoped micro-rules (`[scope = "crates/api/**/*.rs"]`), merging duplicates and evicting low-utility rules under the 200-token ceiling.
2. **Pass 2 — Context Diet & RepoMap Calibration (*ACON* / *Sleep-time Compute*):** Updates repo-specific PageRank co-edit priors (boosting files frequently edited or needed together, pruning dead-weight boilerplate files that wasted input tokens).
3. **Pass 3 — REM Counterfactual Sandbox Replay:** Replays failed/multi-retry historical episodes inside an ephemeral **OS-sandboxed Git worktree**, A/B testing edit formats (`SearchReplace` vs `AnchoredUnifiedDiff`) and compressed prompt variants against the locked Unit Tests to auto-tune `.chamfer/learned/model_profiles.toml`.
4. **Pass 4 — On-Device Apple Silicon MLX QLoRA + ORPO Weight Consolidation & Auditable Dream Journal:** Trains architecture-agnostic QLoRA + ORPO adapters (`presets/chamfer_mlx_tuner.py`) locally inside `16 GB` unified memory under hard clamped-NLL anchor and relative Frobenius trust-region gates, recording full provenance and supporting 1-command `< 5s` rollback (`chamfer dream revert <id>`).

---

### 3.8 Evaluation Architecture: `EleutherAI/lm-evaluation-harness` + Repo Tokenomics Suite

As surfaced in our research, **single-turn function evaluation** (`lm-evaluation-harness`, `EvalPlus`) and **multi-file repository agent evaluation** (`SWE-bench`, `Aider Polyglot`) test two complementary layers. Our evaluation architecture integrates **both** out of the box:

```mermaid
flowchart TD
    subgraph Layer1["Layer 1: Function & Polyglot Benchmarks (EleutherAI lm-evaluation-harness)"]
        LMEval["EleutherAI lm-evaluation-harness (local-chat-completions + custom YAML tasks)"]
        EvalPlus["EvalPlus & MultiPL-E (HumanEval+, MBPP+, Rust/Go/TS/Python)"]
        Proxy["chamfer serve --eval-proxy (Wraps Target LLM in AST + Spec-UT Loop + Token Meter)"]
    end

    subgraph Layer2["Layer 2: Multi-File Repository & Swarm Benchmarks (chamfer-bench)"]
        Polyglot["Aider Polyglot Multi-Language Diff Benchmark"]
        SWE["SWE-bench Lite / Verified Runner (RepoMap + Worktree Sandbox)"]
        DreamEval["Longitudinal Dreaming Eval (50-Commit Replay: Dream OFF vs ON)"]
    end

    subgraph Metrics["Unified Scorecard (JSON + Markdown CI Report)"]
        Score["Pass@1 | Input/Output Tokens per Solved Task | Edit Parse % | Retry Waste % | Cost USD"]
    end

    LMEval --> Proxy
    EvalPlus --> Proxy
    Proxy --> Score
    Polyglot --> Score
    SWE --> Score
    DreamEval --> Score
```

1. **Direct `EleutherAI/lm-evaluation-harness` Integration (`eval/lm_eval/` + `chamfer serve --eval-proxy`):**
   - `chamfer serve --eval-proxy` exposes a local OpenAI-compatible `/v1/chat/completions` endpoint that `lm-evaluation-harness` connects to natively via `--model local-chat-completions`.
   - Allows apples-to-apples **A/B benchmarking** on `humaneval`, `mbpp`, `humaneval_plus`, and custom `lm-eval` YAML coding tasks shipped in `eval/lm_eval/tasks/`:
     - *Run A (Raw Model Baseline):* `lm_eval` → Ollama directly.
     - *Run B (Chamfer-Assisted):* `lm_eval` → `chamfer serve --eval-proxy` (applying compact prompt framing, `tree-sitter` syntax gate, and optional sandboxed UT self-repair) → Ollama.
   - Alongside `lm-eval`'s standard `pass@1` accuracy output, our proxy exports an exact **Tokenomics Sidecar Report** (`tokens_per_passed_sample`, `syntax_error_elimination_rate`, `latency_ms`).
2. **Multi-File Repository & Longitudinal Benchmarks (`crates/chamfer-bench`):**
   - **Polyglot Edit-Format Suite:** Measures multi-language diff application accuracy and token overhead across Rust, Python, TypeScript, Go, and C++.
   - **SWE-bench Lite / Verified Adapter:** Benchmarks end-to-end RepoMap fault localization recall, multi-file sandboxed patching, and total tokens/cost per resolved real-world GitHub issue.
   - **Dreaming Longitudinal Benchmark:** Replays a sequence of 30–50 real repository tasks with Dreaming disabled vs. enabled to verify statistically that offline dreaming **lowers tokens-per-task and raises first-pass UT green rate**.

---

### 3.9 Visible Worktree Folders & Extensible GitHub/GitLab Integration (Requirement 8)

- **Inspectable Agent Folders:** Every subagent's worktree lives at a clean, predictable path (`.chamfer/worktrees/<session>/<agent>/` or sibling `../<repo>-agents/<agent>/`), browseable live in any IDE or the TUI diff viewer (`similar` crate).
- **Extensible `VcsForge` Trait (`crates/chamfer-vcs`):**
  - Pure-Rust `gix` for fast local repository graph/diff inspection + native `git worktree`.
  - First-class **GitHub (`octocrab`)** and **GitLab (REST v4 including self-hosted)** adapters, plus a **15-line TOML Custom CLI Forge hook** for Forgejo/Gitea/Bitbucket.
  - Pulls issues/PR comments/CI failures as compact specs, and pushes verified branches as PRs/MRs complete with an automated **Token, Verification & Sandbox Provenance Receipt**.

---

## 4. Extensible & Open-Source Rust Workspace Layout (Requirements 4 & 5)

Dual-licensed under **`MIT OR Apache-2.0`** with strict modular crate boundaries:

```text
chamfer/
├── Cargo.toml                  # Workspace root, strict lints (clippy::pedantic), shared deps
├── LICENSE-APACHE
├── LICENSE-MIT
├── CONTRIBUTING.md             # SDD workflow & "Zero-Prompt-Bloat" CI token-budget rules
├── crates/
│   ├── chamfer-core/           # Pure domain types & traits (LlmProvider, EditFormat, SandboxBackend,
│   │                           # VcsForge, DreamPass), TokenLedger, SpecContract, IPC protocol
│   ├── chamfer-sandbox/        # Kernel sandboxing: macOS Seatbelt (sandbox_init), Linux Landlock,
│   │                           # read-only .git & locked-UT enforcement, optional Container backend
│   ├── chamfer-context/        # tree-sitter AST indexer, petgraph PageRank RepoMap, AST span slicer,
│   │                           # <2ms pre-flight tokenizer metering (tokenizers / tiktoken-rs)
│   ├── chamfer-patch/          # Search/Replace, Anchored UDiff, WholeFile fuzzy appliers +
│   │                           # 0-ms tree-sitter syntax validator
│   ├── chamfer-verify/         # Spec-Driven Dev engine, Dual-Track Red/Green UT runner,
│   │                           # Rust/Pytest/Vitest/Go JSON test output distiller (~80-tok failures)
│   ├── chamfer-llm/            # Thin streaming HTTP adapters: Ollama (first-class), OpenAI-compat,
│   │                           # Anthropic (prompt-cache accounting), Gemini + pricing TOML engine
│   ├── chamfer-vcs/            # gix inspection, Git Worktree lifecycle, 3-Tier Combiner (gix +
│   │                           # Mergiraf AST merge), GitHub/GitLab/Custom VcsForge adapters
│   ├── chamfer-swarm/          # Coordinator runtime, Unix Socket IPC bus, DAG / Race / Pipe schedulers
│   ├── chamfer-dream/          # SQLite WAL episodic ledger + separate `chamfer-dreamd` sleep process
│   ├── chamfer-tui/            # ratatui BSP multi-window manager, live diff/UT/token gauges,
│   │                           # Raw Wire I/O inspector, cross-platform OS window pop-out spawner
│   ├── chamfer-cli/            # `chamfer` binary (`run`, `exec`, `spec`, `swarm`, `watch`, `dream`,
│   │                           # `skill`, `forge`, `serve --eval-proxy`)
│   └── chamfer-bench/          # Repo-level Polyglot, SWE-bench, & Longitudinal Dreaming benchmarks
├── skills/                     # Official shipped SKILL.md pack for developers & external AI agents
│   ├── chamfer-codegen/SKILL.md
│   ├── chamfer-spec-tdd/SKILL.md
│   ├── chamfer-swarm/SKILL.md
│   ├── chamfer-pr-repair/SKILL.md
│   └── chamfer-dream-ops/SKILL.md
├── eval/
│   └── lm_eval/                # EleutherAI lm-evaluation-harness YAML tasks, runner scripts & A/B CI
└── presets/
    ├── models.toml             # Model profiles, optimal edit formats & token pricing tables
    └── languages/              # Tree-sitter queries (Rust, Python, TS/JS, Go, C/C++)
```

---

## 5. Phased Implementation Roadmap (Spec-Driven Throughout)

### Phase 1: Sandboxed Core Engine, Ollama Streaming, Spec-UT Loop & Token Ledger
1. Scaffold Cargo workspace with `chamfer-core`, `chamfer-sandbox`, `chamfer-llm`, `chamfer-patch`, `chamfer-verify`, `chamfer-vcs` (worktrees), and `chamfer-cli`, establishing `cargo nextest`, `proptest`, and `insta` prompt-token budget snapshot tests from Day 1.
2. Implement **Native OS Sandboxing** (macOS Seatbelt + Linux Landlock) around isolated Git worktrees with read-only `.git` and locked-test enforcement.
3. Implement **Ollama Native Streaming Adapter**, `<2ms` pre-flight token breakdown, SQLite WAL Raw Wire I/O Ledger, `SearchReplace`/`UDiff` patching, and **Sandboxed Unit-Test Verification + Output Distillation** (`cargo test` & `pytest` first).
4. Ship **Headless CLI mode (`chamfer exec --json`)** + initial **`skills/chamfer-codegen/SKILL.md`** and **`skills/chamfer-spec-tdd/SKILL.md`**.

### Phase 2: AST RepoMap, Surgical Context Slicing & `lm-evaluation-harness` Integration
1. Build `chamfer-context` (`tree-sitter` + `ignore` + `petgraph` Personalized PageRank + AST span slicing) so multi-file tasks send only target spans + referenced type/function signatures.
2. Build `chamfer serve --eval-proxy` and `eval/lm_eval/` integration with **`EleutherAI/lm-evaluation-harness`** (plus `EvalPlus`), producing our first automated baseline scorecard comparing Raw Ollama vs. Chamfer-Assisted Ollama (`pass@1` + `tokens_per_solved_task`).

### Phase 3: Multi-Window TUI, OS Pop-Out Windows, Swarms & 3-Tier AST Merge
1. Build the local **Coordinator Unix Socket IPC Bus** and **`chamfer-tui` BSP Tiling Window Manager** (live diffs, token/cost meters, UT badges, Raw Wire I/O Inspector `[i]`, and cross-platform native OS terminal window pop-outs `[w]`).
2. Implement `Contract DAG`, `Tournament Race`, and `Pipeline` swarms in `chamfer-swarm` where every subagent runs in its own OS-sandboxed Git worktree.
3. Implement the **3-Tier Git Workspace Combiner** (`gix` in-memory tree merge → `mergiraf` Tree-sitter AST merge → sandboxed Integrator + combined UT gate) and ship **`skills/chamfer-swarm/SKILL.md`**.

### Phase 4: The Dreaming Daemon (`chamfer-dreamd`) & Longitudinal Self-Improvement
1. Capture implicit human post-edit diffs, UT failure patterns, and context hit-rates in SQLite during Wake runs.
2. Build the standalone **`chamfer-dreamd`** sleep daemon (NREM $\le 200$-token scoped rule distillation, Context Diet PageRank tuning, and REM sandboxed UT replay for model profile optimization) + TUI Dream Journal & **`skills/chamfer-dream-ops/SKILL.md`**.
3. Validate via `chamfer-bench` Longitudinal Dreaming replay + SWE-bench Lite / Polyglot edit benchmarks.

### Phase 5: Multi-Provider LLMs, GitHub/GitLab Forges & Open-Source Release
1. Add OpenAI-compatible, Anthropic (with prompt caching), and Gemini adapters + `.chamfer/pricing.toml`.
2. Implement `VcsForge` for **GitHub (`octocrab`)**, **GitLab (REST v4)**, and **Custom TOML CLI Forges** + **`skills/chamfer-pr-repair/SKILL.md`**.
3. Publish open-source release: cross-platform static binaries, `SKILL.md` installer (`chamfer skill install`), contributor extension guide, and reproducible `lm-evaluation-harness` + `chamfer-bench` scorecards.

---

## 6. Locked-In Architectural Choices & Ollama Model Lineup

### 6.1 Finalized Project Identity & Defaults
- **Project & CLI Binary Name:** **`chamfer`** (`chamfer` CLI, `chamfer-dreamd` background sleep daemon, `chamfer-*` Cargo workspace crates, `.chamfer/` repo directory, `MIT OR Apache-2.0` license — verified available on `crates.io`).
- **Worktree & Kernel Sandbox Default:** Isolated subagent Git worktrees at `<repo>/.chamfer/worktrees/<session>/<agent>/` (sibling folders configurable), wrapped by unprivileged **macOS Seatbelt / Linux Landlock** kernel sandboxes by default (read-only `.git` & locked UTs, network denied during build/test), with Docker/Podman as an opt-in backend.
- **Phase 1–2 Languages & Test Distillers:** **Rust** (`cargo test` / `cargo nextest`) and **Python** (`pytest`), immediately unlocking `EleutherAI/lm-evaluation-harness` (`HumanEval`, `MBPP`, `EvalPlus`, and Rust `MultiPL-E`), followed by TypeScript, Go, and C/C++.
- **External Skill Packaging:** Standard open **`SKILL.md`** specification (`agentskills.io` / `.agents/skills/`) paired with `--headless --output json|ndjson`.
- **Multi-Window UX:** 100% terminal-native (`ratatui` BSP tiling windows + local Unix-socket IPC native OS terminal pop-out windows without `tmux`).

### 6.2 Reference Local & Cloud Model Tiers (`presets/models.toml` & `crates/chamfer-llm/src/hardware.rs`)
Because Chamfer keeps prompts surgical (`< 4,000` tokens typical; `12k–38k` total tokens per `SWE-bench` issue), local Apple Silicon Macs with **16 GB Unified Memory** (`~11 GB` macOS `iogpu` wired-memory ceiling) run `4B`, `7B`, and `mixed_3_4` `14.7B` MLX models without unified-memory swap thrashing, and can optionally escalate to cloud APIs only when local unit tests fail:

| Hardware Tier | Default Model Spec | Footprint / Billing | Architectural Role in Chamfer `v0.7.0` |
| :--- | :--- | :--- | :--- |
| **8 GB Compact (Apple Silicon)** | `vllm/chamfer-qwen3.5-4b-reasoner-v1` | `2.21 GB` weights (`~3.6 GB` active, `$0.00`) | Vision-stripped `<think>`-preserved 4-bit ORPO specialist (`8,192` ctx, Q8 KV cache, embedder off). |
| **16 GB Balanced (Primary Target — e.g. M2 16 GB)** | `vllm/chamfer-qwen2.5-coder-7b-v1` (`--speculative`) → `chamfer-qwen2.5-coder-14b-mixed34` | `4.72 GB` (`7B + 0.5B`) / `7.24 GB` (`14.7B + 0.5B`, `$0.00`) | `~2×` speculative `GEMM` decoding (`35.3` agg. `7B`, `20.3` agg. `14.7B`) with co-served `~95 MB` `bge-small` embedder (`0` OOM headroom). |
| **24–36 GB Performance (Apple Silicon)** | `vllm/chamfer-qwen2.5-coder-14b-mixed34` (`--speculative`) | `7.24 GB` (`32,768` ctx, `$0.00`) | Default high-capacity local coder with deep context headroom. |
| **64 GB+ Workstation Tier** | `vllm/mlx-community/Qwen4-35B-A3B-4bit-text`, `ollama/qwen3-coder:30b`, `ollama/qwen3.8:27b` | `17 – 29.1 GB` (`$0.00`) | Pre-configured in `presets/models.toml` for high-VRAM workstations. |
| **Optional Cloud / Hybrid Escalation Tier** | `gemini/gemini-3.1-flash-lite`, `gemini/gemini-flash-latest`, `deepseek/deepseek-chat`, `anthropic/claude-sonnet-4-5` | `$0.00` Free Tier or `~$0.03–$0.07` per slice | Verification-gated `--routing-policy hybrid` and `architect-hybrid` escalation (`~1.17` requests/task on Polyglot). |

---

## 7. `v0.2` & `v0.3` Production Systems Hardening

Empirical diagnostics across `BigCodeBench-Hard`, `SWE-bench Verified` (12 blind `django` & `sympy` repositories), `Aider Polyglot`, `CRUST-Bench`, Offline Dreaming Held-Out A/B, and `Gemini 3.8 Flash` drove seven compiled Rust systems upgrades (see [BENCHMARKS.md](BENCHMARKS.md) for full ablations):

1. **Speculative Model Cascades (`--cascade m1,m2` in `chamfer-swarm`):** Executes Turn 0 on a fast/free tier (`ollama/qwen3.5:4b` or `ollama/qwen3.5:9b`) and escalates Turn `>= 1` to a stronger local or cloud model (`ollama/qwen3.5:9b`, `gemini/gemini-flash-latest`, `deepseek/...`, `anthropic/...`) with the concrete draft + distilled failing unit-test assertion only when verification fails.
2. **Two-Stage Zero-Tool `RepoMap` Micro-Localization & Specificity-Ranked AST Slicing (`chamfer-context`):** Filters ubiquitous `__init__` hub noise and query stopwords, boosts exact file stems (`+65.0`) and rare symbol definitions/references via IDF weights, slices 14-line headers on giant container classes (`> 130` lines), and scores AST spans by identifier length specificity + body occurrence frequency rather than top-of-file position.
3. **Elision-Aware & EOF-Closed `SEARCH/REPLACE` + Non-Empty Diff Gate (`chamfer-patch`, `chamfer-swarm`):** Matches `SEARCH` blocks cleanly across `# ... (lines X..Y omitted) ...` slicer elision markers when outer anchors match uniquely, accepts EOF-closed single-hunk `=======` blocks gated by non-regressing `0-ms` Tree-sitter syntax validation, infers unique matching files across multi-file `editable_files`, caps `NEED_CONTEXT:` strictly at 1 expansion, and blocks `0`-net-diff turns before verification.
4. **Ephemeral Runtime Test-Artifact Scrubbing (`chamfer-vcs`, `chamfer-swarm`):** Scrubs test-runner side-effect files (`.sqlite3`, `__pycache__`, `.pytest_cache`, `.coverage`) pre/post verification and excludes them from `WorktreeManager::diff_worktree`.
5. **Selective Functional-Only `<think>` Scratchpad (`chamfer-llm`):** Keeps Turn 0 and syntax/compiler repairs at 1-pass non-thinking speed on local Ollama models, activating the native `num_predict: 448` `<think>` scratchpad strictly on post-compile functional assertion failures while reusing MLX prefix KV cache (`21%–25.6%` cache hit rate); reserves full `thoughtsTokenCount + candidatesTokenCount` `maxOutputTokens` headroom on Google Gemini `2.5 / 3.x / 4` streaming calls.
6. **`0-ms` `InterfaceSignatureGuard` & Monotonic `BestWorktreeSnapshot` Rollback (`chamfer-patch`, `chamfer-swarm`):** Protects public Rust/Python function signatures before invoking compilers and restores the highest-scoring `(compiled_ok, tests_passed, -tests_failed)` worktree snapshot if a later retry regresses.
7. **Auto-Triggered Background Dreaming & Zero-Export Cloud Credentials (`chamfer-swarm`, `chamfer-llm`):** Automatically spawns detached `chamfer-dreamd --once --no-rem-replay` at `>= 5` unconsolidated episodes, and loads provider keys (`AQ.` Gemini Auth Keys, OpenRouter, DeepSeek, Anthropic, OpenAI) from `0600` `~/.config/chamfer/<provider>_api_key` files outside Git with automatic HTTP `429`/`503` backoff and daily-RPD fast-fail.
8. **3-Gate Deterministic Smart Router, Hybrid Local-to-Cloud Burst & `"model": "auto"` Gateway (`chamfer-llm`, `chamfer-cli` in `v0.5.0`):** Combines `< 0.1 ms` AST/diagnostic difficulty scoring (**Gate 1**), mid-stream n-gram repetition loop abort (**Gate 2**), and `0-ms` Tree-sitter AST + kernel-sandboxed UT escalation (**Gate 3**) across local fine-tuned `4B` specialists (`chamfer-qwen3.5-4b-patch-v1` / `reasoner-v1`), co-resident text-only `9B` (`SimpleEngine` + `--prefix-trie-cache`), and optional `--routing-policy hybrid` cloud burst—exposed both in CLI/TUI workflows and via `chamfer serve` (`/v1/chat/completions` `"model": "auto"` + `/v1/chamfer/scorecard`).
9. **Decomposed `Localize → Probe → Patch` AST Micro-Pipeline, `Architect-Scribe` Hybrid & Auto-ORPO Teacher→Student Flywheel (`v0.6.0`):** Stage-1 micro-localization jointly selects `target_files` + `target_symbols`, `< 5 ms` pure-Rust `READ_SYMBOL:` / `GREP_SYMBOL:` AST probes retrieve deep method spans and promote discovered files (`2×` blind `SWE-bench` localization), `--routing-policy architect-hybrid` pairs `<= 140`-word upper-tier fix blueprints with local `$0` Scribe code emission (solving `rust::alphametics` `10/10` UTs), and `LedgerStore::get_first_failed_turn_content` automatically turns every rescued episode into a verified contrastive ORPO pair for `chamfer-dreamd` Pass-4 weight consolidation.
10. **Speculative `GEMV → GEMM` Serving, Streaming `mixed_3_4` Quantization, Modular Greenfield Defaults & Hardware-Tiered `/model` UX (`v0.7.0`):** `presets/chamfer_mlx_speculative.py` pairs a co-resident `0.5B` neural drafter with $O(1)$ LCP `ReusablePrefixKVCache`, universal multi-architecture EOS discovery, and `top_p=0.9` retry sampling; `chamfer vllm quantize-mixed` streams `14.7B` checkpoints into `6.41 GiB` (`7.24 GB` active Metal RAM); `discover_lora_target_keys` generalizes QLoRA+ORPO across model families; stack-aware modular software-architecture defaults split greenfield/starter apps cleanly across directories; and `chamfer setup` / TUI `/model` surface hardware-matched `Feleir/*` specialists with automatic `--speculative` startup.

---

## 8. Dual-Product Monorepo: Chamfer Agent (Local macOS Personal Assistant)

Starting in `v0.7.0`, the Chamfer workspace ships a second, complementary local-first product alongside Chamfer Coder — **Chamfer Agent**, reusing `chamfer-core`, `chamfer-llm`, `chamfer-sandbox`, and our `REAP K=64 + down4_m34` MoE compression pipeline (`Feleir/chamfer-assistant-30b-k64-v1`, `7.46 GiB`):

- **`crates/chamfer-memory`:** 3-tier SQLite WAL + FTS5 + recency-decay episodic & semantic memory vault (`<= 300` tok/domain), approval-edit preference logging, NREM rule consolidation, REM ORPO JSONL export, and immutable audit log.
- **`crates/chamfer-policy`:** Non-LLM structural 4-tier Risk Classifier (`read_only`, `local_write`, `external_write`, `destructive`), `<untrusted_content>` delimiter sanitizer & heuristic injection detector, Turn Taint Elevation, thread-safe `ApprovalQueue`, and macOS Seatbelt `.sb` connector confinement profiles.
- **`crates/chamfer-tools`:** First-party **Gmail** & **Slack** connectors (macOS Keychain + local demo sandbox), Local Contacts & Notes, Seatbelt-confined **MCP stdio JSON-RPC 2.0** client, 15-line **Declarative `connector.toml`** engine with host allow-lists (`presets/connectors/`), and **2-Stage Tool Discovery** (`select_tools_for_query` + `discover_tools`).
- **`crates/chamfer-agentd`:** Multi-step Qwen3 `<tool_call>` orchestrator, loopback Axum HTTP + SSE daemon (`127.0.0.1:7878`), and CLI (`serve`, `ask`, `connectors`, `memory`, `dream`, `doctor`).
- **`apps/chamfer-mac/`:** Native SwiftUI (`macOS 14+`) desktop & Menu Bar (`MenuBarExtra`) companion app built with `scripts/build-chamfer-mac.sh`.

See [CHAMFER_AGENT.md](CHAMFER_AGENT.md) for the complete architecture, Keychain setup, connector authoring guide, and HTTP/SSE API reference.
