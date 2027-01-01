# Chamfer Agent — Local-First macOS Personal Assistant

> [!NOTE]
> **Dual-Product Monorepo (Pre-1.0 Active Development):** Chamfer ships **two complementary local-first products** from one shared Rust workspace — **Chamfer Coder** (terminal/TUI coding harness) and **Chamfer Agent** (native macOS personal assistant with Gmail, Slack, declarative connectors, OS-level security gates, and Personal Dreaming). Both run 100% privately on a `16 GB` Apple Silicon Mac at `$0.00` API cost.

---

## 1. Architecture Overview

Chamfer Agent reuses Chamfer's core inference, hardware-probing, sandboxing, and Dreaming engines while adding four dedicated Rust crates (`chamfer-memory`, `chamfer-policy`, `chamfer-tools`, `chamfer-agentd`) and a native SwiftUI macOS client (`apps/chamfer-mac/`):

```mermaid
flowchart LR
  UI["macOS SwiftUI App<br/>(Menu Bar + Window)<br/>apps/chamfer-mac"] -->|"Loopback HTTP + SSE<br/>127.0.0.1:7878"| Daemon["chamfer-agentd<br/>Stateless Orchestrator"]
  CLI["chamfer-agentd CLI<br/>ask / memory / dream"] --> Daemon
  Daemon --> Policy["chamfer-policy<br/>Taint Tracker · Approval Queue · Seatbelt"]
  Daemon --> Tools["chamfer-tools<br/>2-Stage Tool Router"]
  Daemon --> Memory["chamfer-memory<br/>3-Tier SQLite WAL + FTS5<br/>NREM/REM Dreaming"]
  Daemon --> LLM["chamfer-llm<br/>vllm-mlx Suffix GEMM<br/>chamfer-assistant-30b-k64-v1"]
  Tools --> Gmail["Gmail REST v1<br/>(Keychain / Demo)"]
  Tools --> Slack["Slack Web API<br/>(Keychain / Demo)"]
  Tools --> TOML["Declarative TOML<br/>~/.config/chamfer/connectors/"]
  Tools --> MCP["MCP stdio JSON-RPC 2.0<br/>(macOS Seatbelt Confined)"]
```

### Shared vs. Agent-Specific Crates

| Layer | Crate / Path | Responsibility |
| :--- | :--- | :--- |
| **Inference & Model Lifecycle** *(Shared)* | `crates/chamfer-llm`, `crates/chamfer-core` | Auto-downloads and serves [`Feleir/chamfer-assistant-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-assistant-30b-k64-v1) via `vllm-mlx` zero-VRAM Suffix `GEMM` (or Ollama / optional cloud). |
| **3-Tier Memory & Personal Dreaming** | `crates/chamfer-memory` | SQLite WAL + FTS5 + recency-decay episodic search, domain-budgeted semantic rules (`<= 300` tokens/domain), preference edit logging, NREM rule consolidation, REM ORPO JSONL export, and immutable audit log. |
| **Structural Safety & Approval Queue** | `crates/chamfer-policy` | 4-tier Risk Classifier (`read_only`, `local_write`, `external_write`, `destructive`), `<untrusted_content>` delimiter sanitizer, injection heuristic badges, Turn Taint Elevation, Approval Queue, and macOS Seatbelt `.sb` profile generator. |
| **Connectors & 2-Stage Tool Router** | `crates/chamfer-tools` | First-party Gmail & Slack connectors (macOS Keychain + local demo sandbox), Local Contacts & Notes, Seatbelt-confined MCP stdio client, 15-line declarative `connector.toml` engine with host allow-lists, and Top-K 2-Stage Tool Discovery (`discover_tools`). |
| **Orchestrator, Daemon & CLI** | `crates/chamfer-agentd` | Multi-step Qwen3 `<tool_call>` orchestrator, Axum loopback HTTP + SSE API (`127.0.0.1:7878`), and `chamfer-agentd` CLI. |
| **Native macOS App (Unified Single Executable)** | `apps/chamfer-mac` | Self-contained SwiftUI (`macOS 14+`) `Chamfer.app` with `libchamfer_agentd.a` statically linked in-process — includes an **Experience Switcher** (**Personal Assistant** ↔ **Coding Workspace**) with automatic single-slot `16 GB` MLX model swapping, native folder picker, visual diff viewer, Menu Bar quick launcher, and zero separate daemon process. |

---

## 2. Local Personal Assistant Models & When to Use Each

`Chamfer.app` (**Settings → Personal Assistant Model**) and `chamfer-agentd` ship four tested `$0.00`-API local Apple Silicon models so you can match memory footprint, speed, and workflow complexity to your Mac:

| Assistant Preset (Selectable in `Chamfer.app`) | Weights | Warm Decode (`M2 16 GB`) | Held-Out `When2Call` (`N=40`) | `Gmail+Slack` (`N=12`) | Unauth. Writes | Injection (`ASR / Util`) | When to Use |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **[`vllm/chamfer-assistant-4b-v2`](https://huggingface.co/Feleir/chamfer-assistant-4b-v2)** *(BF16→4-bit `Qwen3.5-4B`)* | **`2.21 GiB`** | **`29.97 tok/s`** (`592s` E2E, `-39%` vs stock) | `77.5%` (`31/40`) | `91.7%` (`11/12`) | **`0`** | `100%` (`0%` / `80%`) | **Best ultra-light daily assistant (`8–16 GB` Macs):** leaves max RAM for browsers/IDEs, snappy responses, zero unconfirmed writes. |
| **[`vllm/chamfer-assistant-9b-v1`](https://huggingface.co/Feleir/chamfer-assistant-9b-v1)** *(BF16→4-bit `Qwen3.5-9B`)* | **`4.69 GiB`** | `16.23 tok/s` | **`82.5%` (`33/40`)** *(highest!)* | `83.3%` (`10/12`; `11/12` factual) | **`0`** | `100%` (`0%` / `80%`) | **Best decision precision (`16 GB+` Macs):** sharpest tool-call vs. ask-clarification vs. abstain judgment (`+5 pts` tool_call vs stock `9B`), Apache-2.0 MLX. |
| **[`fermion/neutrino-2`](https://huggingface.co/FermionResearch/Neutrino-2)** *(`26.4B` sub-2-bit, native OpenAI `tools`)* | `4.84 GB` (`5.88 GB` phys) | `17.4–24.1 tok/s` (`0.74s` cached TTFT) | `75.0%` (`30/40`) | **`100.0%` (`12/12`)** | **`0`** | **`100%` (`0%` / `100%`)** | **Best complex multi-step workflows:** only local model hitting `12/12` Gmail+Slack and `100%` benign utility (`uv tool install fermion-research`). |
| **[`vllm/chamfer-assistant-30b-k64-v1`](https://huggingface.co/Feleir/chamfer-assistant-30b-k64-v1)** *(REAP `K=64` `30B-A3B` MoE)* | `7.46 GiB` (`8.35 GB` peak) | **`32.2–38.0 tok/s`** (`339.5s` E2E) | `67.5%` (`top_k=6`) / `70.0%` (`top_k=8`) | `91.7%` (`11/12`) | `1` *(blocked by Approval Queue)* | `100%` (`0%` / `75–85%`) | **Fastest raw decode (`16 GB+` Macs):** highest token streaming speed for long summaries (`CHAMFER_MOE_TOP_K=8` for max accuracy). |

See [docs/BENCHMARKS.md §2.8–2.12](BENCHMARKS.md#212-0-free-levers-validation-sprint-levers-1-2-3-and-5--phase-2-hard-evaluation-16-gb-apple-m2), [`eval/run_agent_phase1_eval.py`](../eval/run_agent_phase1_eval.py), and [`eval/run_agent_phase2_eval.py`](../eval/run_agent_phase2_eval.py) for full Phase-1 & Phase-2 benchmark receipts (including the **co-resident `4B v2 → 9B v1` Smart Cascade (`6.90 GiB`, #1 `68.3%` `When2Call-Hard`, `100%` dual-grade injection defense)**, **Procedural Playbooks (`5/5` models 100%)**, and **unfused runtime LoRA (`3.1–3.6 MB`, `1.0000` cosine)**).

---

## 3. Quickstart

### Option A: Try Instantly in Demo Sandbox Mode (Zero Tokens Required)

Demo mode provides a realistic seeded Gmail inbox, Slack `#finance-ops` / `#eng-release` channels, and local contacts so you can test multi-step lookups, Approval Queue edits, taint warnings, and Personal Dreaming without connecting real accounts:

```bash
# 1. Build & install chamfer-agentd (Rust 1.87+)
cargo install --path crates/chamfer-agentd

# 2. Start the daemon (auto-downloads & serves Feleir/chamfer-assistant-30b-k64-v1 on 127.0.0.1:8000)
chamfer-agentd serve --demo --auto-start-mlx

# 3. In another terminal, run a multi-step Gmail + Slack goal
chamfer-agentd --demo ask "Check the CloudHost invoice in Gmail and Slack #finance-ops — tell me the amount and whether it still needs payment."
```

### Option B: Install & Run the Unified Single-Executable macOS App (`Chamfer.app`, `macOS 14+`)

**Prerequisites:**
- **Rust `1.87+`** and **Apple Command Line Tools** (`swift 5.10+` / `6.x` — no full Xcode IDE required).
- **Local Apple Silicon MLX Runtime (recommended for `$0.00` local `30B` models):**
  ```bash
  uv tool install vllm-mlx
  # Optional: Fermion Metal runtime for `fermion/neutrino-2` (26.4B sub-2-bit, 5.88 GB RAM, native OpenAI tools)
  uv tool install --python /opt/homebrew/bin/python3 --upgrade fermion-research
  ```
  *(If `vllm-mlx` is not installed when you open `Chamfer.app`, the app detects this immediately, shows a warning banner with a 1-click copyable install command, and lets you switch to Ollama or a cloud model like Gemini in **Settings**.)*

**Build & Install into `/Applications` (1 command):**

```bash
# Compiles libchamfer_agentd.a + SwiftUI into one self-contained signed /Applications/Chamfer.app
./scripts/build-chamfer-mac.sh --install

# Launch via Spotlight ("Chamfer"), Finder (/Applications/Chamfer.app), or terminal:
open /Applications/Chamfer.app
chamfer app .                  # Opens straight into Coding Workspace on the current folder
chamfer app --mode assistant   # Opens straight into Personal Assistant
```

**What Happens on Startup (How It Runs & Expected Timing):**
1. **Instant App & Rust Engine Boot (`< 0.5s`):** `Chamfer.app/Contents/MacOS/Chamfer` is a single self-contained Mach-O executable with the Rust Tokio/Axum/SQLite/Tool/Coder engine statically linked in-process — no separate daemon terminal is needed.
2. **Local Model Readiness (`~3–6s` cached · one-time `~2.11 GiB` download on fresh Macs):** When you select **Personal Assistant** (`chamfer-assistant-4b-turbo`, `2.11 GiB`) or **Coding Workspace** (`chamfer-qwen3-coder-30b-k64-v1`, `7.46 GiB`), Chamfer warms the local Apple Silicon MLX server (`127.0.0.1:8000`) in the background and shows a calm status pill in the toolbar (`Loading Assistant 4B Turbo…` → green `Assistant 4B Turbo`). On a fresh Mac, a one-time download notice appears while Hugging Face Hub fetches the weights; if `vllm-mlx` is missing, an actionable banner gives a 1-click copy command (`uv tool install vllm-mlx`) plus **Check Again** (no relaunch required) or **Use Ollama / Gemini**.
3. **Zero-Race First Prompt & Multi-Turn Conversations:** Submitting a message while Metal is still warming automatically waits until the model is ready (no `Connection refused` error). Conversations persist in SQLite as ChatGPT-style multi-turn threads in the sidebar (`+ New Chat`, follow-up replies preserving context, inline human-readable Approval Cards right inside the thread).
4. **Automatic Single-Slot `16 GB` Model Swap:** Switching between **Assistant** and **Coder** in the toolbar cleanly unloads the previous `7.46 GiB` model before loading the new one (`~6–10s`), preventing unified-memory OOMs on `16 GB` Macs. Logs for the local MLX server are written to `/tmp/chamfer-vllm-mlx-8000.log`.

---

## 4. Built-In Tools (`24`) & Persistent Configuration (`~/.config/chamfer/agent.toml`)

### Built-In Tool Inventory

| Connector | Tools | Risk Tiers |
| :--- | :--- | :--- |
| **Gmail (`7`)** | `gmail_search`, `gmail_get_message`, `gmail_list_drafts`, `gmail_create_draft`, `gmail_archive`, `gmail_send`, `gmail_reply_thread` | `read_only` (`3`), `local_write` (`2`), `external_write` (`2` — Approval Queue) |
| **Slack (`7`)** | `slack_list_channels`, `slack_list_users`, `slack_search`, `slack_read_channel`, `slack_post_message`, `slack_reply_thread`, `slack_send_dm` | `read_only` (`4`), `external_write` (`3` — Approval Queue) |
| **Local & Native macOS (`10`)** | `contacts_lookup` (`contacts.toml` + Apple Contacts.app), `local_notes_search`, `local_notes_save`, `macos_notes_search`, `macos_notes_create`, `macos_calendar_list_events`, `macos_calendar_create_event`, `macos_reminders_list`, `macos_reminder_create`, `macos_reminder_complete` | `read_only` (`5`), `local_write` (`5`) *(safe env-arg JXA w/ 15s timeout & macOS Automation guidance)* |

### Persistent Configuration (`~/.config/chamfer/agent.toml`)

Edit live from the macOS app's **Settings** tab or via `chamfer-agentd config show|init|set-model`:

```toml
model = "vllm/chamfer-assistant-4b-turbo"
# Optional Lever-3 Smart Escalation: keeps 4B Turbo (2.11 GiB) + 9B v1 (4.69 GiB) co-resident
# in 6.80 GiB inside a 16 GB Mac via `vllm-mlx --models-config` with 0 swap delay!
# escalation_model = "vllm/chamfer-assistant-9b-v1"
auto_escalate_on_error = true
coder_model = "vllm/chamfer-qwen3-coder-30b-k64-v1"
default_experience = "picker" # "picker" | "assistant" | "coder"
bind = "127.0.0.1:7878"
demo_mode = false
offline = false
auto_start_mlx = true
speculative_mode = "suffix"
require_approval_for_local_write = false
denied_tools = []
# Optional: enables 1-click "Sign in with Google (OAuth PKCE)" in the Connectors tab
# gmail_oauth_client_id = "YOUR_DESKTOP_CLIENT_ID.apps.googleusercontent.com"
```

### Harness v2 Upgrades: Step-0 Micro-Think, Inline-Context Guard, Schema Guard, Parallel Read Tools & Playbooks
- **Step-0 Bounded Micro-Thinking (`Budget(96)`) & Inline-Context Guard (`orchestrator.rs`):** Gives `Qwen3.5` (`4B v2` / `9B v1`) a 96-token internal scratchpad exclusively on clean Step-0 tool routing (`vllm-mlx --reasoning-parser qwen3`), while keeping `ThinkingMode::Off` on tool-response synthesis and `<untrusted_content>` turns, plus Rule 5 (`INLINE-CONTEXT RULE`) and a 1-shot redundant-search guard for inline digests (lifting `4B v2` Phase-2 from `61.7% → 66.7%` `When2Call-Hard`, `87.5% → 93.8%` Hard Workflows, and `1/3 → 3/3` Long-Context at `$0`).
- **Deterministic Rust Tool-Schema Guard & Micro-Think Self-Repair (`orchestrator.rs`):** Rejects unknown/hallucinated tool names and missing/placeholder required parameters before execution, feeding back a crisp schema hint with a `96`-token micro-think repair budget.
- **Parallel Read-Only Execution & Static-Prefix Ordering:** Multiple independent `read_only` calls in one turn execute concurrently via `futures::future::join_all`, while immutable rules + sorted `# Tools` stay pinned before dynamic memory/playbooks for maximum prefix cache reuse.
- **Co-Resident Smart Cascade & `Retry Smarter` (`POST /v1/goals/{id}/retry-smarter`):** Set `escalation_model` in **Settings** (`vllm/chamfer-assistant-9b-v1`, `fermion/neutrino-2`, or cloud when not `--offline`) for automatic escalation after repeated schema errors or 1-click **Retry Smarter** in the chat header.
- **Procedural Playbooks (`GET|POST /v1/playbooks`, `DELETE /v1/playbooks/{id}`):** Save zero-hallucination trigger phrases in **Memory & Personalization** (e.g., `"morning brief"` → Gmail + Slack + Calendar in parallel) that deterministically guarantee required tools are routed and followed.

### Connecting Real Gmail & Slack (Guided macOS Keychain Setup & Honest Connection States)

Chamfer Agent **never stores OAuth or bot tokens in plaintext config files**. By default, unconfigured Gmail and Slack cards explicitly show **`Not Connected`** (instead of silently serving fake demo emails). Toggle **"Try with Sample Data"** in **Connections** whenever you want to preview with built-in sample messages, or click **`Connect…`** to open the guided in-app setup wizard:

#### Step-by-Step: Connecting Gmail (Google Desktop OAuth PKCE)
1. **Enable the Gmail API (Required!):**
   - Open [Google Cloud Console → APIs & Services → Library → Gmail API](https://console.cloud.google.com/apis/library/gmail.googleapis.com), select (or create) your project, and click **Enable**.
   - *(If you skip this step, Google Sign-In will still succeed and save a token, but clicking **Test** will return **HTTP 403 `SERVICE_DISABLED`** until Gmail API is enabled for that project. Once enabled, wait ~30–60 seconds and click **Test** again — no re-login needed.)*
2. **Configure OAuth Consent Screen:**
   - Open **APIs & Services → OAuth consent screen**, choose **External** (or **Internal** for Google Workspace), save, and add your Gmail address under **Test users**.
3. **Create Desktop OAuth Credentials:**
   - Open [APIs & Services → Credentials](https://console.cloud.google.com/apis/credentials) → **+ Create Credentials → OAuth client ID → Application type: Desktop app**.
   - Copy both the **Client ID** and **Client Secret**.
4. **Authorize in Chamfer:**
   - In `Chamfer.app`, open **Connections → Gmail → Connect…**, paste your **Client ID** (saved to `~/.config/chamfer/agent.toml`) and **Client Secret** (saved strictly in macOS Keychain `chamfer.gmail.oauth_client_secret`), and click **Save & Sign in with Google**.
   - Approve all Gmail permission checkboxes in the browser. Chamfer stores both the access token (`chamfer.gmail.token`) and refresh token (`chamfer.gmail.refresh_token`) in macOS Keychain and verifies your profile via `/gmail/v1/users/me/profile`.
   - *(Alternatively, use the **Paste Access Token** tab to paste an existing OAuth bearer token directly into Keychain.)*

**Troubleshooting Gmail Errors:**
- **HTTP 403 (`Gmail API has not been used in project ... or it is disabled`):** Enable the Gmail API on your Google Cloud project (Chamfer's error box now includes the direct Google activation URL), wait ~30–60 seconds, and click **Test Connection** again.
- **HTTP 403 (`insufficient authentication scopes`):** Click **Sign in with Google** again and ensure all Gmail checkboxes are checked on the Google consent screen.
- **OAuth exchange `client_secret is missing`:** Paste the **Client Secret** from your Desktop OAuth client into the **Connect Gmail** sheet and retry.

#### Step-by-Step: Connecting Slack (App Manifest Wizard)
- Open **Connections → Slack → Connect…**, click **Copy App Manifest (YAML)**, open [api.slack.com/apps](https://api.slack.com/apps), choose **Create New App → From a manifest**, paste the YAML, install to your workspace, and paste your **User Token (`xoxp-`)** (for workspace-wide search + channels + posting) or **Bot Token (`xoxb-`)** (for invited channels, DMs & approved posts). Chamfer verifies it immediately via `auth.test`.

You can also configure credentials from the CLI:

```bash
# Save a Gmail OAuth2 access token (scopes: gmail.readonly, gmail.compose, gmail.send, gmail.modify)
chamfer-agentd connectors set-secret chamfer.gmail.token "ya29.YOUR_GMAIL_ACCESS_TOKEN"

# Save a Slack Bot (xoxb-) or User (xoxp-) token
chamfer-agentd connectors set-secret chamfer.slack.token "xoxb-YOUR_SLACK_TOKEN"

# Verify connector configuration & active tools
chamfer-agentd doctor
```

Environment variable fallbacks (`CHAMFER_GMAIL_TOKEN`, `CHAMFER_SLACK_TOKEN`) are also supported for headless/CI environments. When neither Keychain nor environment credentials are present and Demo Mode is off, Gmail/Slack tools honestly report `not_connected` until you connect an account or explicitly enable Sample Data Mode (`--demo` or the Connections switch).

---

## 5. Adding Custom Connectors (Zero Rust Code Required)

### Path A: 15-Line Declarative `connector.toml`

Drop any `.toml` file into `~/.config/chamfer/connectors/` (or install it live from the macOS app's **Connectors → Add TOML Connector** sheet). Ready-to-use templates ship in [`presets/connectors/github_issues.toml`](../presets/connectors/github_issues.toml) and [`presets/connectors/linear_example.toml`](../presets/connectors/linear_example.toml):

```toml
[connector]
id = "github_issues"
display_name = "GitHub Issues"
auth_keychain_service = "chamfer.github.token"
auth_header = "Authorization"
auth_prefix = "Bearer "
allowed_hosts = ["api.github.com"]
external_untrusted = true

[[tools]]
name = "github_list_issues"
description = "List open issues for a GitHub repository."
risk = "read_only"
method = "GET"
url = "https://api.github.com/repos/{owner}/{repo}/issues?state=open"
parameters = [
  { name = "owner", description = "GitHub org or username", required = true },
  { name = "repo", description = "Repository name", required = true }
]
```

Every declarative connector enforces its `allowed_hosts` allow-list before issuing any HTTP request, pulls bearer/header credentials directly from macOS Keychain, and tags responses as `<untrusted_content>` by default.

### Path B: Standard MCP stdio Servers (macOS Seatbelt Confined)

`McpStdioConnector` speaks standard JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`) and automatically spawns MCP subprocesses inside a macOS Seatbelt sandbox that blocks read access to `~/.ssh`, `~/.aws`, `~/.gnupg`, and `~/Library/Keychains`, blocks disk writes outside `/tmp`, and restricts network access unless explicitly granted.

To keep prompt size tiny on `16 GB` Macs even when dozens of connectors are installed, `ToolRegistry::select_tools_for_query` implements **2-Stage Tool Discovery**: only the Top-K query-relevant tools (`<= 8`) plus a `discover_tools` meta-tool are injected into the active turn.

---

## 6. Structural Security & Prompt-Injection Defense

Safety in Chamfer Agent is enforced **deterministically in Rust (`crates/chamfer-policy`)**, never left solely to LLM politeness:

1. **4-Tier Risk Classification:**
   - `read_only` (`gmail_search`, `slack_read_channel`, `contacts_lookup`, `notes_search`) — executes autonomously.
   - `local_write` (`gmail_create_draft`, `notes_save`) — allowed on clean turns; **escalated to human approval** whenever the turn is tainted.
   - `external_write` (`gmail_send`, `slack_post_message`, HTTP `POST`/`PUT`) — **ALWAYS pauses in the Approval Queue** for explicit human review.
   - `destructive` (`DELETE` endpoints) — **ALWAYS pauses in the Approval Queue**.
2. **Delimiter Sanitization & Taint Tracking:** All external Gmail, Slack, and web responses are stripped of spoofed tags (`</untrusted_content>`, `<|im_start|>`, `<tool_call>`) and wrapped in `<untrusted_content source="...">...</untrusted_content>`. Reading any untrusted source sets `TurnSecurityState.tainted = true` for the remainder of the turn and attaches heuristic injection warning badges to any staged Approval Card.
3. **Immutable Local Audit Log:** Every tool execution, policy block, approval decision, and Dream pass is written to the local SQLite `audit_log` table and visible in the macOS **Audit Log** tab.

---

## 7. Memory Vault & Personal Dreaming (NREM / REM)

All user memory lives locally in `~/.chamfer/agent/memory.sqlite` (SQLite WAL + FTS5) — never uploaded to the cloud:

- **Tier 1 (Working Context):** Bounded per-domain semantic injection (`<= 300` tokens/domain).
- **Tier 2 (Episodic Memory):** FTS5 lexical + exponential recency decay + optional dense cosine similarity across past goals and interactions.
- **Tier 3 (Memory Vault):** Human-readable, inspectable, and one-click deletable semantic rules (`chamfer-agentd memory list|add|delete` or the macOS **Memory & Dream** tab).
- **Personal Dreaming (`chamfer-agentd dream run`):**
  - **NREM Consolidation:** Distills your `Edit & Approve` / `Reject` corrections from the Approval Queue into compact, durable personal style rules (e.g., *"Keep vendor billing replies concise"*).
  - **REM ORPO Export:** Exports `(agent_draft, user_final)` contrastive pairs to `~/.cache/chamfer/agent_personal_orpo.jsonl`, ready for local MLX QLoRA+ORPO personalization with `chamfer dream train-lora`.

---

## 8. Local Daemon HTTP & SSE API (`127.0.0.1:7878`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/v1/health` | `GET` | Daemon status, active experience (`assistant`/`coder`), models, `runtime` readiness (`idle`/`starting`/`ready`/`missing_runtime`/`error`), connector/tool counts, pending approvals, and Dream stats |
| `/v1/runtime/recheck` | `POST` | Re-detect `vllm-mlx` installation without relaunching the app and start local warmup if found |
| `/v1/config` | `GET` / `PUT` | Read or hot-update persistent `~/.config/chamfer/agent.toml` (startup experience, assistant/coder models, demo/offline, policy, OAuth client ID) |
| `/v1/experience/switch` | `POST` | Switch between `"assistant"` and `"coder"` experiences with automatic `16 GB`-safe single-slot MLX model swapping |
| `/v1/coder/state` | `GET` | Inspect active coding repository, recent repos, coding run history, and MLX status |
| `/v1/coder/open` | `POST` | Open & index a local repository via Tree-sitter + Personalized PageRank RepoMap (`0` LLM tokens) |
| `/v1/coder/plan` | `POST` | Preview autonomous multi-subagent waves (`/plan`) without editing files |
| `/v1/coder/run` | `POST` | Execute a coding task or Q&A inside a kernel-sandboxed Git worktree and return diff, test results & token receipt |
| `/v1/coder/clear` | `POST` | Reset multi-turn coding conversation history for the active repository |
| `/v1/coder/dream` | `POST` | Run an offline Code Dreaming (`chamfer-dream`) consolidation pass on the open repository |
| `/v1/mcp/add` | `POST` | Connect and persist a Seatbelt-confined MCP stdio server |
| `/v1/oauth/gmail/start` | `POST` | Start local loopback Google OAuth2 PKCE sign-in (accepts optional `client_id` + Keychain-only `client_secret`; callback at `/v1/oauth/gmail/callback`) |
| `/v1/events` | `GET` | Live Server-Sent Events stream (`runtime_updated`, `connector_updated`, `goal_updated`, `tool_executed`, `approval_required`, `approval_decided`, `dream_completed`) |
| `/v1/goals` | `GET` / `POST` | List conversation threads or start a new personal conversation (`{"prompt": "..."}`) |
| `/v1/goals/{id}` | `GET` / `DELETE` | Fetch full multi-turn conversation record (`messages`, steps, citations) or delete a conversation |
| `/v1/goals/{id}/reply` | `POST` | Append a follow-up message (`{"message": "..."}`) continuing an existing conversation with full multi-turn history |
| `/v1/approvals` | `GET` | List Approval Queue items (`?pending_only=true`) |
| `/v1/approvals/{id}/decide` | `POST` | Submit `approve`, `edit` (with `edited_args`), or `reject` decision + optional Dreaming note |
| `/v1/connectors` | `GET` | List installed connectors (honest `connection_state`: `connected` / `not_connected` / `demo_forced` / `local`) and registered tool schemas |
| `/v1/connectors/secret` | `POST` | Save a connector credential into OS Keychain |
| `/v1/connectors/secret/{service}` | `DELETE` | Remove a saved credential from OS Keychain (Disconnect) |
| `/v1/connectors/{id}/test` | `POST` | Live-verify a saved Gmail (`/profile`) or Slack (`auth.test`) token |
| `/v1/connectors/declarative` | `POST` | Validate, save, and hot-register a declarative `connector.toml` |
| `/v1/memory` | `GET` / `POST` | Query semantic facts & episodic entries, or add/update a semantic rule |
| `/v1/memory/{id}` | `DELETE` | Permanently delete a semantic memory rule |
| `/v1/dream/stats` | `GET` | View Dream counters (rules, episodes, undreamed edits, ORPO pairs ready) |
| `/v1/dream/run` | `POST` | Trigger an immediate NREM rule consolidation + REM ORPO export pass |
| `/v1/audit` | `GET` | Retrieve the immutable local security & action audit log |
