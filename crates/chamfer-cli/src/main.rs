mod eval_proxy;
mod skills;

use anyhow::{Context, Result};
use chamfer_bench::{
    CrustBenchConfig, PolyglotBenchConfig, run_crust_benchmark, run_longitudinal_dream_benchmark,
    run_polyglot_benchmark, run_repomap_slicing_benchmark,
};
use chamfer_core::{
    ChangeRequestPayload, ControlCommand, DEFAULT_MAX_DREAM_RULE_TOKENS, EditFormatKind,
    LedgerStore, LlmProvider, ModelPickerItem, SandboxBackend, SessionEvent, SpecContract,
    SwarmManifest, ThinkingMode, encode_ndjson,
};
use chamfer_dream::{
    DreamConfig, export_verifiable_training_dataset, find_mlx_python_binary,
    fuse_text_only_mlx_checkpoint, quantize_mixed_mlx_checkpoint, run_dream_cycle,
    run_mlx_lora_post_training_pass,
};
use chamfer_llm::{
    DEFAULT_FERMION_MODEL, DEFAULT_VLLM_EMBEDDING_MODEL, DEFAULT_VLLM_MLX_MODEL, FermionManager,
    HardwareTier, OllamaProvider, PricingRegistry, ProviderRouter, RoutingPolicy,
    UserChamferConfig, VllmMlxManager, discover_mlx_models, find_fermion_binary,
    find_vllm_mlx_binary, infer_default_speculative_drafter, is_fermion_model_cached,
    is_offline_mode_configured, normalize_fermion_model_id, normalize_hf_model_id, probe_hardware,
    recommend_local_config, resolve_local_fused_or_textonly_dir, should_enable_vllm_embedding,
};
use chamfer_sandbox::{ContainerSandbox, NativeOsSandbox};
use chamfer_swarm::{
    AgentRunRequest, ConversationTurnSummary, CoordinatorBus, MigrationPlan, RuntimeDeps,
    auto_discover_migration_steps, build_conversation_turn_summary, connect_ipc_client,
    format_interactive_plan_preview, is_folder_inquiry_prompt, plan_autonomous_subagents,
    run_autonomous_agent_or_subagents, run_checkpointed_migration, run_dag_swarm, run_race_swarm,
    run_single_agent_pipeline, run_spec_tdd_pipeline,
};
use chamfer_tui::{MultiWindowApp, run_interactive_tui, spawn_popout_os_window};
use chamfer_vcs::{
    WorktreeHandle, WorktreeManager, detect_remote_forge, format_token_receipt_markdown,
};
use clap::{Parser, Subcommand, ValueEnum};
use eval_proxy::{EvalProxyState, run_eval_proxy_server};
use std::collections::{HashMap, HashSet};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Human,
    Json,
    Ndjson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SandboxChoice {
    Native,
    Docker,
}

#[derive(Debug, Parser)]
#[command(
    name = "chamfer",
    version,
    about = "Chamfer: Ultra-low-token, kernel-sandboxed, pure code-generation agentic harness (run `chamfer` with no subcommand for interactive multi-window TUI)"
)]
struct Cli {
    /// Target project/Git directory (defaults to current folder `.`)
    #[arg(long, global = true, default_value = ".")]
    repo: PathBuf,

    /// Default model or speculative cascade for interactive workspace mode (`auto` = hardware-probed Chamfer specialist)
    #[arg(short, long, default_value = "auto")]
    model: String,

    /// Auto-start Apple Silicon `vllm-mlx` server with this Hugging Face MLX model (e.g. `mlx-community/Qwen3.5-4B-MLX-4bit` or `mlx-community/Qwen3.5-9B-MLX-4bit`)
    #[arg(long)]
    vllm: Option<String>,

    /// Disable automatic apply of verified patches in interactive workspace mode
    #[arg(long)]
    no_auto_apply: bool,

    /// Air-gapped compliance lock: block all non-loopback cloud LLM connections
    #[arg(long, global = true)]
    offline: bool,

    /// Disable co-served local semantic embedding model (`bge-small-en-v1.5-4bit`) on `vllm-mlx`
    #[arg(long, global = true)]
    no_embedding_model: bool,

    /// Enable Best-of-N parallel candidate sampling (`N=3`) on continuous-batching local AI
    #[arg(long, global = true)]
    boost: bool,

    /// 3-Gate model routing policy (`local-only` = $0 air-gapped default, `hybrid` = local-first + cloud burst on UT fail, `auto`)
    #[arg(
        long,
        global = true,
        default_value = "local-only",
        env = "CHAMFER_ROUTING_POLICY"
    )]
    routing_policy: String,

    /// Explicit cloud burst model spec for `--routing-policy hybrid` (e.g. `gemini/gemini-flash-latest` or `deepseek/deepseek-chat`)
    #[arg(long, global = true, env = "CHAMFER_HYBRID_CLOUD_MODEL")]
    hybrid_model: Option<String>,

    /// Disable Gate-1 pre-emptive Turn-0 difficulty routing (use strictly linear Turn 0 -> Turn 1 cascade)
    #[arg(long, global = true)]
    no_smart_route: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch interactive multi-window TUI workspace on the target folder (default when no subcommand is given)
    #[command(visible_alias = "tui")]
    Ui {
        /// Model or speculative cascade (`auto` = hardware-probed Chamfer specialist, `vllm/chamfer-qwen3-coder-30b-k64-v1`, etc.)
        #[arg(short, long, default_value = "auto")]
        model: String,
        /// Auto-start Apple Silicon `vllm-mlx` server with this Hugging Face MLX model
        #[arg(long)]
        vllm: Option<String>,
        /// Disable automatic apply of verified patches onto working folder
        #[arg(long)]
        no_auto_apply: bool,
    },

    /// Discover installed local Ollama models, cached Apple Silicon vLLM-MLX models, and configured cloud profiles
    Models,

    /// Auto-profile hardware (RAM/Metal/VRAM) and write tuned `~/.config/chamfer/config.toml`
    Setup {
        /// Apply recommended local configuration non-interactively
        #[arg(long)]
        auto: bool,
        /// Disable co-served `vllm-mlx` semantic embedder in saved config
        #[arg(long)]
        disable_embedding: bool,
    },

    /// Run 6-point hardware, Metal/VRAM, kernel sandbox, co-served embedder, and Dream LoRA health scorecard
    Doctor {
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },

    /// Run $0 air-gapped AST + local AI pre-commit bug & Dream-rule review on staged or working git diff
    Review {
        /// Review `git diff --cached` (staged changes) instead of unstaged working tree changes
        #[arg(long)]
        staged: bool,
        #[arg(short, long)]
        model: Option<String>,
    },

    /// Manage local Apple Silicon `vllm-mlx` continuous-batching server (`start <model>`, `stop`, `status`, `list`, `optimize`)
    Vllm {
        #[command(subcommand)]
        action: VllmAction,
    },

    /// Execute a surgical code-generation task in an isolated sandboxed Git worktree
    Run {
        /// Coding task description
        prompt: String,
        /// Target model (`ollama/qwen3.5:9b`, or comma-separated cascade `ollama/qwen3.5:4b,ollama/qwen3.5:9b`)
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        /// Optional speculative escalation chain (e.g. `ollama/qwen3.5:4b,ollama/qwen3.5:9b`)
        #[arg(long, value_delimiter = ',')]
        cascade: Vec<String>,
        /// Optional pinned target files (comma-separated or repeated)
        #[arg(short, long, value_delimiter = ',')]
        files: Vec<String>,
        /// Open full-screen Ratatui multi-window workspace
        #[arg(long)]
        tui: bool,
        /// Pop out a dedicated native OS terminal window attached over IPC
        #[arg(long)]
        os_window: bool,
        /// Apply verified worktree patch directly onto main working directory (enabled by default unless `--no-apply` is set)
        #[arg(long)]
        apply: bool,
        /// Preview diff inside an isolated worktree without updating working directory files
        #[arg(long, alias = "dry-run")]
        no_apply: bool,
        /// Skip sandboxed unit-test verification (still runs 0-ms Tree-sitter syntax gate)
        #[arg(long)]
        no_verify: bool,
        /// Custom verification command override
        #[arg(long)]
        verify_cmd: Option<String>,
        /// Maximum stateless repair retries
        #[arg(long, default_value_t = 2)]
        max_retries: u32,
        /// Hard pre-flight input token cap
        #[arg(long, default_value_t = 8192)]
        budget: u32,
        /// Enable reasoning/thinking tokens
        #[arg(long)]
        think: bool,
        /// Sandbox backend (`native` = macOS Seatbelt / Linux Landlock, `docker` = OCI container)
        #[arg(long, value_enum, default_value_t = SandboxChoice::Native)]
        sandbox: SandboxChoice,
    },

    /// Headless machine-callable code engine for external AI agents, Skills, and CI pipelines
    Exec {
        /// Task instruction (or omit and pass via `--stdin`)
        #[arg(short, long)]
        prompt: Option<String>,
        /// Read task prompt from stdin
        #[arg(long)]
        stdin: bool,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        /// Optional speculative escalation chain (e.g. `ollama/qwen3.5:4b,ollama/qwen3.5:9b`)
        #[arg(long, value_delimiter = ',')]
        cascade: Vec<String>,
        #[arg(short, long, value_delimiter = ',')]
        files: Vec<String>,
        #[arg(long)]
        spec: Option<PathBuf>,
        #[arg(long, default_value_t = true)]
        verify: bool,
        #[arg(long)]
        no_verify: bool,
        #[arg(long)]
        verify_cmd: Option<String>,
        #[arg(long)]
        apply: bool,
        #[arg(long, default_value_t = 2)]
        max_retries: u32,
        #[arg(long, default_value_t = 8192)]
        budget: u32,
        #[arg(long)]
        edit_format: Option<String>,
        #[arg(long)]
        think: bool,
        /// Enable autonomous multi-agent planning & 3-Tier AST worktree merging (emits AutonomousExecutionOutcome JSON)
        #[arg(long)]
        auto_subagents: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Json)]
        output: OutputFormat,
    },

    /// Spec-Driven Development (SDD) & Dual-Track Read-Only Locked Unit-Test workflows
    Spec {
        #[command(subcommand)]
        action: SpecAction,
    },

    /// Multi-agent zero-chatter Swarms (Contract DAGs & Multi-Model Tournament Races)
    Swarm {
        #[command(subcommand)]
        action: SwarmAction,
    },

    /// Long-horizon wave-checkpointed multi-file repository migration (`O(1)` bounded context + crash-resumable checkpoints)
    Migrate {
        /// Migration session ID (used for resumable `.chamfer/migrations/<id>.toml` checkpoints)
        #[arg(long, default_value = "repo-migration")]
        id: String,
        /// Directory containing legacy source files (relative to `--repo`)
        #[arg(long)]
        source_dir: String,
        /// Target migrated module files (comma-separated, relative to `--repo`)
        #[arg(long, value_delimiter = ',')]
        targets: Vec<String>,
        /// Source language (`c`, `python`, `js`, `ts`)
        #[arg(long, default_value = "c")]
        source_lang: String,
        /// Target language (`rust`, `python`)
        #[arg(long, default_value = "rust")]
        target_lang: String,
        /// Enforce `0 unsafe` blocks in generated Rust modules
        #[arg(long, default_value_t = true)]
        forbid_unsafe: bool,
        /// Read-only locked test files (comma-separated)
        #[arg(long, value_delimiter = ',')]
        locked_tests: Vec<String>,
        /// Intermediate compiler/typecheck gate run after each wave
        #[arg(long, default_value = "cargo test --no-run --quiet")]
        intermediate_verify_cmd: String,
        /// Final test suite gate run after the final wave
        #[arg(long, default_value = "cargo test --quiet")]
        final_verify_cmd: String,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long, default_value_t = 2)]
        max_retries: u32,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },

    /// Attach a standalone native OS terminal window to a live Chamfer Coordinator Unix Socket
    Watch {
        /// Path to `.chamfer/run/<session>.sock`
        #[arg(long)]
        socket: PathBuf,
        /// Optional single agent ID filter for dedicated pop-out window
        #[arg(long)]
        agent: Option<String>,
    },

    /// Inspect, diff, apply, or clean isolated `.chamfer/worktrees/` agent folders
    Worktree {
        #[command(subcommand)]
        action: WorktreeAction,
    },

    /// Offline Sleep & Dreaming self-improvement consolidation (`chamfer-dreamd`)
    Dream {
        #[command(subcommand)]
        action: DreamAction,
    },

    /// Audit exact Tokenomics receipts and inspect verbatim Zstd-compressed HTTP wire payloads
    Ledger {
        #[command(subcommand)]
        action: LedgerAction,
    },

    /// GitHub, GitLab, and Custom TOML CLI Forge integration
    Forge {
        #[command(subcommand)]
        action: ForgeAction,
    },

    /// List, inspect, and install Chamfer's bundled open-standard `SKILL.md` skills
    Skill {
        #[command(subcommand)]
        action: SkillAction,
    },

    /// Launch OpenAI-compatible evaluation proxy for `EleutherAI/lm-evaluation-harness` & `EvalPlus`
    Serve {
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
        /// Write per-sample Tokenomics sidecar JSONL alongside lm-eval accuracy results
        #[arg(long)]
        sidecar_out: Option<PathBuf>,
        #[arg(long)]
        no_syntax_gate: bool,
        #[arg(long)]
        think: bool,
    },

    /// Run built-in RepoMap AST Slicing and Longitudinal Dreaming benchmarks
    Bench {
        #[command(subcommand)]
        action: BenchAction,
    },

    /// Launch the unified native macOS Chamfer.app (Personal Assistant + Coding Workspace)
    App {
        /// Optional project folder to open directly in Coding Workspace mode (defaults to `--repo` if `--mode coder`)
        path: Option<PathBuf>,
        /// Startup experience (`picker`, `coder`, or `assistant`)
        #[arg(long)]
        mode: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum VllmAction {
    /// Start (or hot-switch) background `vllm-mlx` server (or `--speculative` GEMV->GEMM Hybrid Suffix+Draft server)
    Start {
        /// Hugging Face MLX model ID (e.g. `mlx-community/Qwen3.5-4B-MLX-4bit` or `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`)
        #[arg(default_value = DEFAULT_VLLM_MLX_MODEL)]
        model: String,
        /// Enable lossless GEMV->GEMM Hybrid Suffix + 0.5B Draft Speculative Decoding (`KVCache` models)
        #[arg(long)]
        speculative: bool,
        /// Optional explicit speculative draft MLX model ID (defaults to `mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit` on Qwen2.5-Coder)
        #[arg(long)]
        draft_model: Option<String>,
    },
    /// Stop the local `vllm-mlx` server and free Apple Silicon Unified Memory
    Stop,
    /// Show live `vllm-mlx` server status, PID, port, and active model
    Status,
    /// List locally cached Hugging Face MLX models and recommended 4-bit Apple Silicon coding models
    List,
    /// Strip ~630-850 MB of unused BF16 vision weights from a Qwen3.5 MLX checkpoint into a fast text-only cache
    Optimize {
        #[arg(default_value = DEFAULT_VLLM_MLX_MODEL)]
        model: String,
    },
    /// Convert any BF16/FP16 or 4-bit Hugging Face / MLX model into a sensitivity-protected mixed-precision checkpoint (`mixed_3_4`, `mixed_2_6`)
    QuantizeMixed {
        /// Source Hugging Face or local MLX model ID (e.g. `mlx-community/Qwen2.5-Coder-14B-Instruct-4bit`)
        model: String,
        /// Mixed quantization recipe (`mixed_3_4`, `mixed_2_6`, `mixed_3_6`)
        #[arg(long, default_value = "mixed_3_4")]
        recipe: String,
        /// Quantization group size
        #[arg(long, default_value_t = 64)]
        group_size: u32,
        /// Short alias under `~/.cache/chamfer/fused/<alias>` so it can be launched as `chamfer --model vllm/<alias>`
        #[arg(long)]
        alias: Option<String>,
        /// Optional explicit output directory (overrides `--alias`)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Benchmark lossless `GEMV -> GEMM` Speculative Decoding (`gemv_baseline`, `suffix_gemm`, `draft_gemm`, `hybrid_gemm`) on any MLX model
    BenchSpeculative {
        /// Target Hugging Face or local MLX model ID
        #[arg(default_value = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit")]
        model: String,
        /// Optional neural draft model ID (`none` for zero-VRAM suffix-only GEMM; auto-inferred by family if omitted)
        #[arg(long)]
        draft_model: Option<String>,
        /// Optional JSON output path for benchmark scorecard
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum SpecAction {
    /// Generate a starter `.spec.toml` contract file
    New {
        #[arg(long)]
        id: String,
        #[arg(long)]
        title: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Validate a `.spec.toml` or EARS `.spec.md` specification
    Validate { path: PathBuf },
    /// Run Dual-Track Spec-TDD (Red unit-test authoring -> Kernel-Locked Read-Only Green coding)
    Run {
        #[arg(long)]
        spec: PathBuf,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long)]
        generate_tests: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
}

#[derive(Debug, Subcommand)]
enum SwarmAction {
    /// Execute a Contract-Driven parallel DAG Swarm with 3-Tier Tree-sitter AST merging
    Dag {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long)]
        tui: bool,
        #[arg(long)]
        os_windows: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
    /// Run a Multi-Model Tournament Race across isolated sandboxed worktrees
    Race {
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "ollama/qwen3.5:4b,ollama/qwen3.5:9b"
        )]
        models: Vec<String>,
        #[arg(short, long)]
        prompt: String,
        #[arg(short, long, value_delimiter = ',')]
        files: Vec<String>,
        #[arg(long)]
        verify_cmd: Option<String>,
        #[arg(long)]
        tui: bool,
        #[arg(long)]
        os_windows: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
}

#[derive(Debug, Subcommand)]
enum WorktreeAction {
    /// List active Chamfer agent Git worktrees
    List,
    /// Show unified diff of an agent worktree folder
    Diff {
        #[arg(long)]
        session: String,
        #[arg(long)]
        agent: String,
    },
    /// Apply an agent worktree's changes onto the main working directory
    Apply {
        #[arg(long)]
        session: String,
        #[arg(long)]
        agent: String,
    },
    /// Prune ephemeral Chamfer worktree folders
    Clean,
}

#[derive(Debug, Subcommand)]
enum DreamAction {
    /// Execute an offline Dream consolidation cycle now (NREM Rules + Context Diet + REM Replay)
    Run {
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
        #[arg(long, default_value_t = DEFAULT_MAX_DREAM_RULE_TOKENS)]
        budget_tokens: u32,
        #[arg(long)]
        no_rem_replay: bool,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
    /// Spawn `chamfer-dreamd` as a detached background process
    Daemon {
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
        #[arg(long, default_value_t = 180)]
        interval_secs: u64,
    },
    /// List active path-scoped Dream micro-rules and token counts
    Rules,
    /// Show Dream Journal provenance log and estimated token savings
    Log {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Roll back a Dream Journal consolidation entry
    Revert { journal_id: String },
    /// Capture implicit human post-edit diff against an agent worktree for next Dream pass
    RecordFeedback {
        #[arg(long)]
        episode_id: String,
        #[arg(long)]
        session: String,
        #[arg(long)]
        agent: String,
        #[arg(long, value_delimiter = ',')]
        files: Vec<String>,
    },
    /// Show the longitudinal Repo Intelligence Growth Scorecard (`Pass@1` delta, rules, priors, LoRA weights)
    Scorecard {
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
    /// Export canonical same-prompt SFT + ORPO `SEARCH/REPLACE` preference pairs from verified ledger episodes
    ExportDataset {
        #[arg(long)]
        out: PathBuf,
    },
    /// Run Apple Silicon Chunked-`GatedDeltaNet` MLX QLoRA + ORPO post-training (~5.0 GB RAM) & fuse 4-bit weights
    TrainLora {
        #[arg(short, long, default_value = DEFAULT_VLLM_MLX_MODEL)]
        model: String,
        /// Optional external JSONL dataset (defaults to exporting verified repo episodes from SQLite ledger)
        #[arg(long)]
        dataset: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        rank: u32,
        #[arg(long, default_value_t = 16)]
        layers: u32,
        #[arg(long, default_value_t = 160)]
        iters: u32,
        /// Optional Hugging Face repo ID (`feleir/chamfer-qwen3.5-4b-lora`) to package as a Tier-A open-source adapter
        #[arg(long)]
        tier_a_repo: Option<String>,
        /// Optional serving alias (`~/.cache/chamfer/fused/<alias>`) so the fused model is immediately usable via `vllm/<alias>`
        #[arg(long)]
        alias: Option<String>,
    },
    /// Fuse a Chamfer LoRA adapter (or strip dead vision weights) into a 4-bit text-only MLX checkpoint
    FuseAdapter {
        #[arg(short, long, default_value = DEFAULT_VLLM_MLX_MODEL)]
        model: String,
        #[arg(long)]
        adapter: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
enum LedgerAction {
    /// Display aggregate Tokenomics, cache hits, cost, and Dream statistics
    Stats,
    /// List recent LLM turns with pre-flight breakdown and post-turn token receipts
    Turns {
        #[arg(long, default_value_t = 15)]
        limit: usize,
    },
    /// Decompress and print verbatim HTTP Request & Response wire payloads for a turn
    Inspect { turn_id: String },
}

#[derive(Debug, Subcommand)]
enum ForgeAction {
    /// Fetch an issue from GitHub/GitLab/Custom Forge and solve it in a worktree
    SolveIssue {
        #[arg(long)]
        id: String,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
    /// Pull inline PR/MR review comments & CI failures and generate verified repairs
    Repair {
        #[arg(long)]
        change: String,
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
        output: OutputFormat,
    },
    /// Push an agent branch and create a GitHub PR / GitLab MR with embedded Token Receipt
    Pr {
        #[arg(long)]
        branch: String,
        #[arg(long, default_value = "main")]
        base: String,
        #[arg(long)]
        title: String,
        #[arg(long, default_value = "Generated and verified by Chamfer.")]
        body: String,
        #[arg(long)]
        draft: bool,
    },
}

#[derive(Debug, Subcommand)]
enum SkillAction {
    /// List all bundled open-standard `SKILL.md` skills
    List,
    /// Print the full `SKILL.md` contents of a bundled skill
    Show { name: String },
    /// Install bundled `SKILL.md` packages into `.agents/skills/` (or `--dir`)
    Install {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        name: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum BenchAction {
    /// Benchmark Tree-sitter PageRank RepoMap + AST Span Slicing token savings on this repo
    Repomap {
        #[arg(long, value_delimiter = ';')]
        queries: Vec<String>,
    },
    /// Run longitudinal Wake -> Human Correction -> Dream Consolidation A/B benchmark
    Dream {
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
    },
    /// Run the established `Aider-AI/polyglot-benchmark` (Rust & Python tracks) with static code-quality scoring
    Polyglot {
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
        #[arg(long, value_delimiter = ',', default_value = "rust,python")]
        languages: Vec<String>,
        #[arg(long, default_value_t = 3)]
        limit_per_lang: usize,
        #[arg(long, value_delimiter = ',')]
        exercises: Vec<String>,
        #[arg(long, default_value_t = 1)]
        max_retries: u32,
        #[arg(long)]
        dataset_dir: Option<PathBuf>,
        #[arg(long)]
        markdown_out: Option<PathBuf>,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Run `CRUST-Bench` multi-file C-to-Safe-Rust repository migration benchmark (`0 unsafe` + kernel-locked tests)
    Crust {
        #[arg(short, long, default_value = "ollama/qwen3.5:9b")]
        model: String,
        #[arg(long, value_delimiter = ',')]
        projects: Vec<String>,
        #[arg(long, default_value_t = 4)]
        limit: usize,
        #[arg(long, default_value_t = 2)]
        max_retries: u32,
        #[arg(long)]
        dataset_dir: Option<PathBuf>,
        #[arg(long)]
        markdown_out: Option<PathBuf>,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    // Propagate global routing policy flags into process environment so all sub-pipelines & benchmarks inherit them!
    // SAFETY: set once on main thread at startup before spawning worker tasks.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("CHAMFER_ROUTING_POLICY", &cli.routing_policy);
        if let Some(ref hm) = cli.hybrid_model {
            std::env::set_var("CHAMFER_HYBRID_CLOUD_MODEL", hm);
        }
        if cli.no_smart_route {
            std::env::set_var("CHAMFER_NO_SMART_ROUTE", "1");
        }
    }
    let user_cfg = UserChamferConfig::load();
    let offline_active = is_offline_mode_configured(cli.offline);
    let emb_override = if cli.no_embedding_model {
        Some(false)
    } else {
        None
    };

    let Some(command) = cli.command else {
        let init_model = match cli.vllm {
            Some(ref m) => format!("vllm/{}", normalize_hf_model_id(m)),
            None => resolve_default_interactive_model(&cli.model, &user_cfg),
        };
        return cmd_interactive_workspace(
            &cli.repo,
            &init_model,
            !cli.no_auto_apply,
            offline_active,
            emb_override,
            cli.boost,
        )
        .await;
    };

    match command {
        Commands::Ui {
            model,
            vllm,
            no_auto_apply,
        } => {
            let init_model = match vllm {
                Some(ref m) => format!("vllm/{}", normalize_hf_model_id(m)),
                None => resolve_default_interactive_model(&model, &user_cfg),
            };
            cmd_interactive_workspace(
                &cli.repo,
                &init_model,
                !no_auto_apply,
                offline_active,
                emb_override,
                cli.boost,
            )
            .await?;
        }
        Commands::Models => cmd_models(&cli.repo).await?,
        Commands::Setup {
            auto: _,
            disable_embedding,
        } => cmd_setup(disable_embedding)?,
        Commands::Doctor { output } => {
            cmd_doctor(&cli.repo, emb_override, offline_active, output).await?
        }
        Commands::Review { staged, model } => {
            cmd_review(&cli.repo, staged, model, offline_active, emb_override).await?
        }
        Commands::Vllm { action } => cmd_vllm(&cli.repo, action, emb_override).await?,
        Commands::Watch { socket, agent } => {
            let (rx, tx) = connect_ipc_client(&socket).await?;
            let app = MultiWindowApp::new(agent, Some(socket));
            run_interactive_tui(app, rx, tx).await?;
        }
        Commands::Skill { action } => match action {
            SkillAction::List => {
                for s in skills::BUNDLED_SKILLS {
                    println!("{:<20} {}", s.name, s.description);
                }
            }
            SkillAction::Show { name } => {
                let s = skills::find_skill(&name)?;
                print!("{}", s.content);
            }
            SkillAction::Install { dir, name } => {
                let dest = dir.unwrap_or_else(|| cli.repo.join(".agents").join("skills"));
                let paths = skills::install_skills_to_dir(&dest, name.as_deref())?;
                for p in paths {
                    println!("Installed {}", p.display());
                }
            }
        },
        Commands::Serve {
            bind,
            model,
            sidecar_out,
            no_syntax_gate,
            think,
        } => {
            let pricing = PricingRegistry::load_with_repo_overrides(Some(&cli.repo))?;
            let router = ProviderRouter::new(pricing, None).with_offline(offline_active);
            let ledger = WorktreeManager::discover(&cli.repo, None)
                .ok()
                .and_then(|m| LedgerStore::open_in_repo(m.repo_root()).ok())
                .map(Arc::new);
            let state = EvalProxyState {
                default_model: model,
                router,
                routing_policy: RoutingPolicy::parse_str(&cli.routing_policy),
                hybrid_cloud_model: cli.hybrid_model.clone(),
                ledger,
                sidecar_path: sidecar_out,
                enable_syntax_gate: !no_syntax_gate,
                thinking_mode: if think {
                    ThinkingMode::On
                } else {
                    ThinkingMode::Off
                },
                scorecard: Arc::new(Mutex::new(Default::default())),
            };
            run_eval_proxy_server(&bind, state).await?;
        }
        Commands::App { path, mode } => {
            launch_unified_macos_app(path.as_deref(), mode.as_deref(), &cli.repo)?;
        }
        Commands::Bench { action } => match action {
            BenchAction::Repomap { queries } => {
                let rep = run_repomap_slicing_benchmark(&cli.repo, &queries)?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
            BenchAction::Dream { model } => {
                let pricing = PricingRegistry::default();
                let router = ProviderRouter::new(pricing, None);
                let llm = router.resolve(&model)?;
                let rep = run_longitudinal_dream_benchmark(llm, &model).await?;
                println!("{}", serde_json::to_string_pretty(&rep)?);
            }
            BenchAction::Polyglot {
                model,
                languages,
                limit_per_lang,
                exercises,
                max_retries,
                dataset_dir,
                markdown_out,
                json_out,
            } => {
                let vllm_specs: Vec<String> = model
                    .split(',')
                    .map(str::trim)
                    .filter(|s| is_vllm_model_spec(s))
                    .map(str::to_string)
                    .collect();
                let bench_vllm_mgr = if !vllm_specs.is_empty() {
                    let pricing = PricingRegistry::load_with_repo_overrides(Some(&cli.repo))?;
                    let vm = VllmMlxManager::default().with_embedding_override(emb_override);
                    if vllm_specs.len() >= 2 {
                        vm.ensure_cascade_serving_with_progress(
                            &vllm_specs,
                            false,
                            &pricing,
                            |msg| eprintln!("[vLLM-MLX] {msg}"),
                        )
                        .await?;
                    } else {
                        vm.ensure_serving_with_progress(&vllm_specs[0], false, &pricing, |msg| {
                            eprintln!("[vLLM-MLX] {msg}")
                        })
                        .await?;
                    }
                    Some(vm)
                } else {
                    None
                };
                let fermion_specs: Vec<String> = model
                    .split(',')
                    .map(str::trim)
                    .filter(|s| is_fermion_model_spec(s))
                    .map(str::to_string)
                    .collect();
                let bench_fermion_mgr = if !fermion_specs.is_empty() {
                    let pricing = PricingRegistry::load_with_repo_overrides(Some(&cli.repo))?;
                    let fm = FermionManager::default();
                    fm.ensure_serving_with_progress(&fermion_specs[0], false, &pricing, |msg| {
                        eprintln!("[Fermion] {msg}")
                    })
                    .await?;
                    Some(fm)
                } else {
                    None
                };
                let ds = dataset_dir
                    .unwrap_or_else(|| cli.repo.join("eval/datasets/polyglot-benchmark"));
                let scorecard_res = run_polyglot_benchmark(&PolyglotBenchConfig {
                    chamfer_repo_root: cli.repo.clone(),
                    dataset_dir: ds,
                    model_spec: model,
                    languages,
                    limit_per_language: limit_per_lang,
                    explicit_exercises: exercises,
                    max_retries,
                    routing_policy: RoutingPolicy::parse_str(&cli.routing_policy),
                    hybrid_model_spec: cli.hybrid_model.clone(),
                    enable_smart_gate1_skip: !cli.no_smart_route,
                })
                .await;
                if let Some(ref vm) = bench_vllm_mgr {
                    vm.stop_session_child_on_exit();
                }
                if let Some(ref fm) = bench_fermion_mgr {
                    fm.stop_session_child_on_exit();
                }
                let scorecard = scorecard_res?;
                let json_str = serde_json::to_string_pretty(&scorecard)?;
                let md_str = scorecard.to_markdown_report();
                if let Some(j_path) = json_out {
                    if let Some(p) = j_path.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&j_path, &json_str)?;
                }
                if let Some(m_path) = markdown_out {
                    if let Some(p) = m_path.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&m_path, &md_str)?;
                }
                println!("{md_str}\n{json_str}");
            }
            BenchAction::Crust {
                model,
                projects,
                limit,
                max_retries,
                dataset_dir,
                markdown_out,
                json_out,
            } => {
                let vllm_specs: Vec<String> = model
                    .split(',')
                    .map(str::trim)
                    .filter(|s| is_vllm_model_spec(s))
                    .map(str::to_string)
                    .collect();
                let bench_vllm_mgr = if !vllm_specs.is_empty() {
                    let pricing = PricingRegistry::load_with_repo_overrides(Some(&cli.repo))?;
                    let vm = VllmMlxManager::default().with_embedding_override(emb_override);
                    if vllm_specs.len() >= 2 {
                        vm.ensure_cascade_serving_with_progress(
                            &vllm_specs,
                            false,
                            &pricing,
                            |msg| eprintln!("[vLLM-MLX] {msg}"),
                        )
                        .await?;
                    } else {
                        vm.ensure_serving_with_progress(&vllm_specs[0], false, &pricing, |msg| {
                            eprintln!("[vLLM-MLX] {msg}")
                        })
                        .await?;
                    }
                    Some(vm)
                } else {
                    None
                };
                let fermion_specs: Vec<String> = model
                    .split(',')
                    .map(str::trim)
                    .filter(|s| is_fermion_model_spec(s))
                    .map(str::to_string)
                    .collect();
                let bench_fermion_mgr = if !fermion_specs.is_empty() {
                    let pricing = PricingRegistry::load_with_repo_overrides(Some(&cli.repo))?;
                    let fm = FermionManager::default();
                    fm.ensure_serving_with_progress(&fermion_specs[0], false, &pricing, |msg| {
                        eprintln!("[Fermion] {msg}")
                    })
                    .await?;
                    Some(fm)
                } else {
                    None
                };
                let ds = dataset_dir.unwrap_or_else(|| cli.repo.join("eval/datasets/CRUST-bench"));
                let scorecard_res = run_crust_benchmark(&CrustBenchConfig {
                    chamfer_repo_root: cli.repo.clone(),
                    dataset_dir: ds,
                    model_spec: model,
                    projects,
                    limit,
                    max_retries_per_step: max_retries,
                })
                .await;
                if let Some(ref vm) = bench_vllm_mgr {
                    vm.stop_session_child_on_exit();
                }
                if let Some(ref fm) = bench_fermion_mgr {
                    fm.stop_session_child_on_exit();
                }
                let scorecard = scorecard_res?;
                let json_str = serde_json::to_string_pretty(&scorecard)?;
                let md_str = scorecard.to_markdown_report();
                if let Some(j_path) = json_out {
                    if let Some(p) = j_path.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&j_path, &json_str)?;
                }
                if let Some(m_path) = markdown_out {
                    if let Some(p) = m_path.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&m_path, &md_str)?;
                }
                println!("{md_str}\n{json_str}");
            }
        },
        other => {
            run_repo_command(&cli.repo, other, offline_active, emb_override, cli.boost).await?
        }
    }

    Ok(())
}

async fn cmd_models(repo_dir: &Path) -> Result<()> {
    let pricing = PricingRegistry::load_with_repo_overrides(Some(repo_dir))?;
    let ollama = OllamaProvider::new(None, pricing.clone());
    println!("=== Local Ollama Models ({}) ===", ollama.base_url());
    match ollama.list_models().await {
        Ok(models) => {
            let running = ollama.running_models().await.unwrap_or_default();
            for m in models {
                let size_gb = m.size_bytes.unwrap_or(0) as f64 / 1_000_000_000.0;
                let vram_note = running
                    .iter()
                    .find(|r| r.name == m.id)
                    .map(|r| format!(" [ACTIVE VRAM: {:.2} GB]", r.size_vram as f64 / 1e9))
                    .unwrap_or_default();
                println!(
                    "  ollama/{:<22} {:>5.2} GB | runner={} | thinking={}{}",
                    m.id,
                    size_gb,
                    m.runner.as_deref().unwrap_or("gguf"),
                    m.supports_thinking,
                    vram_note
                );
            }
        }
        Err(e) => println!("  (Ollama daemon unreachable: {e})"),
    }

    let vllm_mgr = VllmMlxManager::default();
    let vst = vllm_mgr.status().await;
    println!(
        "\n=== Local Apple Silicon vLLM-MLX ({} | binary: {}) ===",
        vst.endpoint,
        vst.binary_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not installed (`uv tool install vllm-mlx`)".into())
    );
    if vst.running {
        println!(
            "  Status: RUNNING (PID: {:?}) -> active: {}",
            vst.managed_pid,
            vst.active_models.join(", ")
        );
    } else {
        println!(
            "  Status: stopped (start anytime with `chamfer --vllm <model>`, `chamfer vllm start <model>`, or `/vllm` in TUI)"
        );
    }
    for cand in discover_mlx_models(None) {
        let active_tag = if vst.active_models.iter().any(|a| a == &cand.hf_id) {
            " [RUNNING]"
        } else {
            ""
        };
        let cache_tag = match cand.cached_bytes {
            Some(b) => format!("{:>5.2} GB cached", b as f64 / 1e9),
            None => "  not cached yet".into(),
        };
        let note = cand
            .recommended_note
            .map(|n| format!(" | {n}"))
            .unwrap_or_default();
        println!("  vllm/{:<44} {cache_tag}{note}{active_tag}", cand.hf_id);
    }

    let router = ProviderRouter::new(pricing.clone(), None);
    if let Ok(gemini) = router.resolve("gemini/gemini-2.5-flash") {
        println!("\n=== Live Google Gemini Models (Authenticated) ===");
        match gemini.list_models().await {
            Ok(gmodels) => {
                for gm in gmodels {
                    println!(
                        "  gemini/{:<32} ctx={:<8} | thinking={}",
                        gm.id,
                        gm.context_length
                            .map(|c| c.to_string())
                            .unwrap_or_else(|| "-".into()),
                        gm.supports_thinking
                    );
                }
            }
            Err(e) => println!("  (Gemini API error: {e})"),
        }
    }

    println!("\n=== Configured Chamfer Model Profiles ===");
    let mut keys: Vec<&String> = pricing.models.keys().collect();
    keys.sort();
    for k in keys {
        let p = &pricing.models[k];
        println!(
            "  {:<30} format={:<15} ctx={:<6} ${:.2}/${:.2} per 1M tok",
            k,
            p.preferred_edit_format,
            p.default_num_ctx,
            p.input_cost_per_1m_usd,
            p.output_cost_per_1m_usd
        );
    }
    Ok(())
}

fn ensure_interactive_git_repo(repo_dir: &Path) -> Result<WorktreeManager> {
    std::fs::create_dir_all(repo_dir)?;
    if let Ok(wt) = WorktreeManager::discover(repo_dir, None)
        && wt.head_commit_sha().is_ok()
    {
        ensure_chamfer_git_exclude(wt.repo_root());
        return Ok(wt);
    }

    if !repo_dir.join(".git").exists() {
        let _ = std::process::Command::new("git")
            .args(["init", "--quiet", "-b", "main"])
            .current_dir(repo_dir)
            .status();
    }
    ensure_chamfer_git_exclude(repo_dir);

    // Ensure git user.name / user.email fallback exists locally if user has no global git config
    let has_name = std::process::Command::new("git")
        .args(["config", "user.name"])
        .current_dir(repo_dir)
        .output()
        .map(|o| o.status.success() && !o.stdout.is_empty())
        .unwrap_or(false);
    if !has_name {
        let _ = std::process::Command::new("git")
            .args(["config", "user.name", "Chamfer Developer"])
            .current_dir(repo_dir)
            .status();
        let _ = std::process::Command::new("git")
            .args(["config", "user.email", "dev@chamfer.local"])
            .current_dir(repo_dir)
            .status();
    }

    let _ = std::process::Command::new("git")
        .args(["add", "-A"])
        .current_dir(repo_dir)
        .status();
    let _ = std::process::Command::new("git")
        .args([
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "Initialize Chamfer workspace",
        ])
        .current_dir(repo_dir)
        .status();

    WorktreeManager::discover(repo_dir, None)
}

fn ensure_chamfer_git_exclude(repo_root: &Path) {
    let exclude_path = repo_root.join(".git").join("info").join("exclude");
    if let Some(parent) = exclude_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let existing = std::fs::read_to_string(&exclude_path).unwrap_or_default();
    if !existing.lines().any(|l| l.trim() == ".chamfer/") {
        let mut updated = existing;
        if !updated.is_empty() && !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str(".chamfer/\n");
        let _ = std::fs::write(&exclude_path, updated);
    }
}

fn parse_inline_file_pins(raw_prompt: &str) -> (String, Vec<String>) {
    let mut pins = Vec::new();
    let mut cleaned_words = Vec::new();
    for token in raw_prompt.split_whitespace() {
        if let Some(rest) = token.strip_prefix('@') {
            let candidate =
                rest.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | ')' | '(' | '"' | '\''));
            if !candidate.is_empty() && (candidate.contains('.') || candidate.contains('/')) {
                let rel = candidate.trim_start_matches("./").to_string();
                if !pins.contains(&rel) {
                    pins.push(rel.clone());
                }
                cleaned_words.push(rel);
                continue;
            }
        }
        cleaned_words.push(token.to_string());
    }
    (cleaned_words.join(" "), pins)
}

async fn cmd_interactive_workspace(
    repo_dir: &Path,
    initial_model: &str,
    initial_auto_apply: bool,
    offline_active: bool,
    emb_override: Option<bool>,
    initial_boost: bool,
) -> Result<()> {
    let worktrees = ensure_interactive_git_repo(repo_dir)?;
    let repo_root = worktrees.repo_root().to_path_buf();
    let ledger = Arc::new(LedgerStore::open_in_repo(&repo_root)?);
    let pricing = PricingRegistry::load_with_repo_overrides(Some(&repo_root))?;
    let router = ProviderRouter::new(pricing.clone(), None).with_offline(offline_active);
    let vllm_mgr = VllmMlxManager::default().with_embedding_override(emb_override);

    let session_id = format!("ws-{}", &Uuid::new_v4().to_string()[..6]);
    let sock = repo_root
        .join(".chamfer")
        .join("run")
        .join(format!("{session_id}.sock"));
    let bus = CoordinatorBus::new(&session_id, Some(sock.clone()));
    let sock = bus.start_unix_ipc_server()?;

    bus.publish(SessionEvent::SessionStarted {
        session_id: session_id.clone(),
        topology: "interactive".into(),
        repo_root: repo_root.display().to_string(),
    });
    bus.publish(SessionEvent::AgentSpawned {
        agent_id: "main".into(),
        role: "Main Agent".into(),
        model: initial_model.to_string(),
        worktree_path: repo_root.display().to_string(),
        branch: "main".into(),
        token_budget: 8192,
    });

    let deps = Arc::new(RuntimeDeps {
        worktrees: worktrees.clone(),
        ledger: ledger.clone(),
        sandbox: Arc::new(NativeOsSandbox::new()),
        pricing: pricing.clone(),
        bus: bus.clone(),
    });

    let (rx, tx) = connect_ipc_client(&sock).await?;
    let mut app = MultiWindowApp::new_interactive(
        repo_root.display().to_string(),
        initial_model.to_string(),
        initial_auto_apply,
        Some(sock.clone()),
    );
    app.airgapped_offline = offline_active;

    // Hydrate DB-backed Dream Intelligence Scorecard immediately on TUI boot!
    if let Ok(sc) = ledger.compute_dream_scorecard(Some(&repo_root)) {
        bus.publish(SessionEvent::DreamScorecardLoaded {
            scorecard: Box::new(sc),
        });
    }

    // Background interactive supervisor processing prompts, races, applies, and Dream consolidation
    let mut ctrl_rx = bus.subscribe_controls();
    let deps_sup = deps.clone();
    let router_sup = router.clone();
    let sid_sup = session_id.clone();
    let mut active_model = initial_model.to_string();
    let mut auto_apply = initial_auto_apply;
    let mut boost_enabled = initial_boost;
    let mut task_counter = 0u32;
    let subagent_counter = Arc::new(Mutex::new(0u32));
    let mut last_agent_id: Option<String> = Some("main".into());
    let running_agents: Arc<Mutex<HashMap<String, tokio::task::AbortHandle>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let window_conversations: Arc<Mutex<HashMap<String, Vec<ConversationTurnSummary>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    #[allow(clippy::type_complexity)]
    let undo_stack: Arc<Mutex<Vec<(String, Vec<(String, Option<Vec<u8>>)>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let vllm_sup = vllm_mgr.clone();

    // Asynchronously index workspace relative file paths (<15ms) so `@file` fuzzy autocomplete works instantly!
    {
        let bus_files = bus.clone();
        let scan_root = repo_root.clone();
        tokio::task::spawn_blocking(move || {
            let files = collect_workspace_relative_files(&scan_root, 8000);
            bus_files.publish(SessionEvent::WorkspaceFilesLoaded { files });
        });
    }

    // Asynchronously check local Ollama health on startup so first-time users get immediate guidance
    if initial_model.starts_with("ollama/") {
        let bus_probe = bus.clone();
        let pr_probe = pricing.clone();
        let init_m = initial_model.to_string();
        tokio::spawn(async move {
            let primary = init_m.split(',').next().unwrap_or(&init_m);
            let tag = primary
                .strip_prefix("ollama/")
                .unwrap_or(primary)
                .to_string();
            let ollama = OllamaProvider::new(None, pr_probe);
            match ollama.list_models().await {
                Err(_) => {
                    bus_probe.publish(SessionEvent::StatusMessage {
                        message: "Ollama is not running on :11434 — start `ollama serve`, or type `/model` (or `/vllm`) to use Apple Silicon vLLM-MLX or Cloud APIs".into(),
                    });
                }
                Ok(models) if !models.iter().any(|m| m.id == tag) => {
                    bus_probe.publish(SessionEvent::StatusMessage {
                        message: format!(
                            "Model 'ollama/{tag}' is not pulled yet — type `/model` to pick an installed model or run `ollama pull {tag}`"
                        ),
                    });
                }
                Ok(_) => {}
            }
        });
    }

    // If launched with `--vllm <model>`, `--model vllm/<model>`, or `--model fermion/neutrino-2`, boot asynchronously right away!
    let fermion_mgr = FermionManager::default();
    let fermion_sup = fermion_mgr.clone();
    if is_vllm_model_spec(initial_model) {
        let vm = vllm_mgr.clone();
        let pr = pricing.clone();
        let bus_boot = bus.clone();
        let init_m = initial_model.to_string();
        let boot_boost = initial_boost;
        tokio::spawn(async move {
            let hf_id = normalize_hf_model_id(&init_m);
            boot_interactive_vllm_model(&vm, &pr, &bus_boot, &hf_id, boot_boost).await;
        });
    } else if is_fermion_model_spec(initial_model) {
        let fm = fermion_mgr.clone();
        let pr = pricing.clone();
        let bus_boot = bus.clone();
        let init_m = initial_model.to_string();
        tokio::spawn(async move {
            let model_id = normalize_fermion_model_id(&init_m);
            bus_boot.publish(SessionEvent::StatusMessage {
                message: format!(
                    "Starting Fermion Metal server on :{} with '{model_id}'...",
                    fm.port()
                ),
            });
            match fm
                .ensure_serving_with_progress(&model_id, false, &pr, |prog| {
                    bus_boot.publish(SessionEvent::StatusMessage {
                        message: prog.to_string(),
                    });
                })
                .await
            {
                Ok(st) => {
                    bus_boot.publish(SessionEvent::StatusMessage {
                        message: format!(
                            "Fermion Metal ready on {} serving 'fermion/{model_id}'",
                            st.endpoint
                        ),
                    });
                }
                Err(e) => {
                    bus_boot.publish(SessionEvent::StatusMessage {
                        message: format!("Fermion startup failed for '{model_id}': {e}"),
                    });
                }
            }
        });
    }

    let supervisor = tokio::spawn(async move {
        while let Ok(cmd) = ctrl_rx.recv().await {
            match cmd {
                ControlCommand::RequestModelsList => {
                    let pricing_c = deps_sup.pricing.clone();
                    let router_c = router_sup.clone();
                    let bus_c = deps_sup.bus.clone();
                    let cur_model = active_model.clone();
                    let vm_c = vllm_sup.clone();
                    tokio::spawn(async move {
                        let items =
                            discover_interactive_model_catalog(&router_c, &pricing_c, &vm_c).await;
                        bus_c.publish(SessionEvent::ModelsCatalogLoaded {
                            items,
                            active_model: cur_model,
                        });
                    });
                }
                ControlCommand::CreateTaskWindow { label } => {
                    task_counter += 1;
                    let agent_id = label.unwrap_or_else(|| format!("task-{task_counter}"));
                    last_agent_id = Some(agent_id.clone());
                    match deps_sup
                        .worktrees
                        .open_or_create_worktree(&sid_sup, &agent_id, None, true)
                    {
                        Ok(wt) => {
                            deps_sup.bus.publish(SessionEvent::AgentSpawned {
                                agent_id: agent_id.clone(),
                                role: "Manual Task".into(),
                                model: active_model.clone(),
                                worktree_path: wt.path.display().to_string(),
                                branch: wt.branch,
                                token_budget: 8192,
                            });
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "Opened & targeted '{agent_id}' — type below to work in '{agent_id}', or click 'main' anytime"
                                ),
                            });
                        }
                        Err(e) => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!("Failed creating worktree for '{agent_id}': {e}"),
                            });
                        }
                    }
                }
                ControlCommand::RefreshDreamScorecard => {
                    if let Ok(sc) = deps_sup
                        .ledger
                        .compute_dream_scorecard(Some(deps_sup.worktrees.repo_root()))
                    {
                        deps_sup.bus.publish(SessionEvent::DreamScorecardLoaded {
                            scorecard: Box::new(sc),
                        });
                    }
                }
                ControlCommand::DeactivateDreamRule { rule_id } => {
                    let ok = deps_sup
                        .ledger
                        .deactivate_dream_rule(&rule_id)
                        .unwrap_or(false);
                    if let Ok(sc) = deps_sup
                        .ledger
                        .compute_dream_scorecard(Some(deps_sup.worktrees.repo_root()))
                    {
                        deps_sup.bus.publish(SessionEvent::DreamScorecardLoaded {
                            scorecard: Box::new(sc),
                        });
                    }
                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                        message: if ok {
                            format!("Deactivated Dream rule '{rule_id}'")
                        } else {
                            format!("Rule '{rule_id}' not found")
                        },
                    });
                }
                ControlCommand::PromoteDreamRuleToRepo { rule_id } => {
                    let ok = deps_sup
                        .ledger
                        .promote_rule_to_repo_toml(deps_sup.worktrees.repo_root(), &rule_id)
                        .unwrap_or(false);
                    if let Ok(sc) = deps_sup
                        .ledger
                        .compute_dream_scorecard(Some(deps_sup.worktrees.repo_root()))
                    {
                        deps_sup.bus.publish(SessionEvent::DreamScorecardLoaded {
                            scorecard: Box::new(sc),
                        });
                    }
                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                        message: if ok {
                            format!(
                                "Promoted rule '{rule_id}' into git-tracked `.chamfer/rules.toml`"
                            )
                        } else {
                            format!("Could not promote rule '{rule_id}'")
                        },
                    });
                }
                ControlCommand::ApplyAgentWorktree {
                    agent_id,
                    selected_hunk_indices,
                } => {
                    let candidate_path = deps_sup
                        .worktrees
                        .worktrees_base()
                        .join(&sid_sup)
                        .join(&agent_id);
                    let effective_id = if candidate_path.exists() {
                        agent_id
                    } else if let Some(ref last) = last_agent_id {
                        last.clone()
                    } else {
                        agent_id
                    };
                    let mut wt_path = deps_sup
                        .worktrees
                        .worktrees_base()
                        .join(&sid_sup)
                        .join(&effective_id);
                    if effective_id == "main" {
                        let combined_wt = deps_sup
                            .worktrees
                            .worktrees_base()
                            .join(&sid_sup)
                            .join("combined");
                        if combined_wt.exists() && !wt_path.exists() {
                            wt_path = combined_wt;
                        }
                    }
                    if !wt_path.exists() {
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!("No pending worktree edits on '{effective_id}' yet"),
                        });
                        continue;
                    }
                    let base = deps_sup
                        .worktrees
                        .head_commit_sha()
                        .unwrap_or_else(|_| "HEAD".into());
                    let handle = WorktreeHandle {
                        session_id: sid_sup.clone(),
                        agent_id: effective_id.clone(),
                        branch: format!("chamfer/{sid_sup}/{effective_id}"),
                        path: wt_path,
                        base_commit: base,
                    };
                    let apply_outcome = match selected_hunk_indices {
                        Some(ref indices) => deps_sup
                            .worktrees
                            .apply_selected_hunks_with_backup(&handle, indices),
                        None => deps_sup
                            .worktrees
                            .apply_worktree_with_backup(&handle)
                            .map(|(f, b)| (f, b, None)),
                    };
                    match apply_outcome {
                        Ok((files, _, _)) if files.is_empty() => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "No modified files to apply from '{effective_id}' (already applied or empty diff)"
                                ),
                            });
                        }
                        Ok((files, backups, rejected_diff_opt)) => {
                            {
                                let mut u_guard = undo_stack.lock().unwrap();
                                if u_guard.len() >= 25 {
                                    u_guard.remove(0);
                                }
                                u_guard.push((effective_id.clone(), backups));
                            }
                            record_latest_episode_apply_and_negative_hunks(
                                &deps_sup.ledger,
                                deps_sup.worktrees.repo_root(),
                                &files,
                                rejected_diff_opt.as_deref(),
                            );
                            deps_sup.bus.publish(SessionEvent::PatchApplyStateChanged {
                                agent_id: effective_id.clone(),
                                applied: true,
                                files,
                            });
                        }
                        Err(e) => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!("Apply failed for '{effective_id}': {e}"),
                            });
                        }
                    }
                }
                ControlCommand::UndoLastApply { agent_id } => {
                    let popped = {
                        let mut u_guard = undo_stack.lock().unwrap();
                        if let Some(ref target) = agent_id
                            && let Some(pos) = u_guard.iter().rposition(|(aid, _)| aid == target)
                        {
                            Some(u_guard.remove(pos))
                        } else {
                            u_guard.pop()
                        }
                    };
                    match popped {
                        None => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: "Nothing in undo stack to revert yet".into(),
                            });
                        }
                        Some((aid, backups)) => {
                            match deps_sup.worktrees.restore_file_backups(&backups) {
                                Ok(files) => {
                                    deps_sup.bus.publish(SessionEvent::PatchApplyStateChanged {
                                        agent_id: aid,
                                        applied: false,
                                        files,
                                    });
                                }
                                Err(e) => {
                                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                                        message: format!("Undo failed: {e}"),
                                    });
                                }
                            }
                        }
                    }
                }
                ControlCommand::CancelAgent { agent_id } => {
                    let handle_opt = running_agents.lock().unwrap().remove(&agent_id);
                    if let Some(abort_handle) = handle_opt {
                        abort_handle.abort();
                        deps_sup.bus.publish(SessionEvent::AgentStageChanged {
                            agent_id: agent_id.clone(),
                            stage: chamfer_core::AgentStage::Idle,
                        });
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!("Cancelled active turn on '{agent_id}'"),
                        });
                    } else {
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!("No in-flight turn running on '{agent_id}'"),
                        });
                    }
                }
                ControlCommand::SubmitTask {
                    prompt,
                    target_agent_id,
                } => {
                    let trimmed = prompt.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Some(vllm_rest) = trimmed.strip_prefix("/vllm") {
                        let arg = vllm_rest.trim();
                        if arg.is_empty() || arg == "list" {
                            let pricing_c = deps_sup.pricing.clone();
                            let router_c = router_sup.clone();
                            let bus_c = deps_sup.bus.clone();
                            let cur_model = active_model.clone();
                            let vm_c = vllm_sup.clone();
                            tokio::spawn(async move {
                                let items = discover_interactive_model_catalog(
                                    &router_c, &pricing_c, &vm_c,
                                )
                                .await;
                                bus_c.publish(SessionEvent::ModelsCatalogLoaded {
                                    items,
                                    active_model: cur_model,
                                });
                            });
                            continue;
                        }
                        if matches!(arg, "stop" | "off") {
                            let vm_c = vllm_sup.clone();
                            let bus_c = deps_sup.bus.clone();
                            if is_vllm_model_spec(&active_model) {
                                active_model = "ollama/qwen3.5:4b".into();
                                deps_sup.bus.publish(SessionEvent::WorkspaceConfigUpdated {
                                    model: active_model.clone(),
                                    auto_apply,
                                });
                            }
                            let fallback_m = active_model.clone();
                            tokio::spawn(async move {
                                let _ = vm_c.stop_server().await;
                                bus_c.publish(SessionEvent::StatusMessage {
                                    message: format!(
                                        "Stopped vLLM-MLX server on :{} & freed Metal RAM (active model: {fallback_m})",
                                        vm_c.port()
                                    ),
                                });
                            });
                            continue;
                        }
                        if arg == "status" {
                            let vm_c = vllm_sup.clone();
                            let bus_c = deps_sup.bus.clone();
                            tokio::spawn(async move {
                                let st = vm_c.status().await;
                                let msg = if st.running {
                                    format!(
                                        "vLLM-MLX RUNNING on {} (PID: {:?}) — serving [{}]",
                                        st.endpoint,
                                        st.managed_pid,
                                        st.active_models.join(", ")
                                    )
                                } else {
                                    format!(
                                        "vLLM-MLX stopped on :{} — type `/vllm start` (or `/vllm mlx-community/Qwen3.5-9B-MLX-4bit`) or `/model` to turn on",
                                        st.port
                                    )
                                };
                                bus_c.publish(SessionEvent::StatusMessage { message: msg });
                            });
                            continue;
                        }
                        let raw_target = if matches!(arg, "start" | "on") {
                            DEFAULT_VLLM_MLX_MODEL
                        } else {
                            arg.strip_prefix("start ").unwrap_or(arg).trim()
                        };
                        let hf_id = normalize_hf_model_id(raw_target);
                        if hf_id.is_empty() {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message:
                                    "Usage: /vllm [start|<hf-model>] | /vllm stop | /vllm status"
                                        .into(),
                            });
                            continue;
                        }
                        active_model = format!("vllm/{hf_id}");
                        persist_interactive_model_selection(&active_model);
                        deps_sup.bus.publish(SessionEvent::WorkspaceConfigUpdated {
                            model: active_model.clone(),
                            auto_apply,
                        });
                        let vm_c = vllm_sup.clone();
                        let pr_c = deps_sup.pricing.clone();
                        let bus_c = deps_sup.bus.clone();
                        let cur_boost = boost_enabled;
                        tokio::spawn(async move {
                            boot_interactive_vllm_model(&vm_c, &pr_c, &bus_c, &hf_id, cur_boost)
                                .await;
                        });
                        continue;
                    }

                    if let Some(new_m) = trimmed.strip_prefix("/model") {
                        let candidate = new_m.trim();
                        if candidate.is_empty() || candidate == "s" {
                            let pricing_c = deps_sup.pricing.clone();
                            let router_c = router_sup.clone();
                            let bus_c = deps_sup.bus.clone();
                            let cur_model = active_model.clone();
                            let vm_c = vllm_sup.clone();
                            tokio::spawn(async move {
                                let items = discover_interactive_model_catalog(
                                    &router_c, &pricing_c, &vm_c,
                                )
                                .await;
                                bus_c.publish(SessionEvent::ModelsCatalogLoaded {
                                    items,
                                    active_model: cur_model,
                                });
                            });
                            continue;
                        }
                        match resolve_model_or_cascade(&router_sup, candidate, &[]) {
                            Ok(_) => {
                                let prev_was_vllm = is_vllm_model_spec(&active_model);
                                let prev_was_fermion = is_fermion_model_spec(&active_model);
                                let next_is_vllm = is_vllm_model_spec(candidate);
                                let next_is_fermion = is_fermion_model_spec(candidate);
                                active_model = if next_is_vllm && !candidate.contains(',') {
                                    format!("vllm/{}", normalize_hf_model_id(candidate))
                                } else if next_is_fermion && !candidate.contains(',') {
                                    format!("fermion/{}", normalize_fermion_model_id(candidate))
                                } else {
                                    candidate.to_string()
                                };
                                deps_sup.bus.publish(SessionEvent::WorkspaceConfigUpdated {
                                    model: active_model.clone(),
                                    auto_apply,
                                });
                                if next_is_vllm {
                                    let primary_vllm = active_model
                                        .split(',')
                                        .find(|s| is_vllm_model_spec(s))
                                        .unwrap_or(&active_model)
                                        .to_string();
                                    let hf_id = normalize_hf_model_id(&primary_vllm);
                                    persist_interactive_model_selection(&active_model);
                                    if prev_was_fermion {
                                        fermion_sup.stop_session_child_on_exit();
                                    }
                                    let vm_c = vllm_sup.clone();
                                    let pr_c = deps_sup.pricing.clone();
                                    let bus_c = deps_sup.bus.clone();
                                    let cur_boost = boost_enabled;
                                    tokio::spawn(async move {
                                        boot_interactive_vllm_model(
                                            &vm_c, &pr_c, &bus_c, &hf_id, cur_boost,
                                        )
                                        .await;
                                    });
                                } else if next_is_fermion {
                                    let model_id = normalize_fermion_model_id(&active_model);
                                    persist_interactive_model_selection(&active_model);
                                    if prev_was_vllm {
                                        vllm_sup.stop_session_child_on_exit();
                                    }
                                    let fm_c = fermion_sup.clone();
                                    let pr_c = deps_sup.pricing.clone();
                                    let bus_c = deps_sup.bus.clone();
                                    tokio::spawn(async move {
                                        bus_c.publish(SessionEvent::StatusMessage {
                                            message: format!(
                                                "Starting Fermion Metal server on :{} with '{model_id}'...",
                                                fm_c.port()
                                            ),
                                        });
                                        match fm_c
                                            .ensure_serving_with_progress(
                                                &model_id,
                                                false,
                                                &pr_c,
                                                |prog| {
                                                    bus_c.publish(SessionEvent::StatusMessage {
                                                        message: prog.to_string(),
                                                    });
                                                },
                                            )
                                            .await
                                        {
                                            Ok(st) => {
                                                bus_c.publish(SessionEvent::StatusMessage {
                                                    message: format!(
                                                        "Fermion Metal ready on {} serving 'fermion/{model_id}'",
                                                        st.endpoint
                                                    ),
                                                });
                                            }
                                            Err(e) => {
                                                bus_c.publish(SessionEvent::StatusMessage {
                                                    message: format!(
                                                        "Fermion startup failed for '{model_id}': {e}"
                                                    ),
                                                });
                                            }
                                        }
                                    });
                                } else {
                                    persist_interactive_model_selection(&active_model);
                                    if prev_was_vllm {
                                        vllm_sup.stop_session_child_on_exit();
                                    }
                                    if prev_was_fermion {
                                        fermion_sup.stop_session_child_on_exit();
                                    }
                                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                                        message: format!(
                                            "Active model/cascade switched to '{active_model}' (saved as default)"
                                        ),
                                    });
                                }
                            }
                            Err(e) => {
                                deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("Invalid model '{candidate}': {e}"),
                                });
                            }
                        }
                        continue;
                    }

                    if let Some(arg) = trimmed.strip_prefix("/autoapply") {
                        let arg = arg.trim();
                        auto_apply = match arg {
                            "on" | "true" | "1" => true,
                            "off" | "false" | "0" => false,
                            _ => !auto_apply,
                        };
                        deps_sup.bus.publish(SessionEvent::WorkspaceConfigUpdated {
                            model: active_model.clone(),
                            auto_apply,
                        });
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Auto-Apply is now {}",
                                if auto_apply { "ON" } else { "OFF" }
                            ),
                        });
                        continue;
                    }

                    if let Some(arg) = trimmed.strip_prefix("/apply") {
                        let target_agent = if !arg.trim().is_empty() {
                            Some(arg.trim().to_string())
                        } else if let Some(ref sel) = target_agent_id {
                            Some(sel.clone())
                        } else {
                            last_agent_id.clone()
                        };
                        if let Some(aid) = target_agent {
                            deps_sup
                                .bus
                                .apply_control(ControlCommand::ApplyAgentWorktree {
                                    agent_id: aid,
                                    selected_hunk_indices: None,
                                });
                        } else {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: "No agent window available to apply yet".into(),
                            });
                        }
                        continue;
                    }

                    if trimmed == "/dream" || trimmed.starts_with("/dream ") {
                        let dream_model = active_model
                            .split(',')
                            .next()
                            .unwrap_or("ollama/qwen3.5:4b")
                            .trim()
                            .to_string();
                        let deps_d = deps_sup.clone();
                        let router_d = router_sup.clone();
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Starting background Dream consolidation on {dream_model}..."
                            ),
                        });
                        tokio::spawn(async move {
                            match router_d.resolve(&dream_model) {
                                Ok(llm) => match run_dream_cycle(
                                    &deps_d.worktrees,
                                    deps_d.ledger.clone(),
                                    deps_d.sandbox.clone(),
                                    &deps_d.pricing,
                                    llm,
                                    &DreamConfig {
                                        dreamer_model: dream_model,
                                        max_rule_tokens_per_scope: DEFAULT_MAX_DREAM_RULE_TOKENS,
                                        enable_rem_sandbox_replay: false,
                                        max_rem_replays_per_cycle: 0,
                                        enable_pass4_lora_consolidation: false,
                                    },
                                )
                                .await
                                {
                                    Ok(rep) => {
                                        let msg = format!(
                                            "Dream consolidated {} episode(s): {} active rule(s) upserted, {} RepoMap prior(s) tuned",
                                            rep.episodes_processed,
                                            rep.rules_upserted,
                                            rep.repomap_priors_updated
                                        );
                                        deps_d.bus.publish(SessionEvent::DreamEntryCreated {
                                            journal_id: "dream-live".into(),
                                            pass_name: "NREM+Diet".into(),
                                            summary: msg.clone(),
                                            token_delta_est: rep.estimated_future_token_delta,
                                        });
                                        deps_d
                                            .bus
                                            .publish(SessionEvent::StatusMessage { message: msg });
                                        if let Ok(sc) = deps_d.ledger.compute_dream_scorecard(Some(
                                            deps_d.worktrees.repo_root(),
                                        )) {
                                            deps_d.bus.publish(
                                                SessionEvent::DreamScorecardLoaded {
                                                    scorecard: Box::new(sc),
                                                },
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        deps_d.bus.publish(SessionEvent::StatusMessage {
                                            message: format!("Dream consolidation error: {e}"),
                                        });
                                    }
                                },
                                Err(e) => {
                                    deps_d.bus.publish(SessionEvent::StatusMessage {
                                        message: format!("Dream model error: {e}"),
                                    });
                                }
                            }
                        });
                        continue;
                    }

                    if trimmed == "/boost" || trimmed.starts_with("/boost ") {
                        let arg = trimmed.strip_prefix("/boost").unwrap_or("").trim();
                        boost_enabled = match arg {
                            "on" | "true" | "1" => true,
                            "off" | "false" | "0" => false,
                            _ => !boost_enabled,
                        };
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Best-of-N Continuous-Batched Sampling (`/boost`) is now {}",
                                if boost_enabled {
                                    "ON (N=3 candidates)"
                                } else {
                                    "AUTO"
                                }
                            ),
                        });
                        continue;
                    }

                    if trimmed == "/doctor" {
                        let hw = probe_hardware();
                        let emb_on = should_enable_vllm_embedding(emb_override, &hw);
                        let sc_eps = deps_sup
                            .ledger
                            .aggregate_stats()
                            .map(|s| s.total_episodes)
                            .unwrap_or(0);
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Doctor: {} ({:.1} GB RAM, {}) │ vllm-mlx={} (embedder={}) │ ollama={} │ episodes={sc_eps}",
                                hw.cpu_brand,
                                hw.total_ram_gb,
                                hw.tier.label(),
                                hw.has_vllm_mlx,
                                if emb_on { "ON" } else { "OFF" },
                                hw.has_ollama
                            ),
                        });
                        continue;
                    }

                    if matches!(trimmed, "/clear" | "/reset") {
                        let target_win = target_agent_id
                            .clone()
                            .or_else(|| last_agent_id.clone())
                            .unwrap_or_else(|| "main".into());
                        window_conversations.lock().unwrap().remove(&target_win);
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Cleared conversation memory for window '{target_win}' (worktree files preserved)"
                            ),
                        });
                        continue;
                    }

                    if trimmed == "/review" || trimmed == "/review --staged" {
                        let staged = trimmed.contains("--staged");
                        let root_r = deps_sup.worktrees.repo_root().to_path_buf();
                        let summary = run_deterministic_diff_guard(&root_r, staged);
                        deps_sup
                            .bus
                            .publish(SessionEvent::StatusMessage { message: summary });
                        continue;
                    }

                    // Implicit Zero-Ceremony Human Post-Edit Capture before starting the next turn!
                    let _ = deps_sup
                        .worktrees
                        .capture_implicit_human_corrections(&deps_sup.ledger);

                    if let Some(race_rest) = trimmed.strip_prefix("/race") {
                        let race_prompt = race_rest.trim();
                        if race_prompt.is_empty() {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: "Usage: /race <coding task>".into(),
                            });
                            continue;
                        }
                        let (clean_prompt, pins) = parse_inline_file_pins(race_prompt);
                        let contenders: Vec<String> = if active_model.contains(',') {
                            active_model
                                .split(',')
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty())
                                .collect()
                        } else {
                            vec!["ollama/qwen3.5:4b".into(), "ollama/qwen3.5:9b".into()]
                        };
                        let deps_r = deps_sup.clone();
                        let router_r = router_sup.clone();
                        let sid_r = sid_sup.clone();
                        let apply_r = auto_apply;
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Launching Multi-Model Race ({}) ...",
                                contenders.join(" vs ")
                            ),
                        });
                        tokio::spawn(async move {
                            match run_race_swarm(
                                &deps_r,
                                &router_r,
                                &sid_r,
                                &contenders,
                                &clean_prompt,
                                None,
                                pins,
                                1,
                                apply_r,
                            )
                            .await
                            {
                                Ok(out) => {
                                    let msg = match out.contenders.get(out.winner_index) {
                                        Some(w) if w.passed => format!(
                                            "Race finished — winner: {} ({})",
                                            w.agent_id, w.model
                                        ),
                                        _ => "Race finished — no contender passed all checks (press [a] on best window to apply)".into(),
                                    };
                                    deps_r
                                        .bus
                                        .publish(SessionEvent::StatusMessage { message: msg });
                                }
                                Err(e) => {
                                    deps_r.bus.publish(SessionEvent::StatusMessage {
                                        message: format!("Race error: {e}"),
                                    });
                                }
                            }
                        });
                        continue;
                    }

                    // First-class `/plan <goal>` mode: previews modular file & subagent wave architecture,
                    // waiting for user confirmation ("yes" or refinements) before fanning out subagents!
                    if let Some(plan_rest) = trimmed.strip_prefix("/plan") {
                        let plan_goal = plan_rest.trim().to_string();
                        if plan_goal.is_empty() {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: "Usage: /plan <multi-file coding or greenfield app goal>"
                                    .into(),
                            });
                            continue;
                        }
                        let (clean_goal, pins) = parse_inline_file_pins(&plan_goal);
                        let (primary_p, llm_p, casc_p) =
                            match resolve_model_or_cascade(&router_sup, &active_model, &[]) {
                                Ok(r) => r,
                                Err(e) => {
                                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                                        message: format!("Model error: {e}"),
                                    });
                                    continue;
                                }
                            };
                        let deps_p = deps_sup.clone();
                        let sid_p = sid_sup.clone();
                        let model_p = active_model.clone();
                        let conv_p = window_conversations.clone();
                        let vm_p = vllm_sup.clone();
                        let fm_p = fermion_sup.clone();
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Architect designing modular file & wave plan ({model_p})..."
                            ),
                        });
                        tokio::spawn(async move {
                            if is_vllm_model_spec(&primary_p)
                                && let Err(e) = ensure_vllm_serving_with_active_lora(
                                    &vm_p,
                                    &deps_p.ledger,
                                    &primary_p,
                                    &casc_p,
                                    false,
                                    &deps_p.pricing,
                                    |prog| {
                                        deps_p.bus.publish(SessionEvent::StatusMessage {
                                            message: prog.to_string(),
                                        });
                                    },
                                )
                                .await
                            {
                                deps_p.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("vLLM-MLX server error: {e}"),
                                });
                                return;
                            } else if is_fermion_model_spec(&primary_p)
                                && let Err(e) = fm_p
                                    .ensure_serving_with_progress(
                                        &primary_p,
                                        false,
                                        &deps_p.pricing,
                                        |prog| {
                                            deps_p.bus.publish(SessionEvent::StatusMessage {
                                                message: prog.to_string(),
                                            });
                                        },
                                    )
                                    .await
                            {
                                deps_p.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("Fermion server error: {e}"),
                                });
                                return;
                            }
                            let repo_root_p = deps_p.worktrees.repo_root().to_path_buf();
                            deps_p.bus.publish(SessionEvent::AgentSpawned {
                                agent_id: "main".into(),
                                role: "Lead Architect".into(),
                                model: primary_p.clone(),
                                worktree_path: repo_root_p.to_string_lossy().into_owned(),
                                branch: "plan-preview".into(),
                                token_budget: 8192,
                            });
                            deps_p.bus.publish(SessionEvent::AgentStageChanged {
                                agent_id: "main".into(),
                                stage: chamfer_core::AgentStage::Localizing,
                            });
                            match plan_autonomous_subagents(
                                &deps_p,
                                &repo_root_p,
                                &sid_p,
                                &primary_p,
                                llm_p,
                                &clean_goal,
                                &pins,
                                true,
                            )
                            .await
                            {
                                Ok(Some(plan)) => {
                                    let preview =
                                        format_interactive_plan_preview(&clean_goal, &plan);
                                    deps_p.bus.publish(SessionEvent::StreamContent {
                                        agent_id: "main".into(),
                                        delta: preview.clone(),
                                    });
                                    deps_p.bus.publish(SessionEvent::AgentStageChanged {
                                        agent_id: "main".into(),
                                        stage: chamfer_core::AgentStage::Succeeded,
                                    });
                                    deps_p.bus.publish(SessionEvent::AgentFinished {
                                        agent_id: "main".into(),
                                        succeeded: true,
                                        cumulative_usage: plan.planner_usage,
                                        message: "plan-ready".into(),
                                    });
                                    let summary = ConversationTurnSummary {
                                        user_prompt: clean_goal,
                                        assistant_reply: preview,
                                        awaiting_code_action: true,
                                        files_changed: Vec::new(),
                                    };
                                    let mut cg = conv_p.lock().unwrap();
                                    let entry = cg.entry("main".into()).or_default();
                                    entry.push(summary);
                                    if entry.len() > 6 {
                                        entry.remove(0);
                                    }
                                    deps_p.bus.publish(SessionEvent::StatusMessage {
                                        message: "Plan ready — reply 'yes' to build across subagent windows, or describe adjustments".into(),
                                    });
                                }
                                _ => {
                                    deps_p.bus.publish(SessionEvent::StatusMessage {
                                        message: "Planner selected direct single-agent execution — submit your prompt directly to build".into(),
                                    });
                                }
                            }
                        });
                        continue;
                    }

                    // Support explicit `/swarm <goal>` (force subagents), `/new <task>` (manual independent window),
                    // `/direct <task>` (force direct execution on `main`), or standard prompts!
                    let (force_swarm, force_new_window, force_direct, raw_body) = if let Some(
                        rest,
                    ) =
                        trimmed.strip_prefix("/swarm")
                    {
                        let g = rest.trim();
                        if g.is_empty() {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: "Usage: /swarm <goal>  (or separate explicit parallel subtasks with ';')".into(),
                                });
                            continue;
                        }
                        (true, false, false, g)
                    } else if let Some(rest) = trimmed.strip_prefix("/new ") {
                        if rest.trim().is_empty() {
                            continue;
                        }
                        (false, true, false, rest.trim())
                    } else if let Some(rest) = trimmed.strip_prefix("/direct ") {
                        if rest.trim().is_empty() {
                            continue;
                        }
                        (false, false, true, rest.trim())
                    } else {
                        (false, false, false, trimmed)
                    };

                    let (clean_prompt, pins) = parse_inline_file_pins(raw_body);
                    let selected_target = target_agent_id.unwrap_or_else(|| "main".into());
                    let (exec_agent_id, role_label, reuse_existing_worktree) = if force_new_window {
                        task_counter += 1;
                        let id = format!("task-{task_counter}");
                        (id, "Manual Task", false)
                    } else if force_swarm || selected_target == "main" {
                        ("main".to_string(), "Main Agent", true)
                    } else {
                        (selected_target, "Interactive Coder", true)
                    };
                    last_agent_id = Some(exec_agent_id.clone());

                    let prior_history = if force_new_window {
                        Vec::new()
                    } else {
                        window_conversations
                            .lock()
                            .unwrap()
                            .get(&exec_agent_id)
                            .cloned()
                            .unwrap_or_default()
                    };
                    let cold_probe = AgentRunRequest {
                        task_prompt: clean_prompt.clone(),
                        explicit_files: pins.clone(),
                        interactive_chat_enabled: true,
                        ..Default::default()
                    };
                    let had_cold_edit_intent = !is_folder_inquiry_prompt(&cold_probe);
                    let probe_req = AgentRunRequest {
                        task_prompt: clean_prompt.clone(),
                        explicit_files: pins.clone(),
                        interactive_chat_enabled: true,
                        conversation_history: prior_history.clone(),
                        ..Default::default()
                    };
                    let is_inquiry = !force_swarm && is_folder_inquiry_prompt(&probe_req);
                    let confirming_subagent_plan = prior_history.last().is_some_and(|t| {
                        t.awaiting_code_action
                            && t.assistant_reply
                                .contains("Incremental / Parallel Subagent Waves:")
                    });
                    let effective_force_swarm =
                        force_swarm || (confirming_subagent_plan && !is_inquiry);

                    if running_agents.lock().unwrap().contains_key(&exec_agent_id) {
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Window '{exec_agent_id}' is busy — press Ctrl+C (/cancel) to stop it, or click '[+ New Task]' to open an independent window"
                            ),
                        });
                        continue;
                    }

                    let (primary_model, llm, cascade_chain) =
                        match resolve_model_or_cascade(&router_sup, &active_model, &[]) {
                            Ok(r) => r,
                            Err(e) => {
                                deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("Model error: {e}"),
                                });
                                continue;
                            }
                        };

                    let allow_auto_subagents =
                        exec_agent_id == "main" && !is_inquiry && !force_direct;

                    let deps_t = deps_sup.clone();
                    let sid_t = sid_sup.clone();
                    let apply_t = auto_apply;
                    let running_t = running_agents.clone();
                    let conv_t = window_conversations.clone();
                    let had_edit_intent_t = had_cold_edit_intent || !is_inquiry;
                    let undo_t = undo_stack.clone();
                    let sub_ctr_t = subagent_counter.clone();
                    let model_badge = active_model.clone();
                    let vm_t = vllm_sup.clone();
                    let tracked_id = exec_agent_id.clone();

                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                        message: if exec_agent_id == "main" {
                            format!("Main Agent working ({model_badge})...")
                        } else {
                            format!("Running in '{exec_agent_id}' ({model_badge})...")
                        },
                    });

                    let boost_t = if boost_enabled { 3u8 } else { 1u8 };
                    let fm_t = fermion_sup.clone();
                    let jh = tokio::spawn(async move {
                        if is_vllm_model_spec(&primary_model)
                            && let Err(e) = ensure_vllm_serving_with_active_lora(
                                &vm_t,
                                &deps_t.ledger,
                                &primary_model,
                                &cascade_chain,
                                false,
                                &deps_t.pricing,
                                |prog| {
                                    deps_t.bus.publish(SessionEvent::StatusMessage {
                                        message: prog.to_string(),
                                    });
                                },
                            )
                            .await
                        {
                            running_t.lock().unwrap().remove(&exec_agent_id);
                            deps_t.bus.publish(SessionEvent::StatusMessage {
                                message: format!("vLLM-MLX server error: {e}"),
                            });
                            return;
                        } else if is_fermion_model_spec(&primary_model)
                            && let Err(e) = fm_t
                                .ensure_serving_with_progress(
                                    &primary_model,
                                    false,
                                    &deps_t.pricing,
                                    |prog| {
                                        deps_t.bus.publish(SessionEvent::StatusMessage {
                                            message: prog.to_string(),
                                        });
                                    },
                                )
                                .await
                        {
                            running_t.lock().unwrap().remove(&exec_agent_id);
                            deps_t.bus.publish(SessionEvent::StatusMessage {
                                message: format!("Fermion server error: {e}"),
                            });
                            return;
                        }

                        let user_prompt_for_hist = clean_prompt.clone();
                        let req = AgentRunRequest {
                            session_id: sid_t.clone(),
                            agent_id: exec_agent_id.clone(),
                            role: role_label.into(),
                            model_spec: primary_model,
                            cascade_chain,
                            task_prompt: clean_prompt,
                            explicit_files: pins,
                            spec: None,
                            edit_format_override: None,
                            max_input_token_budget: 8192,
                            max_retries: 1,
                            verify_enabled: true,
                            verify_command_override: None,
                            lock_tests: true,
                            auto_apply_to_main: false,
                            reuse_existing_worktree,
                            interactive_chat_enabled: true,
                            conversation_history: prior_history,
                            thinking_override: None,
                            boost_samples: boost_t,
                            ..Default::default()
                        };

                        if allow_auto_subagents {
                            let auto_res = run_autonomous_agent_or_subagents(
                                &deps_t,
                                llm,
                                req,
                                Some(sub_ctr_t),
                                effective_force_swarm,
                            )
                            .await;
                            running_t.lock().unwrap().remove(&exec_agent_id);
                            match auto_res {
                                Ok(out) => {
                                    let mut did_apply_files = Vec::new();
                                    let ready_to_apply = out.receipt.status == "passed"
                                        || (out.receipt.verification.syntax_ok
                                            && out.receipt.verification.tests_failed == 0);
                                    if apply_t
                                        && ready_to_apply
                                        && !out.receipt.files_changed.is_empty()
                                    {
                                        let base_sha = deps_t.worktrees.head_commit_sha().ok();
                                        if let Ok((applied, backups)) = deps_t
                                            .worktrees
                                            .apply_files_from_worktree_path_with_backup(
                                                Path::new(&out.receipt.worktree_path),
                                                &out.receipt.files_changed,
                                                base_sha.as_deref(),
                                            )
                                            && !applied.is_empty()
                                        {
                                            let mut ug = undo_t.lock().unwrap();
                                            if ug.len() >= 25 {
                                                ug.remove(0);
                                            }
                                            ug.push((exec_agent_id.clone(), backups));
                                            did_apply_files = applied.clone();
                                            record_latest_episode_apply_and_negative_hunks(
                                                &deps_t.ledger,
                                                deps_t.worktrees.repo_root(),
                                                &did_apply_files,
                                                None,
                                            );
                                            deps_t.bus.publish(
                                                SessionEvent::PatchApplyStateChanged {
                                                    agent_id: exec_agent_id.clone(),
                                                    applied: true,
                                                    files: applied,
                                                },
                                            );
                                            let scan_root =
                                                deps_t.worktrees.repo_root().to_path_buf();
                                            let bus_files = deps_t.bus.clone();
                                            tokio::task::spawn_blocking(move || {
                                                let files = collect_workspace_relative_files(
                                                    &scan_root, 8000,
                                                );
                                                bus_files.publish(
                                                    SessionEvent::WorkspaceFilesLoaded { files },
                                                );
                                            });
                                        }
                                    }
                                    {
                                        let turn_summary = build_conversation_turn_summary(
                                            &user_prompt_for_hist,
                                            had_edit_intent_t,
                                            &out.receipt.status,
                                            &out.receipt.files_changed,
                                            out.response_text.as_deref(),
                                            out.receipt.verification.distilled_failure.as_deref(),
                                        );
                                        let mut cg = conv_t.lock().unwrap();
                                        let entry = cg.entry(exec_agent_id.clone()).or_default();
                                        entry.push(turn_summary);
                                        if entry.len() > 6 {
                                            entry.remove(0);
                                        }
                                    }
                                    let applied_note = if out.receipt.status == "answered" {
                                        " — [y] copy · scroll with wheel/[PgUp/PgDn]".into()
                                    } else if !did_apply_files.is_empty() {
                                        format!(
                                            " & applied [{}] ([u] or /undo to revert)",
                                            did_apply_files.join(", ")
                                        )
                                    } else if !out.receipt.files_changed.is_empty() {
                                        " (press [a] or /apply to apply patch)".into()
                                    } else {
                                        String::new()
                                    };
                                    let mode_note = if out.execution_mode == "subagents" {
                                        format!(" [coordinated {} subagents]", out.subagents.len())
                                    } else {
                                        String::new()
                                    };
                                    deps_t.bus.publish(SessionEvent::StatusMessage {
                                        message: format!(
                                            "Window '{exec_agent_id}'{mode_note} {} ({} in / {} out tok){applied_note}",
                                            out.receipt.status,
                                            out.receipt.tokens.input_tokens,
                                            out.receipt.tokens.total_output_tokens()
                                        ),
                                    });
                                }
                                Err(e) => {
                                    deps_t.bus.publish(SessionEvent::StatusMessage {
                                        message: format!("Window '{exec_agent_id}' error: {e}"),
                                    });
                                }
                            }
                            return;
                        }

                        let run_res = run_single_agent_pipeline(&deps_t, llm, req).await;
                        running_t.lock().unwrap().remove(&exec_agent_id);
                        match run_res {
                            Ok(res) => {
                                let mut did_apply_files = Vec::new();
                                let ready_to_apply = res.receipt.status == "passed"
                                    || (res.receipt.verification.syntax_ok
                                        && res.receipt.verification.tests_failed == 0);
                                if apply_t
                                    && ready_to_apply
                                    && !res.receipt.files_changed.is_empty()
                                    && let Ok((applied, backups)) =
                                        deps_t.worktrees.apply_files_from_worktree_path_with_backup(
                                            &res.worktree.path,
                                            &res.receipt.files_changed,
                                            Some(&res.worktree.base_commit),
                                        )
                                    && !applied.is_empty()
                                {
                                    let mut ug = undo_t.lock().unwrap();
                                    if ug.len() >= 25 {
                                        ug.remove(0);
                                    }
                                    ug.push((exec_agent_id.clone(), backups));
                                    did_apply_files = applied.clone();
                                    record_latest_episode_apply_and_negative_hunks(
                                        &deps_t.ledger,
                                        deps_t.worktrees.repo_root(),
                                        &did_apply_files,
                                        None,
                                    );
                                    deps_t.bus.publish(SessionEvent::PatchApplyStateChanged {
                                        agent_id: exec_agent_id.clone(),
                                        applied: true,
                                        files: applied,
                                    });
                                    let scan_root = deps_t.worktrees.repo_root().to_path_buf();
                                    let bus_files = deps_t.bus.clone();
                                    tokio::task::spawn_blocking(move || {
                                        let files =
                                            collect_workspace_relative_files(&scan_root, 8000);
                                        bus_files
                                            .publish(SessionEvent::WorkspaceFilesLoaded { files });
                                    });
                                }
                                {
                                    let turn_summary = build_conversation_turn_summary(
                                        &user_prompt_for_hist,
                                        had_edit_intent_t,
                                        &res.receipt.status,
                                        &res.receipt.files_changed,
                                        res.response_text.as_deref(),
                                        res.receipt.verification.distilled_failure.as_deref(),
                                    );
                                    let mut cg = conv_t.lock().unwrap();
                                    let entry = cg.entry(exec_agent_id.clone()).or_default();
                                    entry.push(turn_summary);
                                    if entry.len() > 6 {
                                        entry.remove(0);
                                    }
                                }
                                let applied_note = if res.receipt.status == "answered" {
                                    " — [y] copy · scroll with wheel/[PgUp/PgDn]".into()
                                } else if !did_apply_files.is_empty() {
                                    format!(
                                        " & applied [{}] ([u] or /undo to revert)",
                                        did_apply_files.join(", ")
                                    )
                                } else if !res.receipt.files_changed.is_empty() {
                                    " (press [a] or /apply to apply patch)".into()
                                } else {
                                    String::new()
                                };
                                deps_t.bus.publish(SessionEvent::StatusMessage {
                                    message: format!(
                                        "Window '{exec_agent_id}' {} ({} in / {} out tok){applied_note}",
                                        res.receipt.status,
                                        res.receipt.tokens.input_tokens,
                                        res.receipt.tokens.total_output_tokens()
                                    ),
                                });
                            }
                            Err(e) => {
                                deps_t.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("Window '{exec_agent_id}' error: {e}"),
                                });
                            }
                        }
                    });
                    running_agents
                        .lock()
                        .unwrap()
                        .insert(tracked_id, jh.abort_handle());
                }
                _ => {}
            }
        }
    });

    let tui_res = run_interactive_tui(app, rx, tx).await;
    // Capture any final human post-edits made before exiting TUI!
    let _ = worktrees.capture_implicit_human_corrections(&ledger);
    bus.apply_control(ControlCommand::AbortSession);
    supervisor.abort();
    vllm_mgr.stop_session_child_on_exit();
    fermion_mgr.stop_session_child_on_exit();
    let _ = std::fs::remove_file(&sock);
    tui_res
}

fn collect_workspace_relative_files(root: &Path, max_files: usize) -> Vec<String> {
    const SKIP_DIRS: &[&str] = &[
        ".git",
        ".chamfer",
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
        ".next",
    ];
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if files.len() >= max_files {
                break;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file()
                && let Ok(rel) = path.strip_prefix(root)
            {
                files.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
        if files.len() >= max_files {
            break;
        }
    }
    files.sort();
    files
}

fn is_vllm_model_spec(spec: &str) -> bool {
    let trimmed = spec.trim();
    trimmed.starts_with("vllm/") || trimmed.starts_with("vllm-mlx/") || trimmed.starts_with("mlx/")
}

fn is_fermion_model_spec(spec: &str) -> bool {
    spec.trim().starts_with("fermion/")
}

async fn cmd_vllm(repo_dir: &Path, action: VllmAction, emb_override: Option<bool>) -> Result<()> {
    let pricing = PricingRegistry::load_with_repo_overrides(Some(repo_dir))?;
    let mgr = VllmMlxManager::default().with_embedding_override(emb_override);
    match action {
        VllmAction::Start {
            model,
            speculative,
            draft_model,
        } => {
            let specs: Vec<String> = model
                .split(',')
                .map(normalize_hf_model_id)
                .filter(|s| !s.is_empty())
                .collect();
            let st = if speculative {
                let hf_id = specs
                    .first()
                    .cloned()
                    .unwrap_or_else(|| normalize_hf_model_id(&model));
                println!(
                    "Starting Apple Silicon GEMV->GEMM Hybrid Speculative Server on :{} with '{hf_id}'...",
                    mgr.port()
                );
                mgr.ensure_speculative_serving_with_progress(
                    &hf_id,
                    draft_model.as_deref(),
                    true,
                    &pricing,
                    |prog| eprintln!("  {prog}"),
                )
                .await?
            } else if specs.len() >= 2 {
                println!(
                    "Starting Apple Silicon `vllm-mlx` multi-model cascade daemon on :{} with '{}'...",
                    mgr.port(),
                    specs.join(" -> ")
                );
                mgr.ensure_cascade_serving_with_progress(&specs, true, &pricing, |prog| {
                    eprintln!("  {prog}");
                })
                .await?
            } else {
                let hf_id = specs
                    .first()
                    .cloned()
                    .unwrap_or_else(|| normalize_hf_model_id(&model));
                println!(
                    "Starting Apple Silicon `vllm-mlx` daemon on :{} with '{hf_id}' (continuous batching + prefix cache)...",
                    mgr.port()
                );
                mgr.ensure_serving_with_progress(&hf_id, true, &pricing, |prog| {
                    eprintln!("  {prog}");
                })
                .await?
            };
            println!(
                "Ready! Serving '{}' at {} (PID: {:?}, log: {})",
                st.active_models.join(", "),
                st.endpoint,
                st.managed_pid,
                st.log_path.display()
            );
            let example_spec = specs
                .iter()
                .map(|s| format!("vllm/{s}"))
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "Use with: `chamfer --model {example_spec}` or stop with: `chamfer vllm stop`"
            );
        }
        VllmAction::Stop => {
            let stopped = mgr.stop_server().await?;
            if stopped {
                println!(
                    "Stopped `vllm-mlx` server on :{} and released Apple Silicon Unified Memory.",
                    mgr.port()
                );
            } else {
                println!("No active `vllm-mlx` server found on :{}.", mgr.port());
            }
        }
        VllmAction::Status => {
            let st = mgr.status().await;
            println!("{}", serde_json::to_string_pretty(&st)?);
        }
        VllmAction::List => {
            let st = mgr.status().await;
            println!(
                "=== Apple Silicon vLLM-MLX Models (vllm-mlx installed: {}) ===",
                st.binary_path.is_some()
            );
            for cand in discover_mlx_models(None) {
                let live = if st.active_models.iter().any(|a| a == &cand.hf_id) {
                    " [RUNNING]"
                } else {
                    ""
                };
                let cache = match cand.cached_bytes {
                    Some(b) => format!("{:>5.2} GB cached", b as f64 / 1e9),
                    None => "  download on start".into(),
                };
                let note = cand
                    .recommended_note
                    .map(|n| format!(" | {n}"))
                    .unwrap_or_default();
                println!("  vllm/{:<44} {cache}{note}{live}", cand.hf_id);
            }
        }
        VllmAction::Optimize { model } => {
            let hf_id = normalize_hf_model_id(&model);
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
            let out_dir = PathBuf::from(home)
                .join(".cache/chamfer/fused")
                .join(format!(
                    "textonly-{}",
                    hf_id.replace('/', "--").to_ascii_lowercase()
                ));
            println!(
                "Stripping unused BF16 vision tower from '{hf_id}' into {} ...",
                out_dir.display()
            );
            let res = fuse_text_only_mlx_checkpoint(&hf_id, None, &out_dir, false)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
        VllmAction::QuantizeMixed {
            model,
            recipe,
            group_size,
            alias,
            out,
        } => {
            let _ = mgr.stop_server().await;
            let hf_id = normalize_hf_model_id(&model);
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
            let default_alias = alias.clone().unwrap_or_else(|| {
                let stem = hf_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(&hf_id)
                    .to_ascii_lowercase()
                    .replace("-4bit", "");
                format!("chamfer-{stem}-{}", recipe.replace('_', ""))
            });
            let out_dir = out.unwrap_or_else(|| {
                PathBuf::from(home)
                    .join(".cache/chamfer/fused")
                    .join(&default_alias)
            });
            println!(
                "Streaming layer-by-layer '{recipe}' quantization of '{hf_id}' into {} ...",
                out_dir.display()
            );
            let res = quantize_mixed_mlx_checkpoint(&hf_id, &out_dir, &recipe, group_size)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            println!(
                "Ready! Launch with: `chamfer vllm start {} --speculative` or `chamfer --model vllm/{}`",
                default_alias, default_alias
            );
        }
        VllmAction::BenchSpeculative {
            model,
            draft_model,
            out,
        } => {
            println!(
                "Running Apple Silicon GEMV -> GEMM Speculative Decoding benchmark on '{model}' ..."
            );
            let res = mgr
                .run_speculative_benchmark(&model, draft_model.as_deref(), out.as_deref())
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }
    }
    Ok(())
}

fn resolve_default_interactive_model(cli_model: &str, user_cfg: &UserChamferConfig) -> String {
    if !cli_model.trim().is_empty() && cli_model != "auto" {
        return cli_model.to_string();
    }
    if let Some(ref saved) = user_cfg.default_model
        && !saved.trim().is_empty()
    {
        return saved.clone();
    }
    let hw = probe_hardware();
    recommend_local_config(&hw).primary_model
}

fn persist_interactive_model_selection(model_spec: &str) {
    let mut cfg = UserChamferConfig::load();
    cfg.default_model = Some(model_spec.to_string());
    let _ = cfg.save();
}

fn should_use_auto_speculative_gemm(hf_id: &str, boost_enabled: bool) -> bool {
    if boost_enabled {
        return false;
    }
    let user_cfg = UserChamferConfig::load();
    if user_cfg.speculative == Some(false) {
        return false;
    }
    infer_default_speculative_drafter(hf_id).is_some()
}

async fn boot_interactive_vllm_model(
    vm: &VllmMlxManager,
    pricing: &PricingRegistry,
    bus: &CoordinatorBus,
    hf_id: &str,
    boost_enabled: bool,
) {
    if should_use_auto_speculative_gemm(hf_id, boost_enabled) {
        let draft = infer_default_speculative_drafter(hf_id).unwrap_or_default();
        bus.publish(SessionEvent::StatusMessage {
            message: format!(
                "Starting Apple Silicon 2× Speculative GEMM on :{} with '{hf_id}' (+ '{draft}' drafter)...",
                vm.port()
            ),
        });
        match vm
            .ensure_speculative_serving_with_progress(hf_id, None, false, pricing, |prog| {
                bus.publish(SessionEvent::StatusMessage {
                    message: prog.to_string(),
                });
            })
            .await
        {
            Ok(st) => {
                bus.publish(SessionEvent::StatusMessage {
                    message: format!(
                        "2× Speculative GEMM + O(1) Prefix Cache ready on {} serving 'vllm/{hf_id}'",
                        st.endpoint
                    ),
                });
            }
            Err(e) => {
                bus.publish(SessionEvent::StatusMessage {
                    message: format!("Speculative MLX startup failed for '{hf_id}': {e}"),
                });
            }
        }
    } else {
        bus.publish(SessionEvent::StatusMessage {
            message: format!(
                "Starting Apple Silicon vLLM-MLX on :{} with '{hf_id}' (continuous batching + prefix cache)...",
                vm.port()
            ),
        });
        match vm
            .ensure_serving_with_progress(hf_id, false, pricing, |prog| {
                bus.publish(SessionEvent::StatusMessage {
                    message: prog.to_string(),
                });
            })
            .await
        {
            Ok(st) => {
                bus.publish(SessionEvent::StatusMessage {
                    message: format!("vLLM-MLX ready on {} serving 'vllm/{hf_id}'", st.endpoint),
                });
            }
            Err(e) => {
                bus.publish(SessionEvent::StatusMessage {
                    message: format!("vLLM-MLX startup failed for '{hf_id}': {e}"),
                });
            }
        }
    }
}

async fn discover_interactive_model_catalog(
    router: &ProviderRouter,
    pricing: &PricingRegistry,
    vllm_mgr: &VllmMlxManager,
) -> Vec<ModelPickerItem> {
    let mut items = Vec::new();
    let hw = probe_hardware();
    let rec = recommend_local_config(&hw);

    // 1. Put Chamfer's Purpose-Built Apple Silicon MLX Specialists FIRST in `/model`, ordered for this device's RAM tier!
    let vst = vllm_mgr.status().await;
    let has_vllm_bin = vst.binary_path.is_some() || find_vllm_mlx_binary().is_some();
    let mut added_vllm_specs = HashSet::new();
    let mut added_canonical_chamfer = HashSet::new();

    if has_vllm_bin {
        let all_mlx = discover_mlx_models(None);
        let tier_ordered_specialists: &[(&str, &str, &str)] = match hw.tier {
            HardwareTier::Compact8Gb => &[
                (
                    "chamfer-qwen3.5-4b-reasoner-v1",
                    "Feleir/chamfer-qwen3.5-4b-reasoner-v1",
                    "★ RECOMMENDED (8GB Default) · 2.21 GB · <think> Reasoner & Hybrid Tier-0",
                ),
                (
                    "chamfer-qwen3.5-4b-patch-v1",
                    "Feleir/chamfer-qwen3.5-4b-patch-v1",
                    "⚡ Zero-Think 4B Patcher · 2.21 GB · Fastest Turn-0 Surgical Edits",
                ),
                (
                    "chamfer-qwen2.5-coder-7b-v1",
                    "Feleir/chamfer-qwen2.5-coder-7b-v1",
                    "Self-Architect 7.6B · 3.99 GiB · 35.3 tok/s (2× Speculative GEMM, needs >=12GB)",
                ),
                (
                    "chamfer-qwen3-coder-30b-k64-v1",
                    "Feleir/chamfer-qwen3-coder-30b-k64-v1",
                    "Shrunk 30.5B MoE Coder · 7.46 GiB · 32–51 tok/s Suffix GEMM (needs >=16GB)",
                ),
                (
                    "chamfer-qwen2.5-coder-14b-v2",
                    "Feleir/chamfer-qwen2.5-coder-14b-v2",
                    "14.7B mixed_3_4 Coder v2 · 6.41 GiB · 20.3 tok/s (2× Speculative GEMM, needs >=16GB)",
                ),
            ],
            HardwareTier::Performance24To36Gb | HardwareTier::Workstation64GbPlus => &[
                (
                    "chamfer-qwen3-coder-30b-k64-v1",
                    "Feleir/chamfer-qwen3-coder-30b-k64-v1",
                    "★ RECOMMENDED (24GB+ Default) · 7.46 GiB · 32–51 tok/s Suffix GEMM · Pruned+Healed 30.5B MoE Coder",
                ),
                (
                    "chamfer-qwen2.5-coder-14b-v2",
                    "Feleir/chamfer-qwen2.5-coder-14b-v2",
                    "⚡ 14.7B mixed_3_4 Coder v2 · 6.41 GiB · 20.3 tok/s (2× Speculative GEMM) · Complementary Dense Coder",
                ),
                (
                    "chamfer-qwen2.5-coder-7b-v1",
                    "Feleir/chamfer-qwen2.5-coder-7b-v1",
                    "⚡ Fast 7.6B Self-Architect · 3.99 GiB · 35.3 tok/s (2× Speculative GEMM)",
                ),
                (
                    "chamfer-qwen3.5-4b-reasoner-v1",
                    "Feleir/chamfer-qwen3.5-4b-reasoner-v1",
                    "🪶 Ultra-Light 4B <think> · 2.21 GB · Instant Tier-0 Reasoner",
                ),
                (
                    "chamfer-qwen3.5-4b-patch-v1",
                    "Feleir/chamfer-qwen3.5-4b-patch-v1",
                    "⚡ Zero-Think 4B Patcher · 2.21 GB · Fastest Turn-0 Surgical Edits",
                ),
            ],
            _ => &[
                (
                    "chamfer-qwen3-coder-30b-k64-v1",
                    "Feleir/chamfer-qwen3-coder-30b-k64-v1",
                    "★ RECOMMENDED (16GB Default) · 7.46 GiB · 32–51 tok/s Suffix GEMM · Shrunk+Healed 30.5B MoE Coder",
                ),
                (
                    "chamfer-qwen2.5-coder-14b-v2",
                    "Feleir/chamfer-qwen2.5-coder-14b-v2",
                    "⚡ 14.7B mixed_3_4 Coder v2 · 6.41 GiB · 20.3 tok/s (2× Speculative GEMM) · Best Python/Polyglot Complement",
                ),
                (
                    "chamfer-qwen2.5-coder-7b-v1",
                    "Feleir/chamfer-qwen2.5-coder-7b-v1",
                    "⚡ Fast 7.6B Self-Architect · 3.99 GiB · 35.3 tok/s (2× Speculative GEMM) · Light RAM Headroom",
                ),
                (
                    "chamfer-qwen3.5-4b-reasoner-v1",
                    "Feleir/chamfer-qwen3.5-4b-reasoner-v1",
                    "🪶 Light 4B <think> · 2.21 GB · Fast Reasoner & Hybrid Tier-0 (3.6GB Metal RAM)",
                ),
                (
                    "chamfer-qwen3.5-4b-patch-v1",
                    "Feleir/chamfer-qwen3.5-4b-patch-v1",
                    "⚡ Zero-Think 4B Patcher · 2.21 GB · Fastest Turn-0 Surgical Edits",
                ),
            ],
        };

        for (short_alias, remote_id, summary_label) in tier_ordered_specialists {
            let spec = format!("vllm/{short_alias}");
            added_vllm_specs.insert(spec.clone());
            added_vllm_specs.insert(format!("vllm/{remote_id}"));
            added_canonical_chamfer.insert(short_alias.to_ascii_lowercase());
            added_canonical_chamfer.insert(remote_id.to_ascii_lowercase());

            let is_running = vst
                .active_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(short_alias) || m.eq_ignore_ascii_case(remote_id));
            let is_cached = resolve_local_fused_or_textonly_dir(short_alias).is_some()
                || all_mlx.iter().any(|c| {
                    (c.hf_id.eq_ignore_ascii_case(short_alias)
                        || c.hf_id.eq_ignore_ascii_case(remote_id))
                        && c.cached_bytes.is_some()
                });
            let state_tag = if is_running {
                format!("[RUNNING :{}]", vst.port)
            } else if is_cached {
                "[Cached · $0]".to_string()
            } else {
                "[Auto-Download HF · $0]".to_string()
            };
            items.push(ModelPickerItem {
                spec,
                detail: format!("{summary_label} {state_tag}"),
            });
        }

        // Any other live running vLLM-MLX model not in the 4 built-in specialists
        for live_id in &vst.active_models {
            let spec = format!("vllm/{live_id}");
            if added_vllm_specs.contains(&spec)
                || added_canonical_chamfer.contains(&live_id.to_ascii_lowercase())
            {
                continue;
            }
            added_vllm_specs.insert(spec.clone());
            items.push(ModelPickerItem {
                spec,
                detail: format!("Local vLLM-MLX · $0.00 [RUNNING :{}]", vst.port),
            });
        }

        // User-created custom `~/.cache/chamfer/fused/*` checkpoints & other cached/curated MLX models (preserving notes!)
        for cand in all_mlx {
            let spec = format!("vllm/{}", cand.hf_id);
            if added_vllm_specs.contains(&spec)
                || added_canonical_chamfer.contains(&cand.hf_id.to_ascii_lowercase())
            {
                continue;
            }
            added_vllm_specs.insert(spec.clone());
            let note = cand
                .recommended_note
                .as_deref()
                .map(|n| format!(" · {n}"))
                .unwrap_or_default();
            let detail = match cand.cached_bytes {
                Some(b) => format!("Local MLX · {:.2} GB cached{note} · $0.00", b as f64 / 1e9),
                None => format!(
                    "Local MLX{} · $0.00 [Auto-Download HF]",
                    if note.is_empty() {
                        " · HF 4-bit".to_string()
                    } else {
                        note
                    }
                ),
            };
            items.push(ModelPickerItem { spec, detail });
        }
    }

    // 1b. Local Apple Silicon Fermion Metal model (`fermion/neutrino-2`)
    let fermion_mgr = FermionManager::default();
    let fst = fermion_mgr.status().await;
    if fst.binary_path.is_some() || find_fermion_binary().is_some() || fst.running {
        let state_tag = if fst.running {
            format!("[RUNNING :{}]", fst.port)
        } else if is_fermion_model_cached(DEFAULT_FERMION_MODEL) {
            "[Cached · 4.84 GB · $0]".to_string()
        } else {
            "[Auto-Download HF · 4.84 GB · $0]".to_string()
        };
        items.push(ModelPickerItem {
            spec: format!("fermion/{DEFAULT_FERMION_MODEL}"),
            detail: format!(
                "Fermion Neutrino-2 (26.4B Sub-2-Bit Looped Reasoner · 5.9 GB RAM · 32K ctx) {state_tag}"
            ),
        });
    }

    // 2. Installed Local Ollama models & cascades
    let ollama = OllamaProvider::new(None, pricing.clone());
    if let Ok(mut local_models) = ollama.list_models().await {
        let running = ollama.running_models().await.unwrap_or_default();
        local_models.sort_by_key(|m| m.size_bytes.unwrap_or(u64::MAX));

        let mut local_specs = Vec::new();
        for m in &local_models {
            let spec = format!("ollama/{}", m.id);
            let gb = m.size_bytes.unwrap_or(0) as f64 / 1_000_000_000.0;
            let warm = if running.iter().any(|r| r.name == m.id) {
                " [WARM IN RAM]"
            } else {
                ""
            };
            let rec_tag = if !has_vllm_bin && spec == rec.primary_model {
                "★ RECOMMENDED · "
            } else {
                ""
            };
            items.push(ModelPickerItem {
                spec: spec.clone(),
                detail: format!(
                    "{rec_tag}Local Ollama · {:.2} GB · {} · $0.00{warm}",
                    gb,
                    m.runner.as_deref().unwrap_or("gguf")
                ),
            });
            local_specs.push(spec);
        }

        if local_specs.len() >= 2 {
            let cascade_spec = format!("{},{}", local_specs[0], local_specs[1]);
            items.push(ModelPickerItem {
                spec: cascade_spec,
                detail: "Local Speculative Cascade (fast Turn 0 -> strong escalation) · $0.00"
                    .into(),
            });
        }
    }

    // Check configured cloud providers (live Gemini API with 1.5s cap + configured profiles)
    if let Ok(gemini) = router.resolve("gemini/gemini-flash-lite-latest") {
        let mut added_gemini = false;
        if let Ok(Ok(gmodels)) =
            tokio::time::timeout(std::time::Duration::from_millis(1500), gemini.list_models()).await
        {
            for gm in gmodels {
                if matches!(
                    gm.id.as_str(),
                    "gemini-flash-lite-latest"
                        | "gemini-flash-latest"
                        | "gemini-3.5-flash-lite"
                        | "gemini-3.8-flash"
                        | "gemini-4-hydrogen"
                ) {
                    items.push(ModelPickerItem {
                        spec: format!("gemini/{}", gm.id),
                        detail: format!(
                            "Google Gemini Cloud · ctx={}",
                            gm.context_length.unwrap_or(1_048_576)
                        ),
                    });
                    added_gemini = true;
                }
            }
        }
        if !added_gemini {
            items.push(ModelPickerItem {
                spec: "gemini/gemini-flash-lite-latest".into(),
                detail: "Google Gemini Cloud (fast Flash-Lite)".into(),
            });
            items.push(ModelPickerItem {
                spec: "gemini/gemini-flash-latest".into(),
                detail: "Google Gemini Cloud (Gemini 3.8 Flash)".into(),
            });
        }
    }

    for (env_vars, key_file, prefix, label) in [
        (
            &["DEEPSEEK_API_KEY"][..],
            "deepseek_api_key",
            "deepseek/",
            "DeepSeek Cloud",
        ),
        (
            &["ANTHROPIC_API_KEY"][..],
            "anthropic_api_key",
            "anthropic/",
            "Anthropic Cloud",
        ),
        (
            &["OPENAI_API_KEY"][..],
            "openai_api_key",
            "openai/",
            "OpenAI Cloud",
        ),
        (
            &["OPENROUTER_API_KEY"][..],
            "openrouter_api_key",
            "openrouter/",
            "OpenRouter Cloud",
        ),
    ] {
        if ProviderRouter::resolve_api_key(env_vars, key_file).is_some() {
            for (k, prof) in &pricing.models {
                if k.starts_with(prefix) {
                    items.push(ModelPickerItem {
                        spec: k.clone(),
                        detail: format!(
                            "{label} · ${:.2}/${:.2} per 1M tok",
                            prof.input_cost_per_1m_usd, prof.output_cost_per_1m_usd
                        ),
                    });
                }
            }
        }
    }

    items
}

async fn run_repo_command(
    repo_dir: &Path,
    command: Commands,
    offline_active: bool,
    emb_override: Option<bool>,
    boost_flag: bool,
) -> Result<()> {
    let worktrees = ensure_interactive_git_repo(repo_dir)?;
    let ledger = Arc::new(LedgerStore::open_in_repo(worktrees.repo_root())?);
    let pricing = PricingRegistry::load_with_repo_overrides(Some(worktrees.repo_root()))?;
    let router = ProviderRouter::new(pricing.clone(), None).with_offline(offline_active);

    match command {
        Commands::Run {
            prompt,
            model,
            cascade,
            files,
            tui,
            os_window,
            apply,
            no_apply,
            no_verify,
            verify_cmd,
            max_retries,
            budget,
            think,
            sandbox,
        } => {
            let session_id = format!("s-{}", &Uuid::new_v4().to_string()[..8]);
            let sock = worktrees
                .repo_root()
                .join(".chamfer")
                .join("run")
                .join(format!("{session_id}.sock"));
            let bus = CoordinatorBus::new(&session_id, Some(sock.clone()));
            let sock = bus.start_unix_ipc_server()?;

            if os_window {
                let _ = spawn_popout_os_window(&sock, "main");
            }

            let sb: Arc<dyn SandboxBackend> = match sandbox {
                SandboxChoice::Native => Arc::new(NativeOsSandbox::new()),
                SandboxChoice::Docker => Arc::new(ContainerSandbox::docker("rust:latest")),
            };
            let deps = Arc::new(RuntimeDeps {
                worktrees: worktrees.clone(),
                ledger: ledger.clone(),
                sandbox: sb,
                pricing: pricing.clone(),
                bus: bus.clone(),
            });
            let vllm_mgr = VllmMlxManager::default().with_embedding_override(emb_override);
            let fermion_mgr = FermionManager::default();
            let router = router.with_offline(offline_active);
            let (primary_model, llm, cascade_chain) =
                resolve_model_or_cascade(&router, &model, &cascade)?;
            if is_vllm_model_spec(&primary_model) {
                ensure_vllm_serving_with_active_lora(
                    &vllm_mgr,
                    &ledger,
                    &primary_model,
                    &cascade_chain,
                    false,
                    &pricing,
                    |_| {},
                )
                .await?;
            } else if is_fermion_model_spec(&primary_model) {
                fermion_mgr
                    .ensure_serving_with_progress(&primary_model, false, &pricing, |_| {})
                    .await?;
            }
            let req = AgentRunRequest {
                session_id: session_id.clone(),
                agent_id: "main".into(),
                role: "Main Agent".into(),
                model_spec: primary_model,
                cascade_chain,
                task_prompt: prompt,
                explicit_files: files,
                verify_enabled: !no_verify,
                verify_command_override: verify_cmd,
                max_retries,
                max_input_token_budget: budget,
                thinking_override: if think { Some(ThinkingMode::On) } else { None },
                auto_apply_to_main: apply || !no_apply,
                interactive_chat_enabled: true,
                boost_samples: if boost_flag { 3 } else { 1 },
                ..Default::default()
            };

            if tui {
                let (rx, tx) = connect_ipc_client(&sock).await?;
                let deps_bg = deps.clone();
                let handle = tokio::spawn(async move {
                    run_autonomous_agent_or_subagents(&deps_bg, llm, req, None, false).await
                });
                run_interactive_tui(MultiWindowApp::new(None, Some(sock)), rx, tx).await?;
                let res = handle.await??;
                if res.execution_mode == "subagents" {
                    println!(
                        "Main Agent coordinated {} subagent(s) via {} (repaired={}):",
                        res.subagents.len(),
                        res.combine_tier.as_deref().unwrap_or("git"),
                        res.integration_repaired
                    );
                    for s in &res.subagents {
                        println!(
                            "  • {} [wave {} | {}]: {}",
                            s.agent_id,
                            s.wave,
                            s.status,
                            s.files_changed.join(", ")
                        );
                    }
                }
                print_human_receipt(&res.receipt);
                vllm_mgr.stop_session_child_on_exit();
                fermion_mgr.stop_session_child_on_exit();
            } else {
                let ticker_handle = if std::io::stderr().is_terminal() {
                    let (_, mut ev_rx) = bus.subscribe();
                    let use_color = std::env::var_os("NO_COLOR").is_none();
                    Some(tokio::spawn(async move {
                        while let Ok(ev) = ev_rx.recv().await {
                            match ev {
                                SessionEvent::PreFlightMetered {
                                    agent_id,
                                    breakdown,
                                    ..
                                } => {
                                    let msg = format!(
                                        "  ▸ [{agent_id}] Pre-flight: {}",
                                        breakdown.format_compact_bar()
                                    );
                                    if use_color {
                                        eprintln!("\x1b[36m{msg}\x1b[0m");
                                    } else {
                                        eprintln!("{msg}");
                                    }
                                }
                                SessionEvent::AgentStageChanged { agent_id, stage } => {
                                    if !matches!(
                                        stage,
                                        chamfer_core::AgentStage::Idle
                                            | chamfer_core::AgentStage::Succeeded
                                    ) {
                                        let msg = format!("  ▸ [{agent_id}] {} ...", stage.badge());
                                        if use_color {
                                            eprintln!("\x1b[33m{msg}\x1b[0m");
                                        } else {
                                            eprintln!("{msg}");
                                        }
                                    }
                                }
                                SessionEvent::AgentSpawned {
                                    agent_id,
                                    role,
                                    model,
                                    ..
                                } if agent_id != "main" => {
                                    let msg = format!("  ▸ Spawned {agent_id} ({role} · {model})");
                                    if use_color {
                                        eprintln!("\x1b[35m{msg}\x1b[0m");
                                    } else {
                                        eprintln!("{msg}");
                                    }
                                }
                                _ => {}
                            }
                        }
                    }))
                } else {
                    None
                };
                let res = run_autonomous_agent_or_subagents(&deps, llm, req, None, false).await;
                if let Some(th) = ticker_handle {
                    th.abort();
                }
                vllm_mgr.stop_session_child_on_exit();
                fermion_mgr.stop_session_child_on_exit();
                let res = res?;
                if let Some(ref answer) = res.response_text {
                    println!("{answer}\n");
                }
                if res.execution_mode == "subagents" {
                    println!(
                        "Main Agent coordinated {} subagent(s) via {} (repaired={}):",
                        res.subagents.len(),
                        res.combine_tier.as_deref().unwrap_or("git"),
                        res.integration_repaired
                    );
                    for s in &res.subagents {
                        println!(
                            "  • {} [wave {} | {}]: {}",
                            s.agent_id,
                            s.wave,
                            s.status,
                            s.files_changed.join(", ")
                        );
                    }
                }
                print_human_receipt(&res.receipt);
                if res.receipt.exit_code != 0 {
                    std::process::exit(res.receipt.exit_code);
                }
            }
        }

        Commands::Exec {
            prompt,
            stdin,
            model,
            cascade,
            files,
            spec,
            verify,
            no_verify,
            verify_cmd,
            apply,
            max_retries,
            budget,
            edit_format,
            think,
            auto_subagents,
            output,
        } => {
            let task_text = if stdin {
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                prompt.unwrap_or_default()
            };
            let spec_contract = match spec {
                Some(p) => Some(SpecContract::from_file(&p)?),
                None => None,
            };
            let fmt_override: Option<EditFormatKind> = match edit_format {
                Some(s) => Some(s.parse()?),
                None => None,
            };

            let session_id = format!("s-{}", &Uuid::new_v4().to_string()[..8]);
            let bus = CoordinatorBus::new(&session_id, None);
            if output == OutputFormat::Ndjson {
                let (_, mut rx) = bus.subscribe();
                tokio::spawn(async move {
                    while let Ok(ev) = rx.recv().await {
                        if let Ok(line) = encode_ndjson(&ev) {
                            print!("{line}");
                        }
                    }
                });
            }

            let deps = RuntimeDeps {
                worktrees,
                ledger,
                sandbox: Arc::new(NativeOsSandbox::new()),
                pricing,
                bus,
            };
            let vllm_mgr = VllmMlxManager::default().with_embedding_override(emb_override);
            let fermion_mgr = FermionManager::default();
            let router = router.with_offline(offline_active);
            let (primary_model, llm, cascade_chain) =
                resolve_model_or_cascade(&router, &model, &cascade)?;
            if is_vllm_model_spec(&primary_model) {
                ensure_vllm_serving_with_active_lora(
                    &vllm_mgr,
                    &deps.ledger,
                    &primary_model,
                    &cascade_chain,
                    false,
                    &deps.pricing,
                    |_| {},
                )
                .await?;
            } else if is_fermion_model_spec(&primary_model) {
                fermion_mgr
                    .ensure_serving_with_progress(&primary_model, false, &deps.pricing, |_| {})
                    .await?;
            }
            let run_req = AgentRunRequest {
                session_id,
                agent_id: if auto_subagents {
                    "main".into()
                } else {
                    "exec-1".into()
                },
                role: if auto_subagents {
                    "Main Agent".into()
                } else {
                    "Headless Code Engine".into()
                },
                model_spec: primary_model,
                cascade_chain,
                task_prompt: task_text,
                spec: spec_contract,
                explicit_files: files,
                verify_enabled: verify && !no_verify,
                verify_command_override: verify_cmd,
                max_retries,
                max_input_token_budget: budget,
                edit_format_override: fmt_override,
                thinking_override: if think { Some(ThinkingMode::On) } else { None },
                auto_apply_to_main: apply,
                boost_samples: if boost_flag { 3 } else { 1 },
                ..Default::default()
            };

            if auto_subagents {
                let auto_out =
                    run_autonomous_agent_or_subagents(&deps, llm, run_req, None, false).await;
                vllm_mgr.stop_session_child_on_exit();
                fermion_mgr.stop_session_child_on_exit();
                let auto_out = auto_out?;
                match output {
                    OutputFormat::Json => {
                        println!("{}", serde_json::to_string_pretty(&auto_out)?)
                    }
                    OutputFormat::Ndjson => println!("{}", serde_json::to_string(&auto_out)?),
                    OutputFormat::Human => print_human_receipt(&auto_out.receipt),
                }
                if auto_out.receipt.exit_code != 0 {
                    std::process::exit(auto_out.receipt.exit_code);
                }
            } else {
                let res = run_single_agent_pipeline(&deps, llm, run_req).await;
                vllm_mgr.stop_session_child_on_exit();
                fermion_mgr.stop_session_child_on_exit();
                let res = res?;
                match output {
                    OutputFormat::Json => {
                        println!("{}", serde_json::to_string_pretty(&res.receipt)?)
                    }
                    OutputFormat::Ndjson => println!("{}", serde_json::to_string(&res.receipt)?),
                    OutputFormat::Human => print_human_receipt(&res.receipt),
                }
                if res.receipt.exit_code != 0 {
                    std::process::exit(res.receipt.exit_code);
                }
            }
        }

        Commands::Spec { action } => match action {
            SpecAction::New { id, title, out } => {
                let starter = SpecContract {
                    id,
                    title,
                    intent: "Describe exact functional goal here.".into(),
                    target_files: vec!["src/lib.rs".into()],
                    locked_test_files: vec!["tests/spec_test.rs".into()],
                    public_signatures: vec!["pub fn example(x: i32) -> i32".into()],
                    invariants: vec![
                        "WHEN x is non-negative THE SYSTEM SHALL return x * 2.".into(),
                    ],
                    edge_cases: vec!["Zero input returns 0.".into()],
                    verify_command: Some("cargo test --quiet".into()),
                    max_token_budget: 8192,
                };
                if let Some(parent) = out.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&out, toml::to_string_pretty(&starter)?)?;
                println!("Created spec template at {}", out.display());
            }
            SpecAction::Validate { path } => {
                let s = SpecContract::from_file(&path)?;
                println!(
                    "Valid SpecContract '{}' ({} invariants, {} locked test files)",
                    s.id,
                    s.invariants.len(),
                    s.locked_test_files.len()
                );
            }
            SpecAction::Run {
                spec,
                model,
                generate_tests,
                apply,
                output,
            } => {
                let contract = SpecContract::from_file(&spec)?;
                let session_id = format!("spec-{}", &Uuid::new_v4().to_string()[..6]);
                let deps = RuntimeDeps {
                    worktrees,
                    ledger,
                    sandbox: Arc::new(NativeOsSandbox::new()),
                    pricing,
                    bus: CoordinatorBus::new(&session_id, None),
                };
                let receipt = run_spec_tdd_pipeline(
                    &deps,
                    &router,
                    &session_id,
                    contract,
                    &model,
                    generate_tests,
                    apply,
                )
                .await?;
                emit_receipt(&receipt, output)?;
                if receipt.exit_code != 0 {
                    std::process::exit(receipt.exit_code);
                }
            }
        },

        Commands::Swarm { action } => match action {
            SwarmAction::Dag {
                manifest,
                model,
                tui,
                os_windows,
                apply,
                output,
            } => {
                let raw = std::fs::read_to_string(&manifest)?;
                let parsed = SwarmManifest::from_toml_str(&raw)?;
                let session_id = format!("dag-{}", &Uuid::new_v4().to_string()[..6]);
                let sock = worktrees
                    .repo_root()
                    .join(".chamfer")
                    .join("run")
                    .join(format!("{session_id}.sock"));
                let bus = CoordinatorBus::new(&session_id, Some(sock.clone()));
                let sock = bus.start_unix_ipc_server()?;

                if os_windows {
                    for t in &parsed.tasks {
                        let _ = spawn_popout_os_window(&sock, &t.task_id);
                    }
                }

                let deps = Arc::new(RuntimeDeps {
                    worktrees,
                    ledger,
                    sandbox: Arc::new(NativeOsSandbox::new()),
                    pricing,
                    bus,
                });

                let receipt = if tui {
                    let (rx, tx) = connect_ipc_client(&sock).await?;
                    let deps_bg = deps.clone();
                    let router_bg = router.clone();
                    let sid = session_id.clone();
                    let handle = tokio::spawn(async move {
                        run_dag_swarm(&deps_bg, &router_bg, &sid, &parsed, &model, apply).await
                    });
                    run_interactive_tui(MultiWindowApp::new(None, Some(sock)), rx, tx).await?;
                    handle.await??
                } else {
                    run_dag_swarm(&deps, &router, &session_id, &parsed, &model, apply).await?
                };
                emit_receipt(&receipt, output)?;
                if receipt.exit_code != 0 {
                    std::process::exit(receipt.exit_code);
                }
            }

            SwarmAction::Race {
                models,
                prompt,
                files,
                verify_cmd,
                tui,
                os_windows,
                apply,
                output,
            } => {
                let session_id = format!("race-{}", &Uuid::new_v4().to_string()[..6]);
                let sock = worktrees
                    .repo_root()
                    .join(".chamfer")
                    .join("run")
                    .join(format!("{session_id}.sock"));
                let bus = CoordinatorBus::new(&session_id, Some(sock.clone()));
                let sock = bus.start_unix_ipc_server()?;

                if os_windows {
                    for idx in 0..models.len() {
                        let _ = spawn_popout_os_window(&sock, &format!("race-{}", idx + 1));
                    }
                }

                let spec = verify_cmd.map(|cmd| SpecContract {
                    id: "race-task".into(),
                    title: "Race Task".into(),
                    intent: prompt.clone(),
                    target_files: files.clone(),
                    verify_command: Some(cmd),
                    ..Default::default()
                });

                let deps = Arc::new(RuntimeDeps {
                    worktrees,
                    ledger,
                    sandbox: Arc::new(NativeOsSandbox::new()),
                    pricing,
                    bus,
                });

                let outcome = if tui {
                    let (rx, tx) = connect_ipc_client(&sock).await?;
                    let deps_bg = deps.clone();
                    let router_bg = router.clone();
                    let sid = session_id.clone();
                    let handle = tokio::spawn(async move {
                        run_race_swarm(
                            &deps_bg, &router_bg, &sid, &models, &prompt, spec, files, 1, apply,
                        )
                        .await
                    });
                    run_interactive_tui(MultiWindowApp::new(None, Some(sock)), rx, tx).await?;
                    handle.await??
                } else {
                    run_race_swarm(
                        &deps,
                        &router,
                        &session_id,
                        &models,
                        &prompt,
                        spec,
                        files,
                        1,
                        apply,
                    )
                    .await?
                };

                match output {
                    OutputFormat::Json | OutputFormat::Ndjson => {
                        println!("{}", serde_json::to_string_pretty(&outcome)?);
                    }
                    OutputFormat::Human => {
                        println!("=== Chamfer Tournament Race ({}) ===", outcome.session_id);
                        for (i, c) in outcome.contenders.iter().enumerate() {
                            let crown = if i == outcome.winner_index {
                                " [WINNER]"
                            } else {
                                ""
                            };
                            println!(
                                "  {} ({}) -> passed={} | tokens={} | retries={} | dir={}{}",
                                c.agent_id,
                                c.model,
                                c.passed,
                                c.total_tokens,
                                c.retries,
                                c.worktree_path,
                                crown
                            );
                        }
                        print_human_receipt(&outcome.winner_receipt);
                    }
                }
                if outcome.winner_receipt.exit_code != 0 {
                    std::process::exit(outcome.winner_receipt.exit_code);
                }
            }
        },

        Commands::Worktree { action } => match action {
            WorktreeAction::List => {
                for wt in worktrees.list_active_worktrees()? {
                    println!("{wt}");
                }
            }
            WorktreeAction::Diff { session, agent } => {
                let handle = WorktreeHandle {
                    branch: format!("chamfer/{session}/{agent}"),
                    path: worktrees.worktrees_base().join(&session).join(&agent),
                    base_commit: worktrees.head_commit_sha()?,
                    session_id: session,
                    agent_id: agent,
                };
                let d = worktrees.diff_worktree(&handle)?;
                println!("{}", d.unified_diff);
            }
            WorktreeAction::Apply { session, agent } => {
                let handle = WorktreeHandle {
                    branch: format!("chamfer/{session}/{agent}"),
                    path: worktrees.worktrees_base().join(&session).join(&agent),
                    base_commit: worktrees.head_commit_sha()?,
                    session_id: session,
                    agent_id: agent,
                };
                let files = worktrees.apply_worktree_to_repo(&handle)?;
                println!("Applied {} file(s): {}", files.len(), files.join(", "));
            }
            WorktreeAction::Clean => {
                for path_str in worktrees.list_active_worktrees()? {
                    let h = WorktreeHandle {
                        session_id: String::new(),
                        agent_id: String::new(),
                        branch: String::new(),
                        path: PathBuf::from(&path_str),
                        base_commit: String::new(),
                    };
                    worktrees.remove_worktree(&h, false)?;
                    println!("Removed {path_str}");
                }
            }
        },

        Commands::Dream { action } => match action {
            DreamAction::Run {
                model,
                budget_tokens,
                no_rem_replay,
                output,
            } => {
                let llm = router.resolve(&model)?;
                let report = run_dream_cycle(
                    &worktrees,
                    ledger,
                    Arc::new(NativeOsSandbox::new()),
                    &pricing,
                    llm,
                    &DreamConfig {
                        dreamer_model: model,
                        max_rule_tokens_per_scope: budget_tokens,
                        enable_rem_sandbox_replay: !no_rem_replay,
                        max_rem_replays_per_cycle: 2,
                        enable_pass4_lora_consolidation: true,
                    },
                )
                .await?;
                if output == OutputFormat::Human {
                    println!(
                        "Dream Cycle Complete: processed={} episodes | rules_upserted={} | evicted={} | priors_tuned={} | rem_replays={} | est_token_delta={}",
                        report.episodes_processed,
                        report.rules_upserted,
                        report.rules_evicted_for_budget,
                        report.repomap_priors_updated,
                        report.rem_replays_attempted,
                        report.estimated_future_token_delta
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                }
            }
            DreamAction::Daemon {
                model,
                interval_secs,
            } => {
                let exe = std::env::current_exe()?;
                let dreamd = exe.with_file_name("chamfer-dreamd");
                let child = std::process::Command::new(&dreamd)
                    .args([
                        "--repo",
                        &worktrees.repo_root().to_string_lossy(),
                        "--model",
                        &model,
                        "--interval-secs",
                        &interval_secs.to_string(),
                    ])
                    .spawn()
                    .with_context(|| {
                        format!("failed launching background daemon {}", dreamd.display())
                    })?;
                println!("Launched background chamfer-dreamd (PID {})", child.id());
            }
            DreamAction::Rules => {
                let rules = ledger.list_active_dream_rules()?;
                if rules.is_empty() {
                    println!("No active Dream micro-rules.");
                }
                for r in rules {
                    println!(
                        "[{}] scope={} ({} tok, matches={}, util={:.2}): {}",
                        r.id,
                        r.scope_glob,
                        r.token_count,
                        r.match_count,
                        r.utility_score,
                        r.rule_text
                    );
                }
            }
            DreamAction::Log { limit } => {
                for j in ledger.list_dream_journal(limit)? {
                    println!(
                        "[{}] pass={} reverted={} delta={} tok | {} ({})",
                        j.id, j.pass_name, j.reverted, j.token_delta_est, j.summary, j.created_at
                    );
                }
            }
            DreamAction::Revert { journal_id } => {
                if ledger.revert_dream_journal(&journal_id)? {
                    println!("Reverted Dream Journal entry {journal_id}");
                } else {
                    println!("Entry {journal_id} not found or already reverted");
                }
            }
            DreamAction::RecordFeedback {
                episode_id,
                session,
                agent,
                files,
            } => {
                let handle = WorktreeHandle {
                    branch: format!("chamfer/{session}/{agent}"),
                    path: worktrees.worktrees_base().join(&session).join(&agent),
                    base_commit: worktrees.head_commit_sha()?,
                    session_id: session,
                    agent_id: agent,
                };
                if let Some(diff) = worktrees.compute_human_correction_diff(&handle, &files)? {
                    ledger.record_user_correction(&episode_id, &diff)?;
                    println!(
                        "Recorded human correction diff ({} bytes) for Dream NREM consolidation.",
                        diff.len()
                    );
                } else {
                    println!("No divergence between agent worktree and user working files.");
                }
            }
            DreamAction::Scorecard { output } => {
                let _ = worktrees.capture_implicit_human_corrections(&ledger);
                let sc = ledger.compute_dream_scorecard(Some(worktrees.repo_root()))?;
                if output == OutputFormat::Human {
                    println!(
                        "=== Chamfer Repo Intelligence Scorecard ===\nEpisodes: {} | Pass@1: {:.1}% -> {:.1}% | Avg Retries: {:.2} -> {:.2} | Human Edits Captured: {} | Cloud-$ Saved: ${:.2}\nActive Rules: {}/{} tok ({} shared in .chamfer/rules.toml) | Active LoRA Adapter: {}",
                        sc.total_episodes,
                        sc.early_first_shot_pct,
                        sc.recent_first_shot_pct,
                        sc.early_avg_retries,
                        sc.recent_avg_retries,
                        sc.human_corrections_captured,
                        sc.cloud_saved_usd,
                        sc.active_rule_tokens,
                        sc.max_rule_tokens,
                        sc.shared_repo_rules_count,
                        sc.active_adapter
                            .as_ref()
                            .map_or("none (standby)", |a| a.adapter_id.as_str())
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&sc)?);
                }
            }
            DreamAction::ExportDataset { out } => {
                let _ = worktrees.capture_implicit_human_corrections(&ledger);
                let (samples, pairs) = export_verifiable_training_dataset(
                    worktrees.repo_root(),
                    &ledger,
                    &out,
                    &[],
                    500,
                )?;
                println!(
                    "Exported {samples} verifiable SEARCH/REPLACE training samples ({pairs} contrastive ORPO pairs) to {}",
                    out.display()
                );
            }
            DreamAction::TrainLora {
                model,
                dataset,
                rank,
                layers,
                iters,
                tier_a_repo,
                alias,
            } => {
                let _ = worktrees.capture_implicit_human_corrections(&ledger);
                let res = run_mlx_lora_post_training_pass(
                    worktrees.repo_root(),
                    &ledger,
                    &model,
                    rank,
                    layers,
                    iters,
                    true,
                    dataset.as_deref(),
                    tier_a_repo.as_deref(),
                    alias.as_deref(),
                )
                .await?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
            DreamAction::FuseAdapter {
                model,
                adapter,
                out,
            } => {
                let res = fuse_text_only_mlx_checkpoint(&model, adapter.as_deref(), &out, false)?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        },

        Commands::Ledger { action } => match action {
            LedgerAction::Stats => {
                let s = ledger.aggregate_stats()?;
                println!("{}", serde_json::to_string_pretty(&s)?);
            }
            LedgerAction::Turns { limit } => {
                for t in ledger.list_recent_turns(limit)? {
                    println!(
                        "{} | {}/{} | stage={} | {} | actual: {} in ({} cached) / {} code / {} think | ${:.5} (${:.5} ref)",
                        t.id,
                        t.provider,
                        t.model,
                        t.stage,
                        t.breakdown.format_compact_bar(),
                        t.usage.input_tokens,
                        t.usage.cached_input_tokens,
                        t.usage.code_output_tokens,
                        t.usage.reasoning_tokens,
                        t.usage.cost_usd,
                        t.usage.cloud_equiv_usd
                    );
                }
            }
            LedgerAction::Inspect { turn_id } => {
                let turns = ledger.list_recent_turns(500)?;
                let turn = turns
                    .into_iter()
                    .find(|t| t.id.starts_with(&turn_id))
                    .with_context(|| format!("turn '{turn_id}' not found"))?;
                let req_wire = ledger
                    .get_wire_blob(&turn.request_sha256)?
                    .unwrap_or_default();
                let resp_wire = ledger
                    .get_wire_blob(&turn.response_sha256)?
                    .unwrap_or_default();
                println!(
                    "=== VERBATIM HTTP REQUEST PAYLOAD (sha256: {}) ===\n{}\n",
                    turn.request_sha256, req_wire
                );
                println!(
                    "=== VERBATIM STREAMED RESPONSE WIRE (sha256: {}) ===\n{}",
                    turn.response_sha256, resp_wire
                );
            }
        },

        Commands::Forge { action } => {
            let forge = detect_remote_forge(worktrees.repo_root()).context(
                "no GitHub/GitLab remote `origin` detected (or configure .chamfer/forges/)",
            )?;
            match action {
                ForgeAction::SolveIssue { id, model, output } => {
                    let issue = forge.fetch_issue_spec(&id).await?;
                    let session_id = format!("issue-{id}");
                    let deps = RuntimeDeps {
                        worktrees,
                        ledger,
                        sandbox: Arc::new(NativeOsSandbox::new()),
                        pricing,
                        bus: CoordinatorBus::new(&session_id, None),
                    };
                    let llm = router.resolve(&model)?;
                    let res = run_single_agent_pipeline(
                        &deps,
                        llm,
                        AgentRunRequest {
                            session_id,
                            agent_id: format!("issue-{id}"),
                            role: "Forge Issue Solver".into(),
                            model_spec: model,
                            task_prompt: format!(
                                "ISSUE #{}: {}\n{}",
                                issue.id, issue.title, issue.body
                            ),
                            ..Default::default()
                        },
                    )
                    .await?;
                    emit_receipt(&res.receipt, output)?;
                }
                ForgeAction::Repair {
                    change,
                    model,
                    output,
                } => {
                    let reviews = forge.fetch_review_threads(&change).await?;
                    let ci = forge.fetch_ci_failures(&change).await?;
                    let mut files = Vec::new();
                    let mut prompt = format!("Resolve PR/MR #{change} feedback:\n");
                    for r in &reviews {
                        if !r.file_path.is_empty() && !files.contains(&r.file_path) {
                            files.push(r.file_path.clone());
                        }
                        prompt.push_str(&format!(
                            "- {}:{:?} (@{}): {}\n",
                            r.file_path, r.line, r.reviewer, r.comment
                        ));
                    }
                    for fail in &ci {
                        prompt.push_str(&format!("- CI FAILURE: {fail}\n"));
                    }
                    let session_id = format!("repair-{change}");
                    let deps = RuntimeDeps {
                        worktrees,
                        ledger,
                        sandbox: Arc::new(NativeOsSandbox::new()),
                        pricing,
                        bus: CoordinatorBus::new(&session_id, None),
                    };
                    let llm = router.resolve(&model)?;
                    let res = run_single_agent_pipeline(
                        &deps,
                        llm,
                        AgentRunRequest {
                            session_id,
                            agent_id: format!("pr-{change}"),
                            role: "Forge PR Repair".into(),
                            model_spec: model,
                            task_prompt: prompt,
                            explicit_files: files,
                            ..Default::default()
                        },
                    )
                    .await?;
                    emit_receipt(&res.receipt, output)?;
                }
                ForgeAction::Pr {
                    branch,
                    base,
                    title,
                    body,
                    draft,
                } => {
                    let recent = ledger.list_recent_turns(1)?;
                    let (model_label, usage) = recent
                        .first()
                        .map(|t| (format!("{}/{}", t.provider, t.model), t.usage.clone()))
                        .unwrap_or_else(|| ("chamfer".into(), Default::default()));
                    let receipt_md =
                        format_token_receipt_markdown(&model_label, &usage, &Default::default());
                    let pr = forge
                        .upsert_change_request(&ChangeRequestPayload {
                            source_branch: branch,
                            target_branch: base,
                            title,
                            summary_body: body,
                            token_receipt_markdown: receipt_md,
                            draft,
                        })
                        .await?;
                    println!("Published {} #{}: {}", pr.provider, pr.id, pr.url);
                }
            }
        }
        Commands::Migrate {
            id,
            source_dir,
            targets,
            source_lang,
            target_lang,
            forbid_unsafe,
            locked_tests,
            intermediate_verify_cmd,
            final_verify_cmd,
            model,
            max_retries,
            output,
        } => {
            let steps = auto_discover_migration_steps(
                worktrees.repo_root(),
                &source_dir,
                &targets,
                &source_lang,
            )?;
            let plan = MigrationPlan {
                migration_id: id.clone(),
                source_language: source_lang,
                target_language: target_lang,
                forbid_unsafe,
                locked_test_files: locked_tests,
                intermediate_verify_cmd: if intermediate_verify_cmd.trim().is_empty() {
                    None
                } else {
                    Some(intermediate_verify_cmd)
                },
                final_verify_cmd,
                steps,
            };
            let deps = RuntimeDeps {
                worktrees,
                ledger,
                sandbox: Arc::new(NativeOsSandbox::new()),
                pricing,
                bus: CoordinatorBus::new(&id, None),
            };
            let outcome =
                run_checkpointed_migration(&deps, &router, plan, &model, max_retries).await?;
            match output {
                OutputFormat::Json | OutputFormat::Ndjson => {
                    println!("{}", serde_json::to_string_pretty(&outcome)?);
                }
                OutputFormat::Human => {
                    println!(
                        "Migration [{}] status={} | modules={}/{} | unsafe_found={} | peak_step_in={} tok | total_tok={}",
                        outcome.migration_id,
                        outcome.status,
                        outcome.modules_completed,
                        outcome.modules_total,
                        outcome.unsafe_blocks_found,
                        outcome.peak_single_step_input_tokens,
                        outcome.cumulative_tokens.total_tokens()
                    );
                }
            }
            if outcome.status != "passed" {
                std::process::exit(1);
            }
        }
        _ => {}
    }

    Ok(())
}

fn emit_receipt(receipt: &chamfer_core::ExecutionReceipt, fmt: OutputFormat) -> Result<()> {
    match fmt {
        OutputFormat::Json => println!("{}", serde_json::to_string_pretty(receipt)?),
        OutputFormat::Ndjson => println!("{}", serde_json::to_string(receipt)?),
        OutputFormat::Human => print_human_receipt(receipt),
    }
    Ok(())
}

fn print_human_receipt(r: &chamfer_core::ExecutionReceipt) {
    let use_color = std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    let (c_reset, c_cyan, c_green, c_red, c_amber, c_dim, c_bold) = if use_color {
        (
            "\x1b[0m", "\x1b[36m", "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[1m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let status_upper = r.status.to_uppercase();
    let status_col = if r.exit_code == 0 { c_green } else { c_red };
    let header_plain = format!(
        " CHAMFER RECEIPT · {} · [{}] · {}/{} ",
        r.session_id, status_upper, r.provider, r.model
    );
    let box_width: usize = 84;
    let fill = "─".repeat(box_width.saturating_sub(header_plain.chars().count() + 2));

    println!(
        "\n{c_cyan}╭─{c_reset}{c_bold} CHAMFER RECEIPT{c_reset} · {} · {status_col}{c_bold}[{status_upper}]{c_reset} · {}/{}{c_cyan} {fill}╮{c_reset}",
        r.session_id, r.provider, r.model
    );
    println!(
        "{c_cyan}│{c_reset} {c_bold}Pre-Flight{c_reset} │ {}",
        r.preflight_breakdown.format_compact_bar()
    );
    let kv_pct = if r.tokens.input_tokens > 0 {
        (r.tokens.cached_input_tokens as f64 / r.tokens.input_tokens as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "{c_cyan}│{c_reset} {c_bold}Actual Tok{c_reset} │ {} in ({} cached · {:.0}% KV) │ {} code out │ {} think │ {:.1} tok/s │ Yield: {:.1}%",
        r.tokens.input_tokens,
        r.tokens.cached_input_tokens,
        kv_pct,
        r.tokens.code_output_tokens,
        r.tokens.reasoning_tokens,
        r.tokens.generation_tok_per_sec(),
        r.tokens.code_yield_pct()
    );
    if r.cost_usd == 0.0 && r.cloud_equiv_usd > 0.0 {
        println!(
            "{c_cyan}│{c_reset} {c_bold}Cost      {c_reset} │ {c_green}$0.00000 actual (saved ${:.5} vs cloud reference){c_reset} │ Retries: {}",
            r.cloud_equiv_usd, r.retries_used
        );
    } else {
        println!(
            "{c_cyan}│{c_reset} {c_bold}Cost      {c_reset} │ ${:.5} actual (${:.5} cloud reference equivalent) │ Retries: {}",
            r.cost_usd, r.cloud_equiv_usd, r.retries_used
        );
    }
    let ast_badge = if r.verification.syntax_ok {
        format!("{c_green}✓ AST OK{c_reset}")
    } else {
        format!("{c_red}✗ AST ERR{c_reset}")
    };
    let ut_col = if r.verification.tests_failed == 0 {
        c_green
    } else {
        c_red
    };
    println!(
        "{c_cyan}│{c_reset} {c_bold}Sandbox/UT{c_reset} │ {} │ {ast_badge} │ {ut_col}{} pass, {} fail{c_reset}",
        r.verification.sandbox_backend, r.verification.tests_passed, r.verification.tests_failed
    );
    println!(
        "{c_cyan}│{c_reset} {c_bold}Worktree  {c_reset} │ {c_dim}{} (branch: {}){c_reset}",
        r.worktree_path, r.branch
    );
    if !r.files_changed.is_empty() {
        println!(
            "{c_cyan}│{c_reset} {c_bold}Files     {c_reset} │ {}",
            r.files_changed.join(", ")
        );
    }
    if let Some(ref err) = r.verification.distilled_failure {
        println!(
            "{c_cyan}│{c_reset} {c_amber}{c_bold}Failure   {c_reset} │ {}",
            err.replace('\n', &format!("\n{c_cyan}│{c_reset}              "))
        );
    }
    println!("{c_cyan}╰{}╯{c_reset}", "─".repeat(box_width - 2));

    if !r.diff_unified.is_empty() {
        for line in r.diff_unified.lines() {
            if use_color {
                if line.starts_with("+++") || line.starts_with("---") {
                    println!("{c_bold}{line}{c_reset}");
                } else if line.starts_with("@@") {
                    println!("{c_cyan}{line}{c_reset}");
                } else if line.starts_with('+') {
                    println!("{c_green}{line}{c_reset}");
                } else if line.starts_with('-') {
                    println!("{c_red}{line}{c_reset}");
                } else {
                    println!("{line}");
                }
            } else {
                println!("{line}");
            }
        }
    }
}

fn resolve_model_or_cascade(
    router: &ProviderRouter,
    model_arg: &str,
    explicit_cascade: &[String],
) -> Result<(
    String,
    Arc<dyn chamfer_core::LlmProvider>,
    Vec<chamfer_swarm::CascadeTier>,
)> {
    let specs: Vec<String> = if !explicit_cascade.is_empty() {
        explicit_cascade
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        model_arg
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    let primary = specs
        .first()
        .cloned()
        .unwrap_or_else(|| model_arg.to_string());
    let primary_llm = router.resolve(&primary)?;
    let mut chain = Vec::new();
    if specs.len() > 1 {
        for sp in &specs {
            chain.push(chamfer_swarm::CascadeTier {
                model_spec: sp.clone(),
                provider: router.resolve(sp)?,
            });
        }
    }
    Ok((primary, primary_llm, chain))
}

fn record_latest_episode_apply_and_negative_hunks(
    ledger: &LedgerStore,
    repo_root: &Path,
    applied_files: &[String],
    rejected_diff_opt: Option<&str>,
) {
    let Ok(episodes) = ledger.list_all_episodes(500) else {
        return;
    };
    let Some(latest_ep) = episodes.last() else {
        return;
    };
    let mut snapshots = Vec::new();
    for rel in applied_files {
        if let Ok(content) = std::fs::read_to_string(repo_root.join(rel)) {
            snapshots.push((rel.clone(), content));
        }
    }
    if !snapshots.is_empty() {
        let _ = ledger.record_applied_episode_snapshot(&latest_ep.id, &snapshots);
    }
    if let Some(neg_diff) = rejected_diff_opt
        && !neg_diff.trim().is_empty()
    {
        let _ = ledger.record_user_correction(&latest_ep.id, neg_diff);
    }
}

async fn ensure_vllm_serving_with_active_lora<F>(
    vllm_mgr: &VllmMlxManager,
    ledger: &LedgerStore,
    primary_model: &str,
    cascade_chain: &[chamfer_swarm::CascadeTier],
    detach_daemon: bool,
    pricing: &PricingRegistry,
    on_progress: F,
) -> Result<()>
where
    F: FnMut(&str),
{
    let vllm_cascade: Vec<String> = cascade_chain
        .iter()
        .filter(|c| is_vllm_model_spec(&c.model_spec))
        .map(|c| c.model_spec.clone())
        .collect();
    if vllm_cascade.len() >= 2 {
        vllm_mgr
            .ensure_cascade_serving_with_progress(
                &vllm_cascade,
                detach_daemon,
                pricing,
                on_progress,
            )
            .await?;
        return Ok(());
    }

    let clean_hf = normalize_hf_model_id(primary_model);
    if let Ok(Some(active_ad)) = ledger.get_active_learned_adapter(Some(&clean_hf))
        && let Some(ref fused_str) = active_ad.fused_cache_dir
    {
        let fused_path = PathBuf::from(fused_str);
        if fused_path.join("config.json").is_file() {
            vllm_mgr
                .ensure_serving_fused_dir(&fused_path, &clean_hf, detach_daemon, pricing)
                .await?;
            return Ok(());
        }
    }

    if should_use_auto_speculative_gemm(&clean_hf, false) {
        vllm_mgr
            .ensure_speculative_serving_with_progress(
                &clean_hf,
                None,
                detach_daemon,
                pricing,
                on_progress,
            )
            .await?;
    } else {
        vllm_mgr
            .ensure_serving_with_progress(&clean_hf, detach_daemon, pricing, on_progress)
            .await?;
    }
    Ok(())
}

fn cmd_setup(disable_embedding: bool) -> Result<()> {
    let hw = probe_hardware();
    let rec = recommend_local_config(&hw);
    let enable_emb = if disable_embedding {
        false
    } else {
        rec.enable_vllm_embedding
    };
    let mut cfg = UserChamferConfig::load();
    cfg.default_model = Some(rec.primary_model.clone());
    cfg.cascade = rec.cascade.clone();
    cfg.default_num_ctx = Some(rec.default_num_ctx);
    cfg.speculative = Some(rec.speculative_gemm);
    cfg.enable_vllm_embedding = Some(enable_emb);
    cfg.vllm_embedding_model = Some(DEFAULT_VLLM_EMBEDDING_MODEL.to_string());
    let saved_path = cfg.save()?;

    println!("=== Chamfer Hardware Auto-Profiler & Local AI Setup ===");
    println!(
        "  Host:       {} ({}/{}, {} cores, {:.1} GB RAM)",
        hw.cpu_brand, hw.os, hw.arch, hw.physical_cores, hw.total_ram_gb
    );
    println!(
        "  Tier:       {} (accelerator={}, budget={:.1} GB)",
        hw.tier.label(),
        hw.gpu_backend,
        hw.vram_or_metal_budget_gb
    );
    println!("  Engine:     {}", rec.engine);
    println!(
        "  Model:      {}{}",
        rec.primary_model,
        if rec.speculative_gemm {
            " (2× Lossless Speculative GEMM enabled)"
        } else {
            ""
        }
    );
    if let Some(ref casc) = rec.cascade {
        println!("  Cascade:    {}", casc.join(" -> "));
    }
    println!(
        "  KV & Ctx:   num_ctx={} · kv_bits={} · prefix_cache={} MB · max_seqs={}",
        rec.default_num_ctx, rec.kv_cache_bits, rec.cache_memory_mb, rec.max_num_seqs
    );
    println!(
        "  Embedder:   {} ({})",
        if enable_emb { "ENABLED" } else { "DISABLED" },
        DEFAULT_VLLM_EMBEDDING_MODEL
    );
    println!("  Saved:      {}", saved_path.display());
    Ok(())
}

async fn cmd_doctor(
    repo_dir: &Path,
    emb_override: Option<bool>,
    offline_active: bool,
    output: OutputFormat,
) -> Result<()> {
    let hw = probe_hardware();
    let rec = recommend_local_config(&hw);
    let emb_enabled = should_enable_vllm_embedding(emb_override, &hw);
    let vllm_mgr = VllmMlxManager::default().with_embedding_override(emb_override);
    let vllm_status = vllm_mgr.status().await;
    let mlx_py = find_mlx_python_binary();

    let sandbox = NativeOsSandbox::new();
    let sb_name = sandbox.backend_name().to_string();

    let scorecard_opt = WorktreeManager::discover(repo_dir, None)
        .ok()
        .and_then(|wm| {
            LedgerStore::open_in_repo(wm.repo_root())
                .ok()
                .and_then(|l| l.compute_dream_scorecard(Some(wm.repo_root())).ok())
        });

    let report_json = serde_json::json!({
        "hardware": hw,
        "recommended": rec,
        "airgapped_offline": offline_active,
        "vllm_embedding_enabled": emb_enabled,
        "vllm_embedding_model": vllm_mgr.embedding_model_id(),
        "vllm_status": vllm_status,
        "mlx_lora_python": mlx_py,
        "sandbox_backend": sb_name,
        "dream_scorecard": scorecard_opt,
    });

    if output != OutputFormat::Human {
        println!("{}", serde_json::to_string_pretty(&report_json)?);
        return Ok(());
    }

    println!("=== Chamfer Doctor (6-Point Local AI Health Scorecard) ===");
    println!(
        "  [1/6] Hardware:       {} · {:.1} GB RAM · {}",
        hw.cpu_brand,
        hw.total_ram_gb,
        hw.tier.label()
    );
    println!(
        "  [2/6] Local Engines:  vllm-mlx={} (running={}) · ollama={} · llama-server={}",
        hw.has_vllm_mlx, vllm_status.running, hw.has_ollama, hw.has_llama_server
    );
    println!(
        "  [3/6] Co-Embedder:    {} ({} — disable with `--no-embedding-model` or `CHAMFER_VLLM_EMBEDDING=0`)",
        if emb_enabled {
            "ENABLED (default)"
        } else {
            "DISABLED"
        },
        vllm_mgr.embedding_model_id()
    );
    println!(
        "  [4/6] Kernel Sandbox: {} · Air-Gapped Lock: {}",
        sb_name,
        if offline_active {
            "ACTIVE (--offline)"
        } else {
            "off"
        }
    );
    println!(
        "  [5/6] MLX LoRA Stack: {}",
        mlx_py
            .as_ref()
            .map_or("not found".into(), |p| format!("READY ({})", p.display()))
    );
    if let Some(sc) = scorecard_opt {
        println!(
            "  [6/6] Repo Ledger:    {} episodes · {}/{} tok Dream rules · Cloud-$ saved: ${:.2} · Active LoRA: {}",
            sc.total_episodes,
            sc.active_rule_tokens,
            sc.max_rule_tokens,
            sc.cloud_saved_usd,
            sc.active_adapter
                .as_ref()
                .map_or("standby", |a| a.adapter_id.as_str())
        );
    } else {
        println!("  [6/6] Repo Ledger:    (not initialized in current folder yet)");
    }
    Ok(())
}

fn run_deterministic_diff_guard(repo_root: &Path, staged: bool) -> String {
    let mut args = vec!["diff", "--unified=1"];
    if staged {
        args.push("--cached");
    }
    let Ok(out) = std::process::Command::new("git")
        .args(&args)
        .current_dir(repo_root)
        .output()
    else {
        return "Review: failed running `git diff`".into();
    };
    let diff = String::from_utf8_lossy(&out.stdout);
    if diff.trim().is_empty() {
        return format!(
            "Review ({}): clean — 0 modified hunks.",
            if staged { "staged" } else { "working tree" }
        );
    }
    let mut warnings = Vec::new();
    let mut cur_file = String::new();
    for line in diff.lines() {
        if let Some(p) = line.strip_prefix("+++ b/") {
            cur_file = p.to_string();
            continue;
        }
        if let Some(added) = line.strip_prefix('+') {
            let tr = added.trim();
            if (tr.contains("AIza") || tr.contains("sk-proj-") || tr.contains("ghp_"))
                && !cur_file.contains("test")
            {
                warnings.push(format!(
                    "[SECRET?] {cur_file}: potential credential literal"
                ));
            }
            if cur_file.ends_with(".rs") && !cur_file.contains("test") {
                if tr.contains("unsafe {") || tr.starts_with("unsafe ") {
                    warnings.push(format!("[UNSAFE] {cur_file}: added `unsafe` block"));
                }
                if tr.contains("todo!(") || tr.contains("unimplemented!(") {
                    warnings.push(format!(
                        "[STUB] {cur_file}: leftover `todo!/unimplemented!`"
                    ));
                }
            }
        }
    }
    if warnings.is_empty() {
        format!(
            "Review ({}): ✓ 0 AST/security/stub hazards across {} diff lines.",
            if staged { "staged" } else { "working tree" },
            diff.lines().count()
        )
    } else {
        warnings.truncate(5);
        format!("Review findings: {}", warnings.join(" | "))
    }
}

async fn cmd_review(
    repo_dir: &Path,
    staged: bool,
    model_opt: Option<String>,
    offline_active: bool,
    emb_override: Option<bool>,
) -> Result<()> {
    let wm = WorktreeManager::discover(repo_dir, None)?;
    let root = wm.repo_root();
    let ast_guard = run_deterministic_diff_guard(root, staged);
    println!("{ast_guard}");

    let mut args = vec!["diff", "--unified=2"];
    if staged {
        args.push("--cached");
    }
    let out = std::process::Command::new("git")
        .args(&args)
        .current_dir(root)
        .output()?;
    let diff = String::from_utf8_lossy(&out.stdout);
    if diff.trim().is_empty() {
        return Ok(());
    }

    let Some(model) = model_opt.or_else(|| UserChamferConfig::load().default_model) else {
        return Ok(());
    };
    let pricing = PricingRegistry::load_with_repo_overrides(Some(root))?;
    let router = ProviderRouter::new(pricing.clone(), None).with_offline(offline_active);
    let ledger = LedgerStore::open_in_repo(root)?;
    let vllm_mgr = VllmMlxManager::default().with_embedding_override(emb_override);
    if is_vllm_model_spec(&model) {
        ensure_vllm_serving_with_active_lora(
            &vllm_mgr,
            &ledger,
            &model,
            &[],
            false,
            &pricing,
            |_| {},
        )
        .await?;
    }
    let llm = router.resolve(&model)?;
    let rules = ledger.list_active_dream_rules().unwrap_or_default();
    let mut rules_txt = String::new();
    for r in rules.iter().take(6) {
        rules_txt.push_str(&format!("- ({}) {}\n", r.scope_glob, r.rule_text));
    }
    let capped_diff: String = diff.chars().take(6000).collect();
    let resp = llm
        .generate(chamfer_core::GenerateRequest {
            model,
            messages: vec![
                chamfer_core::ChatMessage::system(
                    "You are Chamfer's local pre-commit code reviewer. List ONLY concrete bugs, edge-case regressions, or violated repo rules in <= 6 bullet lines, or output `LGTM — no defects found.`",
                ),
                chamfer_core::ChatMessage::user(format!(
                    "REPO_RULES:\n{rules_txt}\nGIT_DIFF:\n{capped_diff}"
                )),
            ],
            temperature: 0.1,
            num_ctx: 8192,
            max_output_tokens: Some(384),
            thinking: ThinkingMode::Off,
            response_format: None,
            tools: None,
        })
        .await;
    vllm_mgr.stop_session_child_on_exit();
    if let Ok(r) = resp {
        println!("\n=== Local AI Review ($0.00) ===\n{}", r.content.trim());
    }
    Ok(())
}

fn launch_unified_macos_app(
    explicit_path: Option<&Path>,
    explicit_mode: Option<&str>,
    fallback_repo: &Path,
) -> Result<()> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (explicit_path, explicit_mode, fallback_repo);
        anyhow::bail!(
            "`chamfer app` launches the native macOS SwiftUI Chamfer.app (macOS 14+ only). Use `chamfer` for the cross-platform TUI."
        );
    }

    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        let mut candidates = vec![
            PathBuf::from("/Applications/Chamfer.app"),
            PathBuf::from(&home).join("Applications/Chamfer.app"),
            PathBuf::from("apps/chamfer-mac/.build/Chamfer.app"),
        ];
        if let Ok(exe) = std::env::current_exe()
            && let Some(root) = exe
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
        {
            candidates.push(root.join("apps/chamfer-mac/.build/Chamfer.app"));
        }

        let app_bundle = candidates.into_iter().find(|p| p.is_dir()).with_context(|| {
            "Chamfer.app not found in /Applications, ~/Applications, or apps/chamfer-mac/.build/Chamfer.app.\nBuild it with: ./scripts/build-chamfer-mac.sh"
        })?;

        let mut open_args: Vec<String> = vec!["-a".into(), app_bundle.display().to_string()];
        let mut pass_args: Vec<String> = Vec::new();
        if let Some(m) = explicit_mode {
            pass_args.push("--mode".into());
            pass_args.push(m.to_string());
        } else if explicit_path.is_some() {
            pass_args.push("--mode".into());
            pass_args.push("coder".into());
        }
        if let Some(p) = explicit_path.or_else(|| {
            if explicit_mode == Some("coder") {
                Some(fallback_repo)
            } else {
                None
            }
        }) {
            let canon = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
            pass_args.push("--repo".into());
            pass_args.push(canon.display().to_string());
        }
        if !pass_args.is_empty() {
            open_args.push("--args".into());
            open_args.extend(pass_args);
        }

        let status = std::process::Command::new("/usr/bin/open")
            .args(&open_args)
            .status()
            .context("failed invoking /usr/bin/open for Chamfer.app")?;
        if !status.success() {
            anyhow::bail!("failed launching {}", app_bundle.display());
        }
        println!("Launched {}", app_bundle.display());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_file_pin_parser_extracts_valid_at_paths_and_leaves_emails_alone() {
        let (clean, pins) =
            parse_inline_file_pins("Refactor @src/client.rs and @pkg/auth.py for admin@corp.com");
        assert_eq!(pins, vec!["src/client.rs", "pkg/auth.py"]);
        assert!(clean.contains("src/client.rs"));
        assert!(clean.contains("admin@corp.com"));
    }
}
