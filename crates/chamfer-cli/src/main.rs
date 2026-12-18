mod eval_proxy;
mod skills;

use anyhow::{Context, Result};
use chamfer_bench::{
    CrustBenchConfig, PolyglotBenchConfig, run_crust_benchmark, run_longitudinal_dream_benchmark,
    run_polyglot_benchmark, run_repomap_slicing_benchmark,
};
use chamfer_context::RepoIndex;
use chamfer_core::{
    ChangeRequestPayload, ChatMessage, ControlCommand, DEFAULT_MAX_DREAM_RULE_TOKENS,
    EditFormatKind, GenerateRequest, LedgerStore, LlmProvider, ModelPickerItem, SandboxBackend,
    SessionEvent, SpecContract, SwarmManifest, ThinkingMode, encode_ndjson,
};
use chamfer_dream::{DreamConfig, run_dream_cycle};
use chamfer_llm::{OllamaProvider, PricingRegistry, ProviderRouter};
use chamfer_sandbox::{ContainerSandbox, NativeOsSandbox};
use chamfer_swarm::{
    AgentRunRequest, CoordinatorBus, MigrationPlan, RuntimeDeps, auto_discover_migration_steps,
    connect_ipc_client, is_folder_inquiry_prompt, run_checkpointed_migration, run_dag_swarm,
    run_race_swarm, run_single_agent_pipeline, run_spec_tdd_pipeline,
};
use chamfer_tui::{MultiWindowApp, run_interactive_tui, spawn_popout_os_window};
use chamfer_vcs::{
    WorktreeHandle, WorktreeManager, detect_remote_forge, format_token_receipt_markdown,
};
use clap::{Parser, Subcommand, ValueEnum};
use eval_proxy::{EvalProxyState, run_eval_proxy_server};
use std::collections::HashSet;
use std::io::Read;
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

    /// Default model or speculative cascade for interactive workspace mode
    #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
    model: String,

    /// Disable automatic apply of verified patches in interactive workspace mode
    #[arg(long)]
    no_auto_apply: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch interactive multi-window TUI workspace on the target folder (default when no subcommand is given)
    #[command(visible_alias = "tui")]
    Ui {
        /// Model or speculative cascade (`ollama/qwen3.5:4b`, `ollama/qwen3.5:4b,ollama/qwen3.5:9b`, `gemini/gemini-flash-lite-latest`, etc.)
        #[arg(short, long, default_value = "ollama/qwen3.5:4b")]
        model: String,
        /// Disable automatic apply of verified patches onto working folder
        #[arg(long)]
        no_auto_apply: bool,
    },

    /// Discover installed local Ollama models (VRAM/MLX/thinking caps) and configured model profiles
    Models,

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
        /// Apply verified worktree patch directly onto main working directory
        #[arg(long)]
        apply: bool,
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

    let Some(command) = cli.command else {
        return cmd_interactive_workspace(&cli.repo, &cli.model, !cli.no_auto_apply).await;
    };

    match command {
        Commands::Ui {
            model,
            no_auto_apply,
        } => cmd_interactive_workspace(&cli.repo, &model, !no_auto_apply).await?,
        Commands::Models => cmd_models(&cli.repo).await?,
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
            let router = ProviderRouter::new(pricing, None);
            let ledger = WorktreeManager::discover(&cli.repo, None)
                .ok()
                .and_then(|m| LedgerStore::open_in_repo(m.repo_root()).ok())
                .map(Arc::new);
            let state = EvalProxyState {
                default_model: model,
                router,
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
                let ds = dataset_dir
                    .unwrap_or_else(|| cli.repo.join("eval/datasets/polyglot-benchmark"));
                let scorecard = run_polyglot_benchmark(&PolyglotBenchConfig {
                    chamfer_repo_root: cli.repo.clone(),
                    dataset_dir: ds,
                    model_spec: model,
                    languages,
                    limit_per_language: limit_per_lang,
                    explicit_exercises: exercises,
                    max_retries,
                })
                .await?;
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
                let ds = dataset_dir.unwrap_or_else(|| cli.repo.join("eval/datasets/CRUST-bench"));
                let scorecard = run_crust_benchmark(&CrustBenchConfig {
                    chamfer_repo_root: cli.repo.clone(),
                    dataset_dir: ds,
                    model_spec: model,
                    projects,
                    limit,
                    max_retries_per_step: max_retries,
                })
                .await?;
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
        other => run_repo_command(&cli.repo, other).await?,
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
) -> Result<()> {
    let worktrees = ensure_interactive_git_repo(repo_dir)?;
    let repo_root = worktrees.repo_root().to_path_buf();
    let ledger = Arc::new(LedgerStore::open_in_repo(&repo_root)?);
    let pricing = PricingRegistry::load_with_repo_overrides(Some(&repo_root))?;
    let router = ProviderRouter::new(pricing.clone(), None);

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
        agent_id: "coordinator".into(),
        role: "Main Coordinator".into(),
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
    let app = MultiWindowApp::new_interactive(
        repo_root.display().to_string(),
        initial_model.to_string(),
        initial_auto_apply,
        Some(sock.clone()),
    );

    // Background interactive supervisor processing prompts, races, applies, and Dream consolidation
    let mut ctrl_rx = bus.subscribe_controls();
    let deps_sup = deps.clone();
    let router_sup = router.clone();
    let sid_sup = session_id.clone();
    let mut active_model = initial_model.to_string();
    let mut auto_apply = initial_auto_apply;
    let mut task_counter = 0u32;
    let mut swarm_worker_counter = 0u32;
    let mut last_agent_id: Option<String> = None;
    let busy_agents: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));

    let supervisor = tokio::spawn(async move {
        while let Ok(cmd) = ctrl_rx.recv().await {
            match cmd {
                ControlCommand::RequestModelsList => {
                    let pricing_c = deps_sup.pricing.clone();
                    let router_c = router_sup.clone();
                    let bus_c = deps_sup.bus.clone();
                    let cur_model = active_model.clone();
                    tokio::spawn(async move {
                        let items = discover_interactive_model_catalog(&router_c, &pricing_c).await;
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
                            deps_sup.bus.publish(SessionEvent::StreamContent {
                                agent_id: "coordinator".into(),
                                delta: format!(
                                    "• [Coordinator] Opened manual task window '{agent_id}' ({active_model})\n"
                                ),
                            });
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "Opened & targeted '{agent_id}' — type your prompt below to work directly in '{agent_id}'"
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
                ControlCommand::ApplyAgentWorktree { agent_id } => {
                    let effective_id = if agent_id == "coordinator" {
                        match last_agent_id.clone() {
                            Some(last) => last,
                            None => {
                                deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: "Click a task window (e.g. task-1) or run a coding task first to apply its patch".into(),
                                });
                                continue;
                            }
                        }
                    } else {
                        agent_id
                    };
                    let wt_path = deps_sup
                        .worktrees
                        .worktrees_base()
                        .join(&sid_sup)
                        .join(&effective_id);
                    if !wt_path.exists() {
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!("Worktree for '{effective_id}' not found on disk"),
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
                    match deps_sup.worktrees.apply_worktree_to_repo(&handle) {
                        Ok(files) if files.is_empty() => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "No modified files to apply from '{effective_id}' (already applied or empty diff)"
                                ),
                            });
                        }
                        Ok(files) => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "Applied {} file(s) from '{effective_id}' onto folder: {}",
                                    files.len(),
                                    files.join(", ")
                                ),
                            });
                        }
                        Err(e) => {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!("Apply failed for '{effective_id}': {e}"),
                            });
                        }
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
                    if let Some(new_m) = trimmed.strip_prefix("/model") {
                        let candidate = new_m.trim();
                        if candidate.is_empty() || candidate == "s" {
                            let pricing_c = deps_sup.pricing.clone();
                            let router_c = router_sup.clone();
                            let bus_c = deps_sup.bus.clone();
                            let cur_model = active_model.clone();
                            tokio::spawn(async move {
                                let items =
                                    discover_interactive_model_catalog(&router_c, &pricing_c).await;
                                bus_c.publish(SessionEvent::ModelsCatalogLoaded {
                                    items,
                                    active_model: cur_model,
                                });
                            });
                            continue;
                        }
                        match resolve_model_or_cascade(&router_sup, candidate, &[]) {
                            Ok(_) => {
                                active_model = candidate.to_string();
                                deps_sup.bus.publish(SessionEvent::WorkspaceConfigUpdated {
                                    model: active_model.clone(),
                                    auto_apply,
                                });
                                deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: format!(
                                        "Active model/cascade switched to '{active_model}'"
                                    ),
                                });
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
                        } else if let Some(ref sel) = target_agent_id
                            && sel != "coordinator"
                        {
                            Some(sel.clone())
                        } else {
                            last_agent_id.clone()
                        };
                        if let Some(aid) = target_agent {
                            deps_sup
                                .bus
                                .apply_control(ControlCommand::ApplyAgentWorktree {
                                    agent_id: aid,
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
                        deps_sup.bus.publish(SessionEvent::StreamContent {
                            agent_id: "coordinator".into(),
                            delta: format!(
                                "• [Coordinator → Race ({})] {race_prompt}\n",
                                contenders.join(" vs ")
                            ),
                        });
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

                    if let Some(swarm_rest) = trimmed.strip_prefix("/swarm") {
                        let swarm_goal = swarm_rest.trim().to_string();
                        if swarm_goal.is_empty() {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: "Usage: /swarm <goal>  (or separate explicit parallel tasks with ';')".into(),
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
                        let explicit_parts: Vec<String> = swarm_goal
                            .split(';')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string)
                            .collect();
                        let base_worker_idx = swarm_worker_counter;
                        swarm_worker_counter += 4;
                        let deps_sw = deps_sup.clone();
                        let sid_sw = sid_sup.clone();
                        let apply_sw = auto_apply;
                        let model_label = active_model.clone();
                        deps_sup.bus.publish(SessionEvent::StatusMessage {
                            message: format!(
                                "Coordinator decomposing '/swarm' across parallel worker windows ({model_label})..."
                            ),
                        });
                        tokio::spawn(async move {
                            let subtasks = if explicit_parts.len() >= 2 {
                                explicit_parts
                            } else {
                                decompose_swarm_subtasks(
                                    deps_sw.worktrees.repo_root(),
                                    &primary_model,
                                    llm.clone(),
                                    &swarm_goal,
                                )
                                .await
                            };
                            let mut plan_log = format!(
                                "• [Coordinator Swarm] Dispatching {} parallel worker window(s):\n",
                                subtasks.len()
                            );
                            let mut worker_specs = Vec::new();
                            for (offset, sub) in subtasks.into_iter().take(4).enumerate() {
                                let wid =
                                    format!("worker-{}", base_worker_idx + (offset as u32) + 1);
                                plan_log.push_str(&format!("  - {wid}: {sub}\n"));
                                worker_specs.push((wid, sub));
                            }
                            deps_sw.bus.publish(SessionEvent::StreamContent {
                                agent_id: "coordinator".into(),
                                delta: plan_log,
                            });
                            for (wid, sub) in worker_specs {
                                let (clean_sub, pins) = parse_inline_file_pins(&sub);
                                let deps_w = deps_sw.clone();
                                let llm_w = llm.clone();
                                let sid_w = sid_sw.clone();
                                let p_model = primary_model.clone();
                                let casc = cascade_chain.clone();
                                tokio::spawn(async move {
                                    let req = AgentRunRequest {
                                        session_id: sid_w,
                                        agent_id: wid.clone(),
                                        role: "Swarm Worker".into(),
                                        model_spec: p_model,
                                        cascade_chain: casc,
                                        task_prompt: clean_sub,
                                        explicit_files: pins,
                                        max_input_token_budget: 8192,
                                        max_retries: 1,
                                        verify_enabled: true,
                                        lock_tests: true,
                                        auto_apply_to_main: apply_sw,
                                        ..Default::default()
                                    };
                                    if let Err(e) =
                                        run_single_agent_pipeline(&deps_w, llm_w, req).await
                                    {
                                        deps_w.bus.publish(SessionEvent::StatusMessage {
                                            message: format!("Swarm window '{wid}' error: {e}"),
                                        });
                                    }
                                });
                            }
                        });
                        continue;
                    }

                    // Determine whether user explicitly asked for `/new <task>` or targeted `coordinator` vs a specific task window
                    let (force_new_window, raw_body) = match trimmed.strip_prefix("/new ") {
                        Some(rest) if !rest.trim().is_empty() => (true, rest.trim()),
                        _ => (false, trimmed),
                    };

                    let (clean_prompt, pins) = parse_inline_file_pins(raw_body);
                    let probe_req = AgentRunRequest {
                        task_prompt: clean_prompt.clone(),
                        explicit_files: pins.clone(),
                        ..Default::default()
                    };
                    let is_inquiry = is_folder_inquiry_prompt(&probe_req);

                    let selected_target = target_agent_id.unwrap_or_else(|| "coordinator".into());
                    let (exec_agent_id, role_label, reuse_existing_worktree) = if force_new_window {
                        task_counter += 1;
                        let id = format!("task-{task_counter}");
                        last_agent_id = Some(id.clone());
                        deps_sup.bus.publish(SessionEvent::StreamContent {
                            agent_id: "coordinator".into(),
                            delta: format!("• [Coordinator → {id}] Opened & started: {raw_body}\n"),
                        });
                        (id, "Manual Task", false)
                    } else if selected_target == "coordinator" {
                        if is_inquiry {
                            // Read-only folder questions on `coordinator` stream directly inside `coordinator`
                            ("coordinator".to_string(), "Main Coordinator", false)
                        } else {
                            // Coding tasks typed on `coordinator` push to a new child worker window!
                            task_counter += 1;
                            let id = format!("task-{task_counter}");
                            last_agent_id = Some(id.clone());
                            deps_sup.bus.publish(SessionEvent::StreamContent {
                                agent_id: "coordinator".into(),
                                delta: format!(
                                    "• [Coordinator → {id}] Dispatched task: {raw_body}\n"
                                ),
                            });
                            (id, "Worker Task", false)
                        }
                    } else {
                        // Direct input into a clicked / focused task window (`task-1`, `worker-1`, ...)!
                        last_agent_id = Some(selected_target.clone());
                        (selected_target, "Interactive Coder", true)
                    };

                    {
                        let mut guard = busy_agents.lock().unwrap();
                        if !guard.insert(exec_agent_id.clone()) {
                            deps_sup.bus.publish(SessionEvent::StatusMessage {
                                message: format!(
                                    "Window '{exec_agent_id}' is busy running a turn — wait for completion, or click 'coordinator' / '[+ New Task]' to run in parallel"
                                ),
                            });
                            continue;
                        }
                    }

                    let (primary_model, llm, cascade_chain) =
                        match resolve_model_or_cascade(&router_sup, &active_model, &[]) {
                            Ok(r) => r,
                            Err(e) => {
                                busy_agents.lock().unwrap().remove(&exec_agent_id);
                                deps_sup.bus.publish(SessionEvent::StatusMessage {
                                    message: format!("Model error: {e}"),
                                });
                                continue;
                            }
                        };

                    let deps_t = deps_sup.clone();
                    let sid_t = sid_sup.clone();
                    let apply_t = auto_apply;
                    let busy_t = busy_agents.clone();
                    deps_sup.bus.publish(SessionEvent::StatusMessage {
                        message: if exec_agent_id == "coordinator" {
                            format!("Coordinator inspecting workspace ({active_model})...")
                        } else if reuse_existing_worktree {
                            format!(
                                "Sent prompt directly to '{exec_agent_id}' ({active_model}) — reusing '{exec_agent_id}' worktree"
                            )
                        } else {
                            format!(
                                "Coordinator dispatched '{exec_agent_id}' ({active_model}) — click any window to target it directly, or type next task to spawn another"
                            )
                        },
                    });
                    tokio::spawn(async move {
                        let req = AgentRunRequest {
                            session_id: sid_t,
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
                            auto_apply_to_main: apply_t,
                            reuse_existing_worktree,
                            thinking_override: None,
                            ..Default::default()
                        };
                        let run_res = run_single_agent_pipeline(&deps_t, llm, req).await;
                        busy_t.lock().unwrap().remove(&exec_agent_id);
                        match run_res {
                            Ok(res) => {
                                let applied_note = if res.receipt.status == "answered" {
                                    " — scroll with mouse wheel or [j/k]; click any window to target next prompt".into()
                                } else if apply_t && res.receipt.status == "passed" {
                                    format!(
                                        " & applied [{}] to folder",
                                        res.receipt.files_changed.join(", ")
                                    )
                                } else if !res.receipt.files_changed.is_empty() {
                                    " (click window & press [a] or /apply to apply patch)".into()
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
                }
                _ => {}
            }
        }
    });

    let tui_res = run_interactive_tui(app, rx, tx).await;
    bus.apply_control(ControlCommand::AbortSession);
    supervisor.abort();
    let _ = std::fs::remove_file(&sock);
    tui_res
}

async fn decompose_swarm_subtasks(
    repo_root: &Path,
    model_spec: &str,
    llm: Arc<dyn LlmProvider>,
    goal: &str,
) -> Vec<String> {
    let files_summary = RepoIndex::build(repo_root)
        .map(|idx| {
            idx.files
                .keys()
                .take(45)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();

    let req = GenerateRequest {
        model: model_spec.to_string(),
        messages: vec![
            ChatMessage::system(
                "You are Chamfer's Main Coordinator. Split the user's coding goal into 2 or 3 independent, file-scoped parallel subtasks. Output ONLY lines starting with `SUBTASK: <concise coding task mentioning @file if obvious>`.",
            ),
            ChatMessage::user(format!("WORKSPACE_FILES: [{files_summary}]\nGOAL: {goal}")),
        ],
        temperature: 0.1,
        num_ctx: 8192,
        max_output_tokens: Some(256),
        thinking: ThinkingMode::Off,
    };

    if let Ok(resp) = llm.generate(req).await {
        let parsed: Vec<String> = resp
            .content
            .lines()
            .filter_map(|l| {
                let tr = l.trim().trim_start_matches(['-', '*', '•']).trim();
                tr.strip_prefix("SUBTASK:")
                    .or_else(|| tr.strip_prefix("Subtask:"))
                    .map(|s| s.trim().to_string())
            })
            .filter(|s| !s.is_empty())
            .take(3)
            .collect();
        if parsed.len() >= 2 {
            return parsed;
        }
    }
    vec![goal.to_string()]
}

async fn discover_interactive_model_catalog(
    router: &ProviderRouter,
    pricing: &PricingRegistry,
) -> Vec<ModelPickerItem> {
    let mut items = Vec::new();
    let ollama = OllamaProvider::new(None, pricing.clone());
    if let Ok(mut local_models) = ollama.list_models().await {
        let running = ollama.running_models().await.unwrap_or_default();
        // Sort smallest/fastest first so 4B sits right at the top!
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
            let speed_hint = if gb > 0.0 && gb <= 5.0 {
                " · fast"
            } else {
                ""
            };
            items.push(ModelPickerItem {
                spec: spec.clone(),
                detail: format!(
                    "Local Ollama · {:.2} GB · {}{speed_hint} · $0.00{warm}",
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

async fn run_repo_command(repo_dir: &Path, command: Commands) -> Result<()> {
    let worktrees = ensure_interactive_git_repo(repo_dir)?;
    let ledger = Arc::new(LedgerStore::open_in_repo(worktrees.repo_root())?);
    let pricing = PricingRegistry::load_with_repo_overrides(Some(worktrees.repo_root()))?;
    let router = ProviderRouter::new(pricing.clone(), None);

    match command {
        Commands::Run {
            prompt,
            model,
            cascade,
            files,
            tui,
            os_window,
            apply,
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
                let _ = spawn_popout_os_window(&sock, "coder-1");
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
            let (primary_model, llm, cascade_chain) =
                resolve_model_or_cascade(&router, &model, &cascade)?;
            let req = AgentRunRequest {
                session_id: session_id.clone(),
                agent_id: "coder-1".into(),
                role: "Surgical Coder".into(),
                model_spec: primary_model,
                cascade_chain,
                task_prompt: prompt,
                explicit_files: files,
                verify_enabled: !no_verify,
                verify_command_override: verify_cmd,
                max_retries,
                max_input_token_budget: budget,
                thinking_override: Some(if think {
                    ThinkingMode::On
                } else {
                    ThinkingMode::Off
                }),
                auto_apply_to_main: apply,
                ..Default::default()
            };

            if tui {
                let (rx, tx) = connect_ipc_client(&sock).await?;
                let deps_bg = deps.clone();
                let handle =
                    tokio::spawn(
                        async move { run_single_agent_pipeline(&deps_bg, llm, req).await },
                    );
                run_interactive_tui(MultiWindowApp::new(None, Some(sock)), rx, tx).await?;
                let res = handle.await??;
                print_human_receipt(&res.receipt);
            } else {
                let res = run_single_agent_pipeline(&deps, llm, req).await?;
                if let Some(ref answer) = res.response_text {
                    println!("{answer}\n");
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
            let (primary_model, llm, cascade_chain) =
                resolve_model_or_cascade(&router, &model, &cascade)?;
            let res = run_single_agent_pipeline(
                &deps,
                llm,
                AgentRunRequest {
                    session_id,
                    agent_id: "exec-1".into(),
                    role: "Headless Code Engine".into(),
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
                    ..Default::default()
                },
            )
            .await?;

            match output {
                OutputFormat::Json => println!("{}", serde_json::to_string_pretty(&res.receipt)?),
                OutputFormat::Ndjson => println!("{}", serde_json::to_string(&res.receipt)?),
                OutputFormat::Human => print_human_receipt(&res.receipt),
            }
            if res.receipt.exit_code != 0 {
                std::process::exit(res.receipt.exit_code);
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
    println!(
        "\n┌─ CHAMFER RECEIPT [{}] status={} ({}/{}) ─────────────────────────",
        r.session_id,
        r.status.to_uppercase(),
        r.provider,
        r.model
    );
    println!(
        "│ Pre-Flight : {}",
        r.preflight_breakdown.format_compact_bar()
    );
    println!(
        "│ Actual Tok : {} in ({} cached) | {} code out | {} reasoning | {:.1} tok/s | Yield: {:.1}%",
        r.tokens.input_tokens,
        r.tokens.cached_input_tokens,
        r.tokens.code_output_tokens,
        r.tokens.reasoning_tokens,
        r.tokens.generation_tok_per_sec(),
        r.tokens.code_yield_pct()
    );
    println!(
        "│ Cost       : ${:.5} actual (${:.5} cloud reference equivalent) | Retries: {}",
        r.cost_usd, r.cloud_equiv_usd, r.retries_used
    );
    println!(
        "│ Sandbox/UT : backend={} | AST={} | UTs={} pass, {} fail",
        r.verification.sandbox_backend,
        r.verification.syntax_ok,
        r.verification.tests_passed,
        r.verification.tests_failed
    );
    println!("│ Worktree   : {} (branch: {})", r.worktree_path, r.branch);
    if !r.files_changed.is_empty() {
        println!("│ Files      : {}", r.files_changed.join(", "));
    }
    if let Some(ref err) = r.verification.distilled_failure {
        println!("│ Failure    : {}", err.replace('\n', "\n│              "));
    }
    println!("└────────────────────────────────────────────────────────────────────────");
    if !r.diff_unified.is_empty() {
        println!("{}", r.diff_unified);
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
