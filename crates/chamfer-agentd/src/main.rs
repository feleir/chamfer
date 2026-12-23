use anyhow::{Context, Result};
use chamfer_agentd::{AgentOrchestrator, AppState, DEFAULT_ASSISTANT_MODEL, build_router};
use chamfer_llm::{PricingRegistry, ProviderRouter, VllmMlxManager, probe_hardware};
use chamfer_memory::AgentMemoryStore;
use chamfer_policy::PolicyEngine;
use chamfer_tools::{
    GmailConnector, LocalWorkspaceConnector, SlackConnector, ToolRegistry, write_secret,
};
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "chamfer-agentd",
    version,
    about = "Chamfer Agent — Local-First macOS Personal Assistant Daemon & CLI"
)]
struct Cli {
    /// Model spec (default: `vllm/chamfer-assistant-30b-k64-v1` — auto-downloads from Hugging Face)
    #[arg(long, global = true, default_value = DEFAULT_ASSISTANT_MODEL)]
    model: String,

    /// Force local sandbox demo mode for Gmail & Slack (no tokens required)
    #[arg(long, global = true)]
    demo: bool,

    /// Enforce loopback-only offline lock (no outbound cloud LLM calls)
    #[arg(long, global = true)]
    offline: bool,

    /// Custom SQLite memory path (default: `~/.chamfer/agent/memory.sqlite`)
    #[arg(long, global = true)]
    memory_db: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the local HTTP + SSE daemon for the Chamfer macOS app
    Serve {
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: SocketAddr,
        /// Auto-launch the local Apple Silicon MLX speculative server if not already running
        #[arg(long)]
        auto_start_mlx: bool,
    },
    /// Execute a single personal-assistant goal from the terminal
    Ask {
        prompt: String,
    },
    /// Inspect and configure connectors (Gmail, Slack, MCP, declarative TOML)
    Connectors {
        #[command(subcommand)]
        action: ConnectorCmd,
    },
    /// Inspect, add, or delete persistent semantic user memories
    Memory {
        #[command(subcommand)]
        action: MemoryCmd,
    },
    /// Run or inspect Personal Dreaming (NREM rule distillation + REM ORPO export)
    Dream {
        #[command(subcommand)]
        action: DreamCmd,
    },
    /// Check hardware, local MLX server, connectors, and memory vault health
    Doctor,
}

#[derive(Subcommand)]
enum ConnectorCmd {
    List,
    /// Save an OAuth/Bot token securely into macOS Keychain (never plaintext)
    SetSecret {
        /// Keychain service name (e.g. `chamfer.gmail.token` or `chamfer.slack.token`)
        service: String,
        token: String,
    },
}

#[derive(Subcommand)]
enum MemoryCmd {
    List {
        #[arg(long)]
        domain: Option<String>,
    },
    Add {
        domain: String,
        fact: String,
    },
    Delete {
        id: String,
    },
}

#[derive(Subcommand)]
enum DreamCmd {
    Run,
    Stats,
}

fn default_connectors_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home).join(".config/chamfer/connectors")
}

fn default_notes_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(home).join(".chamfer/agent/notes")
}

fn build_orchestrator(cli: &Cli) -> Result<(Arc<AgentOrchestrator>, PathBuf)> {
    let db_path = cli
        .memory_db
        .clone()
        .unwrap_or_else(AgentMemoryStore::default_path);
    let memory = AgentMemoryStore::open(db_path)?;

    let tools = ToolRegistry::new();
    tools.register(Arc::new(GmailConnector::new(cli.demo)));
    tools.register(Arc::new(SlackConnector::new(cli.demo)));
    tools.register(Arc::new(LocalWorkspaceConnector::new(default_notes_dir())));
    let conn_dir = default_connectors_dir();
    let loaded = tools.load_declarative_dir(&conn_dir);
    if !loaded.is_empty() {
        tracing::info!("Loaded declarative TOML connectors: {:?}", loaded);
    }

    let pricing = PricingRegistry::load_builtin()?;
    let router = ProviderRouter::new(pricing, None).with_offline(cli.offline);
    let llm = router
        .resolve(&cli.model)
        .with_context(|| format!("failed to resolve LLM provider for `{}`", cli.model))?;

    let agent = Arc::new(AgentOrchestrator::new(
        &cli.model,
        llm,
        tools,
        memory,
        PolicyEngine::default(),
    ));
    Ok((agent, conn_dir))
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();
    match &cli.command {
        Commands::Serve {
            bind,
            auto_start_mlx,
        } => {
            if *auto_start_mlx && cli.model.starts_with("vllm/") {
                let (_, model_id) = PricingRegistry::split_model_spec(&cli.model);
                let pricing = PricingRegistry::load_builtin()?;
                let mgr = VllmMlxManager::default();
                let st = mgr.status().await;
                if !st.running {
                    tracing::info!("Auto-starting Apple Silicon MLX server for `{model_id}`...");
                    let _ = mgr
                        .ensure_serving_with_progress(&model_id, true, &pricing, |msg| {
                            tracing::info!("{msg}");
                        })
                        .await;
                }
            }
            let (agent, conn_dir) = build_orchestrator(&cli)?;
            let app = build_router(AppState {
                agent,
                connectors_dir: conn_dir,
            });
            let listener = tokio::net::TcpListener::bind(bind).await?;
            println!(
                "[chamfer-agentd] Listening on http://{bind} (model={}, demo={})",
                cli.model, cli.demo
            );
            axum::serve(listener, app).await?;
        }
        Commands::Ask { prompt } => {
            let (agent, _) = build_orchestrator(&cli)?;
            let goal = agent.run_goal(prompt.clone()).await?;
            println!("{}", serde_json::to_string_pretty(&goal)?);
        }
        Commands::Connectors { action } => match action {
            ConnectorCmd::List => {
                let (agent, _) = build_orchestrator(&cli)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&agent.tools.list_connectors())?
                );
            }
            ConnectorCmd::SetSecret { service, token } => {
                write_secret(service, token)?;
                println!("Saved secret for `{service}` into OS Keychain.");
            }
        },
        Commands::Memory { action } => {
            let db_path = cli
                .memory_db
                .clone()
                .unwrap_or_else(AgentMemoryStore::default_path);
            let mem = AgentMemoryStore::open(db_path)?;
            match action {
                MemoryCmd::List { domain } => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&mem.list_facts(domain.as_deref())?)?
                    );
                }
                MemoryCmd::Add { domain, fact } => {
                    let f = mem.upsert_fact(None, domain, fact, "user_cli", 0.98)?;
                    println!("{}", serde_json::to_string_pretty(&f)?);
                }
                MemoryCmd::Delete { id } => {
                    let ok = mem.delete_fact(id)?;
                    println!("deleted={ok} id={id}");
                }
            }
        }
        Commands::Dream { action } => {
            let (agent, _) = build_orchestrator(&cli)?;
            match action {
                DreamCmd::Run => {
                    let rec = agent.run_dream_pass()?;
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                }
                DreamCmd::Stats => {
                    let st = agent.memory.dream_stats()?;
                    println!("{}", serde_json::to_string_pretty(&st)?);
                }
            }
        }
        Commands::Doctor => {
            let hw = probe_hardware();
            let (agent, conn_dir) = build_orchestrator(&cli)?;
            let dream = agent.memory.dream_stats()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "hardware": hw,
                    "assistant_model": cli.model,
                    "connectors_dir": conn_dir.display().to_string(),
                    "connectors": agent.tools.list_connectors(),
                    "tool_count": agent.tools.all_tools().len(),
                    "dream_stats": dream,
                }))?
            );
        }
    }
    Ok(())
}
