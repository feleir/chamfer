use anyhow::Result;
use chamfer_agentd::{AgentConfig, build_router, build_runtime_state};
use chamfer_llm::{FermionManager, PricingRegistry, VllmMlxManager, probe_hardware};
use chamfer_memory::AgentMemoryStore;
use chamfer_tools::write_secret;
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "chamfer-agentd",
    version,
    about = "Chamfer Agent — Local-First macOS Personal Assistant Daemon & CLI"
)]
struct Cli {
    /// Custom `agent.toml` config path (default: `~/.config/chamfer/agent.toml`)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Override assistant model spec (default from `agent.toml`: `vllm/chamfer-assistant-30b-k64-v1`)
    #[arg(long, global = true)]
    model: Option<String>,

    /// Force local sandbox demo mode for Gmail, Slack & Calendar/Reminders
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
    /// Start the local loopback HTTP + SSE daemon for the native macOS SwiftUI app
    Serve {
        /// Loopback bind address (defaults to `agent.toml` bind `127.0.0.1:7878`)
        #[arg(long)]
        bind: Option<SocketAddr>,
        /// Automatically start `vllm-mlx` with the assistant model if not already serving
        #[arg(long)]
        auto_start_mlx: bool,
    },
    /// Execute a single personal-assistant goal from the CLI and print JSON output
    Ask {
        /// Goal prompt (e.g., "Check CloudHost invoice in Gmail and Slack #finance-ops")
        prompt: String,
    },
    /// Inspect or modify persistent `~/.config/chamfer/agent.toml`
    Config {
        #[command(subcommand)]
        action: ConfigCmd,
    },
    /// Manage connectors and macOS Keychain credentials
    Connectors {
        #[command(subcommand)]
        action: ConnectorCmd,
    },
    /// Inspect, add, or delete entries in the local Memory Vault
    Memory {
        #[command(subcommand)]
        action: MemoryCmd,
    },
    /// Run or inspect Personal Dreaming (NREM rule distillation + REM ORPO export)
    Dream {
        #[command(subcommand)]
        action: DreamCmd,
    },
    /// Print hardware, assistant model, config, connector, and memory diagnostics
    Doctor,
}

#[derive(Subcommand)]
enum ConfigCmd {
    Show,
    Init,
    SetModel { model: String },
}

#[derive(Subcommand)]
enum ConnectorCmd {
    List,
    SetSecret {
        /// Keychain service name (e.g., `chamfer.gmail.token` or `chamfer.slack.token`)
        service: String,
        /// OAuth / Bot token stored directly in OS Keychain (never written to plaintext config)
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
        #[arg(long, default_value = "general")]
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

fn load_effective_config(cli: &Cli) -> (AgentConfig, PathBuf) {
    let cfg_path = cli.config.clone().unwrap_or_else(AgentConfig::default_path);
    let mut cfg = AgentConfig::load_or_default(&cfg_path);
    if let Some(ref m) = cli.model {
        cfg.model = m.clone();
    }
    if cli.demo {
        cfg.demo_mode = true;
    }
    if cli.offline {
        cfg.offline = true;
    }
    (cfg, cfg_path)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();
    let (cfg, cfg_path) = load_effective_config(&cli);

    match &cli.command {
        Commands::Serve {
            bind,
            auto_start_mlx,
        } => {
            let should_auto_mlx = *auto_start_mlx || cfg.auto_start_mlx;
            if should_auto_mlx && cfg.model.starts_with("vllm/") {
                let (_, model_id) = PricingRegistry::split_model_spec(&cfg.model);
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
            } else if should_auto_mlx && cfg.model.starts_with("fermion/") {
                let (_, model_id) = PricingRegistry::split_model_spec(&cfg.model);
                let pricing = PricingRegistry::load_builtin()?;
                let fmgr = FermionManager::default();
                let st = fmgr.status().await;
                if !st.running {
                    tracing::info!("Auto-starting Fermion Metal server for `{model_id}`...");
                    let _ = fmgr
                        .ensure_serving_with_progress(&model_id, true, &pricing, |msg| {
                            tracing::info!("{msg}");
                        })
                        .await;
                }
            }
            let bind_addr: SocketAddr = bind
                .or_else(|| cfg.bind.parse().ok())
                .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 7878)));
            let model_display = cfg.model.clone();
            let demo_display = cfg.demo_mode;
            let state = build_runtime_state(cfg, cfg_path, cli.memory_db.clone()).await?;
            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(bind_addr).await?;
            println!(
                "[chamfer-agentd] Listening on http://{bind_addr} (model={model_display}, demo={demo_display})"
            );
            axum::serve(listener, app).await?;
        }
        Commands::Ask { prompt } => {
            let state = build_runtime_state(cfg, cfg_path, cli.memory_db.clone()).await?;
            let goal = state.agent.run_goal(prompt.clone()).await?;
            println!("{}", serde_json::to_string_pretty(&goal)?);
        }
        Commands::Config { action } => match action {
            ConfigCmd::Show => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "config_path": cfg_path.display().to_string(),
                        "config": cfg
                    }))?
                );
            }
            ConfigCmd::Init => {
                cfg.save(&cfg_path)?;
                println!("Wrote {}", cfg_path.display());
            }
            ConfigCmd::SetModel { model } => {
                let mut updated = cfg.clone();
                updated.model = model.clone();
                updated.save(&cfg_path)?;
                println!("Updated model to `{model}` in {}", cfg_path.display());
            }
        },
        Commands::Connectors { action } => match action {
            ConnectorCmd::List => {
                let state = build_runtime_state(cfg, cfg_path, cli.memory_db.clone()).await?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&state.agent.tools.list_connectors())?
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
            let state = build_runtime_state(cfg, cfg_path, cli.memory_db.clone()).await?;
            match action {
                DreamCmd::Run => {
                    let rec = state.agent.run_dream_pass()?;
                    println!("{}", serde_json::to_string_pretty(&rec)?);
                }
                DreamCmd::Stats => {
                    let st = state.agent.memory.dream_stats()?;
                    println!("{}", serde_json::to_string_pretty(&st)?);
                }
            }
        }
        Commands::Doctor => {
            let hw = probe_hardware();
            let state =
                build_runtime_state(cfg.clone(), cfg_path.clone(), cli.memory_db.clone()).await?;
            let dream = state.agent.memory.dream_stats()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "hardware": hw,
                    "config_path": cfg_path.display().to_string(),
                    "config": cfg,
                    "connectors_dir": state.connectors_dir.display().to_string(),
                    "connectors": state.agent.tools.list_connectors(),
                    "tool_count": state.agent.tools.all_tools().len(),
                    "dream_stats": dream,
                }))?
            );
        }
    }
    Ok(())
}
