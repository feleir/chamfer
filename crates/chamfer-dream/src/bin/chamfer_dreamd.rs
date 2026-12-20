use anyhow::Result;
use chamfer_core::{DEFAULT_MAX_DREAM_RULE_TOKENS, LedgerStore};
use chamfer_dream::{DreamConfig, run_dream_cycle};
use chamfer_llm::{PricingRegistry, ProviderRouter};
use chamfer_sandbox::NativeOsSandbox;
use chamfer_vcs::WorktreeManager;
use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Standalone Background Sleep & Self-Improvement Daemon for Chamfer (`chamfer-dreamd`).
#[derive(Debug, Parser)]
#[command(
    name = "chamfer-dreamd",
    version,
    about = "Chamfer background Dreaming & memory consolidation daemon"
)]
struct DreamDaemonArgs {
    /// Repository directory to monitor and consolidate
    #[arg(long, default_value = ".")]
    repo: PathBuf,

    /// Local/cheap model used for NREM consolidation and REM counterfactual replay
    #[arg(long, default_value = "ollama/qwen3.5:4b")]
    model: String,

    /// Hard token ceiling per file scope for injected Dream rules
    #[arg(long, default_value_t = DEFAULT_MAX_DREAM_RULE_TOKENS)]
    max_rule_tokens: u32,

    /// Disable REM sandboxed worktree replay pass
    #[arg(long)]
    no_rem_replay: bool,

    /// Run a single dream consolidation pass and exit (instead of continuous background loop)
    #[arg(long)]
    once: bool,

    /// Disable Pass-4 idle AC-gated MLX LoRA weight consolidation
    #[arg(long)]
    no_lora: bool,

    /// Poll interval in seconds when running as a standing background daemon
    #[arg(long, default_value_t = 120)]
    interval_secs: u64,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args = DreamDaemonArgs::parse();
    let worktrees = WorktreeManager::discover(&args.repo, None)?;
    let ledger = Arc::new(LedgerStore::open_in_repo(worktrees.repo_root())?);
    let pricing = PricingRegistry::load_with_repo_overrides(Some(worktrees.repo_root()))?;
    let router = ProviderRouter::new(pricing.clone(), None);
    let llm = router.resolve(&args.model)?;
    let sandbox = Arc::new(NativeOsSandbox::new());

    let cfg = DreamConfig {
        dreamer_model: args.model,
        max_rule_tokens_per_scope: args.max_rule_tokens,
        enable_rem_sandbox_replay: !args.no_rem_replay,
        max_rem_replays_per_cycle: 2,
        enable_pass4_lora_consolidation: !args.no_lora,
    };

    loop {
        let report = run_dream_cycle(
            &worktrees,
            ledger.clone(),
            sandbox.clone(),
            &pricing,
            llm.clone(),
            &cfg,
        )
        .await?;

        if args.once {
            println!("{}", serde_json::to_string_pretty(&report)?);
            break;
        }

        if report.episodes_processed > 0 {
            tracing::info!(
                episodes = report.episodes_processed,
                rules = report.rules_upserted,
                priors = report.repomap_priors_updated,
                token_delta = report.estimated_future_token_delta,
                "chamfer-dreamd completed consolidation cycle"
            );
        }

        tokio::time::sleep(Duration::from_secs(args.interval_secs)).await;
    }

    Ok(())
}
