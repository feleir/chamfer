use crate::orchestrator::DEFAULT_ASSISTANT_MODEL;
use anyhow::{Context, Result};
use chamfer_policy::PolicyEngine;
use chamfer_tools::McpServerConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Persistent configuration stored at `~/.config/chamfer/agent.toml`.
/// Never stores plaintext OAuth or API secrets — credentials live strictly in OS Keychain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default)]
    pub demo_mode: bool,
    #[serde(default)]
    pub offline: bool,
    #[serde(default = "default_true")]
    pub auto_start_mlx: bool,
    #[serde(default = "default_speculative_mode")]
    pub speculative_mode: String,
    #[serde(default)]
    pub require_approval_for_local_write: bool,
    #[serde(default)]
    pub denied_tools: Vec<String>,
    #[serde(default)]
    pub gmail_oauth_client_id: Option<String>,
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

fn default_model() -> String {
    DEFAULT_ASSISTANT_MODEL.to_string()
}

fn default_bind() -> String {
    "127.0.0.1:7878".to_string()
}

fn default_true() -> bool {
    true
}

fn default_speculative_mode() -> String {
    "suffix".to_string()
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            bind: default_bind(),
            demo_mode: false,
            offline: false,
            auto_start_mlx: true,
            speculative_mode: default_speculative_mode(),
            require_approval_for_local_write: false,
            denied_tools: Vec::new(),
            gmail_oauth_client_id: None,
            mcp_servers: Vec::new(),
        }
    }
}

impl AgentConfig {
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".config/chamfer/agent.toml")
    }

    pub fn default_connectors_dir() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".config/chamfer/connectors")
    }

    pub fn default_notes_dir() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".chamfer/agent/notes")
    }

    pub fn load_or_default(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(raw) => toml::from_str::<Self>(&raw).unwrap_or_else(|err| {
                tracing::warn!(
                    path = %path.display(),
                    "failed parsing agent.toml ({err}); using defaults"
                );
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed creating {}", parent.display()))?;
        }
        let body = toml::to_string_pretty(self).context("failed serializing agent.toml")?;
        std::fs::write(path, body)
            .with_context(|| format!("failed writing {}", path.display()))?;
        Ok(())
    }

    pub fn build_policy(&self) -> PolicyEngine {
        PolicyEngine {
            require_approval_for_local_write: self.require_approval_for_local_write,
            denied_tools: self.denied_tools.iter().cloned().collect::<HashSet<_>>(),
        }
    }
}
