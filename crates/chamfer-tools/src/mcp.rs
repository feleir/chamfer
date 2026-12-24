use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
#[cfg(target_os = "macos")]
use chamfer_policy::generate_connector_seatbelt_profile;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(target_os = "macos")]
use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: String,
    pub display_name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub allow_network: bool,
    #[serde(default)]
    pub default_risk: Option<String>,
    #[serde(default = "default_true")]
    pub external_untrusted: bool,
}

fn default_true() -> bool {
    true
}

/// Standard Model Context Protocol (MCP) stdio JSON-RPC 2.0 connector client,
/// executed inside macOS Seatbelt confinement away from `~/.ssh`, `~/.aws`, and Keychains.
pub struct McpStdioConnector {
    cfg: McpServerConfig,
    discovered: Vec<ToolSpec>,
}

impl McpStdioConnector {
    /// Connects to an MCP stdio server (`initialize` + `tools/list`) to discover tools.
    pub async fn connect(cfg: McpServerConfig) -> Result<Self> {
        let mut child = spawn_confined(&cfg)?;
        let mut stdin = child.stdin.take().context("mcp child stdin missing")?;
        let stdout = child.stdout.take().context("mcp child stdout missing")?;
        let mut reader = BufReader::new(stdout).lines();

        send_jsonrpc(
            &mut stdin,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "chamfer-agentd", "version": "0.7.0" }
                }
            }),
        )
        .await?;
        let _init_resp = read_jsonrpc_for_id(&mut reader, 1).await?;

        send_jsonrpc(
            &mut stdin,
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        )
        .await?;
        send_jsonrpc(
            &mut stdin,
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        )
        .await?;
        let list_resp = read_jsonrpc_for_id(&mut reader, 2).await?;
        let _ = child.kill().await;

        let default_risk = cfg
            .default_risk
            .as_deref()
            .map(RiskTier::parse)
            .unwrap_or(RiskTier::ExternalWrite);

        let mut discovered = Vec::new();
        if let Some(tools) = list_resp
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(|t| t.as_array())
        {
            for t in tools {
                let Some(name) = t.get("name").and_then(|v| v.as_str()) else {
                    continue;
                };
                let desc = t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let schema = t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                let inferred_risk = infer_mcp_tool_risk(name, default_risk);
                discovered.push(ToolSpec {
                    name: name.to_string(),
                    connector_id: cfg.id.clone(),
                    description: desc,
                    risk_tier: inferred_risk,
                    external_untrusted: cfg.external_untrusted,
                    parameters: schema,
                });
            }
        }
        Ok(Self { cfg, discovered })
    }
}

fn infer_mcp_tool_risk(name: &str, fallback: RiskTier) -> RiskTier {
    let low = name.to_ascii_lowercase();
    if low.starts_with("get_")
        || low.starts_with("list_")
        || low.starts_with("read_")
        || low.starts_with("search_")
        || low.starts_with("find_")
        || low.starts_with("fetch_")
    {
        RiskTier::ReadOnly
    } else if low.contains("delete") || low.contains("remove") || low.contains("drop") {
        RiskTier::Destructive
    } else if low.contains("draft") || low.contains("note") {
        RiskTier::LocalWrite
    } else {
        fallback
    }
}

fn spawn_confined(cfg: &McpServerConfig) -> Result<tokio::process::Child> {
    #[cfg(target_os = "macos")]
    {
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()));
        let profile = generate_connector_seatbelt_profile(&home, cfg.allow_network, &[]);
        if PathBuf::from("/usr/bin/sandbox-exec").is_file() {
            let mut cmd = Command::new("/usr/bin/sandbox-exec");
            cmd.arg("-p").arg(profile).arg(&cfg.command).args(&cfg.args);
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            return cmd
                .spawn()
                .with_context(|| format!("failed to spawn Seatbelt-confined MCP `{}`", cfg.id));
        }
    }
    let mut cmd = Command::new(&cfg.command);
    cmd.args(&cfg.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    cmd.spawn()
        .with_context(|| format!("failed to spawn MCP server `{}`", cfg.id))
}

async fn send_jsonrpc(stdin: &mut tokio::process::ChildStdin, msg: Value) -> Result<()> {
    let mut raw = serde_json::to_string(&msg)?;
    raw.push('\n');
    stdin.write_all(raw.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn read_jsonrpc_for_id(
    reader: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    expected_id: u64,
) -> Result<Value> {
    let deadline = tokio::time::Duration::from_secs(15);
    tokio::time::timeout(deadline, async {
        while let Some(line) = reader.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(&line)
                && val.get("id").and_then(|v| v.as_u64()) == Some(expected_id)
            {
                return Ok(val);
            }
        }
        bail!("MCP server closed stdout before replying to id={expected_id}")
    })
    .await
    .context("MCP server response timed out")?
}

#[async_trait]
impl ToolExecutor for McpStdioConnector {
    fn connector_id(&self) -> &str {
        &self.cfg.id
    }

    fn status(&self) -> ConnectorStatus {
        ConnectorStatus {
            id: self.cfg.id.clone(),
            display_name: self.cfg.display_name.clone(),
            kind: "mcp_stdio".into(),
            configured: true,
            demo_mode: false,
            connection_state: "connected".into(),
            tool_count: self.discovered.len(),
            keychain_service: None,
            allowed_hosts: vec![],
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        self.discovered.clone()
    }

    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        let mut child = spawn_confined(&self.cfg)?;
        let mut stdin = child.stdin.take().context("mcp child stdin missing")?;
        let stdout = child.stdout.take().context("mcp child stdout missing")?;
        let mut reader = BufReader::new(stdout).lines();

        send_jsonrpc(
            &mut stdin,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": { "name": "chamfer-agentd", "version": "0.7.0" }
                }
            }),
        )
        .await?;
        let _ = read_jsonrpc_for_id(&mut reader, 1).await?;
        send_jsonrpc(
            &mut stdin,
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": { "name": tool_name, "arguments": args }
            }),
        )
        .await?;
        let resp = read_jsonrpc_for_id(&mut reader, 2).await?;
        let _ = child.kill().await;

        if let Some(err) = resp.get("error") {
            bail!("MCP `{}` error on `{tool_name}`: {err}", self.cfg.id);
        }
        let content_text = resp
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(|c| c.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| resp.get("result").unwrap_or(&resp).to_string());

        Ok(ToolExecutionResult {
            source_tag: format!("mcp:{}:{tool_name}", self.cfg.id),
            content: content_text,
            external_untrusted: self.cfg.external_untrusted,
            citation_label: Some(format!("{} / {tool_name}", self.cfg.display_name)),
        })
    }
}
