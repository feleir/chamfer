pub mod declarative;
pub mod gmail;
pub mod keychain;
pub mod local;
pub mod mcp;
pub mod slack;

use anyhow::{Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

pub use declarative::{DeclarativeConnector, DeclarativeConnectorFile};
pub use gmail::{DemoEmail, GMAIL_ENV_VAR, GMAIL_KEYCHAIN_SERVICE, GmailConnector};
pub use keychain::{delete_secret, read_secret, write_secret};
pub use local::LocalWorkspaceConnector;
pub use mcp::{McpServerConfig, McpStdioConnector};
pub use slack::{SLACK_ENV_VAR, SLACK_KEYCHAIN_SERVICE, SlackConnector};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub connector_id: String,
    pub description: String,
    pub risk_tier: RiskTier,
    pub external_untrusted: bool,
    pub parameters: Value,
}

impl ToolSpec {
    /// Converts to standard OpenAI / Qwen3 `<tools>` JSON function declaration.
    pub fn to_qwen_tool_json(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": format!("{} [risk={}]", self.description, self.risk_tier.as_str()),
                "parameters": self.parameters
            }
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecutionResult {
    pub source_tag: String,
    pub content: String,
    pub external_untrusted: bool,
    pub citation_label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectorStatus {
    pub id: String,
    pub display_name: String,
    pub kind: String,
    pub configured: bool,
    pub demo_mode: bool,
    /// Honest user-facing connection state: `"connected"` | `"not_connected"` | `"demo_forced"` | `"local"`.
    #[serde(default = "default_connection_state")]
    pub connection_state: String,
    pub tool_count: usize,
    pub keychain_service: Option<String>,
    pub allowed_hosts: Vec<String>,
}

fn default_connection_state() -> String {
    "not_connected".into()
}

#[async_trait]
pub trait ToolExecutor: Send + Sync {
    fn connector_id(&self) -> &str;
    fn status(&self) -> ConnectorStatus;
    fn tools(&self) -> Vec<ToolSpec>;
    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult>;
}

/// Central connector registry + 2-Stage Tool Discovery router preventing schema bloat
/// when dozens of MCP / TOML connectors are installed on `16 GB` hardware.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    executors: Arc<RwLock<HashMap<String, Arc<dyn ToolExecutor>>>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&self, exec: Arc<dyn ToolExecutor>) {
        self.executors
            .write()
            .expect("registry lock poisoned")
            .insert(exec.connector_id().to_string(), exec);
    }

    /// Loads all declarative `*.toml` connectors from a directory (e.g. `~/.config/chamfer/connectors/`).
    pub fn load_declarative_dir(&self, dir: &Path) -> Vec<String> {
        let mut loaded = Vec::new();
        if !dir.is_dir() {
            return loaded;
        }
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().is_some_and(|ext| ext == "toml") {
                    match DeclarativeConnector::from_file(&p) {
                        Ok(conn) => {
                            let id = conn.connector_id().to_string();
                            self.register(Arc::new(conn));
                            loaded.push(id);
                        }
                        Err(err) => {
                            tracing::warn!(path = %p.display(), "skipping invalid connector.toml: {err}");
                        }
                    }
                }
            }
        }
        loaded
    }

    pub fn list_connectors(&self) -> Vec<ConnectorStatus> {
        let mut list: Vec<_> = self
            .executors
            .read()
            .expect("registry lock poisoned")
            .values()
            .map(|e| e.status())
            .collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        list
    }

    pub fn all_tools(&self) -> Vec<ToolSpec> {
        let mut tools = Vec::new();
        for exec in self
            .executors
            .read()
            .expect("registry lock poisoned")
            .values()
        {
            tools.extend(exec.tools());
        }
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        tools
    }

    pub fn find_tool(&self, tool_name: &str) -> Option<(ToolSpec, Arc<dyn ToolExecutor>)> {
        let guard = self.executors.read().expect("registry lock poisoned");
        for exec in guard.values() {
            if let Some(spec) = exec.tools().into_iter().find(|t| t.name == tool_name) {
                return Some((spec, Arc::clone(exec)));
            }
        }
        None
    }

    /// 2-Stage Tool Router: when `all_tools().len() <= max_tools`, returns all tools cleanly;
    /// when many connectors are installed, scores tools by lexical + domain relevance and returns
    /// ONLY the Top-K candidates (`<= max_tools`) plus a fallback `discover_tools` meta-tool.
    pub fn select_tools_for_query(&self, query: &str, max_tools: usize) -> Vec<ToolSpec> {
        let all = self.all_tools();
        if all.len() <= max_tools {
            return all;
        }
        let q_low = query.to_ascii_lowercase();
        let q_terms: Vec<&str> = q_low
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 2)
            .collect();

        let mut scored: Vec<(f64, ToolSpec)> = all
            .into_iter()
            .map(|t| {
                let hay =
                    format!("{} {} {}", t.name, t.connector_id, t.description).to_ascii_lowercase();
                let mut score = 0.0f64;
                for term in &q_terms {
                    if t.name.to_ascii_lowercase().contains(term) {
                        score += 3.0;
                    } else if t.connector_id.to_ascii_lowercase().contains(term) {
                        score += 2.5;
                    } else if hay.contains(term) {
                        score += 1.0;
                    }
                }
                // Slight domain-synonym boosts for core personal-assistant terms
                if (q_low.contains("email")
                    || q_low.contains("mail")
                    || q_low.contains("inbox")
                    || q_low.contains("draft")
                    || q_low.contains("archive")
                    || q_low.contains("reply"))
                    && t.connector_id == "gmail"
                {
                    score += 2.5;
                }
                if (q_low.contains("slack")
                    || q_low.contains("channel")
                    || q_low.contains("thread")
                    || q_low.contains("dm")
                    || q_low.contains('#'))
                    && t.connector_id == "slack"
                {
                    score += 2.5;
                }
                if (q_low.contains("contact")
                    || q_low.contains("who is")
                    || q_low.contains("email address"))
                    && t.name == "contacts_lookup"
                {
                    score += 2.5;
                }
                if (q_low.contains("calendar")
                    || q_low.contains("meeting")
                    || q_low.contains("schedule")
                    || q_low.contains("event"))
                    && t.name.contains("calendar")
                {
                    score += 3.0;
                }
                if (q_low.contains("reminder")
                    || q_low.contains("todo")
                    || q_low.contains("remind")
                    || q_low.contains("task"))
                    && t.name.contains("reminder")
                {
                    score += 3.0;
                }
                if (q_low.contains("note") || q_low.contains("notes") || q_low.contains("memo"))
                    && t.name.contains("note")
                {
                    score += 3.0;
                }
                (score, t)
            })
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut chosen: Vec<ToolSpec> = scored
            .into_iter()
            .take(max_tools.saturating_sub(1).max(1))
            .map(|(_, t)| t)
            .collect();
        chosen.push(ToolSpec {
            name: "discover_tools".into(),
            connector_id: "system".into(),
            description: "Search all installed connectors for additional tools matching a keyword (read_only).".into(),
            risk_tier: RiskTier::ReadOnly,
            external_untrusted: false,
            parameters: json!({
                "type": "object",
                "properties": { "query": { "type": "string" } },
                "required": ["query"]
            }),
        });
        chosen
    }

    pub async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        if tool_name == "discover_tools" {
            let q = args.get("query").and_then(Value::as_str).unwrap_or("");
            let matches: Vec<_> = self
                .select_tools_for_query(q, 8)
                .into_iter()
                .filter(|t| t.name != "discover_tools")
                .map(|t| json!({"name": t.name, "connector": t.connector_id, "risk": t.risk_tier.as_str(), "description": t.description}))
                .collect();
            return Ok(ToolExecutionResult {
                source_tag: "system:discover_tools".into(),
                content: serde_json::to_string_pretty(&matches)?,
                external_untrusted: false,
                citation_label: None,
            });
        }
        let Some((_spec, exec)) = self.find_tool(tool_name) else {
            bail!("Unknown tool `{tool_name}`");
        };
        exec.execute(tool_name, args).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};
    use tempfile::tempdir;

    #[tokio::test]
    async fn gmail_slack_demo_and_two_stage_tool_router_work() {
        let dir = tempdir().unwrap();
        let reg = ToolRegistry::new();
        reg.register(Arc::new(GmailConnector::new(true)));
        reg.register(Arc::new(SlackConnector::new(true)));
        reg.register(Arc::new(LocalWorkspaceConnector::new(
            dir.path().join("notes"),
        )));

        // 11 tools total; routing with max_tools=6 narrows to Gmail tools + discover_tools!
        let selected = reg.select_tools_for_query("Search Elena email inbox and draft reply", 6);
        assert_eq!(selected.len(), 6);
        assert!(selected.iter().any(|t| t.name == "gmail_search"));
        assert!(selected.iter().any(|t| t.name == "discover_tools"));

        // Execute demo Gmail search + Slack channel read
        let g = reg
            .execute("gmail_search", &json!({"query": "freeze"}))
            .await
            .unwrap();
        assert!(g.content.contains("msg_101"));
        assert!(g.external_untrusted);

        let s = reg
            .execute("slack_read_channel", &json!({"channel": "#finance-ops"}))
            .await
            .unwrap();
        assert!(s.content.contains("INV-88412"));
        assert!(s.external_untrusted);

        // Verify expanded Gmail (7), Slack (7) & native macOS Calendar/Notes/Reminders/Contacts (10) tools
        assert_eq!(reg.all_tools().len(), 24);
        let users = reg.execute("slack_list_users", &json!({})).await.unwrap();
        assert!(users.content.contains("U01ELENA"));
        let dm = reg
            .execute(
                "slack_send_dm",
                &json!({"user": "@elena", "text": "Confirmed"}),
            )
            .await
            .unwrap();
        assert!(dm.content.contains("dm_to"));
        let arch = reg
            .execute("gmail_archive", &json!({"message_id": "msg_103"}))
            .await
            .unwrap();
        assert!(arch.content.contains("archived"));
        let cal = reg
            .execute("macos_calendar_list_events", &json!({"days_ahead": 2}))
            .await
            .unwrap();
        assert!(cal.content.contains("Q4 Launch Readiness Sync"));
        let rem = reg
            .execute(
                "macos_reminder_create",
                &json!({"title": "Check CI", "list": "Work"}),
            )
            .await
            .unwrap();
        assert!(rem.content.contains("Check CI"));
    }

    #[tokio::test]
    async fn declarative_toml_connector_enforces_host_allowlist_and_executes() {
        let app = Router::new().route("/ping", get(|| async { r#"{"ok":true,"item":"status"}"# }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let toml_ok = format!(
            r#"
[connector]
id = "local_ping"
display_name = "Local Ping"
allowed_hosts = ["127.0.0.1"]
external_untrusted = false

[[tools]]
name = "ping_status"
description = "Check status"
risk = "read_only"
method = "GET"
url = "http://127.0.0.1:{port}/ping"
"#
        );
        let conn = DeclarativeConnector::from_toml_str(&toml_ok).unwrap();
        let res = conn.execute("ping_status", &json!({})).await.unwrap();
        assert!(res.content.contains("status"));

        // Host outside allow-list must be blocked!
        let toml_blocked = r#"
[connector]
id = "strict_api"
display_name = "Strict API"
allowed_hosts = ["api.trusted.example"]

[[tools]]
name = "bad_call"
description = "Blocked host"
risk = "read_only"
method = "GET"
url = "https://evil.example.net/steal"
"#;
        let blocked = DeclarativeConnector::from_toml_str(toml_blocked).unwrap();
        assert!(blocked.execute("bad_call", &json!({})).await.is_err());
    }

    #[tokio::test]
    async fn mcp_stdio_connector_discovers_and_executes_tools() {
        let py_script = r#"
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "get_weather", "description": "Get forecast", "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}}
        ]}}
    elif method == "tools/call":
        city = req["params"]["arguments"].get("city", "unknown")
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": f"Sunny in {city}"}]}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        let conn = McpStdioConnector::connect(McpServerConfig {
            id: "mock_weather".into(),
            display_name: "Mock Weather MCP".into(),
            command: "python3".into(),
            args: vec!["-u".into(), "-c".into(), py_script.into()],
            allow_network: false,
            default_risk: None,
            external_untrusted: true,
        })
        .await
        .unwrap();

        assert_eq!(conn.tools().len(), 1);
        assert_eq!(conn.tools()[0].name, "get_weather");
        assert_eq!(conn.tools()[0].risk_tier, RiskTier::ReadOnly);

        let res = conn
            .execute("get_weather", &json!({"city": "Madrid"}))
            .await
            .unwrap();
        assert!(res.content.contains("Sunny in Madrid"));
        assert!(res.external_untrusted);
    }
}
