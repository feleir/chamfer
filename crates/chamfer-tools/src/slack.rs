use crate::keychain::read_secret;
use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const SLACK_KEYCHAIN_SERVICE: &str = "chamfer.slack.token";
pub const SLACK_ENV_VAR: &str = "CHAMFER_SLACK_TOKEN";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSlackMessage {
    pub user: String,
    pub ts: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSlackUser {
    pub id: String,
    pub handle: String,
    pub real_name: String,
    pub email: String,
}

#[derive(Debug, Default)]
struct DemoSlackWorkspace {
    channels: BTreeMap<String, Vec<DemoSlackMessage>>,
    users: Vec<DemoSlackUser>,
    posted: Vec<Value>,
}

/// Slack connector supporting real Slack Web API (`search.messages`, `conversations.history`,
/// `conversations.list`, `users.list`, `conversations.open`, `chat.postMessage`) via macOS
/// Keychain / env token, plus deterministic local sandbox mode when unconfigured or `demo_mode = true`.
pub struct SlackConnector {
    demo_mode: Arc<AtomicBool>,
    base_url: String,
    client: reqwest::Client,
    demo: Arc<Mutex<DemoSlackWorkspace>>,
}

impl SlackConnector {
    pub fn new(force_demo: bool) -> Self {
        let mut ws = DemoSlackWorkspace {
            users: vec![
                DemoSlackUser {
                    id: "U01ELENA".into(),
                    handle: "@elena".into(),
                    real_name: "Elena Vance".into(),
                    email: "elena.vance@acme.io".into(),
                },
                DemoSlackUser {
                    id: "U02MCHEN".into(),
                    handle: "@mchen".into(),
                    real_name: "Marcus Chen".into(),
                    email: "marcus.chen@acme.io".into(),
                },
            ],
            ..Default::default()
        };
        ws.channels.insert(
            "#eng-release".into(),
            vec![
                DemoSlackMessage {
                    user: "@mchen".into(),
                    ts: "1734862500.000100".into(),
                    text: "Staging latency regressed to 420ms after build #914; reverting cache PR #488 fixed it back to 95ms.".into(),
                },
                DemoSlackMessage {
                    user: "@elena".into(),
                    ts: "1734865320.000200".into(),
                    text: "Confirmed: Jan 6 freeze still holds as long as PR #488 stays reverted until v2.4.".into(),
                },
            ],
        );
        ws.channels.insert(
            "#finance-ops".into(),
            vec![DemoSlackMessage {
                user: "@mchen".into(),
                ts: "1734877800.000300".into(),
                text: "Heads up: CloudHost invoice #INV-88412 ($4,210) is already approved in Netsuite, no duplicate payment needed.".into(),
            }],
        );
        Self {
            demo_mode: Arc::new(AtomicBool::new(force_demo)),
            base_url: "https://slack.com/api".into(),
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(20))
                .build()
                .expect("reqwest client"),
            demo: Arc::new(Mutex::new(ws)),
        }
    }

    pub fn set_demo_mode(&self, demo: bool) {
        self.demo_mode.store(demo, Ordering::Relaxed);
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn posted_demo_messages(&self) -> Vec<Value> {
        self.demo
            .lock()
            .expect("demo slack poisoned")
            .posted
            .clone()
    }

    fn live_token(&self) -> Option<String> {
        if self.demo_mode.load(Ordering::Relaxed) {
            return None;
        }
        read_secret(Some(SLACK_ENV_VAR), SLACK_KEYCHAIN_SERVICE)
    }
}

#[async_trait]
impl ToolExecutor for SlackConnector {
    fn connector_id(&self) -> &str {
        "slack"
    }

    fn status(&self) -> ConnectorStatus {
        let forced_demo = self.demo_mode.load(Ordering::Relaxed);
        let has_live =
            !forced_demo && read_secret(Some(SLACK_ENV_VAR), SLACK_KEYCHAIN_SERVICE).is_some();
        let connection_state = if forced_demo {
            "demo_forced"
        } else if has_live {
            "connected"
        } else {
            "not_connected"
        };
        ConnectorStatus {
            id: "slack".into(),
            display_name: "Slack".into(),
            kind: "builtin_slack".into(),
            configured: has_live,
            demo_mode: forced_demo,
            connection_state: connection_state.into(),
            tool_count: 7,
            keychain_service: Some(SLACK_KEYCHAIN_SERVICE.into()),
            allowed_hosts: vec!["slack.com".into()],
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "slack_search".into(),
                connector_id: "slack".into(),
                description: "Search Slack messages across channels by keyword (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: true,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "channel": { "type": "string" }
                    },
                    "required": ["query"]
                }),
            },
            ToolSpec {
                name: "slack_read_channel".into(),
                connector_id: "slack".into(),
                description: "Read recent messages from a Slack channel (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: true,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "channel": { "type": "string", "description": "Channel name (e.g. #eng-release) or ID" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["channel"]
                }),
            },
            ToolSpec {
                name: "slack_list_channels".into(),
                connector_id: "slack".into(),
                description: "List available Slack channels (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({ "type": "object", "properties": {} }),
            },
            ToolSpec {
                name: "slack_list_users".into(),
                connector_id: "slack".into(),
                description: "List Slack workspace members with IDs, handles, and emails (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({ "type": "object", "properties": {} }),
            },
            ToolSpec {
                name: "slack_post_message".into(),
                connector_id: "slack".into(),
                description: "Post a message to a Slack channel (external_write — ALWAYS staged for user approval).".into(),
                risk_tier: RiskTier::ExternalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "channel": { "type": "string" },
                        "text": { "type": "string" }
                    },
                    "required": ["channel", "text"]
                }),
            },
            ToolSpec {
                name: "slack_reply_thread".into(),
                connector_id: "slack".into(),
                description: "Reply inside an existing Slack message thread (external_write — ALWAYS staged for user approval).".into(),
                risk_tier: RiskTier::ExternalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "channel": { "type": "string", "description": "Channel name or ID" },
                        "thread_ts": { "type": "string", "description": "Parent message timestamp (`ts`)" },
                        "text": { "type": "string" }
                    },
                    "required": ["channel", "thread_ts", "text"]
                }),
            },
            ToolSpec {
                name: "slack_send_dm".into(),
                connector_id: "slack".into(),
                description: "Send a direct message to a Slack user by user ID or @handle (external_write — ALWAYS staged for user approval).".into(),
                risk_tier: RiskTier::ExternalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "user": { "type": "string", "description": "Slack user ID (e.g. U01ELENA) or @handle" },
                        "text": { "type": "string" }
                    },
                    "required": ["user", "text"]
                }),
            },
        ]
    }

    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        if let Some(tok) = self.live_token() {
            return self.execute_live(&tok, tool_name, args).await;
        }
        if !self.demo_mode.load(Ordering::Relaxed) {
            return Ok(ToolExecutionResult {
                source_tag: "slack:not_connected".into(),
                content: json!({
                    "error": "not_connected",
                    "message": "Slack is not connected yet. Open Connections in Chamfer to connect a Slack Bot or User token, or turn on Sample Data Mode to try with demo messages."
                })
                .to_string(),
                external_untrusted: false,
                citation_label: None,
            });
        }
        self.execute_demo(tool_name, args)
    }
}

impl SlackConnector {
    fn execute_demo(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        let mut ws = self.demo.lock().expect("demo slack poisoned");
        match tool_name {
            "slack_search" => {
                let q = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let ch_filter = args.get("channel").and_then(Value::as_str).map(|s| {
                    if s.starts_with('#') {
                        s.to_string()
                    } else {
                        format!("#{s}")
                    }
                });
                let terms: Vec<&str> = q
                    .split(|c: char| !c.is_alphanumeric() && c != '#' && c != '.' && c != '-')
                    .filter(|t| t.len() >= 2)
                    .collect();
                let mut hits = Vec::new();
                for (ch, msgs) in &ws.channels {
                    if let Some(ref cf) = ch_filter
                        && !ch.eq_ignore_ascii_case(cf)
                    {
                        continue;
                    }
                    for m in msgs {
                        let hay = format!("{} {} {}", ch, m.user, m.text).to_ascii_lowercase();
                        if terms.is_empty() || terms.iter().any(|t| hay.contains(t)) {
                            hits.push(
                                json!({"channel": ch, "user": m.user, "ts": m.ts, "text": m.text}),
                            );
                        }
                    }
                }
                Ok(ToolExecutionResult {
                    source_tag: "slack:search".into(),
                    content: serde_json::to_string_pretty(&hits)?,
                    external_untrusted: true,
                    citation_label: Some(format!("Slack search ({} matches)", hits.len())),
                })
            }
            "slack_read_channel" => {
                let raw_ch = args
                    .get("channel")
                    .and_then(Value::as_str)
                    .context("missing channel")?;
                let ch = if raw_ch.starts_with('#') {
                    raw_ch.to_string()
                } else {
                    format!("#{raw_ch}")
                };
                let lim = args.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
                let msgs: Vec<_> = ws
                    .channels
                    .get(&ch)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .rev()
                    .take(lim)
                    .collect();
                Ok(ToolExecutionResult {
                    source_tag: format!("slack:{ch}"),
                    content: serde_json::to_string_pretty(&msgs)?,
                    external_untrusted: true,
                    citation_label: Some(format!("Slack {ch}")),
                })
            }
            "slack_list_channels" => {
                let names: Vec<String> = ws.channels.keys().cloned().collect();
                Ok(ToolExecutionResult {
                    source_tag: "slack:channels".into(),
                    content: serde_json::to_string_pretty(&names)?,
                    external_untrusted: false,
                    citation_label: Some("Slack channel list".into()),
                })
            }
            "slack_list_users" => Ok(ToolExecutionResult {
                source_tag: "slack:users".into(),
                content: serde_json::to_string_pretty(&ws.users)?,
                external_untrusted: false,
                citation_label: Some("Slack workspace members".into()),
            }),
            "slack_post_message" | "slack_reply_thread" => {
                let raw_ch = args
                    .get("channel")
                    .and_then(Value::as_str)
                    .context("missing channel")?;
                let ch = if raw_ch.starts_with('#') {
                    raw_ch.to_string()
                } else {
                    format!("#{raw_ch}")
                };
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                let thread_ts = args.get("thread_ts").and_then(Value::as_str);
                let rec = json!({
                    "ok": true,
                    "channel": ch,
                    "thread_ts": thread_ts,
                    "text": text,
                    "mode": "demo"
                });
                ws.channels
                    .entry(ch.clone())
                    .or_default()
                    .push(DemoSlackMessage {
                        user: "@me".into(),
                        ts: chrono::Utc::now().to_rfc3339(),
                        text: text.to_string(),
                    });
                ws.posted.push(rec.clone());
                Ok(ToolExecutionResult {
                    source_tag: format!("slack:post:{ch}"),
                    content: serde_json::to_string(&rec)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Posted to Slack {ch}")),
                })
            }
            "slack_send_dm" => {
                let user = args
                    .get("user")
                    .and_then(Value::as_str)
                    .context("missing user")?;
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                let rec = json!({
                    "ok": true,
                    "dm_to": user,
                    "text": text,
                    "mode": "demo"
                });
                ws.posted.push(rec.clone());
                Ok(ToolExecutionResult {
                    source_tag: format!("slack:dm:{user}"),
                    content: serde_json::to_string(&rec)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Slack DM -> {user}")),
                })
            }
            other => bail!("unknown slack tool `{other}`"),
        }
    }

    async fn execute_live(
        &self,
        token: &str,
        tool_name: &str,
        args: &Value,
    ) -> Result<ToolExecutionResult> {
        if tool_name == "slack_send_dm" {
            let user = args
                .get("user")
                .and_then(Value::as_str)
                .context("missing user")?;
            let text = args.get("text").and_then(Value::as_str).unwrap_or("");
            let open_resp = self
                .client
                .post(format!("{}/conversations.open", self.base_url))
                .bearer_auth(token)
                .json(&json!({ "users": user }))
                .send()
                .await?;
            let open_json: Value = open_resp.json().await?;
            let dm_channel = open_json
                .get("channel")
                .and_then(|c| c.get("id"))
                .and_then(Value::as_str)
                .with_context(|| {
                    format!("Slack conversations.open failed for `{user}`: {open_json}")
                })?;
            let post_resp = self
                .client
                .post(format!("{}/chat.postMessage", self.base_url))
                .bearer_auth(token)
                .json(&json!({ "channel": dm_channel, "text": text }))
                .send()
                .await?;
            let status = post_resp.status();
            let body = post_resp.text().await.unwrap_or_default();
            if !status.is_success() {
                bail!("Slack DM send failed ({status}): {body}");
            }
            return Ok(ToolExecutionResult {
                source_tag: format!("slack:dm:{user}"),
                content: body,
                external_untrusted: false,
                citation_label: Some(format!("Slack DM -> {user}")),
            });
        }

        let (resp, source_tag, untrusted, label) = match tool_name {
            "slack_search" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let r = self
                    .client
                    .get(format!("{}/search.messages", self.base_url))
                    .bearer_auth(token)
                    .query(&[("query", q), ("count", "10")])
                    .send()
                    .await?;
                (r, "slack:search".into(), true, format!("Slack search: {q}"))
            }
            "slack_read_channel" => {
                let ch = args
                    .get("channel")
                    .and_then(Value::as_str)
                    .context("missing channel")?;
                let lim = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(15)
                    .to_string();
                let r = self
                    .client
                    .get(format!("{}/conversations.history", self.base_url))
                    .bearer_auth(token)
                    .query(&[("channel", ch), ("limit", lim.as_str())])
                    .send()
                    .await?;
                (r, format!("slack:{ch}"), true, format!("Slack {ch}"))
            }
            "slack_list_channels" => {
                let r = self
                    .client
                    .get(format!("{}/conversations.list", self.base_url))
                    .bearer_auth(token)
                    .query(&[("types", "public_channel,private_channel"), ("limit", "50")])
                    .send()
                    .await?;
                (r, "slack:channels".into(), false, "Slack channels".into())
            }
            "slack_list_users" => {
                let r = self
                    .client
                    .get(format!("{}/users.list", self.base_url))
                    .bearer_auth(token)
                    .query(&[("limit", "100")])
                    .send()
                    .await?;
                (
                    r,
                    "slack:users".into(),
                    false,
                    "Slack workspace members".into(),
                )
            }
            "slack_post_message" => {
                let ch = args
                    .get("channel")
                    .and_then(Value::as_str)
                    .context("missing channel")?;
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                let r = self
                    .client
                    .post(format!("{}/chat.postMessage", self.base_url))
                    .bearer_auth(token)
                    .json(&json!({ "channel": ch, "text": text }))
                    .send()
                    .await?;
                (
                    r,
                    format!("slack:post:{ch}"),
                    false,
                    format!("Posted Slack {ch}"),
                )
            }
            "slack_reply_thread" => {
                let ch = args
                    .get("channel")
                    .and_then(Value::as_str)
                    .context("missing channel")?;
                let thread_ts = args
                    .get("thread_ts")
                    .and_then(Value::as_str)
                    .context("missing thread_ts")?;
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                let r = self
                    .client
                    .post(format!("{}/chat.postMessage", self.base_url))
                    .bearer_auth(token)
                    .json(&json!({ "channel": ch, "thread_ts": thread_ts, "text": text }))
                    .send()
                    .await?;
                (
                    r,
                    format!("slack:thread:{ch}:{thread_ts}"),
                    false,
                    format!("Slack thread reply in {ch}"),
                )
            }
            other => bail!("unknown slack tool `{other}`"),
        };

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!("Slack API `{tool_name}` failed ({status}): {body}");
        }
        Ok(ToolExecutionResult {
            source_tag,
            content: body,
            external_untrusted: untrusted,
            citation_label: Some(label),
        })
    }
}
