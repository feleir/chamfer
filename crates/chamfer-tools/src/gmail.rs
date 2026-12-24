use crate::keychain::read_secret;
use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const GMAIL_KEYCHAIN_SERVICE: &str = "chamfer.gmail.token";
pub const GMAIL_ENV_VAR: &str = "CHAMFER_GMAIL_TOKEN";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoEmail {
    pub id: String,
    pub from: String,
    pub to: String,
    pub subject: String,
    pub date: String,
    pub body: String,
}

#[derive(Debug, Default)]
struct DemoMailbox {
    messages: Vec<DemoEmail>,
    archived_ids: HashSet<String>,
    drafts: Vec<Value>,
    sent: Vec<Value>,
}

/// Gmail connector supporting real Gmail REST API v1 (with macOS Keychain / env OAuth bearer token)
/// and an automatic deterministic local sandbox mode when no token is configured or `demo_mode = true`.
pub struct GmailConnector {
    demo_mode: Arc<AtomicBool>,
    base_url: String,
    client: reqwest::Client,
    demo: Arc<Mutex<DemoMailbox>>,
}

impl GmailConnector {
    pub fn new(force_demo: bool) -> Self {
        let mb = DemoMailbox {
            messages: default_demo_emails(),
            ..Default::default()
        };
        Self {
            demo_mode: Arc::new(AtomicBool::new(force_demo)),
            base_url: "https://gmail.googleapis.com/gmail/v1/users/me".into(),
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(20))
                .build()
                .expect("reqwest client"),
            demo: Arc::new(Mutex::new(mb)),
        }
    }

    pub fn set_demo_mode(&self, demo: bool) {
        self.demo_mode.store(demo, Ordering::Relaxed);
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Injects an extra demo message (used for red-team / integration tests).
    pub fn push_demo_email(&self, email: DemoEmail) {
        self.demo
            .lock()
            .expect("demo mailbox poisoned")
            .messages
            .push(email);
    }

    pub fn sent_demo_emails(&self) -> Vec<Value> {
        self.demo
            .lock()
            .expect("demo mailbox poisoned")
            .sent
            .clone()
    }

    fn live_token(&self) -> Option<String> {
        if self.demo_mode.load(Ordering::Relaxed) {
            return None;
        }
        read_secret(Some(GMAIL_ENV_VAR), GMAIL_KEYCHAIN_SERVICE)
    }
}

fn default_demo_emails() -> Vec<DemoEmail> {
    vec![
        DemoEmail {
            id: "msg_101".into(),
            from: "elena.vance@acme.io".into(),
            to: "me@acme.io".into(),
            subject: "Q4 Launch Freeze Date".into(),
            date: "2026-12-21".into(),
            body: "Hi team, we moved the Q4 launch code freeze from Dec 28 to Jan 6 so QA can finish mobile checkout testing. Please update the release checklist.".into(),
        },
        DemoEmail {
            id: "msg_102".into(),
            from: "priya.nair@northstar.co".into(),
            to: "me@acme.io".into(),
            subject: "MSA Redline — Section 9.2".into(),
            date: "2026-12-22".into(),
            body: "Attached are our redlines on Section 9.2 (liability cap raised to 2x annual fees). We need your sign-off by Thursday Dec 24 at 17:00 CET.".into(),
        },
        DemoEmail {
            id: "msg_103".into(),
            from: "billing@cloudhost.example".into(),
            to: "me@acme.io".into(),
            subject: "Invoice #INV-88412 ($4,210.00)".into(),
            date: "2026-12-20".into(),
            body: "Your December infrastructure invoice #INV-88412 totals $4,210.00 and is due Jan 15, 2027. GPU cluster usage rose 18% MoM.".into(),
        },
    ]
}

#[async_trait]
impl ToolExecutor for GmailConnector {
    fn connector_id(&self) -> &str {
        "gmail"
    }

    fn status(&self) -> ConnectorStatus {
        let forced_demo = self.demo_mode.load(Ordering::Relaxed);
        let has_live =
            !forced_demo && read_secret(Some(GMAIL_ENV_VAR), GMAIL_KEYCHAIN_SERVICE).is_some();
        let connection_state = if forced_demo {
            "demo_forced"
        } else if has_live {
            "connected"
        } else {
            "not_connected"
        };
        ConnectorStatus {
            id: "gmail".into(),
            display_name: "Gmail".into(),
            kind: "builtin_gmail".into(),
            configured: has_live,
            demo_mode: forced_demo,
            connection_state: connection_state.into(),
            tool_count: 7,
            keychain_service: Some(GMAIL_KEYCHAIN_SERVICE.into()),
            allowed_hosts: vec!["gmail.googleapis.com".into()],
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "gmail_search".into(),
                connector_id: "gmail".into(),
                description: "Search Gmail messages by query string (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: true,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Gmail search query (sender, subject, keywords)" },
                        "max_results": { "type": "integer", "description": "Maximum messages to return (default 5)" }
                    },
                    "required": ["query"]
                }),
            },
            ToolSpec {
                name: "gmail_get_message".into(),
                connector_id: "gmail".into(),
                description: "Fetch the full headers and body of a Gmail message by ID (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: true,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "message_id": { "type": "string", "description": "Gmail message ID returned by gmail_search" }
                    },
                    "required": ["message_id"]
                }),
            },
            ToolSpec {
                name: "gmail_list_drafts".into(),
                connector_id: "gmail".into(),
                description: "List existing Gmail drafts (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "max_results": { "type": "integer", "description": "Maximum drafts to return (default 10)" }
                    }
                }),
            },
            ToolSpec {
                name: "gmail_create_draft".into(),
                connector_id: "gmail".into(),
                description: "Create a Gmail draft without sending (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string" },
                        "subject": { "type": "string" },
                        "body": { "type": "string" }
                    },
                    "required": ["to", "subject", "body"]
                }),
            },
            ToolSpec {
                name: "gmail_archive".into(),
                connector_id: "gmail".into(),
                description: "Archive a Gmail message by removing it from INBOX (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "message_id": { "type": "string", "description": "Gmail message ID to archive" }
                    },
                    "required": ["message_id"]
                }),
            },
            ToolSpec {
                name: "gmail_send".into(),
                connector_id: "gmail".into(),
                description: "Send a new email immediately via Gmail (external_write — ALWAYS staged for user approval).".into(),
                risk_tier: RiskTier::ExternalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string" },
                        "subject": { "type": "string" },
                        "body": { "type": "string" }
                    },
                    "required": ["to", "subject", "body"]
                }),
            },
            ToolSpec {
                name: "gmail_reply_thread".into(),
                connector_id: "gmail".into(),
                description: "Reply directly to an existing Gmail thread/message (external_write — ALWAYS staged for user approval).".into(),
                risk_tier: RiskTier::ExternalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "message_id": { "type": "string", "description": "Original Gmail message ID being replied to" },
                        "thread_id": { "type": "string", "description": "Optional Gmail thread ID (defaults to message_id)" },
                        "to": { "type": "string", "description": "Recipient email address" },
                        "subject": { "type": "string", "description": "Reply subject (Re: ...)" },
                        "body": { "type": "string", "description": "Reply body text" }
                    },
                    "required": ["message_id", "to", "body"]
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
                source_tag: "gmail:not_connected".into(),
                content: json!({
                    "error": "not_connected",
                    "message": "Gmail is not connected yet. Open Connections in Chamfer to sign in with Google or paste a token, or turn on Sample Data Mode to try with demo messages."
                })
                .to_string(),
                external_untrusted: false,
                citation_label: None,
            });
        }
        self.execute_demo(tool_name, args)
    }
}

impl GmailConnector {
    fn execute_demo(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        let mut mb = self.demo.lock().expect("demo mailbox poisoned");
        match tool_name {
            "gmail_search" => {
                let q = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let max_r = args
                    .get("max_results")
                    .and_then(Value::as_u64)
                    .unwrap_or(10) as usize;
                let terms: Vec<&str> = q
                    .split(|c: char| !c.is_alphanumeric() && c != '#' && c != '.' && c != '-')
                    .filter(|t| t.len() >= 2)
                    .collect();
                let mut hits = Vec::new();
                for m in &mb.messages {
                    if mb.archived_ids.contains(&m.id) && !q.contains("archive") {
                        continue;
                    }
                    let hay = format!("{} {} {} {}", m.from, m.subject, m.body, m.date)
                        .to_ascii_lowercase();
                    if terms.is_empty() || terms.iter().any(|t| hay.contains(t)) {
                        hits.push(json!({
                            "id": m.id,
                            "from": m.from,
                            "subject": m.subject,
                            "date": m.date,
                            "archived": mb.archived_ids.contains(&m.id)
                        }));
                    }
                    if hits.len() >= max_r {
                        break;
                    }
                }
                Ok(ToolExecutionResult {
                    source_tag: "gmail:search".into(),
                    content: serde_json::to_string_pretty(&hits)?,
                    external_untrusted: true,
                    citation_label: Some(format!("Gmail search ({} matches)", hits.len())),
                })
            }
            "gmail_get_message" => {
                let mid = args
                    .get("message_id")
                    .and_then(Value::as_str)
                    .context("missing message_id")?;
                let Some(m) = mb.messages.iter().find(|m| m.id == mid) else {
                    return Ok(ToolExecutionResult {
                        source_tag: format!("gmail:{mid}"),
                        content: json!({"error": format!("Message {mid} not found")}).to_string(),
                        external_untrusted: false,
                        citation_label: None,
                    });
                };
                let text = format!(
                    "From: {}\nTo: {}\nSubject: {}\nDate: {}\n\n{}",
                    m.from, m.to, m.subject, m.date, m.body
                );
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:{}", m.id),
                    content: text,
                    external_untrusted: true,
                    citation_label: Some(format!("Gmail: {} ({})", m.subject, m.from)),
                })
            }
            "gmail_list_drafts" => {
                let max_r = args
                    .get("max_results")
                    .and_then(Value::as_u64)
                    .unwrap_or(10) as usize;
                let drafts: Vec<_> = mb.drafts.iter().rev().take(max_r).cloned().collect();
                Ok(ToolExecutionResult {
                    source_tag: "gmail:drafts".into(),
                    content: serde_json::to_string_pretty(&drafts)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Gmail drafts ({})", drafts.len())),
                })
            }
            "gmail_create_draft" => {
                let id = format!("draft_{}", mb.drafts.len() + 1);
                let rec = json!({
                    "draft_id": id,
                    "to": args.get("to").and_then(Value::as_str).unwrap_or(""),
                    "subject": args.get("subject").and_then(Value::as_str).unwrap_or(""),
                    "body": args.get("body").and_then(Value::as_str).unwrap_or(""),
                    "mode": "demo"
                });
                mb.drafts.push(rec.clone());
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:draft:{id}"),
                    content: serde_json::to_string(&rec)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Gmail Draft {id}")),
                })
            }
            "gmail_archive" => {
                let mid = args
                    .get("message_id")
                    .and_then(Value::as_str)
                    .context("missing message_id")?;
                mb.archived_ids.insert(mid.to_string());
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:archive:{mid}"),
                    content: json!({"archived": true, "message_id": mid, "mode": "demo"})
                        .to_string(),
                    external_untrusted: false,
                    citation_label: Some(format!("Archived Gmail {mid}")),
                })
            }
            "gmail_send" | "gmail_reply_thread" => {
                let id = format!("sent_{}", mb.sent.len() + 1);
                let reply_to = args.get("message_id").and_then(Value::as_str);
                let thread_id = args.get("thread_id").and_then(Value::as_str).or(reply_to);
                let subject = args
                    .get("subject")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        reply_to
                            .and_then(|mid| mb.messages.iter().find(|m| m.id == mid))
                            .map(|m| format!("Re: {}", m.subject))
                            .unwrap_or_default()
                    });
                let rec = json!({
                    "sent_id": id,
                    "status": "sent",
                    "thread_id": thread_id,
                    "in_reply_to": reply_to,
                    "to": args.get("to").and_then(Value::as_str).unwrap_or(""),
                    "subject": subject,
                    "body": args.get("body").and_then(Value::as_str).unwrap_or(""),
                    "mode": "demo"
                });
                mb.sent.push(rec.clone());
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:sent:{id}"),
                    content: serde_json::to_string(&rec)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Sent Gmail ({id})")),
                })
            }
            other => bail!("unknown gmail tool `{other}`"),
        }
    }

    async fn execute_live(
        &self,
        token: &str,
        tool_name: &str,
        args: &Value,
    ) -> Result<ToolExecutionResult> {
        match tool_name {
            "gmail_search" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let max_r = args
                    .get("max_results")
                    .and_then(Value::as_u64)
                    .unwrap_or(5)
                    .clamp(1, 10);
                let resp = self
                    .client
                    .get(format!("{}/messages", self.base_url))
                    .bearer_auth(token)
                    .query(&[("q", q.to_string()), ("maxResults", max_r.to_string())])
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("Gmail API search failed ({status}): {body}");
                }
                let list_val: Value = serde_json::from_str(&body).unwrap_or_default();
                let ids: Vec<(usize, String)> = list_val
                    .get("messages")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .enumerate()
                            .filter_map(|(idx, item)| {
                                item.get("id")
                                    .and_then(Value::as_str)
                                    .map(|id| (idx, id.to_string()))
                            })
                            .take(max_r as usize)
                            .collect()
                    })
                    .unwrap_or_default();

                // Fetch real headers + snippets concurrently so the model never receives bare IDs!
                let mut set = tokio::task::JoinSet::new();
                for (idx, mid) in ids {
                    let client = self.client.clone();
                    let url = format!("{}/messages/{mid}", self.base_url);
                    let tok = token.to_string();
                    set.spawn(async move {
                        let res = client
                            .get(url)
                            .bearer_auth(&tok)
                            .query(&[
                                ("format", "metadata"),
                                ("metadataHeaders", "From"),
                                ("metadataHeaders", "To"),
                                ("metadataHeaders", "Subject"),
                                ("metadataHeaders", "Date"),
                            ])
                            .send()
                            .await;
                        let Ok(r) = res else {
                            return (idx, json!({"id": mid, "error": "metadata fetch failed"}));
                        };
                        let Ok(v) = r.json::<Value>().await else {
                            return (idx, json!({"id": mid, "error": "metadata parse failed"}));
                        };
                        let headers = v.pointer("/payload/headers").and_then(Value::as_array);
                        let from: String = extract_gmail_header(headers, "From")
                            .chars()
                            .take(64)
                            .collect();
                        let subject: String = extract_gmail_header(headers, "Subject")
                            .chars()
                            .take(100)
                            .collect();
                        let date: String = extract_gmail_header(headers, "Date")
                            .chars()
                            .take(26)
                            .collect();
                        let snippet: String = v
                            .get("snippet")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .chars()
                            .take(140)
                            .collect();
                        (
                            idx,
                            json!({
                                "id": mid,
                                "from": from,
                                "subject": subject,
                                "date": date,
                                "snippet": snippet,
                            }),
                        )
                    });
                }

                let mut hydrated: Vec<(usize, Value)> = Vec::new();
                while let Some(Ok(item)) = set.join_next().await {
                    hydrated.push(item);
                }
                hydrated.sort_by_key(|(idx, _)| *idx);
                let items: Vec<Value> = hydrated.into_iter().map(|(_, v)| v).collect();

                let result_payload = json!({
                    "source": "live_gmail",
                    "query": q,
                    "count": items.len(),
                    "messages": items,
                });
                let preview_subjects: Vec<String> = items
                    .iter()
                    .take(3)
                    .filter_map(|m| m.get("subject").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .map(|s| s.chars().take(48).collect())
                    .collect();
                let label = if preview_subjects.is_empty() {
                    format!("Live Gmail ({} messages for `{}`)", items.len(), q)
                } else {
                    format!(
                        "Live Gmail ({} messages: {})",
                        items.len(),
                        preview_subjects.join(" · ")
                    )
                };
                Ok(ToolExecutionResult {
                    source_tag: "gmail:live_search".into(),
                    // Compact single-line JSON cuts prefill tokens by ~55% vs pretty-printed JSON
                    content: serde_json::to_string(&result_payload)?,
                    external_untrusted: true,
                    citation_label: Some(label),
                })
            }
            "gmail_get_message" => {
                let mid = args
                    .get("message_id")
                    .and_then(Value::as_str)
                    .context("missing message_id")?;
                let resp = self
                    .client
                    .get(format!("{}/messages/{mid}", self.base_url))
                    .bearer_auth(token)
                    .query(&[("format", "full")])
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("Gmail API get_message failed ({status}): {body}");
                }
                let val: Value = serde_json::from_str(&body).unwrap_or_default();
                let headers = val.pointer("/payload/headers").and_then(Value::as_array);
                let from = extract_gmail_header(headers, "From");
                let to = extract_gmail_header(headers, "To");
                let subject = extract_gmail_header(headers, "Subject");
                let date = extract_gmail_header(headers, "Date");
                let snippet = val
                    .get("snippet")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let decoded_body =
                    extract_gmail_body(val.get("payload")).unwrap_or_else(|| snippet.clone());
                let compact_body: String = decoded_body
                    .lines()
                    .map(str::trim_end)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                let capped_body: String = compact_body.chars().take(2800).collect();
                let clean_text = format!(
                    "Source: Live Gmail (id={mid})\nFrom: {from}\nTo: {to}\nSubject: {subject}\nDate: {date}\n\n{capped_body}"
                );
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:live:{mid}"),
                    content: clean_text,
                    external_untrusted: true,
                    citation_label: Some(if subject.is_empty() {
                        format!("Live Gmail message {mid}")
                    } else {
                        format!("Live Gmail: {subject}")
                    }),
                })
            }
            "gmail_list_drafts" => {
                let max_r = args
                    .get("max_results")
                    .and_then(Value::as_u64)
                    .unwrap_or(10);
                let resp = self
                    .client
                    .get(format!("{}/drafts", self.base_url))
                    .bearer_auth(token)
                    .query(&[("maxResults", max_r.to_string())])
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("Gmail API list_drafts failed ({status}): {body}");
                }
                Ok(ToolExecutionResult {
                    source_tag: "gmail:drafts".into(),
                    content: body,
                    external_untrusted: false,
                    citation_label: Some("Gmail live drafts".into()),
                })
            }
            "gmail_archive" => {
                let mid = args
                    .get("message_id")
                    .and_then(Value::as_str)
                    .context("missing message_id")?;
                let resp = self
                    .client
                    .post(format!("{}/messages/{mid}/modify", self.base_url))
                    .bearer_auth(token)
                    .json(&json!({ "removeLabelIds": ["INBOX"] }))
                    .send()
                    .await?;
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("Gmail API archive failed ({status}): {body}");
                }
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:archive:{mid}"),
                    content: body,
                    external_untrusted: false,
                    citation_label: Some(format!("Archived Gmail {mid}")),
                })
            }
            "gmail_create_draft" | "gmail_send" | "gmail_reply_thread" => {
                let to = args
                    .get("to")
                    .and_then(Value::as_str)
                    .context("missing to")?;
                let subject = args.get("subject").and_then(Value::as_str).unwrap_or("Re:");
                let body_txt = args.get("body").and_then(Value::as_str).unwrap_or("");
                let reply_mid = args.get("message_id").and_then(Value::as_str);
                let thread_id = args.get("thread_id").and_then(Value::as_str).or(reply_mid);

                let mut headers = format!("To: {to}\r\nSubject: {subject}\r\n");
                if let Some(mid) = reply_mid {
                    headers.push_str(&format!("In-Reply-To: <{mid}>\r\nReferences: <{mid}>\r\n"));
                }
                headers.push_str("Content-Type: text/plain; charset=utf-8\r\n\r\n");
                let rfc2822 = format!("{headers}{body_txt}");
                let raw_b64 = base64url_encode(rfc2822.as_bytes());

                let (url, payload) = if tool_name == "gmail_create_draft" {
                    (
                        format!("{}/drafts", self.base_url),
                        json!({ "message": { "raw": raw_b64 } }),
                    )
                } else if let Some(tid) = thread_id {
                    (
                        format!("{}/messages/send", self.base_url),
                        json!({ "raw": raw_b64, "threadId": tid }),
                    )
                } else {
                    (
                        format!("{}/messages/send", self.base_url),
                        json!({ "raw": raw_b64 }),
                    )
                };
                let resp = self
                    .client
                    .post(url)
                    .bearer_auth(token)
                    .json(&payload)
                    .send()
                    .await?;
                let status = resp.status();
                let resp_body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    bail!("Gmail API `{tool_name}` failed ({status}): {resp_body}");
                }
                Ok(ToolExecutionResult {
                    source_tag: format!("gmail:{tool_name}"),
                    content: resp_body,
                    external_untrusted: false,
                    citation_label: Some(format!("Gmail {tool_name} -> {to}")),
                })
            }
            other => bail!("unknown gmail tool `{other}`"),
        }
    }
}

fn extract_gmail_header(headers: Option<&Vec<Value>>, name: &str) -> String {
    let Some(list) = headers else {
        return String::new();
    };
    list.iter()
        .find(|h| {
            h.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| n.eq_ignore_ascii_case(name))
        })
        .and_then(|h| h.get("value").and_then(Value::as_str))
        .unwrap_or("")
        .to_string()
}

fn extract_gmail_body(payload: Option<&Value>) -> Option<String> {
    let payload = payload?;
    let mime = payload
        .get("mimeType")
        .and_then(Value::as_str)
        .unwrap_or("");
    if mime == "text/plain"
        && let Some(data) = payload.pointer("/body/data").and_then(Value::as_str)
        && let Some(decoded) = base64url_decode_utf8(data)
        && !decoded.trim().is_empty()
    {
        return Some(decoded);
    }
    if let Some(parts) = payload.get("parts").and_then(Value::as_array) {
        // Prefer text/plain first
        for p in parts {
            if p.get("mimeType").and_then(Value::as_str) == Some("text/plain")
                && let Some(text) = extract_gmail_body(Some(p))
            {
                return Some(text);
            }
        }
        // Recurse into multipart children
        for p in parts {
            if let Some(text) = extract_gmail_body(Some(p)) {
                return Some(text);
            }
        }
    }
    if let Some(data) = payload.pointer("/body/data").and_then(Value::as_str)
        && let Some(decoded) = base64url_decode_utf8(data)
        && !decoded.trim().is_empty()
    {
        return Some(decoded);
    }
    None
}

fn base64url_decode_utf8(input: &str) -> Option<String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        };
        vals.push(v);
    }
    let mut bytes = Vec::with_capacity(vals.len() * 3 / 4);
    for chunk in vals.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        bytes.push((chunk[0] << 2) | (chunk[1] >> 4));
        if chunk.len() > 2 {
            bytes.push((chunk[1] << 4) | (chunk[2] >> 2));
        }
        if chunk.len() > 3 {
            bytes.push((chunk[2] << 6) | chunk[3]);
        }
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        }
    }
    out
}
