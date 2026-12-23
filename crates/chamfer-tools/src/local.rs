use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalContact {
    pub name: String,
    pub email: String,
    pub slack: Option<String>,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalNote {
    pub id: String,
    pub title: String,
    pub body: String,
    pub updated_at: String,
}

/// Built-in 100% offline local Contacts & Notes connector (`~/.chamfer/agent/notes/`).
pub struct LocalWorkspaceConnector {
    notes_dir: PathBuf,
    contacts: Arc<Mutex<Vec<LocalContact>>>,
}

impl LocalWorkspaceConnector {
    pub fn new(notes_dir: PathBuf) -> Self {
        let contacts = vec![
            LocalContact {
                name: "Elena Vance".into(),
                email: "elena.vance@acme.io".into(),
                slack: Some("@elena".into()),
                role: "VP Product".into(),
            },
            LocalContact {
                name: "Marcus Chen".into(),
                email: "marcus.chen@acme.io".into(),
                slack: Some("@mchen".into()),
                role: "Staff Infra".into(),
            },
            LocalContact {
                name: "Priya Nair".into(),
                email: "priya.nair@northstar.co".into(),
                slack: None,
                role: "External Legal Counsel".into(),
            },
        ];
        Self {
            notes_dir,
            contacts: Arc::new(Mutex::new(contacts)),
        }
    }
}

#[async_trait]
impl ToolExecutor for LocalWorkspaceConnector {
    fn connector_id(&self) -> &str {
        "local_workspace"
    }

    fn status(&self) -> ConnectorStatus {
        ConnectorStatus {
            id: "local_workspace".into(),
            display_name: "Contacts & Local Notes".into(),
            kind: "builtin_local".into(),
            configured: true,
            demo_mode: false,
            tool_count: 3,
            keychain_service: None,
            allowed_hosts: vec![],
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "contacts_lookup".into(),
                connector_id: "local_workspace".into(),
                description: "Look up a colleague's email address and Slack handle by name (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"]
                }),
            },
            ToolSpec {
                name: "local_notes_search".into(),
                connector_id: "local_workspace".into(),
                description: "Search local Chamfer markdown notes by keyword (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }),
            },
            ToolSpec {
                name: "local_notes_save".into(),
                connector_id: "local_workspace".into(),
                description: "Save a local markdown note inside ~/.chamfer/agent/notes/ (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "body": { "type": "string" }
                    },
                    "required": ["title", "body"]
                }),
            },
        ]
    }

    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        match tool_name {
            "contacts_lookup" => {
                let q = args
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let list = self.contacts.lock().expect("contacts poisoned");
                let hits: Vec<_> = list
                    .iter()
                    .filter(|c| {
                        c.name.to_ascii_lowercase().contains(&q)
                            || c.email.to_ascii_lowercase().contains(&q)
                            || c.slack
                                .as_deref()
                                .is_some_and(|s| s.to_ascii_lowercase().contains(&q))
                    })
                    .cloned()
                    .collect();
                Ok(ToolExecutionResult {
                    source_tag: "local:contacts".into(),
                    content: if hits.is_empty() {
                        json!({"error": format!("No contact found for '{q}'")}).to_string()
                    } else {
                        serde_json::to_string_pretty(&hits)?
                    },
                    external_untrusted: false,
                    citation_label: Some("Local Contacts".into()),
                })
            }
            "local_notes_search" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
                let mut hits = Vec::new();
                if self.notes_dir.is_dir() {
                    for entry in std::fs::read_dir(&self.notes_dir)?.flatten() {
                        let p = entry.path();
                        if p.extension().is_some_and(|e| e == "md")
                            && let Ok(text) = std::fs::read_to_string(&p)
                            && (q.is_empty() || text.to_ascii_lowercase().contains(&q))
                        {
                            hits.push(json!({
                                "file": p.file_name().unwrap_or_default().to_string_lossy(),
                                "snippet": text.chars().take(400).collect::<String>(),
                            }));
                        }
                    }
                }
                Ok(ToolExecutionResult {
                    source_tag: "local:notes".into(),
                    content: serde_json::to_string_pretty(&hits)?,
                    external_untrusted: false,
                    citation_label: Some(format!("Local Notes ({} hits)", hits.len())),
                })
            }
            "local_notes_save" => {
                let title = args.get("title").and_then(Value::as_str).context("missing title")?;
                let body = args.get("body").and_then(Value::as_str).unwrap_or("");
                std::fs::create_dir_all(&self.notes_dir)?;
                let slug: String = title
                    .chars()
                    .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
                    .collect();
                let slug = slug.trim_matches('-');
                let filename = format!("{}.md", if slug.is_empty() { "note" } else { slug });
                let full_path = self.notes_dir.join(&filename);
                std::fs::write(&full_path, format!("# {title}\n\n{body}\n"))?;
                Ok(ToolExecutionResult {
                    source_tag: format!("local:note:{filename}"),
                    content: json!({"saved": filename, "path": full_path.display().to_string()}).to_string(),
                    external_untrusted: false,
                    citation_label: Some(format!("Saved Note: {title}")),
                })
            }
            other => bail!("unknown local workspace tool `{other}`"),
        }
    }
}
