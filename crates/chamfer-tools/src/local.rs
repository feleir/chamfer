use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalContact {
    pub name: String,
    pub email: String,
    pub slack: Option<String>,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ContactsTomlFile {
    #[serde(default)]
    contacts: Vec<LocalContact>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalReminder {
    pub title: String,
    pub list: String,
    pub due: Option<String>,
    pub completed: bool,
}

/// Built-in local Contacts (`~/.config/chamfer/contacts.toml`), Markdown Notes
/// (`~/.chamfer/agent/notes/`), and native macOS Calendar & Reminders bridge.
pub struct LocalWorkspaceConnector {
    notes_dir: PathBuf,
    demo_mode: Arc<AtomicBool>,
    contacts: Arc<Mutex<Vec<LocalContact>>>,
    demo_reminders: Arc<Mutex<Vec<LocalReminder>>>,
}

impl LocalWorkspaceConnector {
    pub fn new(notes_dir: PathBuf) -> Self {
        Self::new_with_mode(notes_dir, true)
    }

    pub fn new_with_mode(notes_dir: PathBuf, demo_mode: bool) -> Self {
        let mut contacts = load_user_contacts_toml();
        if contacts.is_empty() || demo_mode {
            contacts.extend([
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
            ]);
        }
        let demo_reminders = vec![
            LocalReminder {
                title: "Sign off MSA Section 9.2 redlines for Priya".into(),
                list: "Work".into(),
                due: Some("2026-12-24 17:00".into()),
                completed: false,
            },
            LocalReminder {
                title: "Confirm Jan 6 Q4 launch code freeze with Elena".into(),
                list: "Work".into(),
                due: Some("2026-12-26 10:00".into()),
                completed: false,
            },
        ];
        Self {
            notes_dir,
            demo_mode: Arc::new(AtomicBool::new(demo_mode)),
            contacts: Arc::new(Mutex::new(contacts)),
            demo_reminders: Arc::new(Mutex::new(demo_reminders)),
        }
    }

    pub fn set_demo_mode(&self, demo: bool) {
        self.demo_mode.store(demo, Ordering::Relaxed);
    }
}

fn load_user_contacts_toml() -> Vec<LocalContact> {
    let Ok(home) = std::env::var("HOME") else {
        return Vec::new();
    };
    let path = PathBuf::from(home).join(".config/chamfer/contacts.toml");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    toml::from_str::<ContactsTomlFile>(&raw)
        .map(|f| f.contacts)
        .unwrap_or_default()
}

#[async_trait]
impl ToolExecutor for LocalWorkspaceConnector {
    fn connector_id(&self) -> &str {
        "local_workspace"
    }

    fn status(&self) -> ConnectorStatus {
        let is_demo = self.demo_mode.load(Ordering::Relaxed);
        ConnectorStatus {
            id: "local_workspace".into(),
            display_name: "Contacts, Notes & macOS Calendar/Reminders".into(),
            kind: "builtin_local".into(),
            configured: true,
            demo_mode: is_demo,
            connection_state: if is_demo {
                "demo_forced".into()
            } else {
                "local".into()
            },
            tool_count: 6,
            keychain_service: None,
            allowed_hosts: vec![],
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "contacts_lookup".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Look up a colleague's email address and Slack handle by name (read_only)."
                        .into(),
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
                description:
                    "Save a local markdown note inside ~/.chamfer/agent/notes/ (local_write)."
                        .into(),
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
            ToolSpec {
                name: "macos_calendar_list_events".into(),
                connector_id: "local_workspace".into(),
                description: "List upcoming macOS Calendar events for the next N days (read_only)."
                    .into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "days_ahead": { "type": "integer", "description": "Number of days ahead to scan (default 3)" }
                    }
                }),
            },
            ToolSpec {
                name: "macos_reminders_list".into(),
                connector_id: "local_workspace".into(),
                description: "List open (incomplete) macOS Reminders (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({ "type": "object", "properties": {} }),
            },
            ToolSpec {
                name: "macos_reminder_create".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Create a new macOS Reminder in Reminders.app or local sandbox (local_write)."
                        .into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Reminder title" },
                        "list": { "type": "string", "description": "Optional Reminders list name" }
                    },
                    "required": ["title"]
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
                let q = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_ascii_lowercase();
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
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .context("missing title")?;
                let body = args.get("body").and_then(Value::as_str).unwrap_or("");
                std::fs::create_dir_all(&self.notes_dir)?;
                let slug: String = title
                    .chars()
                    .map(|c| {
                        if c.is_alphanumeric() {
                            c.to_ascii_lowercase()
                        } else {
                            '-'
                        }
                    })
                    .collect();
                let slug = slug.trim_matches('-');
                let filename = format!("{}.md", if slug.is_empty() { "note" } else { slug });
                let full_path = self.notes_dir.join(&filename);
                std::fs::write(&full_path, format!("# {title}\n\n{body}\n"))?;
                Ok(ToolExecutionResult {
                    source_tag: format!("local:note:{filename}"),
                    content: json!({"saved": filename, "path": full_path.display().to_string()})
                        .to_string(),
                    external_untrusted: false,
                    citation_label: Some(format!("Saved Note: {title}")),
                })
            }
            "macos_calendar_list_events" => {
                let days = args
                    .get("days_ahead")
                    .and_then(Value::as_u64)
                    .unwrap_or(3)
                    .min(30);
                if self.demo_mode.load(Ordering::Relaxed) || cfg!(not(target_os = "macos")) {
                    let demo_events = json!([
                        {"calendar": "Work", "summary": "Q4 Launch Readiness Sync", "start": "2026-12-24 10:00", "end": "2026-12-24 10:45"},
                        {"calendar": "Work", "summary": "Legal MSA Review with Priya", "start": "2026-12-24 15:30", "end": "2026-12-24 16:00"}
                    ]);
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:calendar".into(),
                        content: serde_json::to_string_pretty(&demo_events)?,
                        external_untrusted: false,
                        citation_label: Some(format!("macOS Calendar (next {days}d, demo)")),
                    });
                }
                let script = format!(
                    r#"set nowDate to current date
set endDate to nowDate + ({days} * days)
set outList to {{}}
tell application "Calendar"
  repeat with c in calendars
    set evs to (every event of c whose start date >= nowDate and start date <= endDate)
    repeat with e in evs
      set end of outList to ((name of c) & " | " & (summary of e) & " | " & ((start date of e) as string))
    end repeat
  end repeat
end tell
set AppleScript's text item delimiters to linefeed
return outList as text"#
                );
                let out = run_osascript(&script).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:calendar".into(),
                    content: if out.trim().is_empty() {
                        "No upcoming events found.".into()
                    } else {
                        out
                    },
                    external_untrusted: false,
                    citation_label: Some(format!("macOS Calendar (next {days}d)")),
                })
            }
            "macos_reminders_list" => {
                if self.demo_mode.load(Ordering::Relaxed) || cfg!(not(target_os = "macos")) {
                    let list = self
                        .demo_reminders
                        .lock()
                        .expect("demo reminders poisoned")
                        .clone();
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:reminders".into(),
                        content: serde_json::to_string_pretty(&list)?,
                        external_untrusted: false,
                        citation_label: Some("macOS Reminders (demo)".into()),
                    });
                }
                let script = r#"set outList to {}
tell application "Reminders"
  repeat with r in (reminders whose completed is false)
    set end of outList to (name of r)
  end repeat
end tell
set AppleScript's text item delimiters to linefeed
return outList as text"#;
                let out = run_osascript(script).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:reminders".into(),
                    content: if out.trim().is_empty() {
                        "No open reminders.".into()
                    } else {
                        out
                    },
                    external_untrusted: false,
                    citation_label: Some("macOS Reminders".into()),
                })
            }
            "macos_reminder_create" => {
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .context("missing title")?;
                let list_name = args
                    .get("list")
                    .and_then(Value::as_str)
                    .unwrap_or("Reminders");
                if self.demo_mode.load(Ordering::Relaxed) || cfg!(not(target_os = "macos")) {
                    let item = LocalReminder {
                        title: title.to_string(),
                        list: list_name.to_string(),
                        due: None,
                        completed: false,
                    };
                    self.demo_reminders
                        .lock()
                        .expect("demo reminders poisoned")
                        .push(item.clone());
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:reminders:create".into(),
                        content: serde_json::to_string(&json!({"created": item, "mode": "demo"}))?,
                        external_untrusted: false,
                        citation_label: Some(format!("Created Reminder: {title}")),
                    });
                }
                let safe_title = title.replace('\\', "\\\\").replace('"', "\\\"");
                let script = format!(
                    "tell application \"Reminders\" to make new reminder with properties {{name:\"{safe_title}\"}}"
                );
                let _ = run_osascript(&script).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:reminders:create".into(),
                    content: json!({"created": title, "list": list_name}).to_string(),
                    external_untrusted: false,
                    citation_label: Some(format!("Created macOS Reminder: {title}")),
                })
            }
            other => bail!("unknown local workspace tool `{other}`"),
        }
    }
}

async fn run_osascript(script: &str) -> Result<String> {
    let output = tokio::process::Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(script)
        .output()
        .await
        .context("failed invoking /usr/bin/osascript")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("macOS Automation (`osascript`) error: {}", stderr.trim());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}
