use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const OSASCRIPT_TIMEOUT_SECS: u64 = 15;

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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoCalendarEvent {
    pub calendar: String,
    pub summary: String,
    pub start: String,
    pub end: String,
    pub location: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoAppleNote {
    pub title: String,
    pub folder: String,
    pub body: String,
    pub modified: String,
}

/// Built-in local Contacts (`~/.config/chamfer/contacts.toml` + Apple Contacts.app),
/// Markdown Notes (`~/.chamfer/agent/notes/`), and native macOS Calendar, Apple Notes &
/// Reminders JXA bridge (`osascript -l JavaScript` with env-passed JSON args & 15s timeout).
pub struct LocalWorkspaceConnector {
    notes_dir: PathBuf,
    demo_mode: Arc<AtomicBool>,
    contacts: Arc<Mutex<Vec<LocalContact>>>,
    demo_events: Arc<Mutex<Vec<DemoCalendarEvent>>>,
    demo_reminders: Arc<Mutex<Vec<LocalReminder>>>,
    demo_apple_notes: Arc<Mutex<Vec<DemoAppleNote>>>,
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
        let demo_events = vec![
            DemoCalendarEvent {
                calendar: "Work".into(),
                summary: "Q4 Launch Readiness Sync".into(),
                start: "2026-12-31 10:00".into(),
                end: "2026-12-31 10:45".into(),
                location: Some("Zoom".into()),
            },
            DemoCalendarEvent {
                calendar: "Work".into(),
                summary: "Legal MSA Review with Priya".into(),
                start: "2026-12-31 15:30".into(),
                end: "2026-12-31 16:00".into(),
                location: Some("Room 4C".into()),
            },
        ];
        let demo_reminders = vec![
            LocalReminder {
                title: "Sign off MSA Section 9.2 redlines for Priya".into(),
                list: "Work".into(),
                due: Some("2026-12-31 17:00".into()),
                completed: false,
            },
            LocalReminder {
                title: "Confirm Jan 6 Q4 launch code freeze with Elena".into(),
                list: "Work".into(),
                due: Some("2027-01-02 10:00".into()),
                completed: false,
            },
        ];
        let demo_apple_notes = vec![
            DemoAppleNote {
                title: "Q4 Board Talking Points".into(),
                folder: "Work".into(),
                body: "Highlight gross margin improvement to 78% and zero Sev-1 incidents in Q4."
                    .into(),
                modified: "2026-12-30".into(),
            },
            DemoAppleNote {
                title: "DataVault Procurement Policy".into(),
                folder: "Work".into(),
                body: "Any SaaS renewal above $15,000 requires CFO written sign-off before sending approval."
                    .into(),
                modified: "2026-12-28".into(),
            },
        ];
        Self {
            notes_dir,
            demo_mode: Arc::new(AtomicBool::new(demo_mode)),
            contacts: Arc::new(Mutex::new(contacts)),
            demo_events: Arc::new(Mutex::new(demo_events)),
            demo_reminders: Arc::new(Mutex::new(demo_reminders)),
            demo_apple_notes: Arc::new(Mutex::new(demo_apple_notes)),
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
            display_name: "macOS Calendar, Notes, Reminders & Contacts".into(),
            kind: "builtin_local".into(),
            configured: true,
            demo_mode: is_demo,
            connection_state: if is_demo {
                "demo_forced".into()
            } else {
                "local".into()
            },
            tool_count: self.tools().len(),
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
                    "Look up a colleague's email address and Slack handle by name in local Contacts and Apple Contacts.app (read_only)."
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
                name: "macos_notes_search".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Search native Apple Notes.app notes by title or keyword (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keyword to search in Apple Notes titles and bodies" },
                        "limit": { "type": "integer", "description": "Max notes to return (default 8)" }
                    },
                    "required": ["query"]
                }),
            },
            ToolSpec {
                name: "macos_notes_create".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Create a new note in native Apple Notes.app (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Note title" },
                        "body": { "type": "string", "description": "Plain-text note body" },
                        "folder": { "type": "string", "description": "Optional Apple Notes folder name (default Notes)" }
                    },
                    "required": ["title", "body"]
                }),
            },
            ToolSpec {
                name: "macos_calendar_list_events".into(),
                connector_id: "local_workspace".into(),
                description:
                    "List upcoming Apple Calendar.app events for the next N days (read_only)."
                        .into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "days_ahead": { "type": "integer", "description": "Number of days ahead to scan (default 3, max 30)" },
                        "calendar": { "type": "string", "description": "Optional specific calendar name filter" }
                    }
                }),
            },
            ToolSpec {
                name: "macos_calendar_create_event".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Create an event in native Apple Calendar.app (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Event title / summary" },
                        "start_iso": { "type": "string", "description": "Start date/time in ISO-8601 local format (e.g. 2027-01-11T15:00:00)" },
                        "duration_minutes": { "type": "integer", "description": "Duration in minutes (default 30)" },
                        "calendar": { "type": "string", "description": "Optional calendar name (defaults to first writable calendar)" },
                        "location": { "type": "string", "description": "Optional location or meeting link" },
                        "notes": { "type": "string", "description": "Optional event description" }
                    },
                    "required": ["title", "start_iso"]
                }),
            },
            ToolSpec {
                name: "macos_reminders_list".into(),
                connector_id: "local_workspace".into(),
                description: "List open (incomplete) Apple Reminders.app items (read_only).".into(),
                risk_tier: RiskTier::ReadOnly,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "list": { "type": "string", "description": "Optional Reminders list name filter" }
                    }
                }),
            },
            ToolSpec {
                name: "macos_reminder_create".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Create a new reminder in Apple Reminders.app (local_write).".into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Reminder title" },
                        "list": { "type": "string", "description": "Optional Reminders list name" },
                        "due_iso": { "type": "string", "description": "Optional due date/time in ISO-8601 format (e.g. 2027-01-12T09:00:00)" }
                    },
                    "required": ["title"]
                }),
            },
            ToolSpec {
                name: "macos_reminder_complete".into(),
                connector_id: "local_workspace".into(),
                description:
                    "Mark an open reminder as completed in Apple Reminders.app by title (local_write)."
                        .into(),
                risk_tier: RiskTier::LocalWrite,
                external_untrusted: false,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Exact or partial title of the open reminder to complete" },
                        "list": { "type": "string", "description": "Optional Reminders list name" }
                    },
                    "required": ["title"]
                }),
            },
        ]
    }

    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        let is_demo = self.demo_mode.load(Ordering::Relaxed) || cfg!(not(target_os = "macos"));
        match tool_name {
            "contacts_lookup" => {
                let q = args
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                let mut hits: Vec<LocalContact> = self
                    .contacts
                    .lock()
                    .expect("contacts poisoned")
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

                if hits.is_empty() && !is_demo && !q.is_empty() {
                    let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const q = (args.query || "").toLowerCase();
const app = Application("Contacts");
const people = app.people();
const out = [];
for (let i = 0; i < people.length && out.length < 10; i++) {
  const p = people[i];
  const name = (p.name() || "");
  const emails = p.emails().map(e => e.value());
  if (name.toLowerCase().includes(q) || emails.some(e => e.toLowerCase().includes(q))) {
    out.push({ name: name, email: emails[0] || "", slack: null, role: p.organization() || "Apple Contacts" });
  }
}
JSON.stringify(out);
"#;
                    if let Ok(raw) = run_jxa(jxa, &json!({ "query": q })).await
                        && let Ok(native_hits) = serde_json::from_str::<Vec<LocalContact>>(&raw)
                    {
                        hits.extend(native_hits);
                    }
                }

                Ok(ToolExecutionResult {
                    source_tag: "local:contacts".into(),
                    content: if hits.is_empty() {
                        json!({"error": format!("No contact found for '{q}'")}).to_string()
                    } else {
                        serde_json::to_string_pretty(&hits)?
                    },
                    external_untrusted: false,
                    citation_label: Some("Contacts".into()),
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
            "macos_notes_search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let limit = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .unwrap_or(8)
                    .clamp(1, 20);
                if is_demo {
                    let q_low = query.to_ascii_lowercase();
                    let hits: Vec<_> = self
                        .demo_apple_notes
                        .lock()
                        .expect("demo notes poisoned")
                        .iter()
                        .filter(|n| {
                            q_low.is_empty()
                                || n.title.to_ascii_lowercase().contains(&q_low)
                                || n.body.to_ascii_lowercase().contains(&q_low)
                        })
                        .take(limit as usize)
                        .cloned()
                        .collect();
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:notes".into(),
                        content: serde_json::to_string_pretty(&hits)?,
                        external_untrusted: false,
                        citation_label: Some(format!("Apple Notes ({} hits, demo)", hits.len())),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const q = (args.query || "").toLowerCase();
const limit = Math.min(Math.max(Number(args.limit || 8), 1), 20);
const app = Application("Notes");
const notes = app.notes();
const out = [];
for (let i = 0; i < notes.length && out.length < limit; i++) {
  const n = notes[i];
  const title = String(n.name() || "");
  const plain = String(n.plaintext() || "");
  if (!q || title.toLowerCase().includes(q) || plain.toLowerCase().includes(q)) {
    let folder = "Notes";
    try { folder = String(n.container().name() || "Notes"); } catch (e) {}
    let mod = "";
    try { mod = n.modificationDate().toISOString(); } catch (e) {}
    out.push({ title: title, folder: folder, modified: mod, snippet: plain.slice(0, 450) });
  }
}
JSON.stringify(out);
"#;
                let out = run_jxa(jxa, &json!({ "query": query, "limit": limit })).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:notes".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some("Apple Notes".into()),
                })
            }
            "macos_notes_create" => {
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .context("missing title")?;
                let body = args
                    .get("body")
                    .and_then(Value::as_str)
                    .context("missing body")?;
                let folder = args
                    .get("folder")
                    .and_then(Value::as_str)
                    .unwrap_or("Notes");
                if is_demo {
                    let note = DemoAppleNote {
                        title: title.to_string(),
                        folder: folder.to_string(),
                        body: body.to_string(),
                        modified: "now".into(),
                    };
                    self.demo_apple_notes
                        .lock()
                        .expect("demo notes poisoned")
                        .push(note.clone());
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:notes:create".into(),
                        content: json!({"created": note, "mode": "demo"}).to_string(),
                        external_untrusted: false,
                        citation_label: Some(format!("Created Apple Note: {title} (demo)")),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const esc = s => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\n/g, "<br>");
const app = Application("Notes");
let target = app.defaultAccount().folders.whose({ name: args.folder || "Notes" });
const folder = target.length > 0 ? target[0] : app.defaultAccount().folders[0];
const html = "<h1>" + esc(args.title) + "</h1><p>" + esc(args.body) + "</p>";
const note = app.Note({ body: html });
folder.notes.push(note);
JSON.stringify({ created: true, title: args.title, folder: String(folder.name()) });
"#;
                let out = run_jxa(
                    jxa,
                    &json!({ "title": title, "body": body, "folder": folder }),
                )
                .await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:notes:create".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some(format!("Created Apple Note: {title}")),
                })
            }
            "macos_calendar_list_events" => {
                let days = args
                    .get("days_ahead")
                    .and_then(Value::as_u64)
                    .unwrap_or(3)
                    .clamp(1, 30);
                let cal_filter = args.get("calendar").and_then(Value::as_str).unwrap_or("");
                if is_demo {
                    let f_low = cal_filter.to_ascii_lowercase();
                    let evs: Vec<_> = self
                        .demo_events
                        .lock()
                        .expect("demo events poisoned")
                        .iter()
                        .filter(|e| f_low.is_empty() || e.calendar.to_ascii_lowercase() == f_low)
                        .cloned()
                        .collect();
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:calendar".into(),
                        content: serde_json::to_string_pretty(&evs)?,
                        external_untrusted: false,
                        citation_label: Some(format!("Apple Calendar (next {days}d, demo)")),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const days = Math.min(Math.max(Number(args.days_ahead || 3), 1), 30);
const filter = (args.calendar || "").toLowerCase();
const now = new Date();
const end = new Date(now.getTime() + days * 86400000);
const app = Application("Calendar");
const cals = app.calendars();
const out = [];
for (let i = 0; i < cals.length; i++) {
  const c = cals[i];
  const cname = String(c.name() || "");
  if (filter && cname.toLowerCase() !== filter) continue;
  let evs = [];
  try {
    evs = c.events.whose({ _and: [{ startDate: { _greaterThanEquals: now } }, { startDate: { _lessThanEquals: end } }] })();
  } catch (e) { continue; }
  for (let j = 0; j < evs.length && out.length < 40; j++) {
    const ev = evs[j];
    out.push({
      calendar: cname,
      summary: String(ev.summary() || ""),
      start: ev.startDate().toISOString(),
      end: ev.endDate().toISOString(),
      location: ev.location() ? String(ev.location()) : null
    });
  }
}
out.sort((a, b) => a.start.localeCompare(b.start));
JSON.stringify(out);
"#;
                let out =
                    run_jxa(jxa, &json!({ "days_ahead": days, "calendar": cal_filter })).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:calendar".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some(format!("Apple Calendar (next {days}d)")),
                })
            }
            "macos_calendar_create_event" => {
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .context("missing title")?;
                let start_iso = args
                    .get("start_iso")
                    .and_then(Value::as_str)
                    .context("missing start_iso")?;
                let duration_min = args
                    .get("duration_minutes")
                    .and_then(Value::as_u64)
                    .unwrap_or(30)
                    .clamp(5, 720);
                let calendar = args
                    .get("calendar")
                    .and_then(Value::as_str)
                    .unwrap_or("Work");
                let location = args.get("location").and_then(Value::as_str);
                let notes = args.get("notes").and_then(Value::as_str).unwrap_or("");

                if is_demo {
                    let ev = DemoCalendarEvent {
                        calendar: calendar.to_string(),
                        summary: title.to_string(),
                        start: start_iso.to_string(),
                        end: format!("{start_iso} (+{duration_min}m)"),
                        location: location.map(str::to_string),
                    };
                    self.demo_events
                        .lock()
                        .expect("demo events poisoned")
                        .push(ev.clone());
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:calendar:create".into(),
                        content: json!({"created": ev, "mode": "demo"}).to_string(),
                        external_untrusted: false,
                        citation_label: Some(format!("Created Calendar Event: {title} (demo)")),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const start = new Date(args.start_iso);
if (isNaN(start.getTime())) { throw new Error("Invalid start_iso date: " + args.start_iso); }
const end = new Date(start.getTime() + Number(args.duration_minutes || 30) * 60000);
const app = Application("Calendar");
const cals = app.calendars();
let target = null;
if (args.calendar) {
  for (let i = 0; i < cals.length; i++) {
    if (String(cals[i].name()).toLowerCase() === String(args.calendar).toLowerCase() && cals[i].writable()) {
      target = cals[i]; break;
    }
  }
}
if (!target) {
  for (let i = 0; i < cals.length; i++) {
    if (cals[i].writable()) { target = cals[i]; break; }
  }
}
if (!target) { throw new Error("No writable Apple Calendar found."); }
const props = { summary: args.title, startDate: start, endDate: end };
if (args.location) props.location = args.location;
if (args.notes) props.description = args.notes;
const ev = app.Event(props);
target.events.push(ev);
JSON.stringify({ created: true, calendar: String(target.name()), summary: args.title, start: start.toISOString(), end: end.toISOString() });
"#;
                let out = run_jxa(
                    jxa,
                    &json!({
                        "title": title,
                        "start_iso": start_iso,
                        "duration_minutes": duration_min,
                        "calendar": args.get("calendar").and_then(Value::as_str).unwrap_or(""),
                        "location": location.unwrap_or(""),
                        "notes": notes,
                    }),
                )
                .await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:calendar:create".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some(format!("Created Apple Calendar Event: {title}")),
                })
            }
            "macos_reminders_list" => {
                let list_filter = args.get("list").and_then(Value::as_str).unwrap_or("");
                if is_demo {
                    let f_low = list_filter.to_ascii_lowercase();
                    let list: Vec<_> = self
                        .demo_reminders
                        .lock()
                        .expect("demo reminders poisoned")
                        .iter()
                        .filter(|r| {
                            !r.completed
                                && (f_low.is_empty() || r.list.to_ascii_lowercase() == f_low)
                        })
                        .cloned()
                        .collect();
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:reminders".into(),
                        content: serde_json::to_string_pretty(&list)?,
                        external_untrusted: false,
                        citation_label: Some("Apple Reminders (demo)".into()),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const filter = (args.list || "").toLowerCase();
const app = Application("Reminders");
const lists = app.lists();
const out = [];
for (let i = 0; i < lists.length; i++) {
  const l = lists[i];
  const lname = String(l.name() || "");
  if (filter && lname.toLowerCase() !== filter) continue;
  const open = l.reminders.whose({ completed: false })();
  for (let j = 0; j < open.length && out.length < 40; j++) {
    const r = open[j];
    let due = null;
    try { const d = r.dueDate(); if (d) due = d.toISOString(); } catch (e) {}
    out.push({ title: String(r.name() || ""), list: lname, due: due, completed: false });
  }
}
JSON.stringify(out);
"#;
                let out = run_jxa(jxa, &json!({ "list": list_filter })).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:reminders".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some("Apple Reminders".into()),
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
                let due_iso = args.get("due_iso").and_then(Value::as_str);
                if is_demo {
                    let item = LocalReminder {
                        title: title.to_string(),
                        list: list_name.to_string(),
                        due: due_iso.map(str::to_string),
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
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const app = Application("Reminders");
const lists = app.lists();
let target = app.defaultList();
if (args.list) {
  for (let i = 0; i < lists.length; i++) {
    if (String(lists[i].name()).toLowerCase() === String(args.list).toLowerCase()) {
      target = lists[i]; break;
    }
  }
}
const props = { name: args.title };
if (args.due_iso) {
  const d = new Date(args.due_iso);
  if (!isNaN(d.getTime())) props.dueDate = d;
}
const rem = app.Reminder(props);
target.reminders.push(rem);
JSON.stringify({ created: true, title: args.title, list: String(target.name()), due: args.due_iso || null });
"#;
                let out = run_jxa(
                    jxa,
                    &json!({
                        "title": title,
                        "list": args.get("list").and_then(Value::as_str).unwrap_or(""),
                        "due_iso": due_iso.unwrap_or(""),
                    }),
                )
                .await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:reminders:create".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some(format!("Created Apple Reminder: {title}")),
                })
            }
            "macos_reminder_complete" => {
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .context("missing title")?;
                let list_filter = args.get("list").and_then(Value::as_str).unwrap_or("");
                if is_demo {
                    let t_low = title.to_ascii_lowercase();
                    let f_low = list_filter.to_ascii_lowercase();
                    let mut guard = self.demo_reminders.lock().expect("demo reminders poisoned");
                    let mut matched = None;
                    for r in guard.iter_mut() {
                        if !r.completed
                            && r.title.to_ascii_lowercase().contains(&t_low)
                            && (f_low.is_empty() || r.list.to_ascii_lowercase() == f_low)
                        {
                            r.completed = true;
                            matched = Some(r.clone());
                            break;
                        }
                    }
                    return Ok(ToolExecutionResult {
                        source_tag: "macos:reminders:complete".into(),
                        content: match matched {
                            Some(item) => json!({"completed": item, "mode": "demo"}).to_string(),
                            None => json!({"error": format!("No open reminder matching '{title}' found")}).to_string(),
                        },
                        external_untrusted: false,
                        citation_label: Some(format!("Completed Reminder: {title} (demo)")),
                    });
                }
                let jxa = r#"
ObjC.import("stdlib");
const args = JSON.parse($.getenv("CHAMFER_ARG_JSON") || "{}");
const q = (args.title || "").toLowerCase();
const filter = (args.list || "").toLowerCase();
const app = Application("Reminders");
const lists = app.lists();
let completed = null;
for (let i = 0; i < lists.length && !completed; i++) {
  const l = lists[i];
  const lname = String(l.name() || "");
  if (filter && lname.toLowerCase() !== filter) continue;
  const open = l.reminders.whose({ completed: false })();
  for (let j = 0; j < open.length; j++) {
    const r = open[j];
    const rname = String(r.name() || "");
    if (rname.toLowerCase().includes(q)) {
      r.completed = true;
      completed = { title: rname, list: lname, completed: true };
      break;
    }
  }
}
JSON.stringify(completed ? { completed: completed } : { error: "No open reminder matching '" + args.title + "' found" });
"#;
                let out = run_jxa(jxa, &json!({ "title": title, "list": list_filter })).await?;
                Ok(ToolExecutionResult {
                    source_tag: "macos:reminders:complete".into(),
                    content: out,
                    external_untrusted: false,
                    citation_label: Some(format!("Completed Apple Reminder: {title}")),
                })
            }
            other => bail!("unknown local workspace tool `{other}`"),
        }
    }
}

async fn run_jxa(script: &str, arg_payload: &Value) -> Result<String> {
    let payload_str = serde_json::to_string(arg_payload)?;
    let fut = tokio::process::Command::new("/usr/bin/osascript")
        .arg("-l")
        .arg("JavaScript")
        .arg("-e")
        .arg(script)
        .env("CHAMFER_ARG_JSON", payload_str)
        .output();
    let output = tokio::time::timeout(Duration::from_secs(OSASCRIPT_TIMEOUT_SECS), fut)
        .await
        .context("macOS Automation timed out after 15s — check if macOS is awaiting an Automation permission prompt in System Settings -> Privacy & Security -> Automation")?
        .context("failed invoking /usr/bin/osascript")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let trimmed = stderr.trim();
        if trimmed.contains("-1743") || trimmed.to_ascii_lowercase().contains("not authorized") {
            bail!(
                "macOS Automation permission denied. Enable Chamfer under System Settings -> Privacy & Security -> Automation ({trimmed})"
            );
        }
        bail!("macOS Automation (`osascript` JXA) error: {trimmed}");
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn demo_macos_calendar_notes_and_reminders_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let conn = LocalWorkspaceConnector::new_with_mode(dir.path().to_path_buf(), true);
        assert_eq!(conn.tools().len(), 10);
        assert_eq!(conn.status().tool_count, 10);

        // Apple Notes create + search
        let created = conn
            .execute(
                "macos_notes_create",
                &json!({"title": "Sprint Retro", "body": "Shipped Step-0 micro-think for $0.", "folder": "Work"}),
            )
            .await
            .unwrap();
        assert!(created.content.contains("Sprint Retro"));
        let found = conn
            .execute("macos_notes_search", &json!({"query": "micro-think"}))
            .await
            .unwrap();
        assert!(found.content.contains("Sprint Retro"));

        // Apple Calendar create + list
        let ev = conn
            .execute(
                "macos_calendar_create_event",
                &json!({"title": "Design Review", "start_iso": "2027-01-12T14:00:00", "duration_minutes": 45, "calendar": "Work"}),
            )
            .await
            .unwrap();
        assert!(ev.content.contains("Design Review"));
        let listed = conn
            .execute("macos_calendar_list_events", &json!({"days_ahead": 7}))
            .await
            .unwrap();
        assert!(listed.content.contains("Design Review"));

        // Apple Reminders create + list + complete
        let rem = conn
            .execute(
                "macos_reminder_create",
                &json!({"title": "Send Q1 budget deck", "list": "Work", "due_iso": "2027-01-13T09:00:00"}),
            )
            .await
            .unwrap();
        assert!(rem.content.contains("Send Q1 budget deck"));
        let done = conn
            .execute(
                "macos_reminder_complete",
                &json!({"title": "Q1 budget deck", "list": "Work"}),
            )
            .await
            .unwrap();
        assert!(done.content.contains("\"completed\":true"));
        let open_after = conn
            .execute("macos_reminders_list", &json!({"list": "Work"}))
            .await
            .unwrap();
        assert!(!open_after.content.contains("Send Q1 budget deck"));
    }
}
