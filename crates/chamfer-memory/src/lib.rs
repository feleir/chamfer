use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use uuid::Uuid;

pub const DEFAULT_MAX_MEMORY_TOKENS_PER_DOMAIN: usize = 300;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    Running,
    WaitingApproval,
    Completed,
    Failed,
    Cancelled,
}

impl GoalStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::WaitingApproval => "waiting_approval",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "waiting_approval" => Self::WaitingApproval,
            "completed" => Self::Completed,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Running,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalStepRecord {
    pub step_index: usize,
    pub kind: String,
    pub tool_name: Option<String>,
    pub summary: String,
    pub timestamp_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationRecord {
    pub source: String,
    pub label: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalMessageRecord {
    pub id: String,
    /// `"user"` | `"assistant"` | `"system"`
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub tool_summaries: Vec<String>,
    #[serde(default)]
    pub citations: Vec<CitationRecord>,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub tokens_per_sec: f64,
    pub timestamp_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalRecord {
    pub id: String,
    pub prompt: String,
    pub status: GoalStatus,
    pub final_response: Option<String>,
    #[serde(default)]
    pub messages: Vec<GoalMessageRecord>,
    pub steps: Vec<GoalStepRecord>,
    pub citations: Vec<CitationRecord>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicEntry {
    pub id: String,
    pub goal_id: Option<String>,
    pub source: String,
    pub title: String,
    pub content: String,
    pub created_at: String,
    #[serde(default)]
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticFact {
    pub id: String,
    pub domain: String,
    pub fact_text: String,
    pub source: String,
    pub confidence: f64,
    pub token_count: usize,
    pub active: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreferenceOutcome {
    ApprovedUnchanged,
    ApprovedEdited,
    Rejected,
}

impl PreferenceOutcome {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ApprovedUnchanged => "approved_unchanged",
            Self::ApprovedEdited => "approved_edited",
            Self::Rejected => "rejected",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "approved_unchanged" => Self::ApprovedUnchanged,
            "approved_edited" => Self::ApprovedEdited,
            _ => Self::Rejected,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreferenceEpisode {
    pub id: String,
    pub goal_id: String,
    pub tool_name: String,
    pub connector_id: String,
    pub outcome: PreferenceOutcome,
    pub prompt_messages_json: String,
    pub agent_draft: String,
    pub user_final: String,
    pub notes: Option<String>,
    pub dreamed: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamPassReceipt {
    pub id: String,
    pub episodes_processed: usize,
    pub rules_created_or_updated: usize,
    pub orpo_pairs_exported: usize,
    pub orpo_export_path: Option<String>,
    pub summary: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub id: String,
    pub goal_id: Option<String>,
    pub event_type: String,
    pub tool_name: Option<String>,
    pub risk_tier: Option<String>,
    pub tainted: bool,
    pub detail: String,
    pub created_at: String,
}

/// User-editable procedural playbook (Lever 5A): deterministically triggers exact multi-tool
/// personal workflows (e.g., "morning brief" -> Gmail + Slack + Calendar in parallel) with
/// 0 hallucination and instant edit/delete.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProceduralPlaybook {
    pub id: String,
    pub trigger_phrase: String,
    pub title: String,
    pub steps_text: String,
    #[serde(default)]
    pub required_tools: Vec<String>,
    #[serde(default = "default_playbook_enabled")]
    pub enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

fn default_playbook_enabled() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamStats {
    pub total_semantic_facts: usize,
    pub total_episodic_entries: usize,
    pub total_preference_episodes: usize,
    pub undreamed_preference_episodes: usize,
    pub edited_orpo_pairs_available: usize,
    pub total_dream_runs: usize,
    pub last_dream_at: Option<String>,
}

/// 3-tier local SQLite memory store + Personal Dreaming ledger (`Send + Sync`).
#[derive(Clone)]
pub struct AgentMemoryStore {
    conn: Arc<Mutex<Connection>>,
    db_path: PathBuf,
}

impl AgentMemoryStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db_path = path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create memory dir {}", parent.display()))?;
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open memory sqlite {}", db_path.display()))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        init_schema(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path,
        })
    }

    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".chamfer/agent/memory.sqlite")
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    // --- Tier 1: Working Goal Store ---

    pub fn upsert_goal(&self, goal: &GoalRecord) -> Result<()> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO goals (id, prompt, status, final_response, steps_json, citations_json, messages_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
               status = excluded.status,
               final_response = excluded.final_response,
               steps_json = excluded.steps_json,
               citations_json = excluded.citations_json,
               messages_json = excluded.messages_json,
               updated_at = excluded.updated_at",
            params![
                goal.id,
                goal.prompt,
                goal.status.as_str(),
                goal.final_response,
                serde_json::to_string(&goal.steps)?,
                serde_json::to_string(&goal.citations)?,
                serde_json::to_string(&goal.messages)?,
                goal.created_at,
                goal.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn delete_goal(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let n = conn.execute("DELETE FROM goals WHERE id = ?1", params![id])?;
        Ok(n > 0)
    }

    pub fn get_goal(&self, id: &str) -> Result<Option<GoalRecord>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.query_row(
            "SELECT id, prompt, status, final_response, steps_json, citations_json, created_at, updated_at, messages_json
             FROM goals WHERE id = ?1",
            params![id],
            row_to_goal,
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn list_goals(&self, limit: usize) -> Result<Vec<GoalRecord>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, prompt, status, final_response, steps_json, citations_json, created_at, updated_at, messages_json
             FROM goals ORDER BY updated_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], row_to_goal)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    // --- Tier 2: Episodic Memory (FTS5 + Recency Decay + Optional Embedding Cosine) ---

    pub fn record_episode(
        &self,
        goal_id: Option<&str>,
        source: &str,
        title: &str,
        content: &str,
        embedding: Option<&[f32]>,
    ) -> Result<EpisodicEntry> {
        let id = format!("ep-{}", Uuid::new_v4().simple());
        let now = Utc::now().to_rfc3339();
        let emb_json = embedding.map(|e| serde_json::to_string(e).unwrap_or_default());
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO episodic_events (id, goal_id, source, title, content, embedding_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![id, goal_id, source, title, content, emb_json, now],
        )?;
        conn.execute(
            "INSERT INTO episodic_fts (id, title, content, source) VALUES (?1, ?2, ?3, ?4)",
            params![id, title, content, source],
        )?;
        Ok(EpisodicEntry {
            id,
            goal_id: goal_id.map(str::to_string),
            source: source.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            created_at: now,
            score: 1.0,
        })
    }

    /// Hybrid FTS5 + exponential recency decay + optional vector cosine episodic search.
    pub fn search_episodes(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        limit: usize,
    ) -> Result<Vec<EpisodicEntry>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let sanitized_terms: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 2)
            .map(|w| format!("\"{}\"", w.to_ascii_lowercase()))
            .collect();

        let mut candidates: Vec<(EpisodicEntry, Option<Vec<f32>>, f64)> = Vec::new();
        if !sanitized_terms.is_empty() {
            let fts_q = sanitized_terms.join(" OR ");
            let mut stmt = conn.prepare(
                "SELECT e.id, e.goal_id, e.source, e.title, e.content, e.embedding_json, e.created_at,
                        bm25(episodic_fts) AS rank
                 FROM episodic_fts
                 JOIN episodic_events e ON e.id = episodic_fts.id
                 WHERE episodic_fts MATCH ?1
                 ORDER BY rank ASC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![fts_q, (limit * 4).max(16) as i64], |r| {
                let emb_s: Option<String> = r.get(5)?;
                let emb = emb_s.and_then(|s| serde_json::from_str::<Vec<f32>>(&s).ok());
                let bm25_rank: f64 = r.get(7)?;
                Ok((
                    EpisodicEntry {
                        id: r.get(0)?,
                        goal_id: r.get(1)?,
                        source: r.get(2)?,
                        title: r.get(3)?,
                        content: r.get(4)?,
                        created_at: r.get(6)?,
                        score: 0.0,
                    },
                    emb,
                    1.0 / (1.0 + bm25_rank.abs()),
                ))
            })?;
            for item in rows.flatten() {
                candidates.push(item);
            }
        }

        // Fallback to recent episodes if FTS matched nothing
        if candidates.is_empty() {
            let mut stmt = conn.prepare(
                "SELECT id, goal_id, source, title, content, embedding_json, created_at
                 FROM episodic_events ORDER BY created_at DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![(limit * 2).max(10) as i64], |r| {
                let emb_s: Option<String> = r.get(5)?;
                let emb = emb_s.and_then(|s| serde_json::from_str::<Vec<f32>>(&s).ok());
                Ok((
                    EpisodicEntry {
                        id: r.get(0)?,
                        goal_id: r.get(1)?,
                        source: r.get(2)?,
                        title: r.get(3)?,
                        content: r.get(4)?,
                        created_at: r.get(6)?,
                        score: 0.0,
                    },
                    emb,
                    0.25,
                ))
            })?;
            for item in rows.flatten() {
                candidates.push(item);
            }
        }

        let now = Utc::now();
        let mut scored: Vec<EpisodicEntry> = candidates
            .into_iter()
            .map(|(mut entry, emb_opt, lex_score)| {
                let age_days = DateTime::parse_from_rfc3339(&entry.created_at)
                    .map(|dt| (now - dt.with_timezone(&Utc)).num_hours().max(0) as f64 / 24.0)
                    .unwrap_or(0.0);
                // Half-life ~21 days so recent threads naturally outrank stale ones
                let recency = (-age_days / 30.0).exp();
                let vec_score = match (query_embedding, emb_opt.as_deref()) {
                    (Some(q), Some(v)) => cosine_similarity(q, v).max(0.0) as f64,
                    _ => 0.0,
                };
                entry.score = (0.55 * lex_score + 0.30 * vec_score + 0.15) * (0.4 + 0.6 * recency);
                entry
            })
            .collect();

        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(limit);
        Ok(scored)
    }

    // --- Tier 3: Semantic User Profile & Scoped Preference Rules ---

    pub fn upsert_fact(
        &self,
        id: Option<&str>,
        domain: &str,
        fact_text: &str,
        source: &str,
        confidence: f64,
    ) -> Result<SemanticFact> {
        let fact_id = id
            .map(str::to_string)
            .unwrap_or_else(|| format!("mem-{}", Uuid::new_v4().simple()));
        let now = Utc::now().to_rfc3339();
        let tok_cnt = estimate_tokens(fact_text);
        let conf = confidence.clamp(0.0, 1.0);
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO semantic_facts (id, domain, fact_text, source, confidence, token_count, active, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, ?7, ?7)
             ON CONFLICT(id) DO UPDATE SET
               domain = excluded.domain,
               fact_text = excluded.fact_text,
               source = excluded.source,
               confidence = excluded.confidence,
               token_count = excluded.token_count,
               active = 1,
               updated_at = excluded.updated_at",
            params![fact_id, domain, fact_text, source, conf, tok_cnt as i64, now],
        )?;
        Ok(SemanticFact {
            id: fact_id,
            domain: domain.to_string(),
            fact_text: fact_text.to_string(),
            source: source.to_string(),
            confidence: conf,
            token_count: tok_cnt,
            active: true,
            created_at: now.clone(),
            updated_at: now,
        })
    }

    pub fn list_facts(&self, domain_filter: Option<&str>) -> Result<Vec<SemanticFact>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let mut out = Vec::new();
        if let Some(dom) = domain_filter {
            let mut stmt = conn.prepare(
                "SELECT id, domain, fact_text, source, confidence, token_count, active, created_at, updated_at
                 FROM semantic_facts WHERE active = 1 AND domain = ?1 ORDER BY confidence DESC, updated_at DESC",
            )?;
            let rows = stmt.query_map(params![dom], row_to_fact)?;
            for r in rows {
                out.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, domain, fact_text, source, confidence, token_count, active, created_at, updated_at
                 FROM semantic_facts WHERE active = 1 ORDER BY confidence DESC, updated_at DESC",
            )?;
            let rows = stmt.query_map([], row_to_fact)?;
            for r in rows {
                out.push(r?);
            }
        }
        Ok(out)
    }

    pub fn delete_fact(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let changed = conn.execute("DELETE FROM semantic_facts WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    /// Selects the highest-confidence user facts for the active domains within a strict token budget.
    pub fn select_facts_within_budget(
        &self,
        domains: &[&str],
        max_tokens: usize,
    ) -> Result<(Vec<SemanticFact>, usize)> {
        let all = self.list_facts(None)?;
        let mut selected = Vec::new();
        let mut used = 0usize;
        for f in all {
            let domain_match = domains.is_empty()
                || domains.iter().any(|d| d.eq_ignore_ascii_case(&f.domain))
                || f.domain.eq_ignore_ascii_case("general");
            if !domain_match {
                continue;
            }
            if used + f.token_count > max_tokens {
                continue;
            }
            used += f.token_count;
            selected.push(f);
        }
        Ok((selected, used))
    }

    // --- Personal Dreaming Ledger & Offline NREM/REM Pass ---

    #[allow(clippy::too_many_arguments)]
    pub fn record_preference_episode(
        &self,
        goal_id: &str,
        tool_name: &str,
        connector_id: &str,
        outcome: PreferenceOutcome,
        prompt_messages_json: &str,
        agent_draft: &str,
        user_final: &str,
        notes: Option<&str>,
    ) -> Result<PreferenceEpisode> {
        let id = format!("pref-{}", Uuid::new_v4().simple());
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO preference_episodes
             (id, goal_id, tool_name, connector_id, outcome, prompt_messages_json, agent_draft, user_final, notes, dreamed, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 0, ?10)",
            params![
                id,
                goal_id,
                tool_name,
                connector_id,
                outcome.as_str(),
                prompt_messages_json,
                agent_draft,
                user_final,
                notes,
                now
            ],
        )?;
        Ok(PreferenceEpisode {
            id,
            goal_id: goal_id.to_string(),
            tool_name: tool_name.to_string(),
            connector_id: connector_id.to_string(),
            outcome,
            prompt_messages_json: prompt_messages_json.to_string(),
            agent_draft: agent_draft.to_string(),
            user_final: user_final.to_string(),
            notes: notes.map(str::to_string),
            dreamed: false,
            created_at: now,
        })
    }

    pub fn list_preference_episodes(&self, only_undreamed: bool) -> Result<Vec<PreferenceEpisode>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let sql = if only_undreamed {
            "SELECT id, goal_id, tool_name, connector_id, outcome, prompt_messages_json, agent_draft, user_final, notes, dreamed, created_at
             FROM preference_episodes WHERE dreamed = 0 ORDER BY created_at ASC"
        } else {
            "SELECT id, goal_id, tool_name, connector_id, outcome, prompt_messages_json, agent_draft, user_final, notes, dreamed, created_at
             FROM preference_episodes ORDER BY created_at DESC LIMIT 200"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map([], |r| {
                Ok(PreferenceEpisode {
                    id: r.get(0)?,
                    goal_id: r.get(1)?,
                    tool_name: r.get(2)?,
                    connector_id: r.get(3)?,
                    outcome: PreferenceOutcome::parse(&r.get::<_, String>(4)?),
                    prompt_messages_json: r.get(5)?,
                    agent_draft: r.get(6)?,
                    user_final: r.get(7)?,
                    notes: r.get(8)?,
                    dreamed: r.get::<_, i64>(9)? != 0,
                    created_at: r.get(10)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Runs an offline NREM rule-consolidation pass + exports verified ORPO preference pairs
    /// (`approved_edited` where `user_final != agent_draft`) ready for `chamfer_mlx_tuner.py`.
    pub fn run_nrem_dream_pass(&self, orpo_export_path: Option<&Path>) -> Result<DreamPassReceipt> {
        let pending = self.list_preference_episodes(true)?;
        let mut rules_created = 0usize;

        for ep in &pending {
            let domain = if ep.connector_id.contains("gmail") || ep.tool_name.contains("gmail") {
                "email"
            } else if ep.connector_id.contains("slack") || ep.tool_name.contains("slack") {
                "slack"
            } else {
                "general"
            };
            match ep.outcome {
                PreferenceOutcome::ApprovedEdited
                    if ep.user_final.trim() != ep.agent_draft.trim() =>
                {
                    let rule_text = derive_preference_rule(
                        domain,
                        &ep.tool_name,
                        &ep.agent_draft,
                        &ep.user_final,
                        ep.notes.as_deref(),
                    );
                    let fact_id =
                        format!("dream-{domain}-{}", &ep.id[ep.id.len().saturating_sub(8)..]);
                    self.upsert_fact(
                        Some(&fact_id),
                        domain,
                        &rule_text,
                        &format!("dream:{}", ep.id),
                        0.85,
                    )?;
                    rules_created += 1;
                }
                PreferenceOutcome::Rejected => {
                    let note_hint = ep
                        .notes
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("User rejected unrequested external action");
                    let rule_text = format!(
                        "For `{}`: {} — always confirm before proposing similar actions.",
                        ep.tool_name,
                        note_hint.trim()
                    );
                    let fact_id = format!("dream-rej-{}", &ep.id[ep.id.len().saturating_sub(8)..]);
                    self.upsert_fact(
                        Some(&fact_id),
                        domain,
                        &rule_text,
                        &format!("dream:{}", ep.id),
                        0.90,
                    )?;
                    rules_created += 1;
                }
                _ => {}
            }
        }

        // Export ALL edited preference episodes as ORPO JSONL for optional REM LoRA training
        let all_eps = self.list_preference_episodes(false)?;
        let mut orpo_lines = Vec::new();
        for ep in &all_eps {
            if ep.outcome == PreferenceOutcome::ApprovedEdited
                && ep.user_final.trim() != ep.agent_draft.trim()
                && !ep.user_final.trim().is_empty()
                && !ep.agent_draft.trim().is_empty()
            {
                let prompt_msgs: serde_json::Value =
                    serde_json::from_str(&ep.prompt_messages_json).unwrap_or_else(|_| {
                        serde_json::json!([{"role": "user", "content": format!("Execute {}", ep.tool_name)}])
                    });
                orpo_lines.push(serde_json::to_string(&serde_json::json!({
                    "id": ep.id,
                    "source": format!("chamfer_agent_dream/{}", ep.connector_id),
                    "prompt_messages": prompt_msgs,
                    "chosen": ep.user_final,
                    "rejected": ep.agent_draft,
                }))?);
            }
        }

        let exported_path_str = if let Some(out_p) = orpo_export_path {
            if let Some(parent) = out_p.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if !orpo_lines.is_empty() {
                std::fs::write(out_p, format!("{}\n", orpo_lines.join("\n")))?;
            }
            Some(out_p.display().to_string())
        } else {
            None
        };

        let run_id = format!("dreamrun-{}", Uuid::new_v4().simple());
        let now = Utc::now().to_rfc3339();
        let summary = format!(
            "Processed {} preference episodes -> {} semantic rules updated, {} ORPO pairs ready.",
            pending.len(),
            rules_created,
            orpo_lines.len()
        );

        {
            let conn = self.conn.lock().expect("memory mutex poisoned");
            for ep in &pending {
                conn.execute(
                    "UPDATE preference_episodes SET dreamed = 1 WHERE id = ?1",
                    params![ep.id],
                )?;
            }
            conn.execute(
                "INSERT INTO dream_runs (id, rules_created, orpo_pairs_exported, summary, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    run_id,
                    rules_created as i64,
                    orpo_lines.len() as i64,
                    summary,
                    now
                ],
            )?;
        }

        Ok(DreamPassReceipt {
            id: run_id,
            episodes_processed: pending.len(),
            rules_created_or_updated: rules_created,
            orpo_pairs_exported: orpo_lines.len(),
            orpo_export_path: exported_path_str,
            summary,
            created_at: now,
        })
    }

    pub fn dream_stats(&self) -> Result<DreamStats> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let total_semantic_facts: i64 = conn.query_row(
            "SELECT COUNT(*) FROM semantic_facts WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        let total_episodic_entries: i64 =
            conn.query_row("SELECT COUNT(*) FROM episodic_events", [], |r| r.get(0))?;
        let total_preference_episodes: i64 =
            conn.query_row("SELECT COUNT(*) FROM preference_episodes", [], |r| r.get(0))?;
        let undreamed_preference_episodes: i64 = conn.query_row(
            "SELECT COUNT(*) FROM preference_episodes WHERE dreamed = 0",
            [],
            |r| r.get(0),
        )?;
        let edited_orpo_pairs_available: i64 = conn.query_row(
            "SELECT COUNT(*) FROM preference_episodes WHERE outcome = 'approved_edited' AND agent_draft != user_final",
            [],
            |r| r.get(0),
        )?;
        let total_dream_runs: i64 =
            conn.query_row("SELECT COUNT(*) FROM dream_runs", [], |r| r.get(0))?;
        let last_dream_at: Option<String> = conn
            .query_row(
                "SELECT created_at FROM dream_runs ORDER BY created_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(DreamStats {
            total_semantic_facts: total_semantic_facts as usize,
            total_episodic_entries: total_episodic_entries as usize,
            total_preference_episodes: total_preference_episodes as usize,
            undreamed_preference_episodes: undreamed_preference_episodes as usize,
            edited_orpo_pairs_available: edited_orpo_pairs_available as usize,
            total_dream_runs: total_dream_runs as usize,
            last_dream_at,
        })
    }

    // --- Verbatim Audit Ledger ---

    pub fn record_audit(
        &self,
        goal_id: Option<&str>,
        event_type: &str,
        tool_name: Option<&str>,
        risk_tier: Option<&str>,
        tainted: bool,
        detail: &str,
    ) -> Result<AuditEntry> {
        let id = format!("aud-{}", Uuid::new_v4().simple());
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO audit_log (id, goal_id, event_type, tool_name, risk_tier, tainted, detail, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                id,
                goal_id,
                event_type,
                tool_name,
                risk_tier,
                if tainted { 1 } else { 0 },
                detail,
                now
            ],
        )?;
        Ok(AuditEntry {
            id,
            goal_id: goal_id.map(str::to_string),
            event_type: event_type.to_string(),
            tool_name: tool_name.map(str::to_string),
            risk_tier: risk_tier.map(str::to_string),
            tainted,
            detail: detail.to_string(),
            created_at: now,
        })
    }

    pub fn list_audit(&self, limit: usize) -> Result<Vec<AuditEntry>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, goal_id, event_type, tool_name, risk_tier, tainted, detail, created_at
             FROM audit_log ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |r| {
                Ok(AuditEntry {
                    id: r.get(0)?,
                    goal_id: r.get(1)?,
                    event_type: r.get(2)?,
                    tool_name: r.get(3)?,
                    risk_tier: r.get(4)?,
                    tainted: r.get::<_, i64>(5)? != 0,
                    detail: r.get(6)?,
                    created_at: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    // --- Tier 3b: Procedural Playbooks (Zero-Hallucination User Workflows) ---

    pub fn upsert_playbook(
        &self,
        id: Option<&str>,
        trigger_phrase: &str,
        title: &str,
        steps_text: &str,
        required_tools: &[String],
        enabled: bool,
    ) -> Result<ProceduralPlaybook> {
        let pb_id = id
            .map(str::to_string)
            .unwrap_or_else(|| format!("pb-{}", Uuid::new_v4().simple()));
        let now = Utc::now().to_rfc3339();
        let tools_json = serde_json::to_string(required_tools)?;
        let conn = self.conn.lock().expect("memory mutex poisoned");
        conn.execute(
            "INSERT INTO playbooks (id, trigger_phrase, title, steps_text, required_tools_json, enabled, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)
             ON CONFLICT(id) DO UPDATE SET
               trigger_phrase = excluded.trigger_phrase,
               title = excluded.title,
               steps_text = excluded.steps_text,
               required_tools_json = excluded.required_tools_json,
               enabled = excluded.enabled,
               updated_at = excluded.updated_at",
            params![
                pb_id,
                trigger_phrase.trim(),
                title.trim(),
                steps_text.trim(),
                tools_json,
                if enabled { 1 } else { 0 },
                now,
            ],
        )?;
        Ok(ProceduralPlaybook {
            id: pb_id,
            trigger_phrase: trigger_phrase.trim().to_string(),
            title: title.trim().to_string(),
            steps_text: steps_text.trim().to_string(),
            required_tools: required_tools.to_vec(),
            enabled,
            created_at: now.clone(),
            updated_at: now,
        })
    }

    pub fn list_playbooks(&self, enabled_only: bool) -> Result<Vec<ProceduralPlaybook>> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let sql = if enabled_only {
            "SELECT id, trigger_phrase, title, steps_text, required_tools_json, enabled, created_at, updated_at
             FROM playbooks WHERE enabled = 1 ORDER BY updated_at DESC"
        } else {
            "SELECT id, trigger_phrase, title, steps_text, required_tools_json, enabled, created_at, updated_at
             FROM playbooks ORDER BY updated_at DESC"
        };
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt
            .query_map([], |r| {
                let tools_s: String = r.get(4)?;
                Ok(ProceduralPlaybook {
                    id: r.get(0)?,
                    trigger_phrase: r.get(1)?,
                    title: r.get(2)?,
                    steps_text: r.get(3)?,
                    required_tools: serde_json::from_str(&tools_s).unwrap_or_default(),
                    enabled: r.get::<_, i64>(5)? != 0,
                    created_at: r.get(6)?,
                    updated_at: r.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn delete_playbook(&self, id: &str) -> Result<bool> {
        let conn = self.conn.lock().expect("memory mutex poisoned");
        let changed = conn.execute("DELETE FROM playbooks WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    /// Matches enabled user playbooks whose trigger phrase appears in `query` (exact substring
    /// or >= 60% multi-word overlap).
    pub fn match_playbooks_for_query(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<ProceduralPlaybook>> {
        let q_low = query.to_ascii_lowercase();
        let q_words: std::collections::HashSet<&str> = q_low
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 2)
            .collect();
        let mut scored: Vec<(f64, ProceduralPlaybook)> = Vec::new();
        for pb in self.list_playbooks(true)? {
            let trig = pb.trigger_phrase.to_ascii_lowercase();
            if trig.is_empty() {
                continue;
            }
            if q_low.contains(&trig) {
                scored.push((1.0, pb));
                continue;
            }
            let t_words: Vec<&str> = trig
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() >= 2)
                .collect();
            if t_words.len() >= 2 {
                let hits = t_words.iter().filter(|w| q_words.contains(**w)).count();
                let ratio = hits as f64 / t_words.len() as f64;
                if ratio >= 0.6 {
                    scored.push((ratio, pb));
                }
            }
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, pb)| pb).collect())
    }
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS goals (
            id TEXT PRIMARY KEY,
            prompt TEXT NOT NULL,
            status TEXT NOT NULL,
            final_response TEXT,
            steps_json TEXT NOT NULL,
            citations_json TEXT NOT NULL,
            messages_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS episodic_events (
            id TEXT PRIMARY KEY,
            goal_id TEXT,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding_json TEXT,
            created_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
            id UNINDEXED,
            title,
            content,
            source
        );
        CREATE TABLE IF NOT EXISTS semantic_facts (
            id TEXT PRIMARY KEY,
            domain TEXT NOT NULL,
            fact_text TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence REAL NOT NULL,
            token_count INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS preference_episodes (
            id TEXT PRIMARY KEY,
            goal_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            connector_id TEXT NOT NULL,
            outcome TEXT NOT NULL,
            prompt_messages_json TEXT NOT NULL,
            agent_draft TEXT NOT NULL,
            user_final TEXT NOT NULL,
            notes TEXT,
            dreamed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS dream_runs (
            id TEXT PRIMARY KEY,
            rules_created INTEGER NOT NULL,
            orpo_pairs_exported INTEGER NOT NULL,
            summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audit_log (
            id TEXT PRIMARY KEY,
            goal_id TEXT,
            event_type TEXT NOT NULL,
            tool_name TEXT,
            risk_tier TEXT,
            tainted INTEGER NOT NULL DEFAULT 0,
            detail TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS playbooks (
            id TEXT PRIMARY KEY,
            trigger_phrase TEXT NOT NULL,
            title TEXT NOT NULL,
            steps_text TEXT NOT NULL,
            required_tools_json TEXT NOT NULL DEFAULT '[]',
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );",
    )?;
    // Backward-compatible migration for existing SQLite databases created before multi-turn messages
    let _ = conn.execute(
        "ALTER TABLE goals ADD COLUMN messages_json TEXT NOT NULL DEFAULT '[]'",
        [],
    );
    Ok(())
}

fn row_to_goal(r: &rusqlite::Row<'_>) -> rusqlite::Result<GoalRecord> {
    let steps_s: String = r.get(4)?;
    let cites_s: String = r.get(5)?;
    let id: String = r.get(0)?;
    let prompt: String = r.get(1)?;
    let final_response: Option<String> = r.get(3)?;
    let created_at: String = r.get(6)?;
    let updated_at: String = r.get(7)?;
    let messages_s: String = r.get(8).unwrap_or_else(|_| "[]".into());
    let citations: Vec<CitationRecord> = serde_json::from_str(&cites_s).unwrap_or_default();
    let mut messages: Vec<GoalMessageRecord> =
        serde_json::from_str(&messages_s).unwrap_or_default();
    if messages.is_empty() {
        messages.push(GoalMessageRecord {
            id: format!("{id}-m0"),
            role: "user".into(),
            content: prompt.clone(),
            tool_summaries: Vec::new(),
            citations: Vec::new(),
            input_tokens: 0,
            output_tokens: 0,
            duration_ms: 0,
            tokens_per_sec: 0.0,
            timestamp_utc: created_at.clone(),
        });
        if let Some(ref resp) = final_response {
            messages.push(GoalMessageRecord {
                id: format!("{id}-m1"),
                role: "assistant".into(),
                content: resp.clone(),
                tool_summaries: Vec::new(),
                citations: citations.clone(),
                input_tokens: 0,
                output_tokens: 0,
                duration_ms: 0,
                tokens_per_sec: 0.0,
                timestamp_utc: updated_at.clone(),
            });
        }
    }
    Ok(GoalRecord {
        id,
        prompt,
        status: GoalStatus::parse(&r.get::<_, String>(2)?),
        final_response,
        messages,
        steps: serde_json::from_str(&steps_s).unwrap_or_default(),
        citations,
        created_at,
        updated_at,
    })
}

fn row_to_fact(r: &rusqlite::Row<'_>) -> rusqlite::Result<SemanticFact> {
    Ok(SemanticFact {
        id: r.get(0)?,
        domain: r.get(1)?,
        fact_text: r.get(2)?,
        source: r.get(3)?,
        confidence: r.get(4)?,
        token_count: r.get::<_, i64>(5)? as usize,
        active: r.get::<_, i64>(6)? != 0,
        created_at: r.get(7)?,
        updated_at: r.get(8)?,
    })
}

pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(4).max(1)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 1e-8 { 0.0 } else { dot / denom }
}

fn derive_preference_rule(
    domain: &str,
    tool_name: &str,
    agent_draft: &str,
    user_final: &str,
    notes: Option<&str>,
) -> String {
    if let Some(n) = notes
        && !n.trim().is_empty()
    {
        return format!("In `{domain}` (`{tool_name}`): {}", n.trim());
    }
    let shorter = user_final.len() + 25 < agent_draft.len();
    let has_bullets = user_final.contains("\n- ") && !agent_draft.contains("\n- ");
    if shorter && has_bullets {
        format!(
            "In `{domain}` (`{tool_name}`): keep messages concise and formatted as bullet points."
        )
    } else if shorter {
        format!(
            "In `{domain}` (`{tool_name}`): prefer shorter, direct wording (~{} chars vs {} drafted).",
            user_final.len(),
            agent_draft.len()
        )
    } else {
        let preview: String = user_final.chars().take(110).collect();
        format!(
            "In `{domain}` (`{tool_name}`): follow user's preferred style (e.g. \"{preview}\")."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn three_tier_memory_search_budget_and_nrem_dream_roundtrip() {
        let dir = tempdir().unwrap();
        let store = AgentMemoryStore::open(dir.path().join("agent_mem.sqlite")).unwrap();

        // 1. Working goal CRUD
        let now = Utc::now().to_rfc3339();
        store
            .upsert_goal(&GoalRecord {
                id: "g-1".into(),
                prompt: "Check Elena's Q4 freeze email".into(),
                status: GoalStatus::Completed,
                final_response: Some("Freeze moved to Jan 6.".into()),
                messages: vec![],
                steps: vec![],
                citations: vec![CitationRecord {
                    source: "gmail:msg_101".into(),
                    label: "Q4 Launch Freeze Date".into(),
                    snippet: "Jan 6".into(),
                }],
                created_at: now.clone(),
                updated_at: now,
            })
            .unwrap();
        assert_eq!(store.list_goals(10).unwrap().len(), 1);

        // 2. Episodic FTS5 + embedding hybrid retrieval
        store
            .record_episode(
                Some("g-1"),
                "gmail:msg_101",
                "Q4 Launch Freeze Date",
                "Elena moved the Q4 launch freeze to January 6 for mobile checkout QA.",
                Some(&[1.0, 0.0, 0.0]),
            )
            .unwrap();
        store
            .record_episode(
                Some("g-1"),
                "slack:#finance-ops",
                "CloudHost Invoice",
                "Invoice #INV-88412 for $4,210 is already approved in Netsuite.",
                Some(&[0.0, 1.0, 0.0]),
            )
            .unwrap();
        let hits = store
            .search_episodes("launch freeze January", Some(&[0.9, 0.1, 0.0]), 3)
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].source, "gmail:msg_101");

        // 3. Semantic user facts with strict token cap
        store
            .upsert_fact(
                None,
                "email",
                "Always sign client emails with 'Best, Alex'.",
                "user",
                0.95,
            )
            .unwrap();
        let (facts, used) = store.select_facts_within_budget(&["email"], 300).unwrap();
        assert_eq!(facts.len(), 1);
        assert!(used <= 300);

        // 4. Personal Dreaming: log edited approval -> NREM rule + ORPO JSONL export!
        store
            .record_preference_episode(
                "g-1",
                "gmail_send",
                "gmail",
                PreferenceOutcome::ApprovedEdited,
                r#"[{"role":"user","content":"Reply to Elena"}]"#,
                "Hello Elena, I hope this email finds you well. Thank you so much for letting us know about the freeze date change.",
                "Thanks Elena — Jan 6 works.\n- Checklist updated",
                Some("Keep internal replies to Elena concise with bullet points"),
            )
            .unwrap();

        let orpo_out = dir.path().join("personal_orpo.jsonl");
        let receipt = store.run_nrem_dream_pass(Some(&orpo_out)).unwrap();
        assert_eq!(receipt.episodes_processed, 1);
        assert_eq!(receipt.rules_created_or_updated, 1);
        assert_eq!(receipt.orpo_pairs_exported, 1);
        assert!(orpo_out.is_file());
        let exported = std::fs::read_to_string(&orpo_out).unwrap();
        assert!(exported.contains("Thanks Elena"));

        let stats = store.dream_stats().unwrap();
        assert_eq!(stats.undreamed_preference_episodes, 0);
        assert_eq!(stats.total_dream_runs, 1);
        assert!(stats.total_semantic_facts >= 2);

        // 5. Procedural Playbooks CRUD & query matching
        let pb = store
            .upsert_playbook(
                None,
                "morning brief",
                "Morning Brief",
                "Search unread Gmail, read #eng-release on Slack, and list today's Calendar events in parallel.",
                &[
                    "gmail_search".into(),
                    "slack_read_channel".into(),
                    "macos_calendar_list_events".into(),
                ],
                true,
            )
            .unwrap();
        assert_eq!(store.list_playbooks(true).unwrap().len(), 1);
        let matched = store
            .match_playbooks_for_query("Please run my morning brief now", 3)
            .unwrap();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].id, pb.id);
        assert_eq!(matched[0].required_tools.len(), 3);
        assert!(store.delete_playbook(&pb.id).unwrap());
        assert!(store.list_playbooks(false).unwrap().is_empty());
    }
}
