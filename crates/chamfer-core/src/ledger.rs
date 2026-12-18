use crate::types::{EditFormatKind, RawWireExchange, TokenBreakdown, TokenUsage};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use globset::Glob;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use uuid::Uuid;

/// Hard maximum token ceiling injected from Dream memory per file scope unless explicitly configured smaller.
pub const DEFAULT_MAX_DREAM_RULE_TOKENS: u32 = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    pub id: String,
    pub session_id: String,
    pub agent_id: String,
    pub turn_index: u32,
    pub provider: String,
    pub model: String,
    pub stage: String,
    pub breakdown: TokenBreakdown,
    pub usage: TokenUsage,
    pub request_sha256: String,
    pub response_sha256: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub id: String,
    pub session_id: String,
    pub task_summary: String,
    pub base_commit: String,
    pub model: String,
    pub edit_format: EditFormatKind,
    pub prompt_files: Vec<String>,
    pub modified_files: Vec<String>,
    pub retry_count: u32,
    pub syntax_errors: u32,
    pub ut_passed: bool,
    pub total_tokens: u32,
    pub agent_diff: String,
    pub user_correction_diff: Option<String>,
    pub consolidated: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamRule {
    pub id: String,
    pub scope_glob: String,
    pub rule_text: String,
    pub token_count: u32,
    pub utility_score: f64,
    pub match_count: u32,
    pub source_episode_ids: Vec<String>,
    pub active: bool,
    pub updated_at: String,
}

impl DreamRule {
    /// Applies Ebbinghaus-inspired exponential decay (half-life = 30 days) boosted by log match usage.
    pub fn effective_utility(&self, now: DateTime<Utc>) -> f64 {
        let age_days = DateTime::parse_from_rfc3339(&self.updated_at)
            .map(|dt| (now - dt.with_timezone(&Utc)).num_hours().max(0) as f64 / 24.0)
            .unwrap_or(0.0);
        let decay = (-age_days * (std::f64::consts::LN_2 / 30.0)).exp();
        let usage_bonus = 1.0 + (self.match_count as f64).ln_1p() * 0.25;
        self.utility_score * decay * usage_bonus
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMapPrior {
    pub file_a: String,
    pub file_b: String,
    pub weight_boost: f64,
    pub hit_count: u32,
    pub miss_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedModelProfile {
    pub model: String,
    pub preferred_edit_format: EditFormatKind,
    pub temperature: f32,
    pub num_ctx: u32,
    pub thinking_default: bool,
    pub evidence_episode_id: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamJournalEntry {
    pub id: String,
    pub pass_name: String,
    pub summary: String,
    pub token_delta_est: i32,
    pub before_snapshot_json: String,
    pub after_snapshot_json: String,
    pub episode_ids: Vec<String>,
    pub reverted: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LedgerStats {
    pub total_turns: u64,
    pub total_episodes: u64,
    pub total_input_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_code_output_tokens: u64,
    pub total_cost_usd: f64,
    pub total_cloud_equiv_usd: f64,
    pub active_dream_rules: u64,
    pub dream_journal_entries: u64,
}

/// Thread-safe SQLite WAL + Zstd content-addressed store shared across Wake CLI and `chamfer-dreamd`.
pub struct LedgerStore {
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl LedgerStore {
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating ledger directory {}", parent.display())
            })?;
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed opening SQLite ledger {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             PRAGMA foreign_keys = ON;",
        )?;
        let store = Self {
            db_path,
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_repo(repo_root: &Path) -> Result<Self> {
        Self::open(
            repo_root
                .join(".chamfer")
                .join("ledger")
                .join("chamfer.sqlite"),
        )
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS wire_blobs (
                sha256 TEXT PRIMARY KEY,
                zstd_payload BLOB NOT NULL,
                raw_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS turns (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                stage TEXT NOT NULL,
                breakdown_json TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                cached_input_tokens INTEGER NOT NULL,
                reasoning_tokens INTEGER NOT NULL,
                code_output_tokens INTEGER NOT NULL,
                accepted_diff_tokens INTEGER NOT NULL DEFAULT 0,
                prefill_ms INTEGER NOT NULL,
                eval_ms INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                cloud_equiv_usd REAL NOT NULL,
                request_sha256 TEXT NOT NULL,
                response_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);

            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                task_summary TEXT NOT NULL,
                base_commit TEXT NOT NULL,
                model TEXT NOT NULL,
                edit_format TEXT NOT NULL,
                prompt_files_json TEXT NOT NULL,
                modified_files_json TEXT NOT NULL,
                retry_count INTEGER NOT NULL,
                syntax_errors INTEGER NOT NULL,
                ut_passed INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                agent_diff TEXT NOT NULL,
                user_correction_diff TEXT,
                consolidated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_consolidated ON episodes(consolidated);

            CREATE TABLE IF NOT EXISTS dream_rules (
                id TEXT PRIMARY KEY,
                scope_glob TEXT NOT NULL,
                rule_text TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                utility_score REAL NOT NULL,
                match_count INTEGER NOT NULL DEFAULT 0,
                source_episode_ids_json TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS repomap_priors (
                file_a TEXT NOT NULL,
                file_b TEXT NOT NULL,
                weight_boost REAL NOT NULL,
                hit_count INTEGER NOT NULL,
                miss_count INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (file_a, file_b)
            );

            CREATE TABLE IF NOT EXISTS learned_model_profiles (
                model TEXT PRIMARY KEY,
                preferred_edit_format TEXT NOT NULL,
                temperature REAL NOT NULL,
                num_ctx INTEGER NOT NULL,
                thinking_default INTEGER NOT NULL,
                evidence_episode_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dream_journal (
                id TEXT PRIMARY KEY,
                pass_name TEXT NOT NULL,
                summary TEXT NOT NULL,
                token_delta_est INTEGER NOT NULL,
                before_snapshot_json TEXT NOT NULL,
                after_snapshot_json TEXT NOT NULL,
                episode_ids_json TEXT NOT NULL,
                reverted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );",
        )?;
        Ok(())
    }

    /// Stores a verbatim UTF-8 HTTP payload compressed with Zstd level 3, keyed by SHA-256.
    pub fn put_wire_blob(&self, payload: &str) -> Result<String> {
        let mut hasher = Sha256::new();
        hasher.update(payload.as_bytes());
        let sha = hex::encode(hasher.finalize());
        let compressed = zstd::encode_all(payload.as_bytes(), 3)
            .context("zstd compression failed on wire blob")?;
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT OR IGNORE INTO wire_blobs (sha256, zstd_payload, raw_bytes, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![sha, compressed, payload.len() as i64, now],
        )?;
        Ok(sha)
    }

    pub fn get_wire_blob(&self, sha256: &str) -> Result<Option<String>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let blob: Option<Vec<u8>> = conn
            .query_row(
                "SELECT zstd_payload FROM wire_blobs WHERE sha256 = ?1",
                params![sha256],
                |row| row.get(0),
            )
            .optional()?;
        match blob {
            Some(bytes) => {
                let decoded = zstd::decode_all(bytes.as_slice())
                    .context("zstd decompression failed on wire blob")?;
                Ok(Some(String::from_utf8_lossy(&decoded).into_owned()))
            }
            None => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_turn(
        &self,
        session_id: &str,
        agent_id: &str,
        turn_index: u32,
        stage: &str,
        breakdown: &TokenBreakdown,
        usage: &TokenUsage,
        wire: &RawWireExchange,
    ) -> Result<TurnRecord> {
        let req_sha = self.put_wire_blob(&wire.request_payload)?;
        let resp_sha = self.put_wire_blob(&wire.response_payload)?;
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        let breakdown_json = serde_json::to_string(breakdown)?;

        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT INTO turns (
                id, session_id, agent_id, turn_index, provider, model, stage, breakdown_json,
                input_tokens, cached_input_tokens, reasoning_tokens, code_output_tokens,
                accepted_diff_tokens, prefill_ms, eval_ms, cost_usd, cloud_equiv_usd,
                request_sha256, response_sha256, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            params![
                id,
                session_id,
                agent_id,
                turn_index,
                wire.provider,
                wire.model,
                stage,
                breakdown_json,
                usage.input_tokens,
                usage.cached_input_tokens,
                usage.reasoning_tokens,
                usage.code_output_tokens,
                usage.accepted_diff_tokens,
                usage.prefill_duration_ms as i64,
                usage.eval_duration_ms as i64,
                usage.cost_usd,
                usage.cloud_equiv_usd,
                req_sha,
                resp_sha,
                created_at
            ],
        )?;

        Ok(TurnRecord {
            id,
            session_id: session_id.to_string(),
            agent_id: agent_id.to_string(),
            turn_index,
            provider: wire.provider.clone(),
            model: wire.model.clone(),
            stage: stage.to_string(),
            breakdown: *breakdown,
            usage: usage.clone(),
            request_sha256: req_sha,
            response_sha256: resp_sha,
            created_at,
        })
    }

    pub fn list_recent_turns(&self, limit: usize) -> Result<Vec<TurnRecord>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, session_id, agent_id, turn_index, provider, model, stage, breakdown_json,
                    input_tokens, cached_input_tokens, reasoning_tokens, code_output_tokens,
                    accepted_diff_tokens, prefill_ms, eval_ms, cost_usd, cloud_equiv_usd,
                    request_sha256, response_sha256, created_at
             FROM turns ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let breakdown_str: String = row.get(7)?;
            let breakdown: TokenBreakdown =
                serde_json::from_str(&breakdown_str).unwrap_or_default();
            Ok(TurnRecord {
                id: row.get(0)?,
                session_id: row.get(1)?,
                agent_id: row.get(2)?,
                turn_index: row.get(3)?,
                provider: row.get(4)?,
                model: row.get(5)?,
                stage: row.get(6)?,
                breakdown,
                usage: TokenUsage {
                    input_tokens: row.get(8)?,
                    cached_input_tokens: row.get(9)?,
                    reasoning_tokens: row.get(10)?,
                    code_output_tokens: row.get(11)?,
                    accepted_diff_tokens: row.get(12)?,
                    prefill_duration_ms: row.get::<_, i64>(13)? as u64,
                    eval_duration_ms: row.get::<_, i64>(14)? as u64,
                    cost_usd: row.get(15)?,
                    cloud_equiv_usd: row.get(16)?,
                },
                request_sha256: row.get(17)?,
                response_sha256: row.get(18)?,
                created_at: row.get(19)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn record_episode(&self, ep: &EpisodeRecord) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO episodes (
                id, session_id, task_summary, base_commit, model, edit_format,
                prompt_files_json, modified_files_json, retry_count, syntax_errors,
                ut_passed, total_tokens, agent_diff, user_correction_diff, consolidated, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                ep.id,
                ep.session_id,
                ep.task_summary,
                ep.base_commit,
                ep.model,
                ep.edit_format.to_string(),
                serde_json::to_string(&ep.prompt_files)?,
                serde_json::to_string(&ep.modified_files)?,
                ep.retry_count,
                ep.syntax_errors,
                i32::from(ep.ut_passed),
                ep.total_tokens,
                ep.agent_diff,
                ep.user_correction_diff,
                i32::from(ep.consolidated),
                ep.created_at
            ],
        )?;
        Ok(())
    }

    pub fn record_user_correction(&self, episode_id: &str, correction_diff: &str) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "UPDATE episodes SET user_correction_diff = ?1, consolidated = 0 WHERE id = ?2",
            params![correction_diff, episode_id],
        )?;
        Ok(())
    }

    pub fn list_unconsolidated_episodes(&self, limit: usize) -> Result<Vec<EpisodeRecord>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, session_id, task_summary, base_commit, model, edit_format,
                    prompt_files_json, modified_files_json, retry_count, syntax_errors,
                    ut_passed, total_tokens, agent_diff, user_correction_diff, consolidated, created_at
             FROM episodes WHERE consolidated = 0 ORDER BY created_at ASC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let fmt_str: String = row.get(5)?;
            let p_json: String = row.get(6)?;
            let m_json: String = row.get(7)?;
            Ok(EpisodeRecord {
                id: row.get(0)?,
                session_id: row.get(1)?,
                task_summary: row.get(2)?,
                base_commit: row.get(3)?,
                model: row.get(4)?,
                edit_format: fmt_str.parse().unwrap_or_default(),
                prompt_files: serde_json::from_str(&p_json).unwrap_or_default(),
                modified_files: serde_json::from_str(&m_json).unwrap_or_default(),
                retry_count: row.get(8)?,
                syntax_errors: row.get(9)?,
                ut_passed: row.get::<_, i32>(10)? != 0,
                total_tokens: row.get(11)?,
                agent_diff: row.get(12)?,
                user_correction_diff: row.get(13)?,
                consolidated: row.get::<_, i32>(14)? != 0,
                created_at: row.get(15)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn mark_episodes_consolidated(&self, episode_ids: &[String]) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        for id in episode_ids {
            conn.execute(
                "UPDATE episodes SET consolidated = 1 WHERE id = ?1",
                params![id],
            )?;
        }
        Ok(())
    }

    pub fn upsert_dream_rule(&self, rule: &DreamRule) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO dream_rules (
                id, scope_glob, rule_text, token_count, utility_score, match_count,
                source_episode_ids_json, active, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                rule.id,
                rule.scope_glob,
                rule.rule_text,
                rule.token_count,
                rule.utility_score,
                rule.match_count,
                serde_json::to_string(&rule.source_episode_ids)?,
                i32::from(rule.active),
                rule.updated_at
            ],
        )?;
        Ok(())
    }

    pub fn list_active_dream_rules(&self) -> Result<Vec<DreamRule>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, scope_glob, rule_text, token_count, utility_score, match_count,
                    source_episode_ids_json, active, updated_at
             FROM dream_rules WHERE active = 1",
        )?;
        let rows = stmt.query_map([], |row| {
            let eps_json: String = row.get(6)?;
            Ok(DreamRule {
                id: row.get(0)?,
                scope_glob: row.get(1)?,
                rule_text: row.get(2)?,
                token_count: row.get(3)?,
                utility_score: row.get(4)?,
                match_count: row.get(5)?,
                source_episode_ids: serde_json::from_str(&eps_json).unwrap_or_default(),
                active: row.get::<_, i32>(7)? != 0,
                updated_at: row.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Selects path-scoped Dream micro-rules strictly within `max_token_budget` (default 200 tokens),
    /// ordered by decayed utility score, incrementing `match_count` on selected rules.
    pub fn select_scoped_rules_within_budget(
        &self,
        target_files: &[String],
        max_token_budget: u32,
    ) -> Result<(Vec<DreamRule>, u32)> {
        let mut active = self.list_active_dream_rules()?;
        let now = Utc::now();
        active.retain(|rule| {
            if rule.scope_glob == "*" || rule.scope_glob == "**/*" {
                return true;
            }
            Glob::new(&rule.scope_glob)
                .ok()
                .map(|g| {
                    let matcher = g.compile_matcher();
                    target_files.iter().any(|f| matcher.is_match(f))
                })
                .unwrap_or(false)
        });
        active.sort_by(|a, b| {
            b.effective_utility(now)
                .partial_cmp(&a.effective_utility(now))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut selected = Vec::new();
        let mut used_tokens = 0u32;
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        for rule in active {
            let cost = rule.token_count.max(1);
            if used_tokens.saturating_add(cost) <= max_token_budget {
                used_tokens += cost;
                conn.execute(
                    "UPDATE dream_rules SET match_count = match_count + 1 WHERE id = ?1",
                    params![rule.id],
                )?;
                selected.push(rule);
            }
        }
        Ok((selected, used_tokens))
    }

    /// Enforces a hard per-scope token ceiling by deactivating lowest-utility overflow rules.
    pub fn enforce_scope_rule_budget(&self, scope_glob: &str, max_tokens: u32) -> Result<usize> {
        let mut rules: Vec<DreamRule> = self
            .list_active_dream_rules()?
            .into_iter()
            .filter(|r| r.scope_glob == scope_glob)
            .collect();
        let now = Utc::now();
        rules.sort_by(|a, b| {
            b.effective_utility(now)
                .partial_cmp(&a.effective_utility(now))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut running_tokens = 0u32;
        let mut evicted = 0usize;
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        for r in rules {
            if running_tokens.saturating_add(r.token_count.max(1)) <= max_tokens {
                running_tokens += r.token_count.max(1);
            } else {
                conn.execute(
                    "UPDATE dream_rules SET active = 0 WHERE id = ?1",
                    params![r.id],
                )?;
                evicted += 1;
            }
        }
        Ok(evicted)
    }

    pub fn upsert_repomap_prior(&self, prior: &RepoMapPrior) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO repomap_priors (file_a, file_b, weight_boost, hit_count, miss_count, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                prior.file_a,
                prior.file_b,
                prior.weight_boost,
                prior.hit_count,
                prior.miss_count,
                Utc::now().to_rfc3339()
            ],
        )?;
        Ok(())
    }

    pub fn list_repomap_priors(&self) -> Result<Vec<RepoMapPrior>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT file_a, file_b, weight_boost, hit_count, miss_count FROM repomap_priors",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(RepoMapPrior {
                file_a: row.get(0)?,
                file_b: row.get(1)?,
                weight_boost: row.get(2)?,
                hit_count: row.get(3)?,
                miss_count: row.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn upsert_learned_model_profile(&self, profile: &LearnedModelProfile) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT OR REPLACE INTO learned_model_profiles (
                model, preferred_edit_format, temperature, num_ctx, thinking_default, evidence_episode_id, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                profile.model,
                profile.preferred_edit_format.to_string(),
                profile.temperature,
                profile.num_ctx,
                i32::from(profile.thinking_default),
                profile.evidence_episode_id,
                profile.updated_at
            ],
        )?;
        Ok(())
    }

    pub fn get_learned_model_profile(&self, model: &str) -> Result<Option<LearnedModelProfile>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.query_row(
            "SELECT model, preferred_edit_format, temperature, num_ctx, thinking_default, evidence_episode_id, updated_at
             FROM learned_model_profiles WHERE model = ?1",
            params![model],
            |row| {
                let fmt: String = row.get(1)?;
                Ok(LearnedModelProfile {
                    model: row.get(0)?,
                    preferred_edit_format: fmt.parse().unwrap_or_default(),
                    temperature: row.get(2)?,
                    num_ctx: row.get(3)?,
                    thinking_default: row.get::<_, i32>(4)? != 0,
                    evidence_episode_id: row.get(5)?,
                    updated_at: row.get(6)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn append_dream_journal(&self, entry: &DreamJournalEntry) -> Result<()> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "INSERT INTO dream_journal (
                id, pass_name, summary, token_delta_est, before_snapshot_json, after_snapshot_json,
                episode_ids_json, reverted, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                entry.id,
                entry.pass_name,
                entry.summary,
                entry.token_delta_est,
                entry.before_snapshot_json,
                entry.after_snapshot_json,
                serde_json::to_string(&entry.episode_ids)?,
                i32::from(entry.reverted),
                entry.created_at
            ],
        )?;
        Ok(())
    }

    pub fn list_dream_journal(&self, limit: usize) -> Result<Vec<DreamJournalEntry>> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT id, pass_name, summary, token_delta_est, before_snapshot_json, after_snapshot_json,
                    episode_ids_json, reverted, created_at
             FROM dream_journal ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            let eps: String = row.get(6)?;
            Ok(DreamJournalEntry {
                id: row.get(0)?,
                pass_name: row.get(1)?,
                summary: row.get(2)?,
                token_delta_est: row.get(3)?,
                before_snapshot_json: row.get(4)?,
                after_snapshot_json: row.get(5)?,
                episode_ids: serde_json::from_str(&eps).unwrap_or_default(),
                reverted: row.get::<_, i32>(7)? != 0,
                created_at: row.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Atomically rolls back active Dream rules to `before_snapshot_json` for a journal entry.
    pub fn revert_dream_journal(&self, journal_id: &str) -> Result<bool> {
        let entry: Option<(String, String, i32)> = {
            let conn = self.conn.lock().expect("ledger mutex poisoned");
            conn.query_row(
                "SELECT pass_name, before_snapshot_json, reverted FROM dream_journal WHERE id = ?1",
                params![journal_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?
        };
        let Some((pass_name, before_json, reverted)) = entry else {
            return Ok(false);
        };
        if reverted != 0 {
            return Ok(false);
        }

        if pass_name == "nrem_rules"
            && let Ok(prev_rules) = serde_json::from_str::<Vec<DreamRule>>(&before_json)
        {
            {
                let conn = self.conn.lock().expect("ledger mutex poisoned");
                conn.execute("UPDATE dream_rules SET active = 0", [])?;
            }
            for rule in &prev_rules {
                self.upsert_dream_rule(rule)?;
            }
        }
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        conn.execute(
            "UPDATE dream_journal SET reverted = 1 WHERE id = ?1",
            params![journal_id],
        )?;
        Ok(true)
    }

    pub fn aggregate_stats(&self) -> Result<LedgerStats> {
        let conn = self.conn.lock().expect("ledger mutex poisoned");
        let (turns, in_tok, cached_tok, reason_tok, code_tok, cost, equiv): (
            i64,
            i64,
            i64,
            i64,
            i64,
            f64,
            f64,
        ) = conn.query_row(
            "SELECT COUNT(*),
                    COALESCE(SUM(input_tokens), 0),
                    COALESCE(SUM(cached_input_tokens), 0),
                    COALESCE(SUM(reasoning_tokens), 0),
                    COALESCE(SUM(code_output_tokens), 0),
                    COALESCE(SUM(cost_usd), 0.0),
                    COALESCE(SUM(cloud_equiv_usd), 0.0)
             FROM turns",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                ))
            },
        )?;
        let episodes: i64 = conn.query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))?;
        let active_rules: i64 = conn.query_row(
            "SELECT COUNT(*) FROM dream_rules WHERE active = 1",
            [],
            |r| r.get(0),
        )?;
        let journal: i64 =
            conn.query_row("SELECT COUNT(*) FROM dream_journal", [], |r| r.get(0))?;

        Ok(LedgerStats {
            total_turns: turns as u64,
            total_episodes: episodes as u64,
            total_input_tokens: in_tok as u64,
            total_cached_input_tokens: cached_tok as u64,
            total_reasoning_tokens: reason_tok as u64,
            total_code_output_tokens: code_tok as u64,
            total_cost_usd: cost,
            total_cloud_equiv_usd: equiv,
            active_dream_rules: active_rules as u64,
            dream_journal_entries: journal as u64,
        })
    }
}
