use crate::coder::{CoderEngine, CoderRunInput};
use crate::config::AgentConfig;
use crate::orchestrator::AgentOrchestrator;
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{
        Html,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use chamfer_llm::{PricingRegistry, ProviderRouter, VllmMlxManager};
use chamfer_memory::AgentMemoryStore;
use chamfer_policy::ApprovalDecision;
use chamfer_tools::{
    DeclarativeConnector, GMAIL_KEYCHAIN_SERVICE, GmailConnector, LocalWorkspaceConnector,
    McpServerConfig, McpStdioConnector, SlackConnector, ToolExecutor, ToolRegistry, write_secret,
};
use futures::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use uuid::Uuid;

#[derive(Clone)]
pub struct PendingOAuth {
    pub code_verifier: String,
    pub client_id: String,
    pub redirect_uri: String,
}

#[derive(Clone)]
pub struct AppState {
    pub agent: Arc<AgentOrchestrator>,
    pub coder: CoderEngine,
    pub active_experience: Arc<RwLock<String>>,
    pub connectors_dir: PathBuf,
    pub config_path: PathBuf,
    pub config: Arc<RwLock<AgentConfig>>,
    pub gmail: Option<Arc<GmailConnector>>,
    pub slack: Option<Arc<SlackConnector>>,
    pub local: Option<Arc<LocalWorkspaceConnector>>,
    pub pending_oauth: Arc<Mutex<HashMap<String, PendingOAuth>>>,
}

impl AppState {
    pub fn for_testing(agent: Arc<AgentOrchestrator>, dir: PathBuf) -> Self {
        Self {
            agent,
            coder: CoderEngine::new(),
            active_experience: Arc::new(RwLock::new("assistant".into())),
            connectors_dir: dir.join("connectors"),
            config_path: dir.join("agent.toml"),
            config: Arc::new(RwLock::new(AgentConfig::default())),
            gmail: None,
            slack: None,
            local: None,
            pending_oauth: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

/// Builds a complete runtime `AppState` from `AgentConfig` — shared by both the standalone
/// `chamfer-agentd` CLI binary and the embedded macOS single-executable `ChamferAgentApp`.
pub async fn build_runtime_state(
    cfg: AgentConfig,
    config_path: PathBuf,
    memory_db_override: Option<PathBuf>,
) -> Result<AppState> {
    let db_path = memory_db_override.unwrap_or_else(AgentMemoryStore::default_path);
    let memory = AgentMemoryStore::open(db_path)?;

    let tools = ToolRegistry::new();
    let gmail = Arc::new(GmailConnector::new(cfg.demo_mode));
    let slack = Arc::new(SlackConnector::new(cfg.demo_mode));
    let local = Arc::new(LocalWorkspaceConnector::new_with_mode(
        AgentConfig::default_notes_dir(),
        cfg.demo_mode,
    ));
    tools.register(gmail.clone());
    tools.register(slack.clone());
    tools.register(local.clone());

    let conn_dir = AgentConfig::default_connectors_dir();
    let loaded = tools.load_declarative_dir(&conn_dir);
    if !loaded.is_empty() {
        tracing::info!("Loaded declarative TOML connectors: {:?}", loaded);
    }

    for mcp_cfg in &cfg.mcp_servers {
        match McpStdioConnector::connect(mcp_cfg.clone()).await {
            Ok(conn) => {
                tracing::info!(
                    id = %mcp_cfg.id,
                    tools = conn.tools().len(),
                    "Connected Seatbelt-confined MCP stdio server"
                );
                tools.register(Arc::new(conn));
            }
            Err(err) => {
                tracing::warn!(id = %mcp_cfg.id, "Skipping unreachable MCP server: {err}");
            }
        }
    }

    let pricing = PricingRegistry::load_builtin()?;
    let router = ProviderRouter::new(pricing, None).with_offline(cfg.offline);
    let llm = router
        .resolve(&cfg.model)
        .with_context(|| format!("failed to resolve LLM provider for `{}`", cfg.model))?;

    let policy = cfg.build_policy();
    let agent = Arc::new(AgentOrchestrator::new(
        &cfg.model, llm, tools, memory, policy,
    ));

    let initial_exp = if cfg.default_experience == "coder" {
        "coder".to_string()
    } else {
        "assistant".to_string()
    };

    Ok(AppState {
        agent,
        coder: CoderEngine::new(),
        active_experience: Arc::new(RwLock::new(initial_exp)),
        connectors_dir: conn_dir,
        config_path,
        config: Arc::new(RwLock::new(cfg)),
        gmail: Some(gmail),
        slack: Some(slack),
        local: Some(local),
        pending_oauth: Arc::new(Mutex::new(HashMap::new())),
    })
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/health", get(health))
        .route("/v1/events", get(sse_events))
        .route("/v1/config", get(get_config).put(update_config))
        .route("/v1/experience/switch", post(switch_experience))
        .route("/v1/coder/state", get(coder_state))
        .route("/v1/coder/open", post(coder_open_repo))
        .route("/v1/coder/plan", post(coder_plan_task))
        .route("/v1/coder/run", post(coder_run_task))
        .route("/v1/coder/clear", post(coder_clear_chat))
        .route("/v1/coder/dream", post(coder_run_dream))
        .route("/v1/goals", get(list_goals).post(submit_goal))
        .route("/v1/goals/{id}", get(get_goal))
        .route("/v1/approvals", get(list_approvals))
        .route("/v1/approvals/{id}/decide", post(decide_approval))
        .route("/v1/connectors", get(list_connectors))
        .route("/v1/connectors/secret", post(save_connector_secret))
        .route(
            "/v1/connectors/declarative",
            post(install_declarative_connector),
        )
        .route("/v1/mcp/add", post(add_mcp_server))
        .route("/v1/oauth/gmail/start", post(start_gmail_oauth))
        .route("/v1/oauth/gmail/callback", get(gmail_oauth_callback))
        .route("/v1/memory", get(list_memory).post(upsert_memory))
        .route("/v1/memory/{id}", delete(delete_memory))
        .route("/v1/dream/stats", get(dream_stats))
        .route("/v1/dream/run", post(run_dream))
        .route("/v1/audit", get(list_audit))
        .with_state(state)
}

async fn health(State(st): State<AppState>) -> Json<Value> {
    let pending_approvals = st.agent.approvals.list(true).len();
    let connectors = st.agent.tools.list_connectors();
    let dream = st.agent.memory.dream_stats().ok();
    let cfg = st.config.read().expect("config lock poisoned").clone();
    let active_experience = st
        .active_experience
        .read()
        .expect("experience lock poisoned")
        .clone();
    let mlx_status = VllmMlxManager::default().status().await;
    Json(json!({
        "status": "ok",
        "service": "chamfer-agentd",
        "active_experience": active_experience,
        "model": st.agent.model_spec(),
        "coder_model": cfg.coder_model,
        "mlx_running": mlx_status.running,
        "mlx_active_models": mlx_status.active_models,
        "demo_mode": cfg.demo_mode,
        "offline": cfg.offline,
        "pending_approvals": pending_approvals,
        "connectors": connectors.len(),
        "tools": st.agent.tools.all_tools().len(),
        "dream": dream,
    }))
}

#[derive(Deserialize)]
struct SwitchExperienceBody {
    experience: String,
    #[serde(default)]
    skip_mlx_swap: bool,
}

/// Switches between `"assistant"` and `"coder"` experiences, cleanly swapping the single
/// active MLX slot on 16 GB Apple Silicon Macs (`chamfer-assistant-30b-k64-v1` <-> `chamfer-qwen3-coder-30b-k64-v1`).
async fn switch_experience(
    State(st): State<AppState>,
    Json(body): Json<SwitchExperienceBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let exp = match body.experience.trim().to_ascii_lowercase().as_str() {
        "coder" | "coding" => "coder".to_string(),
        "assistant" | "agent" => "assistant".to_string(),
        other => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"error": format!("unknown experience `{other}` (use `assistant` or `coder`)")}),
                ),
            ));
        }
    };

    *st.active_experience
        .write()
        .expect("experience lock poisoned") = exp.clone();

    let cfg = st.config.read().expect("config lock poisoned").clone();
    let target_model = if exp == "coder" {
        cfg.coder_model.clone()
    } else {
        cfg.model.clone()
    };

    let mut swap_triggered = false;
    if !body.skip_mlx_swap && cfg.auto_start_mlx && target_model.starts_with("vllm/") {
        swap_triggered = true;
        let model_for_bg = target_model.clone();
        tokio::spawn(async move {
            let (_, model_id) = PricingRegistry::split_model_spec(&model_for_bg);
            if let Ok(pricing) = PricingRegistry::load_builtin() {
                let mgr = VllmMlxManager::default();
                let cur = mgr.status().await;
                if !(cur.running && cur.active_models.iter().any(|m| m == &model_id)) {
                    let _ = mgr
                        .ensure_speculative_serving_with_progress(
                            &model_id,
                            None,
                            true,
                            &pricing,
                            |_| {},
                        )
                        .await;
                }
            }
        });
    }

    Ok(Json(json!({
        "status": "switched",
        "active_experience": exp,
        "target_model": target_model,
        "mlx_swap_triggered": swap_triggered
    })))
}

async fn coder_state(State(st): State<AppState>) -> Json<Value> {
    let cfg = st.config.read().expect("config lock poisoned").clone();
    let mlx = VllmMlxManager::default().status().await;
    Json(json!({
        "coder_model": cfg.coder_model,
        "active_repo": st.coder.active_repo(),
        "recent_repos": cfg.recent_repos,
        "runs": st.coder.list_runs(),
        "mlx_running": mlx.running,
        "mlx_active_models": mlx.active_models,
    }))
}

#[derive(Deserialize)]
struct OpenRepoBody {
    repo_path: String,
}

async fn coder_open_repo(
    State(st): State<AppState>,
    Json(body): Json<OpenRepoBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let overview = st
        .coder
        .open_repo(&PathBuf::from(&body.repo_path))
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })?;

    let updated_cfg = {
        let mut guard = st.config.write().expect("config lock poisoned");
        guard.push_recent_repo(&overview.repo_path);
        guard.clone()
    };
    let _ = updated_cfg.save(&st.config_path);

    Ok(Json(json!({
        "repo": overview,
        "recent_repos": updated_cfg.recent_repos
    })))
}

#[derive(Deserialize)]
struct PlanTaskBody {
    repo_path: Option<String>,
    prompt: String,
}

async fn coder_plan_task(
    State(st): State<AppState>,
    Json(body): Json<PlanTaskBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let target = match body.repo_path.as_deref() {
        Some(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => match st.coder.active_repo() {
            Some(ov) => PathBuf::from(ov.repo_path),
            None => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "Open a project folder first"})),
                ));
            }
        },
    };
    let cfg = st.config.read().expect("config lock poisoned").clone();
    st.coder
        .plan_task(&target, &body.prompt, &cfg.coder_model, cfg.offline)
        .await
        .map(Json)
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn coder_run_task(
    State(st): State<AppState>,
    Json(body): Json<CoderRunInput>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.prompt.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt must not be empty"})),
        ));
    }
    let cfg = st.config.read().expect("config lock poisoned").clone();
    let rec = st
        .coder
        .run_task(body, &cfg.coder_model, cfg.offline)
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;

    let _ = st.agent.memory.record_audit(
        None,
        "coder_run",
        Some(&rec.execution_mode),
        Some(&rec.status),
        false,
        &format!(
            "repo={} files={:?} tokens={} verified={:?}",
            rec.repo_path, rec.files_changed, rec.total_tokens, rec.verified_ok
        ),
    );
    Ok(Json(serde_json::to_value(rec).unwrap_or_default()))
}

#[derive(Deserialize)]
struct RepoOnlyBody {
    repo_path: Option<String>,
}

async fn coder_clear_chat(
    State(st): State<AppState>,
    Json(body): Json<RepoOnlyBody>,
) -> Json<Value> {
    let key = body
        .repo_path
        .or_else(|| st.coder.active_repo().map(|r| r.repo_path))
        .unwrap_or_default();
    if !key.is_empty() {
        st.coder.clear_conversation(&key);
    }
    Json(json!({"status": "cleared", "repo_path": key}))
}

async fn coder_run_dream(
    State(st): State<AppState>,
    Json(body): Json<RepoOnlyBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let target = match body.repo_path.as_deref() {
        Some(p) if !p.trim().is_empty() => PathBuf::from(p),
        _ => match st.coder.active_repo() {
            Some(ov) => PathBuf::from(ov.repo_path),
            None => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "Open a project folder first"})),
                ));
            }
        },
    };
    let cfg = st.config.read().expect("config lock poisoned").clone();
    st.coder
        .run_code_dream(&target, &cfg.coder_model, cfg.offline)
        .await
        .map(Json)
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn get_config(State(st): State<AppState>) -> Json<Value> {
    let cfg = st.config.read().expect("config lock poisoned").clone();
    Json(json!({
        "config": cfg,
        "config_path": st.config_path.display().to_string(),
        "recommended_models": [
            "vllm/chamfer-assistant-30b-k64-v1",
            "vllm/chamfer-qwen3-coder-30b-k64-v1",
            "vllm/chamfer-qwen2.5-coder-14b-v2",
            "vllm/chamfer-qwen3.5-4b-reasoner-v1",
            "ollama/qwen3.5:9b",
            "gemini/gemini-flash-latest"
        ]
    }))
}

async fn update_config(
    State(st): State<AppState>,
    Json(new_cfg): Json<AgentConfig>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let prev = st.config.read().expect("config lock poisoned").clone();
    if new_cfg.model != prev.model || new_cfg.offline != prev.offline {
        let pricing = PricingRegistry::load_builtin().map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;
        let router = ProviderRouter::new(pricing, None).with_offline(new_cfg.offline);
        let llm = router.resolve(&new_cfg.model).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })?;
        st.agent.set_model_and_llm(new_cfg.model.clone(), llm);
    }

    st.agent.set_policy(new_cfg.build_policy());
    if let Some(ref g) = st.gmail {
        g.set_demo_mode(new_cfg.demo_mode);
    }
    if let Some(ref s) = st.slack {
        s.set_demo_mode(new_cfg.demo_mode);
    }
    if let Some(ref l) = st.local {
        l.set_demo_mode(new_cfg.demo_mode);
    }

    new_cfg.save(&st.config_path).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?;
    *st.config.write().expect("config lock poisoned") = new_cfg.clone();

    let _ = st.agent.memory.record_audit(
        None,
        "config_updated",
        None,
        None,
        false,
        &format!(
            "model={} demo={} offline={} local_write_approval={} denied={:?}",
            new_cfg.model,
            new_cfg.demo_mode,
            new_cfg.offline,
            new_cfg.require_approval_for_local_write,
            new_cfg.denied_tools
        ),
    );

    Ok(Json(json!({
        "status": "saved",
        "config": new_cfg,
        "config_path": st.config_path.display().to_string()
    })))
}

async fn add_mcp_server(
    State(st): State<AppState>,
    Json(mcp_cfg): Json<McpServerConfig>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let conn = McpStdioConnector::connect(mcp_cfg.clone())
        .await
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })?;
    let status = conn.status();
    st.agent.tools.register(Arc::new(conn));

    let updated_cfg = {
        let mut guard = st.config.write().expect("config lock poisoned");
        guard.mcp_servers.retain(|m| m.id != mcp_cfg.id);
        guard.mcp_servers.push(mcp_cfg);
        guard.clone()
    };
    let _ = updated_cfg.save(&st.config_path);

    Ok(Json(json!({
        "status": "connected",
        "connector": status
    })))
}

#[derive(Deserialize)]
struct GmailOAuthStartBody {
    client_id: Option<String>,
    redirect_base: Option<String>,
}

async fn start_gmail_oauth(
    State(st): State<AppState>,
    Json(body): Json<GmailOAuthStartBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client_id = body
        .client_id
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            st.config
                .read()
                .expect("config lock poisoned")
                .gmail_oauth_client_id
                .clone()
        })
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": "Set `gmail_oauth_client_id` in Settings (Google Cloud Desktop OAuth Client ID) or paste an access token directly."
                })),
            )
        })?;

    let state_tok = Uuid::new_v4().simple().to_string();
    let code_verifier = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let challenge_hash = Sha256::digest(code_verifier.as_bytes());
    let code_challenge = base64url_no_pad(&challenge_hash);

    let base = body
        .redirect_base
        .unwrap_or_else(|| "http://127.0.0.1:7878".into());
    let redirect_uri = format!("{}/v1/oauth/gmail/callback", base.trim_end_matches('/'));

    st.pending_oauth
        .lock()
        .expect("oauth lock poisoned")
        .insert(
            state_tok.clone(),
            PendingOAuth {
                code_verifier,
                client_id: client_id.clone(),
                redirect_uri: redirect_uri.clone(),
            },
        );

    let scope = "https://www.googleapis.com/auth/gmail.readonly%20https://www.googleapis.com/auth/gmail.compose%20https://www.googleapis.com/auth/gmail.send%20https://www.googleapis.com/auth/gmail.modify";
    let auth_url = format!(
        "https://accounts.google.com/o/oauth2/v2/auth?response_type=code&client_id={}&redirect_uri={}&scope={}&state={}&code_challenge={}&code_challenge_method=S256&access_type=offline&prompt=consent",
        url_encode(&client_id),
        url_encode(&redirect_uri),
        scope,
        state_tok,
        code_challenge
    );
    Ok(Json(json!({
        "auth_url": auth_url,
        "state": state_tok,
        "redirect_uri": redirect_uri
    })))
}

#[derive(Deserialize)]
struct OAuthCallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
}

async fn gmail_oauth_callback(
    State(st): State<AppState>,
    Query(q): Query<OAuthCallbackQuery>,
) -> Html<String> {
    if let Some(err) = q.error {
        return Html(format!(
            "<html><body style='font-family:-apple-system;padding:32px'><h2>Google Sign-In Cancelled</h2><p>{err}</p></body></html>"
        ));
    }
    let (Some(code), Some(state_tok)) = (q.code, q.state) else {
        return Html("<html><body style='font-family:-apple-system;padding:32px'><h2>Missing OAuth parameters</h2></body></html>".into());
    };
    let pending = st
        .pending_oauth
        .lock()
        .expect("oauth lock poisoned")
        .remove(&state_tok);
    let Some(pending) = pending else {
        return Html("<html><body style='font-family:-apple-system;padding:32px'><h2>Expired or invalid OAuth state</h2></body></html>".into());
    };

    let client = reqwest::Client::new();
    let form_body = format!(
        "grant_type=authorization_code&code={}&client_id={}&code_verifier={}&redirect_uri={}",
        url_encode(&code),
        url_encode(&pending.client_id),
        url_encode(&pending.code_verifier),
        url_encode(&pending.redirect_uri),
    );
    let resp = client
        .post("https://oauth2.googleapis.com/token")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body(form_body)
        .send()
        .await;

    match resp {
        Ok(r) if r.status().is_success() => {
            if let Ok(val) = r.json::<Value>().await
                && let Some(tok) = val.get("access_token").and_then(Value::as_str)
            {
                let _ = write_secret(GMAIL_KEYCHAIN_SERVICE, tok);
                return Html(
                    "<html><body style='font-family:-apple-system;padding:32px'><h2>Connected to Gmail!</h2><p>Your OAuth token has been saved securely in macOS Keychain (<code>chamfer.gmail.token</code>). You can close this browser tab and return to Chamfer Agent.</p></body></html>"
                        .into(),
                );
            }
            Html("<html><body style='font-family:-apple-system;padding:32px'><h2>Token response missing access_token</h2></body></html>".into())
        }
        Ok(r) => {
            let txt = r.text().await.unwrap_or_default();
            Html(format!(
                "<html><body style='font-family:-apple-system;padding:32px'><h2>OAuth Exchange Failed</h2><pre>{txt}</pre></body></html>"
            ))
        }
        Err(e) => Html(format!(
            "<html><body style='font-family:-apple-system;padding:32px'><h2>Network Error</h2><p>{e}</p></body></html>"
        )),
    }
}

fn base64url_no_pad(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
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

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

async fn sse_events(
    State(st): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = st.agent.subscribe();
    let stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let payload = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".into());
                    return Some((Ok(Event::default().data(payload)), rx));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[derive(Deserialize)]
struct SubmitGoalBody {
    prompt: String,
}

async fn submit_goal(
    State(st): State<AppState>,
    Json(body): Json<SubmitGoalBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.prompt.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt must not be empty"})),
        ));
    }
    match st.agent.run_goal(body.prompt).await {
        Ok(goal) => Ok(Json(serde_json::to_value(goal).unwrap_or_default())),
        Err(err) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": err.to_string()})),
        )),
    }
}

async fn list_goals(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .list_goals(50)
        .map(|g| Json(json!({ "goals": g })))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn get_goal(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    match st.agent.memory.get_goal(&id) {
        Ok(Some(g)) => Ok(Json(serde_json::to_value(g).unwrap_or_default())),
        Ok(None) => Err((
            StatusCode::NOT_FOUND,
            Json(json!({"error": "goal not found"})),
        )),
        Err(e) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )),
    }
}

#[derive(Deserialize)]
struct ApprovalsQuery {
    #[serde(default)]
    pending_only: bool,
}

async fn list_approvals(
    State(st): State<AppState>,
    Query(q): Query<ApprovalsQuery>,
) -> Json<Value> {
    Json(json!({ "approvals": st.agent.approvals.list(q.pending_only) }))
}

async fn decide_approval(
    State(st): State<AppState>,
    Path(id): Path<String>,
    Json(decision): Json<ApprovalDecision>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    match st.agent.decide_approval(&id, decision).await {
        Ok((req, output)) => Ok(Json(json!({ "approval": req, "execution_output": output }))),
        Err(err) => Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": err.to_string()})),
        )),
    }
}

async fn list_connectors(State(st): State<AppState>) -> Json<Value> {
    Json(json!({
        "connectors": st.agent.tools.list_connectors(),
        "tools": st.agent.tools.all_tools(),
    }))
}

#[derive(Deserialize)]
struct SecretBody {
    keychain_service: String,
    token: String,
}

async fn save_connector_secret(
    Json(body): Json<SecretBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    write_secret(&body.keychain_service, &body.token)
        .map(|_| Json(json!({"status": "saved_to_keychain", "service": body.keychain_service})))
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })
}

#[derive(Deserialize)]
struct DeclarativeBody {
    filename: String,
    toml_content: String,
}

async fn install_declarative_connector(
    State(st): State<AppState>,
    Json(body): Json<DeclarativeBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let conn = DeclarativeConnector::from_toml_str(&body.toml_content).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
    })?;
    let safe_name: String = body
        .filename
        .chars()
        .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .collect();
    let final_name = if safe_name.ends_with(".toml") {
        safe_name
    } else {
        format!("{safe_name}.toml")
    };
    let _ = std::fs::create_dir_all(&st.connectors_dir);
    let path = st.connectors_dir.join(&final_name);
    std::fs::write(&path, &body.toml_content).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
    })?;
    let status = conn.status();
    st.agent.tools.register(Arc::new(conn));
    Ok(Json(
        json!({"status": "installed", "path": path.display().to_string(), "connector": status}),
    ))
}

#[derive(Deserialize)]
struct MemoryQuery {
    domain: Option<String>,
    q: Option<String>,
}

async fn list_memory(
    State(st): State<AppState>,
    Query(mq): Query<MemoryQuery>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let facts = st
        .agent
        .memory
        .list_facts(mq.domain.as_deref())
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;
    let episodes = st
        .agent
        .memory
        .search_episodes(mq.q.as_deref().unwrap_or(""), None, 12)
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;
    Ok(Json(json!({ "facts": facts, "episodes": episodes })))
}

#[derive(Deserialize)]
struct UpsertMemoryBody {
    id: Option<String>,
    domain: String,
    fact_text: String,
    #[serde(default = "default_user_source")]
    source: String,
    #[serde(default = "default_conf")]
    confidence: f64,
}

fn default_user_source() -> String {
    "user".into()
}
fn default_conf() -> f64 {
    0.95
}

async fn upsert_memory(
    State(st): State<AppState>,
    Json(body): Json<UpsertMemoryBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .upsert_fact(
            body.id.as_deref(),
            &body.domain,
            &body.fact_text,
            &body.source,
            body.confidence,
        )
        .map(|f| Json(serde_json::to_value(f).unwrap_or_default()))
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn delete_memory(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .delete_fact(&id)
        .map(|deleted| Json(json!({ "deleted": deleted, "id": id })))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn dream_stats(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .dream_stats()
        .map(|s| Json(serde_json::to_value(s).unwrap_or_default()))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn run_dream(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .run_dream_pass()
        .map(|r| Json(serde_json::to_value(r).unwrap_or_default()))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn list_audit(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .list_audit(100)
        .map(|entries| Json(json!({ "audit": entries })))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}
