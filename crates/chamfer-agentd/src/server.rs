use crate::orchestrator::AgentOrchestrator;
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    response::sse::{Event, KeepAlive, Sse},
    routing::{delete, get, post},
};
use chamfer_policy::ApprovalDecision;
use chamfer_tools::{DeclarativeConnector, ToolExecutor, write_secret};
use futures::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub struct AppState {
    pub agent: Arc<AgentOrchestrator>,
    pub connectors_dir: PathBuf,
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/health", get(health))
        .route("/v1/events", get(sse_events))
        .route("/v1/goals", get(list_goals).post(submit_goal))
        .route("/v1/goals/{id}", get(get_goal))
        .route("/v1/approvals", get(list_approvals))
        .route("/v1/approvals/{id}/decide", post(decide_approval))
        .route("/v1/connectors", get(list_connectors))
        .route("/v1/connectors/secret", post(save_connector_secret))
        .route("/v1/connectors/declarative", post(install_declarative_connector))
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
    Json(json!({
        "status": "ok",
        "service": "chamfer-agentd",
        "model": st.agent.model_spec,
        "pending_approvals": pending_approvals,
        "connectors": connectors.len(),
        "tools": st.agent.tools.all_tools().len(),
        "dream": dream,
    }))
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
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))
}

async fn get_goal(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    match st.agent.memory.get_goal(&id) {
        Ok(Some(g)) => Ok(Json(serde_json::to_value(g).unwrap_or_default())),
        Ok(None) => Err((StatusCode::NOT_FOUND, Json(json!({"error": "goal not found"})))),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()})))),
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
        Err(err) => Err((StatusCode::BAD_REQUEST, Json(json!({"error": err.to_string()})))),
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
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))))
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
    let conn = DeclarativeConnector::from_toml_str(&body.toml_content)
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))))?;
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
    std::fs::write(&path, &body.toml_content)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))?;
    let status = conn.status();
    st.agent.tools.register(Arc::new(conn));
    Ok(Json(json!({"status": "installed", "path": path.display().to_string(), "connector": status})))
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
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))?;
    let episodes = st
        .agent
        .memory
        .search_episodes(mq.q.as_deref().unwrap_or(""), None, 12)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))?;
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
        .map_err(|e| (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))))
}

async fn delete_memory(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .delete_fact(&id)
        .map(|deleted| Json(json!({ "deleted": deleted, "id": id })))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))
}

async fn dream_stats(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .dream_stats()
        .map(|s| Json(serde_json::to_value(s).unwrap_or_default()))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))
}

async fn run_dream(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .run_dream_pass()
        .map(|r| Json(serde_json::to_value(r).unwrap_or_default()))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))
}

async fn list_audit(State(st): State<AppState>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .list_audit(100)
        .map(|entries| Json(json!({ "audit": entries })))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))))
}
