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
use chamfer_llm::{
    FERMION_INSTALL_COMMAND, FermionManager, PricingRegistry, ProviderRouter, VllmMlxManager,
    find_fermion_binary, find_vllm_mlx_binary, is_fermion_model_cached, normalize_fermion_model_id,
    normalize_hf_model_id, prefers_standard_vllm_mlx_server, resolve_local_fused_or_textonly_dir,
};
use chamfer_memory::AgentMemoryStore;
use chamfer_policy::ApprovalDecision;
use chamfer_tools::{
    DeclarativeConnector, GMAIL_ENV_VAR, GMAIL_KEYCHAIN_SERVICE, GmailConnector,
    LocalWorkspaceConnector, McpServerConfig, McpStdioConnector, SLACK_ENV_VAR,
    SLACK_KEYCHAIN_SERVICE, SlackConnector, ToolExecutor, ToolRegistry, delete_secret, read_secret,
    write_secret,
};
use futures::stream::{self, Stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    /// `"idle"` | `"starting"` | `"ready"` | `"missing_runtime"` | `"error"`
    pub state: String,
    pub target_model: String,
    pub message: String,
    pub vllm_mlx_installed: bool,
    pub model_cached_locally: bool,
    pub install_command: Option<String>,
}

impl RuntimeStatus {
    pub fn probe_initial(target_model: &str) -> Self {
        let vllm_installed = is_vllm_mlx_installed();
        let fermion_installed = find_fermion_binary().is_some();
        let (_, model_id) = PricingRegistry::split_model_spec(target_model);
        let cached = if target_model.starts_with("fermion/") {
            is_fermion_model_cached(&model_id)
        } else {
            is_model_cached_locally(&model_id)
        };
        if target_model.starts_with("fermion/") {
            if !fermion_installed {
                Self {
                    state: "missing_runtime".into(),
                    target_model: target_model.to_string(),
                    message: format!(
                        "Fermion Metal runtime (`fermion`) is not installed. Run `{FERMION_INSTALL_COMMAND}` in Terminal, or switch models in Settings."
                    ),
                    vllm_mlx_installed: false,
                    model_cached_locally: cached,
                    install_command: Some(FERMION_INSTALL_COMMAND.into()),
                }
            } else {
                Self {
                    state: "idle".into(),
                    target_model: target_model.to_string(),
                    message: if cached {
                        "Fermion Neutrino-2 cached on disk (4.84 GB) — loads into Metal in ~1s."
                            .into()
                    } else {
                        "Ready — first launch downloads Neutrino-2 (~4.84 GB) and loads into Metal."
                            .into()
                    },
                    vllm_mlx_installed: true,
                    model_cached_locally: cached,
                    install_command: None,
                }
            }
        } else if target_model.starts_with("vllm/") && !vllm_installed {
            Self {
                state: "missing_runtime".into(),
                target_model: target_model.to_string(),
                message: "Local Apple Silicon MLX runtime (`vllm-mlx`) is not installed. Run `uv tool install vllm-mlx` in Terminal, or switch to Ollama / Gemini in Settings.".into(),
                vllm_mlx_installed: false,
                model_cached_locally: cached,
                install_command: Some("uv tool install vllm-mlx".into()),
            }
        } else {
            Self {
                state: "idle".into(),
                target_model: target_model.to_string(),
                message: if cached {
                    "Local model cached on disk — will load into Apple Silicon Metal (~6–10s) when you pick a workspace.".into()
                } else {
                    "Ready — selecting a workspace will download (~7.46 GiB once) and load the local model.".into()
                },
                vllm_mlx_installed: vllm_installed,
                model_cached_locally: cached,
                install_command: if vllm_installed {
                    None
                } else {
                    Some("uv tool install vllm-mlx".into())
                },
            }
        }
    }
}

pub fn is_vllm_mlx_installed() -> bool {
    if find_vllm_mlx_binary().is_some() {
        return true;
    }
    if let Ok(home) = std::env::var("HOME") {
        let uv_py = PathBuf::from(&home).join(".local/share/uv/tools/vllm-mlx/bin/python");
        if uv_py.is_file() {
            return true;
        }
    }
    false
}

fn is_model_cached_locally(raw_model_id: &str) -> bool {
    let norm = normalize_hf_model_id(raw_model_id);
    if resolve_local_fused_or_textonly_dir(&norm).is_some() {
        return true;
    }
    if let Ok(home) = std::env::var("HOME") {
        let hub = PathBuf::from(home).join(".cache/huggingface/hub");
        let slug = format!("models--{}", norm.replace('/', "--"));
        if hub.join(slug).is_dir() {
            return true;
        }
    }
    false
}

#[derive(Clone)]
pub struct PendingOAuth {
    pub code_verifier: String,
    pub client_id: String,
    pub client_secret: Option<String>,
    pub redirect_uri: String,
}

#[derive(Clone)]
pub struct AppState {
    pub agent: Arc<AgentOrchestrator>,
    pub coder: CoderEngine,
    pub active_experience: Arc<RwLock<String>>,
    pub runtime: Arc<RwLock<RuntimeStatus>>,
    pub mlx_warmup_lock: Arc<tokio::sync::Mutex<()>>,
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
        let model = agent.model_spec();
        Self {
            agent,
            coder: CoderEngine::new(),
            active_experience: Arc::new(RwLock::new("assistant".into())),
            runtime: Arc::new(RwLock::new(RuntimeStatus::probe_initial(&model))),
            mlx_warmup_lock: Arc::new(tokio::sync::Mutex::new(())),
            connectors_dir: dir.join("connectors"),
            config_path: dir.join("agent.toml"),
            config: Arc::new(RwLock::new(AgentConfig::default())),
            gmail: None,
            slack: None,
            local: None,
            pending_oauth: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn update_runtime(&self, state: &str, target_model: &str, message: String) {
        let is_fermion = target_model.starts_with("fermion/");
        let runtime_installed = if is_fermion {
            find_fermion_binary().is_some()
        } else {
            is_vllm_mlx_installed()
        };
        let (_, model_id) = PricingRegistry::split_model_spec(target_model);
        let cached = if is_fermion {
            is_fermion_model_cached(&model_id)
        } else {
            is_model_cached_locally(&model_id)
        };
        let install_command = if runtime_installed {
            None
        } else if is_fermion {
            Some(FERMION_INSTALL_COMMAND.into())
        } else {
            Some("uv tool install vllm-mlx".into())
        };
        let status = RuntimeStatus {
            state: state.to_string(),
            target_model: target_model.to_string(),
            message: message.clone(),
            vllm_mlx_installed: runtime_installed,
            model_cached_locally: cached,
            install_command,
        };
        *self.runtime.write().expect("runtime lock poisoned") = status;
        let _ = self
            .agent
            .events_tx
            .send(crate::orchestrator::AgentEvent::RuntimeUpdated {
                state: state.to_string(),
                target_model: target_model.to_string(),
                message,
            });
    }

    pub fn is_testing_mode(&self) -> bool {
        self.gmail.is_none()
    }
}

/// Spawns a tracked background local-runtime startup / single-slot model swap (`vllm-mlx` or
/// `fermion serve`) and streams live progress updates to `AppState.runtime` + SSE `/v1/events`.
pub fn spawn_mlx_warmup(st: AppState, target_model: String) -> bool {
    let is_fermion = target_model.starts_with("fermion/");
    let is_vllm = target_model.starts_with("vllm/");
    if !is_vllm && !is_fermion {
        st.update_runtime(
            "ready",
            &target_model,
            format!("Using external/local provider `{target_model}`."),
        );
        return false;
    }
    if is_fermion && find_fermion_binary().is_none() {
        st.update_runtime(
            "missing_runtime",
            &target_model,
            format!(
                "Fermion Metal runtime (`fermion`) is not installed. Run `{FERMION_INSTALL_COMMAND}` in Terminal, or switch models in Settings."
            ),
        );
        return false;
    }
    if is_vllm && !is_vllm_mlx_installed() {
        st.update_runtime(
            "missing_runtime",
            &target_model,
            "Local MLX runtime (`vllm-mlx`) is not installed. Run `uv tool install vllm-mlx` in Terminal, or switch to Ollama / Gemini in Settings.".into(),
        );
        return false;
    }

    // Deduplicate concurrent warmup requests for the exact same model (prevents double-spawning on port 8000!)
    {
        let cur_rt = st.runtime.read().expect("runtime lock poisoned");
        if cur_rt.state == "starting" && cur_rt.target_model == target_model {
            return true;
        }
    }

    let (_, model_id) = PricingRegistry::split_model_spec(&target_model);
    let initial_msg = if is_fermion {
        if is_fermion_model_cached(&model_id) {
            format!("Loading Fermion `{model_id}` into Apple Silicon Metal (~1s)...")
        } else {
            format!(
                "First launch: downloading Fermion `{model_id}` (~4.84 GB) & loading into Metal..."
            )
        }
    } else if is_model_cached_locally(&model_id) {
        format!("Loading `{model_id}` into Apple Silicon Metal (~4–10s)...")
    } else {
        let low = model_id.to_ascii_lowercase();
        let approx_size = if low.contains("4b") {
            "~2.21 GiB"
        } else if low.contains("9b") {
            "~4.69 GiB"
        } else if low.contains("14b") {
            "~6.41 GiB"
        } else {
            "~7.46 GiB"
        };
        format!(
            "First launch: downloading `{model_id}` ({approx_size}) from Hugging Face Hub & loading into Metal..."
        )
    };
    st.update_runtime("starting", &target_model, initial_msg);

    tokio::spawn(async move {
        let _guard = st.mlx_warmup_lock.lock().await;
        let Ok(pricing) = PricingRegistry::load_builtin() else {
            st.update_runtime(
                "error",
                &target_model,
                "Failed to load Chamfer pricing registry.".into(),
            );
            return;
        };
        if is_fermion {
            let norm_id = normalize_fermion_model_id(&model_id);
            let fmgr = FermionManager::default();
            let cur = fmgr.status().await;
            if cur.running
                && cur
                    .active_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(&norm_id))
            {
                st.update_runtime(
                    "ready",
                    &target_model,
                    format!("Fermion Metal ready: {norm_id}"),
                );
                return;
            }
            let st_cb = st.clone();
            let target_cb = target_model.clone();
            match fmgr
                .ensure_serving_with_progress(&norm_id, true, &pricing, |msg| {
                    st_cb.update_runtime("starting", &target_cb, msg.to_string());
                })
                .await
            {
                Ok(_) => {
                    st.update_runtime(
                        "ready",
                        &target_model,
                        format!("Fermion Metal ready: {norm_id}"),
                    );
                }
                Err(err) => {
                    let after = fmgr.status().await;
                    if after.running
                        && after
                            .active_models
                            .iter()
                            .any(|m| m.eq_ignore_ascii_case(&norm_id))
                    {
                        st.update_runtime(
                            "ready",
                            &target_model,
                            format!("Fermion Metal ready: {norm_id}"),
                        );
                    } else {
                        st.update_runtime(
                            "error",
                            &target_model,
                            format!("Failed to start Fermion model `{norm_id}`: {err}"),
                        );
                    }
                }
            }
            return;
        }
        let mgr = VllmMlxManager::default();
        // Lever 3 Co-Resident 4B + 9B Cascade: when both primary and escalation models are compact
        // Qwen3.5 `vllm/*` models (e.g. `4b-v2` [2.21 GiB] + `9b-v1` [4.69 GiB] = 6.90 GiB total,
        // well inside a 16 GB Mac's ~11 GB Metal cap), boot `vllm-mlx --models-config` so both stay
        // co-resident with `--prefix-trie-cache` and zero swap latency!
        let co_resident_esc_id: Option<String> = {
            let cfg = st.config.read().expect("config lock poisoned");
            if cfg.model == target_model {
                cfg.escalation_model.as_deref().and_then(|esc| {
                    if esc.starts_with("vllm/") && esc != target_model {
                        let (_, esc_id) = PricingRegistry::split_model_spec(esc);
                        if prefers_standard_vllm_mlx_server(&model_id)
                            && prefers_standard_vllm_mlx_server(&esc_id)
                        {
                            Some(esc_id)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
            } else {
                None
            }
        };
        let cur = mgr.status().await;
        let already_ready = if let Some(ref esc_id) = co_resident_esc_id {
            cur.running
                && cur.active_models.iter().any(|m| m == &model_id)
                && cur.active_models.iter().any(|m| m == esc_id)
        } else {
            cur.running && cur.active_models.iter().any(|m| m == &model_id)
        };
        if already_ready {
            st.update_runtime("ready", &target_model, format!("Model ready: {model_id}"));
            spawn_eagle3_system_anchor_warmup(st.clone(), mgr.endpoint(), model_id.clone());
            return;
        }
        let st_cb = st.clone();
        let target_cb = target_model.clone();
        let start_res = if let Some(esc_id) = co_resident_esc_id {
            mgr.ensure_cascade_serving_with_progress(
                &[model_id.clone(), esc_id],
                true,
                &pricing,
                |msg| {
                    st_cb.update_runtime("starting", &target_cb, msg.to_string());
                },
            )
            .await
        } else if prefers_standard_vllm_mlx_server(&model_id) {
            mgr.ensure_serving_with_progress(&model_id, true, &pricing, |msg| {
                st_cb.update_runtime("starting", &target_cb, msg.to_string());
            })
            .await
        } else {
            mgr.ensure_speculative_serving_with_progress(&model_id, None, true, &pricing, |msg| {
                st_cb.update_runtime("starting", &target_cb, msg.to_string());
            })
            .await
        };
        match start_res {
            Ok(_) => {
                st.update_runtime(
                    "ready",
                    &target_model,
                    format!("Local MLX model ready: {model_id}"),
                );
                spawn_eagle3_system_anchor_warmup(st.clone(), mgr.endpoint(), model_id.clone());
            }
            Err(err) => {
                // Re-check if another process already finished bringing the target model up on :8000
                let after = mgr.status().await;
                if after.running && after.active_models.iter().any(|m| m == &model_id) {
                    st.update_runtime(
                        "ready",
                        &target_model,
                        format!("Local MLX model ready: {model_id}"),
                    );
                    spawn_eagle3_system_anchor_warmup(st.clone(), mgr.endpoint(), model_id.clone());
                } else {
                    st.update_runtime(
                        "error",
                        &target_model,
                        format!("Failed to start local MLX model `{model_id}`: {err}"),
                    );
                }
            }
        }
    });
    true
}

/// Fires a non-blocking `POST /v1/chamfer/warm_prefix` right after the local EAGLE-3 MLX server
/// boots so Chamfer's static Assistant rules + default `<tools>` contract are pinned in Metal KV
/// cache (and persisted on SSD for ~35 ms reloads) before the user sends their first prompt.
fn spawn_eagle3_system_anchor_warmup(st: AppState, endpoint: String, model_id: String) {
    if st.is_testing_mode() || !model_id.to_ascii_lowercase().contains("4b-turbo") {
        return;
    }
    tokio::spawn(async move {
        let default_tools = st.agent.tools.select_tools_for_query("", 8);
        let sys_prompt = crate::orchestrator::build_agent_system_prompt_full(
            &default_tools,
            &[],
            &[],
            &[],
            true,
        );
        let url = format!("{}/chamfer/warm_prefix", endpoint.trim_end_matches('/'));
        let payload = serde_json::json!({
            "messages": [{"role": "system", "content": sys_prompt}],
            "pin_anchor": true,
            "add_generation_prompt": false,
        });
        if let Ok(client) = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(20))
            .build()
        {
            let _ = client.post(&url).json(&payload).send().await;
        }
    });
}

/// Waits smoothly if a local `vllm/*` or `fermion/*` model is currently warming up, or fails fast
/// with an actionable install hint if its runtime binary is missing.
async fn wait_for_local_model_ready(st: &AppState, target_model: &str) -> Result<(), String> {
    let is_fermion = target_model.starts_with("fermion/");
    let is_vllm = target_model.starts_with("vllm/");
    if !is_vllm && !is_fermion {
        return Ok(());
    }
    if is_fermion {
        if find_fermion_binary().is_none() {
            let msg = format!(
                "Fermion Metal runtime (`fermion`) is not installed. Install it with `{FERMION_INSTALL_COMMAND}` in Terminal, or pick another model in Settings."
            );
            st.update_runtime("missing_runtime", target_model, msg.clone());
            return Err(msg);
        }
        let (_, model_id) = PricingRegistry::split_model_spec(target_model);
        let norm_id = normalize_fermion_model_id(&model_id);
        let fmgr = FermionManager::default();
        let cur = fmgr.status().await;
        if cur.running
            && cur
                .active_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(&norm_id))
        {
            st.update_runtime(
                "ready",
                target_model,
                format!("Fermion Metal ready: {norm_id}"),
            );
            return Ok(());
        }
        let cur_state = st
            .runtime
            .read()
            .expect("runtime lock poisoned")
            .state
            .clone();
        if cur_state != "starting" {
            let auto_start = st
                .config
                .read()
                .expect("config lock poisoned")
                .auto_start_mlx;
            if auto_start {
                spawn_mlx_warmup(st.clone(), target_model.to_string());
            } else {
                return Err(format!(
                    "Fermion server is not running for `{norm_id}` (auto_start_mlx is disabled). Start it via `fermion serve {norm_id} --kv compact --ctx 32k --effort none`."
                ));
            }
        }
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(120);
        while tokio::time::Instant::now() < deadline {
            let rt = st.runtime.read().expect("runtime lock poisoned").clone();
            if rt.state == "error" || rt.state == "missing_runtime" {
                return Err(rt.message);
            }
            let s = fmgr.status().await;
            if s.running
                && s.active_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(&norm_id))
            {
                st.update_runtime(
                    "ready",
                    target_model,
                    format!("Fermion Metal ready: {norm_id}"),
                );
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        }
        return Err(format!(
            "Timed out waiting for Fermion model `{norm_id}` to finish loading (check /tmp/chamfer-fermion-8000.log)."
        ));
    }
    if !is_vllm_mlx_installed() {
        st.update_runtime(
            "missing_runtime",
            target_model,
            "Local MLX runtime (`vllm-mlx`) is not installed. Run `uv tool install vllm-mlx` in Terminal, or switch to Ollama / Gemini in Settings.".into(),
        );
        return Err(
            "Local MLX runtime (`vllm-mlx`) is not installed. Install it with `uv tool install vllm-mlx` in Terminal, or pick Ollama / Gemini in Settings.".into(),
        );
    }

    let (_, model_id) = PricingRegistry::split_model_spec(target_model);
    let mgr = VllmMlxManager::default();
    let cur = mgr.status().await;
    if cur.running && cur.active_models.iter().any(|m| m == &model_id) {
        st.update_runtime(
            "ready",
            target_model,
            format!("Local MLX model ready: {model_id}"),
        );
        return Ok(());
    }

    // If not already starting, trigger warm-up automatically if configured
    let cur_state = st
        .runtime
        .read()
        .expect("runtime lock poisoned")
        .state
        .clone();
    if cur_state != "starting" {
        let auto_start = st
            .config
            .read()
            .expect("config lock poisoned")
            .auto_start_mlx;
        if auto_start {
            spawn_mlx_warmup(st.clone(), target_model.to_string());
        } else {
            return Err(format!(
                "Local MLX server is not running for `{model_id}` (auto_start_mlx is disabled). Start it via `chamfer vllm start {model_id} --speculative` or enable Auto-start in Settings."
            ));
        }
    }

    // Wait up to 120s while MLX finishes loading into Metal (avoids `Connection refused` race!)
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(120);
    while tokio::time::Instant::now() < deadline {
        let rt = st.runtime.read().expect("runtime lock poisoned").clone();
        if rt.state == "error" || rt.state == "missing_runtime" {
            return Err(rt.message);
        }
        let s = mgr.status().await;
        if s.running && s.active_models.iter().any(|m| m == &model_id) {
            st.update_runtime(
                "ready",
                target_model,
                format!("Local MLX model ready: {model_id}"),
            );
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    Err(format!(
        "Timed out waiting for local MLX model `{model_id}` to finish loading (check /tmp/chamfer-vllm-mlx-8000.log)."
    ))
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
    if let Some(ref esc_spec) = cfg.escalation_model
        && !esc_spec.trim().is_empty()
    {
        match router.resolve(esc_spec) {
            Ok(esc_llm) => {
                agent.set_escalation_model(
                    Some(esc_spec.clone()),
                    Some(esc_llm),
                    cfg.auto_escalate_on_error,
                );
            }
            Err(err) => {
                tracing::warn!(escalation = %esc_spec, "skipping unresolved escalation_model: {err}");
            }
        }
    }

    let initial_exp = if cfg.default_experience == "coder" {
        "coder".to_string()
    } else {
        "assistant".to_string()
    };
    let initial_model = if initial_exp == "coder" {
        cfg.coder_model.clone()
    } else {
        cfg.model.clone()
    };

    Ok(AppState {
        agent,
        coder: CoderEngine::new(),
        active_experience: Arc::new(RwLock::new(initial_exp)),
        runtime: Arc::new(RwLock::new(RuntimeStatus::probe_initial(&initial_model))),
        mlx_warmup_lock: Arc::new(tokio::sync::Mutex::new(())),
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
        .route("/v1/runtime/recheck", post(recheck_runtime))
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
        .route("/v1/goals/{id}", get(get_goal).delete(delete_goal))
        .route("/v1/goals/{id}/reply", post(reply_goal))
        .route("/v1/goals/{id}/retry-smarter", post(retry_goal_smarter))
        .route("/v1/approvals", get(list_approvals))
        .route("/v1/approvals/{id}/decide", post(decide_approval))
        .route("/v1/connectors", get(list_connectors))
        .route("/v1/connectors/secret", post(save_connector_secret))
        .route(
            "/v1/connectors/secret/{service}",
            delete(delete_connector_secret),
        )
        .route("/v1/connectors/{id}/test", post(test_connector))
        .route(
            "/v1/connectors/declarative",
            post(install_declarative_connector),
        )
        .route("/v1/mcp/add", post(add_mcp_server))
        .route("/v1/oauth/gmail/start", post(start_gmail_oauth))
        .route("/v1/oauth/gmail/callback", get(gmail_oauth_callback))
        .route("/v1/memory", get(list_memory).post(upsert_memory))
        .route("/v1/memory/{id}", delete(delete_memory))
        .route("/v1/playbooks", get(list_playbooks).post(upsert_playbook))
        .route("/v1/playbooks/{id}", delete(delete_playbook))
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
    let fermion_status = FermionManager::default().status().await;
    let mut rt = st.runtime.read().expect("runtime lock poisoned").clone();
    if rt.state != "ready" {
        let (_, target_id) = PricingRegistry::split_model_spec(&rt.target_model);
        if rt.target_model.starts_with("fermion/") {
            let norm = normalize_fermion_model_id(&target_id);
            if fermion_status.running
                && fermion_status
                    .active_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(&norm))
            {
                rt.state = "ready".into();
                rt.message = format!("Fermion Metal ready: {norm}");
                *st.runtime.write().expect("runtime lock poisoned") = rt.clone();
            }
        } else if mlx_status.running && mlx_status.active_models.iter().any(|m| m == &target_id) {
            rt.state = "ready".into();
            rt.message = format!("Local MLX model ready: {target_id}");
            *st.runtime.write().expect("runtime lock poisoned") = rt.clone();
        }
    }
    Json(json!({
        "status": "ok",
        "service": "chamfer-agentd",
        "active_experience": active_experience,
        "model": st.agent.model_spec(),
        "coder_model": cfg.coder_model,
        "mlx_running": mlx_status.running,
        "mlx_active_models": mlx_status.active_models,
        "runtime": rt,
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

    let swap_triggered = if !body.skip_mlx_swap && cfg.auto_start_mlx {
        spawn_mlx_warmup(st.clone(), target_model.clone())
    } else {
        false
    };

    let rt = st.runtime.read().expect("runtime lock poisoned").clone();
    Ok(Json(json!({
        "status": "switched",
        "active_experience": exp,
        "target_model": target_model,
        "mlx_swap_triggered": swap_triggered,
        "runtime": rt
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
    if !st.coder.has_llm_override()
        && let Err(msg) = wait_for_local_model_ready(&st, &cfg.coder_model).await
    {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": msg}))));
    }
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
            "vllm/chamfer-assistant-4b-turbo",
            "vllm/chamfer-assistant-4b-v2",
            "vllm/chamfer-assistant-9b-v1",
            "fermion/neutrino-2",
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
    if new_cfg.model != prev.model
        || new_cfg.escalation_model != prev.escalation_model
        || new_cfg.auto_escalate_on_error != prev.auto_escalate_on_error
        || new_cfg.offline != prev.offline
    {
        let pricing = PricingRegistry::load_builtin().map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;
        let router = ProviderRouter::new(pricing, None).with_offline(new_cfg.offline);
        if new_cfg.model != prev.model || new_cfg.offline != prev.offline {
            let llm = router.resolve(&new_cfg.model).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": e.to_string()})),
                )
            })?;
            st.agent.set_model_and_llm(new_cfg.model.clone(), llm);
        }
        match new_cfg.escalation_model.as_deref().map(str::trim) {
            Some(esc) if !esc.is_empty() => {
                let esc_llm = router.resolve(esc).map_err(|e| {
                    (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": format!("escalation_model `{esc}`: {e}")})),
                    )
                })?;
                st.agent.set_escalation_model(
                    Some(esc.to_string()),
                    Some(esc_llm),
                    new_cfg.auto_escalate_on_error,
                );
            }
            _ => {
                st.agent
                    .set_escalation_model(None, None, new_cfg.auto_escalate_on_error);
            }
        }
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

    // If the user switched models for the currently active workspace, swap the local Metal slot cleanly.
    let active_exp = st
        .active_experience
        .read()
        .expect("experience lock poisoned")
        .clone();
    let active_changed = (active_exp == "coder" && new_cfg.coder_model != prev.coder_model)
        || (active_exp != "coder"
            && (new_cfg.model != prev.model || new_cfg.escalation_model != prev.escalation_model));
    if active_changed && new_cfg.auto_start_mlx && !st.is_testing_mode() {
        let next_target = if active_exp == "coder" {
            new_cfg.coder_model.clone()
        } else {
            new_cfg.model.clone()
        };
        spawn_mlx_warmup(st.clone(), next_target);
    }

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

const GMAIL_OAUTH_CLIENT_SECRET_SERVICE: &str = "chamfer.gmail.oauth_client_secret";
const GMAIL_REFRESH_TOKEN_SERVICE: &str = "chamfer.gmail.refresh_token";

#[derive(Deserialize)]
struct GmailOAuthStartBody {
    client_id: Option<String>,
    client_secret: Option<String>,
    redirect_base: Option<String>,
}

async fn start_gmail_oauth(
    State(st): State<AppState>,
    Json(body): Json<GmailOAuthStartBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client_id = body
        .client_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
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
                    "error": "Paste your Google Desktop OAuth Client ID to sign in with Google."
                })),
            )
        })?;

    // Persist client_id to agent.toml if supplied so future logins work in one click.
    {
        let mut cfg = st.config.write().expect("config lock poisoned");
        if cfg.gmail_oauth_client_id.as_deref() != Some(client_id.as_str()) {
            cfg.gmail_oauth_client_id = Some(client_id.clone());
            let _ = cfg.save(&st.config_path);
        }
    }

    // Store optional Google Desktop client_secret strictly in OS Keychain (never agent.toml).
    let client_secret = match body
        .client_secret
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        Some(sec) => {
            let _ = write_secret(GMAIL_OAUTH_CLIENT_SECRET_SERVICE, &sec);
            Some(sec)
        }
        None => read_secret(None, GMAIL_OAUTH_CLIENT_SECRET_SERVICE),
    };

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
                client_secret,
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
    let mut form_body = format!(
        "grant_type=authorization_code&code={}&client_id={}&code_verifier={}&redirect_uri={}",
        url_encode(&code),
        url_encode(&pending.client_id),
        url_encode(&pending.code_verifier),
        url_encode(&pending.redirect_uri),
    );
    if let Some(ref sec) = pending.client_secret {
        form_body.push_str(&format!("&client_secret={}", url_encode(sec)));
    }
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
                if let Some(ref_tok) = val.get("refresh_token").and_then(Value::as_str) {
                    let _ = write_secret(GMAIL_REFRESH_TOKEN_SERVICE, ref_tok);
                }
                let _ =
                    st.agent
                        .events_tx
                        .send(crate::orchestrator::AgentEvent::ConnectorUpdated {
                            connector_id: "gmail".into(),
                            connected: true,
                            summary: "Gmail connected via Google Sign-In.".into(),
                        });
                return Html(
                    "<html><body style='font-family:-apple-system;padding:32px;max-width:520px;margin:auto'><h2>Connected to Gmail</h2><p>Your token is saved securely in macOS Keychain (<code>chamfer.gmail.token</code>). You can close this tab and return to Chamfer.</p></body></html>"
                        .into(),
                );
            }
            Html("<html><body style='font-family:-apple-system;padding:32px'><h2>Token response missing access_token</h2></body></html>".into())
        }
        Ok(r) => {
            let txt = r.text().await.unwrap_or_default();
            Html(format!(
                "<html><body style='font-family:-apple-system;padding:32px;max-width:600px;margin:auto'><h2>OAuth Exchange Failed</h2><p>If Google reported <code>client_secret is missing</code>, paste your Desktop OAuth Client Secret in the Connect Gmail sheet and retry.</p><pre style='white-space:pre-wrap'>{txt}</pre></body></html>"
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
    let model_spec = st.agent.model_spec();
    if !st.is_testing_mode()
        && let Err(msg) = wait_for_local_model_ready(&st, &model_spec).await
    {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": msg}))));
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
struct ReplyGoalBody {
    message: String,
}

async fn reply_goal(
    State(st): State<AppState>,
    Path(id): Path<String>,
    Json(body): Json<ReplyGoalBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.message.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "message must not be empty"})),
        ));
    }
    let model_spec = st.agent.model_spec();
    if !st.is_testing_mode()
        && let Err(msg) = wait_for_local_model_ready(&st, &model_spec).await
    {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": msg}))));
    }
    match st.agent.reply_to_goal(&id, body.message).await {
        Ok(goal) => Ok(Json(serde_json::to_value(goal).unwrap_or_default())),
        Err(err) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": err.to_string()})),
        )),
    }
}

#[derive(Deserialize, Default)]
struct RetrySmarterBody {
    #[serde(default)]
    model: Option<String>,
}

async fn retry_goal_smarter(
    State(st): State<AppState>,
    Path(id): Path<String>,
    body: Option<Json<RetrySmarterBody>>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let explicit_model = body
        .and_then(|b| b.0.model)
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let cfg = st.config.read().expect("config lock poisoned").clone();
    let target_spec = explicit_model
        .clone()
        .or_else(|| st.agent.escalation_model_spec())
        .or_else(|| cfg.escalation_model.clone())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "No escalation_model configured. Set one in Settings -> Escalation Model (e.g., vllm/chamfer-assistant-9b-v1 or fermion/neutrino-2)."})),
            )
        })?;

    if !st.is_testing_mode()
        && let Err(msg) = wait_for_local_model_ready(&st, &target_spec).await
    {
        return Err((StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": msg}))));
    }

    let explicit_override = if let Some(spec) = explicit_model {
        let pricing = PricingRegistry::load_builtin().map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })?;
        let router = ProviderRouter::new(pricing, None).with_offline(cfg.offline);
        let llm = router.resolve(&spec).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })?;
        Some((spec, llm))
    } else {
        None
    };

    match st.agent.retry_goal_smarter(&id, explicit_override).await {
        Ok(goal) => Ok(Json(serde_json::to_value(goal).unwrap_or_default())),
        Err(err) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": err.to_string()})),
        )),
    }
}

async fn delete_goal(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .delete_goal(&id)
        .map(|deleted| Json(json!({ "deleted": deleted, "id": id })))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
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
    State(st): State<AppState>,
    Json(body): Json<SecretBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    write_secret(&body.keychain_service, &body.token)
        .map(|_| {
            let cid = if body.keychain_service == GMAIL_KEYCHAIN_SERVICE {
                "gmail"
            } else if body.keychain_service == SLACK_KEYCHAIN_SERVICE {
                "slack"
            } else {
                &body.keychain_service
            };
            let _ = st
                .agent
                .events_tx
                .send(crate::orchestrator::AgentEvent::ConnectorUpdated {
                    connector_id: cid.to_string(),
                    connected: true,
                    summary: format!("Saved credential for {cid}."),
                });
            Json(json!({"status": "saved_to_keychain", "service": body.keychain_service}))
        })
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn delete_connector_secret(
    State(st): State<AppState>,
    Path(service): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    delete_secret(&service)
        .map(|_| {
            let _ = st
                .agent
                .events_tx
                .send(crate::orchestrator::AgentEvent::ConnectorUpdated {
                    connector_id: service.clone(),
                    connected: false,
                    summary: format!("Disconnected `{service}`."),
                });
            Json(json!({"status": "deleted", "service": service}))
        })
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn test_connector(Path(id): Path<String>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(12))
        .build()
        .unwrap_or_default();
    match id.as_str() {
        "gmail" => {
            let Some(tok) = read_secret(Some(GMAIL_ENV_VAR), GMAIL_KEYCHAIN_SERVICE) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "No Gmail token saved in macOS Keychain yet."})),
                ));
            };
            let resp = client
                .get("https://gmail.googleapis.com/gmail/v1/users/me/profile")
                .bearer_auth(tok)
                .send()
                .await
                .map_err(|e| {
                    (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({"error": format!("Network error verifying Gmail: {e}")})),
                    )
                })?;
            if !resp.status().is_success() {
                let code = resp.status();
                let raw_body = resp.text().await.unwrap_or_default();
                let parsed: Value = serde_json::from_str(&raw_body).unwrap_or_default();
                let google_msg = parsed
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let reason = parsed
                    .pointer("/error/errors/0/reason")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let activation_url = parsed
                    .pointer("/error/details")
                    .and_then(Value::as_array)
                    .and_then(|arr| {
                        arr.iter().find_map(|d| {
                            d.pointer("/metadata/activationUrl")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                    });

                let friendly = if reason == "accessNotConfigured"
                    || google_msg.contains("has not been used in project")
                    || google_msg.contains("it is disabled")
                {
                    if let Some(ref url) = activation_url {
                        format!(
                            "Gmail API is disabled in your Google Cloud project. Click Enable at {url}, wait ~30 seconds, then click Test again (no need to sign in again)."
                        )
                    } else {
                        "Gmail API is not enabled in your Google Cloud project. Open Google Cloud Console → APIs & Services → Library → Gmail API → Enable, then click Test again.".into()
                    }
                } else if reason == "insufficientPermissions"
                    || google_msg.contains("insufficient authentication scopes")
                {
                    "Missing Gmail permissions. Click Sign in with Google again and make sure all Gmail checkboxes are ticked on Google's consent screen.".into()
                } else if !google_msg.is_empty() {
                    format!("Google API error (HTTP {code}): {google_msg}")
                } else {
                    format!(
                        "Google rejected the saved token (HTTP {code}). Try signing in again or pasting a fresh token."
                    )
                };

                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": friendly,
                        "action_url": activation_url
                    })),
                ));
            }
            let val: Value = resp.json().await.unwrap_or_default();
            let email = val
                .get("emailAddress")
                .and_then(Value::as_str)
                .unwrap_or("Gmail account");
            Ok(Json(json!({
                "ok": true,
                "connector_id": "gmail",
                "account": email,
                "message": format!("Connected as {email}")
            })))
        }
        "slack" => {
            let Some(tok) = read_secret(Some(SLACK_ENV_VAR), SLACK_KEYCHAIN_SERVICE) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "No Slack token saved in macOS Keychain yet."})),
                ));
            };
            let resp = client
                .post("https://slack.com/api/auth.test")
                .bearer_auth(tok)
                .send()
                .await
                .map_err(|e| {
                    (
                        StatusCode::BAD_GATEWAY,
                        Json(json!({"error": format!("Network error verifying Slack: {e}")})),
                    )
                })?;
            let val: Value = resp.json().await.unwrap_or_default();
            if val.get("ok").and_then(Value::as_bool) != Some(true) {
                let err = val
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("invalid_auth");
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": format!("Slack rejected the token ({err}). Check that you copied a Bot (xoxb-) or User (xoxp-) OAuth token.")
                    })),
                ));
            }
            let team = val
                .get("team")
                .and_then(Value::as_str)
                .unwrap_or("Slack workspace");
            let user = val.get("user").and_then(Value::as_str).unwrap_or("chamfer");
            Ok(Json(json!({
                "ok": true,
                "connector_id": "slack",
                "account": format!("{team} (@{user})"),
                "message": format!("Connected to {team} as @{user}")
            })))
        }
        _ => Ok(Json(json!({
            "ok": true,
            "connector_id": id,
            "message": "Ready locally"
        }))),
    }
}

async fn recheck_runtime(State(st): State<AppState>) -> Json<Value> {
    let target_model = {
        let exp = st
            .active_experience
            .read()
            .expect("experience lock poisoned")
            .clone();
        let cfg = st.config.read().expect("config lock poisoned");
        if exp == "coder" {
            cfg.coder_model.clone()
        } else {
            cfg.model.clone()
        }
    };
    let fresh = RuntimeStatus::probe_initial(&target_model);
    *st.runtime.write().expect("runtime lock poisoned") = fresh.clone();
    if fresh.vllm_mlx_installed
        && (target_model.starts_with("vllm/") || target_model.starts_with("fermion/"))
    {
        spawn_mlx_warmup(st.clone(), target_model);
    }
    let current = st.runtime.read().expect("runtime lock poisoned").clone();
    Json(json!({ "runtime": current }))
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

async fn list_playbooks(
    State(st): State<AppState>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .list_playbooks(false)
        .map(|playbooks| Json(json!({ "playbooks": playbooks })))
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": e.to_string()})),
            )
        })
}

#[derive(Deserialize)]
struct UpsertPlaybookBody {
    id: Option<String>,
    trigger_phrase: String,
    title: String,
    steps_text: String,
    #[serde(default)]
    required_tools: Vec<String>,
    #[serde(default = "default_playbook_enabled_true")]
    enabled: bool,
}

fn default_playbook_enabled_true() -> bool {
    true
}

async fn upsert_playbook(
    State(st): State<AppState>,
    Json(body): Json<UpsertPlaybookBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.trigger_phrase.trim().is_empty() || body.steps_text.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "trigger_phrase and steps_text must not be empty"})),
        ));
    }
    st.agent
        .memory
        .upsert_playbook(
            body.id.as_deref(),
            &body.trigger_phrase,
            if body.title.trim().is_empty() {
                body.trigger_phrase.trim()
            } else {
                body.title.trim()
            },
            &body.steps_text,
            &body.required_tools,
            body.enabled,
        )
        .map(|pb| Json(serde_json::to_value(pb).unwrap_or_default()))
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
        })
}

async fn delete_playbook(
    State(st): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    st.agent
        .memory
        .delete_playbook(&id)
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
