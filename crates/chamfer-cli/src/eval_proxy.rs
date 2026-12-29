use anyhow::Result;
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
    routing::{get, post},
};
use chamfer_core::{
    ChatMessage, GenerateRequest, LedgerStore, MessageRole, ThinkingMode, TokenBreakdown,
};
use chamfer_llm::{
    ProviderRouter, RoutingPolicy, SmartModelRouter, detect_midstream_repetition_loop,
};
use chamfer_patch::validate_file_syntax;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

#[derive(Debug, Default, Clone, Serialize)]
pub struct EvalScorecard {
    pub requests_served: u64,
    pub total_input_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_code_output_tokens: u64,
    pub syntax_repairs_triggered: u64,
    pub syntax_errors_eliminated: u64,
    pub smart_router_escalations: u64,
    pub hybrid_cloud_burst_requests: u64,
    pub per_model_requests: BTreeMap<String, u64>,
}

#[derive(Clone)]
pub struct EvalProxyState {
    pub default_model: String,
    pub router: ProviderRouter,
    pub routing_policy: RoutingPolicy,
    pub hybrid_cloud_model: Option<String>,
    pub ledger: Option<Arc<LedgerStore>>,
    pub sidecar_path: Option<PathBuf>,
    pub enable_syntax_gate: bool,
    pub thinking_mode: ThinkingMode,
    pub scorecard: Arc<Mutex<EvalScorecard>>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<OpenAiMsg>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct OpenAiMsg {
    pub role: String,
    pub content: String,
}

/// Runs Chamfer's OpenAI-compatible evaluation server (`chamfer serve --eval-proxy`)
/// for direct integration with `EleutherAI/lm-evaluation-harness` (`local-chat-completions`) and `EvalPlus`.
pub async fn run_eval_proxy_server(bind_addr: &str, state: EvalProxyState) -> Result<()> {
    let app = build_eval_proxy_router(state);
    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    tracing::info!("Chamfer lm-evaluation-harness proxy listening on http://{bind_addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

pub fn build_eval_proxy_router(state: EvalProxyState) -> Router {
    Router::new()
        .route("/v1/models", get(handle_list_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/chamfer/scorecard", get(handle_scorecard))
        .with_state(state)
}

async fn handle_list_models(State(state): State<EvalProxyState>) -> impl IntoResponse {
    let mut entries = vec![serde_json::json!({
        "id": "auto",
        "object": "model",
        "owned_by": "chamfer-smart-router"
    })];
    for m in state
        .default_model
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        entries.push(serde_json::json!({
            "id": m,
            "object": "model",
            "owned_by": "chamfer-local-tier"
        }));
    }
    Json(serde_json::json!({
        "object": "list",
        "data": entries
    }))
}

async fn handle_scorecard(State(state): State<EvalProxyState>) -> impl IntoResponse {
    let snap = state.scorecard.lock().unwrap().clone();
    Json(snap)
}

async fn handle_chat_completions(
    State(state): State<EvalProxyState>,
    Json(req): Json<OpenAiChatRequest>,
) -> Response {
    let requested_model = req.model.as_deref().unwrap_or("").trim();
    let use_smart_router = requested_model.is_empty()
        || matches!(requested_model, "auto" | "chamfer" | "chamfer/auto")
        || state.default_model.contains(',')
        || state.routing_policy != RoutingPolicy::LocalOnly;

    let raw_spec = if use_smart_router
        && (requested_model.is_empty()
            || matches!(requested_model, "auto" | "chamfer" | "chamfer/auto"))
    {
        state.default_model.clone()
    } else if !requested_model.is_empty() {
        requested_model.to_string()
    } else {
        state.default_model.clone()
    };

    match execute_assisted_completion(&state, &raw_spec, use_smart_router, &req).await {
        Ok((content, in_tok, out_tok, winning_model, route_reason)) => {
            let id = format!("chatcmpl-{}", &Uuid::new_v4().to_string()[..10]);
            if req.stream.unwrap_or(false) {
                let chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": winning_model,
                    "x_chamfer_route_reason": route_reason,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "total_tokens": in_tok + out_tok
                    }
                });
                let events = vec![
                    Ok::<_, std::convert::Infallible>(Event::default().data(chunk.to_string())),
                    Ok(Event::default().data("[DONE]")),
                ];
                Sse::new(futures::stream::iter(events)).into_response()
            } else {
                Json(serde_json::json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": Utc::now().timestamp(),
                    "model": winning_model,
                    "x_chamfer_route_reason": route_reason,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "total_tokens": in_tok + out_tok
                    }
                }))
                .into_response()
            }
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

async fn execute_assisted_completion(
    state: &EvalProxyState,
    raw_model_spec: &str,
    use_smart_router: bool,
    req: &OpenAiChatRequest,
) -> Result<(String, u32, u32, String, String)> {
    let mut messages = Vec::new();
    let has_sys = req.messages.iter().any(|m| m.role == "system");
    if !has_sys {
        messages.push(ChatMessage::system(
            "Output clean, PEP8/idiomatic, syntactically valid code directly satisfying the prompt without unused imports or conversational filler.",
        ));
    }
    for m in &req.messages {
        let role = match m.role.as_str() {
            "system" => MessageRole::System,
            "assistant" => MessageRole::Assistant,
            "tool" => MessageRole::Tool,
            _ => MessageRole::User,
        };
        messages.push(ChatMessage {
            role,
            content: m.content.clone(),
            cacheable: role == MessageRole::System,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }

    let local_tiers: Vec<String> = raw_model_spec
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let smart = SmartModelRouter::new(
        state.routing_policy,
        state.router.offline_only,
        local_tiers.clone(),
        state.hybrid_cloud_model.clone(),
    );
    let dec0 = if use_smart_router {
        smart.classify_gateway_messages(&messages, 0)
    } else {
        chamfer_llm::RoutingDecision {
            selected_model: local_tiers
                .first()
                .cloned()
                .unwrap_or_else(|| raw_model_spec.to_string()),
            tier_index: 0,
            tier_role: "explicit",
            difficulty_score: 0.0,
            recommended_thinking: None,
            is_cloud_burst: false,
            reason: "explicit_client_model".into(),
        }
    };

    let mut active_model = dec0.selected_model.clone();
    let mut route_reason = dec0.reason.clone();
    let mut cloud_bursted = dec0.is_cloud_burst;
    let mut escalated = false;
    let active_think = if state.thinking_mode != ThinkingMode::Off {
        state.thinking_mode
    } else {
        dec0.recommended_thinking.unwrap_or(ThinkingMode::Off)
    };
    let llm0 = state.router.resolve(&active_model)?;

    let gen_req = GenerateRequest {
        model: active_model.clone(),
        messages: messages.clone(),
        temperature: req.temperature.unwrap_or(0.0),
        num_ctx: 8192,
        max_output_tokens: req.max_tokens,
        thinking: active_think,
        response_format: None,
        tools: None,
    };

    let mut resp = llm0.generate(gen_req).await?;
    let mut total_in = resp.usage.input_tokens;
    let mut total_cached = resp.usage.cached_input_tokens;
    let mut total_reason = resp.usage.reasoning_tokens;
    let mut total_code = resp.usage.code_output_tokens;
    let mut repaired = false;
    let mut fixed_error = false;

    if let Some(ref ledger) = state.ledger {
        let _ = ledger.record_turn(
            "lm-eval-proxy",
            "eval-worker",
            0,
            "eval-gen",
            &TokenBreakdown::default(),
            &resp.usage,
            &resp.wire,
        );
    }

    // Gate 2 + Gate 3: Degeneracy / 0-ms Tree-sitter syntax gate & automatic tier escalation!
    let is_degenerate =
        resp.content.trim().is_empty() || detect_midstream_repetition_loop(&resp.content);
    let syntax_err_opt = if state.enable_syntax_gate {
        extract_fenced_or_raw_code(&resp.content).and_then(|(lang_ext, code_block)| {
            let diags = validate_file_syntax(&format!("eval.{lang_ext}"), &code_block);
            if diags.is_empty() {
                None
            } else {
                Some(
                    diags
                        .iter()
                        .map(|d| d.to_compact_line())
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            }
        })
    } else {
        None
    };

    if is_degenerate || syntax_err_opt.is_some() {
        repaired = true;
        let dec1 = if use_smart_router {
            let mut turn1_dec = smart.classify_gateway_messages(&messages, 1);
            if dec0.tier_index > 0
                && !turn1_dec.is_cloud_burst
                && let Some(ref cb) = smart.cloud_burst_model
            {
                turn1_dec.selected_model = cb.clone();
                turn1_dec.is_cloud_burst = true;
                turn1_dec.reason =
                    "Gate3 hybrid cloud burst after gateway syntax/degeneracy failure".into();
            }
            turn1_dec
        } else {
            dec0.clone()
        };
        if dec1.selected_model != active_model {
            escalated = true;
        }
        if dec1.is_cloud_burst {
            cloud_bursted = true;
        }
        if let Ok(llm1) = state.router.resolve(&dec1.selected_model) {
            let mut repair_msgs = messages;
            if let Some(ref err_summary) = syntax_err_opt {
                repair_msgs.push(ChatMessage::user(format!(
                    "Fix the syntax error in your previous response ({err_summary}) and return ONLY the corrected response."
                )));
            }
            if let Ok(repair_resp) = llm1
                .generate(GenerateRequest {
                    model: dec1.selected_model.clone(),
                    messages: repair_msgs,
                    temperature: 0.0,
                    num_ctx: 8192,
                    max_output_tokens: req.max_tokens,
                    thinking: dec1.recommended_thinking.unwrap_or(ThinkingMode::Off),
                    response_format: None,
                    tools: None,
                })
                .await
            {
                total_in += repair_resp.usage.input_tokens;
                total_cached += repair_resp.usage.cached_input_tokens;
                total_reason += repair_resp.usage.reasoning_tokens;
                total_code += repair_resp.usage.code_output_tokens;

                let clean2 = if let Some((ext2, block2)) =
                    extract_fenced_or_raw_code(&repair_resp.content)
                {
                    validate_file_syntax(&format!("eval.{ext2}"), &block2).is_empty()
                } else {
                    !repair_resp.content.trim().is_empty()
                };
                if clean2 {
                    fixed_error = true;
                    active_model = dec1.selected_model;
                    route_reason = dec1.reason;
                    resp = repair_resp;
                }
            }
        }
    }

    {
        let mut sc = state.scorecard.lock().unwrap();
        sc.requests_served += 1;
        sc.total_input_tokens += total_in as u64;
        sc.total_cached_input_tokens += total_cached as u64;
        sc.total_reasoning_tokens += total_reason as u64;
        sc.total_code_output_tokens += total_code as u64;
        *sc.per_model_requests
            .entry(active_model.clone())
            .or_insert(0) += 1;
        if repaired {
            sc.syntax_repairs_triggered += 1;
        }
        if fixed_error {
            sc.syntax_errors_eliminated += 1;
        }
        if escalated {
            sc.smart_router_escalations += 1;
        }
        if cloud_bursted {
            sc.hybrid_cloud_burst_requests += 1;
        }
    }

    if let Some(ref sidecar) = state.sidecar_path
        && let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(sidecar)
    {
        let row = serde_json::json!({
            "timestamp": Utc::now().to_rfc3339(),
            "model": active_model,
            "route_reason": route_reason,
            "input_tokens": total_in,
            "cached_input_tokens": total_cached,
            "reasoning_tokens": total_reason,
            "code_output_tokens": total_code,
            "syntax_repaired": repaired,
            "syntax_error_eliminated": fixed_error,
        });
        let _ = writeln!(file, "{row}");
    }

    Ok((
        resp.content,
        total_in,
        total_reason + total_code,
        active_model,
        route_reason,
    ))
}

fn extract_fenced_or_raw_code(text: &str) -> Option<(&'static str, String)> {
    if let Some(idx) = text.find("```python") {
        let rest = &text[idx + 9..];
        if let Some(end) = rest.find("```") {
            return Some(("py", rest[..end].trim().to_string()));
        }
    }
    if let Some(idx) = text.find("```rust") {
        let rest = &text[idx + 7..];
        if let Some(end) = rest.find("```") {
            return Some(("rs", rest[..end].trim().to_string()));
        }
    }
    let trimmed = text.trim();
    if trimmed.starts_with("def ") || trimmed.starts_with("import ") || trimmed.starts_with("from ")
    {
        return Some(("py", trimmed.to_string()));
    }
    if trimmed.starts_with("pub fn ") || trimmed.starts_with("fn ") || trimmed.starts_with("use ") {
        return Some(("rs", trimmed.to_string()));
    }
    None
}
