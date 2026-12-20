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
    ChatMessage, GenerateRequest, LedgerStore, LlmProvider, MessageRole, ThinkingMode,
    TokenBreakdown,
};
use chamfer_llm::ProviderRouter;
use chamfer_patch::validate_file_syntax;
use chrono::Utc;
use serde::{Deserialize, Serialize};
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
}

#[derive(Clone)]
pub struct EvalProxyState {
    pub default_model: String,
    pub router: ProviderRouter,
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
    Json(serde_json::json!({
        "object": "list",
        "data": [
            {
                "id": state.default_model,
                "object": "model",
                "owned_by": "chamfer-eval-proxy"
            }
        ]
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
    let model_spec = req
        .model
        .clone()
        .filter(|m| !m.is_empty() && m != "chamfer")
        .unwrap_or_else(|| state.default_model.clone());

    let llm = match state.router.resolve(&model_spec) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": { "message": e.to_string() } })),
            )
                .into_response();
        }
    };

    match execute_assisted_completion(&state, llm, &model_spec, &req).await {
        Ok((content, in_tok, out_tok)) => {
            let id = format!("chatcmpl-{}", &Uuid::new_v4().to_string()[..10]);
            if req.stream.unwrap_or(false) {
                let chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model_spec,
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
                    "model": model_spec,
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
    llm: Arc<dyn LlmProvider>,
    model_spec: &str,
    req: &OpenAiChatRequest,
) -> Result<(String, u32, u32)> {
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
            _ => MessageRole::User,
        };
        messages.push(ChatMessage {
            role,
            content: m.content.clone(),
            cacheable: role == MessageRole::System,
        });
    }

    let gen_req = GenerateRequest {
        model: model_spec.to_string(),
        messages: messages.clone(),
        temperature: req.temperature.unwrap_or(0.0),
        num_ctx: 8192,
        max_output_tokens: req.max_tokens,
        thinking: state.thinking_mode,
        response_format: None,
    };

    let mut resp = llm.generate(gen_req).await?;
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

    // 0-ms Tree-sitter syntax gate & 1-shot stateless repair on extracted code snippet!
    if state.enable_syntax_gate
        && let Some((lang_ext, code_block)) = extract_fenced_or_raw_code(&resp.content)
    {
        let diags = validate_file_syntax(&format!("eval.{lang_ext}"), &code_block);
        if !diags.is_empty() {
            repaired = true;
            let err_summary = diags
                .iter()
                .map(|d| d.to_compact_line())
                .collect::<Vec<_>>()
                .join("\n");
            let mut repair_msgs = messages;
            repair_msgs.push(ChatMessage::user(format!(
                "Fix the syntax error in your previous response ({err_summary}) and return ONLY the corrected response."
            )));
            let repair_resp = llm
                .generate(GenerateRequest {
                    model: model_spec.to_string(),
                    messages: repair_msgs,
                    temperature: 0.0,
                    num_ctx: 8192,
                    max_output_tokens: req.max_tokens,
                    thinking: ThinkingMode::Off,
                    response_format: None,
                })
                .await?;
            total_in += repair_resp.usage.input_tokens;
            total_cached += repair_resp.usage.cached_input_tokens;
            total_reason += repair_resp.usage.reasoning_tokens;
            total_code += repair_resp.usage.code_output_tokens;

            if let Some((ext2, block2)) = extract_fenced_or_raw_code(&repair_resp.content)
                && validate_file_syntax(&format!("eval.{ext2}"), &block2).is_empty()
            {
                fixed_error = true;
                resp = repair_resp;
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
        if repaired {
            sc.syntax_repairs_triggered += 1;
        }
        if fixed_error {
            sc.syntax_errors_eliminated += 1;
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
            "model": model_spec,
            "input_tokens": total_in,
            "cached_input_tokens": total_cached,
            "reasoning_tokens": total_reason,
            "code_output_tokens": total_code,
            "syntax_repaired": repaired,
            "syntax_error_eliminated": fixed_error,
        });
        let _ = writeln!(file, "{row}");
    }

    Ok((resp.content, total_in, total_reason + total_code))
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
