use crate::pricing::PricingRegistry;
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_core::{
    GenerateRequest, GenerateResponse, LlmProvider, MessageRole, ModelInfo, RawWireExchange,
    StreamCallback, StreamChunk, ThinkingMode, TokenUsage,
};
use chrono::Utc;
use futures::StreamExt;
use reqwest::Client;
use serde::Deserialize;
use std::time::Instant;

/// Hard ceiling on `<think>` scratchpad tokens enforced natively via Ollama's `num_predict` sampler
/// (avoiding mid-stream TCP aborts that leave Ollama's single-slot MLX runner busy in the background).
const MAX_THINKING_STAGE_TOKENS: u32 = 448;

#[derive(Debug, Clone, Deserialize)]
pub struct OllamaRunningModel {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub size_vram: u64,
}

/// First-class native Ollama streaming adapter (supports Ollama 0.40+ MLX/GGUF `think` control,
/// `prompt_eval_cached_count`, `/api/tags` capabilities, `/api/ps` VRAM telemetry, and raw wire capture).
#[derive(Clone)]
pub struct OllamaProvider {
    client: Client,
    base_url: String,
    pricing: PricingRegistry,
}

impl OllamaProvider {
    pub fn new(base_url: Option<String>, pricing: PricingRegistry) -> Self {
        let env_url = std::env::var("OLLAMA_HOST").ok().map(|h| {
            if h.starts_with("http://") || h.starts_with("https://") {
                h
            } else {
                format!("http://{h}")
            }
        });
        let resolved = base_url
            .or(env_url)
            .unwrap_or_else(|| "http://127.0.0.1:11434".to_string());
        let client = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(420))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            base_url: resolved.trim_end_matches('/').to_string(),
            pricing,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub async fn running_models(&self) -> Result<Vec<OllamaRunningModel>> {
        let url = format!("{}/api/ps", self.base_url);
        let resp: serde_json::Value = self
            .client
            .get(&url)
            .send()
            .await
            .context("failed connecting to Ollama /api/ps")?
            .error_for_status()?
            .json()
            .await?;
        let list = resp["models"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| serde_json::from_value(v.clone()).ok())
                    .collect()
            })
            .unwrap_or_default();
        Ok(list)
    }
}

#[async_trait]
impl LlmProvider for OllamaProvider {
    fn provider_name(&self) -> &'static str {
        "ollama"
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/api/tags", self.base_url);
        let resp: serde_json::Value = self
            .client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("failed querying Ollama at {url}"))?
            .error_for_status()?
            .json()
            .await?;

        let mut models = Vec::new();
        if let Some(arr) = resp["models"].as_array() {
            for item in arr {
                let id = item["name"].as_str().unwrap_or_default().to_string();
                let size_bytes = item["size"].as_u64();
                let runner = item["details"]["runner"].as_str().map(ToString::to_string);
                let supports_thinking = item["capabilities"]
                    .as_array()
                    .map(|caps| caps.iter().any(|c| c.as_str() == Some("thinking")))
                    .unwrap_or(false);
                models.push(ModelInfo {
                    id,
                    provider: "ollama".into(),
                    size_bytes,
                    context_length: None,
                    supports_thinking,
                    runner,
                });
            }
        }
        Ok(models)
    }

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        mut on_chunk: StreamCallback,
    ) -> Result<GenerateResponse> {
        let endpoint = format!("{}/api/chat", self.base_url);
        let (_, model_tag) = PricingRegistry::split_model_spec(&req.model);

        let messages: Vec<serde_json::Value> = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    MessageRole::System => "system",
                    MessageRole::User => "user",
                    MessageRole::Assistant => "assistant",
                    MessageRole::Tool => "tool",
                };
                serde_json::json!({ "role": role, "content": m.content })
            })
            .collect();

        let requested_max_out = req.max_output_tokens.unwrap_or(2048).min(8192);
        let think_budget = if req.response_format.is_some() {
            0
        } else {
            req.thinking.budget_tokens(MAX_THINKING_STAGE_TOKENS)
        };
        let thinking_active = think_budget > 0;
        let stage1_max_out = if thinking_active {
            think_budget.min(1536)
        } else {
            requested_max_out
        };

        let options = serde_json::json!({
            "temperature": req.temperature,
            "num_ctx": req.num_ctx,
            "num_predict": stage1_max_out,
        });

        let mut body = serde_json::json!({
            "model": model_tag,
            "messages": messages,
            "stream": true,
            "options": options,
        });
        if let Some(ref rf) = req.response_format {
            if let Some(schema) = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| rf.get("schema"))
            {
                body["format"] = schema.clone();
            } else if rf.get("type").and_then(|v| v.as_str()) == Some("json_object") {
                body["format"] = serde_json::json!("json");
            }
        }
        if req.response_format.is_some()
            || matches!(req.thinking, ThinkingMode::Off | ThinkingMode::Budget(0))
        {
            body["think"] = serde_json::json!(false);
        } else if thinking_active && !matches!(req.thinking, ThinkingMode::Auto) {
            body["think"] = serde_json::json!(true);
        }

        let request_payload = serde_json::to_string_pretty(&body)?;
        let timestamp_utc = Utc::now().to_rfc3339();
        let started = Instant::now();

        let resp = self
            .client
            .post(&endpoint)
            .header("Content-Type", "application/json")
            .body(request_payload.clone())
            .send()
            .await
            .with_context(|| format!("failed connecting to Ollama {endpoint}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let err_text = resp.text().await.unwrap_or_default();
            bail!("Ollama /api/chat HTTP {status}: {err_text}");
        }

        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut raw_wire_response = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();

        let mut prompt_eval_count = 0u32;
        let mut prompt_eval_cached_count = 0u32;
        let mut eval_count = 0u32;
        let mut prefill_duration_ms = 0u64;
        let mut eval_duration_ms = 0u64;
        let mut done_reason = String::new();

        while let Some(chunk_res) = byte_stream.next().await {
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    // If Ollama closed the chunked stream abruptly AFTER emitting substantive code,
                    // salvage the generated code rather than losing the entire turn!
                    if content_acc.len() >= 64 {
                        tracing::warn!(
                            "Ollama stream closed early after {} bytes ({e}); salvaging output",
                            content_acc.len()
                        );
                        if eval_count == 0 {
                            eval_count = ((content_acc.len() + thinking_acc.len()) / 4) as u32;
                        }
                        break;
                    }
                    return Err(e).context("error reading Ollama NDJSON stream");
                }
            };
            let text = String::from_utf8_lossy(&bytes);
            line_buf.push_str(&text);

            while let Some(nl_pos) = line_buf.find('\n') {
                let line: String = line_buf.drain(..=nl_pos).collect();
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                raw_wire_response.push_str(trimmed);
                raw_wire_response.push('\n');

                let frame: serde_json::Value = serde_json::from_str(trimmed)
                    .with_context(|| format!("invalid NDJSON from Ollama: {trimmed}"))?;

                if let Some(err) = frame["error"].as_str() {
                    bail!("Ollama stream error: {err}");
                }

                if let Some(think_delta) = frame["message"]["thinking"].as_str()
                    && !think_delta.is_empty()
                {
                    thinking_acc.push_str(think_delta);
                    on_chunk(StreamChunk::ThinkingDelta(think_delta.to_string()));
                }

                if let Some(content_delta) = frame["message"]["content"].as_str()
                    && !content_delta.is_empty()
                {
                    content_acc.push_str(content_delta);
                    on_chunk(StreamChunk::ContentDelta(content_delta.to_string()));
                }

                if frame["done"].as_bool().unwrap_or(false) {
                    done_reason = frame["done_reason"].as_str().unwrap_or("").to_string();
                    prompt_eval_count = frame["prompt_eval_count"].as_u64().unwrap_or(0) as u32;
                    prompt_eval_cached_count =
                        frame["prompt_eval_cached_count"].as_u64().unwrap_or(0) as u32;
                    eval_count = frame["eval_count"].as_u64().unwrap_or(0) as u32;
                    prefill_duration_ms =
                        frame["prompt_eval_duration"].as_u64().unwrap_or(0) / 1_000_000;
                    eval_duration_ms = frame["eval_duration"].as_u64().unwrap_or(0) / 1_000_000;
                }
            }
        }
        drop(byte_stream);

        let needs_code_continuation = thinking_active
            && (content_acc.trim().is_empty() || done_reason == "length")
            && !thinking_acc.is_empty();

        if needs_code_continuation {
            // Stage 1 finished cleanly at `"done": true` (`<= 448` tokens), so Ollama's MLX runner is immediately
            // idle with the full prompt prefix warm in KV cache! Clear any truncated code fragment and emit clean code with `think: false`.
            content_acc.clear();
            let stage1_think_tok = eval_count;
            let capped_notes: String = thinking_acc.chars().take(2048).collect();
            let mut followup_msgs = messages.clone();
            followup_msgs.push(serde_json::json!({
                "role": "user",
                "content": format!(
                    "REASONING_SCRATCHPAD:\n{capped_notes}\n\nNow emit ONLY the complete plain-text code edit immediately:"
                )
            }));
            let mut followup_body = body.clone();
            followup_body["messages"] = serde_json::json!(followup_msgs);
            followup_body["think"] = serde_json::json!(false);
            followup_body["options"]["num_predict"] = serde_json::json!(requested_max_out);

            let resp2 = self
                .client
                .post(&endpoint)
                .header("Content-Type", "application/json")
                .body(serde_json::to_string(&followup_body)?)
                .send()
                .await
                .with_context(|| format!("failed connecting to Ollama followup {endpoint}"))?;
            if resp2.status().is_success() {
                let mut s2 = resp2.bytes_stream();
                let mut lb2 = String::new();
                while let Some(Ok(b2)) = s2.next().await {
                    lb2.push_str(&String::from_utf8_lossy(&b2));
                    while let Some(nl) = lb2.find('\n') {
                        let ln: String = lb2.drain(..=nl).collect();
                        let tr = ln.trim();
                        if tr.is_empty() {
                            continue;
                        }
                        raw_wire_response.push_str(tr);
                        raw_wire_response.push('\n');
                        if let Ok(fr) = serde_json::from_str::<serde_json::Value>(tr) {
                            if let Some(cd) = fr["message"]["content"].as_str()
                                && !cd.is_empty()
                            {
                                content_acc.push_str(cd);
                                on_chunk(StreamChunk::ContentDelta(cd.to_string()));
                            }
                            if fr["done"].as_bool().unwrap_or(false) {
                                prompt_eval_count +=
                                    fr["prompt_eval_count"].as_u64().unwrap_or(0) as u32;
                                prompt_eval_cached_count +=
                                    fr["prompt_eval_cached_count"].as_u64().unwrap_or(0) as u32;
                                eval_count = stage1_think_tok
                                    + (fr["eval_count"].as_u64().unwrap_or(0) as u32);
                            }
                        }
                    }
                }
            }
        }

        // Also split inline `<think>...</think>` blocks if a custom model emitted inline tags
        let (final_thinking, final_content) = split_inline_think_tags(thinking_acc, content_acc);

        let (reasoning_tokens, code_output_tokens) =
            partition_output_tokens(eval_count, &final_thinking, &final_content);

        if eval_duration_ms == 0 {
            eval_duration_ms = started.elapsed().as_millis() as u64;
        }

        let full_spec = format!("ollama/{model_tag}");
        let (cost_usd, cloud_equiv_usd) = self.pricing.compute_costs(
            &full_spec,
            prompt_eval_count,
            prompt_eval_cached_count,
            eval_count,
        );

        let usage = TokenUsage {
            input_tokens: prompt_eval_count,
            cached_input_tokens: prompt_eval_cached_count,
            reasoning_tokens,
            code_output_tokens,
            prefill_duration_ms,
            eval_duration_ms,
            cost_usd,
            cloud_equiv_usd,
            accepted_diff_tokens: 0,
        };
        let wire = RawWireExchange {
            provider: "ollama".into(),
            model: model_tag,
            endpoint,
            request_payload,
            response_payload: raw_wire_response,
            timestamp_utc,
        };
        let response = GenerateResponse {
            content: final_content,
            thinking: final_thinking,
            tool_calls: Vec::new(),
            usage,
            wire,
        };
        on_chunk(StreamChunk::Finished(Box::new(response.clone())));
        Ok(response)
    }
}

pub(crate) fn split_inline_think_tags(
    mut existing_thinking: String,
    content: String,
) -> (String, String) {
    if let Some(start) = content.find("<think>")
        && let Some(end) = content.find("</think>")
        && end > start
    {
        let inner = &content[start + 7..end];
        if !existing_thinking.is_empty() {
            existing_thinking.push('\n');
        }
        existing_thinking.push_str(inner.trim());
        let mut cleaned = String::new();
        cleaned.push_str(&content[..start]);
        cleaned.push_str(&content[end + 8..]);
        return (existing_thinking, cleaned.trim_start().to_string());
    }
    // Handle Jinja templates (Qwen3.5 / GLM) that pre-append `<think>\n` to the prompt so the
    // model output begins directly inside the thought block and only emits closing `</think>`.
    if !content.contains("<think>")
        && let Some(end) = content.find("</think>")
    {
        let inner = &content[..end];
        if !existing_thinking.is_empty() {
            existing_thinking.push('\n');
        }
        existing_thinking.push_str(inner.trim());
        let cleaned = content[end + 8..].trim_start().to_string();
        return (existing_thinking, cleaned);
    }
    (existing_thinking, content)
}

pub(crate) fn partition_output_tokens(
    total_eval_tokens: u32,
    thinking: &str,
    content: &str,
) -> (u32, u32) {
    if thinking.is_empty() {
        return (0, total_eval_tokens);
    }
    if content.is_empty() {
        return (total_eval_tokens, 0);
    }
    let t_chars = thinking.len() as f64;
    let c_chars = content.len() as f64;
    let ratio = t_chars / (t_chars + c_chars);
    let reason = ((total_eval_tokens as f64) * ratio).round() as u32;
    let code = total_eval_tokens.saturating_sub(reason);
    (reason, code)
}
