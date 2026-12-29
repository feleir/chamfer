use crate::ollama::{partition_output_tokens, split_inline_think_tags};
use crate::pricing::PricingRegistry;
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_core::{
    GenerateRequest, GenerateResponse, LlmProvider, MessageRole, ModelInfo, NativeToolCall,
    RawWireExchange, StreamCallback, StreamChunk, TokenUsage,
};
use chrono::Utc;
use futures::StreamExt;
use reqwest::Client;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// OpenAI-compatible SSE Streaming Adapter (supports OpenAI, OpenRouter, DeepSeek, Groq, vLLM, llama.cpp, LM Studio).
#[derive(Clone)]
pub struct OpenAiCompatProvider {
    client: Client,
    provider_label: &'static str,
    base_url: String,
    api_key: Option<String>,
    pricing: PricingRegistry,
}

impl OpenAiCompatProvider {
    pub fn new(
        provider_label: &'static str,
        base_url: impl Into<String>,
        api_key: Option<String>,
        pricing: PricingRegistry,
    ) -> Self {
        Self {
            client: Client::new(),
            provider_label,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
            pricing,
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatProvider {
    fn provider_name(&self) -> &'static str {
        self.provider_label
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.client.get(&url);
        if let Some(ref key) = self.api_key {
            req = req.bearer_auth(key);
        }
        let resp: serde_json::Value = req.send().await?.error_for_status()?.json().await?;
        let list = resp["data"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|m| ModelInfo {
                        id: m["id"].as_str().unwrap_or_default().to_string(),
                        provider: self.provider_label.into(),
                        size_bytes: None,
                        context_length: None,
                        supports_thinking: false,
                        runner: None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(list)
    }

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        mut on_chunk: StreamCallback,
    ) -> Result<GenerateResponse> {
        let endpoint = format!("{}/chat/completions", self.base_url);
        let (_, model_name) = PricingRegistry::split_model_spec(&req.model);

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
                let mut obj = serde_json::json!({ "role": role });
                if m.role == MessageRole::Assistant
                    && m.tool_calls.is_some()
                    && m.content.is_empty()
                {
                    obj["content"] = serde_json::Value::Null;
                } else {
                    obj["content"] = serde_json::json!(m.content);
                }
                if let Some(ref tcs) = m.tool_calls {
                    obj["tool_calls"] = serde_json::json!(tcs);
                }
                if let Some(ref id) = m.tool_call_id {
                    obj["tool_call_id"] = serde_json::json!(id);
                }
                if let Some(ref name) = m.name {
                    obj["name"] = serde_json::json!(name);
                }
                obj
            })
            .collect();

        let mut payload = serde_json::json!({
            "model": model_name,
            "messages": messages,
            "temperature": req.temperature,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        let think_budget = if req.response_format.is_some() {
            // Constrained JSON schema decoding runs strictly without `<think>` scratchpad tags.
            0
        } else {
            req.thinking.budget_tokens(448)
        };
        let enable_thinking = think_budget > 0;
        let code_max = req.max_output_tokens.unwrap_or(2048);
        let total_max = if self.provider_label == "vllm" || self.provider_label == "fermion" {
            // CRITICAL: `vllm-mlx` and `fermion serve` count `thinking_tokens + code_tokens`
            // combined in `max_tokens`. Add `think_budget` on top of `code_max` so large multi-file
            // or full-webapp generations never get artificially choked!
            code_max.min(8192).saturating_add(think_budget).min(12288)
        } else {
            code_max
        };
        payload["max_tokens"] = serde_json::json!(total_max);

        if let Some(ref rf) = req.response_format {
            payload["response_format"] = rf.clone();
        }
        if let Some(ref tools) = req.tools
            && !tools.is_empty()
        {
            payload["tools"] = serde_json::json!(tools);
        }
        if self.provider_label == "vllm" {
            // CRITICAL FIX: Set BOTH top-level `enable_thinking` AND `chat_template_kwargs.enable_thinking`.
            // `vllm_mlx/server.py` checks top-level `enable_thinking` (defaulting to True!) to decide
            // whether to attach `ThinkingAwareLogitsProcessor`. Omitting top-level `enable_thinking: false`
            // caused `vllm-mlx` to inject `</think>` at token 448 of source code on ThinkingMode::Off turns!
            payload["enable_thinking"] = serde_json::json!(enable_thinking);
            payload["chat_template_kwargs"] =
                serde_json::json!({ "enable_thinking": enable_thinking });
            if enable_thinking {
                payload["thinking_token_budget"] = serde_json::json!(think_budget);
            }
        } else if self.provider_label == "fermion" {
            // Fermion Neutrino-2 continuous reasoning-effort control:
            // `ThinkingMode::Off` -> `reasoning_effort="none"` + `enable_thinking=false` (0 think tokens),
            // while bounded repair/hard turns map cleanly to `"minimal" | "low" | "medium" | "high"`.
            payload["enable_thinking"] = serde_json::json!(enable_thinking);
            if enable_thinking {
                let effort = if think_budget <= 256 {
                    "minimal"
                } else if think_budget <= 512 {
                    "low"
                } else if think_budget <= 1024 {
                    "medium"
                } else {
                    "high"
                };
                payload["reasoning_effort"] = serde_json::json!(effort);
                payload["thinking_budget"] = serde_json::json!(think_budget);
            } else {
                payload["reasoning_effort"] = serde_json::json!("none");
            }
        }

        let request_payload = serde_json::to_string_pretty(&payload)?;
        let timestamp_utc = Utc::now().to_rfc3339();
        let started = Instant::now();

        let mut builder = self
            .client
            .post(&endpoint)
            .header("Content-Type", "application/json")
            .body(request_payload.clone());
        if let Some(ref key) = self.api_key {
            builder = builder.bearer_auth(key);
        }

        let resp = builder.send().await?;
        if !resp.status().is_success() {
            bail!(
                "{} HTTP {}: {}",
                self.provider_label,
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut raw_wire = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut tool_calls_acc: BTreeMap<u64, (String, String, String)> = BTreeMap::new();
        let mut input_tokens = 0u32;
        let mut cached_input_tokens = 0u32;
        let mut output_tokens = 0u32;
        let mut reported_reasoning_tokens: Option<u32> = None;
        let mut prefill_duration_ms = 0u64;
        let mut eval_duration_ms = 0u64;
        let mut first_token_at: Option<Instant> = None;

        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let line: String = line_buf.drain(..=nl).collect();
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                raw_wire.push_str(trimmed);
                raw_wire.push('\n');
                let Some(data) = trimmed.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    continue;
                }
                if let Ok(frame) = serde_json::from_str::<serde_json::Value>(data) {
                    if let Some(r_delta) = frame["choices"][0]["delta"]["reasoning_content"]
                        .as_str()
                        .or_else(|| frame["choices"][0]["delta"]["reasoning"].as_str())
                        && !r_delta.is_empty()
                    {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        thinking_acc.push_str(r_delta);
                        on_chunk(StreamChunk::ThinkingDelta(r_delta.to_string()));
                    }
                    if let Some(c_delta) = frame["choices"][0]["delta"]["content"].as_str()
                        && !c_delta.is_empty()
                    {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        content_acc.push_str(c_delta);
                        on_chunk(StreamChunk::ContentDelta(c_delta.to_string()));
                    }
                    if let Some(tc_arr) = frame["choices"][0]["delta"]["tool_calls"].as_array() {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        for (pos, tc) in tc_arr.iter().enumerate() {
                            let idx = tc["index"].as_u64().unwrap_or(pos as u64);
                            let entry = tool_calls_acc
                                .entry(idx)
                                .or_insert_with(|| (String::new(), String::new(), String::new()));
                            if let Some(id) = tc["id"].as_str()
                                && !id.is_empty()
                            {
                                entry.0 = id.to_string();
                            }
                            if let Some(fn_obj) = tc.get("function") {
                                if let Some(name) = fn_obj["name"].as_str()
                                    && !name.is_empty()
                                {
                                    entry.1.push_str(name);
                                }
                                if let Some(args) = fn_obj["arguments"].as_str() {
                                    entry.2.push_str(args);
                                }
                            }
                        }
                    }
                    if let Some(fs) = frame.get("fermion_stats")
                        && !fs.is_null()
                    {
                        if let Some(ps) = fs["prefill_s"].as_f64() {
                            prefill_duration_ms = (ps * 1000.0).round().max(0.0) as u64;
                        }
                        if let Some(tps) = fs["decode_tok_s"].as_f64()
                            && let Some(ct) = fs["completion_tokens"].as_u64()
                            && tps > 0.0
                            && ct > 0
                        {
                            eval_duration_ms = ((ct as f64 / tps) * 1000.0).round().max(1.0) as u64;
                        }
                        if cached_input_tokens == 0
                            && let Some(cc) = fs["cached_tokens"].as_u64()
                        {
                            cached_input_tokens = cc as u32;
                        }
                    }
                    if let Some(u) = frame.get("usage")
                        && !u.is_null()
                    {
                        input_tokens = u["prompt_tokens"].as_u64().unwrap_or(0) as u32;
                        cached_input_tokens = u["prompt_tokens_details"]["cached_tokens"]
                            .as_u64()
                            .unwrap_or(cached_input_tokens as u64)
                            as u32;
                        output_tokens = u["completion_tokens"].as_u64().unwrap_or(0) as u32;
                        if let Some(rt) =
                            u["completion_tokens_details"]["reasoning_tokens"].as_u64()
                        {
                            reported_reasoning_tokens = Some(rt as u32);
                        }
                        if let Some(pm) = u["prefill_duration_ms"].as_u64() {
                            prefill_duration_ms = pm;
                        }
                        if let Some(em) = u["eval_duration_ms"].as_u64() {
                            eval_duration_ms = em;
                        }
                    }
                }
            }
        }

        let (final_thinking, final_content) = split_inline_think_tags(thinking_acc, content_acc);
        let (reasoning_tokens, code_output_tokens) = if let Some(rt) = reported_reasoning_tokens {
            let clamped_rt = rt.min(output_tokens);
            (clamped_rt, output_tokens.saturating_sub(clamped_rt))
        } else {
            partition_output_tokens(output_tokens, &final_thinking, &final_content)
        };
        let spec = format!("{}/{model_name}", self.provider_label);
        let (cost_usd, cloud_equiv_usd) =
            self.pricing
                .compute_costs(&spec, input_tokens, cached_input_tokens, output_tokens);

        let total_elapsed_ms = started.elapsed().as_millis().max(1) as u64;
        if eval_duration_ms == 0 {
            if let Some(ft) = first_token_at {
                eval_duration_ms = ft.elapsed().as_millis().max(1) as u64;
                if prefill_duration_ms == 0 {
                    prefill_duration_ms = ft.saturating_duration_since(started).as_millis() as u64;
                }
            } else {
                eval_duration_ms = total_elapsed_ms;
            }
        }
        let parsed_tool_calls: Vec<NativeToolCall> = tool_calls_acc
            .into_iter()
            .filter(|(_, (_, name, _))| !name.is_empty())
            .map(|(idx, (id, name, args_raw))| {
                let call_id = if id.is_empty() {
                    format!("call_{idx}")
                } else {
                    id
                };
                let arguments = if args_raw.trim().is_empty() {
                    serde_json::json!({})
                } else {
                    serde_json::from_str(&args_raw).unwrap_or_else(|_| serde_json::json!({}))
                };
                NativeToolCall {
                    id: call_id,
                    name,
                    arguments,
                }
            })
            .collect();

        let response = GenerateResponse {
            content: final_content,
            thinking: final_thinking,
            tool_calls: parsed_tool_calls,
            usage: TokenUsage {
                input_tokens,
                cached_input_tokens,
                reasoning_tokens,
                code_output_tokens,
                prefill_duration_ms,
                eval_duration_ms,
                cost_usd,
                cloud_equiv_usd,
                accepted_diff_tokens: 0,
            },
            wire: RawWireExchange {
                provider: self.provider_label.into(),
                model: model_name,
                endpoint,
                request_payload,
                response_payload: raw_wire,
                timestamp_utc,
            },
        };
        on_chunk(StreamChunk::Finished(Box::new(response.clone())));
        Ok(response)
    }
}

/// Native Anthropic Messages API Adapter with automatic `cache_control` blocks and prompt-cache token accounting.
#[derive(Clone)]
pub struct AnthropicProvider {
    client: Client,
    api_base: String,
    api_key: String,
    pricing: PricingRegistry,
}

impl AnthropicProvider {
    pub fn new(api_key: String, api_base: Option<String>, pricing: PricingRegistry) -> Self {
        Self {
            client: Client::new(),
            api_base: api_base
                .unwrap_or_else(|| "https://api.anthropic.com/v1".into())
                .trim_end_matches('/')
                .to_string(),
            api_key,
            pricing,
        }
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    fn provider_name(&self) -> &'static str {
        "anthropic"
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(vec![ModelInfo {
            id: "claude-sonnet-4-5".into(),
            provider: "anthropic".into(),
            size_bytes: None,
            context_length: Some(200_000),
            supports_thinking: true,
            runner: None,
        }])
    }

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        mut on_chunk: StreamCallback,
    ) -> Result<GenerateResponse> {
        let endpoint = format!("{}/messages", self.api_base);
        let (_, model_name) = PricingRegistry::split_model_spec(&req.model);

        let mut system_blocks = Vec::new();
        let mut chat_messages = Vec::new();
        for m in &req.messages {
            match m.role {
                MessageRole::System => {
                    system_blocks.push(serde_json::json!({
                        "type": "text",
                        "text": m.content,
                        "cache_control": { "type": "ephemeral" }
                    }));
                }
                MessageRole::User | MessageRole::Assistant | MessageRole::Tool => {
                    let role = if m.role == MessageRole::Assistant {
                        "assistant"
                    } else {
                        "user"
                    };
                    let mut block = serde_json::json!({ "type": "text", "text": m.content });
                    if m.cacheable {
                        block["cache_control"] = serde_json::json!({ "type": "ephemeral" });
                    }
                    chat_messages.push(serde_json::json!({
                        "role": role,
                        "content": [block]
                    }));
                }
            }
        }

        let payload = serde_json::json!({
            "model": model_name,
            "max_tokens": req.max_output_tokens.unwrap_or(4096),
            "temperature": req.temperature,
            "system": system_blocks,
            "messages": chat_messages,
            "stream": true,
        });
        let request_payload = serde_json::to_string_pretty(&payload)?;
        let timestamp_utc = Utc::now().to_rfc3339();
        let started = Instant::now();

        let resp = self
            .client
            .post(&endpoint)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .body(request_payload.clone())
            .send()
            .await?;

        if !resp.status().is_success() {
            bail!(
                "Anthropic HTTP {}: {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut raw_wire = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut input_tokens = 0u32;
        let mut cached_input_tokens = 0u32;
        let mut output_tokens = 0u32;

        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let line: String = line_buf.drain(..=nl).collect();
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                raw_wire.push_str(trimmed);
                raw_wire.push('\n');
                if let Some(data) = trimmed.strip_prefix("data:")
                    && let Ok(frame) = serde_json::from_str::<serde_json::Value>(data.trim())
                {
                    match frame["type"].as_str().unwrap_or("") {
                        "message_start" => {
                            let u = &frame["message"]["usage"];
                            let uncached = u["input_tokens"].as_u64().unwrap_or(0) as u32;
                            let cache_read =
                                u["cache_read_input_tokens"].as_u64().unwrap_or(0) as u32;
                            let cache_create =
                                u["cache_creation_input_tokens"].as_u64().unwrap_or(0) as u32;
                            input_tokens = uncached + cache_read + cache_create;
                            cached_input_tokens = cache_read;
                        }
                        "content_block_delta" => {
                            if let Some(txt) = frame["delta"]["text"].as_str() {
                                content_acc.push_str(txt);
                                on_chunk(StreamChunk::ContentDelta(txt.to_string()));
                            }
                            if let Some(th) = frame["delta"]["thinking"].as_str() {
                                thinking_acc.push_str(th);
                                on_chunk(StreamChunk::ThinkingDelta(th.to_string()));
                            }
                        }
                        "message_delta" => {
                            output_tokens =
                                frame["usage"]["output_tokens"].as_u64().unwrap_or(0) as u32;
                        }
                        _ => {}
                    }
                }
            }
        }

        let (reason_tok, code_tok) =
            partition_output_tokens(output_tokens, &thinking_acc, &content_acc);
        let spec = format!("anthropic/{model_name}");
        let (cost_usd, cloud_equiv_usd) =
            self.pricing
                .compute_costs(&spec, input_tokens, cached_input_tokens, output_tokens);

        let response = GenerateResponse {
            content: content_acc,
            thinking: thinking_acc,
            tool_calls: Vec::new(),
            usage: TokenUsage {
                input_tokens,
                cached_input_tokens,
                reasoning_tokens: reason_tok,
                code_output_tokens: code_tok,
                prefill_duration_ms: 0,
                eval_duration_ms: started.elapsed().as_millis() as u64,
                cost_usd,
                cloud_equiv_usd,
                accepted_diff_tokens: 0,
            },
            wire: RawWireExchange {
                provider: "anthropic".into(),
                model: model_name,
                endpoint,
                request_payload,
                response_payload: raw_wire,
                timestamp_utc,
            },
        };
        on_chunk(StreamChunk::Finished(Box::new(response.clone())));
        Ok(response)
    }
}

/// Native Google Gemini Streaming Adapter with `usageMetadata` & cached-token accounting.
#[derive(Clone)]
pub struct GeminiProvider {
    client: Client,
    api_base: String,
    api_key: String,
    pricing: PricingRegistry,
}

impl GeminiProvider {
    pub fn new(api_key: String, api_base: Option<String>, pricing: PricingRegistry) -> Self {
        let client = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(25))
            .read_timeout(std::time::Duration::from_secs(180))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            client,
            api_base: api_base
                .unwrap_or_else(|| "https://generativelanguage.googleapis.com/v1beta".into())
                .trim_end_matches('/')
                .to_string(),
            api_key,
            pricing,
        }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    fn provider_name(&self) -> &'static str {
        "gemini"
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        let endpoint = format!("{}/models", self.api_base);
        let resp = self
            .client
            .get(&endpoint)
            .header("x-goog-api-key", &self.api_key)
            .send()
            .await
            .context("failed querying Gemini models list")?;
        if !resp.status().is_success() {
            bail!(
                "Gemini models HTTP {}: {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }
        let body: serde_json::Value = resp.json().await?;
        let mut out = Vec::new();
        if let Some(arr) = body["models"].as_array() {
            for m in arr {
                let raw_name = m["name"].as_str().unwrap_or("");
                let id = raw_name.strip_prefix("models/").unwrap_or(raw_name);
                let methods = m["supportedGenerationMethods"]
                    .as_array()
                    .map(|a| a.iter().any(|v| v.as_str() == Some("generateContent")))
                    .unwrap_or(false);
                if methods
                    && id.starts_with("gemini-")
                    && !id.contains("tts")
                    && !id.contains("image")
                    && !id.contains("embedding")
                    && !id.contains("robotics")
                    && !id.contains("computer-use")
                {
                    let ctx = m["inputTokenLimit"].as_u64().map(|v| v as u32);
                    let thinking = m["thinking"]
                        .as_bool()
                        .unwrap_or(id.contains("2.5") || id.contains("gemini-3"));
                    out.push(ModelInfo {
                        id: id.to_string(),
                        provider: "gemini".into(),
                        size_bytes: None,
                        context_length: ctx,
                        supports_thinking: thinking,
                        runner: Some("google-cloud".into()),
                    });
                }
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        mut on_chunk: StreamCallback,
    ) -> Result<GenerateResponse> {
        let (_, model_name) = PricingRegistry::split_model_spec(&req.model);
        let endpoint = format!(
            "{}/models/{model_name}:streamGenerateContent?alt=sse",
            self.api_base
        );

        let mut system_text = String::new();
        let mut contents = Vec::new();
        for m in &req.messages {
            match m.role {
                MessageRole::System => {
                    if !system_text.is_empty() {
                        system_text.push('\n');
                    }
                    system_text.push_str(&m.content);
                }
                MessageRole::User | MessageRole::Assistant | MessageRole::Tool => {
                    let role = if m.role == MessageRole::Assistant {
                        "model"
                    } else {
                        "user"
                    };
                    contents.push(serde_json::json!({
                        "role": role,
                        "parts": [{ "text": m.content }]
                    }));
                }
            }
        }

        let base_max_out = req.max_output_tokens.unwrap_or(4096);
        // Note: Gemini's `maxOutputTokens` covers BOTH `thoughtsTokenCount` and `candidatesTokenCount`
        // in a single pass, so reserve generous headroom to prevent mid-patch `MAX_TOKENS` truncation.
        let mut gen_cfg = serde_json::json!({
            "temperature": req.temperature,
            "maxOutputTokens": base_max_out.saturating_add(4096).max(6144),
        });
        let think_budget = if req.response_format.is_some() {
            0
        } else {
            req.thinking.budget_tokens(1024)
        };
        if let Some(ref rf) = req.response_format
            && let Some(schema) = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| rf.get("schema"))
        {
            gen_cfg["responseMimeType"] = serde_json::json!("application/json");
            gen_cfg["responseJsonSchema"] = schema.clone();
        }
        let supports_gemini_thinking_cfg = model_name.contains("2.5")
            || model_name.contains("gemini-3")
            || model_name.contains("gemini-4")
            || model_name.contains("flash")
            || model_name.contains("pro")
            || model_name.contains("helium")
            || model_name.contains("hydrogen")
            || model_name.contains("latest");
        if think_budget == 0 && supports_gemini_thinking_cfg {
            gen_cfg["thinkingConfig"] = serde_json::json!({ "thinkingBudget": 0 });
            gen_cfg["maxOutputTokens"] = serde_json::json!(base_max_out.max(8192));
        } else if think_budget > 0 && supports_gemini_thinking_cfg {
            gen_cfg["thinkingConfig"] = serde_json::json!({
                "thinkingBudget": think_budget,
                "includeThoughts": true
            });
            // Reserve 16,384 total output tokens on Gemini 3/4 hybrid-thinking models so 5k+ thought traces
            // never truncate the `SEARCH/REPLACE` patch right before emission!
            gen_cfg["maxOutputTokens"] =
                serde_json::json!(base_max_out.saturating_add(think_budget).max(16384));
        }

        let mut payload = serde_json::json!({
            "contents": contents,
            "generationConfig": gen_cfg,
        });
        if !system_text.is_empty() {
            payload["systemInstruction"] = serde_json::json!({
                "parts": [{ "text": system_text }]
            });
        }
        let request_payload = serde_json::to_string_pretty(&payload)?;
        let timestamp_utc = Utc::now().to_rfc3339();
        let started = Instant::now();

        let mut attempt = 0u32;
        let resp = loop {
            let send_res = self
                .client
                .post(&endpoint)
                .header("x-goog-api-key", &self.api_key)
                .header("content-type", "application/json")
                .body(request_payload.clone())
                .send()
                .await;

            let candidate = match send_res {
                Ok(c) => c,
                Err(_e) if attempt < 3 => {
                    attempt += 1;
                    tokio::time::sleep(std::time::Duration::from_secs(6 * u64::from(attempt)))
                        .await;
                    continue;
                }
                Err(e) => return Err(e).context("failed connecting to Gemini API"),
            };

            let status_u16 = candidate.status().as_u16();
            if (status_u16 == 429 || status_u16 == 503) && attempt < 4 {
                let err_text = candidate.text().await.unwrap_or_default();
                // Fail fast if quota limit for this model is 0 or daily free-tier RPD cap is exhausted
                if status_u16 == 429
                    && (err_text.contains("limit: 0")
                        || err_text.contains("per day limit exceeded"))
                {
                    bail!("Gemini HTTP 429 Quota Exhausted: {err_text}");
                }
                attempt += 1;
                let wait_secs = if status_u16 == 503 {
                    5 * u64::from(attempt)
                } else {
                    12 * u64::from(attempt)
                };
                tokio::time::sleep(std::time::Duration::from_secs(wait_secs)).await;
                continue;
            }
            break candidate;
        };

        if !resp.status().is_success() {
            bail!(
                "Gemini HTTP {}: {}",
                resp.status(),
                resp.text().await.unwrap_or_default()
            );
        }

        let mut stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut raw_wire = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut input_tokens = 0u32;
        let mut cached_input_tokens = 0u32;
        let mut thoughts_tokens = 0u32;
        let mut candidate_tokens = 0u32;

        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let line: String = line_buf.drain(..=nl).collect();
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                raw_wire.push_str(trimmed);
                raw_wire.push('\n');
                if let Some(data) = trimmed.strip_prefix("data:")
                    && let Ok(frame) = serde_json::from_str::<serde_json::Value>(data.trim())
                {
                    if let Some(parts) = frame["candidates"][0]["content"]["parts"].as_array() {
                        for p in parts {
                            let txt = p["text"].as_str().unwrap_or("");
                            if p["thought"].as_bool().unwrap_or(false) {
                                thinking_acc.push_str(txt);
                                on_chunk(StreamChunk::ThinkingDelta(txt.to_string()));
                            } else if !txt.is_empty() {
                                content_acc.push_str(txt);
                                on_chunk(StreamChunk::ContentDelta(txt.to_string()));
                            }
                        }
                    }
                    let meta = &frame["usageMetadata"];
                    if !meta.is_null() {
                        input_tokens = meta["promptTokenCount"].as_u64().unwrap_or(0) as u32;
                        cached_input_tokens =
                            meta["cachedContentTokenCount"].as_u64().unwrap_or(0) as u32;
                        thoughts_tokens = meta["thoughtsTokenCount"].as_u64().unwrap_or(0) as u32;
                        candidate_tokens =
                            meta["candidatesTokenCount"].as_u64().unwrap_or(0) as u32;
                    }
                }
            }
        }

        let total_out = thoughts_tokens + candidate_tokens;
        let spec = format!("gemini/{model_name}");
        let (cost_usd, cloud_equiv_usd) =
            self.pricing
                .compute_costs(&spec, input_tokens, cached_input_tokens, total_out);

        let response = GenerateResponse {
            content: content_acc,
            thinking: thinking_acc,
            tool_calls: Vec::new(),
            usage: TokenUsage {
                input_tokens,
                cached_input_tokens,
                reasoning_tokens: thoughts_tokens,
                code_output_tokens: candidate_tokens,
                prefill_duration_ms: 0,
                eval_duration_ms: started.elapsed().as_millis() as u64,
                cost_usd,
                cloud_equiv_usd,
                accepted_diff_tokens: 0,
            },
            wire: RawWireExchange {
                provider: "gemini".into(),
                model: model_name,
                endpoint: "generativelanguage.googleapis.com/v1beta".into(),
                request_payload,
                response_payload: raw_wire,
                timestamp_utc,
            },
        };
        on_chunk(StreamChunk::Finished(Box::new(response.clone())));
        Ok(response)
    }
}

type ScriptedTurn = (String, Vec<NativeToolCall>);

/// Deterministic Mock Provider for fast unit tests and CI simulations.
#[derive(Clone)]
pub struct MockLlmProvider {
    scripted_outputs: Arc<Mutex<Vec<ScriptedTurn>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl MockLlmProvider {
    pub fn with_outputs(outputs: Vec<String>) -> Self {
        Self {
            scripted_outputs: Arc::new(Mutex::new(
                outputs.into_iter().map(|s| (s, Vec::new())).collect(),
            )),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_scripted_turns(turns: Vec<(String, Vec<NativeToolCall>)>) -> Self {
        Self {
            scripted_outputs: Arc::new(Mutex::new(turns)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn recorded_requests(&self) -> Vec<GenerateRequest> {
        self.recorded_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl LlmProvider for MockLlmProvider {
    fn provider_name(&self) -> &'static str {
        "mock"
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(vec![ModelInfo {
            id: "mock-coder".into(),
            provider: "mock".into(),
            size_bytes: None,
            context_length: Some(8192),
            supports_thinking: false,
            runner: Some("deterministic".into()),
        }])
    }

    async fn stream_generate(
        &self,
        req: GenerateRequest,
        mut on_chunk: StreamCallback,
    ) -> Result<GenerateResponse> {
        self.recorded_requests.lock().unwrap().push(req.clone());
        let (content, tool_calls) = {
            let mut guard = self.scripted_outputs.lock().unwrap();
            if guard.is_empty() {
                (String::new(), Vec::new())
            } else {
                guard.remove(0)
            }
        };
        if !content.is_empty() {
            on_chunk(StreamChunk::ContentDelta(content.clone()));
        }
        let req_str = serde_json::to_string(&req)?;
        let resp = GenerateResponse {
            content: content.clone(),
            thinking: String::new(),
            tool_calls,
            usage: TokenUsage {
                input_tokens: (req_str.len() / 4) as u32,
                cached_input_tokens: 0,
                reasoning_tokens: 0,
                code_output_tokens: (content.len() / 4).max(1) as u32,
                prefill_duration_ms: 1,
                eval_duration_ms: 2,
                cost_usd: 0.0,
                cloud_equiv_usd: 0.001,
                accepted_diff_tokens: 0,
            },
            wire: RawWireExchange {
                provider: "mock".into(),
                model: req.model,
                endpoint: "mock://memory".into(),
                request_payload: req_str,
                response_payload: content,
                timestamp_utc: Utc::now().to_rfc3339(),
            },
        };
        on_chunk(StreamChunk::Finished(Box::new(resp.clone())));
        Ok(resp)
    }
}
