pub mod cloud;
pub mod ollama;
pub mod pricing;
pub mod vllm_mlx;

pub use cloud::{AnthropicProvider, GeminiProvider, MockLlmProvider, OpenAiCompatProvider};
pub use ollama::{OllamaProvider, OllamaRunningModel};
pub use pricing::{DefaultsConfig, ModelProfile, PricingRegistry};
pub use vllm_mlx::{
    DEFAULT_VLLM_MLX_MODEL, DEFAULT_VLLM_MLX_PORT, VllmMlxCandidateModel, VllmMlxManager,
    VllmMlxServerStatus, build_vllm_mlx_serve_args, discover_mlx_models, find_vllm_mlx_binary,
    normalize_hf_model_id,
};

use anyhow::{Context, Result};
use chamfer_core::LlmProvider;
use std::sync::Arc;

/// Multi-provider factory routing `"ollama/..."`, `"openai/..."`, `"anthropic/..."`, `"gemini/..."`,
/// `"openrouter/..."`, `"deepseek/..."`, `"vllm/..."`, `"llamacpp/..."`.
#[derive(Clone)]
pub struct ProviderRouter {
    pub pricing: PricingRegistry,
    pub ollama_base_url: Option<String>,
}

impl ProviderRouter {
    pub fn new(pricing: PricingRegistry, ollama_base_url: Option<String>) -> Self {
        Self {
            pricing,
            ollama_base_url,
        }
    }

    pub fn resolve_api_key(env_vars: &[&str], key_filename: &str) -> Option<String> {
        for var in env_vars {
            if let Ok(val) = std::env::var(var) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        let home = std::env::var("HOME").ok()?;
        let path = std::path::PathBuf::from(home)
            .join(".config")
            .join("chamfer")
            .join(key_filename);
        let raw = std::fs::read_to_string(path).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    pub fn resolve(&self, model_spec: &str) -> Result<Arc<dyn LlmProvider>> {
        let (provider, _) = PricingRegistry::split_model_spec(model_spec);
        match provider.as_str() {
            "ollama" => Ok(Arc::new(OllamaProvider::new(
                self.ollama_base_url.clone(),
                self.pricing.clone(),
            ))),
            "openai" => {
                let key = Self::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key");
                let base = std::env::var("OPENAI_BASE_URL")
                    .unwrap_or_else(|_| "https://api.openai.com/v1".into());
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "openai",
                    base,
                    key,
                    self.pricing.clone(),
                )))
            }
            "openrouter" => {
                let key = Self::resolve_api_key(&["OPENROUTER_API_KEY"], "openrouter_api_key")
                    .context(
                        "OPENROUTER_API_KEY env var or ~/.config/chamfer/openrouter_api_key required",
                    )?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "openrouter",
                    "https://openrouter.ai/api/v1",
                    Some(key),
                    self.pricing.clone(),
                )))
            }
            "deepseek" => {
                let key = Self::resolve_api_key(&["DEEPSEEK_API_KEY"], "deepseek_api_key")
                    .context(
                        "DEEPSEEK_API_KEY env var or ~/.config/chamfer/deepseek_api_key required",
                    )?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "deepseek",
                    "https://api.deepseek.com/v1",
                    Some(key),
                    self.pricing.clone(),
                )))
            }
            "vllm" | "vllm-mlx" | "mlx" | "llamacpp" => {
                let label = if provider == "llamacpp" {
                    "llamacpp"
                } else {
                    "vllm"
                };
                let base = std::env::var("LOCAL_OPENAI_URL")
                    .unwrap_or_else(|_| "http://127.0.0.1:8000/v1".into());
                Ok(Arc::new(OpenAiCompatProvider::new(
                    label,
                    base,
                    Self::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key"),
                    self.pricing.clone(),
                )))
            }
            "anthropic" => {
                let key = Self::resolve_api_key(&["ANTHROPIC_API_KEY"], "anthropic_api_key")
                    .context(
                        "ANTHROPIC_API_KEY env var or ~/.config/chamfer/anthropic_api_key required",
                    )?;
                Ok(Arc::new(AnthropicProvider::new(
                    key,
                    std::env::var("ANTHROPIC_BASE_URL").ok(),
                    self.pricing.clone(),
                )))
            }
            "gemini" => {
                let key =
                    Self::resolve_api_key(&["GEMINI_API_KEY", "GOOGLE_API_KEY"], "gemini_api_key")
                        .context(
                            "GEMINI_API_KEY env var or ~/.config/chamfer/gemini_api_key required",
                        )?;
                Ok(Arc::new(GeminiProvider::new(
                    key,
                    None,
                    self.pricing.clone(),
                )))
            }
            other => anyhow::bail!("unsupported LLM provider prefix: '{other}'"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pricing_registry_computes_cache_discounts_and_ollama_cloud_equivalent() {
        let reg = PricingRegistry::load_builtin().unwrap();
        let (local_cost, local_equiv) = reg.compute_costs("ollama/qwen3.5:9b", 2_000, 1_000, 400);
        assert_eq!(local_cost, 0.0);
        // 2000 * $3/1M + 400 * $15/1M = $0.006 + $0.006 = $0.012
        assert!((local_equiv - 0.012).abs() < 1e-8);

        // Anthropic cache hit discount: 1000 uncached ($3/1M) + 9000 cached ($0.30/1M) + 500 out ($15/1M)
        let (anth_cost, _) = reg.compute_costs("anthropic/claude-sonnet-4-5", 10_000, 9_000, 500);
        let expected = (1_000.0 * 3.0 + 9_000.0 * 0.30 + 500.0 * 15.0) / 1_000_000.0;
        assert!((anth_cost - expected).abs() < 1e-8);
    }

    #[test]
    fn vllm_mlx_serve_args_and_hf_cache_scanner_configure_continuous_batching_and_qwen3_parser() {
        let args = build_vllm_mlx_serve_args(
            "vllm/mlx-community/Qwen3.5-4B-MLX-4bit",
            "127.0.0.1",
            8000,
            Some(600),
        );
        assert_eq!(args[0], "serve");
        assert_eq!(args[1], "mlx-community/Qwen3.5-4B-MLX-4bit");
        assert!(args.contains(&"--continuous-batching".to_string()));
        assert!(args.contains(&"--enable-prefix-cache".to_string()));
        assert!(args.contains(&"--reasoning-parser".to_string()));
        assert!(args.contains(&"qwen3".to_string()));

        let qwen4_args = build_vllm_mlx_serve_args(
            "vllm/mlx-community/Qwen4-35B-A3B-4bit-text",
            "127.0.0.1",
            8000,
            None,
        );
        assert!(qwen4_args.contains(&"qwen3".to_string()));

        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp
            .path()
            .join("models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/rev1");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(snap.join("model.safetensors"), vec![0u8; 4096]).unwrap();

        let discovered = discover_mlx_models(Some(tmp.path()));
        let qwen = discovered
            .iter()
            .find(|m| m.hf_id == "mlx-community/Qwen3.5-4B-MLX-4bit")
            .expect("cached Qwen3.5-4B-MLX-4bit discovered");
        assert_eq!(qwen.cached_bytes, Some(4096));
        assert!(qwen.recommended_note.is_some());
    }
}
