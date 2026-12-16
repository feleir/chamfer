pub mod cloud;
pub mod ollama;
pub mod pricing;

pub use cloud::{AnthropicProvider, GeminiProvider, MockLlmProvider, OpenAiCompatProvider};
pub use ollama::{OllamaProvider, OllamaRunningModel};
pub use pricing::{DefaultsConfig, ModelProfile, PricingRegistry};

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

    pub fn resolve(&self, model_spec: &str) -> Result<Arc<dyn LlmProvider>> {
        let (provider, _) = PricingRegistry::split_model_spec(model_spec);
        match provider.as_str() {
            "ollama" => Ok(Arc::new(OllamaProvider::new(
                self.ollama_base_url.clone(),
                self.pricing.clone(),
            ))),
            "openai" => {
                let key = std::env::var("OPENAI_API_KEY").ok();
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
                let key = std::env::var("OPENROUTER_API_KEY")
                    .context("OPENROUTER_API_KEY environment variable required")?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "openrouter",
                    "https://openrouter.ai/api/v1",
                    Some(key),
                    self.pricing.clone(),
                )))
            }
            "deepseek" => {
                let key = std::env::var("DEEPSEEK_API_KEY")
                    .context("DEEPSEEK_API_KEY environment variable required")?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "deepseek",
                    "https://api.deepseek.com/v1",
                    Some(key),
                    self.pricing.clone(),
                )))
            }
            "vllm" | "llamacpp" => {
                let base = std::env::var("LOCAL_OPENAI_URL")
                    .unwrap_or_else(|_| "http://127.0.0.1:8000/v1".into());
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "openai",
                    base,
                    std::env::var("OPENAI_API_KEY").ok(),
                    self.pricing.clone(),
                )))
            }
            "anthropic" => {
                let key = std::env::var("ANTHROPIC_API_KEY")
                    .context("ANTHROPIC_API_KEY environment variable required")?;
                Ok(Arc::new(AnthropicProvider::new(
                    key,
                    std::env::var("ANTHROPIC_BASE_URL").ok(),
                    self.pricing.clone(),
                )))
            }
            "gemini" => {
                let key = std::env::var("GEMINI_API_KEY")
                    .or_else(|_| std::env::var("GOOGLE_API_KEY"))
                    .context("GEMINI_API_KEY environment variable required")?;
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
        let (local_cost, local_equiv) =
            reg.compute_costs("ollama/qwen3.5:9b", 2_000, 1_000, 400);
        assert_eq!(local_cost, 0.0);
        // 2000 * $3/1M + 400 * $15/1M = $0.006 + $0.006 = $0.012
        assert!((local_equiv - 0.012).abs() < 1e-8);

        // Anthropic cache hit discount: 1000 uncached ($3/1M) + 9000 cached ($0.30/1M) + 500 out ($15/1M)
        let (anth_cost, _) =
            reg.compute_costs("anthropic/claude-sonnet-4-5", 10_000, 9_000, 500);
        let expected = (1_000.0 * 3.0 + 9_000.0 * 0.30 + 500.0 * 15.0) / 1_000_000.0;
        assert!((anth_cost - expected).abs() < 1e-8);
    }
}
