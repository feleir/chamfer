use anyhow::{Context, Result};
use chamfer_core::{EditFormatKind, ThinkingMode};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

const BUILTIN_MODELS_TOML: &str = include_str!("../../../presets/models.toml");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DefaultsConfig {
    pub localizer_model: String,
    pub coder_model: String,
    pub dreamer_model: String,
    pub cloud_reference_input_per_1m_usd: f64,
    pub cloud_reference_output_per_1m_usd: f64,
    pub max_dream_rule_tokens_per_scope: u32,
    pub default_num_ctx: u32,
}

impl Default for DefaultsConfig {
    fn default() -> Self {
        Self {
            localizer_model: "ollama/qwen3.5:4b".into(),
            coder_model: "ollama/qwen3.5:9b".into(),
            dreamer_model: "ollama/qwen3.5:4b".into(),
            cloud_reference_input_per_1m_usd: 3.00,
            cloud_reference_output_per_1m_usd: 15.00,
            max_dream_rule_tokens_per_scope: 200,
            default_num_ctx: 8192,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub provider: String,
    pub model_name: String,
    #[serde(default)]
    pub preferred_edit_format: EditFormatKind,
    #[serde(default = "default_ctx")]
    pub default_num_ctx: u32,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default)]
    pub default_thinking: bool,
    #[serde(default)]
    pub input_cost_per_1m_usd: f64,
    #[serde(default)]
    pub cached_input_cost_per_1m_usd: f64,
    #[serde(default)]
    pub output_cost_per_1m_usd: f64,
}

fn default_ctx() -> u32 {
    8192
}
fn default_temp() -> f32 {
    0.1
}

impl ModelProfile {
    pub fn default_thinking_mode(&self) -> ThinkingMode {
        if self.default_thinking {
            ThinkingMode::On
        } else {
            ThinkingMode::Off
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct RawPricingFile {
    #[serde(default)]
    defaults: Option<DefaultsConfig>,
    #[serde(default)]
    models: HashMap<String, ModelProfile>,
}

#[derive(Debug, Clone)]
pub struct PricingRegistry {
    pub defaults: DefaultsConfig,
    pub models: HashMap<String, ModelProfile>,
}

impl Default for PricingRegistry {
    fn default() -> Self {
        Self::load_builtin().expect("built-in presets/models.toml must parse")
    }
}

impl PricingRegistry {
    pub fn load_builtin() -> Result<Self> {
        let parsed: RawPricingFile =
            toml::from_str(BUILTIN_MODELS_TOML).context("invalid built-in models.toml")?;
        Ok(Self {
            defaults: parsed.defaults.unwrap_or_default(),
            models: parsed.models,
        })
    }

    pub fn load_with_repo_overrides(repo_root: Option<&Path>) -> Result<Self> {
        let mut reg = Self::load_builtin()?;
        if let Ok(home) = std::env::var("HOME") {
            let user_file = std::path::PathBuf::from(home).join(".config/chamfer/models.toml");
            if user_file.is_file()
                && let Ok(raw) = std::fs::read_to_string(&user_file)
                && let Ok(extra) = toml::from_str::<RawPricingFile>(&raw)
            {
                if let Some(d) = extra.defaults {
                    reg.defaults = d;
                }
                for (k, v) in extra.models {
                    reg.models.insert(k, v);
                }
            }
        }
        if let Some(root) = repo_root {
            let override_file = root.join(".chamfer").join("pricing.toml");
            if override_file.is_file() {
                let raw = std::fs::read_to_string(&override_file)?;
                let extra: RawPricingFile = toml::from_str(&raw)?;
                if let Some(d) = extra.defaults {
                    reg.defaults = d;
                }
                for (k, v) in extra.models {
                    reg.models.insert(k, v);
                }
            }
        }
        Ok(reg)
    }

    /// Parses `"ollama/qwen3.5:9b"`, `"vllm/mlx-community/..."`, or bare `"qwen3.5:9b"`.
    pub fn split_model_spec(spec: &str) -> (String, String) {
        if let Some((prov, name)) = spec.split_once('/') {
            let normalized = match prov {
                "vllm-mlx" | "mlx" => Some("vllm"),
                "ollama" | "openai" | "anthropic" | "gemini" | "openrouter" | "deepseek"
                | "vllm" | "fermion" | "llamacpp" | "mock" => Some(prov),
                _ => None,
            };
            if let Some(canon_prov) = normalized {
                return (canon_prov.to_string(), name.to_string());
            }
        }
        ("ollama".to_string(), spec.to_string())
    }

    pub fn profile_for(&self, spec: &str) -> ModelProfile {
        let (provider, model_name) = Self::split_model_spec(spec);
        let canonical_key = format!("{provider}/{model_name}");
        if let Some(p) = self.models.get(&canonical_key) {
            return p.clone();
        }
        if let Some(p) = self.models.get(spec) {
            return p.clone();
        }
        let is_local = matches!(
            provider.as_str(),
            "ollama" | "vllm" | "fermion" | "llamacpp" | "mock"
        );
        let lower = model_name.to_ascii_lowercase();
        let supports_thinking = lower.contains("qwen3")
            || lower.contains("qwen4")
            || lower.contains("neutrino")
            || lower.contains("gemma-4")
            || lower.contains("gemma4")
            || lower.contains("deepseek-r1")
            || lower.contains("mimo");
        ModelProfile {
            provider: provider.clone(),
            model_name,
            preferred_edit_format: EditFormatKind::SearchReplace,
            default_num_ctx: if provider == "fermion" {
                32768
            } else if provider == "vllm" {
                16384
            } else {
                self.defaults.default_num_ctx
            },
            temperature: 0.1,
            supports_thinking,
            default_thinking: false,
            input_cost_per_1m_usd: if is_local {
                0.0
            } else {
                self.defaults.cloud_reference_input_per_1m_usd
            },
            cached_input_cost_per_1m_usd: 0.0,
            output_cost_per_1m_usd: if is_local {
                0.0
            } else {
                self.defaults.cloud_reference_output_per_1m_usd
            },
        }
    }

    /// Returns `(actual_cost_usd, cloud_reference_equiv_usd)`.
    pub fn compute_costs(
        &self,
        spec: &str,
        input_tokens: u32,
        cached_input_tokens: u32,
        total_output_tokens: u32,
    ) -> (f64, f64) {
        let profile = self.profile_for(spec);
        let uncached_in = input_tokens.saturating_sub(cached_input_tokens) as f64;
        let cached_in = cached_input_tokens.min(input_tokens) as f64;
        let out = total_output_tokens as f64;

        let actual = (uncached_in * profile.input_cost_per_1m_usd
            + cached_in * profile.cached_input_cost_per_1m_usd
            + out * profile.output_cost_per_1m_usd)
            / 1_000_000.0;

        let cloud_equiv = ((input_tokens as f64) * self.defaults.cloud_reference_input_per_1m_usd
            + out * self.defaults.cloud_reference_output_per_1m_usd)
            / 1_000_000.0;

        (actual, cloud_equiv)
    }
}
