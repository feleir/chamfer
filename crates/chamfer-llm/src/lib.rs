pub mod cloud;
pub mod fermion;
pub mod hardware;
pub mod ollama;
pub mod pricing;
pub mod smart_router;
pub mod vllm_mlx;

pub use cloud::{AnthropicProvider, GeminiProvider, MockLlmProvider, OpenAiCompatProvider};
pub use fermion::{
    DEFAULT_FERMION_MODEL, DEFAULT_FERMION_PORT, FERMION_INSTALL_COMMAND, FermionManager,
    FermionServeOptions, FermionServerStatus, build_fermion_serve_args, find_fermion_binary,
    is_fermion_model_cached, normalize_fermion_model_id, should_enable_fermion_spec_calibrate,
};
pub use hardware::{
    HardwareProfile, HardwareTier, RecommendedLocalConfig, UserChamferConfig,
    is_offline_mode_configured, probe_hardware, recommend_local_config,
    should_enable_vllm_embedding,
};
pub use ollama::{OllamaProvider, OllamaRunningModel};
pub use pricing::{DefaultsConfig, ModelProfile, PricingRegistry};
pub use smart_router::{
    RoutingDecision, RoutingPolicy, SmartModelRouter, TaskRoutingSignals,
    detect_configured_cloud_model, detect_midstream_repetition_loop, is_local_provider_spec,
};
pub use vllm_mlx::{
    DEFAULT_ASSISTANT_4B_TURBO_EAGLE3_HEAD, DEFAULT_VLLM_EMBEDDING_MODEL, DEFAULT_VLLM_MLX_MODEL,
    DEFAULT_VLLM_MLX_PORT, VllmMlxCandidateModel, VllmMlxManager, VllmMlxServerStatus,
    VllmServeOptions, build_tuned_serve_options, build_vllm_mlx_serve_args,
    build_vllm_mlx_serve_args_with_options, discover_mlx_models, find_vllm_mlx_binary,
    infer_default_eagle3_head, infer_default_speculative_drafter, is_valid_mlx_checkpoint_dir,
    normalize_hf_model_id, prefers_standard_vllm_mlx_server, resolve_local_fused_or_textonly_dir,
    resolve_remote_hf_alias, write_models_config_yaml,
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
    pub offline_only: bool,
}

impl ProviderRouter {
    pub fn new(pricing: PricingRegistry, ollama_base_url: Option<String>) -> Self {
        Self {
            pricing,
            ollama_base_url,
            offline_only: is_offline_mode_configured(false),
        }
    }

    pub fn with_offline(mut self, offline_only: bool) -> Self {
        self.offline_only = offline_only || is_offline_mode_configured(false);
        self
    }

    fn ensure_loopback_if_offline(&self, provider: &str, url: &str) -> Result<()> {
        if !self.offline_only {
            return Ok(());
        }
        let lower = url.to_ascii_lowercase();
        let is_local = lower.contains("://127.0.0.1")
            || lower.contains("://localhost")
            || lower.contains("://[::1]");
        if !is_local {
            anyhow::bail!(
                "AIR-GAPPED OFFLINE LOCK ACTIVE (`--offline`): blocked outbound connection to non-loopback provider '{provider}' ({url})"
            );
        }
        Ok(())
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
            "ollama" => {
                let adapter =
                    OllamaProvider::new(self.ollama_base_url.clone(), self.pricing.clone());
                self.ensure_loopback_if_offline("ollama", adapter.base_url())?;
                Ok(Arc::new(adapter))
            }
            "openai" => {
                let key = Self::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key");
                let base = std::env::var("OPENAI_BASE_URL")
                    .unwrap_or_else(|_| "https://api.openai.com/v1".into());
                self.ensure_loopback_if_offline("openai", &base)?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "openai",
                    base,
                    key,
                    self.pricing.clone(),
                )))
            }
            "openrouter" => {
                self.ensure_loopback_if_offline("openrouter", "https://openrouter.ai/api/v1")?;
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
                self.ensure_loopback_if_offline("deepseek", "https://api.deepseek.com/v1")?;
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
            "fermion" => {
                let base = std::env::var("FERMION_BASE_URL")
                    .or_else(|_| std::env::var("LOCAL_OPENAI_URL"))
                    .unwrap_or_else(|_| "http://127.0.0.1:8000/v1".into());
                self.ensure_loopback_if_offline("fermion", &base)?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    "fermion",
                    base,
                    Self::resolve_api_key(&["FERMION_API_KEY"], "fermion_api_key"),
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
                self.ensure_loopback_if_offline(label, &base)?;
                Ok(Arc::new(OpenAiCompatProvider::new(
                    label,
                    base,
                    Self::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key"),
                    self.pricing.clone(),
                )))
            }
            "anthropic" => {
                let base = std::env::var("ANTHROPIC_BASE_URL")
                    .unwrap_or_else(|_| "https://api.anthropic.com".into());
                self.ensure_loopback_if_offline("anthropic", &base)?;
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
                self.ensure_loopback_if_offline(
                    "gemini",
                    "https://generativelanguage.googleapis.com",
                )?;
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
        assert!(args.contains(&"--kv-cache-quantization".to_string()));
        assert!(args.contains(&"--reasoning-parser".to_string()));
        assert!(args.contains(&"qwen3".to_string()));
        // Smoking Gun #1 regression guard: never pass global `--default-thinking-token-budget`!
        assert!(!args.contains(&"--default-thinking-token-budget".to_string()));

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

    #[test]
    fn offline_loopback_guard_and_default_apple_silicon_embedding_policy() {
        let reg = PricingRegistry::load_builtin().unwrap();
        let offline_router = ProviderRouter::new(reg, None).with_offline(true);

        // Loopback local engines are allowed in strict air-gapped `--offline` mode
        assert!(offline_router.resolve("ollama/qwen3.5:4b").is_ok());
        assert!(
            offline_router
                .resolve("vllm/mlx-community/Qwen3.5-4B-MLX-4bit")
                .is_ok()
        );
        // Remote cloud endpoints are hard-blocked before any socket or API key lookup!
        let err = offline_router
            .resolve("gemini/gemini-2.5-flash")
            .err()
            .expect("cloud blocked in offline mode");
        assert!(err.to_string().contains("AIR-GAPPED OFFLINE LOCK ACTIVE"));

        // Embedding policy: enabled by default on >=16GB Apple Silicon, user-disableable via CLI override
        let m2_16gb = HardwareProfile {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_brand: "Apple M2".into(),
            physical_cores: 8,
            total_ram_gb: 16.0,
            gpu_backend: "apple-metal-mlx".into(),
            vram_or_metal_budget_gb: 12.0,
            tier: HardwareTier::Balanced16Gb,
            has_vllm_mlx: true,
            has_ollama: true,
            has_llama_server: false,
        };
        assert!(should_enable_vllm_embedding(None, &m2_16gb));
        assert!(!should_enable_vllm_embedding(Some(false), &m2_16gb));

        let opts = VllmServeOptions {
            auto_unload_idle_secs: Some(600),
            enable_embedding: true,
            embedding_model: DEFAULT_VLLM_EMBEDDING_MODEL.to_string(),
            served_model_alias: None,
            cache_memory_mb: 2560,
            max_num_seqs: 4,
            enable_mtp: false,
            ssd_cache_dir: None,
            offline: false,
        };
        let args = build_vllm_mlx_serve_args_with_options(
            "vllm/mlx-community/Qwen3.5-4B-MLX-4bit",
            "127.0.0.1",
            8000,
            &opts,
        );
        assert!(args.contains(&"--embedding-model".to_string()));
        assert!(args.contains(&DEFAULT_VLLM_EMBEDDING_MODEL.to_string()));

        // Implicit template-prefilled `<think>\n` closing `</think>` split check
        let (th, clean) = crate::ollama::split_inline_think_tags(
            String::new(),
            "Checking off-by-one boundary\n</think>\nsrc/lib.rs\n<<<<<<< SEARCH\n".into(),
        );
        assert_eq!(th, "Checking off-by-one boundary");
        assert!(clean.starts_with("src/lib.rs\n"));

        // Verify `write_models_config_yaml` emits valid `vllm-mlx 0.6+` `manager:` + `models:` list schema
        let yaml_p = write_models_config_yaml(
            18999,
            &[
                "chamfer-qwen3.5-4b-patch-v1".to_string(),
                "mlx-community/Qwen3.5-9B-MLX-4bit".to_string(),
            ],
            Some(600),
            &m2_16gb,
        )
        .unwrap();
        let yaml_txt = std::fs::read_to_string(&yaml_p).unwrap();
        let _ = std::fs::remove_file(&yaml_p);
        assert!(yaml_txt.contains("manager:\n  memory_budget_gb: 8.8"));
        assert!(yaml_txt.contains("models:\n  - name: \"chamfer-qwen3.5-4b-patch-v1\""));
        assert!(yaml_txt.contains("preload: true"));
        assert!(yaml_txt.contains("- name: \"mlx-community/Qwen3.5-9B-MLX-4bit\""));
        assert!(yaml_txt.contains("preload: false"));
        assert_eq!(
            resolve_remote_hf_alias("vllm/chamfer-qwen3.5-4b-reasoner-v1"),
            Some("Feleir/chamfer-qwen3.5-4b-reasoner-v1")
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-qwen3.5-4b-patch-v1"),
            Some("Feleir/chamfer-qwen3.5-4b-patch-v1")
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-assistant-4b-turbo"),
            Some("Feleir/chamfer-assistant-4b-turbo")
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-assistant-4b-v2"),
            Some("Feleir/chamfer-assistant-4b-v2")
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-assistant-9b-v1"),
            Some("Feleir/chamfer-assistant-9b-v1")
        );
        assert_eq!(
            infer_default_eagle3_head("chamfer-assistant-4b-turbo"),
            Some(DEFAULT_ASSISTANT_4B_TURBO_EAGLE3_HEAD.to_string())
        );
        assert_eq!(infer_default_eagle3_head("chamfer-assistant-4b-v2"), None);
        assert!(!prefers_standard_vllm_mlx_server(
            "chamfer-assistant-4b-turbo"
        ));
        assert!(prefers_standard_vllm_mlx_server("chamfer-assistant-4b-v2"));
        assert!(prefers_standard_vllm_mlx_server("chamfer-assistant-9b-v1"));
        assert!(!prefers_standard_vllm_mlx_server(
            "chamfer-assistant-30b-k64-v1"
        ));
        assert_eq!(
            resolve_remote_hf_alias("chamfer-assistant-30b-k64-v1"),
            Some("Feleir/chamfer-assistant-30b-k64-v1")
        );
        assert_eq!(
            infer_default_speculative_drafter("chamfer-assistant-30b-k64-v1"),
            None
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-qwen3-coder-30b-k64-v1"),
            Some("Feleir/chamfer-qwen3-coder-30b-k64-v1")
        );
        assert_eq!(
            resolve_remote_hf_alias("chamfer-qwen2.5-coder-14b-v2"),
            Some("Feleir/chamfer-qwen2.5-coder-14b-v2")
        );
        assert_eq!(
            infer_default_speculative_drafter("chamfer-qwen3-coder-30b-k64-v1"),
            None
        );
        assert_eq!(
            resolve_remote_hf_alias("mlx-community/Qwen3.5-4B-MLX-4bit"),
            None
        );
    }

    #[test]
    fn smart_3gate_router_skips_fast_tier_on_hard_tasks_and_escalates_hybrid_cloud_only_on_local_fail()
     {
        let router = SmartModelRouter::new(
            RoutingPolicy::Hybrid,
            false,
            vec![
                "vllm/chamfer-qwen3.5-4b-patch-v1".into(),
                "vllm/mlx-community/Qwen3.5-9B-MLX-4bit".into(),
            ],
            Some("gemini/gemini-flash-latest".into()),
        );

        // 1) Simple surgical single-file Python edit -> Gate 1 selects fast Turn-0 patch specialist (`ThinkingMode::Off`)
        let easy_sig = TaskRoutingSignals {
            prompt_text: "Strip trailing hyphens in make_slug".into(),
            repo_file_count: 12,
            editable_file_count: 1,
            target_total_loc: 80,
            max_cyclomatic_complexity: 4,
            primary_language: "py".into(),
            turn_index: 0,
            ..Default::default()
        };
        let d0 = router.select_for_turn(&easy_sig, false);
        assert_eq!(d0.selected_model, "vllm/chamfer-qwen3.5-4b-patch-v1");
        assert_eq!(d0.tier_index, 0);
        assert!(!d0.is_cloud_burst);
        assert_eq!(
            d0.recommended_thinking,
            Some(chamfer_core::ThinkingMode::Off)
        );

        // 2) Complex C-to-Safe-Rust migration or multi-library scientific puzzle -> Gate 1 skips 0-think tier directly to 9B!
        let hard_sig = TaskRoutingSignals {
            prompt_text: "LONG-HORIZON MIGRATION WAVE: Translate C alphametics backtracking solver into safe Rust".into(),
            repo_file_count: 25,
            editable_file_count: 2,
            target_total_loc: 240,
            max_cyclomatic_complexity: 14,
            primary_language: "rs".into(),
            turn_index: 0,
            is_migration_wave: true,
            ..Default::default()
        };
        let d_skip = router.select_for_turn(&hard_sig, false);
        assert_eq!(
            d_skip.selected_model,
            "vllm/mlx-community/Qwen3.5-9B-MLX-4bit"
        );
        assert_eq!(d_skip.tier_role, "local-reasoner-skip-t0");
        assert!(!d_skip.is_cloud_burst);

        // 3) Gate 3: if Turn 0 already ran 9B (`fast_tier_already_skipped_on_turn0 = true`) and failed Seatbelt UTs,
        //    Turn 1 bursts to Hybrid Cloud! Whereas in `--offline` mode, cloud burst is strictly blocked.
        let mut fail_turn1 = hard_sig.clone();
        fail_turn1.turn_index = 1;
        fail_turn1.has_compiler_or_test_failure = true;
        let d_burst = router.select_for_turn(&fail_turn1, true);
        assert_eq!(d_burst.selected_model, "gemini/gemini-flash-latest");
        assert!(d_burst.is_cloud_burst);

        let airgapped_router = SmartModelRouter::new(
            RoutingPolicy::Hybrid,
            true,
            vec![
                "vllm/chamfer-qwen3.5-4b-patch-v1".into(),
                "vllm/mlx-community/Qwen3.5-9B-MLX-4bit".into(),
            ],
            Some("gemini/gemini-flash-latest".into()),
        );
        let d_offline = airgapped_router.select_for_turn(&fail_turn1, true);
        assert!(!d_offline.is_cloud_burst);
        assert_eq!(
            d_offline.selected_model,
            "vllm/mlx-community/Qwen3.5-9B-MLX-4bit"
        );

        // 4) Gate 2 mid-stream repetition loop detector
        let repeated = "    let x = compute_value(a, b);\n".repeat(30);
        assert!(detect_midstream_repetition_loop(&repeated));
        assert!(!detect_midstream_repetition_loop(
            "pub fn ok() -> i32 {\n    42\n}\n"
        ));
    }

    #[test]
    fn fermion_neutrino2_profile_router_and_serve_args_work_in_offline_mode() {
        let reg = PricingRegistry::load_builtin().unwrap();
        let (prov, name) = PricingRegistry::split_model_spec("fermion/neutrino-2");
        assert_eq!(prov, "fermion");
        assert_eq!(name, "neutrino-2");

        let prof = reg.profile_for("fermion/neutrino-2");
        assert_eq!(prof.provider, "fermion");
        assert!(prof.supports_thinking);
        assert!(!prof.default_thinking);
        assert_eq!(prof.default_num_ctx, 32768);
        assert_eq!(prof.input_cost_per_1m_usd, 0.0);
        assert!(is_local_provider_spec("fermion/neutrino-2"));

        let offline_router = ProviderRouter::new(reg, None).with_offline(true);
        assert!(offline_router.resolve("fermion/neutrino-2").is_ok());

        assert_eq!(
            normalize_fermion_model_id("fermion/FermionResearch/Neutrino-2"),
            "neutrino-2"
        );
        let opts = FermionServeOptions {
            kv_mode: "compact".into(),
            ctx: "32k".into(),
            effort: "none".into(),
            no_spec: false,
            spec_calibrate: true,
            max_new_ceiling: 12288,
        };
        let args = build_fermion_serve_args("fermion/neutrino-2", "127.0.0.1", 8000, &opts);
        assert_eq!(args[0], "serve");
        assert_eq!(args[1], "neutrino-2");
        assert!(args.contains(&"--kv".to_string()));
        assert!(args.contains(&"compact".to_string()));
        assert!(args.contains(&"--effort".to_string()));
        assert!(args.contains(&"none".to_string()));
        assert!(args.contains(&"--max-new-ceiling".to_string()));
        assert!(args.contains(&"12288".to_string()));

        // Speculative verify-cost calibration defaults ON for M1-M3, OFF for M4/M5+
        let m2_hw = HardwareProfile {
            os: "macos".into(),
            arch: "aarch64".into(),
            cpu_brand: "Apple M2".into(),
            physical_cores: 8,
            total_ram_gb: 16.0,
            gpu_backend: "apple-metal-mlx".into(),
            vram_or_metal_budget_gb: 12.0,
            tier: HardwareTier::Balanced16Gb,
            has_vllm_mlx: true,
            has_ollama: true,
            has_llama_server: false,
        };
        let mut m4_hw = m2_hw.clone();
        m4_hw.cpu_brand = "Apple M4 Max".into();
        assert!(should_enable_fermion_spec_calibrate(&m2_hw));
        assert!(!should_enable_fermion_spec_calibrate(&m4_hw));
    }
}
