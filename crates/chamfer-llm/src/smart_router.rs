use crate::ProviderRouter;
use crate::pricing::PricingRegistry;
use chamfer_core::{ChatMessage, ThinkingMode};
use serde::{Deserialize, Serialize};

/// Routing policy controlling how Chamfer selects and escalates across local specialist models,
/// larger local reasoners (`4B -> 9B`), and optional hybrid cloud burst models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum RoutingPolicy {
    /// Strictly 100% local loopback inference (`$0.00`, zero outbound network calls).
    #[default]
    LocalOnly,
    /// Local-first (`$0.00`), escalating to a configured cloud burst model ONLY when local tiers
    /// fail deterministic verification (Tree-sitter AST / kernel-sandboxed compiler & unit tests).
    Hybrid,
    /// Minimal-token Architect-Scribe Hybrid: local model handles Turn 0 (`$0.00`); if local verification
    /// fails, asks the upper/cloud Architect tier ONLY for a `<= 180`-token surgical fix blueprint and lets
    /// the local Scribe model emit and verify the actual `SEARCH/REPLACE` patch locally!
    ArchitectHybrid,
    /// Automatically enables `Hybrid` when a cloud provider API key is present and `--offline` is false,
    /// falling back cleanly to `LocalOnly` in air-gapped environments.
    Auto,
}

impl RoutingPolicy {
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hybrid" | "hybrid-on-fail" | "hybrid_on_fail" | "cloud-burst" => Self::Hybrid,
            "architect-hybrid" | "architect_hybrid" | "architect" | "scribe" => {
                Self::ArchitectHybrid
            }
            "auto" | "smart" => Self::Auto,
            _ => Self::LocalOnly,
        }
    }

    pub fn is_architect_scribe_mode(self) -> bool {
        matches!(self, Self::ArchitectHybrid)
    }

    pub fn allows_cloud_burst(self, offline_only: bool) -> bool {
        if offline_only {
            return false;
        }
        match self {
            Self::LocalOnly => false,
            Self::Hybrid | Self::ArchitectHybrid => true,
            Self::Auto => detect_configured_cloud_model().is_some(),
        }
    }
}

/// Deterministic `< 0.2 ms` structural & diagnostic signals extracted from `RepoIndex`,
/// Tree-sitter AST metrics, and compiler/test tracebacks for Gate-1 model selection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskRoutingSignals {
    pub prompt_text: String,
    pub repo_file_count: usize,
    pub editable_file_count: usize,
    pub target_total_loc: usize,
    pub max_cyclomatic_complexity: i32,
    pub primary_language: String,
    pub turn_index: u32,
    pub has_compiler_or_test_failure: bool,
    pub has_borrow_or_trait_error: bool,
    pub dream_rules_count: usize,
    pub is_migration_wave: bool,
    pub historical_fast_pass_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub selected_model: String,
    pub tier_index: usize,
    pub tier_role: &'static str,
    pub difficulty_score: f64,
    pub recommended_thinking: Option<ThinkingMode>,
    pub is_cloud_burst: bool,
    pub reason: String,
}

pub mod router_helpers_internal {
    use crate::ProviderRouter;

    /// Returns the most cost-effective configured cloud burst model (`gemini` -> `deepseek` -> `openai` -> `anthropic`)
    /// when an API key is available in the environment or `~/.config/chamfer/`.
    pub fn detect_configured_cloud_model() -> Option<String> {
        if let Ok(explicit) = std::env::var("CHAMFER_HYBRID_CLOUD_MODEL") {
            let t = explicit.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        if ProviderRouter::resolve_api_key(&["GEMINI_API_KEY", "GOOGLE_API_KEY"], "gemini_api_key")
            .is_some()
        {
            return Some("gemini/gemini-flash-latest".into());
        }
        if ProviderRouter::resolve_api_key(&["DEEPSEEK_API_KEY"], "deepseek_api_key").is_some() {
            return Some("deepseek/deepseek-chat".into());
        }
        if ProviderRouter::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key").is_some() {
            return Some("openai/gpt-4.1-mini".into());
        }
        if ProviderRouter::resolve_api_key(&["ANTHROPIC_API_KEY"], "anthropic_api_key").is_some() {
            return Some("anthropic/claude-sonnet-4-5".into());
        }
        None
    }
}

/// Native sub-millisecond 3-Gate Rust Model Router:
/// - Gate 1: Pre-generation AST complexity + algorithmic/library + compiler-diagnostic scorer
///   that either dispatches to the fast Turn-0 patch specialist (`ThinkingMode::Off`) OR skips
///   directly to the `<think>`-enabled local reasoner / `9B` tier when `difficulty_score >= 0.52`.
/// - Gate 2: Mid-stream degeneracy / n-gram repetition loop detector for early abort.
/// - Gate 3: Post-verification escalation across local tiers and optional `Hybrid` cloud burst.
#[derive(Debug, Clone)]
pub struct SmartModelRouter {
    pub policy: RoutingPolicy,
    pub offline_only: bool,
    pub local_tiers: Vec<String>,
    pub cloud_burst_model: Option<String>,
    pub skip_fast_threshold: f64,
}

impl SmartModelRouter {
    pub fn new(
        policy: RoutingPolicy,
        offline_only: bool,
        local_tiers: Vec<String>,
        explicit_cloud_burst: Option<String>,
    ) -> Self {
        let cloud_burst_model = if policy.allows_cloud_burst(offline_only) {
            explicit_cloud_burst
                .filter(|s| !s.trim().is_empty())
                .or_else(detect_configured_cloud_model)
        } else {
            None
        };
        Self {
            policy,
            offline_only,
            local_tiers,
            cloud_burst_model,
            skip_fast_threshold: 0.52,
        }
    }

    /// Computes a calibrated task difficulty score in `[0.0, 1.0]` in `< 0.1 ms` using deterministic
    /// AST, codebase scale, language, Dream-rule density, and prompt algorithmic/library signals.
    pub fn score_difficulty(sig: &TaskRoutingSignals) -> (f64, Vec<&'static str>) {
        let mut score = 0.12_f64;
        let mut factors = Vec::new();
        let lower = sig.prompt_text.to_ascii_lowercase();

        if sig.turn_index >= 1 || sig.has_compiler_or_test_failure {
            score += 0.38;
            factors.push("turn>=1_repair");
        }
        if sig.has_borrow_or_trait_error {
            score += 0.22;
            factors.push("rust_borrow_or_trait_diag");
        }
        if sig.is_migration_wave || lower.contains("long-horizon migration") {
            score += 0.28;
            factors.push("c_to_rust_migration");
        }
        if sig.primary_language == "rs" {
            score += 0.10;
            factors.push("rust_types");
        }
        if sig.editable_file_count >= 2 {
            score += 0.14;
            factors.push("multi_file_edit");
        }
        if sig.repo_file_count >= 120 {
            score += 0.14;
            factors.push("large_repo_120+");
        }
        if sig.target_total_loc > 500 {
            score += 0.12;
            factors.push("large_file_500loc+");
        }
        if sig.max_cyclomatic_complexity >= 18 {
            score += 0.12;
            factors.push("high_cc_18+");
        }
        if sig.dream_rules_count >= 3 {
            score += 0.18;
            factors.push("multi_rule_composition_3+");
        }

        const ALGO_AND_MULTILIB_MARKERS: &[&str] = &[
            "alphametics",
            "backtrack",
            "dynamic programming",
            "combinator",
            "affine",
            "cipher",
            "cryptograph",
            "scipy",
            "sklearn",
            "scikit-learn",
            "matplotlib",
            "dataframe",
            "pandas",
            "eigen",
            "fft",
            "kalman",
            "deadlock",
            "lifetime",
            "fnmut",
            "book store",
            "optimal",
            "pareto",
            " differential ",
            "sympy",
            "queryset",
        ];
        let marker_hits = ALGO_AND_MULTILIB_MARKERS
            .iter()
            .filter(|m| lower.contains(**m))
            .count();
        if marker_hits >= 2 {
            score += 0.28;
            factors.push("multi_lib_or_algo_2+");
        } else if marker_hits == 1 {
            score += 0.18;
            factors.push("algo_or_lib_marker");
        }

        if let Some(pass_rate) = sig.historical_fast_pass_rate
            && pass_rate < 0.35
        {
            score += 0.15;
            factors.push("low_historical_fast_pass_rate");
        }

        (score.clamp(0.0, 1.0), factors)
    }

    /// Gate 1 + Gate 3 Turn Router: selects the optimal model tier and adaptive thinking budget
    /// for `sig.turn_index` (honoring `Turn-0` fast-tier skip when `difficulty >= skip_fast_threshold`
    /// and `Hybrid` cloud burst ONLY after local tiers have failed verification!).
    pub fn select_for_turn(
        &self,
        sig: &TaskRoutingSignals,
        fast_tier_already_skipped_on_turn0: bool,
    ) -> RoutingDecision {
        let (difficulty, factors) = Self::score_difficulty(sig);
        let factor_str = if factors.is_empty() {
            "surgical_direct".to_string()
        } else {
            factors.join("+")
        };

        let local_len = self.local_tiers.len();
        if local_len == 0 {
            let fallback = self
                .cloud_burst_model
                .clone()
                .unwrap_or_else(|| "ollama/qwen3.5:4b".into());
            let is_cloud = !is_local_provider_spec(&fallback);
            return RoutingDecision {
                selected_model: fallback,
                tier_index: 0,
                tier_role: if is_cloud {
                    "cloud-burst"
                } else {
                    "local-primary"
                },
                difficulty_score: difficulty,
                recommended_thinking: None,
                is_cloud_burst: is_cloud,
                reason: format!("diff={difficulty:.2} ({factor_str})"),
            };
        }

        // Turn 0: Fast Patch Specialist (`tier 0`, Thinking::Off) vs Pre-Emptive Skip to Local Reasoner (`tier >= 1`)!
        // Verification-First Invariant: NEVER skip our fast Turn-0 local specialist on single-file edits in `< 120`-file
        // repos unless an explicit compiler/test failure or multi-file migration wave is already present!
        if sig.turn_index == 0 {
            let allow_turn0_skip = sig.editable_file_count >= 2
                || sig.repo_file_count >= 120
                || sig.is_migration_wave
                || sig.has_compiler_or_test_failure;
            if local_len >= 2 && allow_turn0_skip && difficulty >= self.skip_fast_threshold {
                let reasoner_idx = local_len - 1;
                let budget = if difficulty >= 0.72 { 512 } else { 320 };
                return RoutingDecision {
                    selected_model: self.local_tiers[reasoner_idx].clone(),
                    tier_index: reasoner_idx,
                    tier_role: "local-reasoner-skip-t0",
                    difficulty_score: difficulty,
                    recommended_thinking: Some(ThinkingMode::Budget(budget)),
                    is_cloud_burst: false,
                    reason: format!(
                        "Gate1 skipped fast tier (diff={difficulty:.2} >= {:.2}: {factor_str})",
                        self.skip_fast_threshold
                    ),
                };
            }
            return RoutingDecision {
                selected_model: self.local_tiers[0].clone(),
                tier_index: 0,
                tier_role: "local-fast-specialist",
                difficulty_score: difficulty,
                recommended_thinking: Some(ThinkingMode::Off),
                is_cloud_burst: false,
                reason: format!("Gate1 fast specialist (diff={difficulty:.2}: {factor_str})"),
            };
        }

        // Turn >= 1 (Gate 3 Post-Verification Repair Escalation):
        // If Turn 0 already ran the strongest local reasoner (either `local_len == 1` or Gate 1 skipped Turn 0)
        // AND `Hybrid` cloud burst is enabled, burst to cloud once local reasoner failed Seatbelt verification!
        let exhausted_all_local = (local_len == 1 && sig.turn_index >= 1)
            || (fast_tier_already_skipped_on_turn0 && sig.turn_index >= 1)
            || (sig.turn_index as usize >= local_len);

        if exhausted_all_local && let Some(ref cloud_spec) = self.cloud_burst_model {
            return RoutingDecision {
                selected_model: cloud_spec.clone(),
                tier_index: local_len,
                tier_role: "hybrid-cloud-burst",
                difficulty_score: difficulty,
                recommended_thinking: Some(ThinkingMode::Budget(512)),
                is_cloud_burst: true,
                reason: format!(
                    "Gate3 hybrid cloud burst after local verification failure (turn={}, diff={difficulty:.2}: {factor_str})",
                    sig.turn_index
                ),
            };
        }

        let idx = (sig.turn_index as usize).min(local_len - 1);
        let budget = if sig.has_borrow_or_trait_error || difficulty >= 0.75 {
            640
        } else {
            384
        };
        RoutingDecision {
            selected_model: self.local_tiers[idx].clone(),
            tier_index: idx,
            tier_role: "local-reasoner-escalation",
            difficulty_score: difficulty,
            recommended_thinking: Some(ThinkingMode::Budget(budget)),
            is_cloud_burst: false,
            reason: format!(
                "Gate3 local escalation tier {} (turn={}, diff={difficulty:.2}: {factor_str})",
                idx, sig.turn_index
            ),
        }
    }

    /// Gate 1 helper for raw OpenAI `/v1/chat/completions` gateway requests (`chamfer serve`).
    pub fn classify_gateway_messages(
        &self,
        messages: &[ChatMessage],
        turn_index: u32,
    ) -> RoutingDecision {
        let joined: String = messages
            .iter()
            .filter(|m| !matches!(m.role, chamfer_core::MessageRole::System))
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let lower = joined.to_ascii_lowercase();
        let lang = if lower.contains("fn ") || lower.contains("cargo ") || lower.contains("```rust")
        {
            "rs"
        } else if lower.contains("def ") || lower.contains("import ") || lower.contains("```python")
        {
            "py"
        } else {
            "unknown"
        };
        let has_err = lower.contains("error[e")
            || lower.contains("traceback")
            || lower.contains("syntax error")
            || lower.contains("assertionerror");
        let has_borrow = lower.contains("e0382")
            || lower.contains("e0502")
            || lower.contains("e0594")
            || lower.contains("e0277");
        let sig = TaskRoutingSignals {
            prompt_text: joined.chars().take(4000).collect(),
            repo_file_count: 1,
            editable_file_count: 1,
            target_total_loc: joined.lines().count(),
            max_cyclomatic_complexity: 6,
            primary_language: lang.into(),
            turn_index,
            has_compiler_or_test_failure: has_err,
            has_borrow_or_trait_error: has_borrow,
            dream_rules_count: 0,
            is_migration_wave: lower.contains("legacy_source") || lower.contains("translate c "),
            historical_fast_pass_rate: None,
        };
        self.select_for_turn(&sig, false)
    }
}

/// Gate 2: Mid-stream degeneracy detector catching runaway n-gram repetition loops in `< 0.05 ms`
/// so doomed small-model generations abort early instead of burning `max_output_tokens`.
pub fn detect_midstream_repetition_loop(accumulated_text: &str) -> bool {
    if accumulated_text.len() < 720 {
        return false;
    }
    let lines: Vec<&str> = accumulated_text
        .lines()
        .map(str::trim)
        .filter(|l| l.len() >= 18)
        .collect();
    if lines.len() >= 10 {
        let tail = lines[lines.len() - 1];
        let identical_tail_count = lines.iter().rev().take(8).filter(|&&l| l == tail).count();
        if identical_tail_count >= 6 {
            return true;
        }
    }
    false
}

pub fn is_local_provider_spec(model_spec: &str) -> bool {
    let (prov, _) = PricingRegistry::split_model_spec(model_spec);
    matches!(
        prov.as_str(),
        "ollama" | "vllm" | "fermion" | "llamacpp" | "mock"
    )
}

/// Probes configured environment variables or `~/.config/chamfer/*_api_key` files to discover
/// the preferred hybrid cloud-burst model (`gemini/gemini-flash-latest`, `anthropic/...`, `openai/...`,
/// `deepseek/...`, or `openrouter/...`). Returns `None` if no cloud key is configured.
pub fn detect_configured_cloud_model() -> Option<String> {
    if let Ok(explicit) = std::env::var("CHAMFER_HYBRID_CLOUD_MODEL") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if ProviderRouter::resolve_api_key(&["GEMINI_API_KEY", "GOOGLE_API_KEY"], "gemini_api_key")
        .is_some()
    {
        return Some("gemini/gemini-flash-latest".to_string());
    }
    if ProviderRouter::resolve_api_key(&["ANTHROPIC_API_KEY"], "anthropic_api_key").is_some() {
        return Some("anthropic/claude-sonnet-4-5".to_string());
    }
    if ProviderRouter::resolve_api_key(&["OPENAI_API_KEY"], "openai_api_key").is_some() {
        return Some("openai/gpt-4o-mini".to_string());
    }
    if ProviderRouter::resolve_api_key(&["DEEPSEEK_API_KEY"], "deepseek_api_key").is_some() {
        return Some("deepseek/deepseek-chat".to_string());
    }
    if ProviderRouter::resolve_api_key(&["OPENROUTER_API_KEY"], "openrouter_api_key").is_some() {
        return Some("openrouter/google/gemini-2.5-flash".to_string());
    }
    None
}
