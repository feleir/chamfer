use chamfer_core::TokenBreakdown;
use std::sync::OnceLock;
use tiktoken_rs::{CoreBPE, cl100k_base};

static BPE_CACHE: OnceLock<Option<CoreBPE>> = OnceLock::new();

fn global_bpe() -> Option<&'static CoreBPE> {
    BPE_CACHE.get_or_init(|| cl100k_base().ok()).as_ref()
}

/// Fast (< 1ms) exact BPE pre-flight token counter (`cl100k_base` with deterministic fallback).
pub fn count_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    if let Some(bpe) = global_bpe() {
        bpe.encode_with_special_tokens(text).len() as u32
    } else {
        text.len().div_ceil(4) as u32
    }
}

pub fn meter_prompt_breakdown(
    system_contract: &str,
    dream_rules: &str,
    repomap: &str,
    dependency_sigs: &str,
    editable_slices: &str,
    spec_and_task: &str,
) -> TokenBreakdown {
    TokenBreakdown {
        system_tokens: count_tokens(system_contract),
        dream_rule_tokens: count_tokens(dream_rules),
        repomap_tokens: count_tokens(repomap),
        dependency_sig_tokens: count_tokens(dependency_sigs),
        editable_slice_tokens: count_tokens(editable_slices),
        spec_ut_tokens: count_tokens(spec_and_task),
    }
}
