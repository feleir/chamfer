use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    Compact8Gb,
    Balanced16Gb,
    Performance24To36Gb,
    Workstation64GbPlus,
    CpuOnly,
}

impl HardwareTier {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact8Gb => "8 GB Compact Local Tier",
            Self::Balanced16Gb => "16 GB Balanced Local Tier",
            Self::Performance24To36Gb => "24-36 GB Performance Tier",
            Self::Workstation64GbPlus => "64 GB+ Workstation Tier",
            Self::CpuOnly => "CPU-Only Tier",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub total_ram_gb: f64,
    pub gpu_backend: String,
    pub vram_or_metal_budget_gb: f64,
    pub tier: HardwareTier,
    pub has_vllm_mlx: bool,
    pub has_ollama: bool,
    pub has_llama_server: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedLocalConfig {
    pub engine: String,
    pub primary_model: String,
    pub cascade: Option<Vec<String>>,
    pub default_num_ctx: u32,
    pub kv_cache_bits: u8,
    pub cache_memory_mb: u32,
    pub max_num_seqs: u32,
    pub enable_vllm_embedding: bool,
    pub speculative_gemm: bool,
}

/// User-level persistent configuration stored at `~/.config/chamfer/config.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UserChamferConfig {
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub cascade: Option<Vec<String>>,
    #[serde(default)]
    pub default_num_ctx: Option<u32>,
    /// Enable lossless 2x `GEMV -> GEMM` speculative decoding automatically on compatible MLX models (`None` = auto `true`).
    #[serde(default)]
    pub speculative: Option<bool>,
    /// Co-serve `mlx-community/bge-small-en-v1.5-4bit` (~95 MB) on `vllm-mlx` (`None` = auto: enabled on >=16GB Macs).
    #[serde(default)]
    pub enable_vllm_embedding: Option<bool>,
    #[serde(default)]
    pub vllm_embedding_model: Option<String>,
    /// Air-gapped loopback-only enforcement.
    #[serde(default)]
    pub offline: bool,
}

impl UserChamferConfig {
    pub fn config_path() -> Option<PathBuf> {
        if let Ok(custom) = std::env::var("CHAMFER_CONFIG_PATH") {
            return Some(PathBuf::from(custom));
        }
        let home = std::env::var("HOME").ok()?;
        Some(PathBuf::from(home).join(".config/chamfer/config.toml"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        std::fs::read_to_string(path)
            .ok()
            .and_then(|raw| toml::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::config_path().context("HOME directory not set for config.toml")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let header = "# Chamfer Local AI & Model Configuration (`chamfer setup` or `/model` in TUI)\n\
# Built-in Chamfer Apple Silicon MLX Specialists (auto-downloaded from `Feleir/*` on Hugging Face):\n\
#   • \"vllm/chamfer-qwen3-coder-30b-k64-v1\"   — ★ 16 GB+ Mac Default (7.46 GiB pruned+healed 30.5B MoE, 32–51 tok/s Suffix GEMM, 0 PLE)\n\
#   • \"vllm/chamfer-qwen2.5-coder-14b-v2\"     — ⚡ 14.7B mixed_3_4 Coder v2 (6.41 GiB, 20.3 tok/s w/ 2x Speculative GEMM, 7.24 GB Metal RAM)\n\
#   • \"vllm/chamfer-qwen2.5-coder-7b-v1\"      — ⚡ Fast 7.6B Self-Architect (3.99 GiB, 35.3–40.6 tok/s w/ 2x Speculative GEMM, 4.72 GB Metal RAM)\n\
#   • \"vllm/chamfer-qwen3.5-4b-reasoner-v1\"   — 🪶 8 GB–16 GB Ultra-Light <think> Reasoner (2.21 GB vision-stripped, ideal Hybrid Tier-0)\n\
#   • \"vllm/chamfer-qwen3.5-4b-patch-v1\"      — ⚡ Zero-Think Fast Turn-0 Surgical Patcher (2.21 GB)\n\n";
        let raw = format!("{header}{}", toml::to_string_pretty(self)?);
        std::fs::write(&path, raw)?;
        Ok(path)
    }
}

pub fn probe_hardware() -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let physical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let total_ram_bytes = probe_total_ram_bytes();
    let total_ram_gb = (total_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let cpu_brand = probe_cpu_brand();

    let is_apple_silicon = os == "macos" && arch == "aarch64";
    let (gpu_backend, vram_or_metal_budget_gb) = if is_apple_silicon {
        (
            "apple-metal-mlx".to_string(),
            (total_ram_gb * 0.70).max(3.5),
        )
    } else if let Some(cuda_gb) = probe_nvidia_vram_gb() {
        ("nvidia-cuda".to_string(), cuda_gb)
    } else if let Some(rocm_gb) = probe_amd_rocm_vram_gb() {
        ("amd-rocm".to_string(), rocm_gb)
    } else {
        ("cpu".to_string(), 0.0)
    };

    let effective_accel_gb = if is_apple_silicon {
        total_ram_gb
    } else {
        vram_or_metal_budget_gb
    };

    let tier = if gpu_backend == "cpu" || effective_accel_gb < 5.5 {
        HardwareTier::CpuOnly
    } else if effective_accel_gb < 13.5 {
        HardwareTier::Compact8Gb
    } else if effective_accel_gb < 22.0 {
        HardwareTier::Balanced16Gb
    } else if effective_accel_gb < 48.0 {
        HardwareTier::Performance24To36Gb
    } else {
        HardwareTier::Workstation64GbPlus
    };

    let has_vllm_mlx = crate::vllm_mlx::find_vllm_mlx_binary().is_some();
    let has_ollama = binary_in_path("ollama");
    let has_llama_server = binary_in_path("llama-server");

    HardwareProfile {
        os,
        arch,
        cpu_brand,
        physical_cores,
        total_ram_gb,
        gpu_backend,
        vram_or_metal_budget_gb,
        tier,
        has_vllm_mlx,
        has_ollama,
        has_llama_server,
    }
}

pub fn recommend_local_config(hw: &HardwareProfile) -> RecommendedLocalConfig {
    let is_apple_mlx = hw.gpu_backend == "apple-metal-mlx" && hw.has_vllm_mlx;
    match hw.tier {
        HardwareTier::Compact8Gb => RecommendedLocalConfig {
            engine: if is_apple_mlx { "vllm-mlx" } else { "ollama" }.into(),
            primary_model: if is_apple_mlx {
                "vllm/chamfer-qwen3.5-4b-reasoner-v1".into()
            } else {
                "ollama/qwen3.5:4b".into()
            },
            cascade: None,
            default_num_ctx: 8192,
            kv_cache_bits: 8,
            cache_memory_mb: 384,
            max_num_seqs: 1,
            enable_vllm_embedding: false,
            speculative_gemm: false,
        },
        HardwareTier::Balanced16Gb => RecommendedLocalConfig {
            engine: if is_apple_mlx { "vllm-mlx" } else { "ollama" }.into(),
            primary_model: if is_apple_mlx {
                "vllm/chamfer-qwen3-coder-30b-k64-v1".into()
            } else {
                "ollama/qwen2.5-coder:7b".into()
            },
            cascade: Some(if is_apple_mlx {
                vec![
                    "vllm/chamfer-qwen3-coder-30b-k64-v1".into(),
                    "vllm/chamfer-qwen2.5-coder-14b-v2".into(),
                ]
            } else {
                vec!["ollama/qwen3.5:4b".into(), "ollama/qwen2.5-coder:7b".into()]
            }),
            default_num_ctx: 16384,
            kv_cache_bits: 8,
            cache_memory_mb: 1024,
            max_num_seqs: 3,
            enable_vllm_embedding: is_apple_mlx,
            speculative_gemm: is_apple_mlx,
        },
        HardwareTier::Performance24To36Gb => RecommendedLocalConfig {
            engine: if is_apple_mlx { "vllm-mlx" } else { "ollama" }.into(),
            primary_model: if is_apple_mlx {
                "vllm/chamfer-qwen3-coder-30b-k64-v1".into()
            } else {
                "ollama/qwen2.5-coder:14b".into()
            },
            cascade: Some(if is_apple_mlx {
                vec![
                    "vllm/chamfer-qwen3-coder-30b-k64-v1".into(),
                    "vllm/chamfer-qwen2.5-coder-14b-v2".into(),
                ]
            } else {
                vec![
                    "ollama/qwen2.5-coder:7b".into(),
                    "ollama/qwen2.5-coder:14b".into(),
                ]
            }),
            default_num_ctx: 32768,
            kv_cache_bits: 8,
            cache_memory_mb: 2048,
            max_num_seqs: 4,
            enable_vllm_embedding: is_apple_mlx,
            speculative_gemm: is_apple_mlx,
        },
        HardwareTier::Workstation64GbPlus => RecommendedLocalConfig {
            engine: if is_apple_mlx { "vllm-mlx" } else { "ollama" }.into(),
            primary_model: if is_apple_mlx {
                "vllm/mlx-community/Qwen4-35B-A3B-4bit-text".into()
            } else {
                "ollama/qwen4:35b-a3b".into()
            },
            cascade: Some(if is_apple_mlx {
                vec![
                    "vllm/chamfer-qwen2.5-coder-14b-mixed34".into(),
                    "vllm/mlx-community/Qwen4-35B-A3B-4bit-text".into(),
                ]
            } else {
                vec![
                    "ollama/qwen2.5-coder:7b".into(),
                    "ollama/qwen4:35b-a3b".into(),
                ]
            }),
            default_num_ctx: 32768,
            kv_cache_bits: 8,
            cache_memory_mb: 4096,
            max_num_seqs: 4,
            enable_vllm_embedding: is_apple_mlx,
            speculative_gemm: false,
        },
        HardwareTier::CpuOnly => RecommendedLocalConfig {
            engine: if hw.has_llama_server {
                "llamacpp".into()
            } else {
                "ollama".into()
            },
            primary_model: "ollama/qwen3.5:4b".into(),
            cascade: None,
            default_num_ctx: 4096,
            kv_cache_bits: 4,
            cache_memory_mb: 256,
            max_num_seqs: 1,
            enable_vllm_embedding: false,
            speculative_gemm: false,
        },
    }
}

pub fn should_enable_vllm_embedding(cli_override: Option<bool>, hw: &HardwareProfile) -> bool {
    if let Some(explicit) = cli_override {
        return explicit;
    }
    if let Ok(env_val) = std::env::var("CHAMFER_VLLM_EMBEDDING") {
        let low = env_val.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "0" | "false" | "off" | "no" | "disable") {
            return false;
        }
        if matches!(low.as_str(), "1" | "true" | "on" | "yes" | "enable") {
            return true;
        }
    }
    let cfg = UserChamferConfig::load();
    if let Some(cfg_val) = cfg.enable_vllm_embedding {
        return cfg_val;
    }
    // Enabled by default on >= 16 GB Apple Silicon hosts (where ~95 MB bge-small-4bit uses <0.6% RAM).
    hw.os == "macos" && hw.arch == "aarch64" && hw.total_ram_gb >= 15.0
}

pub fn is_offline_mode_configured(cli_offline: bool) -> bool {
    if cli_offline {
        return true;
    }
    if let Ok(v) = std::env::var("CHAMFER_OFFLINE") {
        let low = v.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
    }
    UserChamferConfig::load().offline
}

fn binary_in_path(name: &str) -> bool {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.join(name).is_file() {
                return true;
            }
        }
    }
    for sys in ["/opt/homebrew/bin", "/usr/local/bin"] {
        if Path::new(sys).join(name).is_file() {
            return true;
        }
    }
    false
}

fn probe_total_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output()
            && out.status.success()
            && let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
        {
            return bytes;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb_str = rest.trim().trim_end_matches("kB").trim();
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return kb * 1024;
                    }
                }
            }
        }
    }
    16 * 1024 * 1024 * 1024
}

fn probe_cpu_brand() -> String {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            && out.status.success()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some((_, val)) = line.split_once(':')
                    && line.starts_with("model name")
                {
                    return val.trim().to_string();
                }
            }
        }
    }
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

fn probe_nvidia_vram_gb() -> Option<f64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sum_mb: f64 = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .sum();
    if sum_mb > 0.0 {
        Some(sum_mb / 1024.0)
    } else {
        None
    }
}

fn probe_amd_rocm_vram_gb() -> Option<f64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut max_bytes = 0u64;
    for entry in entries.flatten() {
        let p = entry.path().join("device/mem_info_vram_total");
        if let Ok(raw) = std::fs::read_to_string(p)
            && let Ok(b) = raw.trim().parse::<u64>()
        {
            max_bytes = max_bytes.max(b);
        }
    }
    if max_bytes > 0 {
        Some((max_bytes as f64) / (1024.0 * 1024.0 * 1024.0))
    } else {
        None
    }
}
