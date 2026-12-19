use crate::ollama::OllamaProvider;
use crate::pricing::PricingRegistry;
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_VLLM_MLX_PORT: u16 = 8000;
pub const DEFAULT_VLLM_MLX_MODEL: &str = "mlx-community/Qwen3.5-4B-MLX-4bit";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VllmMlxCandidateModel {
    pub hf_id: String,
    pub cached_bytes: Option<u64>,
    pub recommended_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VllmMlxServerStatus {
    pub running: bool,
    pub endpoint: String,
    pub port: u16,
    pub active_models: Vec<String>,
    pub managed_pid: Option<u32>,
    pub log_path: PathBuf,
    pub binary_path: Option<PathBuf>,
}

#[derive(Clone)]
pub struct VllmMlxManager {
    port: u16,
    session_child_pid: Arc<Mutex<Option<u32>>>,
    boot_lock: Arc<tokio::sync::Mutex<()>>,
}

impl Default for VllmMlxManager {
    fn default() -> Self {
        Self::new(resolve_configured_vllm_port())
    }
}

impl VllmMlxManager {
    pub fn new(port: u16) -> Self {
        Self {
            port,
            session_child_pid: Arc::new(Mutex::new(None)),
            boot_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub fn pid_file_path(&self) -> PathBuf {
        let base = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        base.join(format!("chamfer-vllm-mlx-{}.pid", self.port))
    }

    pub fn log_file_path(&self) -> PathBuf {
        let base = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        base.join(format!("chamfer-vllm-mlx-{}.log", self.port))
    }

    pub async fn status(&self) -> VllmMlxServerStatus {
        let endpoint = self.endpoint();
        let client = Client::builder()
            .timeout(Duration::from_millis(600))
            .build()
            .unwrap_or_else(|_| Client::new());
        let url = format!("{endpoint}/models");

        let mut active_models = Vec::new();
        let mut running = false;
        if let Ok(resp) = client.get(&url).send().await
            && resp.status().is_success()
            && let Ok(val) = resp.json::<serde_json::Value>().await
        {
            running = true;
            if let Some(arr) = val["data"].as_array() {
                for item in arr {
                    if let Some(id) = item["id"].as_str()
                        && !id.is_empty()
                    {
                        active_models.push(id.to_string());
                    }
                }
            }
        }

        let managed_pid = self.read_managed_pid().filter(|&pid| is_pid_alive(pid));

        VllmMlxServerStatus {
            running,
            endpoint,
            port: self.port,
            active_models,
            managed_pid,
            log_path: self.log_file_path(),
            binary_path: find_vllm_mlx_binary(),
        }
    }

    /// Starts (or hot-switches) `vllm-mlx serve <hf_model>` on `127.0.0.1:<port>` with Apple Silicon
    /// continuous batching and prefix caching, automatically unloading warm Ollama models first to protect Unified Memory.
    pub async fn ensure_serving(
        &self,
        raw_model: &str,
        detach_daemon: bool,
        pricing: &PricingRegistry,
    ) -> Result<VllmMlxServerStatus> {
        self.ensure_serving_with_progress(raw_model, detach_daemon, pricing, |_| {})
            .await
    }

    pub async fn ensure_serving_with_progress<F>(
        &self,
        raw_model: &str,
        detach_daemon: bool,
        pricing: &PricingRegistry,
        mut on_progress: F,
    ) -> Result<VllmMlxServerStatus>
    where
        F: FnMut(&str),
    {
        let hf_model = normalize_hf_model_id(raw_model);
        if hf_model.is_empty() || hf_model == "local" {
            bail!(
                "specify a Hugging Face MLX model ID (e.g. `mlx-community/Qwen3.5-4B-MLX-4bit` or `mlx-community/Qwen3.5-9B-MLX-4bit`)"
            );
        }

        let _boot_guard = self.boot_lock.lock().await;

        // 1) If already serving this exact model on our port, reuse immediately!
        let current = self.status().await;
        if current.running && current.active_models.iter().any(|m| m == &hf_model) {
            return Ok(current);
        }

        // 2) If currently serving a DIFFERENT model on our port, stop it cleanly first!
        if current.running {
            let _ = self.stop_server().await;
        }

        // 3) Free any warm Ollama models so 16 GB Apple Silicon Macs never hold both servers in Metal RAM!
        unload_warm_ollama_models(pricing).await;

        let bin = find_vllm_mlx_binary().context(
            "`vllm-mlx` binary not found. Install it on Apple Silicon with: `uv tool install vllm-mlx`",
        )?;

        let auto_unload = if detach_daemon { Some(900) } else { Some(600) };
        let args = build_vllm_mlx_serve_args(&hf_model, "127.0.0.1", self.port, auto_unload);

        let log_path = self.log_file_path();
        let log_file = std::fs::File::create(&log_path)
            .with_context(|| format!("failed creating log {}", log_path.display()))?;
        let log_err = log_file.try_clone()?;

        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        #[cfg(unix)]
        if detach_daemon {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let child = cmd
            .spawn()
            .with_context(|| format!("failed spawning `{}`", bin.display()))?;

        let pid = child.id();
        let _ = std::fs::write(self.pid_file_path(), format!("{pid}\n"));
        if !detach_daemon {
            *self.session_child_pid.lock().unwrap() = Some(pid);
        }
        // Reap zombie asynchronously if the child terminates
        std::thread::spawn(move || {
            let mut c = child;
            let _ = c.wait();
        });

        // 4) Poll `/v1/models` until ready (up to 600s to allow first-time Hugging Face weight download + Metal load)
        let started = Instant::now();
        let deadline = started + Duration::from_secs(600);
        let mut last_progress_tick = Instant::now();
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let st = self.status().await;
            if st.running && st.active_models.iter().any(|m| m == &hf_model) {
                return Ok(st);
            }
            if !is_pid_alive(pid) {
                let _ = std::fs::remove_file(self.pid_file_path());
                if !detach_daemon {
                    *self.session_child_pid.lock().unwrap() = None;
                }
                let tail = read_log_tail(&log_path, 20);
                bail!(
                    "`vllm-mlx` exited while loading '{hf_model}'. Log tail ({}):\n{tail}",
                    log_path.display()
                );
            }
            if last_progress_tick.elapsed() >= Duration::from_secs(3) {
                last_progress_tick = Instant::now();
                let hint = latest_boot_progress_line(&log_path);
                let elapsed = started.elapsed().as_secs();
                let msg = if hint.is_empty() {
                    format!(
                        "vLLM-MLX loading '{hf_model}' into Apple Silicon Metal ({elapsed}s)..."
                    )
                } else {
                    format!("vLLM-MLX loading '{hf_model}' ({elapsed}s): {hint}")
                };
                on_progress(&msg);
            }
        }

        bail!(
            "timed out after 600s waiting for `vllm-mlx` to finish loading '{hf_model}' (check {})",
            log_path.display()
        )
    }

    /// Stops any managed or user-owned `vllm-mlx` server running on `self.port`.
    pub async fn stop_server(&self) -> Result<bool> {
        let mut target_pids = Vec::new();
        if let Some(s_pid) = *self.session_child_pid.lock().unwrap() {
            target_pids.push(s_pid);
        }
        if let Some(f_pid) = self.read_managed_pid()
            && !target_pids.contains(&f_pid)
        {
            target_pids.push(f_pid);
        }
        for p in find_listening_vllm_pids(self.port) {
            if !target_pids.contains(&p) {
                target_pids.push(p);
            }
        }

        let mut stopped_any = false;
        for pid in &target_pids {
            if is_pid_alive(*pid) {
                send_sigterm(*pid);
                stopped_any = true;
            }
        }

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if !self.status().await.running && target_pids.iter().all(|&p| !is_pid_alive(p)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        for pid in &target_pids {
            if is_pid_alive(*pid) {
                send_sigkill(*pid);
            }
        }

        *self.session_child_pid.lock().unwrap() = None;
        let _ = std::fs::remove_file(self.pid_file_path());
        Ok(stopped_any)
    }

    /// Synchronous cleanup invoked on interactive TUI / one-shot CLI exit: terminates ONLY a child
    /// `vllm-mlx` process that Chamfer itself spawned for this session, waiting until its socket closes.
    pub fn stop_session_child_on_exit(&self) {
        let pid_opt = self.session_child_pid.lock().unwrap().take();
        if let Some(pid) = pid_opt {
            if is_pid_alive(pid) {
                send_sigterm(pid);
                let deadline = Instant::now() + Duration::from_secs(4);
                while Instant::now() < deadline && is_pid_alive(pid) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                if is_pid_alive(pid) {
                    send_sigkill(pid);
                }
            }
            if self.read_managed_pid() == Some(pid) {
                let _ = std::fs::remove_file(self.pid_file_path());
            }
        }
    }

    fn read_managed_pid(&self) -> Option<u32> {
        std::fs::read_to_string(self.pid_file_path())
            .ok()?
            .trim()
            .parse::<u32>()
            .ok()
    }
}

pub fn normalize_hf_model_id(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix("vllm/")
        .or_else(|| trimmed.strip_prefix("vllm-mlx/"))
        .or_else(|| trimmed.strip_prefix("mlx/"))
        .unwrap_or(trimmed)
        .trim()
        .to_string()
}

pub fn build_vllm_mlx_serve_args(
    hf_model: &str,
    host: &str,
    port: u16,
    auto_unload_idle_secs: Option<u32>,
) -> Vec<String> {
    let clean_model = normalize_hf_model_id(hf_model);
    let mut args = vec![
        "serve".to_string(),
        clean_model.clone(),
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--continuous-batching".to_string(),
        "--enable-prefix-cache".to_string(),
    ];
    if let Some(secs) = auto_unload_idle_secs {
        args.push("--auto-unload-idle-seconds".to_string());
        args.push(secs.to_string());
    }

    let lower = clean_model.to_ascii_lowercase();
    if lower.contains("qwen3") || lower.contains("qwen4") {
        args.push("--reasoning-parser".to_string());
        args.push("qwen3".to_string());
        args.push("--default-thinking-token-budget".to_string());
        args.push("448".to_string());
        args.push("--default-chat-template-kwargs".to_string());
        args.push("{\"enable_thinking\": false}".to_string());
    } else if lower.contains("gemma4") || lower.contains("gemma-4") {
        args.push("--reasoning-parser".to_string());
        args.push("gemma4".to_string());
    } else if lower.contains("deepseek-r1") || lower.contains("deepseek_r1") {
        args.push("--reasoning-parser".to_string());
        args.push("deepseek_r1".to_string());
    }
    args
}

pub fn find_vllm_mlx_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CHAMFER_VLLM_MLX_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("vllm-mlx");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let user_local = PathBuf::from(home).join(".local/bin/vllm-mlx");
        if user_local.is_file() {
            return Some(user_local);
        }
    }
    for sys in ["/opt/homebrew/bin/vllm-mlx", "/usr/local/bin/vllm-mlx"] {
        let p = PathBuf::from(sys);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Discovers locally cached Hugging Face MLX models under `~/.cache/huggingface/hub/`
/// alongside curated 4-bit Apple Silicon MLX coding recommendations.
pub fn discover_mlx_models(custom_hf_hub_dir: Option<&Path>) -> Vec<VllmMlxCandidateModel> {
    let hub_dir = custom_hf_hub_dir.map(Path::to_path_buf).or_else(|| {
        if let Ok(hf_home) = std::env::var("HF_HOME") {
            Some(PathBuf::from(hf_home).join("hub"))
        } else {
            std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
        }
    });

    let mut models: Vec<VllmMlxCandidateModel> = Vec::new();

    if let Some(ref hub) = hub_dir
        && let Ok(entries) = std::fs::read_dir(hub)
    {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(rest) = name.strip_prefix("models--") else {
                continue;
            };
            let Some((org, repo)) = rest.split_once("--") else {
                continue;
            };
            let hf_id = format!("{org}/{repo}");
            let model_dir = entry.path();
            if !dir_contains_safetensors(&model_dir) {
                continue;
            }
            let bytes = compute_latest_snapshot_bytes(&model_dir.join("snapshots"));
            models.push(VllmMlxCandidateModel {
                hf_id,
                cached_bytes: if bytes > 0 { Some(bytes) } else { None },
                recommended_note: None,
            });
        }
    }

    models.sort_by_key(|m| m.cached_bytes.unwrap_or(u64::MAX));

    for (rec_id, note) in [
        (
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            "~2.85 GB · recommended 16GB M-series fast Qwen 3.5 4-bit (default)",
        ),
        (
            "mlx-community/Qwen3.5-9B-MLX-4bit",
            "~5.57 GB · recommended 16GB M-series strong Qwen 3.5 9B 4-bit",
        ),
        (
            "mlx-community/Qwen3.5-9B-OptiQ-4bit",
            "~7.65 GB · calibrated OptiQ 4-bit Qwen 3.5 9B (fits 16GB M-series)",
        ),
        (
            "mlx-community/Qwen4-35B-A3B-4bit-text",
            "~29.1 GB · Qwen 4 MoE (35B/3B active — requires 32GB+ Mac)",
        ),
    ] {
        if let Some(existing) = models.iter_mut().find(|m| m.hf_id == rec_id) {
            existing.recommended_note = Some(note.to_string());
        } else {
            models.push(VllmMlxCandidateModel {
                hf_id: rec_id.to_string(),
                cached_bytes: None,
                recommended_note: Some(note.to_string()),
            });
        }
    }

    models
}

fn dir_contains_safetensors(model_dir: &Path) -> bool {
    let snaps = model_dir.join("snapshots");
    let Ok(revs) = std::fs::read_dir(snaps) else {
        return false;
    };
    for rev in revs.flatten() {
        if let Ok(files) = std::fs::read_dir(rev.path()) {
            for f in files.flatten() {
                if f.file_name().to_string_lossy().ends_with(".safetensors") {
                    return true;
                }
            }
        }
    }
    false
}

fn compute_latest_snapshot_bytes(snapshots_dir: &Path) -> u64 {
    let Ok(revs) = std::fs::read_dir(snapshots_dir) else {
        return 0;
    };
    let mut best = 0u64;
    for rev in revs.flatten() {
        let sum = compute_resolved_dir_bytes(&rev.path());
        if sum > best {
            best = sum;
        }
    }
    best
}

fn compute_resolved_dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut sum = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        // Follow Hugging Face Hub / Xet snapshot symlinks (`std::fs::metadata`) to get real weight sizes!
        if let Ok(meta) = std::fs::metadata(&p) {
            if meta.is_file() {
                sum = sum.saturating_add(meta.len());
            } else if meta.is_dir()
                && std::fs::symlink_metadata(&p).is_ok_and(|sm| !sm.file_type().is_symlink())
            {
                sum = sum.saturating_add(compute_resolved_dir_bytes(&p));
            }
        }
    }
    sum
}

async fn unload_warm_ollama_models(pricing: &PricingRegistry) {
    let ollama = OllamaProvider::new(None, pricing.clone());
    if let Ok(running) = ollama.running_models().await {
        for m in running {
            let _ = Command::new("ollama")
                .args(["stop", &m.name])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

fn resolve_configured_vllm_port() -> u16 {
    if let Ok(url) = std::env::var("LOCAL_OPENAI_URL")
        && let Some(after_colon) = url.rsplit(':').next()
    {
        let port_digits: String = after_colon
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(p) = port_digits.parse::<u16>() {
            return p;
        }
    }
    DEFAULT_VLLM_MLX_PORT
}

fn latest_boot_progress_line(path: &Path) -> String {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return String::new();
    };
    raw.split(['\n', '\r'])
        .map(str::trim)
        .rfind(|s| {
            !s.is_empty()
                && !s.starts_with("====")
                && !s.contains("HTTP Request:")
                && !s.starts_with("SECURITY CONFIGURATION")
        })
        .map(|s| {
            let clean: String = s.chars().take(90).collect();
            clean
        })
        .unwrap_or_default()
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return "(no log output captured)".into();
    };
    let lines: Vec<&str> = raw.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

fn is_pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn send_sigterm(pid: u32) {
    let _ = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn send_sigkill(pid: u32) {
    let _ = Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn find_listening_vllm_pids(port: u16) -> Vec<u32> {
    let Ok(out) = Command::new("lsof")
        .args(["-ti", &format!("tcp:{port}"), "-sTCP:LISTEN"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().parse::<u32>().ok())
        .filter(|&pid| {
            // Only signal processes whose command line clearly belongs to `vllm-mlx` or `mlx_lm`!
            Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "command="])
                .output()
                .ok()
                .map(|o| {
                    let cmd = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
                    cmd.contains("vllm-mlx") || cmd.contains("vllm_mlx") || cmd.contains("mlx_lm")
                })
                .unwrap_or(false)
        })
        .collect()
}
