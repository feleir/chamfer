use crate::hardware::{HardwareProfile, probe_hardware};
use crate::pricing::PricingRegistry;
use crate::vllm_mlx::{
    VllmMlxManager, is_pid_alive, latest_boot_progress_line, read_log_tail,
    resolve_configured_vllm_port, send_sigkill, send_sigterm, unload_warm_ollama_models,
};
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_FERMION_PORT: u16 = 8000;
pub const DEFAULT_FERMION_MODEL: &str = "neutrino-2";
pub const FERMION_INSTALL_COMMAND: &str =
    "uv tool install --python /opt/homebrew/bin/python3 --upgrade fermion-research";

#[derive(Debug, Clone)]
pub struct FermionServeOptions {
    pub kv_mode: String,
    pub ctx: String,
    pub effort: String,
    pub no_spec: bool,
    pub spec_calibrate: bool,
    pub max_new_ceiling: u32,
}

/// Enables Fermion's startup draft-head GPU verify-cost calibrator (`FERMION_SPEC_CALIBRATE=1`)
/// by default on Apple M1–M3 chips where verify ratios (`M=2: 2.21×, M=4: 3.18×, M=8: 4.84×` on M2)
/// diverge from Fermion's M4/M5 priors (`+13.7%` decode at 1.5k ctx: `21.24 -> 24.14 tok/s`).
pub fn should_enable_fermion_spec_calibrate(hw: &HardwareProfile) -> bool {
    if let Ok(raw) = std::env::var("FERMION_SPEC_CALIBRATE") {
        let low = raw.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "0" | "false" | "no" | "off") {
            return false;
        }
        if matches!(low.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
    }
    if hw.os != "macos" || hw.arch != "aarch64" {
        return false;
    }
    let brand = hw.cpu_brand.to_ascii_lowercase();
    brand.contains("apple m1") || brand.contains("apple m2") || brand.contains("apple m3")
}

impl Default for FermionServeOptions {
    fn default() -> Self {
        let hw = probe_hardware();
        let default_kv = if hw.total_ram_gb <= 18.0 {
            "compact"
        } else {
            "balanced"
        };
        let kv_mode = std::env::var("CHAMFER_FERMION_KV")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| {
                matches!(
                    s.as_str(),
                    "auto" | "compact" | "balanced" | "fp16" | "fkv5"
                )
            })
            .unwrap_or_else(|| default_kv.to_string());
        let ctx = std::env::var("CHAMFER_FERMION_CTX")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "32k".to_string());
        let no_spec = std::env::var("CHAMFER_FERMION_NO_SPEC")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
        let spec_calibrate = !no_spec && should_enable_fermion_spec_calibrate(&hw);
        Self {
            kv_mode,
            ctx,
            effort: "none".to_string(),
            no_spec,
            spec_calibrate,
            max_new_ceiling: 12288,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FermionServerStatus {
    pub running: bool,
    pub endpoint: String,
    pub port: u16,
    pub active_models: Vec<String>,
    pub managed_pid: Option<u32>,
    pub log_path: PathBuf,
    pub binary_path: Option<PathBuf>,
    pub weights_cached: bool,
}

#[derive(Clone)]
pub struct FermionManager {
    port: u16,
    session_child_pid: Arc<Mutex<Option<u32>>>,
    boot_lock: Arc<tokio::sync::Mutex<()>>,
}

impl Default for FermionManager {
    fn default() -> Self {
        Self::new(resolve_configured_fermion_port())
    }
}

impl FermionManager {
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
        base.join(format!("chamfer-fermion-{}.pid", self.port))
    }

    pub fn log_file_path(&self) -> PathBuf {
        let base = if Path::new("/tmp").is_dir() {
            PathBuf::from("/tmp")
        } else {
            std::env::temp_dir()
        };
        base.join(format!("chamfer-fermion-{}.log", self.port))
    }

    pub async fn status(&self) -> FermionServerStatus {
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
            && let Some(arr) = val["data"].as_array()
        {
            for item in arr {
                let id = item["id"].as_str().unwrap_or("");
                let owned_by = item["owned_by"].as_str().unwrap_or("");
                let is_fermion_entry = owned_by.eq_ignore_ascii_case("fermion-research")
                    || id.to_ascii_lowercase().starts_with("neutrino");
                if is_fermion_entry && !id.is_empty() {
                    running = true;
                    active_models.push(id.to_string());
                }
            }
        }

        let managed_pid = self.read_managed_pid().filter(|&pid| is_pid_alive(pid));

        FermionServerStatus {
            running,
            endpoint,
            port: self.port,
            active_models,
            managed_pid,
            log_path: self.log_file_path(),
            binary_path: find_fermion_binary(),
            weights_cached: is_fermion_model_cached(DEFAULT_FERMION_MODEL),
        }
    }

    pub async fn ensure_serving_with_progress<F>(
        &self,
        raw_model: &str,
        detach_daemon: bool,
        pricing: &PricingRegistry,
        mut on_progress: F,
    ) -> Result<FermionServerStatus>
    where
        F: FnMut(&str),
    {
        let model_id = normalize_fermion_model_id(raw_model);
        let _boot_guard = self.boot_lock.lock().await;

        let current = self.status().await;
        if current.running
            && current
                .active_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(&model_id))
        {
            return Ok(current);
        }

        // Stop any existing Fermion server or vLLM-MLX server on this port + unload warm Ollama models
        // so 16 GB Apple Silicon Macs never hold two multi-GB engines in Unified Memory simultaneously.
        let _ = self.stop_server().await;
        let _ = VllmMlxManager::new(self.port).stop_server().await;
        unload_warm_ollama_models(pricing).await;

        let bin = find_fermion_binary().with_context(|| {
            format!("`fermion` binary not found. Install it on Apple Silicon with: `{FERMION_INSTALL_COMMAND}`")
        })?;

        let opts = FermionServeOptions::default();
        let args = build_fermion_serve_args(&model_id, "127.0.0.1", self.port, &opts);

        let log_path = self.log_file_path();
        let log_file = std::fs::File::create(&log_path)
            .with_context(|| format!("failed creating log {}", log_path.display()))?;
        let log_err = log_file.try_clone()?;

        let mut cmd = Command::new(&bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        if opts.spec_calibrate {
            cmd.env("FERMION_SPEC_CALIBRATE", "1");
        }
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
        std::thread::spawn(move || {
            let mut c = child;
            let _ = c.wait();
        });

        let started = Instant::now();
        let deadline = started + Duration::from_secs(600);
        let mut last_progress_tick = Instant::now();
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(400)).await;
            let st = self.status().await;
            if st.running
                && st
                    .active_models
                    .iter()
                    .any(|m| m.eq_ignore_ascii_case(&model_id))
            {
                return Ok(st);
            }
            if !is_pid_alive(pid) {
                let _ = std::fs::remove_file(self.pid_file_path());
                if !detach_daemon {
                    *self.session_child_pid.lock().unwrap() = None;
                }
                let tail = read_log_tail(&log_path, 20);
                bail!(
                    "`fermion serve` exited while loading '{model_id}'. Log tail ({}):\n{tail}",
                    log_path.display()
                );
            }
            if last_progress_tick.elapsed() >= Duration::from_secs(2) {
                last_progress_tick = Instant::now();
                let hint = latest_boot_progress_line(&log_path);
                let elapsed = started.elapsed().as_secs();
                let msg = if hint.is_empty() {
                    format!("Fermion loading '{model_id}' into Metal ({elapsed}s)...")
                } else {
                    format!("Fermion loading '{model_id}' ({elapsed}s): {hint}")
                };
                on_progress(&msg);
            }
        }

        bail!(
            "timed out waiting for `fermion serve` to finish loading '{model_id}' (check {})",
            log_path.display()
        )
    }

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
        for p in find_listening_fermion_pids(self.port) {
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

pub fn normalize_fermion_model_id(raw: &str) -> String {
    let stripped = raw
        .trim()
        .strip_prefix("fermion/")
        .unwrap_or(raw.trim())
        .trim();
    match stripped.to_ascii_lowercase().as_str() {
        "" | "neutrino-2" | "neutrino2" | "fermionresearch/neutrino-2" => {
            DEFAULT_FERMION_MODEL.to_string()
        }
        _ => stripped.to_string(),
    }
}

pub fn build_fermion_serve_args(
    model_id: &str,
    host: &str,
    port: u16,
    opts: &FermionServeOptions,
) -> Vec<String> {
    let clean = normalize_fermion_model_id(model_id);
    let mut args = vec![
        "serve".to_string(),
        clean,
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--kv".to_string(),
        opts.kv_mode.clone(),
        "--ctx".to_string(),
        opts.ctx.clone(),
        "--effort".to_string(),
        opts.effort.clone(),
        "--max-new-ceiling".to_string(),
        opts.max_new_ceiling.to_string(),
    ];
    if opts.no_spec {
        args.push("--no-spec".to_string());
    }
    args
}

pub fn find_fermion_binary() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("FERMION_BIN") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        PathBuf::from(&home).join(".local/bin/fermion"),
        PathBuf::from(&home).join(".local/share/uv/tools/fermion-research/bin/fermion"),
        PathBuf::from("/opt/homebrew/bin/fermion"),
        PathBuf::from("/usr/local/bin/fermion"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("fermion");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub fn is_fermion_model_cached(raw_model: &str) -> bool {
    let norm = normalize_fermion_model_id(raw_model);
    let Ok(home) = std::env::var("HOME") else {
        return false;
    };
    let models_dir = PathBuf::from(home).join(".fermion/models");
    if norm == "neutrino-2"
        && (models_dir.join("neutrino-2-mac.weights").is_file()
            || models_dir.join("neutrino-2.weights").is_file())
    {
        return true;
    }
    if let Ok(entries) = std::fs::read_dir(&models_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.starts_with(&norm.to_ascii_lowercase()) && name.ends_with(".weights") {
                return true;
            }
        }
    }
    false
}

fn resolve_configured_fermion_port() -> u16 {
    if let Ok(url) = std::env::var("FERMION_BASE_URL")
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
    resolve_configured_vllm_port()
}

fn find_listening_fermion_pids(port: u16) -> Vec<u32> {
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
            Command::new("ps")
                .args(["-p", &pid.to_string(), "-o", "command="])
                .output()
                .ok()
                .map(|o| {
                    let cmd = String::from_utf8_lossy(&o.stdout).to_ascii_lowercase();
                    cmd.contains("fermion")
                })
                .unwrap_or(false)
        })
        .collect()
}
