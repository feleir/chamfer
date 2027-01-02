use crate::hardware::{
    HardwareProfile, UserChamferConfig, is_offline_mode_configured, probe_hardware,
    recommend_local_config, should_enable_vllm_embedding,
};
use crate::ollama::OllamaProvider;
use crate::pricing::PricingRegistry;
use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const EMBEDDED_SPECULATIVE_SERVER_PY: &str =
    include_str!("../../../presets/chamfer_mlx_speculative.py");
const EMBEDDED_EAGLE3_ENGINE_PY: &str = include_str!("../../../presets/chamfer_mlx_eagle3.py");

pub const DEFAULT_VLLM_MLX_PORT: u16 = 8000;
pub const DEFAULT_VLLM_MLX_MODEL: &str = "chamfer-qwen3-coder-30b-k64-v1";
pub const DEFAULT_VLLM_EMBEDDING_MODEL: &str = "mlx-community/bge-small-en-v1.5-4bit";
pub const DEFAULT_QWEN25_CODER_DRAFT_MODEL: &str = "mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit";
pub const DEFAULT_ASSISTANT_4B_TURBO_EAGLE3_HEAD: &str = "Feleir/chamfer-assistant-4b-turbo-eagle3";

#[derive(Debug, Clone)]
pub struct VllmServeOptions {
    pub auto_unload_idle_secs: Option<u32>,
    pub enable_embedding: bool,
    pub embedding_model: String,
    pub served_model_alias: Option<String>,
    pub cache_memory_mb: u32,
    pub max_num_seqs: u32,
    pub enable_mtp: bool,
    pub ssd_cache_dir: Option<PathBuf>,
    pub offline: bool,
}

impl Default for VllmServeOptions {
    fn default() -> Self {
        let hw = probe_hardware();
        let rec = recommend_local_config(&hw);
        let user_cfg = UserChamferConfig::load();
        Self {
            auto_unload_idle_secs: Some(600),
            enable_embedding: should_enable_vllm_embedding(None, &hw),
            embedding_model: user_cfg
                .vllm_embedding_model
                .unwrap_or_else(|| DEFAULT_VLLM_EMBEDDING_MODEL.to_string()),
            served_model_alias: None,
            cache_memory_mb: rec.cache_memory_mb,
            max_num_seqs: rec.max_num_seqs,
            enable_mtp: false,
            ssd_cache_dir: default_vllm_ssd_cache_dir(),
            offline: is_offline_mode_configured(false),
        }
    }
}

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
    embedding_override: Option<bool>,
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
            embedding_override: None,
            session_child_pid: Arc::new(Mutex::new(None)),
            boot_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub fn with_embedding_override(mut self, enable_embedding: Option<bool>) -> Self {
        self.embedding_override = enable_embedding;
        self
    }

    pub fn is_embedding_enabled(&self) -> bool {
        let hw = probe_hardware();
        should_enable_vllm_embedding(self.embedding_override, &hw)
    }

    pub fn embedding_model_id(&self) -> String {
        UserChamferConfig::load()
            .vllm_embedding_model
            .unwrap_or_else(|| DEFAULT_VLLM_EMBEDDING_MODEL.to_string())
    }

    /// Computes dense L2-normalized semantic vectors via the co-served `/v1/embeddings` MLX endpoint.
    /// Returns `None` gracefully in `<1.5s` if embeddings are disabled or `vllm-mlx` is not running.
    pub async fn embed_texts(&self, texts: &[String]) -> Option<Vec<Vec<f32>>> {
        if texts.is_empty() || !self.is_embedding_enabled() {
            return None;
        }
        let client = Client::builder()
            .timeout(Duration::from_millis(1800))
            .build()
            .ok()?;
        let url = format!("{}/embeddings", self.endpoint());
        let payload = serde_json::json!({
            "model": self.embedding_model_id(),
            "input": texts,
        });
        let resp = client.post(&url).json(&payload).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: serde_json::Value = resp.json().await.ok()?;
        let arr = val.get("data")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let emb = item.get("embedding")?.as_array()?;
            let mut vec = Vec::with_capacity(emb.len());
            let mut norm_sq = 0.0f32;
            for v in emb {
                let f = v.as_f64()? as f32;
                norm_sq += f * f;
                vec.push(f);
            }
            let norm = norm_sq.sqrt().max(1e-8);
            for f in &mut vec {
                *f /= norm;
            }
            out.push(vec);
        }
        if out.len() == texts.len() {
            Some(out)
        } else {
            None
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

        // 2) If currently serving a DIFFERENT model on our port (or Fermion is occupying it), stop cleanly first!
        if current.running {
            let _ = self.stop_server().await;
        }
        let _ = crate::fermion::FermionManager::new(self.port)
            .stop_server()
            .await;

        // 3) Free any warm Ollama models so 16 GB Apple Silicon Macs never hold both servers in Metal RAM!
        unload_warm_ollama_models(pricing).await;

        let bin = find_vllm_mlx_binary().context(
            "`vllm-mlx` binary not found. Install it on Apple Silicon with: `uv tool install vllm-mlx`",
        )?;

        let auto_unload = if detach_daemon { Some(900) } else { Some(600) };
        let hw = probe_hardware();
        let mut opts =
            build_tuned_serve_options(&hf_model, auto_unload, self.embedding_override, &hw);
        let serve_target = if let Some(opt_dir) = resolve_local_fused_or_textonly_dir(&hf_model) {
            on_progress(&format!(
                "Using local 4-bit text-only MLX checkpoint ({})",
                opt_dir.display()
            ));
            opts.served_model_alias = Some(hf_model.clone());
            opt_dir.to_string_lossy().into_owned()
        } else if let Some(remote_repo) = resolve_remote_hf_alias(&hf_model) {
            if remote_repo != hf_model {
                on_progress(&format!(
                    "Resolving '{hf_model}' to published Hugging Face checkpoint '{remote_repo}'"
                ));
                opts.served_model_alias = Some(hf_model.clone());
            }
            remote_repo.to_string()
        } else {
            hf_model.clone()
        };
        let args =
            build_vllm_mlx_serve_args_with_options(&serve_target, "127.0.0.1", self.port, &opts);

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

    /// Starts a unified `--models-config` multi-model `vllm-mlx` registry server so `--cascade 4B,9B`
    /// switches models in `<1.8s` (or `0ms` dual-resident) without killing the Python process or SSD cache.
    pub async fn ensure_cascade_serving_with_progress<F>(
        &self,
        raw_models: &[String],
        detach_daemon: bool,
        pricing: &PricingRegistry,
        mut on_progress: F,
    ) -> Result<VllmMlxServerStatus>
    where
        F: FnMut(&str),
    {
        let hf_models: Vec<String> = raw_models
            .iter()
            .map(|m| normalize_hf_model_id(m))
            .filter(|m| !m.is_empty() && m != "local")
            .collect();
        if hf_models.len() <= 1 {
            let single = hf_models
                .first()
                .map(String::as_str)
                .unwrap_or(DEFAULT_VLLM_MLX_MODEL);
            return self
                .ensure_serving_with_progress(single, detach_daemon, pricing, on_progress)
                .await;
        }

        let _boot_guard = self.boot_lock.lock().await;
        let current = self.status().await;
        if current.running
            && hf_models
                .iter()
                .all(|m| current.active_models.iter().any(|a| a == m))
        {
            return Ok(current);
        }
        if current.running {
            let _ = self.stop_server().await;
        }
        let _ = crate::fermion::FermionManager::new(self.port)
            .stop_server()
            .await;
        unload_warm_ollama_models(pricing).await;

        let bin = find_vllm_mlx_binary().context(
            "`vllm-mlx` binary not found. Install it on Apple Silicon with: `uv tool install vllm-mlx`",
        )?;

        let hw = probe_hardware();
        let auto_unload = if detach_daemon { Some(900) } else { Some(600) };
        let yaml_path = write_models_config_yaml(self.port, &hf_models, auto_unload, &hw)?;
        let opts =
            build_tuned_serve_options(&hf_models[0], auto_unload, self.embedding_override, &hw);
        let cascade_cache_mb = if hw.total_ram_gb >= 24.0 { 1536 } else { 512 };

        // CRITICAL APPLE SILICON MULTI-MODEL INVARIANT:
        // Running two `BatchedEngine` background threads simultaneously inside one `vllm-mlx` process
        // causes Metal `BatchGenerator` GPU stream collisions (`RuntimeError: There is no Stream(gpu, 10)`)
        // and `SSDCacheTier` lock contention when alternating between `4B` and `9B`.
        // Using `SimpleEngine` (`continuous_batching: false`) + `--prefix-trie-cache` gives fast
        // prefix-cached sequential execution across co-resident `4B + 9B` models with zero background thread spin.
        let mut args = vec![
            "serve".to_string(),
            "--models-config".to_string(),
            yaml_path.to_string_lossy().into_owned(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            self.port.to_string(),
            "--prefix-trie-cache".to_string(),
            "--prefix-trie-cache-memory-mb".to_string(),
            cascade_cache_mb.to_string(),
            "--stream-interval".to_string(),
            "4".to_string(),
        ];
        if let Some(secs) = auto_unload {
            args.push("--auto-unload-idle-seconds".to_string());
            args.push(secs.to_string());
        }
        let any_qwen = hf_models.iter().any(|m| {
            let l = m.to_ascii_lowercase();
            !l.contains("turbo")
                && (l.contains("qwen3")
                    || l.contains("qwen4")
                    || l.contains("chamfer-assistant-4b")
                    || l.contains("chamfer-assistant-9b"))
        });
        if any_qwen {
            args.push("--reasoning-parser".to_string());
            args.push("qwen3".to_string());
            args.push("--default-chat-template-kwargs".to_string());
            args.push("{\"enable_thinking\": false}".to_string());
        }
        if opts.enable_embedding && !opts.embedding_model.is_empty() {
            args.push("--embedding-model".to_string());
            args.push(opts.embedding_model.clone());
        }
        if opts.offline {
            args.push("--offline".to_string());
        }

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
        std::thread::spawn(move || {
            let mut c = child;
            let _ = c.wait();
        });

        let started = Instant::now();
        let deadline = started + Duration::from_secs(600);
        let mut last_progress_tick = Instant::now();
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let st = self.status().await;
            if st.running && !st.active_models.is_empty() {
                return Ok(st);
            }
            if !is_pid_alive(pid) {
                let _ = std::fs::remove_file(self.pid_file_path());
                let tail = read_log_tail(&log_path, 20);
                bail!(
                    "`vllm-mlx --models-config` exited early. Log tail ({}):\n{tail}",
                    log_path.display()
                );
            }
            if last_progress_tick.elapsed() >= Duration::from_secs(3) {
                last_progress_tick = Instant::now();
                let hint = latest_boot_progress_line(&log_path);
                on_progress(&format!(
                    "vLLM-MLX warming multi-model cascade ({}s): {hint}",
                    started.elapsed().as_secs()
                ));
            }
        }
        bail!("timed out waiting for `vllm-mlx --models-config` startup")
    }

    /// Serves a local fused Dream LoRA checkpoint directory while advertising `served_hf_alias` on `/v1/models`.
    pub async fn ensure_serving_fused_dir(
        &self,
        fused_dir: &Path,
        served_hf_alias: &str,
        detach_daemon: bool,
        pricing: &PricingRegistry,
    ) -> Result<VllmMlxServerStatus> {
        let alias = normalize_hf_model_id(served_hf_alias);
        let fused_str = fused_dir.to_string_lossy().into_owned();
        let _boot_guard = self.boot_lock.lock().await;
        let current = self.status().await;
        if current.running {
            let _ = self.stop_server().await;
        }
        let _ = crate::fermion::FermionManager::new(self.port)
            .stop_server()
            .await;
        unload_warm_ollama_models(pricing).await;

        let bin = find_vllm_mlx_binary()
            .context("`vllm-mlx` binary not found (`uv tool install vllm-mlx`)")?;
        let hw = probe_hardware();
        let auto_unload = if detach_daemon { Some(900) } else { Some(600) };
        let mut opts = build_tuned_serve_options(&alias, auto_unload, self.embedding_override, &hw);
        opts.served_model_alias = Some(alias.clone());
        let args =
            build_vllm_mlx_serve_args_with_options(&fused_str, "127.0.0.1", self.port, &opts);

        let log_path = self.log_file_path();
        let log_file = std::fs::File::create(&log_path)?;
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
        let child = cmd.spawn()?;
        let pid = child.id();
        let _ = std::fs::write(self.pid_file_path(), format!("{pid}\n"));
        if !detach_daemon {
            *self.session_child_pid.lock().unwrap() = Some(pid);
        }
        std::thread::spawn(move || {
            let mut c = child;
            let _ = c.wait();
        });

        let deadline = Instant::now() + Duration::from_secs(240);
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(400)).await;
            let st = self.status().await;
            if st.running
                && st
                    .active_models
                    .iter()
                    .any(|m| m == &alias || m == &fused_str)
            {
                return Ok(st);
            }
            if !is_pid_alive(pid) {
                let tail = read_log_tail(&log_path, 20);
                bail!(
                    "`vllm-mlx` exited loading fused model '{}':\n{tail}",
                    fused_dir.display()
                );
            }
        }
        bail!(
            "timed out loading fused MLX model '{}'",
            fused_dir.display()
        )
    }

    /// Launches Chamfer's lossless Apple Silicon `GEMV -> GEMM` Hybrid Suffix + Neural Draft Speculative Server
    /// (`presets/chamfer_mlx_speculative.py serve`) on `127.0.0.1:<port>/v1`.
    pub async fn ensure_speculative_serving_with_progress<F>(
        &self,
        raw_model: &str,
        explicit_draft_model: Option<&str>,
        detach_daemon: bool,
        pricing: &PricingRegistry,
        mut on_progress: F,
    ) -> Result<VllmMlxServerStatus>
    where
        F: FnMut(&str),
    {
        let hf_model = normalize_hf_model_id(raw_model);
        let _boot_guard = self.boot_lock.lock().await;
        let current = self.status().await;
        if current.running
            && explicit_draft_model.is_none()
            && current.active_models.iter().any(|m| m == &hf_model)
        {
            return Ok(current);
        }
        if current.running {
            let _ = self.stop_server().await;
        }
        let _ = crate::fermion::FermionManager::new(self.port)
            .stop_server()
            .await;
        unload_warm_ollama_models(pricing).await;

        let py_bin = find_mlx_python_for_speculative().context(
            "MLX Python interpreter not found (`~/.local/share/uv/tools/vllm-mlx/bin/python`). Install with: `uv tool install vllm-mlx`",
        )?;
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        let cache_dir = PathBuf::from(home).join(".cache/chamfer");
        std::fs::create_dir_all(&cache_dir)?;
        let script_path = cache_dir.join("chamfer_mlx_speculative.py");
        std::fs::write(&script_path, EMBEDDED_SPECULATIVE_SERVER_PY)?;
        let eagle3_script_path = cache_dir.join("chamfer_mlx_eagle3.py");
        std::fs::write(&eagle3_script_path, EMBEDDED_EAGLE3_ENGINE_PY)?;

        let serve_target = if let Some(local_dir) = resolve_local_fused_or_textonly_dir(&hf_model) {
            local_dir.to_string_lossy().into_owned()
        } else if let Some(remote) = resolve_remote_hf_alias(&hf_model) {
            remote.to_string()
        } else {
            hf_model.clone()
        };

        let inferred_eagle3 = if explicit_draft_model.is_none() {
            infer_default_eagle3_head(&hf_model)
        } else {
            None
        };
        let inferred_draft = if inferred_eagle3.is_some() {
            None
        } else {
            match explicit_draft_model.map(str::trim) {
                Some("none") | Some("off") | Some("") => None,
                Some(explicit) => Some(explicit.to_string()),
                None => infer_default_speculative_drafter(&hf_model),
            }
        };

        let mut args = vec![
            script_path.to_string_lossy().into_owned(),
            "serve".to_string(),
            "--model".to_string(),
            serve_target,
            "--served-model-name".to_string(),
            hf_model.clone(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            self.port.to_string(),
        ];
        if let Some(ref eh) = inferred_eagle3 {
            args.push("--eagle3-head".to_string());
            args.push(eh.clone());
            args.push("--eagle3-bits".to_string());
            args.push("4".to_string());
            args.push("--k-draft".to_string());
            args.push("6".to_string());
        } else if let Some(ref dm) = inferred_draft {
            args.push("--draft-model".to_string());
            args.push(dm.clone());
        }
        // Empirical M2 16 GB A/B: top_k=6 on chamfer-assistant-30b-k64-v1 yields +16.5%..+44.6%
        // faster decode (38.0 tok/s @ 256, 32.2 @ 1.5k, 18.0 @ 4k) and 1.86x faster 4k prefill
        // while preserving 91.7% Gmail+Slack workflow pass and 100.0% prompt-injection defense.
        let top_k_override = std::env::var("CHAMFER_MOE_TOP_K")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .or_else(|| {
                if hf_model
                    .to_ascii_lowercase()
                    .contains("chamfer-assistant-30b")
                {
                    Some(6)
                } else {
                    None
                }
            });
        if let Some(tk) = top_k_override {
            args.push("--top-k".to_string());
            args.push(tk.to_string());
        }
        if let Ok(adapter_dir) = std::env::var("CHAMFER_MLX_ADAPTER_PATH") {
            let trimmed = adapter_dir.trim();
            if !trimmed.is_empty() {
                args.push("--adapter-path".to_string());
                args.push(trimmed.to_string());
            }
        }

        let log_path = self.log_file_path();
        let log_file = std::fs::File::create(&log_path)?;
        let log_err = log_file.try_clone()?;
        let mut cmd = Command::new(&py_bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        #[cfg(unix)]
        if detach_daemon {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let child = cmd.spawn()?;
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
        let deadline = started + Duration::from_secs(300);
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let st = self.status().await;
            if st.running && st.active_models.iter().any(|m| m == &hf_model) {
                return Ok(st);
            }
            if !is_pid_alive(pid) {
                let tail = read_log_tail(&log_path, 20);
                bail!("speculative MLX server exited while loading '{hf_model}':\n{tail}");
            }
            let label = if inferred_eagle3.is_some() {
                "4-bit MLX EAGLE-3 server"
            } else {
                "speculative GEMM server"
            };
            on_progress(&format!(
                "Loading {label} for '{hf_model}' ({}s)...",
                started.elapsed().as_secs()
            ));
        }
        bail!(
            "timed out waiting for speculative MLX server on :{}",
            self.port
        )
    }

    /// Runs Chamfer's `GEMV -> GEMM` Speculative Decoding benchmark (`gemv_baseline`, `suffix_gemm`,
    /// `draft_gemm`, `hybrid_gemm`) across any target MLX model and optional neural draft model.
    pub async fn run_speculative_benchmark(
        &self,
        raw_model: &str,
        explicit_draft_model: Option<&str>,
        out_json: Option<&Path>,
    ) -> Result<serde_json::Value> {
        let _ = self.stop_server().await;
        let hf_model = normalize_hf_model_id(raw_model);
        let py_bin = find_mlx_python_for_speculative().context(
            "MLX Python interpreter not found (`~/.local/share/uv/tools/vllm-mlx/bin/python`). Install with: `uv tool install vllm-mlx`",
        )?;
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        let cache_dir = PathBuf::from(home).join(".cache/chamfer");
        std::fs::create_dir_all(&cache_dir)?;
        let script_path = cache_dir.join("chamfer_mlx_speculative.py");
        std::fs::write(&script_path, EMBEDDED_SPECULATIVE_SERVER_PY)?;

        let serve_target = if let Some(local_dir) = resolve_local_fused_or_textonly_dir(&hf_model) {
            local_dir.to_string_lossy().into_owned()
        } else if let Some(remote) = resolve_remote_hf_alias(&hf_model) {
            remote.to_string()
        } else {
            hf_model.clone()
        };

        let draft = match explicit_draft_model.map(str::trim) {
            Some("none") | Some("off") | Some("") => String::new(),
            Some(explicit) => explicit.to_string(),
            None => infer_default_speculative_drafter(&hf_model).unwrap_or_default(),
        };
        let out_target = out_json
            .map(Path::to_path_buf)
            .unwrap_or_else(|| cache_dir.join("last_speculative_bench.json"));

        let out = std::process::Command::new(&py_bin)
            .arg(&script_path)
            .arg("bench")
            .arg("--model")
            .arg(&serve_target)
            .arg("--draft-model")
            .arg(&draft)
            .arg("--out")
            .arg(&out_target)
            .output()
            .with_context(|| format!("failed invoking {}", py_bin.display()))?;
        if !out.status.success() {
            bail!(
                "speculative GEMM benchmark failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
        }
        let raw = std::fs::read_to_string(&out_target)
            .unwrap_or_else(|_| String::from_utf8_lossy(&out.stdout).into_owned());
        Ok(serde_json::from_str(&raw).unwrap_or_default())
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

pub fn build_tuned_serve_options(
    hf_model: &str,
    auto_unload_idle_secs: Option<u32>,
    embedding_override: Option<bool>,
    hw: &HardwareProfile,
) -> VllmServeOptions {
    let rec = recommend_local_config(hw);
    let lower = hf_model.to_ascii_lowercase();
    let is_optiq_or_heavy =
        lower.contains("optiq") || lower.contains("12b") || lower.contains("14b");
    let max_num_seqs = if is_optiq_or_heavy && hw.total_ram_gb < 22.0 {
        2
    } else if lower.contains("4b") && hw.total_ram_gb >= 15.0 {
        4
    } else {
        rec.max_num_seqs
    };
    let enable_mtp = checkpoint_has_mtp_weights(hf_model);
    let user_cfg = UserChamferConfig::load();
    VllmServeOptions {
        auto_unload_idle_secs,
        enable_embedding: should_enable_vllm_embedding(embedding_override, hw),
        embedding_model: user_cfg
            .vllm_embedding_model
            .unwrap_or_else(|| DEFAULT_VLLM_EMBEDDING_MODEL.to_string()),
        served_model_alias: None,
        cache_memory_mb: if is_optiq_or_heavy && hw.total_ram_gb < 22.0 {
            768
        } else {
            rec.cache_memory_mb
        },
        max_num_seqs,
        enable_mtp,
        ssd_cache_dir: default_vllm_ssd_cache_dir(),
        offline: is_offline_mode_configured(false),
    }
}

pub fn build_vllm_mlx_serve_args(
    hf_model: &str,
    host: &str,
    port: u16,
    auto_unload_idle_secs: Option<u32>,
) -> Vec<String> {
    let hw = probe_hardware();
    let opts = build_tuned_serve_options(hf_model, auto_unload_idle_secs, None, &hw);
    build_vllm_mlx_serve_args_with_options(hf_model, host, port, &opts)
}

pub fn build_vllm_mlx_serve_args_with_options(
    hf_model: &str,
    host: &str,
    port: u16,
    opts: &VllmServeOptions,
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
        "--cache-memory-mb".to_string(),
        opts.cache_memory_mb.to_string(),
        "--kv-cache-quantization".to_string(),
        "--kv-cache-quantization-bits".to_string(),
        "8".to_string(),
        "--chunked-prefill-tokens".to_string(),
        "2048".to_string(),
        "--stream-interval".to_string(),
        "4".to_string(),
        "--max-num-seqs".to_string(),
        opts.max_num_seqs.to_string(),
    ];
    if opts.ssd_cache_dir.is_some()
        && let Some(warm_p) = ensure_vllm_warm_prompts_file()
    {
        args.push("--warm-prompts".to_string());
        args.push(warm_p.to_string_lossy().into_owned());
    }
    if let Some(ref alias) = opts.served_model_alias {
        args.push("--served-model-name".to_string());
        args.push(alias.clone());
    }
    if let Some(secs) = opts.auto_unload_idle_secs {
        args.push("--auto-unload-idle-seconds".to_string());
        args.push(secs.to_string());
    }
    if opts.enable_mtp {
        args.push("--enable-mtp".to_string());
    }
    if let Some(ref ssd_dir) = opts.ssd_cache_dir {
        args.push("--ssd-cache-dir".to_string());
        args.push(ssd_dir.to_string_lossy().into_owned());
    }
    if opts.enable_embedding && !opts.embedding_model.is_empty() {
        args.push("--embedding-model".to_string());
        args.push(opts.embedding_model.clone());
    }
    if opts.offline {
        args.push("--offline".to_string());
    }

    let parser_key = opts
        .served_model_alias
        .as_deref()
        .unwrap_or(&clean_model)
        .to_ascii_lowercase();
    // NOTE: Do NOT pass `--default-thinking-token-budget` globally! Per-request `enable_thinking`
    // and `thinking_token_budget` in `OpenAiCompatProvider` control `ThinkingAwareLogitsProcessor`
    // cleanly without ever injecting `</think>` into `ThinkingMode::Off` code streams.
    if !parser_key.contains("turbo")
        && (parser_key.contains("qwen3")
            || parser_key.contains("qwen4")
            || parser_key.contains("chamfer-assistant-4b")
            || parser_key.contains("chamfer-assistant-9b"))
    {
        args.push("--reasoning-parser".to_string());
        args.push("qwen3".to_string());
        args.push("--default-chat-template-kwargs".to_string());
        args.push("{\"enable_thinking\": false}".to_string());
    } else if parser_key.contains("gemma4") || parser_key.contains("gemma-4") {
        args.push("--reasoning-parser".to_string());
        args.push("gemma4".to_string());
    } else if parser_key.contains("deepseek-r1") || parser_key.contains("deepseek_r1") {
        args.push("--reasoning-parser".to_string());
        args.push("deepseek_r1".to_string());
    }
    args
}

fn default_vllm_ssd_cache_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let dir = PathBuf::from(home).join(".cache/chamfer/vllm-prefix-ssd");
    let _ = std::fs::create_dir_all(&dir);
    if dir.is_dir() { Some(dir) } else { None }
}

fn ensure_vllm_warm_prompts_file() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let dir = PathBuf::from(home).join(".cache/chamfer");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("vllm-warm-prompts-v2.json");
    if !path.is_file() {
        let sr_sys = "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY plain-text file edits—no prose, no JSON.\nIf a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\nFor each edit, write the relative file path on its own line followed immediately by:\n<<<<<<< SEARCH\n<only the 3-8 changed lines + 2 context lines; never full file>\n=======\n<replacement lines>\n>>>>>>> REPLACE";
        let wf_sys = "You are Chamfer, a software coding agent editing files in this local workspace. Emit ONLY complete file blocks—no prose, no JSON.\nIf a needed file is missing from context, emit ONLY: NEED_CONTEXT: <path_or_path::symbol>\nFor each modified or created file:\nFILE: <relative_path>\n```\n<full idiomatic file source>\n```";
        let payload = serde_json::json!([
            [{"role": "system", "content": sr_sys}, {"role": "user", "content": "FILE: a.py\n```\nx = 1\n```\nTASK: warm"}],
            [{"role": "system", "content": wf_sys}, {"role": "user", "content": "FILE: a.py\n```\nx = 1\n```\nTASK: warm"}]
        ]);
        let _ = std::fs::write(&path, payload.to_string());
    }
    if path.is_file() { Some(path) } else { None }
}

pub fn is_valid_mlx_checkpoint_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    if dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file()
    {
        return true;
    }
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
    })
}

/// Maps Chamfer's built-in fine-tuned specialist aliases (`chamfer-qwen3.5-4b-reasoner-v1`,
/// `chamfer-qwen3.5-4b-patch-v1`) to their public Hugging Face Hub repositories (`Feleir/<name>`)
/// when `~/.cache/chamfer/fused/<name>` is not present locally on a fresh machine.
pub fn resolve_remote_hf_alias(hf_model: &str) -> Option<&'static str> {
    match normalize_hf_model_id(hf_model)
        .to_ascii_lowercase()
        .as_str()
    {
        "chamfer-assistant-4b-turbo" | "feleir/chamfer-assistant-4b-turbo" => {
            Some("Feleir/chamfer-assistant-4b-turbo")
        }
        "chamfer-assistant-4b-v2" | "feleir/chamfer-assistant-4b-v2" => {
            Some("Feleir/chamfer-assistant-4b-v2")
        }
        "chamfer-assistant-9b-v1" | "feleir/chamfer-assistant-9b-v1" => {
            Some("Feleir/chamfer-assistant-9b-v1")
        }
        "chamfer-assistant-30b-k64-v1"
        | "feleir/chamfer-assistant-30b-k64-v1"
        | "chamfer-assistant-30b-k64-healed" => Some("Feleir/chamfer-assistant-30b-k64-v1"),
        "chamfer-qwen3-coder-30b-k64-v1"
        | "feleir/chamfer-qwen3-coder-30b-k64-v1"
        | "chamfer-qwen3-coder-30b-k64-healed" => Some("Feleir/chamfer-qwen3-coder-30b-k64-v1"),
        "chamfer-qwen2.5-coder-14b-v2" | "feleir/chamfer-qwen2.5-coder-14b-v2" => {
            Some("Feleir/chamfer-qwen2.5-coder-14b-v2")
        }
        "chamfer-qwen3.5-4b-reasoner-v1" | "feleir/chamfer-qwen3.5-4b-reasoner-v1" => {
            Some("Feleir/chamfer-qwen3.5-4b-reasoner-v1")
        }
        "chamfer-qwen3.5-4b-patch-v1" | "feleir/chamfer-qwen3.5-4b-patch-v1" => {
            Some("Feleir/chamfer-qwen3.5-4b-patch-v1")
        }
        "chamfer-qwen2.5-coder-7b-v1" | "feleir/chamfer-qwen2.5-coder-7b-v1" => {
            Some("Feleir/chamfer-qwen2.5-coder-7b-v1")
        }
        "chamfer-qwen2.5-coder-14b-mixed34" | "feleir/chamfer-qwen2.5-coder-14b-mixed34" => {
            Some("Feleir/chamfer-qwen2.5-coder-14b-mixed34")
        }
        _ => None,
    }
}

/// Automatically selects a compatible small neural draft model across model families when `--draft-model`
/// is not explicitly provided; falls back to `None` (zero-VRAM Suffix-Automaton GEMM) on hybrid SSM or unknown families.
pub fn infer_default_speculative_drafter(hf_model: &str) -> Option<String> {
    let low = hf_model.to_ascii_lowercase();
    // On sparse MoEs (30B-A3B / K=64), verifying 6 unrelated draft tokens activates the union of
    // experts across all 6 tokens (3x-4x bandwidth), so zero-VRAM Suffix-Automaton GEMM (`None`)
    // beats neural drafting (32.4-50.8 tok/s peak) with 0 MB extra Metal RAM!
    if low.contains("a3b") || low.contains("-30b-") || low.contains("moe") || low.contains("k64") {
        return None;
    }
    if low.contains("qwen2.5-coder") {
        Some(DEFAULT_QWEN25_CODER_DRAFT_MODEL.to_string())
    } else if low.contains("qwen2.5") {
        Some("mlx-community/Qwen2.5-0.5B-Instruct-4bit".to_string())
    } else if low.contains("qwen3-") && !low.contains("qwen3.5") {
        Some("mlx-community/Qwen3-0.6B-4bit".to_string())
    } else if low.contains("llama-3") || low.contains("llama3") {
        Some("mlx-community/Llama-3.2-1B-Instruct-4bit".to_string())
    } else {
        None
    }
}

/// Selects a compatible 1-layer 4-bit MLX EAGLE-3 self-speculative draft head when available.
/// Respects `CHAMFER_EAGLE3_HEAD` (`off`/`none` disables) and falls back cleanly in strict offline mode
/// if the head has not yet been downloaded locally.
pub fn infer_default_eagle3_head(hf_model: &str) -> Option<String> {
    if let Ok(explicit) = std::env::var("CHAMFER_EAGLE3_HEAD") {
        let trimmed = explicit.trim();
        if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let clean = normalize_hf_model_id(hf_model).to_ascii_lowercase();
    if clean == "chamfer-assistant-4b-turbo" || clean == "feleir/chamfer-assistant-4b-turbo" {
        if let Some(local_dir) =
            resolve_local_fused_or_textonly_dir("chamfer-assistant-4b-turbo-eagle3")
        {
            return Some(local_dir.to_string_lossy().into_owned());
        }
        if is_offline_mode_configured(false)
            && !is_hf_repo_cached_locally(DEFAULT_ASSISTANT_4B_TURBO_EAGLE3_HEAD)
        {
            return None;
        }
        return Some(DEFAULT_ASSISTANT_4B_TURBO_EAGLE3_HEAD.to_string());
    }
    None
}

fn is_hf_repo_cached_locally(repo_id: &str) -> bool {
    let hub_opt = if let Ok(hf_home) = std::env::var("HF_HOME") {
        Some(PathBuf::from(hf_home).join("hub"))
    } else {
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
    };
    let Some(hub) = hub_opt else {
        return false;
    };
    let snaps = hub
        .join(format!("models--{}", repo_id.replace('/', "--")))
        .join("snapshots");
    std::fs::read_dir(snaps).is_ok_and(|entries| {
        entries
            .flatten()
            .any(|e| is_valid_mlx_checkpoint_dir(&e.path()))
    })
}

/// Returns `true` for hybrid `GatedDeltaNet` (`Qwen3.5`) MLX checkpoints that use non-trimmable
/// `ArraysCache` and should run via standard `vllm-mlx serve` (prefix cache + Q8 KV cache)
/// rather than the `KVCache`-rewinding speculative wrapper.
/// Pure-GQA `chamfer-assistant-4b-turbo` routes to native 4-bit MLX EAGLE-3 whenever its draft
/// head is enabled/available (`65-68 tok/s` tool calls, `53-55 tok/s` inbox synthesis, `0%` loss).
pub fn prefers_standard_vllm_mlx_server(hf_model: &str) -> bool {
    let low = hf_model.to_ascii_lowercase();
    if low.contains("4b-turbo") && infer_default_eagle3_head(hf_model).is_some() {
        return false;
    }
    low.contains("qwen3.5")
        || low.contains("chamfer-assistant-4b")
        || low.contains("chamfer-assistant-9b")
}

/// Resolves either a custom fine-tuned MLX checkpoint (`~/.cache/chamfer/fused/<name>`)
/// or a text-only stripped checkpoint (`~/.cache/chamfer/fused/textonly-<slug>`),
/// supporting both single-shard (`4B`) and multi-shard (`9B`) `.safetensors` layouts.
pub fn resolve_local_fused_or_textonly_dir(hf_model: &str) -> Option<PathBuf> {
    let clean = normalize_hf_model_id(hf_model);
    let direct = Path::new(&clean);
    if direct.is_dir() && is_valid_mlx_checkpoint_dir(direct) {
        return Some(direct.to_path_buf());
    }
    let home = std::env::var("HOME").ok()?;
    let fused_root = PathBuf::from(home).join(".cache/chamfer/fused");
    let slug = clean.replace('/', "--").to_ascii_lowercase();
    let short_feleir = clean
        .strip_prefix("Feleir/")
        .or_else(|| clean.strip_prefix("feleir/"));
    let mut candidates = vec![
        fused_root.join(&clean),
        fused_root.join(&slug),
        fused_root.join(format!("textonly-{slug}")),
    ];
    if let Some(short_name) = short_feleir {
        candidates.insert(0, fused_root.join(short_name));
    }
    candidates
        .into_iter()
        .find(|cand| is_valid_mlx_checkpoint_dir(cand))
}

fn checkpoint_has_mtp_weights(hf_model: &str) -> bool {
    let clean = normalize_hf_model_id(hf_model);
    let lower = clean.to_ascii_lowercase();
    if !lower.contains("mtp") && !lower.contains("optiq") {
        return false;
    }
    // If cached locally, verify `.mtp.` tensors actually exist in the snapshot before enabling `--enable-mtp`.
    let hub_opt = if let Ok(hf_home) = std::env::var("HF_HOME") {
        Some(PathBuf::from(hf_home).join("hub"))
    } else {
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
    };
    if let Some(hub) = hub_opt {
        let dir_name = format!("models--{}", clean.replace('/', "--"));
        let snaps = hub.join(dir_name).join("snapshots");
        if let Ok(revs) = std::fs::read_dir(snaps) {
            for rev in revs.flatten() {
                let p = rev.path();
                if p.join("mtp.safetensors").exists() {
                    return true;
                }
                let idx_path = p.join("model.safetensors.index.json");
                if let Ok(idx_raw) = std::fs::read_to_string(idx_path) {
                    return idx_raw.contains(".mtp.") || idx_raw.contains("\"mtp.");
                }
            }
        }
    }
    lower.contains("mtp")
}

pub fn write_models_config_yaml(
    port: u16,
    hf_models: &[String],
    auto_unload: Option<u32>,
    hw: &HardwareProfile,
) -> Result<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let dir = PathBuf::from(home).join(".cache/chamfer");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("vllm-models-{port}.yaml"));

    // On 16 GB M2: 8.8 GB weight residency budget lets text-only 4B (2.21 GB) + text-only 9B-MLX-4bit (4.75 GB)
    // stay simultaneously resident (`2.55 + 5.10 = 7.65 GB <= 8.8 GB`), while 9B-OptiQ cleanly LRU-evicts in <1.8s!
    let budget_gb = if hw.total_ram_gb >= 30.0 {
        (hw.total_ram_gb * 0.62).max(18.0)
    } else if hw.total_ram_gb >= 15.0 {
        8.8
    } else {
        4.2
    };
    let unload_secs = auto_unload.unwrap_or(900);
    let mut yaml = format!(
        "manager:\n  memory_budget_gb: {budget_gb:.1}\n  idle_unload_seconds: {unload_secs}\n  contention_policy:\n    strategy: wait_then_preempt\n    wait_timeout_s: 30.0\nmodels:\n"
    );
    for (idx, m) in hf_models.iter().enumerate() {
        let lower = m.to_ascii_lowercase();
        let preload = idx == 0;
        let (source_str, is_textonly_local, est_gb) =
            if let Some(local_dir) = resolve_local_fused_or_textonly_dir(m) {
                let bytes = compute_resolved_dir_bytes(&local_dir);
                let gb = ((bytes as f64) / (1024.0_f64.powi(3)) + 0.35).max(1.2);
                (local_dir.to_string_lossy().into_owned(), true, gb)
            } else if let Some(remote_repo) = resolve_remote_hf_alias(m) {
                let alias_gb = if lower.contains("30b") {
                    7.85
                } else if lower.contains("14b") {
                    6.80
                } else if lower.contains("9b") {
                    5.10
                } else if lower.contains("7b") {
                    4.40
                } else {
                    2.55
                };
                (remote_repo.to_string(), true, alias_gb)
            } else {
                let fallback_gb = if lower.contains("optiq") {
                    7.9
                } else if lower.contains("9b") {
                    5.8
                } else if lower.contains("8b") {
                    5.0
                } else {
                    3.1
                };
                (m.clone(), false, fallback_gb)
            };
        yaml.push_str(&format!(
            "  - name: \"{m}\"\n    path: \"{source_str}\"\n    preload: {preload}\n    continuous_batching: false\n    estimated_memory_gb: {est_gb:.2}\n"
        ));
        if is_textonly_local {
            yaml.push_str("    mllm: false\n");
        }
        if checkpoint_has_mtp_weights(m) {
            yaml.push_str("    enable_mtp: true\n");
        }
    }
    std::fs::write(&path, yaml)?;
    Ok(path)
}

fn find_mlx_python_for_speculative() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("CHAMFER_MLX_PYTHON") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let uv_py = PathBuf::from(&home).join(".local/share/uv/tools/vllm-mlx/bin/python");
        if uv_py.is_file() {
            return Some(uv_py);
        }
    }
    None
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

    if let Some(home) = std::env::var("HOME")
        .ok()
        .filter(|_| custom_hf_hub_dir.is_none())
    {
        let fused_root = PathBuf::from(home).join(".cache/chamfer/fused");
        if let Ok(entries) = std::fs::read_dir(fused_root) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with("textonly-") || name.starts_with('.') {
                    continue;
                }
                let p = entry.path();
                if p.is_dir() && is_valid_mlx_checkpoint_dir(&p) {
                    let bytes = compute_resolved_dir_bytes(&p);
                    let meta_note = std::fs::read_to_string(p.join("chamfer_model_meta.json"))
                        .ok()
                        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                        .and_then(|v| {
                            v.get("summary")
                                .and_then(|s| s.as_str())
                                .map(str::to_string)
                        })
                        .unwrap_or_else(|| {
                            "Chamfer custom MLX checkpoint (0ms LoRA/quantized)".into()
                        });
                    models.push(VllmMlxCandidateModel {
                        hf_id: name,
                        cached_bytes: if bytes > 0 { Some(bytes) } else { None },
                        recommended_note: Some(meta_note),
                    });
                }
            }
        }
    }

    models.sort_by_key(|m| m.cached_bytes.unwrap_or(u64::MAX));

    for (rec_id, note) in [
        (
            "Feleir/chamfer-assistant-4b-turbo",
            "~2.11 GiB · ★ Chamfer Agent Default · Pure-GQA Qwen3-4B-Instruct-2507 BF16 SFT+ORPO -> 4-bit (30.8 tok/s, 8.1x cached follow-ups, #1 73.3% When2Call-Hard, 15/16 Hard WF, 100% injection defense, 2.4x faster E2E)",
        ),
        (
            "Feleir/chamfer-assistant-4b-v2",
            "~2.21 GiB · Ultra-Light Qwen3.5 Assistant · BF16 SFT+ORPO -> fresh 4-bit Qwen3.5-4B (30 tok/s, 66.7% When2Call-Hard, 15/16 Hard WF, 0 unauth writes, 100% injection defense)",
        ),
        (
            "Feleir/chamfer-assistant-9b-v1",
            "~4.69 GiB · Balanced Precision Assistant · BF16 SFT+ORPO -> fresh 4-bit Qwen3.5-9B (16.2 tok/s, 82.5% Phase-1 When2Call, 15/16 Hard WF, 0 unauth writes, 100% injection defense)",
        ),
        (
            "Feleir/chamfer-assistant-30b-k64-v1",
            "~7.46 GiB · REAP K=64/128 pruned+healed Qwen3-30B-A3B-Instruct-2507 (32.9 tok/s, 91.7% Gmail+Slack, 100% injection defense)",
        ),
        (
            "Feleir/chamfer-qwen3-coder-30b-k64-v1",
            "~7.46 GiB · ★ 16GB+ Default · REAP K=64/128 pruned+healed Qwen3-Coder-30B-A3B (32-51 tok/s Suffix GEMM, 0 PLE, solves rust::alphametics P@1 & 50% CRUST compile!)",
        ),
        (
            "Feleir/chamfer-qwen2.5-coder-14b-v2",
            "~6.41 GiB · QLoRA+ORPO upgraded 14.7B mixed_3_4 code-native specialist (20.3 tok/s --speculative, 16GB M-series)",
        ),
        (
            "Feleir/chamfer-qwen3.5-4b-reasoner-v1",
            "~2.21 GB · Chamfer QLoRA+ORPO <think>-preserved 4-bit text-only coding specialist (recommended 16GB M-series)",
        ),
        (
            "Feleir/chamfer-qwen3.5-4b-patch-v1",
            "~2.21 GB · Chamfer QLoRA+ORPO zero-think fast Turn-0 surgical patch specialist (16GB M-series)",
        ),
        (
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            "~2.85 GB · stock 16GB M-series fast Qwen 3.5 4-bit base",
        ),
        (
            "mlx-community/Qwen3.5-9B-MLX-4bit",
            "~5.57 GB · recommended 16GB M-series strong Qwen 3.5 9B 4-bit",
        ),
        (
            "mlx-community/Qwen3.5-9B-OptiQ-4bit",
            "~7.65 GB · calibrated OptiQ 4/8-bit Qwen 3.5 9B (fits 16GB M-series)",
        ),
        (
            "Feleir/chamfer-qwen2.5-coder-7b-v1",
            "~3.99 GiB · Chamfer QLoRA+ORPO Self-Architect 7.6B 4-bit code-native specialist (35.3 tok/s --speculative, 16GB M-series)",
        ),
        (
            "Feleir/chamfer-qwen2.5-coder-14b-mixed34",
            "~6.41 GiB · Chamfer sensitivity-protected mixed_3_4 14.7B code-native checkpoint (20.3 tok/s --speculative in 7.24GB Metal RAM on 16GB M-series!)",
        ),
        (
            "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
            "~4.28 GB · Code-native 7.6B 4-bit dense coder (fits 16GB M-series; supports --speculative GEMM)",
        ),
        (
            "mlx-community/Qwen3-14B-3bit",
            "~6.03 GB · 14.8B 3-bit dense reasoner/coder fitting 16GB M-series below 11GB Metal limit",
        ),
        (
            "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx",
            "~8.84 GB · 16B/2.4B-active Sparse Code MoE + MLA (recommended 24GB+ M-series)",
        ),
        (
            "mlx-community/gemma-4-e4b-it-4bit",
            "~3.40 GB · Gemma 4 E4B 4-bit fast coding alternative (fits 8GB-16GB M-series)",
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

pub(crate) async fn unload_warm_ollama_models(pricing: &PricingRegistry) {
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

pub(crate) fn resolve_configured_vllm_port() -> u16 {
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

pub(crate) fn latest_boot_progress_line(path: &Path) -> String {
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

pub(crate) fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return "(no log output captured)".into();
    };
    let lines: Vec<&str> = raw.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

pub(crate) fn is_pid_alive(pid: u32) -> bool {
    Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub(crate) fn send_sigterm(pid: u32) {
    let _ = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

pub(crate) fn send_sigkill(pid: u32) {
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
                    cmd.contains("vllm-mlx")
                        || cmd.contains("vllm_mlx")
                        || cmd.contains("mlx_lm")
                        || cmd.contains("chamfer_mlx_speculative")
                })
                .unwrap_or(false)
        })
        .collect()
}
