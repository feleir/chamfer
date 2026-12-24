#![allow(unsafe_code)]

use crate::config::AgentConfig;
use crate::server::{AppState, build_router, build_runtime_state};
use std::ffi::{CStr, c_char};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use tokio::sync::oneshot;

struct EmbeddedHandle {
    shutdown_tx: Option<oneshot::Sender<()>>,
    port: u16,
}

static EMBEDDED_SERVER: OnceLock<Mutex<Option<EmbeddedHandle>>> = OnceLock::new();

fn slot() -> &'static Mutex<Option<EmbeddedHandle>> {
    EMBEDDED_SERVER.get_or_init(|| Mutex::new(None))
}

/// Starts the embedded Rust `chamfer-agentd` Tokio + Axum runtime inside the host macOS
/// SwiftUI process so `ChamferAgent.app` runs as ONE single double-click executable.
///
/// Returns `0` on success (and writes the bound loopback port to `out_port`), or non-zero on error.
/// # Safety
/// `config_path_cstr` may be NULL or a valid NUL-terminated UTF-8 C string;
/// `out_port` may be NULL or a valid writable pointer to `u16`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chamfer_agentd_start_embedded(
    config_path_cstr: *const c_char,
    out_port: *mut u16,
) -> i32 {
    let mut guard = match slot().lock() {
        Ok(g) => g,
        Err(_) => return -1,
    };
    if let Some(ref running) = *guard {
        if !out_port.is_null() {
            unsafe {
                *out_port = running.port;
            }
        }
        return 0;
    }

    let config_path = if config_path_cstr.is_null() {
        AgentConfig::default_path()
    } else {
        match unsafe { CStr::from_ptr(config_path_cstr) }.to_str() {
            Ok(s) if !s.trim().is_empty() => PathBuf::from(s),
            _ => AgentConfig::default_path(),
        }
    };

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<u16, String>>();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

    std::thread::Builder::new()
        .name("chamfer-agentd-embedded".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(r) => r,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.to_string()));
                    return;
                }
            };

            rt.block_on(async move {
                let cfg = AgentConfig::load_or_default(&config_path);
                let auto_start_mlx = cfg.auto_start_mlx;
                let default_exp = cfg.default_experience.clone();
                let model_for_mlx = if default_exp == "coder" {
                    cfg.coder_model.clone()
                } else {
                    cfg.model.clone()
                };
                let bind_str = cfg.bind.clone();

                let state: AppState = match build_runtime_state(cfg, config_path, None).await {
                    Ok(st) => st,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };

                // If the user pinned a default experience (not "picker"), pre-warm that single MLX slot
                // in the background using speculative Suffix GEMM so the UI opens instantaneously (<100 ms).
                if auto_start_mlx && default_exp != "picker" && model_for_mlx.starts_with("vllm/") {
                    tokio::spawn(async move {
                        let (_, model_id) =
                            chamfer_llm::PricingRegistry::split_model_spec(&model_for_mlx);
                        if let Ok(pricing) = chamfer_llm::PricingRegistry::load_builtin() {
                            let mgr = chamfer_llm::VllmMlxManager::default();
                            let st = mgr.status().await;
                            if !(st.running && st.active_models.iter().any(|m| m == &model_id)) {
                                let _ = mgr
                                    .ensure_speculative_serving_with_progress(
                                        &model_id,
                                        None,
                                        true,
                                        &pricing,
                                        |_msg| {},
                                    )
                                    .await;
                            }
                        }
                    });
                }

                let desired_addr: SocketAddr = bind_str
                    .parse()
                    .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 7878)));
                let listener = match tokio::net::TcpListener::bind(desired_addr).await {
                    Ok(l) => l,
                    Err(_) => match tokio::net::TcpListener::bind("127.0.0.1:0").await {
                        Ok(l) => l,
                        Err(e) => {
                            let _ = ready_tx.send(Err(e.to_string()));
                            return;
                        }
                    },
                };
                let bound_port = listener.local_addr().map(|a| a.port()).unwrap_or(7878);
                let _ = ready_tx.send(Ok(bound_port));

                let app = build_router(state);
                let _ = axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = shutdown_rx.await;
                    })
                    .await;
            });
        })
        .ok();

    match ready_rx.recv_timeout(std::time::Duration::from_secs(10)) {
        Ok(Ok(port)) => {
            if !out_port.is_null() {
                unsafe {
                    *out_port = port;
                }
            }
            *guard = Some(EmbeddedHandle {
                shutdown_tx: Some(shutdown_tx),
                port,
            });
            0
        }
        _ => -2,
    }
}

/// Gracefully stops the embedded Rust daemon when `ChamferAgent.app` terminates.
#[unsafe(no_mangle)]
pub extern "C" fn chamfer_agentd_stop_embedded() {
    if let Ok(mut guard) = slot().lock()
        && let Some(mut handle) = guard.take()
        && let Some(tx) = handle.shutdown_tx.take()
    {
        let _ = tx.send(());
    }
}
