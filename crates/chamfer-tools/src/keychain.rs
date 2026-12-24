#[cfg(target_os = "macos")]
use anyhow::Context;
use anyhow::{Result, bail};
#[cfg(target_os = "macos")]
use std::process::Command;

/// Reads a connector credential without plaintext storage:
/// 1. Explicit environment variable override (e.g. `CHAMFER_GMAIL_TOKEN`, `CHAMFER_SLACK_TOKEN`)
/// 2. macOS Keychain via `/usr/bin/security find-generic-password -s <service> -a chamfer -w`
pub fn read_secret(env_var: Option<&str>, keychain_service: &str) -> Option<String> {
    if let Some(ev) = env_var
        && let Ok(val) = std::env::var(ev)
    {
        let t = val.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("/usr/bin/security")
            .args([
                "find-generic-password",
                "-s",
                keychain_service,
                "-a",
                "chamfer",
                "-w",
            ])
            .output()
            && out.status.success()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(s);
            }
        }
    }
    let _ = keychain_service;
    None
}

/// Saves or updates a connector secret in macOS Keychain (`security add-generic-password -U`).
/// On non-macOS systems, returns a clear error advising environment-variable configuration.
pub fn write_secret(keychain_service: &str, secret_value: &str) -> Result<()> {
    if secret_value.trim().is_empty() {
        bail!("secret value must not be empty");
    }
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("/usr/bin/security")
            .args([
                "add-generic-password",
                "-U",
                "-s",
                keychain_service,
                "-a",
                "chamfer",
                "-w",
                secret_value.trim(),
            ])
            .status()
            .with_context(|| {
                format!("failed to invoke macOS security CLI for `{keychain_service}`")
            })?;
        if !status.success() {
            bail!("macOS Keychain rejected saving secret for `{keychain_service}`");
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (keychain_service, secret_value);
        bail!("OS Keychain write is supported on macOS; set connector env vars on Linux.")
    }
}

/// Removes a connector secret from macOS Keychain (`security delete-generic-password`).
pub fn delete_secret(keychain_service: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("/usr/bin/security")
            .args([
                "delete-generic-password",
                "-s",
                keychain_service,
                "-a",
                "chamfer",
            ])
            .output()
            .with_context(|| {
                format!("failed to invoke macOS security CLI to delete `{keychain_service}`")
            })?;
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = keychain_service;
        Ok(())
    }
}
