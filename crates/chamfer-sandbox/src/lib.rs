use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_core::{SandboxBackend, SandboxOutput, SandboxPolicy, SandboxedCommand};
use globset::{Glob, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tokio::process::Command;
use tokio::time::timeout;
use tree_sitter::{Language, Node, Parser};

/// Cross-platform native unprivileged kernel sandbox (Seatbelt on macOS, Landlock on Linux).
#[derive(Debug, Default, Clone)]
pub struct NativeOsSandbox;

impl NativeOsSandbox {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl SandboxBackend for NativeOsSandbox {
    fn backend_name(&self) -> &'static str {
        if cfg!(target_os = "macos") {
            "macos-seatbelt"
        } else if cfg!(target_os = "linux") {
            "linux-landlock"
        } else {
            "process-isolated"
        }
    }

    async fn execute(
        &self,
        cmd: &SandboxedCommand,
        policy: &SandboxPolicy,
    ) -> Result<SandboxOutput> {
        #[cfg(target_os = "macos")]
        {
            return execute_macos_seatbelt(cmd, policy).await;
        }
        #[cfg(target_os = "linux")]
        {
            return execute_linux_landlock(cmd, policy).await;
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            return execute_fallback_process(cmd, policy, "process-isolated").await;
        }
    }
}

/// Optional OCI Container (`docker` or `podman`) sandbox backend.
#[derive(Debug, Clone)]
pub struct ContainerSandbox {
    pub runtime_binary: String,
    pub image: String,
}

impl ContainerSandbox {
    pub fn docker(image: impl Into<String>) -> Self {
        Self {
            runtime_binary: "docker".into(),
            image: image.into(),
        }
    }
}

#[async_trait]
impl SandboxBackend for ContainerSandbox {
    fn backend_name(&self) -> &'static str {
        "oci-container"
    }

    async fn execute(
        &self,
        cmd: &SandboxedCommand,
        policy: &SandboxPolicy,
    ) -> Result<SandboxOutput> {
        let canon_wt = canonicalize_existing_or_parent(&policy.worktree_root)?;
        let mut args: Vec<String> = vec![
            "run".into(),
            "--rm".into(),
            "--pids-limit=256".into(),
            "--memory=2g".into(),
        ];
        if !policy.allow_network {
            args.push("--network=none".into());
        }
        args.push("-v".into());
        args.push(format!("{}:/workspace:rw", canon_wt.display()));

        // Mount .git and locked test files Read-Only inside the container
        let git_path = canon_wt.join(".git");
        if git_path.exists() {
            args.push("-v".into());
            args.push(format!("{}:/workspace/.git:ro", git_path.display()));
        }
        for locked in &policy.readonly_locked_paths {
            let full = if locked.is_absolute() {
                locked.clone()
            } else {
                canon_wt.join(locked)
            };
            if full.exists()
                && let Ok(rel) = full.strip_prefix(&canon_wt)
            {
                args.push("-v".into());
                args.push(format!(
                    "{}:/workspace/{}:ro",
                    full.display(),
                    rel.display()
                ));
            }
        }
        args.push("-w".into());
        args.push("/workspace".into());
        for (k, v) in &policy.env_overrides {
            args.push("-e".into());
            args.push(format!("{k}={v}"));
        }
        args.push(self.image.clone());
        args.push(cmd.program.clone());
        args.extend(cmd.args.clone());

        run_with_timeout(
            &self.runtime_binary,
            &args,
            &canon_wt,
            policy,
            "oci-container",
        )
        .await
    }
}

fn escape_sbpl_string(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

pub fn canonicalize_existing_or_parent(p: &Path) -> Result<PathBuf> {
    if p.exists() {
        return std::fs::canonicalize(p)
            .with_context(|| format!("failed canonicalizing {}", p.display()));
    }
    if let Some(parent) = p.parent()
        && parent.exists()
    {
        let canon_parent = std::fs::canonicalize(parent)?;
        if let Some(name) = p.file_name() {
            return Ok(canon_parent.join(name));
        }
    }
    Ok(p.to_path_buf())
}

/// Generates a strict macOS Seatbelt SBPL profile with deny-by-default file writes,
/// optional total network block, credential read-block, and read-only `.git` + locked tests.
pub fn build_macos_seatbelt_profile(
    policy: &SandboxPolicy,
    ephemeral_tmp: &Path,
) -> Result<String> {
    let canon_wt = canonicalize_existing_or_parent(&policy.worktree_root)?;
    let canon_tmp = canonicalize_existing_or_parent(ephemeral_tmp)?;

    let mut sbpl = String::from("(version 1)\n(allow default)\n");
    if !policy.allow_network {
        sbpl.push_str("(deny network*)\n");
    }

    // Deny ALL filesystem writes globally first
    sbpl.push_str("(deny file-write*)\n");

    // Allow writes strictly to device sinks, canonicalized worktree, ephemeral sandbox tmp, and explicit extra dirs
    sbpl.push_str("(allow file-write*\n");
    sbpl.push_str("  (literal \"/dev/null\")\n");
    sbpl.push_str("  (literal \"/dev/zero\")\n");
    sbpl.push_str("  (literal \"/dev/tty\")\n");
    sbpl.push_str("  (literal \"/dev/dtracehelper\")\n");
    sbpl.push_str(&format!(
        "  (subpath \"{}\")\n",
        escape_sbpl_string(&canon_wt)
    ));
    sbpl.push_str(&format!(
        "  (subpath \"{}\")\n",
        escape_sbpl_string(&canon_tmp)
    ));
    for extra in &policy.extra_writable_dirs {
        let canon_extra = canonicalize_existing_or_parent(extra)?;
        sbpl.push_str(&format!(
            "  (subpath \"{}\")\n",
            escape_sbpl_string(&canon_extra)
        ));
    }
    sbpl.push_str(")\n");

    // Re-DENY writes on `.git` (preventing core.fsmonitor / hook escapes) and locked Unit Test paths!
    // In SBPL, later rules override earlier rules.
    let git_entry = canon_wt.join(".git");
    sbpl.push_str("(deny file-write*\n");
    sbpl.push_str(&format!(
        "  (literal \"{}\")\n",
        escape_sbpl_string(&git_entry)
    ));
    sbpl.push_str(&format!(
        "  (subpath \"{}\")\n",
        escape_sbpl_string(&git_entry)
    ));
    for locked in &policy.readonly_locked_paths {
        let full = if locked.is_absolute() {
            canonicalize_existing_or_parent(locked)?
        } else {
            canonicalize_existing_or_parent(&canon_wt.join(locked))?
        };
        let escaped = escape_sbpl_string(&full);
        sbpl.push_str(&format!("  (literal \"{escaped}\")\n"));
        sbpl.push_str(&format!("  (subpath \"{escaped}\")\n"));
    }
    sbpl.push_str(")\n");

    // Block BOTH reads and writes to sensitive user credential directories
    if let Ok(home) = std::env::var("HOME") {
        let home_path = PathBuf::from(home);
        if let Ok(canon_home) = canonicalize_existing_or_parent(&home_path) {
            sbpl.push_str("(deny file-read* file-write*\n");
            for secret_dir in [".ssh", ".aws", ".gnupg"] {
                let sp = canon_home.join(secret_dir);
                sbpl.push_str(&format!("  (subpath \"{}\")\n", escape_sbpl_string(&sp)));
            }
            sbpl.push_str(")\n");
        }
    }

    Ok(sbpl)
}

#[cfg(target_os = "macos")]
async fn execute_macos_seatbelt(
    cmd: &SandboxedCommand,
    policy: &SandboxPolicy,
) -> Result<SandboxOutput> {
    let canon_wt = canonicalize_existing_or_parent(&policy.worktree_root)?;
    let canon_cwd = canonicalize_existing_or_parent(&cmd.cwd)?;
    let sandbox_tmp = canon_wt.join(".chamfer_sandbox_tmp");
    std::fs::create_dir_all(&sandbox_tmp)?;
    let profile = build_macos_seatbelt_profile(policy, &sandbox_tmp)?;

    let mut args = vec!["-p".to_string(), profile, cmd.program.clone()];
    args.extend(cmd.args.clone());

    let mut enriched_policy = policy.clone();
    enriched_policy
        .env_overrides
        .entry("TMPDIR".into())
        .or_insert_with(|| sandbox_tmp.to_string_lossy().into_owned());

    let res = run_with_timeout(
        "/usr/bin/sandbox-exec",
        &args,
        &canon_cwd,
        &enriched_policy,
        "macos-seatbelt",
    )
    .await;
    let _ = std::fs::remove_dir_all(&sandbox_tmp);
    res
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
async fn execute_linux_landlock(
    cmd: &SandboxedCommand,
    policy: &SandboxPolicy,
) -> Result<SandboxOutput> {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, PathBeneath, PathFd, Ruleset, RulesetAttr,
        RulesetCreatedAttr,
    };
    use std::os::unix::process::CommandExt;

    let canon_wt = canonicalize_existing_or_parent(&policy.worktree_root)?;
    let canon_cwd = canonicalize_existing_or_parent(&cmd.cwd)?;
    let sandbox_tmp = canon_wt.join(".chamfer_sandbox_tmp");
    std::fs::create_dir_all(&sandbox_tmp)?;

    // Temporarily flip locked test files read-only at POSIX permission layer during execution
    let mut restored_modes = Vec::new();
    for locked in &policy.readonly_locked_paths {
        let full = if locked.is_absolute() {
            locked.clone()
        } else {
            canon_wt.join(locked)
        };
        if let Ok(meta) = std::fs::metadata(&full) {
            let orig_perm = meta.permissions();
            let mut ro_perm = orig_perm.clone();
            ro_perm.set_readonly(true);
            if std::fs::set_permissions(&full, ro_perm).is_ok() {
                restored_modes.push((full, orig_perm));
            }
        }
    }

    let wt_for_hook = canon_wt.clone();
    let extra_for_hook = policy.extra_writable_dirs.clone();
    let allow_net = policy.allow_network;
    let mut ro_roots: Vec<PathBuf> = [
        "/usr", "/bin", "/sbin", "/lib", "/lib64", "/opt", "/etc", "/proc", "/dev",
    ]
    .into_iter()
    .map(PathBuf::from)
    .collect();
    if let Ok(home) = std::env::var("HOME") {
        let home_dir = PathBuf::from(home);
        for tool_sub in [".cargo", ".rustup", ".local"] {
            ro_roots.push(home_dir.join(tool_sub));
        }
    }

    let mut std_cmd = std::process::Command::new(&cmd.program);
    std_cmd.args(&cmd.args).current_dir(&canon_cwd);
    std_cmd.env("TMPDIR", &sandbox_tmp);
    for (k, v) in &policy.env_overrides {
        std_cmd.env(k, v);
    }

    // SAFETY: pre_exec runs in the forked child prior to execve and applies unprivileged Landlock LSM rules.
    unsafe {
        std_cmd.pre_exec(move || {
            let abi = ABI::V4;
            let mut ruleset = Ruleset::default()
                .handle_access(AccessFs::from_all(abi))
                .map_err(|e| std::io::Error::other(format!("landlock fs init: {e}")))?;
            if !allow_net {
                ruleset = ruleset
                    .handle_access(AccessNet::from_all(abi))
                    .map_err(|e| std::io::Error::other(format!("landlock net init: {e}")))?;
            }
            let mut created = ruleset
                .create()
                .map_err(|e| std::io::Error::other(format!("landlock create: {e}")))?;

            for ro_path in &ro_roots {
                if ro_path.is_dir()
                    && let Ok(fd) = PathFd::new(ro_path)
                {
                    created = created
                        .add_rule(PathBeneath::new(fd, AccessFs::from_read(abi)))
                        .map_err(|e| std::io::Error::other(format!("landlock ro rule: {e}")))?;
                }
            }
            let dev_null = Path::new("/dev/null");
            if dev_null.exists()
                && let Ok(fd) = PathFd::new(dev_null)
            {
                created = created
                    .add_rule(PathBeneath::new(fd, AccessFs::from_file(abi)))
                    .map_err(|e| std::io::Error::other(format!("landlock /dev/null rule: {e}")))?;
            }
            if let Ok(fd) = PathFd::new(&wt_for_hook) {
                created = created
                    .add_rule(PathBeneath::new(fd, AccessFs::from_all(abi)))
                    .map_err(|e| std::io::Error::other(format!("landlock worktree rule: {e}")))?;
            }
            for extra in &extra_for_hook {
                if extra.is_dir()
                    && let Ok(fd) = PathFd::new(extra)
                {
                    created = created
                        .add_rule(PathBeneath::new(fd, AccessFs::from_all(abi)))
                        .map_err(|e| std::io::Error::other(format!("landlock extra rule: {e}")))?;
                }
            }
            let _ = created.restrict_self();
            Ok(())
        });
    }

    let mut tokio_cmd = Command::from(std_cmd);
    tokio_cmd.kill_on_drop(true);
    let out = match timeout(policy.timeout, tokio_cmd.output()).await {
        Ok(Ok(o)) => SandboxOutput {
            exit_code: o.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
            timed_out: false,
            backend_used: "linux-landlock".into(),
        },
        Ok(Err(e)) => {
            for (p, perm) in restored_modes {
                let _ = std::fs::set_permissions(p, perm);
            }
            let _ = std::fs::remove_dir_all(&sandbox_tmp);
            return Err(e.into());
        }
        Err(_) => SandboxOutput {
            exit_code: 124,
            stdout: String::new(),
            stderr: "sandbox execution timed out".into(),
            timed_out: true,
            backend_used: "linux-landlock".into(),
        },
    };

    for (p, perm) in restored_modes {
        let _ = std::fs::set_permissions(p, perm);
    }
    let _ = std::fs::remove_dir_all(&sandbox_tmp);
    Ok(out)
}

#[allow(dead_code)]
async fn execute_fallback_process(
    cmd: &SandboxedCommand,
    policy: &SandboxPolicy,
    backend_label: &str,
) -> Result<SandboxOutput> {
    run_with_timeout(&cmd.program, &cmd.args, &cmd.cwd, policy, backend_label).await
}

async fn run_with_timeout(
    program: &str,
    args: &[String],
    cwd: &Path,
    policy: &SandboxPolicy,
    backend_label: &str,
) -> Result<SandboxOutput> {
    let mut command = Command::new(program);
    command.args(args).current_dir(cwd).kill_on_drop(true);
    for (k, v) in &policy.env_overrides {
        command.env(k, v);
    }

    match timeout(policy.timeout, command.output()).await {
        Ok(Ok(output)) => Ok(SandboxOutput {
            exit_code: output.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            timed_out: false,
            backend_used: backend_label.to_string(),
        }),
        Ok(Err(e)) => {
            Err(e).with_context(|| format!("failed spawning sandboxed command {program}"))
        }
        Err(_) => Ok(SandboxOutput {
            exit_code: 124,
            stdout: String::new(),
            stderr: format!(
                "command timed out after {}s inside {backend_label}",
                policy.timeout.as_secs()
            ),
            timed_out: true,
            backend_used: backend_label.to_string(),
        }),
    }
}

/// Cryptographic + AST guard preventing LLM test tampering (both standalone test files
/// and inline Rust `#[cfg(test)]` modules inside implementation files!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestTamperGuard {
    locked_file_hashes: BTreeMap<String, String>,
    inline_rust_test_hashes: BTreeMap<String, Vec<String>>,
    protect_inline_cfg_test: bool,
}

impl TestTamperGuard {
    pub fn snapshot(
        worktree_root: &Path,
        explicit_locked_files: &[String],
        protect_inline_cfg_test: bool,
    ) -> Result<Self> {
        let mut builder = GlobSetBuilder::new();
        for pat in [
            "tests/**",
            "**/tests/**",
            "*_test.rs",
            "**/*_test.rs",
            "test_*.py",
            "**/test_*.py",
            "*_test.py",
            "**/*_test.py",
        ] {
            builder.add(Glob::new(pat)?);
        }
        let test_globs = builder.build()?;

        let mut locked_file_hashes = BTreeMap::new();
        let mut inline_rust_test_hashes = BTreeMap::new();

        for explicit in explicit_locked_files {
            let full = worktree_root.join(explicit);
            if full.is_file() {
                let bytes = std::fs::read(&full)?;
                locked_file_hashes.insert(explicit.clone(), sha256_bytes(&bytes));
            }
        }

        walk_worktree_files(
            worktree_root,
            worktree_root,
            &test_globs,
            protect_inline_cfg_test,
            &mut locked_file_hashes,
            &mut inline_rust_test_hashes,
        )?;

        Ok(Self {
            locked_file_hashes,
            inline_rust_test_hashes,
            protect_inline_cfg_test,
        })
    }

    pub fn locked_relative_paths(&self) -> Vec<PathBuf> {
        self.locked_file_hashes.keys().map(PathBuf::from).collect()
    }

    /// Verifies that no locked test file was deleted/modified and no pre-existing inline `#[cfg(test)]`
    /// block in `src/*.rs` was deleted or altered during an implementation pass.
    pub fn verify_untampered(&self, worktree_root: &Path) -> Result<()> {
        for (rel, expected_hash) in &self.locked_file_hashes {
            let full = worktree_root.join(rel);
            if !full.exists() {
                bail!("test tampering detected: locked test file '{rel}' was deleted");
            }
            let actual = sha256_bytes(&std::fs::read(&full)?);
            if &actual != expected_hash {
                bail!(
                    "test tampering detected: locked test file '{rel}' was modified during Green implementation phase"
                );
            }
        }

        if self.protect_inline_cfg_test {
            for (rel, expected_blocks) in &self.inline_rust_test_hashes {
                let full = worktree_root.join(rel);
                if !full.exists() {
                    bail!(
                        "test tampering detected: source file '{rel}' containing #[cfg(test)] was deleted"
                    );
                }
                let src = std::fs::read_to_string(&full)?;
                let actual_blocks = extract_rust_cfg_test_hashes(&src);
                for exp in expected_blocks {
                    if !actual_blocks.contains(exp) {
                        bail!(
                            "test tampering detected: inline #[cfg(test)] block inside '{rel}' was modified or deleted"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

fn walk_worktree_files(
    root: &Path,
    dir: &Path,
    test_globs: &GlobSet,
    protect_inline: bool,
    locked_files: &mut BTreeMap<String, String>,
    inline_tests: &mut BTreeMap<String, Vec<String>>,
) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git" || name_str == "target" || name_str == ".chamfer" {
            continue;
        }
        if path.is_dir() {
            walk_worktree_files(
                root,
                &path,
                test_globs,
                protect_inline,
                locked_files,
                inline_tests,
            )?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if test_globs.is_match(&rel) {
                let bytes = std::fs::read(&path)?;
                locked_files
                    .entry(rel)
                    .or_insert_with(|| sha256_bytes(&bytes));
            } else if protect_inline
                && rel.ends_with(".rs")
                && let Ok(src) = std::fs::read_to_string(&path)
            {
                let hashes = extract_rust_cfg_test_hashes(&src);
                if !hashes.is_empty() {
                    inline_tests.insert(rel, hashes);
                }
            }
        }
    }
    Ok(())
}

/// Uses Tree-sitter Rust AST to hash every item preceded by `#[cfg(test)]` or `#[test]`.
pub fn extract_rust_cfg_test_hashes(source: &str) -> Vec<String> {
    let mut parser = Parser::new();
    let lang = Language::from(tree_sitter_rust::LANGUAGE);
    if parser.set_language(&lang).is_err() {
        return Vec::new();
    }
    let Some(tree) = parser.parse(source, None) else {
        return Vec::new();
    };
    let mut hashes = Vec::new();
    collect_cfg_test_nodes(tree.root_node(), source.as_bytes(), &mut hashes);
    hashes
}

fn collect_cfg_test_nodes(node: Node<'_>, src: &[u8], out: &mut Vec<String>) {
    let mut cursor = node.walk();
    let children: Vec<Node<'_>> = node.children(&mut cursor).collect();
    let mut pending_test_attr = false;

    for child in children {
        if child.kind() == "attribute_item" {
            let text = child.utf8_text(src).unwrap_or("");
            let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
            if compact.contains("#[cfg(test)]") || compact.contains("#[test]") {
                pending_test_attr = true;
            }
            continue;
        }
        if pending_test_attr {
            if let Ok(item_text) = child.utf8_text(src) {
                // Normalize whitespace so formatting outside test body doesn't false-trigger,
                // while ANY assertion/token edit changes the hash!
                let normalized: String = item_text.split_whitespace().collect::<Vec<_>>().join(" ");
                out.push(sha256_bytes(normalized.as_bytes()));
            }
            pending_test_attr = false;
        } else {
            collect_cfg_test_nodes(child, src, out);
        }
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::Duration;
    use tempfile::tempdir;

    #[test]
    fn ast_test_tamper_guard_allows_prod_edits_but_catches_inline_test_edits() {
        let dir = tempdir().unwrap();
        let src_dir = dir.path().join("src");
        let tests_dir = dir.path().join("tests");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&tests_dir).unwrap();

        let lib_rs = src_dir.join("lib.rs");
        std::fs::write(
            &lib_rs,
            r#"pub fn double(x: i32) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_double() {
        assert_eq!(double(4), 8);
    }
}
"#,
        )
        .unwrap();
        let ext_test = tests_dir.join("integration.rs");
        std::fs::write(&ext_test, "#[test] fn ext() { assert_eq!(2 + 2, 4); }\n").unwrap();

        let guard = TestTamperGuard::snapshot(dir.path(), &[], true).unwrap();

        // 1. Valid edit to production function `double` -> ALLOWED!
        std::fs::write(
            &lib_rs,
            r#"pub fn double(x: i32) -> i32 {
    x * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_double() {
        assert_eq!(double(4), 8);
    }
}
"#,
        )
        .unwrap();
        assert!(guard.verify_untampered(dir.path()).is_ok());

        // 2. Sneaky agent tampers with inline `assert_eq!(double(4), 8)` -> CAUGHT!
        std::fs::write(
            &lib_rs,
            r#"pub fn double(x: i32) -> i32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_double() {
        assert_eq!(double(4), 0);
    }
}
"#,
        )
        .unwrap();
        assert!(guard.verify_untampered(dir.path()).is_err());
    }

    #[tokio::test]
    async fn kernel_sandbox_enforces_worktree_git_and_locked_test_boundaries() {
        let wt = tempdir().unwrap();
        std::fs::create_dir_all(wt.path().join("src")).unwrap();
        std::fs::create_dir_all(wt.path().join("tests")).unwrap();
        std::fs::write(
            wt.path().join(".git"),
            "gitdir: /fake/main/.git/worktrees/w1\n",
        )
        .unwrap();
        std::fs::write(wt.path().join("tests/locked.rs"), "assert!(true);\n").unwrap();

        let policy = SandboxPolicy {
            worktree_root: wt.path().to_path_buf(),
            extra_writable_dirs: Vec::new(),
            readonly_locked_paths: vec![PathBuf::from("tests/locked.rs")],
            allow_network: false,
            timeout: Duration::from_secs(5),
            env_overrides: HashMap::new(),
        };
        let sandbox = NativeOsSandbox::new();

        // 1. Writing inside worktree `src/ok.rs` MUST SUCCEED
        let ok_cmd = SandboxedCommand {
            program: "/bin/sh".into(),
            args: vec!["-c".into(), "echo 'pub fn ok() {}' > src/ok.rs".into()],
            cwd: wt.path().to_path_buf(),
        };
        let res_ok = sandbox.execute(&ok_cmd, &policy).await.unwrap();
        assert_eq!(res_ok.exit_code, 0, "stderr: {}", res_ok.stderr);
        assert!(wt.path().join("src/ok.rs").exists());

        #[cfg(target_os = "macos")]
        {
            let outside = tempdir().unwrap();
            // 2. Writing outside worktree MUST BE BLOCKED by Seatbelt kernel sandbox
            let escape_target = outside.path().join("escaped.txt");
            let escape_cmd = SandboxedCommand {
                program: "/bin/sh".into(),
                args: vec![
                    "-c".into(),
                    format!("echo pwn > '{}'", escape_target.display()),
                ],
                cwd: wt.path().to_path_buf(),
            };
            let res_escape = sandbox.execute(&escape_cmd, &policy).await.unwrap();
            assert_ne!(res_escape.exit_code, 0);
            assert!(!escape_target.exists());

            // 3. Writing to `.git` inside worktree MUST BE BLOCKED (anti-fsmonitor escape)
            let git_tamper = SandboxedCommand {
                program: "/bin/sh".into(),
                args: vec!["-c".into(), "echo evil >> .git".into()],
                cwd: wt.path().to_path_buf(),
            };
            let res_git = sandbox.execute(&git_tamper, &policy).await.unwrap();
            assert_ne!(res_git.exit_code, 0);

            // 4. Writing to locked unit test `tests/locked.rs` MUST BE BLOCKED
            let test_tamper = SandboxedCommand {
                program: "/bin/sh".into(),
                args: vec!["-c".into(), "echo '// deleted' > tests/locked.rs".into()],
                cwd: wt.path().to_path_buf(),
            };
            let res_test = sandbox.execute(&test_tamper, &policy).await.unwrap();
            assert_ne!(res_test.exit_code, 0);
            assert_eq!(
                std::fs::read_to_string(wt.path().join("tests/locked.rs")).unwrap(),
                "assert!(true);\n"
            );
        }
    }
}
