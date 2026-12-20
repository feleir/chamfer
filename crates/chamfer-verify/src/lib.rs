use anyhow::Result;
use chamfer_core::{
    SandboxBackend, SandboxPolicy, SandboxedCommand, SpecContract, VerificationSummary,
};
use chamfer_sandbox::TestTamperGuard;
use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Maximum characters emitted by test/compiler distillation (~140 tokens max!) to prevent retry context bloat.
pub const MAX_DISTILLED_FAILURE_CHARS: usize = 640;

/// Auto-detects the most compact deterministic test command for a worktree when none is explicitly configured.
pub fn detect_verify_command(worktree_root: &Path) -> Option<String> {
    if worktree_root.join("Cargo.toml").exists() {
        return Some("cargo test --quiet".to_string());
    }
    if worktree_root.join("pyproject.toml").exists()
        || worktree_root.join("pytest.ini").exists()
        || has_python_tests(worktree_root)
    {
        return Some("pytest --tb=short -q -p no:cacheprovider".to_string());
    }
    None
}

fn has_python_tests(root: &Path) -> bool {
    let check_dir = |d: &Path| -> bool {
        std::fs::read_dir(d)
            .ok()
            .map(|entries| {
                entries.flatten().any(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    (n.starts_with("test_") && n.ends_with(".py")) || n.ends_with("_test.py")
                })
            })
            .unwrap_or(false)
    };
    check_dir(root) || check_dir(&root.join("tests"))
}

/// Builds Track-1 (`Red`) prompt: authors Unit Tests directly from `SpecContract` + public signatures
/// WITHOUT seeing implementation bodies (eliminating tautological tests!).
pub fn build_red_test_author_prompt(
    spec: &SpecContract,
    public_signatures_context: &str,
    target_test_file: &str,
) -> String {
    format!(
        "{}\n\
PUBLIC_SIGNATURES_ONLY:\n{}\n\
TASK: Author deterministic unit tests in `{target_test_file}` validating EVERY invariant and edge case in the SPEC above. \
Do NOT edit production implementation files.",
        spec.to_compact_prompt_block(),
        public_signatures_context.trim()
    )
}

/// Builds Track-2 (`Green`) prompt: implements production code to pass kernel-locked Read-Only tests.
pub fn build_green_coder_prompt(
    spec: Option<&SpecContract>,
    user_task: &str,
    locked_tests_excerpt: Option<&str>,
    distilled_failure: Option<&str>,
) -> String {
    let mut out = String::new();
    if let Some(s) = spec {
        out.push_str(&s.to_compact_prompt_block());
        out.push('\n');
    }
    if !user_task.trim().is_empty() {
        out.push_str(&format!("TASK: {}\n", user_task.trim()));
    }
    if let Some(tests) = locked_tests_excerpt
        && !tests.trim().is_empty()
    {
        out.push_str(&format!(
            "LOCKED_READ_ONLY_TESTS (kernel-protected; do NOT edit tests):\n{}\n",
            tests.trim()
        ));
    }
    if let Some(fail) = distilled_failure
        && !fail.trim().is_empty()
    {
        out.push_str(&format!("FAILING_DIAGNOSTICS_TO_FIX:\n{}\n", fail.trim()));
    }
    out
}

/// Executes compiler/unit-test verification inside the OS kernel sandbox while enforcing
/// read-only test file locks and AST `#[cfg(test)]` tamper verification.
pub async fn run_sandboxed_verification(
    sandbox: &dyn SandboxBackend,
    worktree_root: &Path,
    verify_cmd: &str,
    tamper_guard: Option<&TestTamperGuard>,
    shared_build_cache: Option<PathBuf>,
    timeout_secs: u64,
) -> Result<VerificationSummary> {
    if let Some(guard) = tamper_guard
        && let Err(tamper_err) = guard.verify_untampered(worktree_root)
    {
        return Ok(VerificationSummary {
            syntax_ok: true,
            command_executed: Some(verify_cmd.to_string()),
            tests_passed: 0,
            tests_failed: 1,
            distilled_failure: Some(tamper_err.to_string()),
            sandboxed: true,
            sandbox_backend: sandbox.backend_name().to_string(),
        });
    }

    let readonly_locked_paths = tamper_guard
        .map(TestTamperGuard::locked_relative_paths)
        .unwrap_or_default();

    let mut env_overrides = HashMap::new();
    env_overrides.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
    env_overrides.insert("CARGO_TERM_COLOR".into(), "never".into());

    let mut extra_writable_dirs = Vec::new();
    if let Some(cache_dir) = shared_build_cache {
        std::fs::create_dir_all(&cache_dir)?;
        env_overrides.insert(
            "CARGO_TARGET_DIR".into(),
            cache_dir.to_string_lossy().into_owned(),
        );
        extra_writable_dirs.push(cache_dir);
    }
    // Allow Cargo read/lock access to ~/.cargo registry cache if present when compiling Rust crates offline
    if verify_cmd.contains("cargo ")
        && let Ok(home) = std::env::var("HOME")
    {
        let cargo_dir = PathBuf::from(home).join(".cargo");
        if cargo_dir.exists() {
            extra_writable_dirs.push(cargo_dir);
        }
    }

    let policy = SandboxPolicy {
        worktree_root: worktree_root.to_path_buf(),
        extra_writable_dirs,
        readonly_locked_paths,
        allow_network: false,
        timeout: Duration::from_secs(timeout_secs),
        env_overrides,
    };

    let cmd = SandboxedCommand {
        program: "/bin/sh".into(),
        args: vec!["-c".into(), verify_cmd.to_string()],
        cwd: worktree_root.to_path_buf(),
    };

    let out = sandbox.execute(&cmd, &policy).await?;
    let combined = format!("{}\n{}", out.stdout, out.stderr);
    let (passed, failed, distilled) =
        distill_verification_output_in_worktree(&combined, out.exit_code, Some(worktree_root));

    Ok(VerificationSummary {
        syntax_ok: true,
        command_executed: Some(verify_cmd.to_string()),
        tests_passed: passed,
        tests_failed: if out.exit_code != 0 && failed == 0 {
            1
        } else {
            failed
        },
        distilled_failure: if out.exit_code == 0 {
            None
        } else {
            Some(distilled)
        },
        sandboxed: true,
        sandbox_backend: out.backend_used,
    })
}

/// Compresses 10,000+ character `cargo test` / `rustc` / `pytest` logs into ~60-160 tokens of
/// high-signal failure spans, `rustc` `help:` suggestions, assertion left/right values, and panicking test inputs!
pub fn distill_verification_output(raw: &str, exit_code: i32) -> (u32, u32, String) {
    distill_verification_output_in_worktree(raw, exit_code, None)
}

pub fn distill_verification_output_in_worktree(
    raw: &str,
    exit_code: i32,
    worktree_root: Option<&Path>,
) -> (u32, u32, String) {
    let (mut passed, mut failed) = parse_test_counts(raw);
    if exit_code == 0 && failed == 0 {
        if passed == 0 && !raw.trim().is_empty() {
            passed = 1;
        }
        return (passed, 0, String::new());
    }

    let mut salient_lines: Vec<String> = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Rust compiler error headers, primary file:line:col locations, AND actionable `help:`/`note: expected` hints!
        if trimmed.starts_with("error[E")
            || trimmed.starts_with("error:")
            || trimmed.starts_with("--> ")
            || trimmed.starts_with("help:")
            || trimmed.starts_with("= help:")
            || trimmed.starts_with("note: expected")
            || trimmed.starts_with("= note: expected")
        {
            salient_lines.push(trimmed.to_string());
            if trimmed.starts_with("--> ") {
                for offset in 1..=4 {
                    if let Some(next) = lines.get(idx + offset) {
                        let nt = next.trim();
                        if nt.contains('|') && !nt.ends_with('|') {
                            salient_lines.push(nt.to_string());
                        }
                    }
                }
            }
            continue;
        }
        // Rust cargo test panic & assertion diffs (+ inline 4 setup lines from panicking test file on disk!)
        if trimmed.contains("panicked at")
            || trimmed.starts_with("left:")
            || trimmed.starts_with("right:")
            || (trimmed.starts_with("test ") && trimmed.ends_with("... FAILED"))
        {
            salient_lines.push(trimmed.to_string());
            if trimmed.contains("panicked at")
                && let Some(root) = worktree_root
                && let Some(ctx_snippet) = extract_rust_panic_source_context(root, trimmed)
            {
                salient_lines.push(ctx_snippet);
            }
            continue;
        }
        // Python pytest failures & short traceback lines
        if trimmed.starts_with("FAILED ")
            || trimmed.starts_with("E   ")
            || trimmed.starts_with("SyntaxError:")
            || trimmed.starts_with("IndentationError:")
            || (trimmed.contains(".py:") && trimmed.contains(": in "))
        {
            salient_lines.push(trimmed.to_string());
            continue;
        }
    }

    if salient_lines.is_empty() {
        salient_lines = lines
            .into_iter()
            .rev()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(8)
            .map(ToString::to_string)
            .collect();
        salient_lines.reverse();
    }

    let mut joined = salient_lines.join("\n");
    if joined.len() > MAX_DISTILLED_FAILURE_CHARS {
        let mut end = MAX_DISTILLED_FAILURE_CHARS;
        while end > 0 && !joined.is_char_boundary(end) {
            end -= 1;
        }
        joined.truncate(end);
        joined.push_str(" ...[truncated]");
    }
    if exit_code != 0 && failed == 0 {
        failed = 1;
    }
    (passed, failed, joined)
}

fn extract_rust_panic_source_context(worktree_root: &Path, panic_line: &str) -> Option<String> {
    let after = panic_line.split("panicked at ").nth(1)?;
    let loc = after.trim().trim_end_matches(':');
    let mut parts = loc.split(':');
    let rel_file = parts.next()?.trim();
    let line_num: usize = parts.next()?.trim().parse().ok()?;
    if rel_file.contains("..") || Path::new(rel_file).is_absolute() {
        return None;
    }
    let src = std::fs::read_to_string(worktree_root.join(rel_file)).ok()?;
    let src_lines: Vec<&str> = src.lines().collect();
    if line_num == 0 || line_num > src_lines.len() {
        return None;
    }
    let start = line_num.saturating_sub(5);
    let snippet: Vec<String> = src_lines[start..line_num]
        .iter()
        .enumerate()
        .map(|(i, l)| format!("  L{}: {}", start + i + 1, l.trim()))
        .collect();
    Some(snippet.join("\n"))
}

/// Parses `cargo check --tests --message-format=json` output, extracting primary error spans and
/// exact `rustc` `suggested_replacement` fix hints (`<= MAX_DISTILLED_FAILURE_CHARS`).
pub fn distill_rustc_json_diagnostics(json_lines: &str) -> (usize, String) {
    let mut err_count = 0usize;
    let mut out = Vec::new();
    for line in json_lines.lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if val.get("reason").and_then(|v| v.as_str()) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else {
            continue;
        };
        if msg.get("level").and_then(|v| v.as_str()) != Some("error") {
            continue;
        }
        err_count += 1;
        let code = msg
            .get("code")
            .and_then(|c| c.get("code"))
            .and_then(|c| c.as_str())
            .unwrap_or("rustc");
        let text = msg.get("message").and_then(|m| m.as_str()).unwrap_or("");
        let primary_loc = msg
            .get("spans")
            .and_then(|s| s.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find(|sp| sp.get("is_primary").and_then(|b| b.as_bool()) == Some(true))
                    .or_else(|| arr.first())
            })
            .map(|sp| {
                let f = sp.get("file_name").and_then(|v| v.as_str()).unwrap_or("?");
                let l = sp.get("line_start").and_then(|v| v.as_u64()).unwrap_or(0);
                format!("{f}:{l}")
            })
            .unwrap_or_default();
        out.push(format!("error[{code}] ({primary_loc}): {text}"));

        if let Some(children) = msg.get("children").and_then(|c| c.as_array()) {
            for ch in children {
                let cmsg = ch.get("message").and_then(|m| m.as_str()).unwrap_or("");
                let repl = ch
                    .get("spans")
                    .and_then(|s| s.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|sp| sp.get("suggested_replacement"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !repl.trim().is_empty() {
                    out.push(format!("  help: {cmsg} -> `{}`", repl.trim()));
                } else if cmsg.contains("FnMut")
                    || cmsg.contains("borrow")
                    || cmsg.contains("mut")
                    || cmsg.contains("import")
                {
                    out.push(format!("  help: {cmsg}"));
                }
            }
        }
        if out.len() >= 10 {
            break;
        }
    }
    let mut joined = out.join("\n");
    if joined.len() > MAX_DISTILLED_FAILURE_CHARS {
        let mut end = MAX_DISTILLED_FAILURE_CHARS;
        while end > 0 && !joined.is_char_boundary(end) {
            end -= 1;
        }
        joined.truncate(end);
    }
    (err_count, joined)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReproValidationStatus {
    /// Failed with AssertionError / panic on unmodified HEAD — valid falsifiable bug oracle!
    VerifiedRedOnHead {
        rel_path: String,
        run_cmd: String,
        head_failure_distilled: String,
    },
    /// Passed on unmodified HEAD or failed due to broken test syntax/imports.
    Discarded { reason: String },
}

/// Validates a synthesized reproducer test on unmodified `HEAD` inside the OS kernel sandbox (`allow_network: false`).
/// Guarantees an invalid/hallucinated reproducer test can NEVER veto a valid code patch!
pub async fn validate_reproducer_on_head(
    sandbox: &dyn SandboxBackend,
    worktree_root: &Path,
    repro_rel_path: &str,
    repro_source: &str,
    issue_mentions_import_error: bool,
    verify_cmd_hint: Option<&str>,
    shared_build_cache: Option<PathBuf>,
) -> Result<ReproValidationStatus> {
    let full_path = worktree_root.join(repro_rel_path);
    if let Some(parent) = full_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&full_path, repro_source)?;

    let is_rust = repro_rel_path.ends_with(".rs");
    let run_cmd = if is_rust {
        let stem = Path::new(repro_rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chamfer_repro_test");
        format!("cargo test --test {stem} --quiet")
    } else {
        let py_bin = verify_cmd_hint
            .and_then(extract_python_interpreter_from_cmd)
            .unwrap_or_else(|| "python3".into());
        let has_pytest_fn =
            repro_source.contains("def test_") || repro_source.contains("unittest.TestCase");
        if has_pytest_fn {
            format!(
                "PYTHONPATH=. {py_bin} -m pytest --tb=short -q -p no:cacheprovider {repro_rel_path}"
            )
        } else {
            format!("PYTHONPATH=. {py_bin} {repro_rel_path}")
        }
    };

    let ver = run_sandboxed_verification(
        sandbox,
        worktree_root,
        &run_cmd,
        None,
        shared_build_cache,
        25,
    )
    .await;
    let _ = std::fs::remove_file(&full_path);
    let ver = ver?;

    if ver.tests_failed == 0 && ver.distilled_failure.is_none() {
        return Ok(ReproValidationStatus::Discarded {
            reason: "passed on unmodified HEAD (does not reproduce bug)".into(),
        });
    }
    let diag = ver.distilled_failure.unwrap_or_default();
    let broken_setup = diag.contains("SyntaxError")
        || diag.contains("IndentationError")
        || diag.contains("error[E")
        || diag.contains("could not compile")
        || (!issue_mentions_import_error
            && (diag.contains("ImportError") || diag.contains("ModuleNotFoundError")));
    if broken_setup {
        return Ok(ReproValidationStatus::Discarded {
            reason: format!("broken reproducer setup/compile: {diag}"),
        });
    }

    Ok(ReproValidationStatus::VerifiedRedOnHead {
        rel_path: repro_rel_path.to_string(),
        run_cmd,
        head_failure_distilled: diag,
    })
}

fn extract_python_interpreter_from_cmd(cmd: &str) -> Option<String> {
    for tok in cmd.split_whitespace() {
        let clean = tok.trim_matches(['\'', '"']);
        if clean.contains('=') && !clean.starts_with('/') {
            continue;
        }
        if clean.ends_with("/python")
            || clean.ends_with("/python3")
            || clean == "python3"
            || clean == "python"
        {
            return Some(format!("'{clean}'"));
        }
        if clean.ends_with("/pytest") {
            let py = Path::new(clean).parent()?.join("python");
            if py.is_file() {
                return Some(format!("'{}'", py.display()));
            }
        }
    }
    None
}

/// Clones `base_target_dir` into `slot_target_dir` using instant APFS Copy-on-Write (`cp -cR`) on macOS
/// so concurrent sandboxed Rust builds never block on Cargo's `.cargo-lock`!
pub fn prepare_cargo_target_slot(base_target_dir: &Path, slot_id: u8) -> PathBuf {
    if slot_id == 0 {
        return base_target_dir.to_path_buf();
    }
    let Some(parent) = base_target_dir.parent() else {
        return base_target_dir.to_path_buf();
    };
    let slot_dir = parent.join(format!("cargo-slot-{slot_id}"));
    if slot_dir.exists() {
        return slot_dir;
    }
    #[cfg(target_os = "macos")]
    if base_target_dir.is_dir() {
        let _ = std::process::Command::new("cp")
            .args([
                "-cR",
                &base_target_dir.to_string_lossy(),
                &slot_dir.to_string_lossy(),
            ])
            .status();
        if slot_dir.is_dir() {
            return slot_dir;
        }
    }
    let _ = std::fs::create_dir_all(&slot_dir);
    slot_dir
}

fn parse_test_counts(raw: &str) -> (u32, u32) {
    // Rust libtest: `test result: FAILED. 3 passed; 2 failed;`
    if let Ok(re_rust) = Regex::new(r"test result: \w+\.\s*(\d+)\s+passed;\s*(\d+)\s+failed") {
        let mut total_p = 0u32;
        let mut total_f = 0u32;
        let mut matched = false;
        for cap in re_rust.captures_iter(raw) {
            matched = true;
            total_p += cap[1].parse::<u32>().unwrap_or(0);
            total_f += cap[2].parse::<u32>().unwrap_or(0);
        }
        if matched {
            return (total_p, total_f);
        }
    }

    // Pytest: `1 failed, 4 passed in 0.12s` or `5 passed in 0.03s`
    let passed = Regex::new(r"(\d+)\s+passed")
        .ok()
        .and_then(|re| re.captures(raw))
        .and_then(|c| c[1].parse::<u32>().ok())
        .unwrap_or(0);
    let failed = Regex::new(r"(\d+)\s+(?:failed|error|errors)")
        .ok()
        .and_then(|re| re.captures(raw))
        .and_then(|c| c[1].parse::<u32>().ok())
        .unwrap_or(0);

    (passed, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distills_verbose_cargo_test_failure_by_over_90_percent() {
        let mut noisy = String::new();
        for i in 0..80 {
            noisy.push_str(&format!("   Compiling dep_{i} v0.1.0\n"));
        }
        for i in 0..50 {
            noisy.push_str(&format!("test module::test_ok_{i} ... ok\n"));
        }
        noisy.push_str(
            r#"test math::test_add ... FAILED

failures:

---- math::test_add stdout ----
thread 'math::test_add' panicked at src/math.rs:14:9:
assertion `left == right` failed
  left: 3
 right: 4
note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace

test result: FAILED. 50 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
"#,
        );

        let (passed, failed, distilled) = distill_verification_output(&noisy, 101);
        assert_eq!(passed, 50);
        assert_eq!(failed, 1);
        assert!(distilled.len() < noisy.len() / 10);
        assert!(distilled.contains("src/math.rs:14:9"));
        assert!(distilled.contains("left: 3"));
        assert!(distilled.contains("right: 4"));
        assert!(!distilled.contains("Compiling dep_"));
    }

    #[test]
    fn distills_pytest_short_traceback_cleanly() {
        let pytest_out = r#"============================= test session starts ==============================
platform darwin -- Python 3.9.6, pytest-7.4.0
collected 4 items

tests/test_calc.py ...F                                                  [100%]

=================================== FAILURES ===================================
_________________________________ test_divide __________________________________
tests/test_calc.py:22: in test_divide
    assert divide(10, 2) == 5
E   AssertionError: assert 4 == 5
E    +  where 4 = divide(10, 2)
=========================== short test summary info ============================
FAILED tests/test_calc.py::test_divide - AssertionError: assert 4 == 5
1 failed, 3 passed in 0.04s
"#;
        let (passed, failed, distilled) = distill_verification_output(pytest_out, 1);
        assert_eq!(passed, 3);
        assert_eq!(failed, 1);
        assert!(distilled.contains("tests/test_calc.py:22: in test_divide"));
        assert!(distilled.contains("E   AssertionError: assert 4 == 5"));
        assert!(!distilled.contains("test session starts"));
    }
}
