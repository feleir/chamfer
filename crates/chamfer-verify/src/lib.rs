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
    let (passed, failed, distilled) = distill_verification_output(&combined, out.exit_code);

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

/// Compresses 10,000+ character `cargo test` / `rustc` / `pytest` logs into ~60-140 tokens of
/// high-signal failure spans, assertion left/right values, and exact line numbers!
pub fn distill_verification_output(raw: &str, exit_code: i32) -> (u32, u32, String) {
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
        // Rust compiler error headers & primary file:line:col locations
        if trimmed.starts_with("error[E")
            || trimmed.starts_with("error:")
            || trimmed.starts_with("--> ")
        {
            salient_lines.push(trimmed.to_string());
            if trimmed.starts_with("--> ")
                && let Some(next) = lines.get(idx + 2)
                && next.contains('|')
            {
                salient_lines.push(next.trim().to_string());
            }
            continue;
        }
        // Rust cargo test panic & assertion diffs
        if trimmed.contains("panicked at")
            || trimmed.starts_with("left:")
            || trimmed.starts_with("right:")
            || (trimmed.starts_with("test ") && trimmed.ends_with("... FAILED"))
        {
            salient_lines.push(trimmed.to_string());
            continue;
        }
        // Python pytest failures & short traceback lines
        if trimmed.starts_with("FAILED ")
            || trimmed.starts_with("E   ")
            || trimmed.starts_with("SyntaxError:")
            || trimmed.starts_with(" IndentationError:")
            || (trimmed.contains(".py:") && trimmed.contains(": in "))
        {
            salient_lines.push(trimmed.to_string());
            continue;
        }
    }

    if salient_lines.is_empty() {
        // Fallback: take last 8 non-empty lines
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
        joined.truncate(MAX_DISTILLED_FAILURE_CHARS);
        joined.push_str(" ...[truncated]");
    }
    if exit_code != 0 && failed == 0 {
        failed = 1;
    }
    (passed, failed, joined)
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
