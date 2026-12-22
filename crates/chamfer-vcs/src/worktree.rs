use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use similar::TextDiff;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorktreeHandle {
    pub session_id: String,
    pub agent_id: String,
    pub branch: String,
    pub path: PathBuf,
    pub base_commit: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorktreeDiff {
    pub changed_files: Vec<String>,
    pub unified_diff: String,
}

#[derive(Debug, Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
    worktrees_base: PathBuf,
}

impl WorktreeManager {
    /// Discovers the Git repository root via pure-Rust `gix` and sets up `.chamfer/worktrees`.
    pub fn discover(start_dir: &Path, custom_base: Option<PathBuf>) -> Result<Self> {
        let repo = gix::discover(start_dir)
            .with_context(|| format!("not inside a Git repository: {}", start_dir.display()))?;
        let work_dir = repo
            .workdir()
            .context("bare Git repositories are not supported for worktree execution")?
            .to_path_buf();
        let repo_root = std::fs::canonicalize(&work_dir).unwrap_or(work_dir);
        let worktrees_base =
            custom_base.unwrap_or_else(|| repo_root.join(".chamfer").join("worktrees"));

        let mgr = Self {
            repo_root,
            worktrees_base,
        };
        mgr.ensure_chamfer_excluded()?;
        Ok(mgr)
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn worktrees_base(&self) -> &Path {
        &self.worktrees_base
    }

    /// Reads HEAD commit SHA via pure-Rust `gix` (falls back to `git rev-parse` if unborn).
    pub fn head_commit_sha(&self) -> Result<String> {
        if let Ok(repo) = gix::open(&self.repo_root)
            && let Ok(mut head) = repo.head()
            && let Ok(Some(id)) = head.try_peel_to_id()
        {
            return Ok(id.to_string());
        }
        let out = run_git(&self.repo_root, &["rev-parse", "HEAD"])?;
        Ok(out.trim().to_string())
    }

    pub fn current_branch(&self) -> Result<String> {
        if let Ok(repo) = gix::open(&self.repo_root)
            && let Ok(head) = repo.head()
            && let Some(name) = head.referent_name()
        {
            return Ok(name.shorten().to_string());
        }
        let out = run_git(&self.repo_root, &["rev-parse", "--abbrev-ref", "HEAD"])?;
        Ok(out.trim().to_string())
    }

    /// Ensures ephemeral runtime folders under `.chamfer/` are listed in `.git/info/exclude`
    /// while leaving `.chamfer/specs/` and `.chamfer/pricing.toml` trackable in version control.
    pub fn ensure_chamfer_excluded(&self) -> Result<()> {
        let git_dir = self.repo_root.join(".git");
        if git_dir.is_dir() {
            let info_dir = git_dir.join("info");
            std::fs::create_dir_all(&info_dir)?;
            let exclude = info_dir.join("exclude");
            let existing = std::fs::read_to_string(&exclude).unwrap_or_default();
            if !existing.contains(".chamfer/worktrees/") {
                let mut updated = existing;
                if !updated.is_empty() && !updated.ends_with('\n') {
                    updated.push('\n');
                }
                updated.push_str(
                    ".chamfer/worktrees/\n.chamfer/ledger/\n.chamfer/run/\n.chamfer/dream-sandbox/\n.chamfer/cache/\n.chamfer_sandbox_tmp/\n",
                );
                std::fs::write(&exclude, updated)?;
            }
        }
        Ok(())
    }

    /// Creates an isolated Git worktree directory and branch `chamfer/<session>/<agent>`.
    pub fn create_worktree(
        &self,
        session_id: &str,
        agent_id: &str,
        base_ref: Option<&str>,
    ) -> Result<WorktreeHandle> {
        self.open_or_create_worktree(session_id, agent_id, base_ref, false)
    }

    /// Opens an existing agent worktree if `reuse_existing` is true (so interactive follow-up prompts
    /// sent to a selected task window build on top of its prior edits), or creates a fresh worktree.
    pub fn open_or_create_worktree(
        &self,
        session_id: &str,
        agent_id: &str,
        base_ref: Option<&str>,
        reuse_existing: bool,
    ) -> Result<WorktreeHandle> {
        let base_commit = match base_ref {
            Some(r) => run_git(&self.repo_root, &["rev-parse", r])?
                .trim()
                .to_string(),
            None => self.head_commit_sha()?,
        };
        let safe_agent = sanitize_segment(agent_id);
        let safe_session = sanitize_segment(session_id);
        let branch = format!("chamfer/{safe_session}/{safe_agent}");
        let wt_path = self.worktrees_base.join(&safe_session).join(&safe_agent);

        if reuse_existing && wt_path.join(".git").exists() {
            return Ok(WorktreeHandle {
                session_id: safe_session,
                agent_id: safe_agent,
                branch,
                path: std::fs::canonicalize(&wt_path).unwrap_or(wt_path),
                base_commit,
            });
        }

        if wt_path.exists() {
            let _ = run_git(
                &self.repo_root,
                &["worktree", "remove", "--force", &wt_path.to_string_lossy()],
            );
            let _ = std::fs::remove_dir_all(&wt_path);
        }
        if let Some(parent) = wt_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        run_git(
            &self.repo_root,
            &[
                "worktree",
                "add",
                "-B",
                &branch,
                &wt_path.to_string_lossy(),
                &base_commit,
            ],
        )?;
        // Overlay any uncommitted modified or untracked files from `repo_root` so follow-up turns
        // and dirty local working folders always edit the developer's live on-disk files!
        if base_ref.is_none() {
            let _ = self.sync_dirty_working_tree_into(&wt_path);
        }

        Ok(WorktreeHandle {
            session_id: safe_session,
            agent_id: safe_agent,
            branch,
            path: std::fs::canonicalize(&wt_path).unwrap_or(wt_path),
            base_commit,
        })
    }

    /// Computes unified diff and modified file list against `base_commit` (including committed branch edits & untracked files).
    pub fn diff_worktree(&self, handle: &WorktreeHandle) -> Result<WorktreeDiff> {
        let effective_base = if handle.base_commit.trim().is_empty()
            || handle.base_commit.trim().eq_ignore_ascii_case("HEAD")
        {
            self.head_commit_sha()
                .unwrap_or_else(|_| handle.base_commit.clone())
        } else {
            handle.base_commit.clone()
        };
        let status_out = run_git(&handle.path, &["status", "--porcelain", "-uall"])?;
        let committed_names =
            run_git(&handle.path, &["diff", "--name-only", &effective_base]).unwrap_or_default();
        let mut changed_files = Vec::new();
        for name in committed_names.lines() {
            let trimmed = name.trim();
            if !trimmed.is_empty()
                && !is_ephemeral_runtime_artifact(trimmed)
                && !changed_files.contains(&trimmed.to_string())
            {
                changed_files.push(trimmed.to_string());
            }
        }
        let mut unified_diff = run_git(&handle.path, &["diff", &effective_base])?;

        for line in status_out.lines() {
            let (Some(code), Some(rest)) = (line.get(..2), line.get(3..)) else {
                continue;
            };
            let rel_path = rest.trim().to_string();
            if is_ephemeral_runtime_artifact(&rel_path) {
                continue;
            }
            if !changed_files.contains(&rel_path) {
                changed_files.push(rel_path.clone());
            }
            // Append unified diff for brand-new untracked files
            if code == "??" {
                let full = handle.path.join(&rel_path);
                if full.is_file()
                    && let Ok(content) = std::fs::read_to_string(&full)
                {
                    let d = TextDiff::from_lines("", &content)
                        .unified_diff()
                        .context_radius(3)
                        .header("/dev/null", &format!("b/{rel_path}"))
                        .to_string();
                    unified_diff.push_str(&d);
                }
            }
        }
        changed_files.sort();
        Ok(WorktreeDiff {
            changed_files,
            unified_diff,
        })
    }

    /// Lists current untracked relative file paths inside a worktree so post-verification cleanup
    /// can remove ephemeral database/cache files generated by test runners (`pytest`, `cargo test`, `runtests.py`).
    pub fn list_untracked_files(&self, handle: &WorktreeHandle) -> Vec<String> {
        let Ok(status_out) = run_git(&handle.path, &["status", "--porcelain", "-uall"]) else {
            return Vec::new();
        };
        status_out
            .lines()
            .filter_map(|line| {
                if line.get(..2) == Some("??")
                    && let Some(rest) = line.get(3..)
                {
                    Some(rest.trim().to_string())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Executed strictly by the trusted Coordinator outside the sandbox to snapshot validated edits.
    pub fn commit_worktree_snapshot(
        &self,
        handle: &WorktreeHandle,
        message: &str,
    ) -> Result<Option<String>> {
        run_git(&handle.path, &["add", "-A"])?;
        let status = run_git(&handle.path, &["status", "--porcelain"])?;
        if status.trim().is_empty() {
            return Ok(None);
        }
        run_git(
            &handle.path,
            &[
                "-c",
                "user.name=Chamfer Coordinator",
                "-c",
                "user.email=chamfer@local",
                "commit",
                "-m",
                message,
            ],
        )?;
        let sha = run_git(&handle.path, &["rev-parse", "HEAD"])?
            .trim()
            .to_string();
        Ok(Some(sha))
    }

    /// Copies verified file changes from a worktree onto the primary repository working directory.
    pub fn apply_worktree_to_repo(&self, handle: &WorktreeHandle) -> Result<Vec<String>> {
        let (applied, _) = self.apply_worktree_with_backup(handle)?;
        Ok(applied)
    }

    /// Applies verified worktree changes onto the primary repository while returning exact pre-apply
    /// file snapshots (`None` if the file did not previously exist) so `/undo` or `[u]` can revert cleanly.
    #[allow(clippy::type_complexity)]
    pub fn apply_worktree_with_backup(
        &self,
        handle: &WorktreeHandle,
    ) -> Result<(Vec<String>, Vec<(String, Option<Vec<u8>>)>)> {
        let diff = self.diff_worktree(handle)?;
        let mut applied = Vec::new();
        let mut backups = Vec::new();
        for rel in &diff.changed_files {
            let src = handle.path.join(rel);
            let dst = self.repo_root.join(rel);
            let prev_bytes = if dst.is_file() {
                std::fs::read(&dst).ok()
            } else {
                None
            };
            if src.exists() {
                backups.push((rel.clone(), prev_bytes));
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(&src, &dst)?;
                applied.push(rel.clone());
            } else if dst.exists() {
                backups.push((rel.clone(), prev_bytes));
                std::fs::remove_file(&dst)?;
                applied.push(rel.clone());
            }
        }
        Ok((applied, backups))
    }

    /// Applies verified changes from `wt_path` onto `self.repo_root` combining `explicit_files`
    /// (`receipt.files_changed`) with `diff_worktree`, ensuring committed worktree snapshots
    /// and reused interactive worktree turns always update the user's working files reliably.
    #[allow(clippy::type_complexity)]
    pub fn apply_files_from_worktree_path_with_backup(
        &self,
        wt_path: &Path,
        explicit_files: &[String],
        base_commit_hint: Option<&str>,
    ) -> Result<(Vec<String>, Vec<(String, Option<Vec<u8>>)>)> {
        let base = base_commit_hint
            .filter(|b| !b.trim().is_empty() && !b.trim().eq_ignore_ascii_case("HEAD"))
            .map(str::to_string)
            .or_else(|| self.head_commit_sha().ok())
            .unwrap_or_else(|| "HEAD".into());
        let probe = WorktreeHandle {
            session_id: String::new(),
            agent_id: String::new(),
            branch: String::new(),
            path: wt_path.to_path_buf(),
            base_commit: base,
        };
        let mut candidates: Vec<String> = explicit_files
            .iter()
            .filter(|f| !f.trim().is_empty() && !is_ephemeral_runtime_artifact(f))
            .cloned()
            .collect();
        if let Ok(diff) = self.diff_worktree(&probe) {
            for f in diff.changed_files {
                if !candidates.contains(&f) {
                    candidates.push(f);
                }
            }
        }
        candidates.sort();

        let mut applied = Vec::new();
        let mut backups = Vec::new();
        for rel in &candidates {
            if rel.contains("..") || Path::new(rel).is_absolute() {
                continue;
            }
            let src = wt_path.join(rel);
            let dst = self.repo_root.join(rel);
            let prev_bytes = if dst.is_file() {
                std::fs::read(&dst).ok()
            } else {
                None
            };
            if src.is_file() {
                let new_bytes = std::fs::read(&src)?;
                if prev_bytes.as_deref() == Some(new_bytes.as_slice()) {
                    continue;
                }
                backups.push((rel.clone(), prev_bytes));
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&dst, &new_bytes)?;
                applied.push(rel.clone());
            } else if dst.is_file() {
                backups.push((rel.clone(), prev_bytes));
                std::fs::remove_file(&dst)?;
                applied.push(rel.clone());
            }
        }
        Ok((applied, backups))
    }

    fn sync_dirty_working_tree_into(&self, wt_path: &Path) -> Result<()> {
        let status_out = run_git(&self.repo_root, &["status", "--porcelain", "-uall"])?;
        for line in status_out.lines() {
            let (Some(code), Some(rest)) = (line.get(..2), line.get(3..)) else {
                continue;
            };
            let raw_rel = rest.split(" -> ").last().unwrap_or(rest).trim();
            let unquoted = raw_rel.trim_matches('"');
            if unquoted.is_empty()
                || unquoted.contains("..")
                || is_ephemeral_runtime_artifact(unquoted)
            {
                continue;
            }
            let src = self.repo_root.join(unquoted);
            let dst = wt_path.join(unquoted);
            if code.contains('D') && !src.exists() {
                if dst.is_file() {
                    let _ = std::fs::remove_file(&dst);
                }
            } else if src.is_file() {
                if let Some(parent) = dst.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::copy(&src, &dst);
            }
        }
        Ok(())
    }

    /// Restores working files in `repo_root` back to a captured pre-apply backup snapshot.
    pub fn restore_file_backups(
        &self,
        backups: &[(String, Option<Vec<u8>>)],
    ) -> Result<Vec<String>> {
        let mut restored = Vec::new();
        for (rel, prior_opt) in backups {
            let dst = self.repo_root.join(rel);
            match prior_opt {
                Some(bytes) => {
                    if let Some(parent) = dst.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(&dst, bytes)?;
                }
                None => {
                    if dst.exists() {
                        std::fs::remove_file(&dst)?;
                    }
                }
            }
            restored.push(rel.clone());
        }
        Ok(restored)
    }

    /// Computes implicit human feedback diff between the agent's proposed worktree state and
    /// what the developer actually kept/modified in the main working directory!
    pub fn compute_human_correction_diff(
        &self,
        handle: &WorktreeHandle,
        files: &[String],
    ) -> Result<Option<String>> {
        let mut combined = String::new();
        for rel in files {
            let agent_file = handle.path.join(rel);
            let user_file = self.repo_root.join(rel);
            let agent_src = std::fs::read_to_string(&agent_file).unwrap_or_default();
            let user_src = std::fs::read_to_string(&user_file).unwrap_or_default();
            if agent_src != user_src {
                let d = TextDiff::from_lines(&agent_src, &user_src)
                    .unified_diff()
                    .context_radius(2)
                    .header(&format!("agent/{rel}"), &format!("user/{rel}"))
                    .to_string();
                combined.push_str(&d);
            }
        }
        if combined.is_empty() {
            Ok(None)
        } else {
            Ok(Some(combined))
        }
    }

    /// Applies ONLY the developer-selected subset of unified diff hunks (`selected_indices`) from `handle`
    /// onto `repo_root`, returning `(applied_files, undo_backups, rejected_hunks_negative_diff)`.
    #[allow(clippy::type_complexity)]
    pub fn apply_selected_hunks_with_backup(
        &self,
        handle: &WorktreeHandle,
        selected_indices: &[usize],
    ) -> Result<(Vec<String>, Vec<(String, Option<Vec<u8>>)>, Option<String>)> {
        let diff = self.diff_worktree(handle)?;
        let all_hunks = chamfer_patch::parse_unified_diff_hunks(&diff.unified_diff);
        if all_hunks.is_empty() || selected_indices.len() >= all_hunks.len() {
            let (applied, backups) = self.apply_worktree_with_backup(handle)?;
            return Ok((applied, backups, None));
        }

        let (patched_buffers, rejected_diff) = chamfer_patch::stage_selected_unified_hunks(
            &self.repo_root,
            &all_hunks,
            selected_indices,
        )?;
        let mut applied = Vec::new();
        let mut backups = Vec::new();

        for (rel, new_content) in patched_buffers {
            let dst = self.repo_root.join(&rel);
            let prev_bytes = if dst.is_file() {
                std::fs::read(&dst).ok()
            } else {
                None
            };
            backups.push((rel.clone(), prev_bytes));
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&dst, new_content)?;
            applied.push(rel);
        }

        let neg = if rejected_diff.trim().is_empty() {
            None
        } else {
            Some(rejected_diff)
        };
        Ok((applied, backups, neg))
    }

    /// Implicit Zero-Ceremony Human Feedback Loop:
    /// Diffs previously applied episode file snapshots against the developer's current working tree,
    /// recording any manual post-apply human edits into `episodes.user_correction_diff` automatically!
    pub fn capture_implicit_human_corrections(
        &self,
        ledger: &chamfer_core::LedgerStore,
    ) -> Result<usize> {
        let pending = ledger.list_pending_applied_snapshots()?;
        if pending.is_empty() {
            return Ok(0);
        }
        let mut by_episode: std::collections::BTreeMap<String, Vec<(String, String)>> =
            std::collections::BTreeMap::new();
        for (ep_id, rel, applied_src) in pending {
            by_episode
                .entry(ep_id)
                .or_default()
                .push((rel, applied_src));
        }

        let mut captured_count = 0usize;
        for (ep_id, files) in by_episode {
            let mut combined_diff = String::new();
            for (rel, applied_src) in &files {
                let cur_path = self.repo_root.join(rel);
                if let Ok(cur_src) = std::fs::read_to_string(&cur_path)
                    && &cur_src != applied_src
                {
                    let d = TextDiff::from_lines(applied_src.as_str(), cur_src.as_str())
                        .unified_diff()
                        .context_radius(2)
                        .header(&format!("agent/{rel}"), &format!("user/{rel}"))
                        .to_string();
                    combined_diff.push_str(&d);
                }
            }
            if !combined_diff.is_empty() {
                ledger.record_user_correction(&ep_id, &combined_diff)?;
                ledger.mark_applied_snapshot_captured(&ep_id)?;
                captured_count += 1;
            }
        }
        Ok(captured_count)
    }

    pub fn remove_worktree(&self, handle: &WorktreeHandle, delete_branch: bool) -> Result<()> {
        let _ = run_git(
            &self.repo_root,
            &[
                "worktree",
                "remove",
                "--force",
                &handle.path.to_string_lossy(),
            ],
        );
        if handle.path.exists() {
            let _ = std::fs::remove_dir_all(&handle.path);
        }
        if delete_branch {
            let _ = run_git(&self.repo_root, &["branch", "-D", &handle.branch]);
        }
        Ok(())
    }

    pub fn list_active_worktrees(&self) -> Result<Vec<String>> {
        let out = run_git(&self.repo_root, &["worktree", "list", "--porcelain"])?;
        let mut list = Vec::new();
        for line in out.lines() {
            if let Some(p) = line.strip_prefix("worktree ")
                && p.contains(".chamfer")
            {
                list.push(p.trim().to_string());
            }
        }
        Ok(list)
    }
}

fn is_ephemeral_runtime_artifact(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.starts_with(".chamfer")
        || lower.contains("__pycache__/")
        || lower.starts_with(".pytest_cache/")
        || lower.starts_with(".mypy_cache/")
        || lower.starts_with(".ruff_cache/")
        || lower == ".coverage"
        || lower.ends_with(".pyc")
        || lower.ends_with(".pyo")
        || lower.ends_with(".sqlite3")
        || lower.ends_with(".sqlite3-journal")
        || lower.ends_with(".sqlite3-wal")
        || lower.ends_with(".sqlite3-shm")
}

fn sanitize_segment(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

pub(crate) fn run_git(cwd: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .with_context(|| format!("failed invoking git {:?}", args))?;
    if !out.status.success() {
        bail!(
            "git {:?} failed (code {:?}): {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
