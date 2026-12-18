use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_core::{
    ChangeRequestPayload, ChangeRequestReceipt, CompactForgeIssue, InlineReviewTask, TokenUsage,
    VcsForge, VerificationSummary,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::path::Path;
use tokio::process::Command;

/// Formats Chamfer's signature collapsible Token, Cost & Sandboxed Verification Receipt for PRs/MRs.
pub fn format_token_receipt_markdown(
    model: &str,
    usage: &TokenUsage,
    verification: &VerificationSummary,
) -> String {
    format!(
        "<details>\n\
<summary><b>Chamfer Surgical Codegen & Token Receipt</b> (<code>{model}</code> — {} total tokens, ${:.4})</summary>\n\n\
| Metric | Value |\n\
| :--- | :--- |\n\
| **Model** | `{model}` |\n\
| **Input Tokens (Cached)** | `{}` (`{}` cached) |\n\
| **Output Tokens (Code / Reasoning)** | `{}` code / `{}` reasoning |\n\
| **Code Yield Efficiency** | `{:.1}%` |\n\
| **API Cost (Cloud Equiv.)** | `${:.5}` (`${:.5}` ref) |\n\
| **Sandbox Backend** | `{}` (sandboxed: `{}`) |\n\
| **Verification** | AST OK: `{}`, UTs Passed: `{}`, UTs Failed: `{}` |\n\
</details>",
        usage.total_tokens(),
        usage.cost_usd,
        usage.input_tokens,
        usage.cached_input_tokens,
        usage.code_output_tokens,
        usage.reasoning_tokens,
        usage.code_yield_pct(),
        usage.cost_usd,
        usage.cloud_equiv_usd,
        verification.sandbox_backend,
        verification.sandboxed,
        verification.syntax_ok,
        verification.tests_passed,
        verification.tests_failed,
    )
}

/// First-class GitHub / GitHub Enterprise Forge Adapter (REST API v3).
pub struct GitHubForge {
    client: Client,
    api_base: String,
    owner: String,
    repo: String,
    token: String,
}

impl GitHubForge {
    pub fn new(
        owner: impl Into<String>,
        repo: impl Into<String>,
        token: impl Into<String>,
        api_base: Option<String>,
    ) -> Self {
        Self {
            client: Client::new(),
            api_base: api_base.unwrap_or_else(|| "https://api.github.com".into()),
            owner: owner.into(),
            repo: repo.into(),
            token: token.into(),
        }
    }
}

#[async_trait]
impl VcsForge for GitHubForge {
    fn provider_name(&self) -> &'static str {
        "github"
    }

    async fn fetch_issue_spec(&self, issue_id: &str) -> Result<CompactForgeIssue> {
        let url = format!(
            "{}/repos/{}/{}/issues/{issue_id}",
            self.api_base.trim_end_matches('/'),
            self.owner,
            self.repo
        );
        let resp: serde_json::Value = self
            .client
            .get(&url)
            .header("User-Agent", "chamfer-cli/0.1")
            .header("Accept", "application/vnd.github+json")
            .bearer_auth(&self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let labels = resp["labels"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|l| l["name"].as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        Ok(CompactForgeIssue {
            id: issue_id.to_string(),
            title: resp["title"].as_str().unwrap_or_default().to_string(),
            body: resp["body"].as_str().unwrap_or_default().to_string(),
            labels,
            url: resp["html_url"].as_str().unwrap_or(&url).to_string(),
        })
    }

    async fn fetch_review_threads(&self, pr_number: &str) -> Result<Vec<InlineReviewTask>> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{pr_number}/comments",
            self.api_base.trim_end_matches('/'),
            self.owner,
            self.repo
        );
        let comments: Vec<serde_json::Value> = self
            .client
            .get(&url)
            .header("User-Agent", "chamfer-cli/0.1")
            .header("Accept", "application/vnd.github+json")
            .bearer_auth(&self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        Ok(comments
            .into_iter()
            .map(|c| InlineReviewTask {
                thread_id: c["id"].to_string(),
                file_path: c["path"].as_str().unwrap_or_default().to_string(),
                line: c["line"].as_u64().map(|n| n as u32),
                reviewer: c["user"]["login"]
                    .as_str()
                    .unwrap_or("reviewer")
                    .to_string(),
                comment: c["body"].as_str().unwrap_or_default().to_string(),
            })
            .collect())
    }

    async fn fetch_ci_failures(&self, pr_number: &str) -> Result<Vec<String>> {
        let pr_url = format!(
            "{}/repos/{}/{}/pulls/{pr_number}",
            self.api_base.trim_end_matches('/'),
            self.owner,
            self.repo
        );
        let pr: serde_json::Value = self
            .client
            .get(&pr_url)
            .header("User-Agent", "chamfer-cli/0.1")
            .bearer_auth(&self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let sha = pr["head"]["sha"].as_str().context("missing PR head sha")?;

        let runs_url = format!(
            "{}/repos/{}/{}/commits/{sha}/check-runs",
            self.api_base.trim_end_matches('/'),
            self.owner,
            self.repo
        );
        let runs: serde_json::Value = self
            .client
            .get(&runs_url)
            .header("User-Agent", "chamfer-cli/0.1")
            .bearer_auth(&self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let mut failures = Vec::new();
        if let Some(arr) = runs["check_runs"].as_array() {
            for r in arr {
                let conclusion = r["conclusion"].as_str().unwrap_or("");
                if conclusion == "failure" || conclusion == "timed_out" {
                    let name = r["name"].as_str().unwrap_or("check");
                    let summary = r["output"]["summary"].as_str().unwrap_or("");
                    failures.push(format!(
                        "{name}: {}",
                        summary.chars().take(400).collect::<String>()
                    ));
                }
            }
        }
        Ok(failures)
    }

    async fn upsert_change_request(
        &self,
        req: &ChangeRequestPayload,
    ) -> Result<ChangeRequestReceipt> {
        let url = format!(
            "{}/repos/{}/{}/pulls",
            self.api_base.trim_end_matches('/'),
            self.owner,
            self.repo
        );
        let full_body = format!("{}\n\n{}", req.summary_body, req.token_receipt_markdown);
        let payload = serde_json::json!({
            "title": req.title,
            "head": req.source_branch,
            "base": req.target_branch,
            "body": full_body,
            "draft": req.draft,
        });
        let resp: serde_json::Value = self
            .client
            .post(&url)
            .header("User-Agent", "chamfer-cli/0.1")
            .header("Accept", "application/vnd.github+json")
            .bearer_auth(&self.token)
            .json(&payload)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        Ok(ChangeRequestReceipt {
            id: resp["number"].to_string(),
            url: resp["html_url"].as_str().unwrap_or_default().to_string(),
            provider: "github".into(),
        })
    }
}

/// First-class GitLab / Self-Hosted GitLab Forge Adapter (REST API v4).
pub struct GitLabForge {
    client: Client,
    api_base: String,
    project_id_encoded: String,
    token: String,
}

impl GitLabForge {
    pub fn new(
        project_path: impl AsRef<str>,
        token: impl Into<String>,
        api_base: Option<String>,
    ) -> Self {
        let encoded = project_path.as_ref().replace('/', "%2F");
        Self {
            client: Client::new(),
            api_base: api_base.unwrap_or_else(|| "https://gitlab.com/api/v4".into()),
            project_id_encoded: encoded,
            token: token.into(),
        }
    }
}

#[async_trait]
impl VcsForge for GitLabForge {
    fn provider_name(&self) -> &'static str {
        "gitlab"
    }

    async fn fetch_issue_spec(&self, issue_iid: &str) -> Result<CompactForgeIssue> {
        let url = format!(
            "{}/projects/{}/issues/{issue_iid}",
            self.api_base.trim_end_matches('/'),
            self.project_id_encoded
        );
        let resp: serde_json::Value = self
            .client
            .get(&url)
            .header("PRIVATE-TOKEN", &self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let labels = resp["labels"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|l| l.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        Ok(CompactForgeIssue {
            id: issue_iid.to_string(),
            title: resp["title"].as_str().unwrap_or_default().to_string(),
            body: resp["description"].as_str().unwrap_or_default().to_string(),
            labels,
            url: resp["web_url"].as_str().unwrap_or(&url).to_string(),
        })
    }

    async fn fetch_review_threads(&self, mr_iid: &str) -> Result<Vec<InlineReviewTask>> {
        let url = format!(
            "{}/projects/{}/merge_requests/{mr_iid}/discussions",
            self.api_base.trim_end_matches('/'),
            self.project_id_encoded
        );
        let discussions: Vec<serde_json::Value> = self
            .client
            .get(&url)
            .header("PRIVATE-TOKEN", &self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let mut tasks = Vec::new();
        for d in discussions {
            let thread_id = d["id"].as_str().unwrap_or_default().to_string();
            if let Some(notes) = d["notes"].as_array() {
                for n in notes {
                    if n["system"].as_bool().unwrap_or(false)
                        || n["resolved"].as_bool().unwrap_or(false)
                    {
                        continue;
                    }
                    let file_path = n["position"]["new_path"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string();
                    if !file_path.is_empty() {
                        tasks.push(InlineReviewTask {
                            thread_id: thread_id.clone(),
                            file_path,
                            line: n["position"]["new_line"].as_u64().map(|v| v as u32),
                            reviewer: n["author"]["username"]
                                .as_str()
                                .unwrap_or("reviewer")
                                .to_string(),
                            comment: n["body"].as_str().unwrap_or_default().to_string(),
                        });
                    }
                }
            }
        }
        Ok(tasks)
    }

    async fn fetch_ci_failures(&self, mr_iid: &str) -> Result<Vec<String>> {
        let url = format!(
            "{}/projects/{}/merge_requests/{mr_iid}/pipelines",
            self.api_base.trim_end_matches('/'),
            self.project_id_encoded
        );
        let pipelines: Vec<serde_json::Value> = self
            .client
            .get(&url)
            .header("PRIVATE-TOKEN", &self.token)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let mut out = Vec::new();
        for p in pipelines.into_iter().take(2) {
            if p["status"].as_str() == Some("failed") {
                out.push(format!(
                    "Pipeline #{} failed ({})",
                    p["id"],
                    p["web_url"].as_str().unwrap_or("")
                ));
            }
        }
        Ok(out)
    }

    async fn upsert_change_request(
        &self,
        req: &ChangeRequestPayload,
    ) -> Result<ChangeRequestReceipt> {
        let url = format!(
            "{}/projects/{}/merge_requests",
            self.api_base.trim_end_matches('/'),
            self.project_id_encoded
        );
        let title = if req.draft && !req.title.starts_with("Draft:") {
            format!("Draft: {}", req.title)
        } else {
            req.title.clone()
        };
        let payload = serde_json::json!({
            "source_branch": req.source_branch,
            "target_branch": req.target_branch,
            "title": title,
            "description": format!("{}\n\n{}", req.summary_body, req.token_receipt_markdown),
        });
        let resp: serde_json::Value = self
            .client
            .post(&url)
            .header("PRIVATE-TOKEN", &self.token)
            .json(&payload)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        Ok(ChangeRequestReceipt {
            id: resp["iid"].to_string(),
            url: resp["web_url"].as_str().unwrap_or_default().to_string(),
            provider: "gitlab".into(),
        })
    }
}

/// Extensible TOML-configured CLI Forge Adapter (supports Forgejo, Gitea, Bitbucket, Gerrit, `gh`, `glab`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomForgeConfig {
    pub name: String,
    pub fetch_issue_cmd: String,
    pub create_pr_cmd: String,
    #[serde(default)]
    pub fetch_reviews_cmd: Option<String>,
    #[serde(default)]
    pub fetch_ci_cmd: Option<String>,
}

pub struct CustomCliForge {
    cfg: CustomForgeConfig,
    repo_root: std::path::PathBuf,
}

impl CustomCliForge {
    pub fn from_toml_file(path: &Path, repo_root: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        let cfg: CustomForgeConfig = toml::from_str(&raw)?;
        Ok(Self {
            cfg,
            repo_root: repo_root.to_path_buf(),
        })
    }
}

#[async_trait]
impl VcsForge for CustomCliForge {
    fn provider_name(&self) -> &'static str {
        "custom-cli-forge"
    }

    async fn fetch_issue_spec(&self, issue_id: &str) -> Result<CompactForgeIssue> {
        let script = self.cfg.fetch_issue_cmd.replace("{id}", issue_id);
        let out = Command::new("/bin/sh")
            .args(["-c", &script])
            .current_dir(&self.repo_root)
            .output()
            .await?;
        if !out.status.success() {
            bail!(
                "custom forge issue command failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let body = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok(CompactForgeIssue {
            id: issue_id.to_string(),
            title: format!("{} issue #{issue_id}", self.cfg.name),
            body,
            labels: Vec::new(),
            url: String::new(),
        })
    }

    async fn fetch_review_threads(&self, change_id: &str) -> Result<Vec<InlineReviewTask>> {
        let Some(ref tmpl) = self.cfg.fetch_reviews_cmd else {
            return Ok(Vec::new());
        };
        let script = tmpl.replace("{id}", change_id);
        let out = Command::new("/bin/sh")
            .args(["-c", &script])
            .current_dir(&self.repo_root)
            .output()
            .await?;
        let parsed: Vec<InlineReviewTask> = serde_json::from_slice(&out.stdout).unwrap_or_default();
        Ok(parsed)
    }

    async fn fetch_ci_failures(&self, change_id: &str) -> Result<Vec<String>> {
        let Some(ref tmpl) = self.cfg.fetch_ci_cmd else {
            return Ok(Vec::new());
        };
        let script = tmpl.replace("{id}", change_id);
        let out = Command::new("/bin/sh")
            .args(["-c", &script])
            .current_dir(&self.repo_root)
            .output()
            .await?;
        Ok(String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(ToString::to_string)
            .collect())
    }

    async fn upsert_change_request(
        &self,
        req: &ChangeRequestPayload,
    ) -> Result<ChangeRequestReceipt> {
        let script = self
            .cfg
            .create_pr_cmd
            .replace("{source}", &req.source_branch)
            .replace("{target}", &req.target_branch)
            .replace("{title}", &req.title);
        let out = Command::new("/bin/sh")
            .args(["-c", &script])
            .current_dir(&self.repo_root)
            .output()
            .await?;
        if !out.status.success() {
            bail!(
                "custom forge PR command failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(ChangeRequestReceipt {
            id: req.source_branch.clone(),
            url: String::from_utf8_lossy(&out.stdout).trim().to_string(),
            provider: "custom-cli-forge".into(),
        })
    }
}

/// Auto-detects GitHub or GitLab remote URL (`origin`) from `.git/config`!
pub fn detect_remote_forge(repo_root: &Path) -> Option<Box<dyn VcsForge>> {
    let url = crate::worktree::run_git(repo_root, &["remote", "get-url", "origin"]).ok()?;
    let url = url.trim();

    if url.contains("github.com") {
        let (owner, repo) = parse_owner_repo(url)?;
        let token = std::env::var("GITHUB_TOKEN")
            .or_else(|_| std::env::var("GH_TOKEN"))
            .unwrap_or_default();
        return Some(Box::new(GitHubForge::new(owner, repo, token, None)));
    }
    if url.contains("gitlab") {
        let path = extract_forge_path(url)?;
        let token = std::env::var("GITLAB_TOKEN").unwrap_or_default();
        return Some(Box::new(GitLabForge::new(path, token, None)));
    }
    None
}

fn extract_forge_path(remote: &str) -> Option<String> {
    let cleaned = remote.trim_end_matches(".git");
    if let Some((_, after_colon)) = cleaned.split_once(':')
        && cleaned.starts_with("git@")
    {
        return Some(after_colon.trim_matches('/').to_string());
    }
    let parts: Vec<&str> = cleaned.split("://").nth(1)?.split('/').collect();
    if parts.len() >= 3 {
        Some(parts[1..].join("/"))
    } else {
        None
    }
}

fn parse_owner_repo(remote: &str) -> Option<(String, String)> {
    let path = extract_forge_path(remote)?;
    let mut segs = path.split('/');
    Some((segs.next()?.to_string(), segs.next()?.to_string()))
}
