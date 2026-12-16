use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Compact Spec-Driven Development (SDD) contract supporting `.spec.toml` and EARS `.spec.md`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SpecContract {
    pub id: String,
    pub title: String,
    pub intent: String,
    #[serde(default)]
    pub target_files: Vec<String>,
    #[serde(default)]
    pub locked_test_files: Vec<String>,
    #[serde(default)]
    pub public_signatures: Vec<String>,
    #[serde(default)]
    pub invariants: Vec<String>,
    #[serde(default)]
    pub edge_cases: Vec<String>,
    #[serde(default)]
    pub verify_command: Option<String>,
    #[serde(default = "default_spec_budget")]
    pub max_token_budget: u32,
}

fn default_spec_budget() -> u32 {
    8192
}

impl SpecContract {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed reading spec file {}", path.display()))?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("md") {
            Self::from_markdown(&raw)
        } else {
            Self::from_toml(&raw)
        }
    }

    pub fn from_toml(raw: &str) -> Result<Self> {
        let spec: Self = toml::from_str(raw).context("invalid TOML SpecContract")?;
        spec.validate()?;
        Ok(spec)
    }

    /// Parses EARS Markdown specifications (either TOML frontmatter `+++` or structured `##` headings).
    pub fn from_markdown(raw: &str) -> Result<Self> {
        if let Some(stripped) = raw.strip_prefix("+++\n")
            && let Some((front, body)) = stripped.split_once("\n+++")
        {
            let mut spec: Self = toml::from_str(front).context("invalid +++ TOML frontmatter")?;
            if spec.intent.is_empty() {
                spec.intent = body.trim().to_string();
            }
            spec.validate()?;
            return Ok(spec);
        }

        let mut spec = Self {
            id: "md-spec".to_string(),
            max_token_budget: default_spec_budget(),
            ..Default::default()
        };
        let mut current_section = "";
        for line in raw.lines() {
            let trimmed = line.trim();
            if let Some(h1) = trimmed.strip_prefix("# ") {
                spec.title = h1.trim().to_string();
                spec.id = h1
                    .trim()
                    .to_ascii_lowercase()
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                    .collect::<String>()
                    .trim_matches('-')
                    .to_string();
                continue;
            }
            if let Some(h2) = trimmed.strip_prefix("## ") {
                current_section = match h2.trim().to_ascii_lowercase().as_str() {
                    "intent" | "goal" => "intent",
                    "target files" | "files" => "target_files",
                    "locked tests" | "tests" => "locked_tests",
                    "signatures" | "public signatures" => "signatures",
                    "invariants" | "requirements" => "invariants",
                    "edge cases" => "edge_cases",
                    "verify" | "verify command" => "verify",
                    _ => "",
                };
                continue;
            }
            if trimmed.is_empty() {
                continue;
            }
            let item = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("* "))
                .unwrap_or(trimmed)
                .trim_matches('`')
                .to_string();
            match current_section {
                "intent" => {
                    if !spec.intent.is_empty() {
                        spec.intent.push(' ');
                    }
                    spec.intent.push_str(trimmed);
                }
                "target_files" => spec.target_files.push(item),
                "locked_tests" => spec.locked_test_files.push(item),
                "signatures" => spec.public_signatures.push(item),
                "invariants" => spec.invariants.push(item),
                "edge_cases" => spec.edge_cases.push(item),
                "verify" => spec.verify_command = Some(item),
                _ => {}
            }
        }
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            anyhow::bail!("SpecContract.id must not be empty");
        }
        if self.intent.trim().is_empty() && self.invariants.is_empty() {
            anyhow::bail!("SpecContract requires non-empty intent or invariants");
        }
        Ok(())
    }

    /// Formats the specification into a dense, token-minimal prompt block (~100-350 tokens).
    pub fn to_compact_prompt_block(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("SPEC [{}]: {}\n", self.id, self.title));
        if !self.intent.is_empty() {
            out.push_str(&format!("INTENT: {}\n", self.intent));
        }
        if !self.public_signatures.is_empty() {
            out.push_str("SIGNATURES:\n");
            for sig in &self.public_signatures {
                out.push_str(&format!("- {sig}\n"));
            }
        }
        if !self.invariants.is_empty() {
            out.push_str("INVARIANTS:\n");
            for inv in &self.invariants {
                out.push_str(&format!("- {inv}\n"));
            }
        }
        if !self.edge_cases.is_empty() {
            out.push_str("EDGE_CASES:\n");
            for ec in &self.edge_cases {
                out.push_str(&format!("- {ec}\n"));
            }
        }
        out
    }
}

/// Typed code-only coordination contract for DAG swarms (replaces verbose inter-agent prose chat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskContract {
    pub task_id: String,
    pub role: String,
    pub objective: String,
    pub owned_files: Vec<String>,
    #[serde(default)]
    pub readonly_context_files: Vec<String>,
    #[serde(default)]
    pub locked_test_files: Vec<String>,
    #[serde(default)]
    pub interface_signatures: Vec<String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "default_task_budget")]
    pub token_budget: u32,
    #[serde(default)]
    pub model_override: Option<String>,
}

fn default_task_budget() -> u32 {
    6144
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmManifest {
    pub swarm_name: String,
    #[serde(default)]
    pub verify_command: Option<String>,
    pub tasks: Vec<TaskContract>,
}

impl SwarmManifest {
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let manifest: Self = toml::from_str(raw).context("invalid SwarmManifest TOML")?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates DAG acyclicity, dependency existence, and reports any overlapping owned files.
    pub fn validate(&self) -> Result<Vec<String>> {
        if self.tasks.is_empty() {
            anyhow::bail!("SwarmManifest must define at least one task");
        }
        let ids: HashSet<&str> = self.tasks.iter().map(|t| t.task_id.as_str()).collect();
        if ids.len() != self.tasks.len() {
            anyhow::bail!("SwarmManifest contains duplicate task_id entries");
        }
        for task in &self.tasks {
            for dep in &task.depends_on {
                if !ids.contains(dep.as_str()) {
                    anyhow::bail!(
                        "task '{}' depends on unknown task '{}'",
                        task.task_id,
                        dep
                    );
                }
            }
        }
        // Verify acyclicity by computing execution waves
        let _ = self.topological_waves()?;

        // Check overlapping file ownership across parallel tasks
        let mut ownership: HashMap<&str, Vec<&str>> = HashMap::new();
        for task in &self.tasks {
            for f in &task.owned_files {
                ownership
                    .entry(f.as_str())
                    .or_default()
                    .push(task.task_id.as_str());
            }
        }
        let overlaps = ownership
            .into_iter()
            .filter_map(|(file, owners)| {
                if owners.len() > 1 {
                    Some(format!("{file} shared by [{}]", owners.join(", ")))
                } else {
                    None
                }
            })
            .collect();
        Ok(overlaps)
    }

    /// Partitions tasks into parallelizable topological waves.
    pub fn topological_waves(&self) -> Result<Vec<Vec<TaskContract>>> {
        let mut completed: HashSet<String> = HashSet::new();
        let mut remaining: Vec<TaskContract> = self.tasks.clone();
        let mut waves = Vec::new();

        while !remaining.is_empty() {
            let (ready, not_ready): (Vec<_>, Vec<_>) = remaining
                .into_iter()
                .partition(|t| t.depends_on.iter().all(|d| completed.contains(d)));
            if ready.is_empty() {
                anyhow::bail!("cycle detected in SwarmManifest task dependencies");
            }
            for t in &ready {
                completed.insert(t.task_id.clone());
            }
            waves.push(ready);
            remaining = not_ready;
        }
        Ok(waves)
    }
}
