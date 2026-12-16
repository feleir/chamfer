use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

pub struct BundledSkill {
    pub name: &'static str,
    pub description: &'static str,
    pub content: &'static str,
}

pub const BUNDLED_SKILLS: &[BundledSkill] = &[
    BundledSkill {
        name: "chamfer-codegen",
        description: "Surgical single/multi-file code generation with AST slicing & sandboxed UTs.",
        content: include_str!("../../../skills/chamfer-codegen/SKILL.md"),
    },
    BundledSkill {
        name: "chamfer-spec-tdd",
        description: "Anti-tampering Spec-Driven Development & read-only locked Red-Green TDD.",
        content: include_str!("../../../skills/chamfer-spec-tdd/SKILL.md"),
    },
    BundledSkill {
        name: "chamfer-swarm",
        description: "Parallel zero-chatter DAG swarms with 3-tier AST merge & multi-model Races.",
        content: include_str!("../../../skills/chamfer-swarm/SKILL.md"),
    },
    BundledSkill {
        name: "chamfer-pr-repair",
        description: "GitHub/GitLab/Custom Forge issue implementation, PR review fixes & Token Receipts.",
        content: include_str!("../../../skills/chamfer-pr-repair/SKILL.md"),
    },
    BundledSkill {
        name: "chamfer-dream-ops",
        description: "Offline sleep-time consolidation (chamfer-dreamd), wire audit & rule rollback.",
        content: include_str!("../../../skills/chamfer-dream-ops/SKILL.md"),
    },
];

pub fn find_skill(name: &str) -> Result<&'static BundledSkill> {
    BUNDLED_SKILLS
        .iter()
        .find(|s| s.name == name)
        .with_context(|| format!("unknown bundled skill '{name}'"))
}

pub fn install_skills_to_dir(dest_root: &Path, filter: Option<&str>) -> Result<Vec<PathBuf>> {
    let mut installed = Vec::new();
    for skill in BUNDLED_SKILLS {
        if let Some(f) = filter
            && skill.name != f
        {
            continue;
        }
        let skill_dir = dest_root.join(skill.name);
        std::fs::create_dir_all(&skill_dir)?;
        let file_path = skill_dir.join("SKILL.md");
        std::fs::write(&file_path, skill.content)?;
        installed.push(file_path);
    }
    if installed.is_empty() {
        bail!("no matching skills found to install");
    }
    Ok(installed)
}
