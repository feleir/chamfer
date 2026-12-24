use crate::keychain::read_secret;
use crate::{ConnectorStatus, ToolExecutionResult, ToolExecutor, ToolSpec};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use chamfer_policy::RiskTier;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclarativeConnectorFile {
    pub connector: DeclarativeConnectorMeta,
    #[serde(default)]
    pub tools: Vec<DeclarativeToolDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclarativeConnectorMeta {
    pub id: String,
    pub display_name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub auth_env: Option<String>,
    #[serde(default)]
    pub keychain_service: Option<String>,
    #[serde(default)]
    pub auth_header: Option<String>,
    #[serde(default)]
    pub auth_prefix: Option<String>,
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    #[serde(default)]
    pub external_untrusted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclarativeToolDef {
    pub name: String,
    pub description: String,
    #[serde(default = "default_risk")]
    pub risk: String,
    pub method: String,
    pub url: String,
    #[serde(default)]
    pub params: BTreeMap<String, String>,
    #[serde(default)]
    pub query_params: Vec<String>,
}

fn default_risk() -> String {
    "external_write".to_string()
}

/// Runs 15-line declarative `connector.toml` REST API tools with host allow-list enforcement
/// and Keychain/env bearer-token injection.
pub struct DeclarativeConnector {
    meta: DeclarativeConnectorMeta,
    tools: Vec<DeclarativeToolDef>,
    client: reqwest::Client,
}

impl DeclarativeConnector {
    pub fn from_toml_str(raw: &str) -> Result<Self> {
        let parsed: DeclarativeConnectorFile =
            toml::from_str(raw).context("failed to parse declarative connector.toml")?;
        if parsed.connector.id.trim().is_empty() {
            bail!("connector.id cannot be empty");
        }
        Ok(Self {
            meta: parsed.connector,
            tools: parsed.tools,
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(20))
                .build()?,
        })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read connector file {}", path.display()))?;
        Self::from_toml_str(&raw)
    }

    fn resolve_token(&self) -> Option<String> {
        let svc = self
            .meta
            .keychain_service
            .clone()
            .unwrap_or_else(|| format!("chamfer.connector.{}", self.meta.id));
        read_secret(self.meta.auth_env.as_deref(), &svc)
    }

    fn check_allowed_host(&self, url: &str) -> Result<()> {
        if self.meta.allowed_hosts.is_empty() {
            return Ok(());
        }
        let parsed =
            reqwest::Url::parse(url).with_context(|| format!("invalid tool URL `{url}`"))?;
        let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
        let allowed = self.meta.allowed_hosts.iter().any(|h| {
            let h_low = h.to_ascii_lowercase();
            host == h_low || host.ends_with(&format!(".{h_low}"))
        });
        if !allowed {
            bail!(
                "Connector `{}` blocked outbound request to `{host}` (allowed_hosts: {:?})",
                self.meta.id,
                self.meta.allowed_hosts
            );
        }
        Ok(())
    }

    fn build_tool_spec(&self, def: &DeclarativeToolDef) -> ToolSpec {
        let mut props = serde_json::Map::new();
        let mut required = Vec::new();
        for (k, raw_ty) in &def.params {
            let is_req = raw_ty.ends_with('!');
            let clean = raw_ty.trim_end_matches('!');
            let base_ty = clean.split('=').next().unwrap_or("string").trim();
            let json_ty = match base_ty {
                "int" | "integer" => "integer",
                "bool" | "boolean" => "boolean",
                "number" | "float" => "number",
                _ => "string",
            };
            props.insert(k.clone(), json!({ "type": json_ty }));
            if is_req {
                required.push(json!(k));
            }
        }
        ToolSpec {
            name: def.name.clone(),
            connector_id: self.meta.id.clone(),
            description: def.description.clone(),
            risk_tier: RiskTier::parse(&def.risk),
            external_untrusted: self.meta.external_untrusted,
            parameters: json!({
                "type": "object",
                "properties": props,
                "required": required,
            }),
        }
    }
}

#[async_trait]
impl ToolExecutor for DeclarativeConnector {
    fn connector_id(&self) -> &str {
        &self.meta.id
    }

    fn status(&self) -> ConnectorStatus {
        let has_token = self.resolve_token().is_some();
        let needs_auth = self.meta.auth_env.is_some() || self.meta.keychain_service.is_some();
        let configured = !needs_auth || has_token;
        ConnectorStatus {
            id: self.meta.id.clone(),
            display_name: self.meta.display_name.clone(),
            kind: "declarative_toml".into(),
            configured,
            demo_mode: false,
            connection_state: if configured {
                "connected".into()
            } else {
                "not_connected".into()
            },
            tool_count: self.tools.len(),
            keychain_service: self.meta.keychain_service.clone(),
            allowed_hosts: self.meta.allowed_hosts.clone(),
        }
    }

    fn tools(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|d| self.build_tool_spec(d)).collect()
    }

    async fn execute(&self, tool_name: &str, args: &Value) -> Result<ToolExecutionResult> {
        let def = self
            .tools
            .iter()
            .find(|t| t.name == tool_name)
            .with_context(|| {
                format!("unknown tool `{tool_name}` on connector `{}`", self.meta.id)
            })?;

        // Interpolate `{param}` placeholders in URL path safely
        let mut final_url = def.url.clone();
        if let Some(obj) = args.as_object() {
            for (k, v) in obj {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                final_url = final_url.replace(&format!("{{{k}}}"), &s);
            }
        }
        self.check_allowed_host(&final_url)?;

        let method = reqwest::Method::from_bytes(def.method.trim().to_ascii_uppercase().as_bytes())
            .with_context(|| format!("invalid HTTP method `{}`", def.method))?;
        let mut req = self.client.request(method.clone(), &final_url);

        if let Some(tok) = self.resolve_token() {
            let hdr = self.meta.auth_header.as_deref().unwrap_or("Authorization");
            let pref = self.meta.auth_prefix.as_deref().unwrap_or("Bearer ");
            req = req.header(hdr, format!("{pref}{tok}"));
        }

        if method == reqwest::Method::GET || method == reqwest::Method::DELETE {
            let mut qpairs: Vec<(String, String)> = Vec::new();
            if let Some(obj) = args.as_object() {
                for (k, v) in obj {
                    if !def.url.contains(&format!("{{{k}}}"))
                        && (def.query_params.is_empty() || def.query_params.contains(k))
                    {
                        let s = match v {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        qpairs.push((k.clone(), s));
                    }
                }
            }
            if !qpairs.is_empty() {
                req = req.query(&qpairs);
            }
        } else {
            req = req.json(args);
        }

        let resp = req
            .send()
            .await
            .with_context(|| format!("HTTP call failed for `{tool_name}`"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            bail!(
                "Connector `{}` `{tool_name}` HTTP {status}: {}",
                self.meta.id,
                &body[..body.len().min(300)]
            );
        }
        Ok(ToolExecutionResult {
            source_tag: format!("{}:{tool_name}", self.meta.id),
            content: body,
            external_untrusted: self.meta.external_untrusted,
            citation_label: Some(format!("{} / {tool_name}", self.meta.display_name)),
        })
    }
}
