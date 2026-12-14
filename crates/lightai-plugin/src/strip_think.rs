//! Deterministic formatter that removes `<think>...</think>` blocks.

use std::sync::OnceLock;

use async_trait::async_trait;
use lightai_config::PluginManifest;
use regex::Regex;

use crate::{GenerateRequest, GenerateResponse, HealthStatus, ModelPlugin, PluginError};

/// Plugin that mirrors the Python `strip_think` move module.
pub struct StripThinkPlugin {
    manifest: PluginManifest,
}

impl StripThinkPlugin {
    pub fn new(manifest: PluginManifest) -> Self {
        Self { manifest }
    }
}

fn paired() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<think>.*?</think>").expect("valid think regex"))
}

fn closing() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)</think>").expect("valid closing think regex"))
}

/// Strip reasoning blocks from model output.
pub fn strip_think_blocks(text: &str) -> String {
    let cleaned = paired().replace_all(text, "");
    if closing().is_match(&cleaned) {
        let last = closing()
            .split(&cleaned)
            .last()
            .unwrap_or_default()
            .to_owned();
        return last.trim().to_owned();
    }
    cleaned.trim().to_owned()
}

#[async_trait]
impl ModelPlugin for StripThinkPlugin {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    async fn generate(&self, request: GenerateRequest) -> Result<GenerateResponse, PluginError> {
        if request.cancel.is_cancelled() {
            return Err(PluginError::Cancelled);
        }
        let raw = request
            .messages
            .last()
            .map(|message| message.content.as_str())
            .unwrap_or("");
        let marker = "Current draft: ";
        let draft = if let Some((_, rest)) = raw.split_once(marker) {
            rest.rsplit_once("\n\nProduce the final unified response.")
                .map(|(draft, _)| draft)
                .unwrap_or(rest)
        } else {
            raw
        };
        Ok(GenerateResponse {
            content: strip_think_blocks(draft),
            tokens_in: raw.split_whitespace().count() as u64,
            tokens_out: 0,
            latency_ms: 0.1,
            metadata: serde_json::json!({"backend": "strip_think"}),
        })
    }

    async fn health(&self) -> HealthStatus {
        if self.manifest.plugin.enabled {
            HealthStatus::Healthy
        } else {
            HealthStatus::Disabled
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_paired_blocks() {
        assert_eq!(strip_think_blocks("<think>secret</think>answer"), "answer");
    }

    #[test]
    fn strips_dangling_close() {
        assert_eq!(strip_think_blocks("reasoning</think>answer"), "answer");
    }

    #[test]
    fn keeps_plain_text() {
        assert_eq!(strip_think_blocks("plain"), "plain");
    }
}
